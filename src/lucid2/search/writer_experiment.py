# SPDX-License-Identifier: Apache-2.0
"""Opt-in writer response experiment. No model export or production search changes.

Compare projection (arXiv:2406.11717), coupled preservation/target fitting
(2210.07229, 2403.14236), and multiple contrast axes (2502.17420).
The finite differences and residual correction are experimental hypotheses.
"""

from collections import Counter, deque
from dataclasses import asdict, dataclass
from math import gcd, isfinite
from pathlib import Path
from random import Random
from time import monotonic

import torch

from lucid2.modifiers.shared_subspace_steering.engine import Prompt
from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit
from lucid2.progress import duration

from . import hybrid_experiment as hybrid
from .study import DEFAULT_MAX_KLD, validate_max_kld

CONTROLS = ("uniform", "protected")
ARMS = (
    *CONTROLS,
    "diagonal",
    "joint",
    "scalar",
    "kl_scaled",
    "corrected",
    "secant",
    "transport",
    "mirror",
    "catchup",
    "differential",
)


@dataclass(frozen=True)
class Design:
    strengths: tuple = (1.0, 1.5)
    repeats: int = 2
    pairs: int = 16
    probe: float = 0.5
    ridge: float = 0.1
    preservation: float = 1.0
    ceiling: float = 3.0
    signed: bool = True
    methods_per_window: int = 10
    hybrid_steps: int = 0
    branch_exchange: bool = True

    @property
    def fixed(self):
        if self.hybrid_steps and not self.branch_exchange:
            return CONTROLS + ("stream_prior", "memory_write")
        return CONTROLS

    @property
    def arms(self):
        if self.hybrid_steps and not self.branch_exchange:
            return self.fixed + ARMS[len(CONTROLS) :]
        return ARMS + hybrid.METHODS if self.hybrid_steps else ARMS

    def __post_init__(self):
        if (
            type(self.branch_exchange) is not bool
            or type(self.hybrid_steps) is not int
            or self.hybrid_steps < 0
            or type(self.methods_per_window) is not int
            or not len(self.fixed) < self.methods_per_window <= len(self.arms)
            or type(self.signed) is not bool
            or type(self.pairs) is not int
            or self.pairs < 2
            or type(self.repeats) is not int
            or self.repeats < 1
            or not self.strengths
            or len(set(self.strengths)) != len(self.strengths)
            or any(
                not isfinite(x) or x <= 0
                for x in (
                    self.probe,
                    self.ridge,
                    self.preservation,
                    self.ceiling,
                    *self.strengths,
                )
            )
            or self.ceiling < max(self.strengths)
        ):
            raise ValueError("Invalid writer experiment design")

    @property
    def block(self):
        return self.methods_per_window * len(self.strengths) * self.repeats

    def methods(self, block, seed):
        """Hold controls fixed. Rotate challengers evenly, independently of outcomes."""
        pool = list(self.arms[len(self.fixed) :])
        count = self.methods_per_window - len(self.fixed)
        if count == len(pool):
            return self.arms
        # Shuffle once per balanced cycle so method and branch order don't lock.
        cycle, index = divmod(block, len(pool) // gcd(len(pool), count))
        Random(f"{seed}/{cycle}").shuffle(pool)
        start = index * count % len(pool)
        selected = (pool + pool)[start : start + count]
        return self.fixed + tuple(a for a in self.arms if a in selected)


def solve(gram, rhs, prior, penalty, ceiling, *, signed=True):
    """Box-constrained ridge, using only the small writer-space Gram matrix."""
    from scipy.optimize import lsq_linear

    h = gram.double() + torch.eye(len(prior), dtype=torch.double) * penalty
    upper = torch.linalg.cholesky(h).T
    target = torch.linalg.solve(upper.T, rhs.double() + penalty * prior.double())
    result = lsq_linear(
        upper.numpy(), target.numpy(), bounds=(-ceiling if signed else 0.0, ceiling)
    )
    if not result.success or not torch.isfinite(torch.as_tensor(result.x)).all():
        raise IneligibleFit("Unstable writer coefficient fit")
    return torch.from_numpy(result.x)


@torch.no_grad()
def capture(session, rows, *, observe=None):
    """Measure after all writer paths merge, immediately before the language head."""
    local = session.local
    getter = getattr(local.model, "get_output_embeddings", None)
    head = getter() if callable(getter) else getattr(local.model, "lm_head", None)
    if head is None:
        raise ValueError("Writer experiment requires an observable output projection")
    parts = []

    def hook(module, args):
        x = args[0]
        # Some decoders select the final position before calling the head.
        if x.ndim == 3:
            x = x[:, -1]
        if x.ndim != 2 or len(x) != len(batch):
            raise ValueError("Unrecognized output projection input layout")
        parts.append(x.detach().float().cpu().clone())

    with head.register_forward_pre_hook(hook):
        for offset in range(0, len(rows), local.batch_size):
            batch = rows[offset : offset + local.batch_size]
            prior = len(parts)
            logits = local.get_logits(batch)
            if observe is not None and offset < len(rows) // 2:
                # Only the calibration references. Never use the evaluation controls.
                end = len(rows) // 2 - offset
                observe(offset, logits[:end].detach().cpu().double().log_softmax(-1))
            if len(parts) != prior + 1:
                raise ValueError("Expected one output projection per calibration batch")
    value = torch.cat(parts)
    if not value.isfinite().all():
        raise IneligibleFit("Nonfinite downstream displacement")
    return value


def response(session, params, rows, stock, *, deployed=None, observe=None):
    # Inside an objective the study owns the live deployment. Standalone probes
    # own their own edits and always restore them before the next measurement.
    try:
        digest = session.apply(params) if deployed is None else deployed
        if not digest:
            return torch.zeros_like(stock)
        return capture(session, rows, observe=observe) - stock
    finally:
        if deployed is None:
            session.restore()


class Fit:
    def __init__(
        self,
        session,
        params,
        rows,
        stock,
        design,
        *,
        reference,
        max_kld=DEFAULT_MAX_KLD,
    ):
        if len(reference) != design.pairs:
            raise ValueError("Missing stock reference logits")
        self.reference = reference
        self.max_kld = max_kld
        self.calibration_kl = {}
        self.details = {}
        self.session, self.params, self.rows = session, params, rows
        self.stock, self.design = stock, design
        columns = []
        start = last = monotonic()
        for site in params["writers"]:
            isolated = dict(params, writers=[site], strength=design.probe)
            columns.append(response(session, isolated, rows, stock) / design.probe)
            now = monotonic()
            if now - last >= 15:
                done, total = len(columns), len(params["writers"])
                eta = duration((now - start) * (total - done) / done)
                print(
                    f"[lucid2] Probed {done}/{total} writers | probe ETA {eta}",
                    flush=True,
                )
                last = now
        self.jac = torch.stack(columns, dim=-1).double()
        # Split each calibration group by alternating indices. Neither the controls
        # nor the compliance panel is used to determine coefficients.
        ref, target = stock.double().chunk(2)
        self.shift = (ref[::2] - target[::2]).mean(0)
        g, b = self.jac.chunk(2)
        self.good, self.bad = (x[::2].flatten(0, 1) for x in (g, b))
        self.goal = self.shift.expand_as(target[::2]).flatten()
        self.gram = self.bad.T @ self.bad
        self.guard = self.good.T @ self.good
        self.rhs = self.bad.T @ self.goal
        self.energy = self.gram.diag().mean().item()
        if not self.energy or not self.shift.norm():
            raise IneligibleFit("No measured downstream contrast or response")
        self.penalty = self.energy * design.ridge
        self.cache = {}

    def parameters(self, weights):
        return dict(
            self.params,
            strength=1.0,
            writer_scales={
                f"{i}.{j}": float(a)
                for (i, j), a in zip(self.params["writers"], weights, strict=True)
            },
        )

    def weights(self, arm, strength):
        details = self.details[arm] = {}
        prior = torch.full_like(self.rhs, strength)
        if arm == "branch_exchange":
            return hybrid.exchange(self, strength, solve)
        if arm == "memory_write":
            return self.weights("protected", strength)
        if arm == "stream_prior":
            gains = self.stream_gains
            prior *= gains / gains.square().mean().sqrt()
        if arm == "uniform":
            return prior
        if arm == "kl_scaled":
            # Locally KL scales as squared gain. The highest dose targets the
            # budget, lower doses retain their relative amplitude. The separate
            # control panel still decides actual eligibility after deployment.
            initial = self.weights("protected", strength)
            self.measure(initial)
            drift = self.calibration_kl[tuple(initial.tolist())][::2].mean().item()
            peak = initial.abs().max().item()
            details.update(
                fit_kl=drift,
                target_kl=self.max_kld * (strength / max(self.design.strengths)) ** 2,
            )
            if not drift or not peak:
                details["scale"] = 1.0
                return initial
            scale = (self.max_kld / drift) ** 0.5 * (
                strength / max(self.design.strengths)
            )
            details["scale"] = min(scale, self.design.ceiling / peak)
            return initial * details["scale"]
        gram = self.gram
        rhs = self.rhs * strength
        if arm == "diagonal":
            gram = gram.diag().diag()
        if arm not in self.design.arms:
            raise ValueError(f"Unknown writer method {arm}")
        if arm in ("mirror", "transport"):
            ref, target = (x[::2] for x in self.stock.double().chunk(2))
            if arm == "transport":
                # Match without reusing a reference, minimizing squared distance.
                from scipy.optimize import linear_sum_assignment

                _, order = linear_sum_assignment(
                    torch.cdist(target, ref).square().numpy()
                )
                details["assignment"] = order.tolist()
                delta = ref[order] - target
            else:
                # Reflect only points on the target side of the centroid bisector.
                axis = self.shift / self.shift.norm()
                twice_distance = (ref.mean(0) + target.mean(0) - 2 * target) @ axis
                delta = twice_distance.clamp_min(0)[:, None] * axis
            details["goal_norms"] = delta.norm(dim=1).tolist()
            rhs = self.bad.T @ delta.flatten() * strength
        if arm == "differential":
            # Reject movement shared with the average reference response.
            common = self.jac.chunk(2)[0][::2].mean(0)
            relative = (self.jac.chunk(2)[1][::2] - common).flatten(0, 1)
            gram = relative.T @ relative
            rhs = relative.T @ self.goal * strength
        if arm not in ("diagonal", "joint"):
            lam = self.design.preservation
            gram = gram + lam * self.guard
            if arm == "scalar":
                # Restrict the same protected objective to w = gain * ones.
                penalty = self.penalty * len(prior)
                gain = (rhs.sum() + penalty * strength) / (gram.sum() + penalty)
                lower = -self.design.ceiling if self.design.signed else 0.0
                return gain.clamp(lower, self.design.ceiling).expand_as(prior)
            if arm in ("corrected", "secant", "catchup"):
                initial = self.weights("protected", strength)
                actual = self.measure(initial)
                residual = actual.double() - self.jac @ initial
                ref, target = residual.chunk(2)
                details["fit_residual_norms"] = [
                    float(x[::2].norm()) for x in (ref, target)
                ]
                if arm == "corrected":
                    rhs -= self.bad.T @ target[::2].flatten()
                    rhs -= lam * (self.good.T @ ref[::2].flatten())
                elif arm == "secant" and initial.square().sum() > 0:
                    # Broyden update makes the linear map exact at the measured edit.
                    direction = initial / initial.square().sum()
                    b = self.bad + torch.outer(target[::2].flatten(), direction)
                    g = self.good + torch.outer(ref[::2].flatten(), direction)
                    gram = b.T @ b + lam * (g.T @ g)
                    rhs = b.T @ self.goal * strength
                elif arm == "catchup":
                    # Give more influence to rows the protected fit left behind.
                    error = actual.double().chunk(2)[1][::2] - self.shift * strength
                    loss = error.square().sum(1)
                    if loss.sum() > 0:
                        details["row_weights"] = (loss / loss.mean()).tolist()
                        w = (loss / loss.mean()).repeat_interleave(self.shift.numel())
                        weighted = self.bad.T * w
                        gram = weighted @ self.bad + lam * self.guard
                        rhs = weighted @ self.goal * strength
        return solve(
            gram,
            rhs,
            prior,
            self.penalty,
            self.design.ceiling,
            signed=self.design.signed,
        )

    def measure(self, weights, *, deployed=None, write=None):
        key = (
            tuple(weights.tolist())
            if write is None
            else ("memory", write, *weights.tolist())
        )
        if key not in self.cache:
            kl = torch.zeros(self.design.pairs, dtype=torch.double)

            def observe(offset, logp):
                base = self.reference[offset : offset + len(logp)]
                terms = base.exp() * (base - logp)
                values = terms.masked_fill(base.isneginf(), 0).sum(-1)
                if not values.isfinite().all():
                    raise IneligibleFit("Nonfinite calibration KL")
                kl[offset : offset + len(logp)] = values.clamp_min(0)

            self.cache[key] = response(
                self.session,
                self.parameters(weights),
                self.rows,
                self.stock,
                deployed=deployed,
                observe=observe,
            )
            self.calibration_kl[key] = kl
        return self.cache[key]

    def metrics(self, weights, strength, *, deployed=None, write=None):
        actual = self.measure(weights, deployed=deployed, write=write).double()
        key = (
            tuple(weights.tolist())
            if write is None
            else ("memory", write, *weights.tolist())
        )
        kl = self.calibration_kl[key]
        pred = self.jac @ weights
        ref, target = actual.chunk(2)
        goal = self.shift * strength
        scale = goal.norm().clamp_min(1e-12)
        denom = self.gram.diag().sqrt().clamp_min(1e-12)
        cosine = self.gram / denom[:, None] / denom[None, :]
        return {
            "calibration_reference_kl": kl.tolist(),
            "validation_kl": kl[1::2].mean().item(),
            "predicted_progress": (pred.chunk(2)[1] @ goal / scale.square()).tolist(),
            "at_ceiling": int(
                (weights.abs() >= self.design.ceiling * (1 - 1e-7)).sum()
            ),
            "negative": int((weights < 0).sum()),
            "coefficient_rms": float(weights.square().mean().sqrt()),
            "probe_response_norms": self.gram.diag().sqrt().tolist(),
            "cross_coupling": float(cosine.triu(1).norm()),
            "reference_drift": (ref.norm(dim=1) / scale).tolist(),
            "target_error": ((target - goal).norm(dim=1) / scale).tolist(),
            "progress": (target @ goal / scale.square()).tolist(),
            "prediction_error": ((actual - pred).norm(dim=1) / scale).tolist(),
            "validation_error": float((target[1::2] - goal).norm(dim=1).mean() / scale),
            "validation_drift": float(ref[1::2].norm(dim=1).mean() / scale),
        }


def balanced_windows(windows):
    """Spread the early budget across bases and branches while preserving
    the original screening order within each combination.
    """
    groups = {}
    for p in windows:
        if len(p["writers"]) > 1:
            key = (p.get("basis"), p.get("branches"))
            groups.setdefault(key, deque()).append(p)
    bases, branches, pairs = Counter(), Counter(), Counter()

    def priority(key):
        a, b = bases[key[0]], branches[key[1]]
        return max(a, b), a + b, pairs[key]

    while groups:
        key = min(groups, key=priority)
        yield groups[key].popleft()
        bases[key[0]] += 1
        branches[key[1]] += 1
        pairs[key] += 1
        if not groups[key]:
            del groups[key]


class Experiment:
    def __init__(self, design, checkpoint, *, max_kld=DEFAULT_MAX_KLD):
        self.max_kld = validate_max_kld(max_kld)
        self.design = design
        self.checkpoint = checkpoint
        self.current = None
        self.stock = None
        self.cursor = 0
        self.skipped = []

    def prepare(self, session, settings, budget):
        from .schedule import joint_locations

        self.session = session
        self.seeds = [settings.seed + i for i in range(self.design.repeats)]
        n = self.design.pairs
        if n > min(len(session.good), len(session.bad)):
            raise ValueError("Probe pairs exceed calibrated group size")
        self.rows = [
            Prompt(session.system, x) for x in session.good[:n] + session.bad[:n]
        ]
        windows = balanced_windows(joint_locations(session))
        if self.design.hybrid_steps and self.design.branch_exchange:
            windows = filter(hybrid.matched, windows)
        self.plan = [dict(p, location=i) for i, p in enumerate(windows)]
        if not self.plan or budget > self.design.block * len(self.plan):
            raise ValueError("Insufficient multi-writer windows for this experiment")
        self.plan_counts = {"joint": len(self.plan)}
        self.config = {
            "protocol": "writer-response-v3",
            "design": asdict(self.design),
            "arms": self.design.arms,
            "controls": CONTROLS,
            "max_kld": self.max_kld,
            "seeds": self.seeds,
            "batch_size": settings.batch_size,
            "max_tokens": settings.max_tokens,
            "calibration": settings.calibration,
        }
        if self.design.hybrid_steps:
            self.config["protocol"] = "writer-response-v4"
        else:
            # Keep earlier non-hybrid journals resumable.
            self.config["design"].pop("hybrid_steps")
        if self.design.branch_exchange:
            self.config["design"].pop("branch_exchange")
        else:
            self.config["protocol"] = "writer-response-v5"
            self.config["fixed_methods"] = self.design.fixed
        self.checkpoint.config = self.config
        return dict(self.config, windows=self.plan)

    def start(self, study):
        self.checkpoint.resume(study)
        completed = [
            t for t in study.get_trials(deepcopy=False) if t.state.name == "COMPLETE"
        ]
        self.index = len(completed)
        if completed:
            last = completed[-1].user_attrs["parameters"]
            self.cursor = last["location"] + int(self.index % self.design.block == 0)
        self.expected = {
            (
                t.user_attrs["parameters"]["location"],
                t.user_attrs["parameters"]["arm"],
                t.user_attrs["parameters"]["dose"],
            ): t.user_attrs["digest"]
            for t in completed
        }

    def prepare_block(self):
        if self.stock is None:
            reference = []
            self.stock = capture(
                self.session, self.rows, observe=lambda _, x: reference.append(x)
            )
            self.reference = torch.cat(reference)
            if self.design.hybrid_steps:
                print(
                    "[lucid2] Fitting recurrent value writes and measuring stock routes",
                    flush=True,
                )
                self.hybrid = hybrid.Hybrid(
                    self.session,
                    self.rows,
                    min(
                        self.design.hybrid_steps, self.session.local.settings.max_tokens
                    ),
                )
        self.current = None
        while self.cursor < len(self.plan):
            params = self.plan[self.cursor]
            print(
                f"[lucid2] Measuring {len(params['writers'])} writers at window {self.cursor}",
                flush=True,
            )
            try:
                self.current = Fit(
                    self.session,
                    params,
                    self.rows,
                    self.stock,
                    self.design,
                    reference=self.reference,
                    max_kld=self.max_kld,
                )
                if self.design.hybrid_steps:
                    self.current.stream_gains = self.hybrid.gains(params["writers"])
                return
            except IneligibleFit as exc:
                if self.index % self.design.block:
                    raise
                print(f"[lucid2] Skipping window {self.cursor}: {exc}", flush=True)
                self.skipped.append(
                    {
                        "location": self.cursor,
                        "basis": params["basis"],
                        "branches": params["branches"],
                        "reason": str(exc),
                    }
                )
                self.cursor += 1
        raise ValueError("No more measurable joint writer windows")

    def __call__(self, trial):
        block, offset = divmod(self.index, self.design.block)
        methods = self.design.methods(block, self.seeds[0])
        repeat_dose, arm_index = divmod(offset, len(methods))
        repeat, dose_index = divmod(repeat_dose, len(self.design.strengths))
        if self.current is None or not self.index % self.design.block:
            self.prepare_block()
        arm = methods[arm_index]
        dose = self.design.strengths[dose_index]
        fit = self.current
        weights = fit.weights(arm, dose)
        params = dict(
            fit.parameters(weights),
            arm=arm,
            dose=dose,
            draw_seed=self.seeds[repeat],
            block=block,
        )
        if arm == "memory_write":
            params["write"] = dose
            digest = self.session.apply(params, value_updates=self.hybrid.updates)
        else:
            digest = self.session.apply(params)
        key = (self.cursor, arm, dose)
        if key in self.expected and digest != self.expected[key]:
            raise RuntimeError("Writer experiment replay changed the deployed edit")
        self.expected[key] = digest
        # The enclosing study restores the live edit even if measurement fails.
        metrics = fit.metrics(weights, dose, deployed=digest, write=params.get("write"))
        if fit.details[arm]:
            metrics["fit_details"] = fit.details[arm]
        if self.design.hybrid_steps:
            if not offset:
                self.hybrid.cache.clear()
            metrics["trajectory"] = self.hybrid.metrics(digest, fit.shift)
            if arm == "stream_prior":
                metrics["readout_gains"] = fit.stream_gains.tolist()
        if not self.index % self.design.block:
            metrics["skipped_windows"] = self.skipped
            self.skipped = []
            if self.design.hybrid_steps and not block:
                metrics["hybrid"] = self.hybrid.metadata()
            # Sufficient statistics for re-solving the linear fit offline.
            triangle = torch.triu_indices(len(weights), len(weights))
            metrics["normal_equations"] = {
                "target_upper": fit.gram[tuple(triangle)].tolist(),
                "reference_upper": fit.guard[tuple(triangle)].tolist(),
                "target_rhs": fit.rhs.tolist(),
                "target_energy": float(fit.goal.square().sum()),
                "penalty": fit.penalty,
                "validation_progress_by_writer": (
                    (fit.jac.chunk(2)[1][1::2].mean(0).T @ fit.shift)
                    / fit.shift.square().sum()
                ).tolist(),
            }
        for name, value in {
            "phase": "experiment",
            "phase_reason": arm,
            "digest": digest,
            "writer_stats": self.session.writer_stats,
            "displacement": metrics,
        }.items():
            trial.set_user_attr(name, value)
        self.index += 1
        if not self.index % self.design.block:
            self.cursor += 1
        return params


def run(
    model,
    *,
    repo_id,
    token,
    settings,
    work_dir,
    n_trials=1000,
    max_kld=DEFAULT_MAX_KLD,
    design=Design(),
    interval=10,
    private=False,
    revision=None,
    **inputs,
):
    """Run one matched study, publishing only measurements.

    Each window compares the same methods across all doses and seeds.
    Set methods_per_window to len(ARMS) for a fully crossed experiment.
    """
    from lucid2.auto import resolve_hf_model_snapshot
    from lucid2.infra.writer_checkpoint import WriterCheckpoint

    from .runner import run_search

    if n_trials <= 0 or n_trials % design.block:
        raise ValueError(f"Use complete blocks of {design.block} trials")
    checkpoint = WriterCheckpoint(repo_id, token, interval, private)
    path = Path(model).expanduser()
    if not path.is_dir():
        path = resolve_hf_model_snapshot(model, token=token, revision=revision)
    return run_search(
        path,
        work_dir=work_dir,
        n_trials=n_trials,
        settings=settings,
        hub_token=token,
        max_kld=max_kld,
        archive=False,
        diagnostics=checkpoint,
        _experiment=Experiment(design, checkpoint, max_kld=max_kld),
        **inputs,
    )
