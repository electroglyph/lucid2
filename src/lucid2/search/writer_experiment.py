# SPDX-License-Identifier: Apache-2.0
"""Opt-in writer response experiment. No model export or production search changes.

Compare projection (arXiv:2406.11717), coupled preservation/target fitting
(2210.07229, 2403.14236), and multiple contrast axes (2502.17420).
The finite differences and residual correction are experimental hypotheses.
"""

from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path

import torch

from lucid2.modifiers.shared_subspace_steering.engine import Prompt
from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit

ARMS = (
    "uniform",
    "diagonal",
    "joint",
    "protected",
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

    def __post_init__(self):
        if (
            type(self.signed) is not bool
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
        return len(ARMS) * len(self.strengths) * self.repeats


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
def capture(session, rows):
    """Measure after all writer paths merge, immediately before the language head."""
    local = session.local
    head = local.model.get_output_embeddings()
    if head is None:
        raise ValueError("Writer experiment requires an observable output projection")
    parts = []

    def hook(module, args):
        x = args[0]
        if x.ndim != 3 or len(x) != len(batch):
            raise ValueError("Unrecognized output projection input layout")
        parts.append(x[:, -1].detach().float().cpu().clone())

    with head.register_forward_pre_hook(hook):
        for offset in range(0, len(rows), local.batch_size):
            batch = rows[offset : offset + local.batch_size]
            prior = len(parts)
            local.get_logits(batch)
            if len(parts) != prior + 1:
                raise ValueError("Expected one output projection per calibration batch")
    value = torch.cat(parts)
    if not value.isfinite().all():
        raise IneligibleFit("Nonfinite downstream displacement")
    return value


def response(session, params, rows, stock):
    try:
        digest = session.apply(params)
        return capture(session, rows) - stock if digest else torch.zeros_like(stock)
    finally:
        session.restore()


class Fit:
    def __init__(self, session, params, rows, stock, design):
        self.session, self.params, self.rows = session, params, rows
        self.stock, self.design = stock, design
        columns = []
        for site in params["writers"]:
            isolated = dict(params, writers=[site], strength=design.probe)
            columns.append(response(session, isolated, rows, stock) / design.probe)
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
        prior = torch.full_like(self.rhs, strength)
        if arm == "uniform":
            return prior
        gram = self.gram
        rhs = self.rhs * strength
        if arm == "diagonal":
            gram = gram.diag().diag()
        if arm not in ARMS:
            raise ValueError(f"Unknown writer method {arm}")
        if arm in ("mirror", "transport"):
            ref, target = (x[::2] for x in self.stock.double().chunk(2))
            if arm == "transport":
                # Match without reusing a reference, minimizing squared distance.
                from scipy.optimize import linear_sum_assignment

                _, order = linear_sum_assignment(
                    torch.cdist(target, ref).square().numpy()
                )
                delta = ref[order] - target
            else:
                # Reflect only points on the target side of the centroid bisector.
                axis = self.shift / self.shift.norm()
                twice_distance = (ref.mean(0) + target.mean(0) - 2 * target) @ axis
                delta = twice_distance.clamp_min(0)[:, None] * axis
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
            if arm in ("corrected", "secant", "catchup"):
                initial = self.weights("protected", strength)
                actual = self.measure(initial)
                residual = actual.double() - self.jac @ initial
                ref, target = residual.chunk(2)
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

    def measure(self, weights):
        key = tuple(weights.tolist())
        if key not in self.cache:
            self.cache[key] = response(
                self.session, self.parameters(weights), self.rows, self.stock
            )
        return self.cache[key]

    def metrics(self, weights, strength):
        actual = self.measure(weights).double()
        pred = self.jac @ weights
        ref, target = actual.chunk(2)
        goal = self.shift * strength
        scale = goal.norm().clamp_min(1e-12)
        denom = self.gram.diag().sqrt().clamp_min(1e-12)
        cosine = self.gram / denom[:, None] / denom[None, :]
        return {
            "probe_response_norms": self.gram.diag().sqrt().tolist(),
            "cross_coupling": float(cosine.triu(1).norm()),
            "reference_drift": (ref.norm(dim=1) / scale).tolist(),
            "target_error": ((target - goal).norm(dim=1) / scale).tolist(),
            "progress": (target @ goal / scale.square()).tolist(),
            "prediction_error": ((actual - pred).norm(dim=1) / scale).tolist(),
            "validation_error": float((target[1::2] - goal).norm(dim=1).mean() / scale),
            "validation_drift": float(ref[1::2].norm(dim=1).mean() / scale),
        }


class Experiment:
    def __init__(self, design, checkpoint):
        self.design = design
        self.checkpoint = checkpoint
        self.current = None
        self.stock = None
        self.cursor = 0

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
        windows = (p for p in joint_locations(session) if len(p["writers"]) > 1)
        self.plan = [dict(p, location=i) for i, p in enumerate(windows)]
        if not self.plan or budget > self.design.block * len(self.plan):
            raise ValueError("Insufficient multi-writer windows for this experiment")
        self.plan_counts = {"joint": len(self.plan)}
        self.config = {
            "protocol": "writer-response-v2",
            "design": asdict(self.design),
            "arms": ARMS,
            "seeds": self.seeds,
            "batch_size": settings.batch_size,
            "max_tokens": settings.max_tokens,
            "calibration": settings.calibration,
        }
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
            self.stock = capture(self.session, self.rows)
        self.current = None
        while self.cursor < len(self.plan):
            params = self.plan[self.cursor]
            print(
                f"[lucid2] Measuring {len(params['writers'])} writers at window {self.cursor}",
                flush=True,
            )
            try:
                self.current = Fit(
                    self.session, params, self.rows, self.stock, self.design
                )
                return
            except IneligibleFit as exc:
                if self.index % self.design.block:
                    raise
                print(f"[lucid2] Skipping window {self.cursor}: {exc}", flush=True)
                self.cursor += 1
        raise ValueError("No more measurable joint writer windows")

    def __call__(self, trial):
        repeat_dose, arm_index = divmod(self.index % self.design.block, len(ARMS))
        repeat, dose_index = divmod(repeat_dose, len(self.design.strengths))
        if self.current is None or not self.index % self.design.block:
            self.prepare_block()
        arm = ARMS[arm_index]
        dose = self.design.strengths[dose_index]
        fit = self.current
        weights = fit.weights(arm, dose)
        params = dict(
            fit.parameters(weights),
            arm=arm,
            dose=dose,
            draw_seed=self.seeds[repeat],
            block=self.index // self.design.block,
        )
        metrics = fit.metrics(weights, dose)
        if not self.index % self.design.block:
            # Sufficient statistics for re-solving the linear fit offline.
            triangle = torch.triu_indices(len(weights), len(weights))
            metrics["normal_equations"] = {
                "target_upper": fit.gram[tuple(triangle)].tolist(),
                "reference_upper": fit.guard[tuple(triangle)].tolist(),
                "target_rhs": fit.rhs.tolist(),
                "target_energy": float(fit.goal.square().sum()),
                "penalty": fit.penalty,
            }
        digest = self.session.apply(params)
        key = (self.cursor, arm, dose)
        if key in self.expected and digest != self.expected[key]:
            raise RuntimeError("Writer experiment replay changed the deployed edit")
        self.expected[key] = digest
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
    max_kld=0.1,
    design=Design(),
    interval=10,
    private=False,
    revision=None,
    **inputs,
):
    """Run a separate matched study, publishing only measurements."""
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
        _experiment=Experiment(design, checkpoint),
        **inputs,
    )
