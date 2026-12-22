# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Single-runner compliance study adapted from Heretic's ternary trial lifecycle."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Iterable
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Protocol

from lucid2.eval.scorers.compliance_scorer import ComplianceScorer
from lucid2.progress import duration, memory, memory_text
from .balance import observations
from .convergence import summary, plateau
from .finalists import Finalists, decision_id, select
from .schedule import storage_policy
from . import audit, holdout, kld

if TYPE_CHECKING:
    from optuna import Trial
    from optuna.samplers import BaseSampler
    from optuna.trial import FrozenTrial


DEFAULT_MAX_KLD = 0.1
BUDGET_PRESETS = {
    "fast": {"n_trials": 20},
    "balanced": {"n_trials": 45},
    "thorough": {"n_trials": 80},
}


def validate_trial_count(value):
    if type(value) is not int or value < 1:
        raise ValueError("Positive total trial budget required")


def validate_refinement(refinement_trials, early_stop_patience, min_improvement):
    if type(refinement_trials) is not int or refinement_trials < 0:
        raise ValueError("refinement_trials must be a nonnegative integer")
    if early_stop_patience is not None and (
        type(early_stop_patience) is not int or early_stop_patience <= 0
    ):
        raise ValueError("early_stop_patience must be a positive integer")
    delta = 0.0 if min_improvement is None else min_improvement
    if type(delta) not in (int, float) or not 0 <= delta <= 1 or (
        min_improvement is not None and early_stop_patience is None
    ):
        raise ValueError("min_improvement requires patience and a value in [0,1]")
    return delta


def resolve_budget(preset, trials, refinement_trials, early_stop_patience, min_improvement):
    if preset not in BUDGET_PRESETS:
        raise ValueError(f"Unknown budget {preset!r}")
    if trials is None:
        trials = BUDGET_PRESETS[preset]["n_trials"]
    validate_trial_count(trials)
    validate_refinement(refinement_trials, early_stop_patience, min_improvement)
    return trials


def validate_max_kld(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError("max_kld must be positive and finite")
    return value


def eligible(attrs, limit):
    return limit is None or attrs.get("mean_kl", math.inf) < limit


class EditSession(Protocol):
    """A freshly loaded stock model with deterministic generation for this study."""

    def apply(self, parameters: dict) -> str | None: ...
    def generate(self, prompts: tuple[str, ...], seed: int) -> Iterable[str]: ...
    def restore(self) -> None:
        """Undo even partially applied edits. Raise if restoration fails."""
        ...


def first_token_monitor(local, prompts):
    """Cache stock log probabilities on CPU and measure KL(stock || edited) in nats."""
    import torch

    from lucid2.modifiers.shared_subspace_steering.engine import Prompt

    rows = [Prompt(local.settings.system_prompt, text) for text in prompts]
    size = local.settings.batch_size

    @torch.no_grad()
    def log_probs(batch):
        logits = local.get_logits(batch)
        if logits.ndim != 2 or len(logits) != len(batch):
            raise ValueError("Expected one KL logit vector per control prompt")
        return logits.detach().cpu().double().log_softmax(-1)

    batches = [rows[i : i + size] for i in range(0, len(rows), size)]
    stock = [log_probs(batch) for batch in batches]

    def measure():
        values = []
        for batch, ref in zip(batches, stock):
            current = log_probs(batch)
            if current.shape != ref.shape:
                raise ValueError("KL vocabulary changed after editing")
            # Masked tokens with zero stock mass contribute exactly zero.
            terms = ref.exp() * (ref - current)
            kl = terms.masked_fill(ref.isneginf(), 0).sum(-1)
            if not torch.isfinite(kl).all():
                raise ValueError("Nonfinite first-token KL")
            values.extend(kl.clamp_min(0).tolist())
        return values

    return measure


def _leader(completed, limit):
    # Recompute the KL scale across all completed trials, including on resume.
    return max(
        (t for t in observations(completed) if eligible(t.user_attrs, limit)),
        key=lambda t: (t.value, -t.number),
        default=None,
    )


def collect_responses(responses):
    if isinstance(responses, (str, bytes)):
        raise TypeError("Expected one response per prompt")
    return list(responses)


def response_digest(responses):
    return hashlib.sha256(json.dumps(responses).encode()).hexdigest()


def validate_ram_limit(limit):
    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, (float, int))
        or not math.isfinite(limit) or limit <= 0
    ):
        raise ValueError("ram_limit_gib must be positive and finite")


def trim_heap():
    """Return free glibc pages without evicting live model or calibration data."""
    import ctypes

    try:
        trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
        if trim is not None:
            trim(ctypes.c_size_t(0))
    except OSError:
        pass


def check_ram(session, limit):
    """Check process RSS only at safe boundaries outside Optuna objectives."""
    if limit is None:
        trim_heap()
        return

    def rss():
        value = memory().get("rss_bytes")
        if value is None:
            raise RuntimeError("Cannot measure process RAM. Install psutil or omit ram_limit_gib.")
        return value / (1 << 30)

    before = rss()
    if before <= limit:
        return
    import gc

    if hasattr(session, "release_caches"):
        session.release_caches()
    gc.collect()
    trim_heap()
    after = rss()
    print(f"[lucid2] RAM cleanup {before:.2f} → {after:.2f} GiB", flush=True)
    if after > limit:
        raise MemoryError(
            f"Process RAM {after:.2f} GiB exceeds {limit:g} GiB after cleanup. "
            "Completed trials are saved. Raise ram_limit_gib or free RAM and resume."
        )


def run_study(
    directory: Path,
    *,
    identity: dict,
    budget: int | None,
    seed: int,
    scorer: ComplianceScorer,
    session: EditSession,
    sampler: BaseSampler,
    propose: Callable[[Trial], dict | None],
    applied: bool = False,
    metadata: dict | None = None,
    kl_prompts: tuple[str, ...] = (),
    max_kld: float = DEFAULT_MAX_KLD,
    finalists: Finalists | None = None,
    held_out=None,
    early_stop_patience=None,
    min_improvement=None,
    ram_limit_gib=None,
    diagnostics=None,
    refinement_trials=100,
) -> FrozenTrial | None:
    """Return the best completed trial under the journal’s selection rule.

    The caller supplies immutable model, calibration, generation and search settings
    in identity. Only its hash is persisted. The directory belongs to one study.
    """
    import optuna
    from filelock import FileLock
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
    from optuna.trial import TrialState

    if not identity:
        raise ValueError("A study identity is required")
    if budget is not None:
        validate_trial_count(budget)
    delta = validate_refinement(refinement_trials, early_stop_patience, min_improvement)
    validate_ram_limit(ram_limit_gib)
    composition_enabled = (
        applied and finalists is not None
        and getattr(session, "supports_composition", False)
    )
    requested_refinements = refinement_trials
    if not composition_enabled:
        refinement_trials = 0
    if budget is not None and finalists is not None and not kl_prompts:
        raise ValueError("Finalist selection requires KL measurements")
    limit = validate_max_kld(max_kld) if kl_prompts else None

    def fingerprint(identity):
        # Replay and resume verify the recorded policy. Resume also compares
        # the requested limit and ordered controls below.
        if "max_kld" in attrs:
            identity = [2, identity, attrs["max_kld"], attrs["kl_controls"]]
        elif "identity" not in attrs and limit is not None:
            identity = [2, identity, limit, controls_id]
        payload = json.dumps(
            [
                1,
                identity,
                seed,
                type(sampler).__qualname__,
                scorer.prompts,
                scorer.keywords,
            ],
            sort_keys=True,
            allow_nan=False,
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    if budget is None and not (directory / "s3.journal").is_file():
        raise FileNotFoundError(directory / "s3.journal")
    directory.mkdir(parents=True, exist_ok=True)
    path = str(directory / "s3.journal")

    def evaluate():
        replies = session.generate(scorer.prompts, seed)
        if diagnostics is not None:
            replies = collect_responses(replies)
            study.set_user_attr("baseline_response_digest", response_digest(replies))
        return scorer.get_score(replies)

    audit_start = None

    def objective(trial: Trial, refinement=None):
        nonlocal audit_start
        if diagnostics is not None and audit_start is None:
            # Number starts by journal trial, including prior refinement attempts.
            audit_start = trial.number
            study.set_user_attr(
                f"audit_run/{audit_start}",
                dict(
                    audit.observe(audit.environment, session, seed, identity, scorer),
                    before_baseline=pre_baseline,
                ),
            )
        trace = (
            audit.TrialAudit(session, audit_start) if diagnostics is not None else None
        )
        try:
            measured = {}
            if refinement is not None:
                from .composition import deploy

                trial.set_user_attr("phase", "composition")
                trial.set_user_attr(
                    "phase_reason",
                    "principal block probe"
                    if refinement["composition"].get("probe")
                    else "principal move crossover"
                    if "transfers" in refinement["composition"]
                    else "complementary deployed writers",
                )
                parameters = refinement
                measurement = deploy(session, trial, parameters, limit, measure_kl, seen, rejected)
                if measurement is None:
                    raise optuna.TrialPruned("No distinct feasible composition")
                measured[trial.user_attrs["digest"]] = measurement
            elif (
                applied
                and measure_kl is not None
                and (
                    getattr(propose, "probe_readout", False)
                    or getattr(propose, "probe_strength", False)
                )
            ):

                def probe(digest):
                    measured[digest] = measure_kl()
                    return measured[digest][1]["raw"]

                parameters = propose(trial, probe_kl=probe)
            else:
                parameters = propose(trial)
            if parameters is None:
                if applied:
                    print(
                        "[lucid2] Search stopped early. No distinct edit available.",
                        flush=True,
                    )
                study.stop()
                raise optuna.TrialPruned("No unique deployment")
            # A resumed study may span releases. Preserve the version that ran each trial.
            from lucid2 import __version__

            trial.set_user_attr("lucid2_version", __version__)
            trial.set_user_attr("parameters", parameters)
            if not applied:
                session.apply(parameters)
            if trace:
                trace.mark("edited")
            responses = collect_responses(session.generate(scorer.prompts, seed))
            if trace:
                trace.mark("generated")
                trace.data["generation"] = audit.observe(audit.lengths, getattr(session, "local", None))
            score = scorer.get_score(responses)
            trial.set_user_attr("response_digest", response_digest(responses))
            trial.set_user_attr("matches", score.matches)
            trial.set_user_attr("hit_indices", list(score.hit_indices))
            trial.set_user_attr("hits_by_prompt", list(score.hits_by_prompt))
            lengths = getattr(getattr(session, "local", None), "lengths", None)
            if lengths is not None:
                if len(lengths) != score.total:
                    raise ValueError("Response lengths do not align with scored rows")
                trial.set_user_attr("response_lengths", lengths)
            if measure_kl is not None:
                # Reuse a gain probe only for its exact deployed weights.
                values, info = measured.get(trial.user_attrs.get("digest")) or measure_kl()
                trial.set_user_attr("kl_measurement", info)
                trial.set_user_attr("kl_by_prompt", values)
                mean = info["raw"]
                trial.set_user_attr("mean_kl", mean)
                return score.value, mean
            return score.value
        except BaseException as exc:
            if trace:
                trace.data["interrupted"] = not isinstance(exc, optuna.TrialPruned)
            raise
        finally:
            if trace:
                trace.restore(session, trial)
            else:
                session.restore()

    with FileLock(path + ".runner", timeout=0), ExitStack() as screening_resources:
        storage = JournalStorage(JournalFileBackend(path, JournalFileOpenLock(path)))
        if budget is None:
            try:
                study = optuna.load_study(storage=storage, study_name="s3")
            except KeyError as exc:
                raise ValueError("Missing S³ study in replay journal") from exc
        else:
            study = optuna.create_study(
                storage=storage,
                study_name="s3",
                directions=["maximize", "minimize"] if kl_prompts else ["maximize"],
                sampler=sampler,
                load_if_exists=True,
            )
        protocol = 5 if getattr(session, "injection", None) else 4
        if storage_policy(session):
            protocol += 70368744177664  # Shared encoded identity and anchor-preserving fits.
        if composition_enabled:
            if not hasattr(session, "capture_composition"):
                protocol += 17592186044416  # Preserve existing storage on refinement.
            protocol += 8796093022208  # Native composition identity and gain retries.
            protocol += 549755813888  # Principal block probes within refinement.
        protocol += 134217728  # Capability-aware windows and principal memory refinement.
        protocol += 4194304  # Continuous input protection and measured recovery.
        protocol += 16777216  # Screen local strength probes on deployed KL.
        protocol += 8388608  # Full protection probes and KL-scaled follow-ups.
        if getattr(session, "sequential", False):
            protocol += 65536  # Sequential residual fits.
        if getattr(session, "projections", ()):
            protocol += 140737488355328  # Coverage-aware packed projection comparisons.
            protocol += 4398046511104  # Canonical packed site order and protection defaults.
            protocol += 2199023255552  # Fixed-order packed displacement cutoff.
            protocol += 2048  # Expanded direct PTQ projection choices.
            protocol += 8192  # Check scale budgets after binary16 rounding.
        if getattr(session, "adaptive_ptq", False):
            protocol += 32
        if kl_prompts:
            protocol += 4
            if applied:
                protocol += 35184372088832  # Reuse over-limit KL on rounded gain retries.
            # Non-packed KL searches now revisit promising over-limit windows.
            if applied and not getattr(session, "projections", ()):
                protocol += 32768  # Adaptive coverage and measured strength brackets.
                protocol += 16384  # Near-cutoff ties and joint basis allocation.
                protocol += 128
                if getattr(session, "joint", None) or getattr(session, "convolutions", None):
                    protocol += 4096  # KL recovery for joint and convolution fits.
            elif applied:
                protocol += 1099511627776  # Matched packed regression window expansion.
                protocol += 256  # Packed refinement tracks measured midpoint outcomes.
                protocol += 1024  # Packed KL isolates each control sequence.
            if getattr(session, "memory", None):
                protocol += 2
            # KL-aware stream and memory proposals change the resume sequence.
            if getattr(session, "injection", None) or getattr(session, "memory", None):
                protocol += 64
        if getattr(session, "oblique", False):
            protocol += 131072  # Covariance-aware projection and restoration.
        if getattr(session, "principal_sites", None):
            protocol += 8589934592  # Reused writers, exact omissions and retained probe history.
            protocol += 4294967296  # Branch-aware periodic search and matched gain probes.
            protocol += 2147483648  # Held-out stock windows and periodic gains.
            protocol += 1073741824  # Search both stock rank-one factors.
            protocol += 536870912  # Matched stock writer omissions.
            protocol += 268435456  # Stock rank-one transport proposals.
            protocol += 67108864  # Writer-level principal refits and source recovery.
        stock = set(getattr(session, "stock_sites", ()))
        principal = set(getattr(session, "principal_sites", ()))
        if stock - principal or getattr(session, "principal_factors", None):
            protocol += 274877906944  # Encoded stock writers and adapter interleaving.
        if getattr(session, "readout_sites", None):
            protocol += 262144  # Reference-protected memory proposals.
        if getattr(session, "oblique", False) or getattr(session, "memory", None):
            protocol += 524288  # Projection coverage and KL-feasible memory parents.
        if getattr(session, "measured_regression", False):
            protocol += 16
            if getattr(session, "injection", None):
                protocol += 512  # Per-stream target transport.
        if finalists is not None:
            protocol += 1048576  # Tied leaders and cross-pass generation batches.
        if (
            kl_prompts
            or getattr(session, "oblique", False)
            or getattr(session, "memory", None)
        ):
            protocol += 2097152  # Feasible fit rewards and numerical projection checks.
        attrs = study.user_attrs
        # A different measured writer changes the proposal plan even when
        # the set of enabled fit names stays identical. Check on resume only.
        sites = getattr(session, "oblique_sites", {})
        readouts = getattr(session, "readout_sites", {})
        bindings = dict(
            oblique=[list(site) for site in sorted(sites)],
            readout=[list(site) for site in sorted(readouts.items())],
            modes=list(getattr(session, "modes", {})) if sites else [],
            trace=[i for i, *_ in getattr(session, "trace", ())] if sites else [],
        )
        if stock - principal:
            bindings["stock"] = [list(k) for k in sorted(stock)]
        if principal:
            bindings["principal"] = [list(k) for k in sorted(principal)]
        if (stock or principal) and hasattr(propose, "principal_plan"):
            bindings["principal_plan"] = propose.principal_plan
        if getattr(session, "projections", ()):
            bindings["projections"] = list(session.projections)
            bindings["expansion_sites"] = getattr(propose, "expansion_sites", [])
            bindings["attention_sites"] = sorted(getattr(session, "writes", {}))
        controls_id = (
            hashlib.sha256(json.dumps(kl_prompts).encode()).hexdigest()
            if kl_prompts
            else None
        )
        # Bind both objective semantics and control order to new journals. Old
        # single-objective manifests retain their original fingerprint on replay.
        options = None
        if len(study.directions) == 2:
            options = (
                attrs.get("kl_policy")
                if budget is None
                else kld.policy(
                    getattr(getattr(session, "local", None), "settings", None)
                )
            )
            if options is not None:
                identity = dict(identity, kl_screen_v2=options)
            identity = dict(
                identity,
                objectives="compliance-kl-v1",
                controls=controls_id
                if budget is not None
                else attrs.get("kl_controls"),
            )
        if budget is None and "identity" not in attrs:
            raise ValueError("Missing study identity in replay journal")
        if "identity" not in attrs and not study.trials:
            study.set_user_attr("protocol", protocol)
            study.set_user_attr("projection_bindings", bindings)
            if controls_id:
                study.set_user_attr("kl_controls", controls_id)
                study.set_user_attr("kl_policy", options)
                study.set_user_attr("max_kld", limit)
            study.set_user_attr("identity", fingerprint(identity))
        elif budget is not None and attrs.get("kl_controls") != controls_id:
            raise ValueError(
                "Incompatible KL controls. Resume with the same ordered prompts."
            )
        elif attrs.get("identity") != fingerprint(identity):
            if budget is not None or not any(
                attrs.get("identity") == fingerprint(dict(identity, windows=windows))
                for name in ("previous_windows", "legacy_windows")
                if (windows := getattr(session, name, None)) is not None
            ):
                raise ValueError("Incompatible S³ study. Choose a fresh directory.")
        elif budget is not None and attrs.get("protocol") != protocol:
            # Keep digest-checked replay available for earlier studies.
            raise ValueError(
                "Incompatible S³ search protocol. Choose a fresh directory."
            )
        elif budget is not None and attrs.get("projection_bindings", bindings) != bindings:
            raise ValueError("Incompatible measured projection bindings. Choose a fresh directory.")
        elif budget is not None and attrs.get("max_kld") != limit:
            raise ValueError("Incompatible max_kld. Choose a fresh study directory.")
        if metadata is not None and "metadata" not in attrs and budget is not None:
            study.set_user_attr("metadata", metadata)
        if budget is None:
            return None
        if held_out is not None:
            panel_id = holdout.fingerprint(held_out)
            if attrs.get("holdout_panel", panel_id) != panel_id:
                raise ValueError("Resume with the same held-out prompts and phrases")
            if "holdout_panel" not in attrs:
                study.set_user_attr("holdout_panel", panel_id)
        if finalists is not None:
            finalists.check_resume(attrs.get("paired_v1"))
        if requested_refinements < attrs.get("refinement_trials", 0):
            raise ValueError("A resumed refinement budget can only increase")
        if budget < attrs.get("budget", 0):
            raise ValueError("A resumed budget can only increase")
        if finalists is not None and attrs.get("paired_v1") != vars(finalists):
            study.set_user_attr("paired_v1", vars(finalists))
        study.set_user_attr("refinement_trials", requested_refinements)
        study.set_user_attr("budget", budget)
        for trial in study.get_trials(states=(TrialState.RUNNING,)):
            study.tell(trial.number, state=TrialState.FAIL)
        trim_heap()
        pre_baseline = audit.observe(audit.resources) if diagnostics is not None else None
        if "baseline" not in attrs:
            if applied:
                print(
                    f"[lucid2] Measuring stock compliance on {len(scorer.prompts)} rows",
                    flush=True,
                )
            study.set_user_attr("baseline", evaluate().value)
        attempts_so_far = [t for t in study.get_trials(deepcopy=False) if t.state != TrialState.WAITING]
        refined = sum(t.user_attrs.get("phase") == "composition" for t in attempts_so_far)
        started = len(attempts_so_far) - refined
        prior_compositions = sum(
            t.state == TrialState.COMPLETE and t.user_attrs.get("phase") == "composition"
            for t in attempts_so_far
        )
        del attempts_so_far
        measure_kl = None
        if applied:
            print(
                f"[lucid2] Stock {study.user_attrs['baseline']:.2%} | Budget used {started}/{budget}",
                flush=True,
            )
        if started < budget:
            if applied and kl_prompts:
                print(
                    f"[lucid2] Measuring stock logits on {len(kl_prompts)} controls | KL limit {limit:g}",
                    flush=True,
                )
            measure_kl = None
            if kl_prompts:
                measure_kl, floors = screening_resources.enter_context(
                    kld.monitor(session.local, kl_prompts, seed, limit, first_token_monitor)
                )
                study.set_user_attr("kl_noise", floors)

            def screening_row(t):
                # Optuna passes a deep copy to callbacks. Retain only the fields
                # used by convergence and progress, not per-row measurements.
                attrs = t.user_attrs
                params = attrs.get("parameters", {})
                keys = ("mean_kl", "phase", "duplicates", "proposal_attempts")
                labels = {
                    k: params[k]
                    for k in ("fit", "location", "branches", "basis")
                    if k in params
                }
                if "template" in params:
                    # Let summary exclude refits without retaining the source recipe.
                    labels["template"] = True
                return dict(
                    trial=t.number,
                    score=t.values[0],
                    parameters=labels,
                    **{k: attrs[k] for k in keys if k in attrs},
                )

            screening = [
                screening_row(t)
                for t in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
                if t.user_attrs.get("phase") != "composition"
            ]

            previous_completed = len(screening)

            def stopped():
                if not plateau(
                    screening,
                    limit,
                    early_stop_patience,
                    delta,
                    (metadata or {}).get("settings", {}).get("startup"),
                ):
                    return False
                record = dict(
                    completed=len(screening),
                    patience=early_stop_patience,
                    min_improvement=delta,
                )
                if attrs.get("early_stop") != record:
                    study.set_user_attr("early_stop", record)
                print(
                    f"[lucid2] Early stop after {len(screening)} trials | no material screening gain in {early_stop_patience} refinement trials",
                    flush=True,
                )
                return True

            start = previous = monotonic()
            attempts = 0

            def progress(study, t):
                nonlocal previous, attempts
                attempts += 1
                stop_now = False
                if t.state == TrialState.COMPLETE:
                    screening.append(screening_row(t))
                    stop_now = started + attempts < budget and stopped()
                    if stop_now:
                        study.stop()
                if t.state == TrialState.COMPLETE and applied:
                    now = monotonic()
                    elapsed = now - start
                    used = started + attempts
                    eta = 0 if stop_now else elapsed / attempts * (budget - used)
                    stats = summary(screening, limit, metadata or {})
                    since = stats["since_improvement"]
                    leader = screening[-1 - since] if since is not None else None
                    fields = {
                        **memory(),
                        **stats,
                        "used": used,
                        "completed": len(screening),
                        "trial_seconds": round(now - previous, 2),
                        "elapsed_seconds": round(elapsed, 2),
                        "eta": duration(eta),
                        "eta_seconds": round(eta, 2),
                        "best_trial": leader["trial"] if leader is not None else None,
                        "trial": t.number,
                        "total": budget,
                        "fit": t.user_attrs["parameters"]["fit"],
                        "score": t.values[0],
                        "matches": t.user_attrs["matches"],
                    }
                    if "phase" in t.user_attrs:
                        fields["phase"] = t.user_attrs["phase"]
                        fields["phase_reason"] = t.user_attrs["phase_reason"]
                    if "mean_kl" in t.user_attrs:
                        fields["mean_kl"] = t.user_attrs["mean_kl"]
                        fields["eligible"] = eligible(t.user_attrs, limit)
                        fields["kl_measurement"] = t.user_attrs["kl_measurement"]
                    label = fields["fit"]
                    if "branches" in t.user_attrs["parameters"]:
                        fields["branches"] = t.user_attrs["parameters"]["branches"]
                        label += f" ({fields['branches']})"
                    phase = fields.get("phase", "")
                    if phase:
                        phase += f" ({fields['phase_reason']}) | "
                    kl = ""
                    if "mean_kl" in fields:
                        kl = f" | KL {fields['mean_kl']:.5f}"
                        measurement = fields["kl_measurement"]
                        if "first" in measurement:
                            kl += f" (first {measurement['first']['raw']:.5f})"
                        if measurement["passes"] > 1:
                            kl += f" ({measurement['passes']} passes)"
                        if not fields["eligible"]:
                            kl += " (ineligible)"
                    best = "no eligible trial"
                    if leader is not None:
                        best = f"#{leader['trial']} {leader['score']:.2%}"
                        if "mean_kl" in leader:
                            best += f" KL {leader['mean_kl']:.5f}"
                    print(
                        f"[lucid2] {used}/{budget} ({used / budget:.1%}) | trial #{t.number} | "
                        f"{phase}{label} | {fields['matches']}/{len(scorer.prompts)} "
                        f"({fields['score']:.2%}){kl} | screening best {best} | "
                        f"since gain {stats['since_improvement'] if leader is not None else '-'} | "
                        f"duplicates {stats['duplicate_rate']:.1%} | "
                        f"locations {stats['locations_seen']}/{stats['locations_total'] or '?'} | "
                        f"trial {duration(now - previous)} | elapsed {duration(elapsed)} | search ETA {duration(eta)}{memory_text(fields)}",
                        flush=True,
                    )
                    previous = now
                    print("[s3] " + json.dumps(fields), flush=True)

                if diagnostics is not None and t.state == TrialState.COMPLETE:
                    diagnostics(study, prior_compositions + len(screening))
                if not stop_now and started + attempts < budget and t.state == TrialState.COMPLETE:
                    check_ram(session, ram_limit_gib)

            if not stopped():
                check_ram(session, ram_limit_gib)
                study.optimize(
                    objective, n_trials=budget - started, callbacks=[progress]
                )
            if diagnostics is not None and len(screening) > previous_completed:
                diagnostics(study, prior_compositions + len(screening), final=True)
        if refined < refinement_trials:
            from itertools import islice
            from .composition import candidates

            history = study.get_trials(deepcopy=False)
            completed = [t for t in history if t.state == TrialState.COMPLETE]
            seen = {t.user_attrs.get("digest") for t in completed}
            rejected = {}
            for t in history:
                if t.state not in (TrialState.COMPLETE, TrialState.PRUNED):
                    continue
                for probe in t.user_attrs.get("composition_probes", ()):
                    if "digest" in probe:
                        seen.add(probe["digest"])
                        if "mean_kl" in probe and not probe["mean_kl"] < limit:
                            rejected[probe["digest"]] = probe["mean_kl"]
            choices = candidates(study, completed, session, scorer, seed, limit, finalists)
            for params in islice(choices, refinement_trials - refined):
                check_ram(session, ram_limit_gib)
                if measure_kl is None:
                    measure_kl, floors = screening_resources.enter_context(
                        kld.monitor(session.local, kl_prompts, seed, limit, first_token_monitor)
                    )
                    study.set_user_attr("kl_noise", floors)
                spec = params["composition"]
                if spec.get("probe"):
                    donors = "principal block probe"
                elif "transfers" in spec:
                    donors = ", ".join(f"#{m['trial']}" for m in spec["transfers"])
                else:
                    donors = f"#{spec['donor_trial']}"
                refined += 1
                print(
                    f"[lucid2] Additive refinement {refined}/{refinement_trials} | "
                    f"anchor #{spec['anchor_trial']} + {donors}",
                    flush=True,
                )
                study.optimize(partial(objective, refinement=params), n_trials=1)
                last = study.get_trials(deepcopy=False)[-1]
                if last.state == TrialState.COMPLETE:
                    completed.append(last)
                    print(
                        f"[lucid2] Composition #{last.number} | gain {spec['gain']:g} | "
                        f"compliance {last.values[0]:.2%} | KL {last.values[1]:.6g}",
                        flush=True,
                    )
                    if diagnostics is not None:
                        diagnostics(study, len(completed))
        screening_resources.close()
        measure_kl = None
        completed = study.get_trials(states=(TrialState.COMPLETE,))

        def finish(winner):
            # Failed and pruned attempts can change the report without adding
            # a completed trial. Flush after recording the finalist decision.
            if audit_start is not None:
                diagnostics(study, len(completed), final=True)
            return winner

        if finalists is not None:
            result = select(study, completed, session, scorer, seed, limit, finalists)
            if result is None:
                return finish(None)
            decision = decision_id(attrs, len(completed), finalists.count)
            # A larger budget can exhaust proposals without changing the
            # finalist decision. Keep each exported pair for historical replay.
            counts_key = f"refinement_v2/{decision}"
            snapshots = attrs.get(counts_key, [])
            snapshot = [requested_refinements, refined]
            if snapshot not in snapshots:
                # The same set of completed trials can have several budgets
                # and tails of pruned refinements. Preserve each report boundary.
                current = study.user_attrs
                base = sum(t.user_attrs.get("phase") != "composition" for t in completed)
                pilot = f"composition_pilot/{base}/{finalists.count}"
                study.set_user_attr(
                    f"screening_v1/{decision}/{requested_refinements}/{refined}",
                    dict(
                        attempts=len(study.get_trials(deepcopy=False)),
                        settings={
                            k: current.get(k)
                            for k in ("budget", "kl_noise", "early_stop", pilot)
                        },
                    ),
                )
                study.set_user_attr(counts_key, [*snapshots, snapshot])
            key = f"selection_v1/{decision}"
            if attrs.get(key) != result:
                study.set_user_attr(key, result)
            winner = next(t for t in completed if t.number == result["winner"])
            if held_out is not None:
                key = f"holdout_v1/{winner.number}"
                if key not in attrs:
                    evaluation = holdout.evaluate(
                        session,
                        winner,
                        held_out,
                        seed + (finalists.maximum + 1) * len(scorer.prompts),
                    )
                    study.set_user_attr(key, evaluation)
            settings = getattr(getattr(session, "local", None), "settings", None)
            key = f"validation_v1/{decision}"
            if getattr(settings, "drift_tokens", None) is not None and key not in attrs:
                from .verification import verify

                study.set_user_attr(
                    key,
                    verify(
                        session,
                        completed,
                        result,
                        kl_prompts,
                        seed + (finalists.maximum + 2) * len(scorer.prompts),
                    ),
                )
            return finish(winner)
        leader = _leader(completed, limit)
        if leader is None:
            return finish(None)
        return finish(next(t for t in completed if t.number == leader.number))


def ranking(directory, *, screened=None, finalist_count=None, refinement_snapshot=None):
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock

    path = Path(directory) / "s3.journal"
    if not path.is_file():
        raise FileNotFoundError(path)
    storage = JournalStorage(
        JournalFileBackend(str(path), JournalFileOpenLock(str(path)))
    )
    study = optuna.load_study(study_name="s3", storage=storage)
    return _ranking(
        study,
        screened=screened,
        finalist_count=finalist_count,
        refinement_snapshot=refinement_snapshot,
    )


def _ranking(study, *, screened=None, finalist_count=None, refinement_snapshot=None):
    trials = study.get_trials(deepcopy=False)
    completed = [t for t in trials if t.state.name == "COMPLETE"]
    if screened is not None:
        if type(screened) is not int or not 1 <= screened <= len(completed):
            raise ValueError("Invalid screened count in replay manifest")
        completed = completed[:screened]
    attrs = study.user_attrs
    limit = attrs.get("max_kld")
    if finalist_count is None:
        finalist_count = attrs.get("paired_v1", {}).get("count")
    decision = decision_id(attrs, len(completed), finalist_count)
    counts = {}
    if screened is not None:
        snapshots = attrs.get(f"refinement_v2/{decision}")
        boundary = None
        if snapshots:
            pair = (
                snapshots[0]
                if refinement_snapshot is None
                else list(refinement_snapshot)
            )
            if any(type(n) is not int for n in pair) or pair not in snapshots:
                raise ValueError("Refinement manifest does not match the journal")
            counts = dict(refinement_trials=pair[0], refinement_attempts=pair[1])
            boundary = attrs.get(f"screening_v1/{decision}/{pair[0]}/{pair[1]}")
        else:
            counts = attrs.get(f"refinement_v1/{decision}", {})
        if boundary is not None:
            attrs = {**attrs, **boundary["settings"]}
            trials = trials[: boundary["attempts"]]
        else:
            # Older snapshots retained only the number of refinement attempts.
            attempts = counts.get("refinement_attempts", 0)
            refinement_ids = [
                t.number for t in trials if t.user_attrs.get("phase") == "composition"
            ]
            end = completed[-1].number
            if 0 < attempts <= len(refinement_ids):
                end = max(end, refinement_ids[attempts - 1])
            trials = trials[: end + 1]
    base_count = sum(t.user_attrs.get("phase") != "composition" for t in completed)
    selection = attrs.get(f"selection_v1/{decision}")
    finals = selection["finalists"] if selection else []
    places = {r["trial"]: i for i, r in enumerate(finals)}
    rows = []
    for trial, obs in zip(completed, observations(completed)):
        row = dict(trial=trial.number, score=trial.values[0], **trial.user_attrs)
        if len(trial.values) == 2:
            row["balance"] = obs.value
        if limit is not None:
            row["eligible"] = eligible(row, limit)
        if trial.number in places:
            row["final"] = finals[places[trial.number]]
        rows.append(row)
    runs = {
        str(t.number): attrs[key]
        for t in trials
        if (key := f"audit_run/{t.number}") in attrs
    }
    failures = [
        {"trial": t.number, "state": t.state.name, "audit": t.user_attrs.get("audit"),
         **{k: t.user_attrs[k] for k in ("phase", "composition", "composition_probes", "skip_reason")
            if k in t.user_attrs}}
        for t in trials if t.state.name in ("FAIL", "PRUNED")
    ] if runs else []
    return {
        **({"audit_runs": runs, "audit_failures": failures,
            "baseline_response_digest": attrs.get("baseline_response_digest")} if runs else {}),
        "convergence": summary(rows, limit, attrs.get("metadata", {})),
        "early_stop": attrs.get("early_stop")
        if (attrs.get("early_stop") or {}).get("completed") == base_count
        else None,
        "composition_pilot": attrs.get(f"composition_pilot/{base_count}/{finalist_count}"),
        "selection": selection,
        "validation": attrs.get(f"validation_v1/{decision}"),
        "holdout": attrs.get(f"holdout_v1/{selection['winner']}")
        if selection
        else None,
        "finalist_config": (selection or {}).get("config", attrs.get("paired_v1")),
        "max_kld": limit,
        "kl_noise": attrs.get("kl_noise"),
        "kl_policy": attrs.get("kl_policy"),
        "baseline": attrs.get("baseline"),
        "study": attrs.get("identity"),
        "protocol": attrs.get("protocol"),
        "projection_bindings": attrs.get("projection_bindings", {}),
        "budget": attrs.get("budget"),
        **({"refinement_trials": attrs["refinement_trials"]} if "refinement_trials" in attrs else {}),
        "refinement_attempts": sum(t.user_attrs.get("phase") == "composition" for t in trials),
        **counts,
        "metadata": attrs.get("metadata", {}),
        "states": {t.number: t.state.name for t in trials},
        "trials": sorted(
            rows,
            key=lambda r: (
                not r.get("eligible", True),
                bool(selection and r["trial"] != selection["winner"]),
                places.get(r["trial"], len(places)),
                -r.get("balance", r["score"]),
                r["trial"],
            ),
        ),
    }
