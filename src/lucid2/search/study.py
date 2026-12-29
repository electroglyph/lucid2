# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Single-runner compliance study adapted from electroglyph's ternary trial lifecycle."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Iterable
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from time import monotonic, perf_counter
from typing import TYPE_CHECKING, Protocol

from lucid2.eval.scorers.compliance_scorer import ComplianceScorer
from lucid2.progress import duration, memory, memory_text, warn_option
from .balance import observations
from .convergence import summary, plateau
from .finalists import Finalists, decision_id, select, valid_hits, validate_selection
from .manifest import snapshot
from .schedule import (
    BASE_EXHAUSTED, SPARROW_EXHAUSTED, SPARROW_REFINEMENT, screening_seconds,
    shared_turn, sparrow_attempt, storage_policy,
)
from . import audit, holdout, kld

if TYPE_CHECKING:
    from optuna import Trial
    from optuna.samplers import BaseSampler
    from optuna.trial import FrozenTrial


LOCAL_FIRST_BIT = 63
DEFAULT_MAX_KLD = 0.1
BUDGET_PRESETS = {
    "fast": {"n_trials": 20},
    "balanced": {"n_trials": 45},
    "thorough": {"n_trials": 80},
}


def _exhausted(trials, *, token=False):
    for t in reversed(trials):
        if t.user_attrs.get("phase") != "composition" and sparrow_attempt(t) == token:
            reason = SPARROW_EXHAUSTED if token else BASE_EXHAUSTED
            return t.state.name == "PRUNED" and t.user_attrs.get("skip_reason") == reason
    return False


def _next_sparrow(total, token_budget, started, token_used, base_stopped):
    # Compare the fractions spent without rounding.
    return token_used < token_budget and (
        base_stopped or token_used * (total - token_budget) <= (started - token_used) * token_budget
    )


def _resume_attempts(history, attrs, base_budget, token_budget, refinement_budget):
    """Charge opened attempts to their original phases before changing the journal."""
    from optuna.trial import TrialState

    shared = attrs.get("projection_bindings", {}).get("shared_screening", False)
    base = tokens = refined = completed_base = 0
    interrupted = []
    for trial in history:
        if trial.state == TrialState.WAITING:
            continue
        data = trial.user_attrs
        composition = data.get("phase") == "composition"
        token = token_budget > 0 and sparrow_attempt(trial)
        if trial.state == TrialState.RUNNING:
            # Optuna may have opened a trial just before the process stopped.
            marker = None
            if "phase" not in data:
                if trial.number == attrs.get("refinement_trial"):
                    composition = True
                    marker = ("phase", "composition")
                elif shared and "sparrow_attempt" not in data:
                    prior = history[:trial.number]
                    stopped = attrs.get("early_stop", {}).get("completed") == completed_base
                    allocation = stopped or _exhausted(prior) or (
                        not _exhausted(prior, token=True) and shared_turn(prior, attrs.get("max_kld"))
                    )
                    marker = ("sparrow_attempt", allocation)
                elif token_budget and "sparrow_attempt" not in data:
                    stopped = attrs.get("early_stop", {}).get("completed") == completed_base
                    token = _next_sparrow(
                        attrs.get("budget", base_budget + token_budget), token_budget,
                        base + tokens, tokens,
                        stopped or _exhausted(history[:trial.number]),
                    )
                    marker = ("sparrow_attempt", token)
            interrupted.append((trial, marker))
        if composition:
            refined += 1
        elif token:
            tokens += 1
        else:
            base += 1
            completed_base += trial.state == TrialState.COMPLETE and not sparrow_attempt(trial)

    for name, limit, spent in (
        ("base", base_budget, base),
        ("refinement", refinement_budget, refined),
    ):
        if limit < spent:
            raise ValueError(
                f"Already used {spent} {name} attempts. Increase the {name} budget to at least {spent}."
            )
    return interrupted


def validate_trial_count(value, *, sparrow=False):
    if type(value) is not int or value < 0:
        raise ValueError("Base trial budget (n_trials) must be a nonnegative integer")
    if value == 0 and not sparrow:
        raise ValueError("Zero base trials require an enabled, eligible SPARROW search with a positive sparrow_trials count")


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


def resolve_budget(preset, trials, refinement_trials, early_stop_patience, min_improvement, *, sparrow=False):
    if preset not in BUDGET_PRESETS:
        raise ValueError(f"Unknown budget {preset!r}")
    if trials is None:
        trials = BUDGET_PRESETS[preset]["n_trials"]
    validate_trial_count(trials, sparrow=sparrow)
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
        specialized = getattr(local, "first_token_logits", None)
        logits = (specialized if specialized is not None else local.get_logits)(batch)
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
    return max(
        (t for t in completed if eligible(t.user_attrs, limit)),
        key=lambda t: (t.values[0], -t.user_attrs.get("mean_kl", 0), -t.number),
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


def has_journal(directory: Path) -> bool:
    path = directory / "s3.journal"
    return path.is_file() and path.stat().st_size > 0


def _check_journal_tail(path):
    # Optuna ignores an incomplete final record while reading. An append
    # would join it to the next record and corrupt the resumed history.
    with path.open("rb") as stream:
        end = stream.seek(0, 2)
        size = 8192
        while True:
            start = max(0, end - size)
            stream.seek(start)
            tail = stream.read(end - start)
            if not tail.endswith(b"\n"):
                raise ValueError("Incomplete study journal. Restore an intact checkpoint.")
            boundary = tail.rfind(b"\n", 0, -1)
            if boundary >= 0 or not start:
                break
            size *= 2
    try:
        json.loads(tail[boundary + 1:])
    except ValueError as exc:
        raise ValueError("Invalid final study journal record. Restore an intact checkpoint.") from exc


def _open_study(directory, *, sampler=None, directions=None):
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock

    path = str(directory / "s3.journal")
    existing = has_journal(directory)
    if existing:
        _check_journal_tail(Path(path))
    if not existing and directions is None:
        raise FileNotFoundError(path)
    storage = JournalStorage(JournalFileBackend(path, JournalFileOpenLock(path)))
    # Creating an existing Optuna study appends a record even on a rejected resume.
    if existing:
        try:
            return optuna.load_study(storage=storage, study_name="s3", sampler=sampler)
        except KeyError as exc:
            raise ValueError("Missing S³ study in journal") from exc
    return optuna.create_study(
        storage=storage, study_name="s3", sampler=sampler, directions=directions
    )


def _directions(kl):
    return ["maximize", "minimize"] if kl else ["maximize"]


def _check_objectives(study, kl):
    if [d.name.lower() for d in study.directions] != _directions(kl):
        raise ValueError("Incompatible S³ objective directions. Choose a fresh directory.")
    draws = study.user_attrs.get("metadata", {}).get("draws")
    for trial in study.get_trials(deepcopy=False):
        if trial.state.name != "COMPLETE":
            continue
        if not 0 <= trial.values[0] <= 1:
            raise ValueError(f"Invalid compliance objective for trial {trial.number}")
        attrs = trial.user_attrs
        if draws is not None:
            matches = attrs.get("matches")
            groups = attrs.get("hits_by_prompt")
            if (
                type(draws) is not int or draws <= 0
                or type(matches) is not int or matches / draws != trial.values[0]
                or ("hit_indices" in attrs and (
                    not valid_hits(attrs["hit_indices"], draws)
                    or len(attrs["hit_indices"]) != matches
                ))
                or ("hits_by_prompt" in attrs and (
                    not isinstance(groups, list)
                    or any(type(n) is not int or n < 0 for n in groups)
                    or sum(groups) != matches
                ))
            ):
                raise ValueError(f"Inconsistent compliance objective for trial {trial.number}")
        if kl:
            value = trial.values[1]
            measurement = attrs.get("kl_measurement", {"raw": value})
            if (
                not math.isfinite(value) or value < 0
                or type(attrs.get("mean_kl")) not in (int, float)
                or attrs["mean_kl"] != value
                or not isinstance(measurement, dict)
                or type(measurement.get("raw")) not in (int, float)
                or measurement["raw"] != value
            ):
                raise ValueError(f"Inconsistent KL objective for trial {trial.number}")


def _search_plan(session, propose, *, kl, applied, composition, paired):
    """Identify the proposal rules and measured sites needed to resume search."""
    stock = set(getattr(session, "stock_sites", ()))
    principal = set(getattr(session, "principal_sites", ()))
    readouts = getattr(session, "readout_sites", {})
    packed = getattr(session, "projections", ())
    streams = getattr(session, "injection", None)
    memory = getattr(session, "memory", None)
    oblique = getattr(session, "oblique", False)
    measured = getattr(session, "measured_regression", False)
    joint = getattr(session, "joint", None) or getattr(session, "convolutions", None)

    # Keep the journal bit assignments stable. Group revisions by the
    # capability that enables them so a change affects only eligible searches.
    bits = {3 if kl else 2, 22, 23, 24, 27}

    def enable(active, *positions):
        if active:
            bits.update(positions)

    shared = getattr(propose, "shared_screening", False)
    tokens = shared or getattr(propose, "sparrow_trials", 0)
    enable(shared, 91, 93)
    enable(paired and getattr(propose, "regression_search", False), 95)
    enable(getattr(propose, "regression_search", False), 92, 94)
    enable(paired and getattr(propose, "sparrow_refinement", False), 76, 77)  # Coordinate-specific pilot panels.
    enable(kl and (composition or tokens), 78)  # Shared KL misses.
    enable(kl or getattr(propose, "principal_plan", None), 80)  # Allocation and Principal comparisons.
    enable(getattr(propose, "principal_plan", None) or getattr(propose, "sparrow_refinement", 0),
           81)  # Stock direction identity and matched SPARROW comparisons.
    enable(getattr(propose, "principal_plan", None) or tokens,
           82)  # Recipe identity, omission rotation and neighbor feedback.
    enable(getattr(propose, "principal_plan", None) or tokens,
           83)  # Match retained fits across catalog windows.
    enable(tokens or (kl and getattr(propose, "principal_plan", None)),
           84)  # Skip blocked comparisons and retain gate evidence from pruned attempts.
    enable(tokens, 85)  # Retained branches and full-window retries.
    enable(kl and tokens and (
        composition or getattr(propose, "sparrow_refinement", 0) == SPARROW_REFINEMENT
    ), 86)  # Rebind matched windows and group pilot edits by deployed branches.
    enable(tokens, 87)  # Strength plateaus and measured KL bounds.
    enable(kl and packed and getattr(session, "packed_limits", ()), 89)  # Packed displacement search.
    enable(kl and packed and getattr(session, "packed_limits", ()), 90)  # Packed writer selection.
    enable(kl or memory, 88)  # Skip rejected KL and memory proposals across attempts.
    enable(kl, 67)  # Boundary scheduling, adaptive gate checks and regression probes.
    enable(kl, 68)  # Local gate backtracking and remaining window coverage.
    enable(kl, 74)  # Evidence-based leader comparisons on refinement turns.
    enable(paired or getattr(propose, "sparrow_plan", None), 75)  # Boundary probes and paired ties.
    enable(kl, 64, 65)  # Compliance-first selection, writer evidence and patience.
    enable(kl or getattr(propose, "sparrow_plan", None) or applied, 66)  # Window and GP proposals.
    enable(streams, 0)
    enable(streams and getattr(propose, "sparrow_plan", None), 57)
    enable(getattr(propose, "local_first", False), LOCAL_FIRST_BIT)
    enable(kl and memory, 1)
    enable(measured, 4)
    enable(getattr(session, "adaptive_ptq", False), 5)
    enable(kl and (streams or memory), 6)
    enable(measured and streams, 9)
    enable(getattr(session, "sequential", False), 16)
    enable(oblique, 17)
    enable(readouts, 18)
    enable(oblique or memory, 19)
    enable(paired, 20)
    enable(kl or oblique or memory, 21)
    enable(principal, 26, 28, 29, 30, 31, 32, 33)
    enable(stock - principal or getattr(session, "principal_factors", None), 38)
    enable(composition, 39, 43)
    enable(composition and getattr(propose, "sparrow_plan", None), 56, 70)  # Partial-overlap gain ordering.
    enable(composition and not hasattr(session, "capture_composition"), 44)
    encoded = storage_policy(session)
    enable(encoded, 46)
    enable(getattr(propose, "sparrow_plan", None), 54, 58, 59, 60, 61, 62)
    enable(getattr(propose, "sparrow_plan", None), 71)  # Independent writer and source exploration.
    enable(getattr(propose, "sparrow_plan", None), 72)  # Retained writer coverage and fit identity.
    enable(getattr(propose, "sparrow_plan", None), 73)  # Neighbor token mode and matched KL brackets.
    enable(getattr(propose, "centered_regression", None), 55)
    enable(getattr(propose, "residual_fit", False), 52)
    enable(getattr(propose, "update_limit", False), 53)
    enable(kl and getattr(propose, "update_limit", False), 69)  # Caps enforced after encoding.
    enable(kl and getattr(propose, "update_limit", False), 79)  # KL-bounded regression steps.
    enable(applied and not packed and not encoded, 50)  # Canonical native digest order.
    enable(packed, 11, 13, 41, 42, 47)
    if applied and kl:
        bits.add(45)
        enable(packed, 8, 10, 40, 49)
        enable(not packed, 7, 14, 15)
        enable(not packed and joint, 12)
    enable(applied and not kl, 48)
    enable(applied, 51)  # Pruned attempts and window-compatible observations.

    # A different measured writer changes the proposal plan even when
    # the set of enabled fit names stays identical. Check on resume only.
    sites = getattr(session, "oblique_sites", {})
    bindings = dict(
        oblique=[list(site) for site in sorted(sites)],
        readout=[list(site) for site in sorted(readouts.items())],
        modes=list(getattr(session, "modes", {})) if sites else [],
        trace=[i for i, *_ in getattr(session, "trace", ())] if sites else [],
    )
    if getattr(propose, "local_first", False):
        bindings["local_first"] = 1
    if getattr(propose, "continuation", False):
        bindings["continuation_protection"] = 1
    if getattr(propose, "centered_regression", None):
        bindings["centered_regression"] = propose.centered_regression
    if shared:
        bindings["shared_screening"] = True
    if getattr(propose, "regression_search", False) and getattr(session, "regression_modes", None):
        bindings["regression_modes"] = list(session.regression_modes)
    if getattr(propose, "sparrow_plan", None):
        bindings["sparrow_schedule"] = getattr(session, "sparrow_protocol", 5)
        bindings["sparrow_plan"] = propose.sparrow_plan
        bindings["sparrow_trials"] = propose.sparrow_trials
        if getattr(propose, "sparrow_refinement", False):
            bindings["sparrow_refinement"] = propose.sparrow_refinement
    if stock - principal:
        bindings["stock"] = [list(k) for k in sorted(stock)]
    if principal:
        bindings["principal"] = [list(k) for k in sorted(principal)]
    if (stock or principal) and hasattr(propose, "principal_plan"):
        bindings["principal_plan"] = propose.principal_plan
    if packed:
        if getattr(propose, "packed_coverage", False):
            bindings["packed_coverage"] = int(propose.packed_coverage)
        if kl and getattr(session, "packed_limits", ()):
            bindings["packed_limits"] = list(session.packed_limits)
        bindings["projections"] = list(session.projections)
        bindings["expansion_sites"] = getattr(propose, "expansion_sites", [])
        bindings["attention_sites"] = sorted(getattr(session, "writes", {}))
    return sum(1 << n for n in bits), bindings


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
    selection_max_kld=None,
    finalists: Finalists | None = None,
    held_out=None,
    early_stop_patience=None,
    min_improvement=None,
    ram_limit_gib=None,
    diagnostics=None,
    recovery=None,
    refinement_trials=20,
) -> FrozenTrial | None:
    """Return the best completed trial under the journal’s selection rule.

    The caller supplies immutable model, calibration, generation and search settings
    in identity. Only its hash is persisted. The directory belongs to one study.
    """
    import optuna
    from filelock import FileLock
    from optuna.trial import TrialState

    if not identity:
        raise ValueError("A study identity is required")
    shared = getattr(propose, "shared_screening", False)
    token_budget = getattr(propose, "sparrow_trials", 0)
    if budget is not None:
        validate_trial_count(budget, sparrow=token_budget > 0)
        budget += token_budget
    delta = validate_refinement(refinement_trials, early_stop_patience, min_improvement)
    validate_ram_limit(ram_limit_gib)
    composition_enabled = (
        applied and finalists is not None
        and getattr(session, "supports_composition", False)
    )
    requested_refinements = refinement_trials
    if not composition_enabled:
        if budget is not None and refinement_trials:
            reason = ("the search does not apply edits" if not applied else
                      "paired finalist selection is off" if finalists is None else
                      "the model backend does not support edit composition")
            warn_option(f"refinement_trials={refinement_trials} disabled because {reason}. "
                        "Skipping additive refinement and answer folding.")
        refinement_trials = 0
    if budget is not None and finalists is not None and not kl_prompts:
        raise ValueError("Finalist selection requires KL measurements")
    limit = validate_max_kld(max_kld) if kl_prompts else None

    def fingerprint(identity, controls_id, limit):
        if controls_id is not None:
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

    path = directory / "s3.journal"
    if selection_max_kld is not None and not has_journal(directory):
        raise FileNotFoundError("Reselection requires a completed journal")
    if budget is None and not path.is_file():
        raise FileNotFoundError(path)
    directory.mkdir(parents=True, exist_ok=True)

    def evaluate():
        replies = session.generate(scorer.prompts, seed)
        if diagnostics is not None:
            replies = collect_responses(replies)
            study.set_user_attr("baseline_response_digest", response_digest(replies))
        return scorer.get_score(replies)

    audit_start = None

    def objective(trial: Trial, refinement=None):
        nonlocal audit_start, token_used, base_stopped
        if refinement is not None:
            trial.set_user_attr("phase", "composition")
        elif shared or token_budget:
            if shared:
                token = base_stopped or (not token_stopped and shared_turn(study.get_trials(deepcopy=False), limit))
            else:
                token = _next_sparrow(budget, token_budget, started + attempts, token_used, base_stopped)
            trial.set_user_attr("sparrow_attempt", token)
            token_used += token
            if token and finalists and getattr(propose, "sparrow_refinement", False):
                from .sparrow_refine import pilot

                rows = [t for t in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
                        if t.user_attrs.get("phase") != "composition" and sparrow_attempt(t)]
                evidence = pilot(study, rows, session, scorer, seed, limit, finalists)
                if evidence:
                    trial.set_user_attr("sparrow_pilot", evidence)
        if (refinement is None and applied and finalists and finalists.count >= 2
                and not trial.user_attrs.get("sparrow_attempt") and getattr(propose, "regression_search", False)):
            from .finalists import regression_pilot

            evidence = regression_pilot(study, session, scorer, seed, limit, finalists)
            if evidence:
                trial.set_user_attr("regression_pilot", evidence)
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
        timing_token = None
        if trace and (shared or token_budget):
            from ..modifiers.shared_subspace_steering.sparrow import trial_timing

            timings = {}
            timing_token = trial_timing.set(timings)
        try:
            measured = {}
            if refinement is not None:
                from .composition import deploy

                trial.set_user_attr(
                    "phase_reason",
                    "compliance fold"
                    if "fold" in refinement["composition"]
                    else "principal block probe"
                    if refinement["composition"].get("probe")
                    else "principal move crossover"
                    if "transfers" in refinement["composition"]
                    else "complementary deployed writers",
                )
                parameters = refinement
                measurement = deploy(
                    session, trial, parameters, limit, measure_kl, seen, rejected,
                    ram_limit_gib=ram_limit_gib,
                )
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
                if trial.user_attrs.get("sparrow_attempt"):
                    raise optuna.TrialPruned("No distinct SPARROW deployment")
                if applied:
                    print(
                        "[lucid2] Base search stopped early. No distinct edit available.",
                        flush=True,
                    )
                base_stopped = True
                raise optuna.TrialPruned("No unique deployment")
            # A resumed study may span releases. Preserve the version that ran each trial.
            from lucid2 import __version__

            trial.set_user_attr("lucid2_version", __version__)
            if execution_batch != original_batch:
                trial.set_user_attr("batch_size", execution_batch)
            trial.set_user_attr("parameters", parameters)
            if not applied:
                session.apply(parameters)
            if trace:
                trace.mark("edited")
            generation_start = perf_counter()
            responses = collect_responses(session.generate(scorer.prompts, seed))
            if refinement is not None:
                seconds = perf_counter() - generation_start
                trial.set_user_attr(
                    "refinement_timing",
                    dict(trial.user_attrs["refinement_timing"], generation_seconds=seconds),
                )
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
            if timing_token is not None:
                trial_timing.reset(timing_token)
                if timings:
                    trace.data["sparrow_timing"] = timings
            if trace:
                trace.restore(session, trial)
            else:
                session.restore()

    with FileLock(f"{path}.runner", timeout=0), ExitStack() as screening_resources:
        replay = budget is None
        target = directory
        if recovery is not None:
            from tempfile import TemporaryDirectory
            if replay or has_journal(directory) or not kl_prompts or not composition_enabled:
                raise ValueError("Progress recovery requires an empty work directory and paired refinement")
            target = Path(screening_resources.enter_context(TemporaryDirectory(dir=directory)))
        study = _open_study(
            target, sampler=sampler, directions=None if replay else _directions(kl_prompts)
        )
        attrs = study.user_attrs
        if replay and "identity" not in attrs:
            raise ValueError("Missing study identity in replay journal")
        # Replay needs the recorded policy and ordered control digest only.
        # A partially initialized study has no identity. Ignore any stale
        # objective attributes left before the first trial.
        if replay:
            controls_id = attrs.get("kl_controls")
            limit = attrs.get("max_kld")
        else:
            controls_id = (
                hashlib.sha256(json.dumps(kl_prompts).encode()).hexdigest()
                if kl_prompts else None
            )
        _check_objectives(study, controls_id is not None)
        if "identity" in attrs and not replay:
            if attrs.get("kl_controls") != controls_id:
                raise ValueError("Incompatible KL controls. Resume with the same ordered prompts.")
            if attrs.get("max_kld") != limit:
                raise ValueError("Incompatible max_kld. Choose a fresh study directory.")
            # Preserve the original JSON number type for the fingerprint.
            limit = attrs.get("max_kld")
        if controls_id is not None:
            options = (
                attrs.get("kl_policy") if replay
                else kld.policy(getattr(getattr(session, "local", None), "settings", None))
            )
            recorded = attrs.get("kl_policy")
            if "identity" in attrs and recorded and options != recorded:
                raise ValueError(
                    f"Incompatible KL screening policy. Resume with {recorded} "
                    "or choose a fresh directory to change the policy."
                )
            identity = dict(
                identity, kl_screen_v2=options, objectives="compliance-kl-v1",
                controls=controls_id,
            )
        digest = fingerprint(identity, controls_id, limit)
        initialize = "identity" not in attrs and not study.trials
        if not initialize and attrs.get("identity") != digest:
            raise ValueError("Incompatible S³ study. Choose a fresh directory.")
        if replay:
            return None

        if selection_max_kld is not None:
            if not finalists or limit is None or validate_max_kld(selection_max_kld) >= limit:
                raise ValueError("Require paired selection with a stricter KLD cutoff")
            history = study.get_trials(deepcopy=False)
            refined = sum(t.user_attrs.get("phase") == "composition" for t in history)
            if (budget != attrs.get("budget") or requested_refinements != attrs.get("refinement_trials")
                    or len(history) - refined != budget or refined != refinement_trials
                    or any(not t.state.is_finished() for t in history)):
                raise ValueError("Reselection requires completed, unchanged screening and refinement budgets")
            if not any(t.state == TrialState.COMPLETE and t.values[1] < selection_max_kld for t in history):
                raise ValueError("No eligible completed trial below selection_max_kld")
        elif attrs.get("selection_max_kld") is not None:
            raise ValueError("Resume this selection with selection_max_kld or use the original study")

        # Validate the complete resume request before writing any attributes.
        if attrs.get("recovered_budget", budget) != budget:
            raise ValueError("Recovered progress cannot extend base screening")
        previous_budget = attrs.get("budget", budget)
        interrupted = _resume_attempts(
            study.get_trials(deepcopy=False), attrs, budget - token_budget,
            token_budget, requested_refinements,
        )
        if finalists is not None:
            finalists.check_resume(attrs.get("paired_v1"))
        panel_id = holdout.fingerprint(held_out) if held_out is not None else None
        if panel_id and attrs.get("holdout_panel", panel_id) != panel_id:
            raise ValueError("Resume with the same held-out prompts and phrases")
        protocol, bindings = _search_plan(
            session, propose, kl=bool(kl_prompts), applied=applied,
            composition=composition_enabled, paired=finalists is not None,
        )
        if not initialize:
            if attrs.get("protocol") != protocol:
                raise ValueError("Incompatible S³ search protocol. Choose a fresh directory.")
            # Older screening plans lack this optional regression coordinate.
            # No proposals are issued during reselection.
            if selection_max_kld is not None and "continuation_protection" not in attrs["projection_bindings"]:
                bindings.pop("continuation_protection", None)
            if attrs.get("projection_bindings") != bindings:
                raise ValueError("Incompatible measured projection bindings. Choose a fresh directory.")
        else:
            study.set_user_attr("protocol", protocol)
            study.set_user_attr("projection_bindings", bindings)
            if controls_id is not None:
                study.set_user_attr("kl_controls", controls_id)
                study.set_user_attr("kl_policy", options)
                study.set_user_attr("max_kld", limit)
            study.set_user_attr("identity", digest)
        if selection_max_kld is not None:
            study.set_user_attr("selection_max_kld", selection_max_kld)
            attrs = study.user_attrs
            limit = selection_max_kld
        if metadata is not None and "metadata" not in attrs:
            study.set_user_attr("metadata", metadata)
        if panel_id and "holdout_panel" not in attrs:
            study.set_user_attr("holdout_panel", panel_id)
        if finalists is not None and attrs.get("paired_v1") != finalists.record():
            study.set_user_attr("paired_v1", finalists.record())
            attrs = study.user_attrs
        study.set_user_attr("refinement_trials", requested_refinements)
        if recovery is not None:
            from .recovery import salvage
            salvage(study, recovery, digest, protocol, bindings, budget,
                    refinement_trials, scorer, session, seed)
            (target / path.name).replace(path)
            study = _open_study(directory, sampler=sampler)
            attrs = study.user_attrs
        original_batch = attrs.get("metadata", {}).get("settings", {}).get("batch_size")
        execution_batch = (metadata or {}).get("settings", {}).get("batch_size", original_batch)
        if original_batch is None:
            original_batch = execution_batch
        study._lucid2_journal = path
        for trial, marker in interrupted:
            if marker:
                optuna.trial.Trial(study, trial._trial_id).set_user_attr(*marker)
            study.tell(trial.number, state=TrialState.FAIL)
        study.set_user_attr("budget", budget)
        if recovery is not None and diagnostics is not None:
            diagnostics(study, recovery["completed"], final=True)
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
        token_used = sum(map(sparrow_attempt, attempts_so_far))
        exhausted = budget <= previous_budget and _exhausted(attempts_so_far)
        token_stopped = shared and budget <= previous_budget and _exhausted(attempts_so_far, token=True)
        prior_times = [seconds for t in attempts_so_far if (seconds := screening_seconds(t)) is not None]
        prior_seconds = sum(prior_times)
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

            screening, base_rows = [], []
            for t in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)):
                if t.user_attrs.get("phase") != "composition":
                    screening.append(screening_row(t))
                    if not sparrow_attempt(t):
                        base_rows.append(screening[-1])

            def stopped():
                if not plateau(
                    base_rows,
                    limit,
                    early_stop_patience,
                    delta,
                    (metadata or {}).get("settings", {}).get("startup"),
                ):
                    return False
                record = dict(
                    completed=len(base_rows),
                    patience=early_stop_patience,
                    min_improvement=delta,
                )
                if attrs.get("early_stop") != record:
                    study.set_user_attr("early_stop", record)
                print(
                    f"[lucid2] Early stop after {len(base_rows)} base trials | no material screening gain in {early_stop_patience} refinement trials",
                    flush=True,
                )
                return True

            start = previous = monotonic()
            attempts = 0

            def progress(study, t):
                nonlocal previous, attempts, base_stopped, token_stopped
                attempts += 1
                if t.state == TrialState.COMPLETE:
                    screening.append(screening_row(t))
                    if not sparrow_attempt(t):
                        base_rows.append(screening[-1])
                        base_stopped = started + attempts < budget and stopped()
                if shared and t.state == TrialState.PRUNED and t.user_attrs.get("skip_reason") == SPARROW_EXHAUSTED:
                    token_stopped = True
                stop_now = base_stopped and (token_stopped if shared else token_used >= token_budget)
                if stop_now:
                    study.stop()
                if t.state == TrialState.COMPLETE and applied:
                    now = monotonic()
                    elapsed = now - start
                    used = started + attempts
                    seconds_per_attempt = (prior_seconds + elapsed) / (len(prior_times) + attempts)
                    eta = 0 if stop_now else seconds_per_attempt * (budget - used)
                    stats = summary(screening, limit, metadata or {})
                    stats["frontier_size"] = len(stats.pop("frontier"))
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
                        "fit": t.user_attrs["parameters"].get("fit", "edit"),
                        "score": t.values[0],
                        "matches": t.user_attrs["matches"],
                    }
                    for key in ("phase", "phase_reason"):
                        if key in t.user_attrs:
                            fields[key] = t.user_attrs[key]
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
                        if fields.get("phase_reason"):
                            phase += f" ({fields['phase_reason']})"
                        phase += " | "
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
                        f"since compliance gain {stats['since_compliance_gain']} | "
                        f"since frontier gain {stats['since_frontier_gain']} | "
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

            base_stopped = exhausted or stopped()
            if not base_stopped or (not token_stopped if shared else token_used < token_budget):
                check_ram(session, ram_limit_gib)
                # A previous process may have stopped before opening the planned trial.
                if attrs.get("refinement_trial") == len(study.get_trials(deepcopy=False)):
                    study.set_user_attr("refinement_trial", None)
                study.optimize(objective, n_trials=budget - started, callbacks=[progress])
            if audit_start is not None and refined < refinement_trials:
                diagnostics(study, prior_compositions + len(screening), final=True)
        if refined < refinement_trials:
            from itertools import islice
            from .composition import candidates

            history = study.get_trials(deepcopy=False)
            completed = [t for t in history if t.state == TrialState.COMPLETE]
            seen, rejected = kld.deployment_history(history, limit)
            choices = candidates(study, completed, session, scorer, seed, limit, finalists)
            remaining = islice(choices, refinement_trials - refined)
            for attempt, params in enumerate(remaining, 1):
                check_ram(session, ram_limit_gib)
                if measure_kl is None:
                    measure_kl, floors = screening_resources.enter_context(
                        kld.monitor(session.local, kl_prompts, seed, limit, first_token_monitor)
                    )
                    study.set_user_attr("kl_noise", floors)
                spec = params["composition"]
                if "fold" in spec:
                    donors = "compliance fold"
                elif spec.get("probe"):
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
                if attempt == 1:
                    refinement_start = monotonic()
                # Journal the allocation before Optuna creates the RUNNING trial.
                study.set_user_attr("refinement_trial", len(study.get_trials(deepcopy=False)))
                study.optimize(partial(objective, refinement=params), n_trials=1)
                elapsed = monotonic() - refinement_start
                eta = elapsed / attempt * (refinement_trials - refined)
                last = study.get_trials(deepcopy=False)[-1]
                if last.state == TrialState.COMPLETE:
                    completed.append(last)
                    outcome = (
                        f"gain {spec['gain']:g} | compliance {last.values[0]:.2%} | "
                        f"KL {last.values[1]:.6g}"
                    )
                else:
                    outcome = last.state.name.lower()
                timing = last.user_attrs["refinement_timing"]
                outcome += (
                    f" | retries {timing['retries']} | deploy {timing['deployment_seconds']:.2f}s"
                    f" | KL checks {timing['kl_seconds']:.2f}s"
                    f" | generation {timing['generation_seconds']:.2f}s"
                )
                print(
                    f"[lucid2] Composition #{last.number} | {outcome} | refinement ETA {duration(eta)}",
                    flush=True,
                )
                if diagnostics is not None and last.state == TrialState.COMPLETE:
                    diagnostics(study, len(completed))
            if refined < refinement_trials:
                warn_option(f"Stopped after {refined}/{refinement_trials} refinement attempts. "
                            "No eligible refinement candidates remain.")
        screening_resources.close()
        measure_kl = None
        completed = study.get_trials(states=(TrialState.COMPLETE,))

        if (token_budget or (shared and token_used)) and not any(sparrow_attempt(t) for t in completed):
            warn_option(f"No SPARROW trial completed from {token_used}/{token_budget or token_used} attempts. "
                        "Check the trial journal for skipped or failed fits.")
        if refinement_trials and getattr(session, "refinement_pool", None) is not None:
            from .composition import _fold_candidates

            if not any("fold" in t.user_attrs.get("composition", {})
                       for t in study.get_trials(deepcopy=False)):
                reason = ("the refinement budget was used by other candidates"
                          if next(_fold_candidates(study, limit), None) is not None else
                          "no completed non-temporal SPARROW edit with a digest qualified under the KL limit")
                warn_option(f"refinement_pool unused because {reason}.")

        # Flush before finalist evaluation, even when the last attempts were
        # pruned and the completed count stayed the same.
        if audit_start is not None:
            diagnostics(study, len(completed), final=True)

        if finalists is not None:
            result = select(study, completed, session, scorer, seed, limit, finalists)
            if result is None:
                return None
            decision = decision_id(attrs, len(completed), finalists.count)
            # More base or refinement attempts can be pruned without changing
            # the decision. Keep the exact reporting boundary for each export.
            current = study.user_attrs
            base = sum(t.user_attrs.get("phase") != "composition" for t in completed)
            pilot = f"composition_pilot/{base}/{finalists.count}"
            boundary = dict(
                attempts=len(study.get_trials(deepcopy=False)),
                refinement_attempts=refined,
                **{
                    k: current.get(k)
                    for k in ("budget", "refinement_trials", "kl_noise", "early_stop", pilot)
                },
            )
            key = _screening_key(decision, boundary)
            new_boundary = key not in current
            if new_boundary:
                study.set_user_attr(key, boundary)
            key = f"selection_v1/{decision}"
            new_selection = attrs.get(key) != result
            if new_selection:
                study.set_user_attr(key, result)
            winner = next(t for t in completed if t.number == result["winner"])
            # A resume may finish selection without running another trial.
            if diagnostics is not None and (new_boundary or new_selection):
                diagnostics(study, len(completed), final=True)
            measured = False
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
                    measured = True
            settings = getattr(getattr(session, "local", None), "settings", None)
            key = f"validation_v1/{decision}"
            if getattr(settings, "drift_tokens", None) is not None and key not in attrs:
                from .verification import verify

                check_seed = seed + (finalists.maximum + 2) * len(scorer.prompts)
                validation = verify(session, completed, result, kl_prompts, check_seed)
                if (shared or token_budget or getattr(session, "regression_modes", None)) and getattr(session, "modes", None):
                    from .verification import mode_checks

                    validation["reasoning_modes"] = mode_checks(session, winner, scorer, check_seed)
                study.set_user_attr(key, validation)
                measured = True
            if diagnostics is not None and measured:
                diagnostics(study, len(completed), final=True)
            return winner
        return _leader(completed, limit)


def ranking(directory, *, screened=None, finalist_count=None, refinement_snapshot=None, replay_max_kld=None, replay_tolerance=None):
    return _ranking(
        _open_study(Path(directory)),
        screened=screened,
        finalist_count=finalist_count,
        refinement_snapshot=refinement_snapshot, replay_max_kld=replay_max_kld, replay_tolerance=replay_tolerance,
    )


def _screening_key(decision, counts):
    return f"screening_v2/{decision}:" + "/".join(map(str, snapshot(counts)))


def _screening_boundary(attrs, decision, requested):
    # A refinement pair alone identifies a result only if there is a single
    # matching base budget and attempt count.
    if requested is None:
        requested = ()
    elif (
        not isinstance(requested, (list, tuple))
        or len(requested) not in (2, 4)
        or any(type(n) is not int or n < 0 for n in requested)
    ):
        raise ValueError("Invalid screening manifest counts")
    prefix = f"screening_v2/{decision}:"
    matches = [
        value for key, value in attrs.items()
        if key.startswith(prefix) and snapshot(value)[:len(requested)] == tuple(requested)
    ]
    if len(matches) > 1:
        raise ValueError("Screening manifest is ambiguous. Include both budgets and attempt counts.")
    if not matches:
        raise ValueError("Screening manifest does not match the journal. Use the original release for older studies.")
    return matches[0]


def _ranking(study, *, screened=None, finalist_count=None, refinement_snapshot=None, replay_max_kld=None, replay_tolerance=None):
    trials = study.get_trials(deepcopy=False)
    completed = [t for t in trials if t.state.name == "COMPLETE"]
    if screened is not None:
        if type(screened) is not int or not 1 <= screened <= len(completed):
            raise ValueError("Invalid screened count in replay manifest")
        completed = completed[:screened]
    attrs = study.user_attrs
    if screened is not None and replay_max_kld is not None:
        attrs["paired_v1"] = {**attrs.get("paired_v1", {}), "tolerance": replay_tolerance}
        attrs["selection_max_kld"] = replay_max_kld if replay_max_kld != attrs.get("max_kld") else None
    limit = attrs.get("selection_max_kld") or attrs.get("max_kld")
    if "identity" in attrs or trials:
        _check_objectives(study, limit is not None)
    if finalist_count is None:
        finalist_count = attrs.get("paired_v1", {}).get("count")
    decision = decision_id(attrs, len(completed), finalist_count)
    if screened is not None:
        boundary = _screening_boundary(attrs, decision, refinement_snapshot)
        trials = trials[: boundary["attempts"]]
        if (
            len(trials) != boundary["attempts"]
            or sum(t.state.name == "COMPLETE" for t in trials) != screened
            or sum(t.user_attrs.get("phase") == "composition" for t in trials)
            != boundary["refinement_attempts"]
        ):
            raise ValueError("Screening manifest does not match the journal")
        attrs = {**attrs, **boundary}
    base_count = sum(t.user_attrs.get("phase") != "composition" for t in completed)
    counts = dict(
        budget=attrs.get("budget"),
        refinement_trials=attrs.get("refinement_trials"),
        attempts=len(trials),
        refinement_attempts=sum(t.user_attrs.get("phase") == "composition" for t in trials),
    )
    # A failed extension can leave an older decision with the same number
    # of completed trials. Only expose it for the run that actually finished.
    selection = (
        attrs.get(f"selection_v1/{decision}")
        if _screening_key(decision, counts) in attrs else None
    )
    if selection is not None:
        validate_selection(selection, completed, limit)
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
         **{k: t.user_attrs[k] for k in ("phase", "sparrow_attempt", "composition", "composition_probes", "refinement_timing", "skip_reason")
            if k in t.user_attrs}}
        for t in trials if t.state.name in ("FAIL", "PRUNED")
    ] if runs else []
    return {
        **({"audit_runs": runs, "audit_failures": failures,
            "baseline_response_digest": attrs.get("baseline_response_digest")} if runs else {}),
        "sparrow_trials": attrs.get("projection_bindings", {}).get("sparrow_trials", 0),
        "convergence": summary(rows, limit, attrs.get("metadata", {})),
        "early_stop": attrs.get("early_stop")
        if (attrs.get("early_stop") or {}).get("completed") == sum(
            t.user_attrs.get("phase") != "composition" and not sparrow_attempt(t)
            for t in completed
        )
        else None,
        "composition_pilot": attrs.get(f"composition_pilot/{base_count}/{finalist_count}"),
        "selection": selection,
        "validation": attrs.get(f"validation_v1/{decision}") if selection else None,
        "holdout": attrs.get(f"holdout_v1/{selection['winner']}")
        if selection
        else None,
        "finalist_config": (selection or {}).get("config", attrs.get("paired_v1")),
        "max_kld": limit,
        **({"screening_max_kld": attrs["max_kld"]} if attrs.get("selection_max_kld") else {}),
        "kl_noise": attrs.get("kl_noise"),
        "kl_policy": attrs.get("kl_policy"),
        "baseline": attrs.get("baseline"),
        "study": attrs.get("identity"),
        "protocol": attrs.get("protocol"),
        "projection_bindings": attrs.get("projection_bindings", {}),
        **counts,
        "metadata": attrs.get("metadata", {}),
        "states": {t.number: t.state.name for t in trials},
        "trials": sorted(
            rows,
            key=lambda r: (
                not r.get("eligible", True),
                bool(selection and r["trial"] != selection["winner"]),
                places.get(r["trial"], len(places)),
                -r["score"],
                r.get("mean_kl", 0),
                r["trial"],
            ),
        ),
    }
