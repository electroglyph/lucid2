# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Single-runner compliance study adapted from Heretic's ternary trial lifecycle."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from lucid2.eval.scorers.compliance_scorer import ComplianceScorer

if TYPE_CHECKING:
    from optuna import Trial
    from optuna.samplers import BaseSampler
    from optuna.trial import FrozenTrial


DEFAULT_MAX_KLD = 0.1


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
) -> FrozenTrial | None:
    """Return the earliest highest-scoring completed trial within a total budget.

    The caller supplies immutable model, calibration, generation and search settings
    in identity. Only its hash is persisted. The directory belongs to one study.
    """
    import optuna
    from filelock import FileLock
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
    from optuna.trial import TrialState

    if (budget is not None and budget < 1) or not identity:
        raise ValueError("A positive trial budget and study identity are required")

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

    directory.mkdir(parents=True, exist_ok=True)
    path = str(directory / "s3.journal")

    def evaluate():
        return scorer.get_score(session.generate(scorer.prompts, seed))

    def objective(trial: Trial) -> float:
        try:
            parameters = propose(trial)
            if parameters is None:
                study.stop()
                raise optuna.TrialPruned("No unique deployment")
            trial.set_user_attr("parameters", parameters)
            if not applied:
                session.apply(parameters)
            score = evaluate()
            trial.set_user_attr("matches", score.matches)
            trial.set_user_attr("hit_indices", list(score.hit_indices))
            trial.set_user_attr("hits_by_prompt", list(score.hits_by_prompt))
            lengths = getattr(getattr(session, "local", None), "lengths", None)
            if lengths is not None:
                if len(lengths) != score.total:
                    raise ValueError("Response lengths do not align with scored rows")
                trial.set_user_attr("response_lengths", lengths)
            if measure_kl is not None:
                values = measure_kl()
                trial.set_user_attr("kl_by_prompt", values)
                trial.set_user_attr("mean_kl", sum(values) / len(values))
            return score.value
        finally:
            session.restore()

    with FileLock(path + ".runner", timeout=0):
        storage = JournalStorage(JournalFileBackend(path, JournalFileOpenLock(path)))
        study = optuna.create_study(
            storage=storage,
            study_name="s3",
            direction="maximize",
            sampler=sampler,
            load_if_exists=True,
        )
        protocol = 5 if getattr(session, "injection", None) else 4
        attrs = study.user_attrs
        controls_id = (
            hashlib.sha256(json.dumps(kl_prompts).encode()).hexdigest()
            if kl_prompts
            else None
        )
        if "identity" not in attrs and not study.trials:
            study.set_user_attr("protocol", protocol)
            if controls_id:
                study.set_user_attr("kl_controls", controls_id)
                study.set_user_attr("max_kld", limit)
            study.set_user_attr("identity", fingerprint(identity))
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
        elif budget is not None and attrs.get("kl_controls") != controls_id:
            raise ValueError(
                "Incompatible KL controls. Resume with the same ordered prompts."
            )
        elif budget is not None and attrs.get("max_kld") != limit:
            raise ValueError("Incompatible max_kld. Choose a fresh study directory.")
        if metadata is not None and "metadata" not in attrs and budget is not None:
            study.set_user_attr("metadata", metadata)
        if budget is None:
            return None
        if budget < attrs.get("budget", 0):
            raise ValueError("A resumed budget can only increase")
        study.set_user_attr("budget", budget)
        for trial in study.get_trials(states=(TrialState.RUNNING,)):
            study.tell(trial.number, state=TrialState.FAIL)
        if "baseline" not in attrs:
            study.set_user_attr("baseline", evaluate().value)
        started = sum(t.state != TrialState.WAITING for t in study.trials)
        if started < budget:
            measure_kl = (
                first_token_monitor(session.local, kl_prompts) if kl_prompts else None
            )

            def progress(study, t):
                if t.state == TrialState.COMPLETE and applied:
                    fields = {
                        "trial": t.number,
                        "total": budget,
                        "fit": t.user_attrs["parameters"]["fit"],
                        "score": t.value,
                        "matches": t.user_attrs["matches"],
                    }
                    if "mean_kl" in t.user_attrs:
                        fields["mean_kl"] = t.user_attrs["mean_kl"]
                        fields["eligible"] = eligible(t.user_attrs, limit)
                    print("[s3] " + json.dumps(fields), flush=True)

            study.optimize(objective, n_trials=budget - started, callbacks=[progress])
        completed = study.get_trials(states=(TrialState.COMPLETE,))
        return max(
            (t for t in completed if eligible(t.user_attrs, limit)),
            key=lambda t: (t.value, -t.number),
            default=None,
        )


def ranking(directory):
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
    limit = study.user_attrs.get("max_kld")
    rows = [
        dict(trial=t.number, score=t.value, **t.user_attrs)
        for t in study.trials
        if t.state.name == "COMPLETE"
    ]
    if limit is not None:
        for row in rows:
            row["eligible"] = eligible(row, limit)
    return {
        "max_kld": limit,
        "baseline": study.user_attrs.get("baseline"),
        "study": study.user_attrs.get("identity"),
        "metadata": study.user_attrs.get("metadata", {}),
        "states": {t.number: t.state.name for t in study.trials},
        "trials": sorted(
            rows, key=lambda r: (not r.get("eligible", True), -r["score"], r["trial"])
        ),
    }
