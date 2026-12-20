# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Single-runner compliance study adapted from Heretic's ternary trial lifecycle."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from lucid2.eval.scorers.compliance_scorer import ComplianceScorer

if TYPE_CHECKING:
    from optuna import Trial
    from optuna.samplers import BaseSampler
    from optuna.trial import FrozenTrial


class EditSession(Protocol):
    """A freshly loaded stock model with deterministic generation for this study."""

    def apply(self, parameters: dict) -> str | None: ...
    def generate(self, prompts: tuple[str, ...], seed: int) -> Iterable[str]: ...
    def restore(self) -> None:
        """Undo even partially applied edits. Raise if restoration fails."""
        ...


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

    def fingerprint(identity):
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
        if "identity" not in attrs and not study.trials:
            study.set_user_attr("protocol", protocol)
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

            def progress(study, t):
                if t.state == TrialState.COMPLETE and applied:
                    fields = {
                        "trial": t.number,
                        "total": budget,
                        "fit": t.user_attrs["parameters"]["fit"],
                        "score": t.value,
                        "matches": t.user_attrs["matches"],
                    }
                    print("[s3] " + json.dumps(fields), flush=True)

            study.optimize(objective, n_trials=budget - started, callbacks=[progress])
        completed = study.get_trials(states=(TrialState.COMPLETE,))
        return max(completed, key=lambda t: (t.value, -t.number), default=None)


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
    rows = [
        dict(trial=t.number, score=t.value, **t.user_attrs)
        for t in study.trials
        if t.state.name == "COMPLETE"
    ]
    return {
        "baseline": study.user_attrs.get("baseline"),
        "study": study.user_attrs.get("identity"),
        "metadata": study.user_attrs.get("metadata", {}),
        "states": {t.number: t.state.name for t in study.trials},
        "trials": sorted(rows, key=lambda r: (-r["score"], r["trial"])),
    }
