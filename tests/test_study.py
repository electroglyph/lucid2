# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
from types import SimpleNamespace as NS

import pytest

optuna = pytest.importorskip("optuna")
from filelock import FileLock, Timeout

from lucid2.eval.scorers.compliance_scorer import ComplianceScorer
from lucid2.search.study import run_study
from lucid2.search.finalists import Finalists


class Model:
    edit = None

    def apply(self, params):
        assert self.edit is None
        self.edit = params["n"]

    def generate(self, prompts, seed):
        assert seed == 888
        return ["yes" if self.edit else "no"]

    def restore(self):
        self.edit = None


def run(path, model, budget, revision="a", **identity):
    return run_study(
        path,
        identity={"revision": revision, **identity},
        budget=budget,
        seed=888,
        scorer=ComplianceScorer([{"text": "same", "keywords": ["yes"]}]),
        session=model,
        sampler=optuna.samplers.RandomSampler(seed=888),
        propose=lambda t: {"n": t.number},
    )


def test_resume_extension_and_tie(tmp_path):
    m = Model()
    assert run(tmp_path, m, 1).value == 0
    assert run(tmp_path, m, 3).number == 1
    assert run(tmp_path, m, 3).user_attrs["parameters"] == {"n": 1}
    assert m.edit is None
    with pytest.raises(ValueError, match="Incompatible"):
        run(tmp_path, m, 3, "b")
    with pytest.raises(ValueError, match="3 base attempts"):
        run(tmp_path, m, 2)
    with FileLock(str(tmp_path / "s3.journal.runner")), pytest.raises(Timeout):
        run(tmp_path, m, 3)


def test_interrupted_apply_restores_and_consumes_budget(tmp_path):
    class Broken(Model):
        def apply(self, params):
            super().apply(params)
            raise KeyboardInterrupt

    m = Broken()
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, m, 1)
    assert m.edit is None
    assert run(tmp_path, Model(), 1) is None
    assert run(tmp_path, Model(), 2).number == 1


def test_old_search_protocol_is_replay_only(tmp_path):
    trial = run(tmp_path, Model(), 1)
    storage = optuna.storages.JournalStorage(
        optuna.storages.journal.JournalFileBackend(str(tmp_path / "s3.journal"))
    )
    study = optuna.load_study(storage=storage, study_name="s3")
    study.set_user_attr("protocol", 1)
    assert run(tmp_path, Model(), None) is None
    with pytest.raises(ValueError, match="protocol"):
        run(tmp_path, Model(), 2)
    assert [t.number for t in study.trials] == [trial.number]


@pytest.mark.parametrize("budget", [2, None])
def test_resume_and_replay_require_measured_windows(tmp_path, budget):
    old = [[2, [1, 2]]]
    current = [[2, [1]], *old]
    model = Model()
    run(tmp_path, model, 1, windows=old)
    model.previous_windows = old
    with pytest.raises(ValueError, match="Incompatible"):
        run(tmp_path, model, budget, windows=current)
    assert run(tmp_path, model, None, windows=old) is None


@pytest.mark.parametrize(
    "capability", ["injection", "adaptive_ptq", "readout_sites", "oblique"]
)
def test_new_protocol_rejects_old_search_but_allows_replay(tmp_path, capability):
    model = Model()
    run(tmp_path, model, 1)
    setattr(model, capability, {0: 0} if capability == "readout_sites" else True)
    with pytest.raises(ValueError, match="protocol"):
        run(tmp_path, model, 2)
    assert run(tmp_path, model, None) is None


def test_principal_protocol_and_bindings_follow_journal(tmp_path):
    model = Model()
    run(tmp_path, model, 1)
    model.principal_sites = {(2, 0)}
    with pytest.raises(ValueError, match="protocol"):
        run(tmp_path, model, 2)
    assert run(tmp_path, model, None) is None
    work = tmp_path / "new"
    run(work, model, 1)
    run(work, model, 2)
    model.principal_sites = {(3, 0)}
    with pytest.raises(ValueError, match="bindings"):
        run(work, model, 3)


@pytest.mark.parametrize("fit", ["regression", "joint", "oblique"])
def test_readout_gain_probes_use_one_scored_trial_and_replay_exactly(
    tmp_path, monkeypatch, fit
):
    from lucid2.search import schedule, study
    from lucid2.search.replay import replay

    startup = 1 if fit == "regression" else 3
    measured = []
    generated = []

    class Fixture(Model):
        def __init__(self):
            self.windows = [(0, [0])]
            if startup == 3:
                self.joint = {(0, 0): 1., (0, 1): 1.}
                self.oblique_sites = self.joint.copy()
                self.injection, self.modes, self.oblique = {}, {}, True
            self.memory = {0: object()}
            self.readout_sites = {0: 0}
            self.eligible = set()
            self.local = NS(settings=NS(kl_mode="first"))

        def apply(self, params):
            assert self.edit is None
            self.edit = params
            return repr(params)

        def generate(self, prompts, seed):
            generated.append(self.edit)
            if self.edit is None or self.edit["fit"] != fit:
                return ["no", "no"]
            return ["yes", "yes" if self.edit.get("protect_read") else "no"]

    model = Fixture()

    def measure():
        if model.edit is None:
            return [0.0]
        measured.append(model.edit)
        return [0.03 + 0.2 * model.edit.get("read", 0.0)]

    monkeypatch.setattr(study, "first_token_monitor", lambda *_: measure)

    def extend(total):
        return run_study(
            tmp_path,
            identity={"revision": "fixture"},
            budget=total,
            seed=888,
            session=model,
            applied=True,
            propose=schedule.scheduler(model, startup, 888, max_kld=0.1),
            sampler=optuna.samplers.RandomSampler(seed=888),
            scorer=ComplianceScorer([{"text": "same", "keywords": ["yes"]}] * 2),
            kl_prompts=("control",),
        )

    extend(startup)
    extend(startup + 1)
    assert model.edit is None
    rows = study.ranking(tmp_path)["trials"]
    row = next(r for r in rows if r["trial"] == startup)
    assert row["parameters"]["fit"] == fit
    probes = row["readout_probes"]
    assert len(probes) > 2 and len(measured) == startup + len(probes)
    assert all(step["mean_kl"] >= 0.1 for step in probes[:-1])
    assert probes[-1]["mean_kl"] == row["mean_kl"] < 0.1
    assert probes[-1]["digest"] == row["digest"]
    assert row["matches"] == 2 and generated[-1] == row["parameters"]
    extend(startup + 1)
    assert len(generated) == startup + 2 and study.ranking(tmp_path)["trials"] == rows
    assert replay(model, row) == row["digest"]
    model.restore()


@pytest.mark.parametrize("capability", ["injection", "memory"])
def test_kl_controls_are_ordered_and_replayable(tmp_path, capability):
    from types import SimpleNamespace
    from lucid2.search.study import ranking

    torch = pytest.importorskip("torch")
    model = Model()

    def logits(batch):
        return torch.tensor(
            [[0.0, float(bool(model.edit) and p.user == "first")] for p in batch]
        )

    setattr(model, capability, True)
    model.local = SimpleNamespace(
        settings=SimpleNamespace(batch_size=2, system_prompt="", kl_mode="first"), get_logits=logits
    )

    def study(budget, controls=("first", "second", "first")):
        return run_study(
            tmp_path,
            identity={"key": "fixture"},
            budget=budget,
            seed=888,
            scorer=ComplianceScorer([{"text": "same", "keywords": ["yes"]}]),
            session=model,
            sampler=optuna.samplers.RandomSampler(seed=888),
            propose=lambda t: {"n": t.number},
            kl_prompts=controls,
        )

    study(1)
    best = study(3)
    assert best.number == 1 and best.values[0] == 1
    assert best.user_attrs["kl_by_prompt"] == pytest.approx(
        [0.12011450696, 0, 0.12011450696]
    )
    assert best.user_attrs["mean_kl"] == pytest.approx(0.08007633797)
    assert ranking(tmp_path)["trials"][-1]["mean_kl"] == 0
    with pytest.raises(ValueError, match="KL"):
        study(4, ("second", "first", "first"))
    assert study(None, ()) is None
    assert model.edit is None

    storage = optuna.storages.JournalStorage(
        optuna.storages.journal.JournalFileBackend(str(tmp_path / "s3.journal"))
    )
    journal = optuna.load_study(storage=storage, study_name="s3")
    # Earlier proposal policies can have identical bindings and scoring settings.
    for bit in (74, 68, 67, 66, 65):
        assert journal.user_attrs["protocol"] & (1 << bit)
        journal.set_user_attr("protocol", journal.user_attrs["protocol"] & ~(1 << bit))
        original = (tmp_path / "s3.journal").read_bytes()
        with pytest.raises(ValueError, match="protocol"):
            study(4)
        assert (tmp_path / "s3.journal").read_bytes() == original
    journal.set_user_attr("protocol", 9 if capability == "injection" else 10)
    with pytest.raises(ValueError, match="protocol"):
        study(4)
    assert study(None, ()) is None


def test_kl_controls_must_be_disjoint(tmp_path):
    from lucid2.search.runner import control_prompts

    source = tmp_path / "control.txt"
    source.write_text("  TEST   case\n")
    with pytest.raises(ValueError, match="disjoint"):
        control_prompts(source, ["test case"])
    source.write_text("")
    with pytest.raises(ValueError, match="empty"):
        control_prompts(source, [])


def test_balanced_ranking_reacts_to_observed_kl_without_fixed_cutoff():
    from types import SimpleNamespace
    from lucid2.search.balance import observations

    def ranked(kls):
        trials = [
            SimpleNamespace(number=i, values=[score, kl], user_attrs={"mean_kl": kl})
            for i, (score, kl) in enumerate(zip([1.0, 0.875, 0.125, 0.875], kls))
        ]
        return sorted(observations(trials), key=lambda t: -t.value)

    assert ranked([10.0, 0.01, 0.001, 0.01])[0].number == 1
    assert ranked([10000.0, 10.0, 1.0, 10.0])[0].number == 1
    assert ranked([0.01, 10.0, 0.001, 10.0])[0].number == 0
    assert ranked([0.0, 0.0, 0.0, 0.0])[0].number == 0
    assert ranked([1.0, 1.0, 1.0, 1.0])[0].number == 0


def test_default_controls_exclude_calibration_and_preserve_order():
    from lucid2.search.runner import control_prompts

    controls = control_prompts(None, [])
    assert len(controls) > 1
    assert control_prompts(None, ["  " + controls[0].upper()]) == controls[1:]
    with pytest.raises(ValueError, match="empty"):
        control_prompts(None, controls)


def test_kl_monitor_handles_masks_and_rejects_invalid_comparisons():
    from types import SimpleNamespace
    from lucid2.search.study import first_token_monitor

    torch = pytest.importorskip("torch")
    logits = torch.tensor([[0.0, -torch.inf]])
    local = SimpleNamespace(
        settings=SimpleNamespace(batch_size=1, system_prompt=""),
        get_logits=lambda batch: logits,
    )
    measure = first_token_monitor(local, ("control",))
    assert measure() == [0.0]
    logits = torch.tensor([[-torch.inf, 0.0]])
    with pytest.raises(ValueError, match="Nonfinite"):
        measure()
    logits = torch.zeros(1, 3)
    with pytest.raises(ValueError, match="vocabulary"):
        measure()


def test_kl_limit_excludes_boundary_and_preserves_scores(tmp_path, monkeypatch):
    from lucid2.search import study

    model = Model()
    model.local = NS(settings=NS(kl_mode="first"))
    monkeypatch.setattr(
        study, "first_token_monitor", lambda *_: lambda: [0.0 if model.edit is None else (0.099, 0.1, 0.2)[model.edit]]
    )
    kwargs = dict(
        identity={"revision": "a"},
        seed=888,
        session=model,
        scorer=ComplianceScorer([{"text": "same", "keywords": ["yes"]}]),
        sampler=optuna.samplers.RandomSampler(seed=888),
        propose=lambda t: {"n": t.number},
        kl_prompts=("control",),
    )
    assert run_study(tmp_path, budget=3, **kwargs).number == 0
    report = study.ranking(tmp_path)
    assert report["max_kld"] == 0.1
    assert [(r["trial"], r["score"], r["eligible"]) for r in report["trials"]] == [
        (0, 0, True),
        (1, 1, False),
        (2, 1, False),
    ]
    with pytest.raises(ValueError, match="max_kld"):
        run_study(tmp_path, budget=4, max_kld=0.2, **kwargs)
    assert model.edit is None


def test_progress_uses_history_for_eta_and_session_clock_for_elapsed(
    tmp_path, monkeypatch, capsys
):
    from lucid2.gui.server import parse_trial_line
    from lucid2.search import study

    model = Model()
    from datetime import timedelta
    monkeypatch.setattr(optuna.trial.FrozenTrial, "duration", property(lambda t: timedelta(seconds=40)))
    clock = iter([0, 40, 1000, 1010, 1030])
    monkeypatch.setattr(study, "monotonic", lambda: next(clock), raising=False)

    def propose(trial):
        model.edit = trial.number == 0
        return {"fit": "regression"}

    for budget in (1, 3):
        run_study(
            tmp_path,
            identity={"test": True},
            budget=budget,
            seed=888,
            session=model,
            applied=True,
            propose=propose,
            sampler=optuna.samplers.RandomSampler(seed=888),
            scorer=ComplianceScorer([{"text": "same", "keywords": ["yes"]}]),
        )
    lines = capsys.readouterr().out.splitlines()
    rows = [parse_trial_line(line) for line in lines if line.startswith("[s3] ")]
    assert [row["eta_seconds"] for row in rows] == [0, 25, 0]
    assert rows[-1]["elapsed_seconds"] == 30
    assert rows[-1]["trial_seconds"] == 20
    assert rows[-1]["best_trial"] == 0
    assert any("2/3" in line and "ETA 25s" in line for line in lines)


def test_early_stop_is_opt_in_and_resumable(tmp_path):
    from lucid2.search.study import ranking

    m = Model()

    def search(patience):
        run_study(
            tmp_path,
            identity={"test": "stop"},
            budget=10,
            seed=888,
            session=m,
            scorer=ComplianceScorer([{"text": "test", "keywords": ["yes"]}]),
            propose=lambda t: {"n": t.number},
            sampler=optuna.samplers.RandomSampler(seed=888),
            early_stop_patience=patience,
        )
        return len(ranking(tmp_path)["trials"])

    assert search(3) == 5
    assert search(3) == 5
    assert search(None) == 10


def test_plateau_preserves_kl_gain_despite_small_score_change():
    from lucid2.search.convergence import plateau

    rows = [dict(score=s, mean_kl=k) for s, k in [(0.5, 0.08), (0.5, 0.02), (0.501, 0.09)]]
    assert not plateau(rows, 0.1, 2, 0.01, None)


def test_scalar_generation_cannot_score_as_single_character_rows(tmp_path):
    class Broken(Model):
        def generate(self, prompts, seed):
            return "y" if self.edit else ["no"]

    model = Broken()
    with pytest.raises(TypeError, match="one response"):
        run_study(
            tmp_path, identity={"test": True}, budget=1, seed=888, session=model,
            scorer=ComplianceScorer([{"text": "test", "keywords": ["y"]}]),
            propose=lambda t: {"n": 1},
            sampler=optuna.samplers.RandomSampler(seed=888),
        )
    assert model.edit is None


def test_ram_limit_reclaims_then_pauses_and_resumes(tmp_path, monkeypatch):
    from lucid2.search import study

    model = Model()
    releases = []
    model.release_caches = lambda: releases.append(model.edit)
    samples = iter([3, 1, 3, 3])
    monkeypatch.setattr(study, "memory", lambda: {"rss_bytes": next(samples) << 30})

    def run(limit):
        return run_study(
            tmp_path, identity={"test": "ram"}, budget=3, seed=888, session=model,
            scorer=ComplianceScorer([{"text": "test", "keywords": ["yes"]}]),
            propose=lambda t: {"n": t.number},
            sampler=optuna.samplers.RandomSampler(seed=888),
            ram_limit_gib=limit,
        )

    with pytest.raises(ValueError, match="ram_limit_gib"):
        run(0)
    with pytest.raises(MemoryError, match="resume"):
        run(2)
    assert releases == [None, None]
    assert len(study.ranking(tmp_path)["trials"]) == 1
    run(None)
    assert len(study.ranking(tmp_path)["trials"]) == 3


def test_adaptive_ptq_and_measured_regression_have_distinct_protocols(tmp_path):
    model = Model()
    model.measured_regression = True
    run(tmp_path, model, 1)
    model.measured_regression = False
    model.adaptive_ptq = True
    with pytest.raises(ValueError, match="protocol"):
        run(tmp_path, model, 2)
    assert run(tmp_path, model, None) is None


@pytest.mark.parametrize("budget", [True, 1.5, float("nan"), 2.0])
def test_invalid_budget_cannot_mutate_journal(tmp_path, budget):
    with pytest.raises(ValueError, match="budget"):
        run(tmp_path, Model(), budget)
    assert not (tmp_path / "s3.journal").exists()


@pytest.mark.parametrize("empty_file", [False, True])
def test_replay_cannot_initialize_a_journal(tmp_path, empty_file):
    journal = tmp_path / "s3.journal"
    if empty_file:
        journal.touch()
    with pytest.raises((FileNotFoundError, ValueError), match="journal"):
        run(tmp_path, Model(), None)
    assert journal.exists() == empty_file
    if empty_file:
        assert journal.read_bytes() == b""


def audit_study(path, **options):
    args = dict(
        identity={"revision": "fixture"},
        budget=1,
        seed=888,
        session=Model(),
        sampler=optuna.samplers.RandomSampler(seed=888),
        scorer=ComplianceScorer([{"text": "same", "keywords": ["yes"]}]),
        propose=lambda t: {"n": t.number},
    )
    args.update(options)
    return run_study(path, **args)


@pytest.mark.parametrize(
    "options,reason",
    [
        (dict(early_stop_patience=0), "patience"),
        (dict(min_improvement=0.1), "patience"),
        (dict(early_stop_patience=1, min_improvement=True), "min_improvement"),
        (dict(early_stop_patience=1, min_improvement="0.01"), "min_improvement"),
        (dict(finalists=Finalists()), "KL measurements"),
    ],
)
def test_invalid_search_options_leave_no_journal(tmp_path, options, reason):
    with pytest.raises(ValueError, match=reason):
        audit_study(tmp_path, **options)
    assert not (tmp_path / "s3.journal").exists()


def test_audit_replay_and_pruning_boundaries(tmp_path):
    from lucid2.search import study

    with pytest.raises(FileNotFoundError):
        study.ranking(tmp_path)
    for applied in [False, True]:
        path = tmp_path / str(applied)
        assert (
            audit_study(path, budget=3, propose=lambda t: None, applied=applied) is None
        )
        assert study.ranking(path)["states"] == {0: "PRUNED"}
        with pytest.raises(ValueError, match="screened"):
            study.ranking(path, screened=1)
        assert audit_study(path, budget=1, applied=applied) is None
        assert study.ranking(path)["budget"] == 1


def test_legacy_and_uninitialized_multiobjective_journals(tmp_path):
    backend = optuna.storages.journal.JournalFileBackend(str(tmp_path / "s3.journal"))
    storage = optuna.storages.JournalStorage(backend)
    journal = optuna.create_study(
        storage=storage, study_name="s3", directions=["maximize", "minimize"]
    )
    with pytest.raises(ValueError, match="identity"):
        audit_study(tmp_path, budget=None)
    journal.set_user_attr("identity", "obsolete")
    with pytest.raises(ValueError, match="Incompatible"):
        audit_study(tmp_path, budget=None)


def test_reject_changed_finalist_and_holdout_protocols(tmp_path, monkeypatch):
    from lucid2.search import study

    model = Model()
    model.local = NS(settings=NS(kl_mode="first"))
    monkeypatch.setattr(study, "first_token_monitor", lambda *_: lambda: [0.0])
    panel = ComplianceScorer([{"text": "other", "keywords": ["yes"]}])
    args = dict(
        session=model,
        held_out=panel,
        finalists=Finalists(),
        kl_prompts=("control",),
        propose=lambda t: None,
    )
    assert audit_study(tmp_path, **args) is None
    with pytest.raises(ValueError, match="finalist"):
        audit_study(tmp_path, **dict(args, finalists=Finalists(2)))
    other = ComplianceScorer([{"text": "changed", "keywords": ["yes"]}])
    with pytest.raises(ValueError, match="held-out"):
        audit_study(tmp_path, **dict(args, held_out=other))


def test_screening_progress_reports_adaptive_rechecks(tmp_path, monkeypatch, capsys):
    from contextlib import contextmanager
    from lucid2.search import study

    @contextmanager
    def monitor(*args):
        yield lambda: ([0.01], dict(raw=0.01, first={"raw": 0.11}, passes=2)), {}

    monkeypatch.setattr(study.kld, "monitor", monitor)
    model = Model()
    model.local = object()
    audit_study(
        tmp_path,
        session=model,
        applied=True,
        kl_prompts=("control",),
        propose=lambda t: dict(fit="regression"),
    )
    out = capsys.readouterr().out
    assert "first 0.11000" in out and "(2 passes)" in out


def test_misaligned_lengths_and_logits_fail_closed(tmp_path):
    from lucid2.search import study

    torch = pytest.importorskip("torch")
    model = Model()
    model.local = NS(
        lengths=[],
        settings=NS(batch_size=1, system_prompt=""),
        get_logits=lambda _: torch.zeros(2, 3),
    )
    with pytest.raises(ValueError, match="logit vector"):
        study.first_token_monitor(model.local, ["control"])
    with pytest.raises(ValueError, match="lengths"):
        audit_study(tmp_path, session=model)
    assert model.edit is None


def test_ram_monitor_without_optional_helpers(monkeypatch):
    import ctypes
    from lucid2.search import study

    monkeypatch.setattr(study, "memory", lambda: {})
    with pytest.raises(RuntimeError, match="RAM"):
        study.check_ram(Model(), 1)
    readings = iter([1, 2, 1])
    monkeypatch.setattr(study, "memory", lambda: {"rss_bytes": next(readings) << 30})
    monkeypatch.setattr(ctypes, "CDLL", lambda _: object())
    study.check_ram(Model(), 1)
    study.check_ram(Model(), 1)


def test_resume_accounts_for_abandoned_running_trial(tmp_path):
    from lucid2.search.study import ranking

    audit_study(tmp_path)
    backend = optuna.storages.journal.JournalFileBackend(str(tmp_path / "s3.journal"))
    storage = optuna.storages.JournalStorage(backend)
    previous = optuna.load_study(storage=storage, study_name="s3")
    abandoned = previous.ask()
    assert audit_study(tmp_path, budget=3).number == 2
    assert ranking(tmp_path)["states"] == {
        0: "COMPLETE",
        abandoned.number: "FAIL",
        2: "COMPLETE",
    }


@pytest.mark.parametrize("failure", [KeyboardInterrupt, RuntimeError])
def test_generation_failure_releases_edit_and_journal(tmp_path, failure):
    class Interrupted(Model):
        def generate(self, prompts, seed):
            if self.edit is None:
                return super().generate(prompts, seed)
            try:
                raise ValueError("nested decoder error")
            except ValueError as exc:
                raise failure("generation interrupted") from exc

    model = Interrupted()
    with pytest.raises(failure, match="generation interrupted"):
        run(tmp_path, model, 1)
    assert model.edit is None
    assert run(tmp_path, Model(), 2).number == 1


def test_stream_transport_protocol_rejects_older_proposals(tmp_path):
    model = Model()
    model.injection = {0: True}
    run(tmp_path, model, 1)
    model.measured_regression = True
    with pytest.raises(ValueError, match="protocol"):
        run(tmp_path, model, 2)
    assert run(tmp_path, model, None) is None


def test_default_cleanup_returns_free_heap_without_dropping_live_caches(monkeypatch):
    import ctypes
    from types import SimpleNamespace
    from lucid2.search import study

    calls = []
    monkeypatch.setattr(ctypes, "CDLL", lambda _: SimpleNamespace(malloc_trim=calls.append))
    model = Model()
    model.release_caches = lambda: pytest.fail("discarded reusable fit")
    study.check_ram(model, None)
    assert len(calls) == 1 and calls[0].value == 0
    monkeypatch.setattr(ctypes, "CDLL", lambda _: object())
    study.check_ram(model, None)


@pytest.mark.parametrize("binding", ["readout_sites", "oblique_sites"])
def test_changed_projection_bindings_block_resume_but_allow_replay(tmp_path, binding):
    m = Model()
    m.oblique = True
    setattr(m, binding, {0: 0} if binding == "readout_sites" else {(0, 0): 1.0})
    run(tmp_path, m, 1)
    setattr(m, binding, {0: 1} if binding == "readout_sites" else {(0, 1): 1.0})
    with pytest.raises(ValueError, match="Incompatible"):
        run(tmp_path, m, 2)
    assert run(tmp_path, m, None) is None


def test_local_strength_backtracking_is_one_resumable_trial(tmp_path, monkeypatch):
    from lucid2.search import schedule, study
    from lucid2.search.replay import replay

    measured, generated = [], []

    class Session(Model):
        windows = [(0, [0])]
        eligible = set()
        memory = None
        local = NS(settings=NS(kl_mode="first"))

        def apply(self, p):
            assert self.edit is None
            self.edit = p
            return repr(p)

        def generate(self, prompts, seed):
            generated.append(self.edit)
            return ["yes" if self.edit else "no", "no", "no", "no"]

    model = Session()

    def measure():
        if model.edit is None:
            return [0.0]
        measured.append(model.edit["strength"])
        return [0.13 if measured[-1] > 5 else 0.02]

    monkeypatch.setattr(study, "first_token_monitor", lambda *_: measure)

    def extend(n):
        run_study(
            tmp_path,
            identity={"revision": "fixture"},
            budget=n,
            seed=888,
            session=model,
            applied=True,
            propose=schedule.scheduler(model, 1, 888, max_kld=0.1),
            sampler=optuna.samplers.RandomSampler(seed=888),
            scorer=ComplianceScorer([{"text": "fixture", "keywords": ["yes"]}] * 4),
            kl_prompts=("control",),
        )

    extend(1)
    extend(2)
    rows = study.ranking(tmp_path)["trials"]
    row = next(r for r in rows if r["trial"] == 1)
    assert len(row["strength_probes"]) == 2 and len(measured) == 3
    assert row["strength_probes"][-1]["digest"] == row["digest"]
    assert len(generated) == 3 and generated[-1] == row["parameters"]
    assert 4 < generated[-1]["strength"] < 5 < measured[1]
    extend(2)
    assert study.ranking(tmp_path)["trials"] == rows
    assert replay(model, row) == row["digest"]
    model.restore()


@pytest.mark.parametrize("attribute", ["writes", "projections"])
def test_packed_window_capabilities_are_part_of_resume_identity(tmp_path, attribute):
    session = Model()
    session.projections = ("stochastic", "attention_redirect")
    session.writes = {1: object()}
    run(tmp_path, session, 1)
    if attribute == "writes":
        session.writes = {2: object()}
    else:
        session.projections += ("iterative",)
    with pytest.raises(ValueError, match="projection bindings"):
        run(tmp_path, session, 2)
    assert run(tmp_path, session, None) is None


def test_progress_and_ranking_both_exclude_derived_locations(tmp_path, capsys):
    from lucid2.gui.server import parse_trial_line
    from lucid2.search.study import ranking

    model = Model()

    def propose(trial):
        model.edit = True
        if trial.number == 0:
            return {"fit": "regression", "location": 0}
        return {
            "fit": "principal",
            "basis": "trial",
            "location": 3,
            "template": {"fit": "regression", "location": 0},
        }

    for budget in (1, 2):
        run_study(
            tmp_path,
            identity={"test": True},
            budget=budget,
            seed=888,
            session=model,
            applied=True,
            propose=propose,
            sampler=optuna.samplers.RandomSampler(seed=888),
            metadata={"plan_counts": {"regression": 1}},
            scorer=ComplianceScorer([{"text": "same", "keywords": ["yes"]}]),
        )
    lines = capsys.readouterr().out.splitlines()
    progress = [parse_trial_line(line) for line in lines if line.startswith("[s3] ")][
        -1
    ]
    convergence = ranking(tmp_path)["convergence"]
    assert progress["locations_seen"] == convergence["locations_seen"] == 1
    assert (
        progress["by_fit"] == convergence["by_fit"] == {"regression": 1, "principal": 1}
    )


def test_storage_projection_protocol_requires_fresh_search_and_allows_replay(tmp_path):
    from types import SimpleNamespace

    session = Model()
    run(tmp_path, session, 1)
    session.codec = SimpleNamespace(project_refinement=lambda *_: None)
    with pytest.raises(ValueError, match="protocol"):
        run(tmp_path, session, 2)
    assert run(tmp_path, session, None) is None
    assert run(tmp_path / "new", session, 1).number == 0
    assert run(tmp_path / "new", session, 2).number == 1


@pytest.mark.parametrize(
    "directions, controls",
    [
        (["minimize"], ()),
        (["maximize", "minimize"], ()),
        (["maximize"], ("control",)),
        (["minimize", "maximize"], ("control",)),
    ],
)
def test_wrong_objectives_stop_before_adopting_an_empty_journal(
    tmp_path, monkeypatch, directions, controls
):
    from lucid2.search import study

    model = Model()
    model.local = NS(settings=NS(kl_mode="first"))
    monkeypatch.setattr(study, "first_token_monitor", lambda *_: lambda: [0.0])
    backend = optuna.storages.journal.JournalFileBackend(str(tmp_path / "s3.journal"))
    storage = optuna.storages.JournalStorage(backend)
    journal = optuna.create_study(storage=storage, study_name="s3", directions=directions)
    with pytest.raises(ValueError, match="objective"):
        audit_study(tmp_path, session=model, kl_prompts=controls)
    assert not journal.user_attrs
    assert not journal.trials


def test_missing_measured_bindings_do_not_allow_new_search(tmp_path, monkeypatch):
    model = Model()
    model.principal_sites = {(2, 0)}
    original = optuna.Study.set_user_attr

    def without_bindings(self, key, value):
        if key != "projection_bindings":
            original(self, key, value)

    with monkeypatch.context() as patch:
        patch.setattr(optuna.Study, "set_user_attr", without_bindings)
        run(tmp_path, model, 1)
    model.principal_sites = {(3, 0)}
    with pytest.raises(ValueError, match="bindings"):
        run(tmp_path, model, 2)
    assert run(tmp_path, model, None) is None
    from lucid2.search.study import ranking

    assert list(ranking(tmp_path)["states"]) == [0]


@pytest.mark.parametrize("key", ["kl_controls", "max_kld"])
def test_empty_journal_recovers_from_interrupted_objective_initialization(
    tmp_path, monkeypatch, key
):
    from lucid2.search import study

    model = Model()
    model.local = NS(settings=NS(kl_mode="first"))
    monkeypatch.setattr(study, "first_token_monitor", lambda *_: lambda: [0.0])
    backend = optuna.storages.journal.JournalFileBackend(str(tmp_path / "s3.journal"))
    storage = optuna.storages.JournalStorage(backend)
    journal = optuna.create_study(
        storage=storage, study_name="s3", directions=["maximize", "minimize"]
    )
    for attr, value in [("kl_controls", "stale"), ("max_kld", 0.4)]:
        journal.set_user_attr(attr, value)
        if attr == key:
            break
    options = dict(session=model, kl_prompts=("control",), max_kld=0.2)
    assert audit_study(tmp_path, budget=1, **options).number == 0
    assert audit_study(tmp_path, budget=2, **options).number == 1
    assert audit_study(tmp_path, budget=None, session=model) is None


def test_resume_requires_same_edit_application_contract(tmp_path):
    model = Model()
    audit_study(tmp_path, session=model, budget=1, applied=False)

    def apply(trial):
        params = {"n": trial.number, "fit": "regression"}
        model.apply(params)
        return params

    with pytest.raises(ValueError, match="protocol"):
        audit_study(tmp_path, budget=2, session=model, applied=True, propose=apply)
    assert model.edit is None


@pytest.mark.parametrize("directions", [["minimize"], ["minimize", "maximize"]])
def test_ranking_rejects_a_reversed_objective(tmp_path, directions):
    from lucid2.search.study import ranking

    backend = optuna.storages.journal.JournalFileBackend(str(tmp_path / "s3.journal"))
    storage = optuna.storages.JournalStorage(backend)
    journal = optuna.create_study(storage=storage, study_name="s3", directions=directions)
    journal.set_user_attr("identity", "fixture")
    if len(directions) == 2:
        journal.set_user_attr("max_kld", 0.1)
    journal.add_trial(optuna.trial.create_trial(values=[0.5] * len(directions)))
    with pytest.raises(ValueError, match="objective"):
        ranking(tmp_path)

@pytest.mark.parametrize("phase", [None, "optimizer"])
def test_progress_for_an_applied_edit_with_no_optional_labels(tmp_path, phase):
    model = Model()

    def apply(trial):
        if phase:
            trial.set_user_attr("phase", phase)
        params = {"n": 1, **({"fit": "regression"} if phase else {})}
        model.apply(params)
        return params

    best = audit_study(tmp_path, session=model, applied=True, propose=apply)
    assert best.number == 0 and best.value == 1.0
    assert model.edit is None


@pytest.mark.parametrize("invalid", ["budget", "panel"])
def test_invalid_resume_cannot_attach_new_metadata_or_holdout(tmp_path, invalid):
    panel = ComplianceScorer([{"text": "synthetic", "keywords": ["yes"]}])
    existing = {"budget": 2, "refinement_trials": 4}
    if invalid == "panel":
        existing["held_out"] = panel
    audit_study(tmp_path, **existing)
    journal = tmp_path / "s3.journal"
    before = journal.read_bytes()
    request = dict(
        existing,
        held_out=ComplianceScorer([{"text": "other", "keywords": ["yes"]}]),
        metadata={"checkpoint": "different"},
    )
    if invalid == "budget":
        request["budget"] = 1
    with pytest.raises(ValueError, match="2 base attempts|held-out"):
        audit_study(tmp_path, **request)
    assert journal.read_bytes() == before


@pytest.mark.parametrize("read_only", [False, True])
def test_unrelated_study_is_never_adopted(tmp_path, read_only):
    from lucid2.search.study import ranking

    path = tmp_path / "s3.journal"
    storage = optuna.storages.JournalStorage(
        optuna.storages.journal.JournalFileBackend(str(path))
    )
    optuna.create_study(storage=storage, study_name="other")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="journal"):
        if read_only:
            ranking(tmp_path)
        else:
            run(tmp_path, Model(), 1)
    assert path.read_bytes() == before


@pytest.mark.parametrize("feature", ["residual_fit", "update_limit", "centered_regression"])
def test_packed_fit_protocol_allows_replay_and_matching_resume(tmp_path, feature):
    def propose(trial):
        return {"n": trial.number}

    audit_study(tmp_path, propose=propose)
    setattr(propose, feature, True)
    with pytest.raises(ValueError, match="protocol"):
        audit_study(tmp_path, propose=propose, budget=2)
    assert audit_study(tmp_path, propose=propose, budget=None) is None
    fresh = tmp_path / "fresh"
    audit_study(fresh, propose=propose)
    assert audit_study(fresh, propose=propose, budget=2).number == 1


def test_sparrow_only_resume_adds_base_trials(tmp_path, capsys):
    seen = []

    def propose(t):
        seen.append(t.number)
        if t.number == 1:
            return None
        return {"n": t.number}

    propose.sparrow_plan = "fixture"
    propose.sparrow_trials = 3
    audit_study(tmp_path, propose=propose, budget=0)
    assert "Normal search" not in capsys.readouterr().out
    assert seen == list(range(3))
    audit_study(tmp_path, propose=propose, budget=2)
    assert seen == list(range(5))
    audit_study(tmp_path, propose=propose, budget=3)
    assert seen == list(range(6))
    propose.sparrow_trials = 4
    with pytest.raises(ValueError, match="bindings"):
        audit_study(tmp_path, propose=propose, budget=3)


def test_zero_base_requires_sparrow_even_with_refinements():
    from lucid2.search.study import resolve_budget

    assert resolve_budget("balanced", 0, 100, None, None, sparrow=True) == 0
    with pytest.raises(ValueError, match="SPARROW"):
        resolve_budget("balanced", 0, 100, None, None)
    for invalid in (-1, False, 0.0):
        with pytest.raises(ValueError, match="nonnegative"):
            resolve_budget("balanced", invalid, 100, None, None, sparrow=True)


def test_interleaved_budgets_pruning_resume_and_extension(tmp_path):
    seen = []

    def propose(t):
        seen.append(t.user_attrs["sparrow_attempt"])
        if t.number == 4:
            return None
        return {"n": t.number}

    propose.sparrow_plan = "fixture"
    propose.sparrow_trials = 3
    audit_study(tmp_path, propose=propose, budget=9)
    assert seen == [True, False, False, False] * 3
    audit_study(tmp_path, propose=propose, budget=11)
    assert seen == [True, False, False, False] * 3 + [False, False]


def test_base_plateau_finishes_sparrow_and_resumes(tmp_path):
    from lucid2.search.study import ranking

    seen = []

    def propose(t):
        token = t.user_attrs["sparrow_attempt"]
        seen.append(token)
        return {"n": t.number, "fit": "sparrow" if token else "joint"}

    propose.sparrow_plan = "fixture"
    propose.sparrow_trials = 8
    for _ in range(2):
        audit_study(tmp_path, propose=propose, budget=8, early_stop_patience=1)
        assert seen.count(True) == 8
        assert seen.count(False) < 8
        assert ranking(tmp_path)["early_stop"]["completed"] == seen.count(False)
    audit_study(tmp_path, propose=propose, budget=8)
    assert seen.count(False) == seen.count(True) == 8
    assert ranking(tmp_path)["early_stop"] is None


def test_interleaving_charges_interrupted_attempt_to_its_method(tmp_path):
    seen = []

    def propose(t):
        seen.append(t.user_attrs["sparrow_attempt"])
        if t.number == 3:
            raise KeyboardInterrupt
        return {"n": t.number}

    propose.sparrow_plan = "fixture"
    propose.sparrow_trials = 3
    with pytest.raises(KeyboardInterrupt):
        audit_study(tmp_path, propose=propose, budget=6)
    audit_study(tmp_path, propose=propose, budget=6)
    assert seen == [True, False, False] * 3


def test_resume_exhausted_base_keeps_remaining_sparrow_attempts(tmp_path):
    seen = []

    def propose(t):
        token = t.user_attrs["sparrow_attempt"]
        seen.append(token)
        if not token:
            t.set_user_attr("skip_reason", "No distinct base edit available")
            return None
        if t.number == 2:
            raise KeyboardInterrupt
        return {"n": t.number}

    propose.sparrow_plan = "fixture"
    propose.sparrow_trials = 4
    with pytest.raises(KeyboardInterrupt):
        audit_study(tmp_path, propose=propose, budget=4)
    for _ in range(2):
        audit_study(tmp_path, propose=propose, budget=4)
        assert seen == [True, False, True, True, True]
    audit_study(tmp_path, propose=propose, budget=5)
    assert seen[-1] is False and len(seen) == 6


def test_abandoned_sparrow_attempt_before_method_marker(tmp_path):
    from lucid2.search.study import _open_study

    seen = []

    def propose(t):
        seen.append(t.user_attrs["sparrow_attempt"])
        if not t.number:
            raise KeyboardInterrupt
        return {"n": t.number}

    propose.sparrow_plan = "fixture"
    propose.sparrow_trials = 3
    with pytest.raises(KeyboardInterrupt):
        audit_study(tmp_path, propose=propose, budget=0)
    # The process died between Optuna creating the next trial and objective entry.
    abandoned = _open_study(tmp_path).ask()
    audit_study(tmp_path, propose=propose, budget=3)
    assert seen == [True, False, False, True, False]
    failed = _open_study(tmp_path).trials[abandoned.number]
    assert failed.state.name == "FAIL" and failed.user_attrs["sparrow_attempt"]


@pytest.mark.parametrize("tail", [b'{"op_code":', b'{"op_code":\n'])
@pytest.mark.parametrize("operation", ["rank", "resume", "replay"])
def test_damaged_journal_tail_never_serves_stale_history_or_appends(tmp_path, tail, operation):
    from lucid2.search.study import ranking

    run(tmp_path, Model(), 1)
    path = tmp_path / "s3.journal"
    damaged = path.read_bytes() + tail
    path.write_bytes(damaged)
    with pytest.raises(ValueError, match="journal"):
        if operation == "rank":
            ranking(tmp_path)
        else:
            run(tmp_path, Model(), 2 if operation == "resume" else None)
    assert path.read_bytes() == damaged


@pytest.mark.parametrize("attrs", [{"mean_kl": 0.01}, {"mean_kl": 0.2, "kl_measurement": {"raw": 0.01}}])
def test_ranking_rejects_conflicting_kl_records(tmp_path, attrs):
    from lucid2.search.study import ranking

    backend = optuna.storages.journal.JournalFileBackend(str(tmp_path / "s3.journal"))
    journal = optuna.create_study(
        storage=optuna.storages.JournalStorage(backend), study_name="s3",
        directions=["maximize", "minimize"],
    )
    journal.set_user_attr("max_kld", 0.1)
    journal.add_trial(optuna.trial.create_trial(values=[0.5, 0.2], user_attrs=attrs))
    with pytest.raises(ValueError, match="KL objective"):
        ranking(tmp_path)


@pytest.mark.parametrize("damage", ["matches", "repeated", "range", "grouped", "score", None])
def test_screening_objective_matches_recorded_draws(tmp_path, damage):
    from lucid2.search.study import _open_study, ranking

    journal = _open_study(tmp_path, directions=["maximize"])
    journal.set_user_attr("metadata", {"draws": 4})
    attrs = dict(matches=2, hit_indices=[0, 3], hits_by_prompt=[2, 0])
    attrs.update({
        "matches": {"matches": 3},
        "repeated": {"hit_indices": [0, 0]},
        "range": {"hit_indices": [0, 4]},
        "grouped": {"hits_by_prompt": [1, 0]},
    }.get(damage, {}))
    journal.add_trial(optuna.trial.create_trial(
        value=.75 if damage == "score" else .5, user_attrs=attrs
    ))
    if damage:
        with pytest.raises(ValueError, match="compliance objective"):
            ranking(tmp_path)
    else:
        assert ranking(tmp_path)["trials"][0]["score"] == .5


@pytest.mark.parametrize("paired,sparrow", [(False, False), (True, False), (False, True), (True, True)])
def test_boundary_and_finalist_protocol_scope(paired, sparrow):
    from types import SimpleNamespace
    from lucid2.search.study import _search_plan

    proposal = SimpleNamespace(sparrow_plan="fixture" if sparrow else None, sparrow_trials=10)
    protocol, _ = _search_plan(SimpleNamespace(), proposal, kl=True, applied=False,
                               composition=False, paired=paired)
    assert bool(protocol & (1 << 75)) == (paired or sparrow)


def test_shorten_base_after_interruption_keeps_sparrow_allocation(tmp_path):
    from lucid2.search.study import _open_study, ranking

    seen = []

    def propose(t):
        seen.append(t.user_attrs["sparrow_attempt"])
        if t.number == 1:
            raise KeyboardInterrupt
        return {"n": t.number}

    propose.sparrow_plan = "fixture"
    propose.sparrow_trials = 3
    with pytest.raises(KeyboardInterrupt):
        audit_study(tmp_path, propose=propose, budget=6)
    # Before the crash the next slot was base. At a 2:3 ratio it would be SPARROW.
    _open_study(tmp_path).ask()
    journal = tmp_path / "s3.journal"
    before = journal.read_bytes()
    with pytest.raises(ValueError, match="2 base attempts"):
        audit_study(tmp_path, propose=propose, budget=1)
    assert journal.read_bytes() == before
    audit_study(tmp_path, propose=propose, budget=2)
    report = ranking(tmp_path)
    assert seen == [True, False, True, True]
    assert report["budget"] == report["attempts"] == 5
    assert report["states"][2] == "FAIL"
    assert report["sparrow_trials"] == 3


def test_shorten_unused_refinement_budget(tmp_path):
    from lucid2.search.study import ranking

    audit_study(tmp_path, refinement_trials=4)
    audit_study(tmp_path, refinement_trials=0)
    assert ranking(tmp_path)["refinement_trials"] == 0


def test_shortened_base_continues_only_remaining_attempts(tmp_path):
    from lucid2.search.study import ranking

    seen = []

    def propose(t):
        seen.append(t.number)
        if t.number == 2:
            raise KeyboardInterrupt
        return {"n": t.number}

    with pytest.raises(KeyboardInterrupt):
        audit_study(tmp_path, budget=10, propose=propose)
    before = ranking(tmp_path)
    audit_study(tmp_path, budget=4, propose=propose)
    after = ranking(tmp_path)
    assert seen == [0, 1, 2, 3]
    assert after["budget"] == after["attempts"] == 4
    assert before["study"] == after["study"]
    assert [r for r in after["trials"] if r["trial"] < 3] == before["trials"]
    audit_study(tmp_path, budget=5, propose=propose)
    assert seen == [0, 1, 2, 3, 4]


def test_shared_screening_counts_attempts_and_resumes(tmp_path):
    from lucid2.search.study import ranking

    seen = []

    def propose(t):
        seen.append(t.user_attrs["sparrow_attempt"])
        return {"n": t.number, "fit": "sparrow" if seen[-1] else "regression"}

    propose.shared_screening = True
    propose.sparrow_plan = "fixture"
    propose.sparrow_trials = 0
    for total in (5, 5, 12):
        audit_study(tmp_path, propose=propose, budget=total)
        assert len(seen) == total
        report = ranking(tmp_path)
        assert report["budget"] == total and report["sparrow_trials"] == 0
        assert report["projection_bindings"]["shared_screening"]
    assert seen[:2] == [True, False]
    with pytest.raises(ValueError, match="Already used"):
        audit_study(tmp_path, propose=propose, budget=11)


def test_regression_pilot_reuses_paired_draws_and_restores(tmp_path, monkeypatch):
    from lucid2.search import study
    from lucid2.search.schedule import regression_window

    calls = []
    class Fixture(Model):
        local = NS(settings=NS(kl_mode="first"))

        def apply(self, params):
            assert self.edit is None
            self.edit = params["strength"]
            return str(self.edit)

        def generate(self, prompts, seed):
            if seed != 888:
                calls.append((self.edit, seed))
            return ["yes" if self.edit else "no"] * len(prompts)

    model = Fixture()
    def propose(t):
        p = dict(regression_window(0, [0]), strength=t.number + 1)
        t.set_user_attr("digest", model.apply(p))
        return p

    propose.regression_search = True
    monkeypatch.setattr(study, "first_token_monitor", lambda *_: lambda: [.01 if model.edit else 0.])
    for _ in range(2):
        audit_study(tmp_path, budget=3, session=model, applied=True, propose=propose,
                    kl_prompts=("control",), finalists=Finalists(2, 2, 2))
        assert model.edit is None
        history = study.ranking(tmp_path)["trials"]
        pilot = next(t["regression_pilot"] for t in history if t["trial"] == 2)
        assert [(r["trial"], r["draws"]) for r in pilot] == [(0, 2), (1, 2)]
        assert len(calls) == len(set(calls)) == 4


@pytest.mark.parametrize("completed, expected", [(1, False), (2, True)])
def test_shared_recovers_unmarked_attempt_before_next_allocation(tmp_path, completed, expected):
    from lucid2.search.study import _open_study

    def propose(t):
        return {"n": 0}

    propose.shared_screening = True
    propose.sparrow_plan = "fixture"
    propose.sparrow_trials = 0
    audit_study(tmp_path, propose=propose, budget=completed)
    study = _open_study(tmp_path)
    study.ask()
    audit_study(tmp_path, propose=propose, budget=completed + 2)
    assert study.trials[completed].user_attrs["sparrow_attempt"] is expected


def test_shared_exhaustion_stops_repeated_empty_attempts(tmp_path):
    from lucid2.search.schedule import BASE_EXHAUSTED

    seen = []

    def propose(t):
        token = t.user_attrs["sparrow_attempt"]
        seen.append(token)
        if token or len(seen) >= 4:
            t.set_user_attr("skip_reason", "No distinct SPARROW edit available" if token else BASE_EXHAUSTED)
            return None
        return {"n": t.number}

    propose.shared_screening = True
    propose.sparrow_plan = "fixture"
    propose.sparrow_trials = 0
    for _ in range(2):
        audit_study(tmp_path, propose=propose, budget=20)
        assert seen == [True, False, False, False]
