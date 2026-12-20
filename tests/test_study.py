# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
import pytest

optuna = pytest.importorskip("optuna")
from filelock import FileLock, Timeout

from lucid2.eval.scorers.compliance_scorer import ComplianceScorer
from lucid2.search.study import run_study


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
    with pytest.raises(ValueError, match="increase"):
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


def test_legacy_window_replay_requires_the_original_checkpoint_and_plan(tmp_path):
    old = [[2, [1, 2]]]
    current = [[2, [1]], *old]
    model = Model()
    run(tmp_path, model, 1, windows=old)
    model.legacy_windows = old
    assert run(tmp_path, model, None, windows=current) is None
    with pytest.raises(ValueError, match="Incompatible"):
        run(tmp_path, model, 2, windows=current)
    with pytest.raises(ValueError, match="Incompatible"):
        run(tmp_path, model, None, "changed", windows=current)
    model.legacy_windows = []
    with pytest.raises(ValueError, match="Incompatible"):
        run(tmp_path, model, None, windows=current)


def test_stream_protocol_rejects_old_search_but_allows_replay(tmp_path):
    model = Model()
    run(tmp_path, model, 1)
    model.injection = {0: True}
    with pytest.raises(ValueError, match="protocol"):
        run(tmp_path, model, 2)
    assert run(tmp_path, model, None) is None
