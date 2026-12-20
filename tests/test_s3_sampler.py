# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
import pytest

optuna = pytest.importorskip("optuna")
torch = pytest.importorskip("torch")
from optuna.samplers import GPSampler

from lucid2.search.sampler import S3Sampler


@pytest.mark.parametrize("random_percent", [0, 100])
@torch.no_grad()
def test_sampler_fits_only_during_proposal(monkeypatch, random_percent):
    calls = []
    sample = GPSampler.sample_relative

    def track(self, study, trial, space):
        assert torch.is_grad_enabled()
        if space and trial.number >= 3:
            calls.append(trial.number)
        return sample(self, study, trial, space)

    monkeypatch.setattr(GPSampler, "sample_relative", track)
    sampler = S3Sampler(seed=1, n_startup_trials=3, random_percent=random_percent)
    study = optuna.create_study(sampler=sampler, direction="maximize")
    for i in range(5):
        trial = study.ask()
        category = trial.suggest_categorical("color", ["a", "b"])
        x = trial.suggest_float("size", 0.1, 1.0, log=True)
        assert not torch.is_grad_enabled()
        study.tell(trial, x + (category == "a"))
    assert calls == ([] if random_percent else [3, 4])
    assert len(study.trials) == 5


def test_duplicate_startup_skips_to_next_window():
    from types import SimpleNamespace as NS

    from lucid2.search.schedule import scheduler

    class Session:
        windows = ((2, (1, 2)), (5, (3, 5)))
        eligible = frozenset({(1, 0)})
        memory = None
        restored = 0

        def apply(self, p):
            return "same" if p["source"] == 2 else "unique"

        def restore(self):
            self.restored += 1

    s = Session()
    ask = scheduler(s, 4, 11)
    done = NS(state=NS(name="COMPLETE"), user_attrs={"cursor": 1, "digest": "same"})
    attrs = {}
    p = ask(NS(number=1, study=NS(trials=[done]), set_user_attr=attrs.__setitem__))
    assert s.restored == 2 and p["writers"] == [[3, 0], [5, 0]]
    assert attrs == {"cursor": 4, "digest": "unique", "duplicates": 2}


def test_unavailable_redirect_keeps_next_regression_in_budget():
    from types import SimpleNamespace as NS

    from lucid2.modifiers.shared_subspace_steering.targets import GradientUnavailable
    from lucid2.search.schedule import scheduler

    def apply(p):
        if p["fit"] == "redirection":
            raise GradientUnavailable("detached")
        return "fresh"

    session = NS(
        windows=[(0, [0]), (1, [1])],
        eligible={(0, 0)},
        memory={},
        apply=apply,
        restore=lambda: None,
    )
    t = NS(user_attrs={"cursor": 2, "digest": "old"}, state=NS(name="COMPLETE"))
    attrs = {}
    p = scheduler(session, 4, 1)(
        NS(study=NS(trials=[t]), number=2, set_user_attr=attrs.__setitem__)
    )
    assert p["fit"] == "regression" and attrs["redirect_unavailable"] == "detached"
    assert attrs["cursor"] == 4 and attrs["duplicates"] == 0
