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


def test_compliance_optimizer_ignores_kl_and_resumes_without_mutating_study():
    from copy import deepcopy
    from types import SimpleNamespace as NS

    from lucid2.search.sampler import proposals
    from lucid2.search.schedule import locations

    plan = list(locations(NS(windows=[(1, [1])], eligible={(1, 0)})))
    history = [NS(value=0.1, user_attrs={"parameters": p, "kl": 99}) for p in plan]
    history[1].value = 0.9
    history.append(NS(value=1.0, user_attrs={"parameters": dict(plan[0], parent=0)}))
    before = deepcopy(history)
    a = next(proposals(plan, history, 20))
    assert a["fit"] == "suppression" and "rank" not in a
    assert history == before
    history[1].user_attrs["kl"] = 0
    assert next(proposals(plan, history, 20)) == a
    history[2].value = 1
    assert next(proposals(plan, history, 20))["fit"] == "redirection"


def test_duplicate_or_unavailable_fit_does_not_exhaust_other_fits():
    from types import SimpleNamespace as NS

    from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit
    from lucid2.search.schedule import locations, scheduler

    seen = []

    def apply(p):
        seen.append(p["fit"])
        if p["fit"] == "suppression":
            raise IneligibleFit("empty span")
        return "fresh" if p["fit"] == "redirection" else "old"

    session = NS(
        windows=[(1, [1])],
        eligible={(1, 0)},
        memory={},
        apply=apply,
        restore=lambda: None,
    )
    history = [
        NS(
            state=NS(name="COMPLETE"),
            value=float(i == 0),
            user_attrs={"digest": "old", "parameters": p},
        )
        for i, p in enumerate(locations(session))
    ]
    attrs = {}
    p = scheduler(session, 3, 42)(
        NS(study=NS(trials=history), number=3, set_user_attr=attrs.__setitem__)
    )
    assert p["fit"] == "redirection"
    assert seen == ["regression", "suppression", "redirection"]
    assert attrs["duplicates"] == 1 and attrs["skipped_fit"] == "empty span"


def test_memory_explores_spans_then_refines_compliance_and_exhausts():
    from types import SimpleNamespace

    from lucid2.search.schedule import memory_candidate

    history = []

    def add(value, **params):
        history.append(
            SimpleNamespace(
                number=len(history), value=value, user_attrs={"parameters": params}
            )
        )

    for score, layer in [(0.8, 2), (0.7, 2), (0.5, 5)]:
        add(score, fit="regression", writers=[[layer, 0]])
    first = memory_candidate(history)
    assert first["parent"] == 0
    add(0.6, **first)
    second = memory_candidate(history)
    assert second["parent"] == 2
    add(0.95, **second)
    assert memory_candidate(history)["parent"] == 2
    history[-1].value = 0.1
    assert memory_candidate(history)["parent"] == 0
    history[-1].value = 0.95
    for _ in range(22):
        p = memory_candidate(history)
        assert p == memory_candidate(list(history))
        assert all(t.user_attrs["parameters"] != p for t in history)
        if (
            p["parent"] == 2
            and p["balance"]
            and not any(t.user_attrs["parameters"].get("balance") for t in history)
        ):
            assert (p["read"], p["write"]) == (1.0, 0.0)
        add(0.4, **p)
    assert memory_candidate(history) is None


def test_endpoint_shortlist_keeps_winners_and_retains_alternatives():
    from types import SimpleNamespace

    from lucid2.modifiers.shared_subspace_steering.engine import shortlist
    from lucid2.search.schedule import locations

    ranked = [(3, [0]), (3, [7]), (3, [3]), (7, [3]), (7, [3, 7])]
    planned = shortlist(ranked, 3)
    assert planned[:3] == [ranked[0], ranked[-1], ranked[2]]
    assert len(planned) == len(ranked) and all(p in planned for p in ranked)
    assert shortlist(ranked[:1], 3) == ranked[:1]
    assert shortlist(ranked[:2], 3) == ranked[:2]
    session = SimpleNamespace(windows=planned, eligible={(3, 0)})
    fits = [p["fit"] for p in locations(session)]
    assert fits.count("regression") == len(ranked)
    assert fits.count("redirection") == fits.count("suppression") == 1


def test_only_redirection_uses_orientation_and_ranking():
    from lucid2.search.sampler import space_for

    for fit in ("suppression", "regression"):
        assert not {"orientation", "ranking"}.intersection(space_for(fit, 3))
    space = space_for("redirection", 3)
    assert set(space["orientation"].choices) == {"projection", "contrast", "unsigned"}
    assert set(space["ranking"].choices) == {"power", "efficiency"}


def test_all_window_widths_and_sparse_layer_centers():
    from lucid2.modifiers.shared_subspace_steering.engine import Session
    from lucid2.search.schedule import locations

    session = Session.__new__(Session)
    layers = [0, 1, 2, 3, 4, 5, 6, 7, 10, 14, 18]
    session.writers = dict.fromkeys(layers)
    session.eligible = {(i, 0) for i in layers}
    session.good = session.bad = ["a", "b", "c"]
    session.g = {i: torch.zeros(3, 2) for i in layers}
    session.b = {i: torch.ones(3, 2) for i in layers}
    session.x = {(i, 0): torch.eye(6) for i in layers}
    session.injection = {}
    session.discover()
    intervals = {tuple(window) for source, window in session.windows}
    assert intervals == {
        tuple(layers[i:j])
        for i in range(len(layers))
        for j in range(i + 1, len(layers) + 1)
    }
    plan = list(locations(session))
    assert sum(p["fit"] == "suppression" for p in plan) == len(intervals)
    wide = next(
        p for p in plan if p["fit"] == "regression" and len(p["writers"]) == len(layers)
    )
    assert wide["center"] == 10
    assert max(len(w) for _, w in session.previous_windows) == 8
