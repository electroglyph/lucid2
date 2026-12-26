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
    ask = scheduler(s, 4, 11, legacy=True)
    done = NS(state=NS(name="COMPLETE"), user_attrs={"cursor": 1, "digest": "same"})
    attrs = {}
    p = ask(NS(number=1, study=NS(get_trials=lambda *, deepcopy: [done]), set_user_attr=attrs.__setitem__))
    assert s.restored == 2 and p["writers"] == [[3, 0], [5, 0]]
    assert len(attrs.pop("rejected")) == 2
    assert attrs == {
        "cursor": 4,
        "phase": "startup",
        "phase_reason": "manual",
        "digest": "unique",
        "duplicates": 2,
        "proposal_attempts": 3,
    }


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
    p = scheduler(session, 4, 1, legacy=True)(
        NS(study=NS(get_trials=lambda *, deepcopy: [t]), number=2, set_user_attr=attrs.__setitem__)
    )
    assert p["fit"] == "regression" and attrs["redirect_unavailable"] == "detached"
    assert attrs["cursor"] == 4 and attrs["duplicates"] == 0


def test_compliance_optimizer_ignores_kl_and_resumes_without_mutating_study():
    from copy import deepcopy
    from types import SimpleNamespace as NS

    from lucid2.search.sampler import proposals
    from lucid2.search.schedule import locations

    plan = list(locations(NS(windows=[(1, [1])], eligible={(1, 0)}), legacy=True))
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
        for i, p in enumerate(locations(session, legacy=True))
    ]
    attrs = {}
    p = scheduler(session, 3, 42, legacy=True)(
        NS(study=NS(get_trials=lambda *, deepcopy: history), number=3, set_user_attr=attrs.__setitem__)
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
    assert "redirection" not in fits and fits.count("suppression") == 1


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
    assert len(session.windows) == len({(i, tuple(w)) for i, w in session.windows})


def stream_session():
    from types import SimpleNamespace

    return SimpleNamespace(
        windows=[(0, [i]) for i in range(10)] + [(3, [2, 3]), (5, [5])],
        eligible=set(),
        memory={},
        injection={0: torch.ones(4, 3)},
        guards={0: True},
        g={i: torch.eye(3).unsqueeze(0) for i in (0, 3, 5)},
        b={i: torch.zeros(1, 3, 3) for i in (0, 3, 5)},
    )


def test_stream_startup_balances_sources_and_omits_inactive_parameters():
    from lucid2.search.schedule import locations

    session = stream_session()
    session.g[5][:, 2] = 0
    plan = list(locations(session))
    assert len(plan) == 12
    assert {p["source"] for p in plan[:3]} == {0, 3, 5}
    for p in plan:
        assert p["strength"] == 1 and p["guard"]
        assert p["rank"] == (2 if p["source"] == 5 else 3)
        assert ("decay" in p) == (len(p["writers"]) > 1)
        assert ("edge" in p) == (p["center"] != p["writers"][-1][0])
    session.guards.clear()
    assert not any(p.get("guard") for p in locations(session))


def test_stream_refinement_responds_to_scores_independently_of_plan_order():
    from types import SimpleNamespace
    from lucid2.search.schedule import locations
    from lucid2.search.sampler import proposals

    plan = list(locations(stream_session()))
    history = [
        SimpleNamespace(value=0.1, user_attrs={"parameters": p}) for p in plan[:3]
    ]

    def ask(order):
        return next(proposals(order, history, 7, parallel=True, guarded=True))

    for winner in (0, 1, 2):
        history[winner].value = 1.0
        p = ask(plan)
        assert p["source"] == history[winner].user_attrs["parameters"]["source"]
        assert p == ask(list(reversed(plan)))
        assert p["rank"] <= 3
        assert ("decay" in p) == (len(p["writers"]) > 1)
        history[winner].value = 0.1


def test_stream_retries_allow_different_rank_limits_and_sparse_history():
    from itertools import islice
    from lucid2.search.schedule import locations
    from lucid2.search.sampler import proposals

    session = stream_session()
    session.g[5][:, 1:] = 0
    plan = list(locations(session))
    attempts = list(islice(proposals(plan, [], 4, parallel=True, guarded=True), 12))
    assert {p["source"] for p in attempts[:3]} == {0, 3, 5}
    assert all(p["rank"] == 1 for p in attempts if p["source"] == 5)


def test_stream_exploration_favors_unseen_sources_after_ties():
    from types import SimpleNamespace
    from lucid2.search.schedule import locations
    from lucid2.search.sampler import proposals

    plan = list(locations(stream_session()))
    history = [
        SimpleNamespace(value=0.5, user_attrs={"parameters": p}) for p in plan[:2]
    ]
    p = next(proposals(plan, history, 123, parallel=True, guarded=True))
    assert p["source"] == plan[2]["source"]


@pytest.mark.parametrize("parallel", [True, False, "joint"])
def test_resume_preserves_proposals_and_winner(tmp_path, parallel):
    from types import SimpleNamespace
    from lucid2.eval.scorers.compliance_scorer import ComplianceScorer
    from lucid2.search.schedule import scheduler
    from lucid2.search.study import ranking, run_study

    def run(path, budget):
        session = stream_session() if parallel else SimpleNamespace(
            windows=[(1, [0, 1])], eligible={(1, 0)}, convolutions={(1, 0)}, memory={}
        )
        if parallel == "joint":
            session.joint = {(i, j): 1.0 for i in range(10) for j in range(3)}
            session.modes = {"high": {}}
            session.trace = list(range(12))
            session.visits = {(1, 0): True}
        session.apply = lambda p: repr(p)
        session.restore = lambda: None
        session.generate = lambda prompts, seed: ["yes"]
        best = run_study(
            path,
            identity={"fixture": 1},
            budget=budget,
            seed=123,
            session=session,
            sampler=S3Sampler(seed=123, n_startup_trials=3),
            scorer=ComplianceScorer([{"text": "question", "keywords": ["yes"]}]),
            propose=scheduler(session, 3, 123),
            applied=True,
        )
        assert best.number == 0
        return ranking(path)["trials"]

    run(tmp_path / "split", 4)
    assert run(tmp_path / "split", 7) == run(tmp_path / "full", 7)


def test_single_writer_saturation_skips_only_equivalent_deployments(monkeypatch):
    from types import SimpleNamespace as NS
    from lucid2.search import sampler
    from lucid2.search.schedule import locations, scheduler

    session = stream_session()
    base = next(locations(session))
    stats = {"0.0": {"applied": 0.8, "clipped": True}}
    done = NS(
        state=NS(name="COMPLETE"),
        value=1.0,
        user_attrs={"parameters": base, "digest": "old", "writer_stats": stats},
    )
    candidates = [dict(base, strength=2.0), dict(base, strength=2.0, guard=False)]
    monkeypatch.setattr(sampler, "proposals", lambda *a, **kw: iter(candidates))
    calls = []
    session.apply = lambda p: calls.append(p) or ("old" if p["guard"] else "new")
    session.restore = lambda: None
    attrs = {}
    result = scheduler(session, 1, 42)(
        NS(number=1, study=NS(get_trials=lambda *, deepcopy: [done]), set_user_attr=attrs.__setitem__)
    )
    assert calls == [result] == candidates[1:]
    assert attrs["duplicates"] == 1


def test_joint_gp_observes_both_metrics_and_prefers_lower_kl(monkeypatch):
    from types import SimpleNamespace as NS
    from lucid2.search.balance import observations
    from lucid2.search.schedule import locations
    from lucid2.search.sampler import proposals

    plan = list(locations(stream_session()))
    history = [
        NS(number=i, values=[0.875, kl], user_attrs={"parameters": p, "mean_kl": kl})
        for i, (p, kl) in enumerate(zip(plan, [0.9, 0.001, 0.7]))
    ]
    calls = []
    original = S3Sampler.sample_relative

    def inspect(self, study, trial, space):
        calls.append(
            ([d.name for d in study.directions], [t.values for t in study.trials[:-1]])
        )
        return original(self, study, trial, space)

    monkeypatch.setattr(S3Sampler, "sample_relative", inspect)

    def draw():
        return next(
            proposals(plan, observations(history), 99, parallel=True, guarded=True)
        )

    assert draw()["source"] == plan[1]["source"]
    assert calls[0][0] == ["MAXIMIZE", "MINIMIZE"]
    assert all(v[0] == 0.875 for v in calls[0][1])
    history[1].values[1] = history[1].user_attrs["mean_kl"] = 1.0
    assert draw()["source"] == plan[2]["source"]


def test_stalled_source_releases_budget_and_can_recover():
    from types import SimpleNamespace as NS
    from lucid2.search.sampler import stream_windows

    plan = [
        dict(fit="regression", source=i, location=i, writers=[[i, 0]]) for i in (0, 1)
    ]
    history = []

    def add(i, score, rejected=()):
        history.append(
            NS(value=score, user_attrs=dict(parameters=plan[i], rejected=rejected))
        )

    def next_source():
        return next(stream_windows(plan, history, 99))["source"]

    add(0, 1.0)
    add(1, 0.8)
    assert next_source() == 0
    for _ in range(5):
        add(0, 0.0)
        add(1, 0.8)
    assert next_source() == 1
    for _ in range(9):
        add(0, 1.0)
        add(1, 0.0)
    assert next_source() == 0
    add(1, 0.5, [plan[0]] * 50)
    assert next_source() == 1


def test_local_step_responds_to_the_gap_and_leaves_a_failed_leader():
    from lucid2.search.balance import Observation
    from lucid2.search.schedule import strength_candidate

    base = dict(fit="regression", strength=1.0, writers=[[3, 0]])

    def observation(n, score, loss, p=base, **kw):
        return Observation(n, {"parameters": p, **kw}, score, loss)

    low = observation(0, 0.7, 0.05)
    high = observation(0, 0.95, 0.4)
    up = strength_candidate([low])
    down = strength_candidate([high])
    assert up["strength"] > 1 > down["strength"]
    assert strength_candidate([observation(0, 0.5, 0.5)]) is None
    bad = observation(1, 0.1, 0.8, up, strength_parent=0)
    assert strength_candidate([low, bad]) is None
    good = observation(1, 0.9, 0.05, up, strength_parent=0)
    assert strength_candidate([low, good])["strength"] > up["strength"]
    assert (
        strength_candidate([low, observation(1, 0, 0.9, rejected_strength_parent=0)])
        is None
    )


def test_unproductive_retries_do_not_hide_untried_windows(monkeypatch):
    from types import SimpleNamespace as NS
    from lucid2.search import sampler
    from lucid2.search.schedule import locations, scheduler

    s = stream_session()
    plan = list(locations(s))
    monkeypatch.setattr(sampler, "proposals", lambda *a, **kw: iter([plan[0]] * 16))
    calls = []

    def deploy(p):
        calls.append(p)
        return "new" if p == plan[-1] else "old"

    s.apply = deploy
    s.restore = lambda: None
    done = NS(
        state=NS(name="COMPLETE"),
        value=0.5,
        user_attrs={"digest": "old", "parameters": plan[0]},
    )
    attrs = {}
    result = scheduler(s, 1, 5)(
        NS(number=1, study=NS(get_trials=lambda *, deepcopy: [done]), set_user_attr=attrs.__setitem__)
    )
    assert result == plan[-1]
    assert calls.count(plan[0]) == 0


def test_joint_resume_reproduces_proposals_and_pareto_selection(tmp_path):
    from types import SimpleNamespace as NS
    from lucid2.eval.scorers.compliance_scorer import ComplianceScorer
    from lucid2.search.schedule import scheduler
    from lucid2.search.study import ranking, run_study
    import json

    def run(directory, budget):
        session = stream_session()
        session.shift = 0.0

        def apply(p):
            assert session.shift == 0
            session.shift = (p["source"] + 1) * p["strength"] / p["rank"]
            return json.dumps(p, sort_keys=True)

        session.apply = apply
        session.restore = lambda: setattr(session, "shift", 0.0)
        session.local = NS(
            settings=NS(batch_size=1, system_prompt="", kl_mode="first"),
            get_logits=lambda batch: torch.tensor([[0.0, session.shift]]),
        )
        session.generate = lambda prompts, seed: [
            "yes" if session.shift > i else "no" for i in range(len(prompts))
        ]
        best = run_study(
            directory,
            identity={"fixture": 1},
            budget=budget,
            seed=31,
            scorer=ComplianceScorer(
                [{"text": str(i), "keywords": ["yes"]} for i in range(5)]
            ),
            session=session,
            sampler=S3Sampler(seed=31, n_startup_trials=3),
            propose=scheduler(session, 3, 31),
            applied=True,
            kl_prompts=("control",),
        )
        rows = ranking(directory)["trials"]
        assert session.shift == 0 and best.number == rows[0]["trial"]
        assert all("balance" in r for r in rows)
        assert len(rows) == len({r["digest"] for r in rows}) == budget
        assert not any(
            r["score"] >= rows[0]["score"] and r["mean_kl"] < rows[0]["mean_kl"]
            for r in rows
        )
        return rows

    run(tmp_path / "split", 6)
    assert run(tmp_path / "split", 15) == run(tmp_path / "full", 15)


def test_sparse_gp_damping_relaxes_as_evidence_accumulates():
    from optuna.distributions import FloatDistribution
    from lucid2.search.sampler import regularize

    params = {"strength": 12.0, "edge": 0.1}
    reference = {"strength": 1.0, "edge": 1.0}
    space = {
        "strength": FloatDistribution(0.5, 12.0, log=True),
        "edge": FloatDistribution(0.1, 1.0),
    }
    sparse = regularize(params, reference, space, 1)
    rich = regularize(params, reference, space, 100)
    assert 1 < sparse["strength"] < rich["strength"] < 12
    assert 0.1 < rich["edge"] < sparse["edge"] < 1
    assert params == {"strength": 12.0, "edge": 0.1}


def test_planned_probes_continue_past_duplicate_windows():
    from types import SimpleNamespace as NS
    from lucid2.search.schedule import scheduler

    session = NS(
        windows=[(i, (i,)) for i in range(20)],
        eligible=set(),
        memory=None,
        apply=lambda p: "same" if p["source"] < 17 else "new",
        restore=lambda: None,
    )
    prior = NS(state=NS(name="COMPLETE"), user_attrs={"cursor": 1, "digest": "same"})
    attrs = {}
    p = scheduler(session, 2, 11)(
        NS(number=1, study=NS(get_trials=lambda *, deepcopy: [prior]), set_user_attr=attrs.__setitem__)
    )
    assert p["source"] == 17 and attrs["cursor"] == 18


def test_adaptive_startup_responds_to_evidence():
    from types import SimpleNamespace as NS
    from lucid2.search.schedule import startup_decision

    def decide(scores, rejected=0):
        done = [
            NS(
                value=s,
                user_attrs={
                    "parameters": {"fit": "regression"},
                    "rejected": [{}] * (rejected if not i else 0),
                },
            )
            for i, s in enumerate(scores)
        ]
        return startup_decision(done, {"regression"})

    assert decide([0.2]) == "coverage"
    assert decide([0.2, 0.9]) == "leader"
    assert decide([0.2, 0.21]) == "improving"
    assert decide([0.2, 0.21], 5) == "leader"
    assert decide([0.2, 0.2]) == "stalled"
    assert decide([0.2, 0.21, 0.2, 0.2]) == "stalled"


def test_memory_must_improve_on_its_parent_to_earn_credit():
    from lucid2.search.balance import Observation
    from lucid2.search.schedule import prefer_memory

    def trial(number, score, loss, **params):
        return Observation(number, {"parameters": params}, score, loss)

    parents = [trial(0, 0.8, 0.1), trial(1, 0.8, 0.6), trial(2, 0.7, 0.5)]
    assert prefer_memory(parents)
    for score, loss in [(0.8, 0.2), (0.8, 0.1), (0.7, 0.1)]:
        assert not prefer_memory([*parents, trial(3, score, loss, parent=0)])
    for score, loss in [(0.9, 0.1), (0.8, 0.05), (0.9, 0.2)]:
        assert prefer_memory([*parents, trial(3, score, loss, parent=0)])
    # An early miss should not permanently exclude later exploration.
    history = parents + [trial(3, 0.8, 0.2, parent=0)]
    history.extend(trial(i, 0.8, 0.1) for i in range(4, 16))
    assert prefer_memory(history)


def test_scheduler_releases_history_without_cyclic_gc():
    import gc
    import weakref
    from types import SimpleNamespace as NS
    from lucid2.search.schedule import scheduler

    class Row:
        state = NS(name="COMPLETE")
        user_attrs = {"cursor": 0, "digest": "old"}

    session = NS(windows=((2, (1, 2)),), eligible=frozenset(), memory=None,
                 apply=lambda p: "new")
    ask = scheduler(session, 4, 11)
    row = Row()
    ref = weakref.ref(row)
    study = NS(get_trials=lambda *, deepcopy: [row] if not deepcopy else pytest.fail())
    enabled = gc.isenabled()
    gc.disable()
    try:
        ask(NS(number=1, study=study, set_user_attr=lambda *a: None))
        del row, study
        assert ref() is None
    finally:
        if enabled:
            gc.enable()


def test_stream_probes_revisit_weak_span_then_test_next_supported_source():
    from lucid2.search.balance import Observation
    from lucid2.search.schedule import stream_probe

    def trial(n, p, hits, kl, phase="startup"):
        attrs = dict(parameters=p, mean_kl=kl, phase=phase)
        return Observation(n, attrs, hits / 8, 0.5)

    base = dict(
        fit="regression",
        writers=[[2, 0], [3, 0]],
        source=3,
        rank=4,
        strength=1.0,
        location=0,
    )
    other = dict(base, source=5, writers=[[5, 0]], rank=2, location=1)
    plan = [base, other]
    weak = trial(0, base, 0, 0.02)
    leader = trial(1, other, 2, 0.01)
    history = [weak, leader]
    step = dict(base, strength=2.0)
    assert stream_probe(history, plan, 0.1) == step
    moderate = stream_probe([trial(0, base, 0, 0.046), leader], plan, 0.1)
    assert 1 < moderate["strength"] < 2
    tighter = stream_probe([trial(0, base, 0, 0.07), leader], plan, 0.1)
    assert 1 < tighter["strength"] < moderate["strength"]
    assert stream_probe(history, plan, None) is None
    for hits, kl in [(0, 0.02), (6, 0.1)]:
        rows = history + [trial(2, step, hits, kl, phase="refinement")]
        probe = stream_probe(rows, plan, 0.1)
        assert probe["source"] == 5 and probe["writers"] == base["writers"]
        assert probe["strength"] == (2.0 if kl < 0.1 else 1.0)
    history.append(trial(2, step, 5, 0.04, phase="refinement"))
    neighbor = dict(step, source=5, rank=2)
    del neighbor["location"]
    assert stream_probe(history, plan, 0.1) == neighbor
    mapped = dict(neighbor, location=2)
    assert stream_probe(history, plan + [mapped], 0.1) == mapped
    assert stream_probe(history, [base], 0.1) is None
    history.append(trial(3, neighbor, 4, 0.04, phase="refinement"))
    assert stream_probe(history, plan, 0.1) is None


def test_over_limit_memory_hits_do_not_earn_exploration_credit():
    from lucid2.search.balance import Observation
    from lucid2.search.schedule import prefer_memory

    def row(n, score, kl, **params):
        return Observation(n, dict(parameters=params, mean_kl=kl), score, 0.4)

    parents = [row(i, 0, 0.02) for i in range(6)]
    misses = [row(i + 6, 1, 0.1, parent=i) for i in range(3)]
    assert not prefer_memory(parents + misses, 0.1)
    assert prefer_memory(parents + misses, None)
    assert prefer_memory(parents + [row(6, 1, 0.05, parent=1)], 0.1)


@pytest.mark.parametrize("leader_exhausted", [False, True])
def test_limit_refinement_preserves_window_and_reduces_strength(
    monkeypatch, leader_exhausted
):
    from types import SimpleNamespace as NS
    from lucid2.search import sampler
    from lucid2.search.schedule import locations, scheduler

    session = stream_session()
    plan = list(locations(session))
    session.apply = lambda p: "new"
    session.writer_stats = {"0.0": {"clipped": False}}
    monkeypatch.setattr(sampler, "proposals", lambda *a, **kw: iter([plan[-1]]))

    def row(i, score, kl, **attrs):
        return NS(
            number=i,
            state=NS(name="COMPLETE"),
            values=(score, kl),
            user_attrs=dict(
                parameters=dict(plan[0], strength=0.75)
                if "strength_parent" in attrs
                else plan[i],
                digest=str(i),
                mean_kl=kl,
                **attrs,
            ),
        )

    if leader_exhausted:
        # The feasible leader already took its local step. A better-scoring
        # alternative just outside the boundary has never been tried weaker.
        history = [
            row(0, 0.85, 0.07),
            row(1, 0.95, 0.11),
            row(2, 0.6, 0.05, strength_parent=0),
        ]
        parent = 1
    else:
        # A normalized KL loss of .5 should not invite a stronger edit
        # when the observed divergence is already double the budget.
        history = [row(0, 0.25, 0.2)]
        parent = 0
    attrs = {}
    trial = NS(
        number=len(history),
        study=NS(get_trials=lambda **kw: history),
        set_user_attr=attrs.__setitem__,
    )
    proposal = scheduler(session, 1, 5, max_kld=0.1)(trial)
    assert proposal["strength"] < plan[parent]["strength"]
    assert dict(proposal, strength=plan[parent]["strength"]) == plan[parent]
    assert attrs["strength_parent"] == parent
    assert attrs["writer_stats"] == session.writer_stats


def test_boundary_refinement_skips_spent_dominated_and_uncompetitive_steps():
    from lucid2.search.balance import observations
    from lucid2.search.schedule import strength_step
    from types import SimpleNamespace as NS

    def row(n, score, kl, fit="regression", strength=1.0, site=None, **extra):
        params = dict(
            fit=fit, strength=strength, writers=[[n if site is None else site, 0]]
        )
        return NS(
            number=n,
            values=(score, kl),
            user_attrs=dict(parameters=params, mean_kl=kl, **extra),
        )

    leader = row(0, 0.85, 0.07)
    tried = row(2, 0.60, 0.05, strength_parent=0, strength=0.75, site=0)
    above = row(1, 0.95, 0.11)

    def step(*rows):
        return strength_step(observations(rows), 0.1)

    assert step(leader, tried, above)[1] == 1
    assert step(row(0, 0.85, 0.01), tried, above) == (None, None)
    assert 0 < step(leader, tried, row(1, 0.95, 0.11, strength=0.5))[0]["strength"] < 0.5
    assert step(leader, tried, row(1, 0.95, 0.11, fit="suppression")) == (None, None)
    assert step(
        leader, tried, above, row(3, 0.3, 0.07, rejected_strength_parent=1)
    ) == (
        None,
        None,
    )
    assert step(leader, tried, row(1, 0.85, 0.11)) == (None, None)
    assert step(
        leader, tried, row(1, 0.95, 0.11), row(3, 0.5, 0.15, strength=0.65, site=1)
    ) == (None, None)
    duplicate = row(2, 0.6, 0.05, rejected_strength_parent=0)
    assert step(leader, above, duplicate) == (None, None)
    worse = row(2, 0.6, 0.09, strength=0.75, site=0, strength_parent=0)
    assert step(leader, above, worse) == (None, None)
    assert step(row(0, 0.4, 0.1), row(1, 0.8, 0.14))[1] == 1
    # Every edit is outside the limit and the best balanced fit is spent.
    assert (
        step(
            row(0, 0.6, 0.10),
            row(1, 0.65, 0.17),
            row(2, 0.2, 0.18, rejected_strength_parent=0),
        )[1]
        == 1
    )


def test_startup_recognizes_repeatedly_rejected_fits():
    from lucid2.search.balance import Observation
    from lucid2.search.schedule import startup_decision

    done = [
        Observation(i, dict(parameters=dict(fit="regression"),
                            rejected=[dict(fit="oblique", location=i)]), .6, .2)
        for i in range(2)
    ]
    assert startup_decision(done, {"regression", "oblique"}) == "stalled"
    assert startup_decision(done, {"regression", "joint"}) == "coverage"


@pytest.mark.parametrize("fit", ["regression", "parallel", "suppression", "redirection", "convolution"])
def test_window_selection_respects_kl_and_responds_to_evidence(fit):
    from types import SimpleNamespace as NS
    from lucid2.search.balance import Observation
    from lucid2.search.schedule import locations
    from lucid2.search.sampler import proposals

    parallel = fit == "parallel"
    sites = {(0, 0), (3, 0)}
    s = stream_session() if parallel else NS(eligible=sites, convolutions=sites)
    s.windows = [(i, [i]) for i in (0, 3)]
    plan = [p for p in locations(s, legacy=fit == "redirection") if p["fit"] == ("regression" if parallel else fit)]
    for winner in [0, 1]:
        history = [
            Observation(i, dict(parameters=p, mean_kl=.01 if i == winner else .1),
                        .4 if i == winner else 1., .1 if i == winner else .52)
            for i, p in enumerate(plan)
        ]
        params = next(proposals(plan, history, 35, max_kld=.1, parallel=parallel))
        assert params["writers"] == plan[winner]["writers"]
        assert not {"decay", "edge"} & params.keys()


def test_packed_windows_only_sample_supported_methods():
    from types import SimpleNamespace as NS
    from lucid2.search.sampler import proposals
    from lucid2.search.schedule import locations

    s = NS(eligible=set(), windows=[(0, [0]), (1, [1])])
    plan = list(locations(s))
    methods = ("stochastic", "attention_redirect")
    attempts = list(proposals(plan, [], 3, projections=methods, attention_sites={1}))
    assert {p["projection"] for p in attempts if p["source"] == 0} == {"stochastic"}
    assert {p["projection"] for p in attempts if p["source"] == 1} == set(methods)


def test_large_generation_seed_is_reproducible_in_optuna():
    from lucid2 import S3Settings

    seed = S3Settings(seed=2**40 + 17).seed

    def sample():
        sampler = S3Sampler(seed=seed, n_startup_trials=2)
        assert sampler.seed == seed
        return optuna.create_study(sampler=sampler).ask().suggest_float("x", 0, 1)

    assert sample() == sample()
    with pytest.raises(ValueError, match="seed"):
        S3Settings(seed=2**64)
