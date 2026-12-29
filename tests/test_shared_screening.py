# SPDX-License-Identifier: Apache-2.0
"""Journal-driven allocation and regression probes on synthetic scores."""

from types import SimpleNamespace as NS

import pytest
pytest.importorskip("optuna")
pytest.importorskip("torch")

from lucid2.search.balance import observations
from lucid2.search.finalists import Finalists, regression_pilot
from lucid2.search.sampler import proposal_key
from lucid2.search.schedule import regression_probe, regression_window, shared_turn


def row(number, token=False, hits=32, kl=.01):
    p = dict(regression_window(3, [1, 2, 3]), location=0, strength=1 + number)
    if token:
        p["fit"] = "sparrow"
    attrs = dict(parameters=p, mean_kl=kl, matches=hits, sparrow_attempt=token, digest=str(number))
    return NS(number=number, state=NS(name="COMPLETE"), values=[hits / 32, kl], user_attrs=attrs)


@pytest.mark.parametrize("productive", [True, False])
def test_equal_budget_reacts_to_scores_and_retains_exploration(productive):
    history = []
    for i in range(100):
        token = shared_turn(history, .05)
        assert shared_turn(history.copy(), .05) == token
        history.append(row(i, token, 32 if token == productive else 0))
    count = sum(t.user_attrs["sparrow_attempt"] == productive for t in history)
    assert 50 < count <= 90
    assert len({t.user_attrs["digest"] for t in history}) == 100


def test_shared_excludes_compositions_and_charges_pruning_and_kl_misses():
    rows = [row(0, True, kl=.05), row(1, False, hits=18)]
    assert not shared_turn(rows, .05)
    assert shared_turn(rows, None)
    rows[0].state.name = "PRUNED"
    rows[0].values = None
    assert not shared_turn(rows, None)
    rows[1].user_attrs["phase"] = "composition"
    assert not shared_turn(rows, None)


def test_unclipped_regression_exhausts_distinct_local_changes():
    from lucid2.modifiers.shared_subspace_steering.geometry import window_amounts

    history = observations([row(0)])
    plan = [dict(regression_window(3, [2, 3]), location=1)]
    tried = set()
    seen = {}
    while result := regression_probe(history, plan, .05, tried, modes=["alternate"]):
        q, parent, reason = result
        key = proposal_key(q)
        assert key not in tried and parent == 0
        assert window_amounts(q)
        tried.add(key)
        seen.setdefault(reason, []).append(q)
        assert len(tried) < 20
    assert {q["rank"] for q in seen["regression_rank"]} == {1, 2, 8}
    assert {q["ridge"] for q in seen["regression_ridge"]} == {.1, 10}
    assert {q["preservation"] for q in seen["regression_preservation"]} == {"projected", "adaptive"}
    assert {tuple(i for i, _ in q["writers"]) for q in seen["regression_remove"]} == {(1, 2), (1, 3), (2, 3)}
    assert seen["regression_modes"][0]["regression_modes"] == ["alternate"]
    assert seen["regression_neighbor"][0]["location"] == 1
    assert "regression_limit" not in seen
    assert regression_probe(observations([row(0, kl=.05)]), plan, .05, set()) is None


def test_paired_result_changes_regression_parent_only(monkeypatch):
    rows = [row(0), row(1, hits=31), row(2, kl=.05), row(3, True)]
    study = NS(get_trials=lambda **kwargs: rows)
    scorer = NS(prompts=range(32))
    config = Finalists(4, 3, 6)
    def select(study, pair, session, scorer, seed, limit, first, **kwargs):
        assert pair == rows[:2] and first == Finalists(2, 3, 3)
        assert kwargs == dict(pilot=True, preselected=True)
        return dict(rounds=[dict(results=[dict(trial=i, matches=m, draws=96)
                                         for i, m in enumerate((82, 95))])])

    monkeypatch.setattr("lucid2.search.finalists.select", select)
    def pilot():
        return regression_pilot(study, None, scorer, 1, .05, config)

    rows[1].user_attrs["digest"] = "0"
    assert not pilot()
    rows[1].user_attrs["digest"] = "1"
    result = pilot()
    rows[-1].user_attrs["regression_pilot"] = result
    assert not pilot()
    history = observations(rows[:2])
    assert regression_probe(history, [], .05, set())[1] == 0
    assert regression_probe(history, [], .05, set(), evidence=result)[1] == 1
    assert rows[0].values == [1., .01]


def test_reporting_distinguishes_pooled_fit_from_primary():
    from lucid2.reporting.cards import _window_lines
    from lucid2.reporting.techniques import trial_techniques

    p = row(0).user_attrs["parameters"]
    pooled = dict(p, regression_modes=["low", "high"])
    for params, enabled in ((p, False), (pooled, True)):
        lines = _window_lines(params, False)
        assert any("Primary, low, high" in line for line in lines) == enabled
        techniques = dict(trial_techniques({"parameters": params}))
        assert ("pooled reasoning regression" in techniques.values()) == enabled


def test_growing_regression_pool_tests_fresh_challenger(monkeypatch):
    rows = [row(i, hits=32 if i == 0 else 31) for i in range(4)]
    rows[2].user_attrs["regression_pilot"] = [
        dict(pool=2, trial=0, matches=78, draws=96), dict(pool=2, trial=1, matches=95, draws=96)
    ]
    study = NS(get_trials=lambda **kwargs: rows)

    def select(study, pair, *args, **kwargs):
        assert [t.number for t in pair] == [1, 2]
        return dict(rounds=[dict(results=[dict(trial=i, matches=m, draws=96)
                                         for i, m in ((1, 95), (2, 96))])])

    monkeypatch.setattr("lucid2.search.finalists.select", select)
    result = regression_pilot(study, None, NS(prompts=range(32)), 1, .05, Finalists(4, 3, 6))
    evidence = rows[2].user_attrs["regression_pilot"] + result
    assert regression_probe(observations(rows), [], .05, set(), evidence=evidence)[1] == 2


@pytest.mark.parametrize("next_round", [False, True])
def test_regression_pilots_do_not_revive_a_loser_after_batch_change(monkeypatch, next_round):
    rows = [row(i, hits=32 if i == 0 else 31) for i in range(8)]
    # The incumbent beat trial 0 before resume. On fresh paired draws
    # trial 2 beat the incumbent, with both below trial 0's stale score.
    first = [dict(pool=2, trial=i, matches=m, draws=96) for i, m in [(0, 93), (1, 95)]]
    second = [dict(pool=4, trial=i, matches=m, draws=96) for i, m in [(1, 83), (2, 89)]]
    rows[2].user_attrs["regression_pilot"] = first
    rows[4].user_attrs["regression_pilot"] = second
    if not next_round:
        assert regression_probe(observations(rows), [], .05, set(), evidence=first + second)[1] == 2
        return

    def select(study, pair, *args, **kwargs):
        assert [t.number for t in pair] == [2, 3]
        return dict(rounds=[dict(results=[])])

    monkeypatch.setattr("lucid2.search.finalists.select", select)
    study = NS(get_trials=lambda **kwargs: rows)
    regression_pilot(study, None, NS(prompts=range(32)), 1, .05, Finalists(4, 3, 6))


def test_regression_panel_ties_and_unpaired_screening_leader():
    rows = [row(0, kl=.02), row(1, kl=.01), row(2, kl=.005)]
    evidence = [dict(pool=2, trial=i, matches=90, draws=96) for i in (1, 0)]

    def parent(history):
        return regression_probe(observations(history), [], .05, set(), evidence=evidence)[1]

    assert parent(rows[:2]) == 1
    assert parent(rows) == 2
    rows[0] = row(0, kl=.01)
    assert parent(rows[:2]) == 0


@pytest.mark.parametrize("paired, regression", [(False, True), (True, False), (True, True)])
def test_panel_protocol_is_scoped_to_paired_regression(paired, regression):
    from lucid2.search.study import _search_plan

    protocol, _ = _search_plan(NS(), NS(regression_search=regression),
                               kl=True, applied=True, composition=False, paired=paired)
    assert bool(protocol & (1 << 95)) == (paired and regression)


@pytest.mark.parametrize("slow", [True, False])
def test_shared_cost_preserves_exploration_and_ignores_one_outlier(slow):
    from datetime import timedelta

    rows = [row(i, token=i % 2 == 0, hits=32 if (i % 2 == 0) == slow else 24)
            for i in range(12)]
    for t in rows:
        t.duration = timedelta(seconds=30)
    expensive = [t for t in rows if t.user_attrs["sparrow_attempt"] == slow]
    expensive[0].duration = timedelta(seconds=900)
    assert shared_turn(rows, .05) == slow
    for t in expensive:
        t.duration = timedelta(seconds=450)
    assert shared_turn(rows, .05) != slow
    for i in range(12, 100):
        t = row(i, token=not slow)
        t.duration = timedelta(seconds=30)
        rows.append(t)
    assert shared_turn(rows, .05) == slow


def test_screening_time_excludes_interruptions_and_composition():
    from datetime import timedelta
    from lucid2.search.schedule import screening_seconds

    t = row(0)
    assert screening_seconds(t) is None
    t.duration = timedelta(seconds=-1)
    assert screening_seconds(t) is None
    t.duration = timedelta(seconds=90)
    assert screening_seconds(t) == 90
    t.state.name = "FAIL"
    assert screening_seconds(t) is None
    t.state.name = "PRUNED"
    assert screening_seconds(t) == 90
    t.user_attrs["phase"] = "composition"
    assert screening_seconds(t) is None


def test_capture_spacing_expires_and_respects_kl():
    from datetime import timedelta
    from lucid2.search.schedule import _space_captures

    def timed(i, boundary, hits, kl=.01):
        t = row(i, True, hits, kl)
        t.user_attrs["parameters"]["answer_boundary"] = boundary
        t.duration = timedelta(seconds=30 if boundary else 480)
        return t

    rows = [timed(0, True, 20), timed(1, True, 22), timed(2, False, 25), timed(3, False, 30, .05)]
    assert _space_captures(rows, .05)
    assert not _space_captures(rows + [timed(4, True, 20)], .05)
    assert not _space_captures(rows + [timed(4, False, 26)], .05)
    for t in rows:
        t.duration = timedelta(seconds=30)
    assert not _space_captures(rows, .05)
