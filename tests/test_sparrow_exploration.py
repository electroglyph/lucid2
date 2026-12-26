# SPDX-License-Identifier: Apache-2.0
"""Matched proposal checks using a deterministic journal, without model inference."""
from types import SimpleNamespace as NS

import pytest

optuna = pytest.importorskip("optuna")
from lucid2.search import schedule
from lucid2.search.balance import observations


def window(i, source):
    return dict(fit="sparrow", source=source, location=i, writers=[[source, 0], [i, 0]],
                span=2, strength=1.5, gate=.3, passes=2, reference_weight=10., ridge=.01)


def history(rows, phase="startup"):
    study = optuna.create_study(directions=["maximize", "minimize"])
    for p, score, kl in rows:
        trial = study.ask()
        for key, value in dict(parameters=p, phase=phase, mean_kl=kl, digest=str(p)).items():
            trial.set_user_attr(key, value)
        study.tell(trial, [score, kl])
    return study


def next_edit(monkeypatch, study, plan, policy=3, apply=str, **kw):
    monkeypatch.setattr(schedule, "locations", lambda *args, **kwargs: iter(plan))
    session = NS(sparrow_refinement=policy, apply=apply, restore=lambda: None, sparrow_stats={})
    propose = schedule.scheduler(session, None, 888, max_kld=.1)
    trial = study.ask()
    return propose(trial, **kw), trial.user_attrs


def test_early_gate_is_matched_and_follows_scores(monkeypatch):
    plan = [window(i, i + 10) for i in range(5)]
    for scores, index in [((.4, .2), 0), ((.2, .4), 1), ((.4, .4), 0)]:
        rows = [(p, score, .003) for p, score in zip(plan, scores)]
        p, attrs = next_edit(monkeypatch, history(rows), plan)
        assert p == dict(plan[index], gate=0.)
        assert attrs["sparrow_parent"] == index and attrs["phase_reason"] == "gate_pair"
        assert attrs["cursor"] == 2
        assert next_edit(monkeypatch, history(rows), plan, policy=2)[0] != p


def test_defer_repeated_misses_without_losing_coverage(monkeypatch):
    plan = [window(i, source) for i, source in enumerate([15, 15, 15, 24])]
    rows = [(p, 0., .001) for p in plan[:2]]
    p, attrs = next_edit(monkeypatch, history(rows, "refinement"), plan)
    assert p == plan[3] and attrs["cursor"] == 2
    assert next_edit(monkeypatch, history(rows, "refinement"), plan, policy=2)[0] == plan[2]
    assert next_edit(monkeypatch, history(rows[:1]), plan)[0] == plan[1]
    assert next_edit(monkeypatch, history(rows + [(p, 0., .001)], "refinement"), plan)[0] == plan[2]


def test_strength_uses_absolute_headroom_and_stops_on_plateau():
    p = dict(window(0, 23), gate=0.)

    def gain(kl, more=()):
        done = observations(history([(p, .375, kl), *more]).trials)
        return schedule.strength_step(done, .1, sparrow=True)[0]

    step = gain(.002)
    assert step["strength"] > gain(.09)["strength"] > p["strength"]
    assert dict(step, strength=p["strength"]) == p
    assert gain(.002, [(step, .375, .003)]) is None
    assert gain(.002, [(step, .5, .003)])["strength"] > step["strength"]


def test_recovery_and_expiry_restore_plan_order():
    from lucid2.search.sparrow_refine import coverage_order

    plan = [window(i, source) for i, source in enumerate([15, 15, 23, 35, 15, 24])]
    misses = [(plan[0], 0., .001), (plan[1], .9, .1)]
    options = plan[4:]

    def order(rows):
        return coverage_order(options, observations(history(rows).trials), .1)

    assert order(misses) == options[::-1]
    assert order(misses + [(dict(plan[1], gate=0.), .2, .01)]) == options
    assert order(misses + [(p, 0., .01) for p in plan[2:4]]) == options
    assert order(misses[:1] * 3) == options


def test_gate_pair_skips_rejected_and_infeasible():
    from lucid2.search.sparrow_refine import gate_pair
    from lucid2.search.sampler import proposal_key

    plan = [window(i, i + 10) for i in range(3)]
    trials = history([(plan[0], 1., .1), (plan[1], .4, .003), (plan[2], .1, .003)]).trials
    tried = {proposal_key(dict(plan[1], gate=0.))}
    assert gate_pair(observations(trials), trials, .1, tried) == (dict(plan[2], gate=0.), 2)
    tried.add(proposal_key(dict(plan[2], gate=0.)))
    assert gate_pair(observations(trials), trials, .1, tried) is None


def test_strength_backtracks_inside_one_attempt(monkeypatch):
    plan = [dict(window(i, i + 10), gate=0.) for i in range(4)]
    study = history([(plan[0], .375, .002), (plan[1], 0., .002)])
    measures = iter([.12, .04])
    p, attrs = next_edit(monkeypatch, study, plan, probe_kl=lambda _: next(measures))
    assert len(study.trials) == 3
    assert attrs["strength_parent"] == 0
    first, last = attrs["strength_probes"]
    assert 1.5 < p["strength"] == last["strength"] < first["strength"]
    assert last["digest"] == attrs["digest"]


def test_duplicate_gate_falls_through_without_spending_another_attempt(monkeypatch):
    plan = [window(i, i + 10) for i in range(4)]
    study = history([(plan[0], .4, .003), (plan[1], .2, .003)])

    def apply(p):
        return str(plan[0]) if p["gate"] == 0 else str(p)

    p, attrs = next_edit(monkeypatch, study, plan, apply=apply)
    assert len(study.trials) == 3
    assert attrs["duplicates"] == 1 and attrs["rejected"] == [dict(plan[0], gate=0.)]
    assert attrs["phase_reason"] != "gate_pair" and "sparrow_parent" not in attrs
    assert attrs["strength_parent"] == 0 and p["strength"] > plan[0]["strength"]
