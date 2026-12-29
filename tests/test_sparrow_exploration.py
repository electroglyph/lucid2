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


def next_edit(monkeypatch, study, plan, policy=schedule.SPARROW_REFINEMENT, apply=str, **kw):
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
        return coverage_order(options, observations(history(rows).trials), .1)[0]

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


def test_coverage_keeps_delayed_sources_behind_viable_fallbacks(monkeypatch):
    plan = [window(i, source) for i, source in enumerate([15, 15, 24, 15, 35])]
    rows = [(p, 0., .001) for p in plan[:2]]
    p, attrs = next_edit(monkeypatch, history(rows, "refinement"), plan,
                         apply=lambda p: None if p == plan[2] else str(p))
    assert p == plan[4]
    assert attrs["rejected"] == [plan[2]]
    assert attrs["cursor"] <= 3


def test_shared_probe_cannot_jump_a_source_delay(monkeypatch):
    plan = [window(i, source) for i, source in enumerate([15, 15, 15, 24])]
    base = dict(plan[2], fit="regression")
    rows = [(p, 0., .001) for p in plan[:2]] + [(base, .7, .01)]
    p, attrs = next_edit(monkeypatch, history(rows, "refinement"), plan)
    assert p == plan[3] and "window_source" not in attrs


def test_unmatched_ungated_edit_does_not_spend_a_comparison(monkeypatch):
    plan = [window(i, i + 10) for i in range(4)]
    rows = [(plan[0], .45, .001), (dict(plan[1], gate=0.), .1, .02)]
    p, attrs = next_edit(monkeypatch, history(rows), plan)
    assert p == dict(plan[0], gate=0.) and attrs["sparrow_parent"] == 0


def test_strength_respects_previous_measured_upper_bound(monkeypatch):
    plan = [dict(window(i, i + 10), gate=0.) for i in range(4)]
    study = history([(plan[0], .375, .002), (plan[1], 0., .05)])
    measures = iter([.12, .04])
    trial = study.ask()
    session = NS(sparrow_refinement=schedule.SPARROW_REFINEMENT, apply=str, restore=lambda: None, sparrow_stats={})
    monkeypatch.setattr(schedule, "locations", lambda *args, **kwargs: iter(plan))
    propose = schedule.scheduler(session, None, 888, max_kld=.1)
    p = propose(trial, probe_kl=lambda _: next(measures))
    trial.set_user_attr("parameters", p)
    trial.set_user_attr("mean_kl", .04)
    study.tell(trial, [.65, .04])
    upper = trial.user_attrs["strength_probes"][0]["strength"]
    step, parent = schedule.strength_step(observations(study.trials), .1, sparrow=True)
    assert parent == trial.number
    assert p["strength"] < step["strength"] < upper


def test_sampler_does_not_reopen_matched_strength_plateau(monkeypatch):
    base = dict(window(0, 10), gate=0.)
    leader = dict(base, strength=2.25)
    rows = [(base, .5, .03), (leader, .5, .01)]
    candidate, _ = next_edit(monkeypatch, history(rows), [base])
    assert dict(candidate, strength=leader["strength"]) != leader or candidate["strength"] <= leader["strength"]


@pytest.mark.parametrize("policy", [3, 4, 999])
def test_unknown_policy_cannot_silently_resume(monkeypatch, policy):
    with pytest.raises(ValueError, match="SPARROW"):
        next_edit(monkeypatch, history([]), [window(0, 10)], policy=policy)


def test_strength_probe_belongs_to_rejected_parent_not_fallback():
    from lucid2.search.sparrow_refine import stronger

    base = window(0, 15)
    other = window(1, 24)
    done = observations(history([
        (base, .2, .001), (other, .1, .002), (dict(base, strength=2.), .4, .003)
    ]).trials)
    done[1].user_attrs.update(rejected_strength_parent=0, strength_probes=[
        dict(strength=2.5, mean_kl=.15, digest="miss")
    ])
    assert 2. < stronger(done[2], done, .1) < 2.5
    assert stronger(done[1], done, .1) > 2.5


def test_gate_history_requires_identical_non_gate_settings(monkeypatch):
    plan = [window(i, i + 10) for i in range(4)]
    rows = [(plan[0], .45, .001), (plan[1], .1, .02)]
    for strength, compared in [(1.5, False), (1.6, True)]:
        opened = dict(plan[0], strength=strength, gate=0., projection="stochastic")
        _, attrs = next_edit(monkeypatch, history([*rows, (opened, .3, .002)]), plan)
        assert (attrs["phase_reason"] == "gate_pair") is compared


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("policy", [3, 4, 5])
def test_unsupported_policy_fails_before_checkpoint_loading(tmp_path, monkeypatch, remote, policy):
    from lucid2.search import runner

    (tmp_path / "config.json").write_text("{}")
    data = {"study": "test", "architecture" if remote else "projection_bindings": {"sparrow_refinement": policy}}
    monkeypatch.setattr(runner, "has_journal", lambda _: not remote)
    monkeypatch.setattr(runner, "ranking", lambda _: data)
    monkeypatch.setattr(runner, "checkpoint_id", lambda _: pytest.fail("already reading weights"))
    with pytest.raises(ValueError, match="SPARROW"):
        runner.run_search(tmp_path, work_dir=tmp_path.parent / "study", sparrow_trials=10,
                          recovery=data if remote else None)


@pytest.mark.parametrize("mixed", [False, True])
def test_paired_boundary_move_keeps_budget_and_resumes(monkeypatch, mixed):
    plan = [dict(window(i, i + 10), gate=0., passes=1, answer_boundary=True,
                 window_limit=.6, column_fraction=.075) for i in range(2)]
    rows = [(plan[0], .91, .091), (plan[1], .81, .021)]
    if mixed:
        for p in plan[:2]:
            writers = [[i, j] for i, _ in p["writers"] for j in (0, 1)]
            plan.append(dict(p, branches="mixed", writers=writers, location=p["location"] + 2))
            rows.append((dict(plan[-1], strength=2.), .2, .03))

    def run(score, resume=False):
        study = optuna.create_study(directions=["maximize", "minimize"])
        for params, rate, kl in rows:
            t = study.ask()
            t.set_user_attr("phase", "refinement")
            t.set_user_attr("parameters", params)
            t.set_user_attr("digest", str(params))
            t.set_user_attr("mean_kl", kl)
            t.set_user_attr("sparrow_stats", dict(feedback_clipped=2))
            study.tell(t, [rate, kl])
        if resume:
            study = optuna.load_study(study_name=study.study_name, storage=study._storage)
        monkeypatch.setattr(schedule, "locations", lambda *args, **kwargs: iter(plan))
        session = NS(sparrow_refinement=schedule.SPARROW_REFINEMENT, apply=str,
                     restore=lambda: None, sparrow_stats={})
        propose = schedule.scheduler(session, None, 888, max_kld=.1)
        trial = study.ask()
        trial.set_user_attr("sparrow_pilot", [
            dict(trial=0, matches=score, draws=320), dict(trial=1, matches=224, draws=320)])
        p = propose(trial)
        assert len(study.trials) == len(rows) + 1
        parent = trial.user_attrs["sparrow_parent"]
        if mixed:
            assert trial.user_attrs["phase_reason"] == "boundary_mixed"
            assert p == plan[parent + 2]
        else:
            assert trial.user_attrs["phase_reason"] == "window_limit"
            assert p == dict(plan[parent], window_limit=p["window_limit"])
            assert p["window_limit"] < .6
        return parent, p

    assert run(292) == run(292, resume=True)
    assert run(292)[0] == 0
    assert run(190)[0] == 1


def test_full_token_delay_uses_distinct_matched_windows_and_expires():
    from lucid2.search.sparrow_refine import coverage_order

    full = [window(i, i + 10) for i in range(6)]
    boundary = [dict(p, answer_boundary=True, passes=1, location=10+i) for i, p in enumerate(full)]
    options = [full[2], boundary[3]]

    def order(rows):
        return coverage_order(options, observations(history(rows).trials), .1)

    pairs = [(p, score, .02) for i in range(2)
             for p, score in [(boundary[i], .8), (full[i], .4)]]
    assert order(pairs[:2] * 2) == (options, 2)
    assert order(pairs) == (options[::-1], 1)
    assert order(pairs + [(dict(full[0], strength=2.), 1., .09)]) == (options, 2)
    assert order(pairs + [(boundary[4], .7, .01), (boundary[5], .6, .02)]) == (options, 2)
    assert order(pairs[:2] + [(boundary[1], 1., .11), (full[1], .7, .05)]) == (options, 2)


def test_boundary_gate_bisects_kl_miss_inside_one_attempt(monkeypatch):
    plan = [dict(window(i, i+10), answer_boundary=True, passes=1) for i in range(4)]
    study = history([(plan[0], .8, .02), (plan[1], .5, .03)])
    readings = iter([.4, .04])
    q, attrs = next_edit(monkeypatch, study, plan, probe_kl=lambda _: next(readings))
    assert q == dict(plan[0], gate=pytest.approx(.225))
    assert len(study.trials) == 3 and attrs["phase_reason"] == "gate_pair"
    assert attrs["gate_probes"] == [
        dict(gate=p["gate"], mean_kl=kl, digest=str(p))
        for p, kl in [(dict(plan[0], gate=.15), .4), (q, .04)]
    ]
    assert attrs["rejected"] == [dict(plan[0], gate=.15)]
    assert "strength_probes" not in attrs and attrs["cursor"] == 2


def test_repeated_gate_miss_reuses_kl_and_falls_through(monkeypatch):
    plan = [dict(window(i, i+10), answer_boundary=True, passes=1) for i in range(4)]
    study = history([(plan[0], .8, .02), (plan[1], .5, .03)])
    checked = []

    def apply(p):
        return "over" if p["gate"] < .3 else str(p)

    def probe(digest):
        checked.append(digest)
        return .3 if digest == "over" else .02

    p, attrs = next_edit(monkeypatch, study, plan, apply=apply, probe_kl=probe)
    assert checked.count("over") == 1
    assert [r["gate"] for r in attrs["gate_probes"]] == pytest.approx([.15, .225])
    assert p["gate"] == .3 and attrs["phase_reason"] != "gate_pair"
    assert "sparrow_parent" not in attrs and attrs["digest"] != "over"


def test_failed_gate_changes_next_ordinary_comparison():
    from lucid2.search.sparrow_refine import gate_pair

    plan = [window(i, i+10) for i in range(4)]
    trials = history([(p, .8, .02) for p in plan]).trials
    assert gate_pair(observations(trials), trials, .1, set())[0]["gate"] == 0.
    trials[0].user_attrs["gate_probes"] = [dict(gate=0., mean_kl=.2)]
    assert gate_pair(observations(trials), trials, .1, set())[0]["gate"] == .15


@pytest.mark.parametrize("boundary", [True, False])
def test_local_gate_relaxations_backtrack_like_early_comparisons(monkeypatch, boundary):
    # A single location cannot trigger early gate_pair. The variant scheduler
    # and two-pass sampler can independently relax this same leader's gate.
    p = dict(window(0, 1), benign_null=.5, slide=1.)
    if boundary:
        p.update(passes=1, answer_boundary=True, writers=[[1, 0]], span=1)
    study = history([(dict(p, strength=1.), .8, .02), (p, .8, .01)], "refinement")
    if not boundary:
        trial = study.ask()
        trial.set_user_attr("sparrow_attempt", True)
        study.tell(trial, state=optuna.trial.TrialState.PRUNED)
    readings = iter([.25, .03])
    q, attrs = next_edit(monkeypatch, study, [p], probe_kl=lambda _: next(readings))
    first = .15 if boundary else 0.
    assert q == dict(p, gate=(first + p["gate"]) / 2)
    assert attrs["phase_reason"] == "gate_pair" and attrs["sparrow_parent"] == 1
    assert [r["mean_kl"] for r in attrs["gate_probes"]] == [.25, .03]
    assert attrs["rejected"] == [dict(p, gate=first)]
    assert attrs["digest"] == str(q)


@pytest.mark.parametrize("fresh", [False, True])
def test_full_token_sampler_returns_when_boundary_coverage_exhausted(monkeypatch, fresh):
    from lucid2.search import sampler

    plan, rows = [], []
    for i in range(2):
        full = dict(window(2*i+1, i+6), gate=0.)
        boundary = dict(full, location=2*i, passes=1, answer_boundary=True)
        plan.extend([boundary, full])
        rows.extend([(boundary, .8, .03), (full, .7, .01)])
    if fresh:
        plan.append(dict(window(4, 10), passes=1, answer_boundary=True))
    # Force coverage collisions so the sampler must supply the next distinct edit.
    def draw(choices, completed, seed, **kwargs):
        assert any(not p.get("answer_boundary") for p in choices) == (not fresh)
        assert len(completed) == (2 if fresh else 4)
        yield dict(choices[0], strength=2.3)

    monkeypatch.setattr(sampler, "proposals", draw)
    q, _ = next_edit(monkeypatch, history(rows), plan,
                     apply=lambda p: str(p) if p["strength"] == 2.3 else None)
    assert q["strength"] == 2.3


def test_sampler_gate_anchor_requires_a_matching_eligible_recipe():
    from lucid2.search.sparrow_refine import gate_anchor

    p = window(0, 1)
    rows = [(p, .8, .04), (dict(p, gate=.2), .75, .08),
            (dict(p, gate=.15), .9, .1), (dict(p, gate=.12, strength=2.), .9, .02)]
    done = observations(history(rows).trials)
    assert gate_anchor(dict(p, gate=.1), done, .1).number == 1
    assert gate_anchor(dict(p, gate=.1, slide=1.), done, .1) is None
    assert gate_anchor(dict(p, gate=.4), done, .1) is None


def boundary(i, source, branch=1):
    return dict(window(i, source), writers=[[source - j, branch] for j in range(3)],
                branches="feed_forward" if branch else "attention", span=3,
                answer_boundary=True, passes=1, window_limit=.6, column_fraction=.075,
                reference_weight=64., slide=1., ridge=1.)


def test_boundary_transfer_and_matched_shifts():
    from lucid2.search.sampler import proposal_key, space_for
    from lucid2.search.sparrow_refine import boundary_probe

    assert space_for("sparrow", 1)["reference_weight"].low == 1
    plan = [boundary(i, i + 6) for i in range(3)]
    other = observations(history([(dict(plan[1], fit="regression"), .9, .03)]).trials)
    done = observations(history([(plan[0], .3, .01)]).trials)
    p, parent, reason = boundary_probe(plan, done, other, set(), .05)
    assert (p["location"], parent, reason) == (1, 0, "boundary_transfer")
    assert p["clip_feedback"] and p["reference_weight"] == p["strength"] == 1
    assert p["ridge"] == .01 and "window_limit" not in p and "column_fraction" not in p
    p.update(strength=2., gate=.17, slide=.8)
    rows = observations(history([(p, .95, .03)]).trials)
    tried = {proposal_key(p)}
    for index in (0, 2):
        q, parent, reason = boundary_probe(plan, rows, other, tried, .05)
        assert q == dict(p, location=index, source=plan[index]["source"], writers=plan[index]["writers"])
        assert (parent, reason) == (0, "boundary_shift")
        tried.add(proposal_key(q))


@pytest.mark.parametrize("offset", [0, 13])
def test_transfer_uses_measured_sites_and_respects_exclusions(offset):
    from lucid2.search.sparrow_refine import boundary_probe

    plan = [boundary(i, offset + i + 5) for i in range(3)]
    a, b = (dict(plan[i], fit="regression") for i in (0, 2))
    for first, expected in [(.8, 0), (.6, 2), (.7, 0)]:
        rows = observations(history([(a, first, .01), (b, .7, .01)]).trials)
        assert boundary_probe(plan, [], rows, set(), .05)[0]["location"] == expected
    rows = observations(history([(a, .9, .05), (b, .7, .01)]).trials)
    assert boundary_probe(plan, [], rows, set(), .05)[0]["location"] == 2
    rows[1].user_attrs["writer_stats"] = {
        f"{i}.{j}": dict(skipped=True) for i, j in b["writers"]
    }
    assert boundary_probe(plan, [], rows, set(), .05) is None
    assert boundary_probe(plan, [], [], set(), .05) is None
    for unsupported in (dict(temporal=1), dict(answer_boundary=False), dict(writers=[[1, 0]])):
        assert boundary_probe([dict(plan[0], **unsupported)], [], rows[:1], set(), .1) is None


def test_unmasked_gain_partial_saturation_and_plateau():
    p = dict(window(0, 12), answer_boundary=True, clip_feedback=True, passes=1, strength=1.)
    rows = observations(history([(window(1, 8), .25, .005), (p, .9, .01)]).trials)
    stats = {"12.0": dict(clipped=True), "0.0": dict(clipped=False)}
    rows[1].user_attrs.update(matches=9, writer_stats=stats, phase_reason="boundary_feedback")
    assert schedule.leader_step(rows, .05, probe=True) == (dict(p, strength=2.), 1)
    assert 1 < schedule.leader_step(rows, .05)[0]["strength"] <= 1.1
    stats["0.0"]["skipped"] = True
    assert schedule.leader_step(rows, .05, probe=True) is None
    stats["0.0"] = dict(cap_adjusted=True)
    assert schedule.leader_step(rows, .05, probe=True) is None
    stats["0.0"] = dict(clipped=False)
    rows[0].user_attrs["parameters"] = dict(p, strength=1.2)
    assert schedule.leader_step(rows, .05, probe=True) is None


@pytest.mark.parametrize("collide", [False, True])
def test_feedback_schedule_resume_and_collision(monkeypatch, tmp_path, collide):
    plan = [boundary(i, i + 6) for i in range(3)]
    donor = dict(plan[1], fit="regression")
    monkeypatch.setattr(schedule, "locations", lambda *args, **kwargs: iter(plan))
    storage = optuna.storages.JournalStorage(
        optuna.storages.journal.JournalFileBackend(str(tmp_path / "journal")))
    study = optuna.create_study(storage=storage, directions=["maximize", "minimize"])
    for p, score in [(donor, .9), (dict(plan[0], gate=0.), .25), (dict(plan[2], gate=0.), .2)]:
        t = study.ask()
        for k, v in dict(parameters=p, phase="startup", digest=str(p), mean_kl=.01).items():
            t.set_user_attr(k, v)
        study.tell(t, [score, .01])
    restored = []

    def apply(p):
        return str(donor) if collide and p.get("clip_feedback") else str(p)

    session = NS(sparrow_refinement=schedule.SPARROW_REFINEMENT, apply=apply,
                 restore=lambda: restored.append(True), sparrow_stats={})
    propose = schedule.scheduler(session, None, 888, max_kld=.05, sparrow_trials=4)
    study = optuna.load_study(study_name=study.study_name, storage=storage)
    t = study.ask()
    p = propose(t)
    assert t.user_attrs["cursor"] == 1 and len(study.trials) == 4
    if collide:
        assert restored and t.user_attrs["rejected"][0]["clip_feedback"]
        assert t.user_attrs["phase_reason"] != "boundary_transfer"
        return
    assert t.user_attrs["phase_reason"] == "boundary_transfer"
    assert t.user_attrs["window_source"] == 0 and p["location"] == 1
    t.set_user_attr("parameters", p)
    t.set_user_attr("mean_kl", .01)
    study.tell(t, [.9, .01])
    t = study.ask()
    assert propose(t) == plan[1]  # Unmasked trial did not consume sparse coverage.
    assert t.user_attrs["cursor"] == 2
    assert t.user_attrs["phase_reason"] not in ("boundary_transfer", "boundary_shift")


def test_mixed_donor_exposes_each_overlapping_branch_once():
    from lucid2.search.sampler import proposal_key
    from lucid2.search.sparrow_refine import boundary_probe

    ff, attn = boundary(0, 10), boundary(1, 10, 0)
    mixed = dict(ff, branches="mixed", location=2, writers=ff["writers"] + attn["writers"])
    donor = dict(mixed, fit="regression")
    rows = observations(history([(donor, .8, .01)]).trials)
    tried = set()
    for index in (2, 0, 1):
        p, _, _ = boundary_probe([ff, attn, mixed], [], rows, tried, .05)
        assert p["location"] == index
        tried.add(proposal_key(p))
    assert boundary_probe([ff, attn, mixed], [], rows, tried, .05) is None


def test_doubled_feedback_gain_backtracks_in_one_attempt(monkeypatch):
    from lucid2.search.sparrow_refine import boundary_probe

    plan = [dict(boundary(i, i + 6), gate=0.) for i in range(2)]
    study = history([(plan[0], .25, .01)])
    seed, _, _ = boundary_probe(plan[:1], observations(study.trials), [], set(), .1)
    t = study.ask()
    for k, v in dict(parameters=seed, phase="startup", phase_reason="boundary_feedback",
                     digest=str(seed), matches=29, mean_kl=.02).items():
        t.set_user_attr(k, v)
    study.tell(t, [29 / 32, .02])
    readings = iter([.15, .08])
    p, attrs = next_edit(monkeypatch, study, plan[:1], probe_kl=lambda _: next(readings))
    assert attrs["phase_reason"] == "leader_strength"
    assert attrs["strength_parent"] == t.number
    assert attrs["strength_probes"][0]["strength"] == 2.
    assert attrs["strength_probes"][-1]["mean_kl"] == .08
    assert 1 < p["strength"] < 2 and dict(p, strength=1.) == seed
    assert len(study.trials) == 3


@pytest.mark.parametrize("token,field", [
    (True, "strength_probes"), (False, "gate_probes"),
    (True, "readout_probes"), (True, "composition_probes"),
])
@pytest.mark.parametrize("state", ["COMPLETE", "PRUNED"])
def test_kl_miss_survives_budget_switch_and_resume(monkeypatch, tmp_path, token, field, state):
    sparrow = [boundary(i, i + 6) for i in range(3)]
    base = [dict(fit="regression", location=i, source=i+9, writers=[[9+i, 0]], strength=1.)
            for i in range(3)]
    monkeypatch.setattr(schedule, "locations", lambda *a, **kw: iter(sparrow + base))
    path = str(tmp_path / "journal")

    def storage():
        return optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(path))

    study = optuna.create_study(storage=storage(), directions=["maximize", "minimize"])
    old = study.ask()
    old.set_user_attr("sparrow_attempt", not token)
    if field == "composition_probes":
        old.set_user_attr("phase", "composition")
    old.set_user_attr(field, [dict(digest="rounded", mean_kl=.1)])
    if state == "COMPLETE":
        old.set_user_attr("parameters", (base if token else sparrow)[0])
        old.set_user_attr("mean_kl", .01)
        old.set_user_attr("digest", "old")
        study.tell(old, [.7, .01])
    else:
        study.tell(old, state=optuna.trial.TrialState.PRUNED)
    study = optuna.load_study(study_name=study.study_name, storage=storage())
    restored = []
    session = NS(sparrow_refinement=schedule.SPARROW_REFINEMENT, sparrow_stats={},
                 apply=lambda p: "rounded" if not p["location"] else "new",
                 restore=lambda: restored.append(True))
    t = study.ask()
    t.set_user_attr("sparrow_attempt", token)
    p = schedule.scheduler(session, None, 888, max_kld=.1, sparrow_trials=5)(
        t, probe_kl=lambda _: pytest.fail("repeated KL measurement"))
    assert p == (sparrow if token else base)[1]
    assert restored and t.user_attrs["duplicates"] == 1
    assert t.user_attrs["digest"] == "new" and len(study.trials) == 2


def test_pruned_gate_overshoot_changes_next_scheduler_probe(monkeypatch):
    plan = [window(i, i + 10) for i in range(5)]
    study = history([(plan[0], .8, .02), (plan[1], .2, .04)])
    trial = study.ask()
    trial.set_user_attr("sparrow_attempt", True)
    failed = dict(plan[1], gate=0.)
    trial.set_user_attr("rejected", [failed])
    trial.set_user_attr("gate_probes", [dict(gate=0., mean_kl=.1, digest=str(failed))])
    study.tell(trial, state=optuna.trial.TrialState.PRUNED)
    result, attrs = next_edit(monkeypatch, study, plan, probe_kl=lambda _: .03)
    assert result == dict(plan[0], gate=.15)
    assert attrs["sparrow_parent"] == 0 and attrs["phase_reason"] == "gate_pair"
    assert attrs["gate_probes"] == [dict(gate=.15, mean_kl=.03, digest=str(result))]


@pytest.mark.parametrize("pruned", [False, True])
def test_rejected_retained_strength_does_not_block_variant(monkeypatch, pruned):
    from math import exp

    p = dict(window(0, 1), gate=0.)
    study = history([], "refinement")
    rejected = dict(p, strength=p["strength"] * exp(-.5), location=1, span=3,
                    subset=[*p["writers"], [2, 0]])
    trial = study.ask()
    trial.set_user_attr("rejected", [rejected])
    if pruned:
        trial.set_user_attr("sparrow_attempt", True)
        study.tell(trial, state=optuna.trial.TrialState.PRUNED)
        trial = study.ask()
    for k, v in dict(parameters=p, mean_kl=.01, digest=str(p), phase="refinement").items():
        trial.set_user_attr(k, v)
    study.tell(trial, [1., .01])
    monkeypatch.setattr("lucid2.search.sparrow_refine.refine", lambda *args, **kwargs: None)
    result, attrs = next_edit(monkeypatch, study, [p])
    assert result == dict(p, benign_null=.5)
    assert attrs["phase_reason"] == "matched_variant" and attrs["variant_parent"] == trial.number
    assert "rejected_strength_parent" not in attrs


@pytest.mark.parametrize("cached", [False, True])
def test_strength_keeps_rounded_kl_bound_after_resume(monkeypatch, tmp_path, cached):
    plan = [dict(window(i, i + 10), gate=0.) for i in range(4)]
    path = str(tmp_path / "journal")

    def storage():
        return optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(path))

    study = optuna.create_study(storage=storage(), directions=["maximize", "minimize"])
    if cached:
        old = study.ask()
        old.set_user_attr("sparrow_attempt", False)
        old.set_user_attr("strength_probes", [dict(strength=9., mean_kl=.12, digest="miss")])
        study.tell(old, state=optuna.trial.TrialState.PRUNED)
    study.add_trials(history([(plan[0], .375, .002), (plan[1], 0., .05)]).trials)
    applied, measured = [], []

    def apply(p):
        applied.append(p)
        return "miss" if len(applied) == 1 else "ok"

    def probe(digest):
        measured.append(digest)
        return .12 if digest == "miss" else .003

    monkeypatch.setattr(schedule, "locations", lambda *a, **kw: iter(plan))
    session = NS(sparrow_refinement=schedule.SPARROW_REFINEMENT, apply=apply,
                 restore=lambda: None, sparrow_stats={})
    trial = study.ask()
    p = schedule.scheduler(session, None, 888, max_kld=.1)(trial, probe_kl=probe)
    assert measured == (["ok"] if cached else ["miss", "ok"])
    upper = applied[0]["strength"]
    assert plan[0]["strength"] < p["strength"] < upper
    trial.set_user_attr("parameters", p)
    trial.set_user_attr("mean_kl", .003)
    study.tell(trial, [.65, .003])
    study = optuna.load_study(study_name=study.study_name, storage=storage())
    done = observations(study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)))
    step, parent = schedule.strength_step(done, .1, sparrow=True)
    assert parent == trial.number
    assert p["strength"] < step["strength"] <= (p["strength"] + upper) / 2


@pytest.mark.parametrize("promotion", [None, "coverage", "boundary_transfer"])
def test_pruned_strength_overshoot_limits_next_matched_gain(monkeypatch, promotion):
    plan = [dict(window(i, i + 10), gate=0.) for i in range(4)]
    if promotion == "boundary_transfer":
        plan[0].update(answer_boundary=True, clip_feedback=True)
    study = history([(plan[0], .375, .002), (plan[1], 0., .05)])
    applied = []

    def apply(p):
        applied.append(p)
        return "miss" if len(applied) == 1 else None

    monkeypatch.setattr(schedule, "locations", lambda *a, **kw: iter(plan))
    session = NS(sparrow_refinement=schedule.SPARROW_REFINEMENT, apply=apply,
                 restore=lambda: None, sparrow_stats={})
    failed = study.ask()
    failed.set_user_attr("sparrow_attempt", True)
    assert schedule.scheduler(session, None, 888, max_kld=.1)(failed, probe_kl=lambda _: .12) is None
    upper = failed.user_attrs["strength_probes"][0]["strength"]
    study.tell(failed, state=optuna.trial.TrialState.PRUNED)

    # A later feasible observation improves the same fit within the bracket.
    leader = dict(plan[0], strength=2.4)
    trial = study.ask()
    if promotion:
        trial.set_user_attr("matches", 24)
        trial.set_user_attr("phase_reason", promotion)
    for k, v in dict(parameters=leader, phase="startup", digest=str(leader), mean_kl=.003).items():
        trial.set_user_attr(k, v)
    study.tell(trial, [.75, .003])
    p, attrs = next_edit(monkeypatch, study, plan, probe_kl=lambda _: .006)
    assert attrs["strength_parent"] == trial.number
    assert dict(p, strength=2.4) == leader
    assert leader["strength"] < p["strength"] <= (leader["strength"] + upper) / 2
    assert failed.user_attrs["rejected_strength_parent"] == 0


@pytest.mark.parametrize("kl", [0., .01])
def test_doubled_boundary_probe_respects_prior_strength_miss(kl):
    p = dict(window(0, 12), answer_boundary=True, clip_feedback=True, passes=1, strength=1.)
    rows = observations(history([
        (dict(p, strength=.8), .4, .005), (window(1, 8), .25, .005), (p, .9, kl)
    ]).trials)
    rows[1].user_attrs.update(rejected_strength_parent=0,
                              strength_probes=[dict(strength=1.4, mean_kl=.05)])
    rows[2].user_attrs.update(matches=9, phase_reason="boundary_feedback")
    step, parent = schedule.leader_step(rows, .05, probe=True)
    assert parent == 2 and step["strength"] == pytest.approx(1.2)
    ordinary, parent = schedule.leader_step(rows, .05)
    assert parent == 2 and ordinary["strength"] == pytest.approx(1.1)


@pytest.mark.parametrize("token", [False, True])
def test_pruned_memory_retry_uses_next_direction_after_reload(monkeypatch, tmp_path, token):
    from lucid2.search.study import _open_study

    p = window(0, 1) if token else next(schedule.locations(NS(windows=[(0, [0, 1])], eligible=set())))
    study = _open_study(tmp_path, directions=["maximize", "minimize"])
    study.add_trials(history([(p, .5, .01)]).trials)
    monkeypatch.setattr(schedule, "locations", lambda *a, **kw: iter([p]))
    monkeypatch.setattr("lucid2.search.sampler.proposals", lambda *a, **kw: iter(()))
    s = NS(memory={1: 1}, sparrow_refinement=schedule.SPARROW_REFINEMENT,
           apply=lambda _: str(p), restore=lambda: None, sparrow_stats={})

    def propose(t):
        return schedule.scheduler(s, 0, 888, max_kld=.1)(t)

    failed = study.ask()
    assert propose(failed) is None
    assert failed.user_attrs["rejected"] == [dict(p, parent=0, read=1., write=0., balance=0.)]
    study.tell(failed, state=optuna.trial.TrialState.PRUNED)
    s.apply = str
    fresh = _open_study(tmp_path).ask()
    assert propose(fresh) == dict(p, parent=0, read=0., write=1., balance=0.)
    assert fresh.user_attrs["duplicates"] == 0


@pytest.mark.parametrize("collision", [True, False])
def test_memory_reason_describes_actual_deployment(monkeypatch, collision):
    p = window(0, 1)
    fallback = dict(p, strength=1.3)
    monkeypatch.setattr(schedule, "locations", lambda *a, **kw: iter([p]))
    monkeypatch.setattr("lucid2.search.sampler.proposals", lambda *a, **kw: iter([fallback]))
    s = NS(memory={1: 1}, sparrow_refinement=schedule.SPARROW_REFINEMENT,
           apply=lambda q: str(p if collision and "parent" in q else q),
           restore=lambda: None, sparrow_stats={})
    t = history([(p, .7, .02)]).ask()
    chosen = schedule.scheduler(s, None, 888, max_kld=.1)(t)
    assert chosen == (fallback if collision else dict(p, parent=0, read=1., write=0., balance=0.))
    assert (t.user_attrs["phase_reason"] == "memory") == ("parent" in chosen)


def test_slow_stalled_capture_defers_gate_without_losing_fallback(monkeypatch):
    from datetime import timedelta

    plan = [window(i, i + 10) for i in range(3)]
    plan += [dict(window(i, i + 10), answer_boundary=True, passes=1) for i in range(3, 6)]
    rows = [(plan[i], score, .003) for i, score in [(3,.4), (4,.3), (0,.8), (1,.2)]]
    study = history(rows)
    monkeypatch.setattr(optuna.trial.FrozenTrial, "duration", property(
        lambda t: timedelta(seconds=30 if t.user_attrs["parameters"].get("answer_boundary") else 450)))
    p, attrs = next_edit(monkeypatch, study, plan)
    assert p == plan[5] and attrs["phase_reason"] == "cost_boundary"
    assert "sparrow_parent" not in attrs and attrs["cursor"] == 2
    gate = dict(plan[0], gate=0.)
    assert next_edit(monkeypatch, history(rows), plan, apply=lambda p: str(p) if p == gate else None)[0] == gate
    assert next_edit(monkeypatch, history(rows[:-1] + [(plan[1], .9, .003)]), plan)[0] == dict(plan[1], gate=0.)
