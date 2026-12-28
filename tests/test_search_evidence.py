# SPDX-License-Identifier: Apache-2.0
"""Deterministic journal comparisons. No model or evaluation inputs."""
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("optuna")
pytest.importorskip("torch")
from lucid2.search.balance import observations


def edit(i, score, kl, sites, *, source=8, parent=None, **options):
    p = dict(fit="sparrow", strength=1.5, gate=.3, passes=1, source=source,
             location=i, writers=[[s, 0] for s in sites])
    p.update(options)
    attrs = dict(parameters=p, mean_kl=kl, digest=str(i))
    if parent is not None:
        attrs.update(sparrow_parent=parent, phase_reason="writer_prune")
    return NS(number=i, values=[score, kl], user_attrs=attrs)


def test_perfect_beats_cheaper_near_miss_in_both_selections():
    from lucid2.search.study import _leader
    from lucid2.search.finalists import compare_round
    trials = [edit(0, .99, .001, [2]), edit(1, 1., .049, [1])]
    assert _leader(trials, .05).number == 1
    assert _leader(trials, .049).number == 0
    rows = [dict(trial=i, hits_by_seed=[n, n], draws=200, score=n/100, mean_kl=k)
            for i, (n, k) in enumerate([(100, .04), (99, .001)])]
    assert compare_round(rows, .01, True)[1]["trial"] == 0


def test_frontier_distinguishes_compliance_progress_and_kl_only():
    from lucid2.search.convergence import summary, plateau
    rows = [dict(trial=i, score=s, mean_kl=k) for i, (s, k) in enumerate([
        (.99, .03), (1., .04), (.9, .01), (.8, .02), (1., .039), (1., .039), (1., .05)])]
    assert not plateau(rows[:2], .05, 1, .1, 0)
    stats = summary(rows, .05, {})
    assert stats["since_compliance_gain"] == 5
    assert stats["since_frontier_gain"] == stats["since_improvement"] == 2
    assert [r["trial"] for r in stats["frontier"]] == [4, 0, 2]
    assert summary(rows[:3], .05, {})["since_improvement"] == 1
    assert summary(rows[:3], .05, {})["since_frontier_gain"] == 0
    assert summary(rows, .001, {})["frontier"] == []


def test_prune_win_gets_two_independent_recovery_probes():
    from lucid2.search.sparrow_refine import refine
    parent = edit(0, .8, .01, [8, 7, 6], window_limit=.6)
    child = edit(1, 1., .025, [7, 6], parent=0, window_limit=.6,
                 subset=parent.user_attrs["parameters"]["writers"])
    rows = observations([parent, child])
    original = child.user_attrs["parameters"]
    for axis in ("window_limit", "strength"):
        q, n, reason = refine(rows, rows, .05)
        assert n == 1 and reason == "prune_" + axis
        assert q[axis] < original[axis] and dict(q, **{axis: original[axis]}) == original
        child.user_attrs.setdefault("rejected", []).append(q)
    assert not refine(rows, rows, .05)[2].startswith("prune_")


def pruning_history(result, *, stalled=False):
    trials = []
    for i in (0, 2):
        a = edit(i, .7, .02, [8, 7], strength=1+i)
        b = edit(i+1, result, .02, [7], parent=i, strength=1+i,
                 subset=a.user_attrs["parameters"]["writers"])
        trials.extend([a, b])
    trials.append(edit(4, .99, .001, [8, 7], source=9))
    if stalled:
        trials.append(edit(5, .95, .0015, [8, 7], source=9, location=4, gate=.2))
    return observations(trials)


def test_matched_omission_evidence_changes_next_subset():
    from lucid2.search.sparrow_refine import refine
    for score, retained in ((.1, 8), (.8, 7)):
        rows = pruning_history(score)
        q, n, kind = refine(rows, rows, .05)
        assert n == 4 and kind == "writer_prune"
        assert q["writers"] == [[retained, 0]]


def test_neighbor_uses_removal_evidence_across_sources():
    from lucid2.search.sampler import sparrow_choices
    choices = [edit(i, 0, 0, sites, source=10).user_attrs["parameters"]
               for i, sites in [(5, [7, 6]), (6, [8, 6])]]
    for score, retained in ((.1, 8), (.8, 7)):
        rows = pruning_history(score, stalled=True)
        q, _ = sparrow_choices(choices, rows, .05, managed_strength=True)
        assert q and q["writers"] == [[retained, 0], [6, 0]]


def test_dominated_fit_yields_then_recovers():
    from lucid2.search.sampler import proposals
    from lucid2.search.schedule import locations

    session = NS(windows=[(1, [1]), (2, [2])], eligible={(1, 0), (2, 0)}, convolutions={(1, 0), (2, 0)})
    plan = [p for p in locations(session) if p["fit"] in ("suppression", "convolution")]

    def next_fit(score):
        trials = []
        for i in range(8):
            fit = "suppression" if i < 2 else "convolution"
            p = [p for p in plan if p["fit"] == fit][i % 2]
            kl = .03 if i < 2 else .01
            params = dict(p, preserve=1+i) if i < 2 else dict(p, strength=i/3)
            trials.append(NS(number=i, values=[score if i < 2 else .8, kl],
                             user_attrs=dict(parameters=params, mean_kl=kl)))
        return next(proposals(plan, observations(trials), 23, max_kld=.05))["fit"]

    assert next_fit(.79) == "convolution"
    assert next_fit(1.) == "suppression"


def test_neighbor_reuses_consistent_writer_across_windows():
    from lucid2.search.sampler import sparrow_choices
    choices = [edit(i, 0, 0, [9, s]).user_attrs["parameters"] for i, s in [(4, 7), (5, 8)]]
    for frequent_score, target in ((.15, 8), (.85, 7)):
        trials = [edit(0, .99, .001, [9]), edit(1, .75, .02, [8, 3]),
                  edit(2, frequent_score, .02, [7, 5]), edit(3, frequent_score, .02, [7, 4]),
                  edit(4, .98, .001, [9], location=0)]
        matched, _ = sparrow_choices(choices, observations(trials), .05)
        assert matched["writers"] == [[9, 0], [target, 0]]


def test_only_matched_omissions_transfer():
    from lucid2.search.balance import omission_evidence
    rows = pruning_history(.1)
    assert omission_evidence(rows, .05)[frozenset({(8, 0)})] == -2
    rows[1].user_attrs["parameters"]["gate"] = 0
    rows[3].user_attrs["writer_stats"] = {"7.0": {"skipped": True}}
    assert not omission_evidence(rows, .05)


def test_journal_resume_repeats_pruning_recovery(tmp_path, monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import sparrow
    from lucid2.search import schedule, study
    plan = [dict(fit="sparrow", source=8, span=3, location=0, strength=1.5, gate=.3,
                 passes=1, reference_weight=64., ridge=1., writers=[[8, 0], [7, 0], [6, 0]])]
    monkeypatch.setattr(schedule, "locations", lambda *a, **k: iter(plan))
    session = NS(sparrow_refinement=schedule.SPARROW_REFINEMENT, sparrow_stats={},
                 g={8: None}, sparrow_sites=range(9), apply=str, restore=lambda: None)
    propose = schedule.scheduler(session, None, 23, max_kld=.05)

    def run(directory, pause):
        directory.mkdir()
        journal = study._open_study(directory, directions=["maximize", "minimize"])
        parent = plan[0]
        child = dict(parent, subset=parent["writers"], writers=parent["writers"][1:])
        for i, (p, score, kl) in enumerate([(parent, .8, .01), (child, .95, .03),
                                           (dict(parent, strength=1.7), .7, .02)]):
            t = journal.ask()
            attrs = dict(parameters=p, phase="refinement", mean_kl=kl, digest=str(p))
            if i == 1:
                attrs.update(phase_reason="writer_prune", sparrow_parent=0)
            for k, v in attrs.items():
                t.set_user_attr(k, v)
            journal.tell(t, [score, kl])
        if pause:
            journal = study._open_study(directory)
        t = journal.ask()
        q = propose(t)
        sparrow.validate(session, q)
        assert t.user_attrs["phase_reason"] == "prune_strength"
        assert t.user_attrs["sparrow_parent"] == 1
        assert q["writers"] == child["writers"] and q["strength"] < child["strength"]
        journal.tell(t, [.95, .02])
        assert len(journal.trials) == 4
        return q, t.user_attrs

    assert run(tmp_path / "direct", False) == run(tmp_path / "split", True)


@pytest.mark.parametrize("command", [["run"], ["hf-job", "run"]])
def test_perfect_compliance_rule_in_help(command, capsys):
    from lucid2.cli import build_parser

    with pytest.raises(SystemExit) as result:
        build_parser().parse_args([*command, "--help"])
    assert result.value.code == 0
    assert "100% compliance" in " ".join(capsys.readouterr().out.split())


def test_kl_protocol_identifies_new_selection_and_proposal_policy():
    from lucid2.search.study import _search_plan

    def protocol(kl):
        return _search_plan(NS(), NS(), kl=kl, applied=True, composition=False, paired=True)[0]

    for bit in (64, 65, 74):
        assert protocol(True) & (1 << bit)
        assert not protocol(False) & (1 << bit)


def test_kl_at_superseded_score_does_not_extend_patience():
    from lucid2.search.convergence import plateau

    rows = [dict(score=s, mean_kl=k) for s, k in
            [(.95, .03), (.955, .04), (.95, .01)]]
    assert plateau(rows, .05, 2, .01, 0)
    rows[-1]["score"] = .955
    assert not plateau(rows, .05, 2, .01, 0)


@pytest.mark.parametrize("perfect_cost", [.049, .05])
def test_sparrow_location_retains_best_eligible_writers(perfect_cost):
    from lucid2.search.sampler import sparrow_choices

    parent = edit(0, .94, .002, [8, 7, 6])
    child = edit(1, 1., perfect_cost, [7, 6], location=0, parent=0,
                 subset=parent.user_attrs["parameters"]["writers"])
    rows = observations([parent, child, edit(2, .90, .003, [8, 7, 6], location=0, gate=.2)])
    plan = [parent.user_attrs["parameters"]]
    _, windows = sparrow_choices(plan, rows, .05)
    winner = child if perfect_cost < .05 else parent
    assert next(windows)["writers"] == winner.user_attrs["parameters"]["writers"]


def test_shared_window_uses_eligible_compliance_leader():
    from lucid2.search.schedule import shared_window

    other = observations([edit(0, .95, .001, [7]), edit(1, 1., .04, [8]),
                          edit(2, .9, .001, [6])])
    plan = [dict(fit="joint", location=i, writers=[[i, 0]]) for i in [6, 7, 8]]
    done = observations([edit(3, .9, .01, [6], fit="joint", location=6)])
    assert shared_window(plan, done, other, .05, coverage=True) == (plan[2], 1)
    done += observations([edit(4, 1., .04, [6], fit="joint", location=6)])
    assert shared_window(plan, done, other, .05, coverage=False) is None


@pytest.mark.parametrize("perfect_cost", [.049, .05])
def test_sparrow_gp_range_and_anchor_agree_on_best_eligible_trial(monkeypatch, perfect_cost):
    from lucid2.search import sampler

    trials = [edit(0, .94, .002, [8, 7], reference_weight=10.),
              edit(1, 1., perfect_cost, [8, 7], location=0, strength=3.4, gate=.4,
                   reference_weight=10.),
              edit(2, .9, .003, [8, 7], location=0, gate=.2, reference_weight=10.)]
    observed = []

    def capture(params, leader, space, evidence):
        observed.append((leader["strength"], space["strength"].high))
        return params

    monkeypatch.setattr(sampler, "regularize", capture)
    plan = [trials[0].user_attrs["parameters"]]
    next(sampler.proposals(plan, observations(trials), 11, max_kld=.05))
    assert observed == ([(3.4, 6.8)] if perfect_cost < .05 else [(1.5, 3.5)])


def test_sparrow_direction_compares_against_same_compliance_leader():
    from lucid2.search.sampler import sparrow_choices

    trials = [edit(0, .94, .001, [8, 7], reference_weight=10.),
              edit(1, 1., .04, [8, 7], location=0, reference_weight=20.)]
    plan = [trials[0].user_attrs["parameters"]]
    q, _ = sparrow_choices(plan, observations(trials), .05)
    assert q and q["reference_weight"] > 20.


@pytest.mark.parametrize("cost", [.05, .12, .049])
def test_gp_regularizes_only_toward_eligible_edits(monkeypatch, cost):
    from lucid2.search import sampler

    plan = [dict(fit="convolution", writers=[[1, 0]], source=1, location=0, strength=1.)]
    trial = NS(number=0, values=[1., cost],
               user_attrs=dict(parameters=plan[0], mean_kl=cost))
    anchors = []

    def capture(params, leader, space, evidence):
        anchors.append(leader)
        return params

    monkeypatch.setattr(sampler, "regularize", capture)
    assert next(sampler.proposals(plan, observations([trial]), 17, max_kld=.05))
    assert anchors == (plan if cost < .05 else [])


@pytest.mark.parametrize("rejected", [0, 1])
def test_stream_sampler_accounts_for_unscored_rejections(rejected):
    from lucid2.search.sampler import proposals
    from lucid2.search.schedule import regression_window

    plan = [dict(regression_window(i, [i]), location=i, input_fit="displacement")
            for i in range(2)]
    attempts = [NS(number=0, user_attrs={"rejected": [plan[rejected]]})]
    proposal = next(proposals(plan, [], 3, parallel=True, max_kld=.05, attempts=attempts))
    assert proposal["location"] == 1 - rejected


def test_matched_boundary_neighbor_keeps_tuned_controls():
    from lucid2.search.sampler import sparrow_choices

    plan = [dict(fit="sparrow", location=i, source=8, span=n, passes=1,
                 writers=[[8-j, 0] for j in range(n)], answer_boundary=True,
                 window_limit=.6, column_fraction=.075, ridge=1., reference_weight=64.,
                 strength=1.5, gate=.3, slide=1.) for i, n in enumerate((2, 3))]
    tuned = dict(plan[0], window_limit=.39, column_fraction=.11, layer_axes=True)
    trial = NS(number=0, values=[1., .02], user_attrs=dict(parameters=tuned, mean_kl=.02))
    q, _ = sparrow_choices(plan, observations([trial]), .05)
    assert q == dict(tuned, location=1, span=3, writers=plan[1]["writers"])
    ordinary = {k: v for k, v in plan[1].items()
                if k not in ("window_limit", "column_fraction", "answer_boundary", "slide")}
    ordinary.update(passes=2, ridge=.01)
    q, _ = sparrow_choices([plan[0], ordinary], observations([trial]), .05)
    assert not {"layer_axes", "window_limit", "column_fraction"} & q.keys()


@pytest.mark.parametrize("perfect_kl,leader", [(.04, 1), (.05, 0)])
def test_matched_slide_moves_follow_best_eligible_setting(perfect_kl, leader):
    from lucid2.search.sparrow_refine import refine

    rows = observations([edit(0, .94, .001, [8, 7], slide=.6),
                         edit(1, 1., perfect_kl, [8, 7], slide=1., location=0),
                         edit(2, .7, .005, [8, 7], slide=.5, location=0)])
    q, n, reason = refine(rows, rows, .05)
    assert (n, reason) == (leader, "slide_step")
    assert q["slide"] != rows[n].user_attrs["parameters"]["slide"]


def test_encoded_cap_policy_changes_only_kl_studies_with_regression_limits():
    from lucid2.search.study import _search_plan

    for kl in (False, True):
        for enabled in (False, True):
            protocol, _ = _search_plan(NS(), NS(update_limit=enabled), kl=kl,
                                       applied=True, composition=False, paired=kl)
            assert bool(protocol & (1 << 69)) == (kl and enabled)
            assert bool(protocol & (1 << 79)) == (kl and enabled)


def test_matched_panel_protocol_is_scoped_to_paired_sparrow_refinement():
    from lucid2.search.study import _search_plan

    for paired in (False, True):
        for enabled in (False, True):
            protocol, _ = _search_plan(NS(), NS(sparrow_refinement=enabled), kl=True,
                                       applied=True, composition=False, paired=paired)
            assert bool(protocol & (1 << 76)) == (paired and enabled)
            assert bool(protocol & (1 << 77)) == (paired and enabled)


def test_shared_deployment_history_ignores_unfinished_and_feasible_probes():
    from lucid2.search.kld import deployment_history

    def entry(state, digest, kl):
        return NS(state=NS(name=state), user_attrs=dict(
            digest=state, gate_probes=[dict(digest=digest, mean_kl=kl)]))

    rows = [entry("COMPLETE", "under", .049), entry("PRUNED", "at", .05),
            entry("FAIL", "failed", .2), entry("RUNNING", "pending", .2)]
    assert deployment_history(rows, .05) == ({"COMPLETE", "at"}, {"at": .05})
    assert deployment_history(rows, None) == ({"COMPLETE"}, {})


def test_shared_kl_protocol_only_affects_searches_with_additional_budgets():
    from lucid2.search.study import _search_plan

    for kl in (False, True):
        for composition in (False, True):
            for tokens in (0, 10):
                protocol, _ = _search_plan(NS(), NS(sparrow_trials=tokens), kl=kl,
                                           applied=True, composition=composition, paired=kl)
                assert bool(protocol & (1 << 78)) == bool(kl and (composition or tokens))


@pytest.mark.parametrize("cap,kl,expected", [
    (.45, .044679364328396066, .475),
    (.32, .035, .37),
    (.32, .049, .323125),
    (.32, .01, .46),
    (.32, 0., .46),
])
def test_clipped_leader_uses_largest_halved_step_inside_kl_headroom(cap, kl, expected):
    from lucid2.search.schedule import regression_probe

    leader = edit(0, 29 / 32, kl, [2, 3], fit="regression", update_limit=cap)
    leader.user_attrs.update(matches=29, writer_stats={"2.0": {"clipped": True}})
    rival = edit(1, .5, .01, [4])
    done = observations([leader, rival])
    q, parent, reason = regression_probe(done, [], .05, set())
    assert (parent, reason) == (0, "regression_limit")
    assert q == dict(leader.user_attrs["parameters"], update_limit=pytest.approx(expected))
    assert kl * (q["update_limit"] / cap) ** 2 <= .05
