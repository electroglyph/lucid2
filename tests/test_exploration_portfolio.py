# SPDX-License-Identifier: Apache-2.0
"""Offline scheduler checks using synthetic observations."""
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("optuna")
torch = pytest.importorskip("torch")
from lucid2.search import composition, schedule, sparrow_refine, verification
from lucid2.search.balance import Observation
from lucid2.search.sampler import fit_priority


def row(n, score=.75, **changes):
    p = dict(fit="sparrow", writers=[[i, 0] for i in range(6)], passes=2, gate=.4, strength=1.)
    p.update(changes)
    return Observation(n, dict(parameters=p, matches=round(8 * score), mean_kl=.01, digest=str(n)), score, .2)


def test_priority_rewards_reliable_high_scores_and_keeps_exploration():
    from dataclasses import replace
    history = dict(a=[row(i, 1.) for i in range(4)], b=[row(i+4, .5) for i in range(4)], c=[])
    for t in history["b"]:
        t.user_attrs["mean_kl"] = .001
    # Equal distance to the objective, different compliance.
    history["a"] = [replace(t, loss=.5) for t in history["a"]]
    history["b"] = [replace(t, loss=0.) for t in history["b"]]
    def priority(k, limit=.05):
        return fit_priority(k, history, limit, 8, 0)
    assert priority("c") > priority("a") > priority("b")
    assert priority("a", None) == priority("b", None)
    assert priority("a", .01) < priority("b", .01)


def test_attention_subsets_preserve_axis_and_order():
    t = row(0, clip_feedback=True)
    options = list(sparrow_refine._subsets(t))
    assert any(p["writers"] == [[0, 0], [2, 0], [4, 0]] for p in options)
    singles = [p for p in options if len(p["writers"]) == 1]
    assert [p["writers"][0] for p in singles] == t.user_attrs["parameters"]["writers"]
    assert all("clip_feedback" not in p and len(p["subset"]) == 6 for p in singles)


@pytest.mark.parametrize("passes", [1, 2])
def test_pass_pair_is_matched_and_not_repeated(passes):
    t = row(0, passes=passes)
    tried = NS(user_attrs=dict(phase_reason="writer_prune"))
    q, parent, reason = sparrow_refine.refine([t], [t, tried], .05)
    assert q == dict(t.user_attrs["parameters"], passes=3-passes)
    assert (parent, reason) == (0, "pass_compare")
    tried.user_attrs["rejected"] = [q]
    assert sparrow_refine.refine([t], [t, tried], .05)[2] != reason


def test_principal_compares_alignment_and_protection_early():
    from itertools import islice
    p = dict(fit="principal", basis="stock", writers=[[0, 0]], output_mix=0.)
    options = list(islice(schedule.stock_directions(NS(), p), 3))
    assert options == [dict(p, output_mix=.25), dict(p, output_mix=1.), dict(p, input_protection=.5)]


def test_composition_reserves_complementary_hits_and_opposite_gate():
    trials = []
    for i, hits in enumerate([[0,1,2,3], [0,1,2], [4,5], [0], [6,7]]):
        attrs = row(i, gate=0. if i == 3 else .4).user_attrs
        attrs.update(hit_indices=hits, matches=len(hits))
        trials.append(NS(number=i, values=[len(hits)/8, .05 if i==4 else .01], user_attrs=attrs))
    options = composition._additive(trials, [dict(trial=0, matches=4)], .05)
    specs = [p["composition"] for p in options]
    from lucid2.reporting.techniques import trial_techniques
    for spec in specs[:3]:
        p = dict(trials[0].user_attrs["parameters"], composition=spec)
        label = ("Refinements", "gated and ungated SPARROW composition")
        assert (label in trial_techniques(dict(parameters=p))) == (spec["donor_trial"] == 3)
    assert {p["donor_trial"] for p in specs[:3]} == {1,2,3}
    assert all(4 not in (p["anchor_trial"], p["donor_trial"]) for p in specs)


def test_drift_weights_controls_equally():
    stats = verification.summarize([torch.tensor([1., 2., 4.]), torch.tensor([3.])])
    assert stats["control_mean"] == pytest.approx((7/3+3)/2)
    assert stats["first_max"] == 3.
    assert stats["later_control_mean"] == 3.
    assert verification.summarize([torch.tensor([1.])])["later_control_mean"] is None


@pytest.mark.parametrize("changes", [dict(answer_boundary=True), dict(rendering="think"),
                                     dict(temporal=True), dict(writers=[[0, 0]])])
def test_pass_exclusions(changes):
    t = row(0, **changes)
    result = sparrow_refine.refine([t], [t, NS(user_attrs=dict(phase_reason="writer_prune"))], .05)
    assert result is None or result[2] != "pass_compare"


@pytest.mark.parametrize("anchor,donor", [("sparrow", "joint"), ("principal", "joint")])
def test_weak_donor_with_extra_hits_precedes_redundant_donors(anchor, donor):
    trials = []
    for i, hits in enumerate([[0,1,2,3], [0,1,2], [0,1], [4]]):
        attrs = row(i, fit=donor if i else anchor, writers=[[i, 0]]).user_attrs
        attrs["parameters"].pop("gate")
        attrs.update(hit_indices=hits, matches=len(hits))
        trials.append(NS(number=i, values=[len(hits)/8, .01], user_attrs=attrs))
    stream = composition._additive(trials, [dict(trial=0, matches=4)], .05)
    donors = [s["donor_trial"] for p in stream if (s := p["composition"])["anchor_trial"] == 0]
    assert donors[:2] == [1, 3]


def test_reporting_is_aggregate_and_optional():
    from lucid2.reporting.cards import _kl_lines
    from lucid2.reporting.techniques import trial_techniques
    from lucid2.search.audit import payload, encode, expand
    import json

    report = dict(study="test", baseline=0, max_kld=.05, convergence={}, early_stop=None, trials=[])
    assert "continuation_kl" not in payload(report)
    stats = verification.summarize([torch.tensor([.1, .2])])
    drift = dict(stock_repeat=stats, trials={"0": dict(stats, private="secret")}, controls=1, limit=2)
    report["validation"] = dict(drift=drift)
    data = payload(report)
    assert "secret" not in str(data)
    assert expand(json.loads(encode(data)))["continuation_kl"]["0"]["first_max"] == stats["first_max"]
    lines = _kl_lines(dict(trial=0, validation=report["validation"]), [])
    assert any("Maximum first KLD" in line for line in lines)
    drift["stock_repeat"] = {k: v for k, v in stats.items() if k != "control_mean"}
    partial = _kl_lines(dict(trial=0, validation=report["validation"]), [])
    assert not any("Maximum first KLD" in line for line in partial)
    assert not any("Maximum first KLD" in line for line in _kl_lines({}, []))
    t = row(0).user_attrs
    label = ("Refinements", "matched SPARROW pass comparison")
    assert label not in trial_techniques(t)
    assert label in trial_techniques(dict(t, phase_reason="pass_compare"))


@pytest.mark.parametrize("kl,principal", [(True, True), (True, False), (False, True), (False, False)])
def test_plan_identity(kl, principal):
    from lucid2.search.study import _search_plan
    protocol, _ = _search_plan(NS(), NS(principal_plan="hash" if principal else None),
                               kl=kl, paired=kl, applied=True, composition=False)
    assert bool(protocol & (1 << 80)) == (kl or principal)


def test_zero_tie_and_rejected_attempts():
    groups = {"a": [row(0, 0.)], "b": [row(1, 0.)]}
    left = fit_priority("a", groups, .05, 2, 0)
    assert left == fit_priority("b", groups, .05, 2, 0)
    assert fit_priority("a", groups, .05, 2, 1) < left
    groups["b"][0] = row(1, 1.)
    assert fit_priority("b", groups, .05, 2, 0) > fit_priority("a", groups, .05, 2, 0)


def test_donor_evidence_is_optional():
    def trial(n, gate):
        return NS(number=n, values=(.5, .01), user_attrs=row(n, gate=gate).user_attrs)
    anchor, same, opposite = trial(0, 0.), trial(1, 0.), trial(2, .4)
    assert list(composition._alternatives(anchor, [])) == []
    assert list(composition._alternatives(anchor, [same])) == []
    assert list(composition._alternatives(anchor, [same, opposite])) == [opposite]


def test_stock_protection_can_be_removed():
    from itertools import islice
    p = dict(fit="principal", basis="stock", writers=[[0, 0]], input_protection=.5, output_mix=1.)
    assert list(islice(schedule.stock_directions(NS(), p), 2)) == [
        dict(p, output_mix=.25), dict(p, input_protection=0.)]


@pytest.mark.parametrize("case", [
    "singleton", "unrelated", "tie", "exhausted", "rejected", "completed", "invalid", "visited",
])
def test_pruning_evidence_cannot_starve_pass_comparisons(case, monkeypatch):
    # One completed omission. The next pass comparison has yet to get a turn.
    original = row(0, .5, writers=[[2, 0], [1, 0]], source=2)
    pruned = row(1, .5 if case == "tie" else .625, writers=[[1, 0]], source=2,
                 subset=original.user_attrs["parameters"]["writers"])
    pruned.user_attrs.update(phase_reason="writer_prune", sparrow_parent=0)
    leader = row(2, 1., writers=[[2, 0], [1, 0]], source=3)
    fallback = row(3, .875, writers=[[5, 0], [4, 0]], source=5)
    if case == "singleton":
        leader.user_attrs["parameters"]["writers"] = [[2, 0]]
    elif case == "unrelated":
        leader.user_attrs["parameters"]["writers"] = [[7, 0], [6, 0]]
    elif case == "exhausted":
        fallback.user_attrs["rejected"] = list(sparrow_refine._subsets(leader))
    rows = [original, pruned, leader, fallback]
    favored = next(sparrow_refine._subsets(leader), None)
    session = None
    if case == "rejected":
        fallback.user_attrs["rejected"] = [favored]
    elif case == "completed":
        rows.append(row(4, .25, **favored))
    elif case == "visited":
        rows[3] = row(3, .25, **fallback.user_attrs["parameters"])
        rows[3].user_attrs.update(sparrow_parent=leader.number)
    elif case == "invalid":
        from lucid2.modifiers.shared_subspace_steering import sparrow

        def validate(session, candidate):
            if candidate == favored:
                raise ValueError("unsupported subset")

        session = NS()
        monkeypatch.setattr(sparrow, "validate", validate)
    q, n, kind = sparrow_refine.refine(rows, rows, .05, session=session)
    assert (n, kind) == (3 if case == "singleton" else 2, "pass_compare")
    assert q == dict(rows[n].user_attrs["parameters"], passes=1)


@pytest.mark.parametrize("feedback", [True, False])
def test_matched_neighbor_keeps_one_pass_backfit(feedback):
    from lucid2.search.sampler import sparrow_choices

    leader = row(0, source=3, location=0, writers=[[3, 0], [2, 0]], passes=1)
    if feedback:
        leader.user_attrs["parameters"]["clip_feedback"] = True
    neighbor = dict(leader.user_attrs["parameters"], writers=[[2, 0], [1, 0]], source=2,
                    location=1, passes=2, clip_feedback=True)
    proposal, _ = sparrow_choices([neighbor], [leader], .05)
    assert proposal["passes"] == 1
    assert bool(proposal.get("clip_feedback")) == feedback
    assert neighbor["passes"] == 2 and neighbor["clip_feedback"]


def test_stock_direction_deduplicates_catalog_residual_at_a_different_location():
    from lucid2.search.sampler import proposal_key

    base = dict(fit="principal", basis="stock", writers=[[3, 0]], location=0, output_mix=0.)
    residual = dict(base, location=1, output_mix=1.)
    directions = schedule.stock_directions(NS(), base)
    blend, alignment, protection = (next(directions) for _ in range(3))
    assert proposal_key(alignment) == proposal_key(residual)
    assert len({proposal_key(p) for p in (base, blend, alignment, protection)}) == 4


@pytest.mark.parametrize("passes", [1, 2])
@pytest.mark.parametrize("axis", ["temporal", "answer_boundary", "rendering", "singleton", "skipped"])
def test_neighbor_requires_compatible_multiwriter_windows(axis, passes):
    from lucid2.search.sampler import sparrow_choices

    p = dict(source=3, location=0, writers=[[3, 0], [2, 0]], passes=passes)
    other = dict(p, source=2, location=1, writers=[[2, 0], [1, 0]], passes=2, clip_feedback=True)
    if axis == "singleton":
        p["writers"] = [[2, 0]]
    elif axis == "temporal":
        other["temporal"] = 1
    elif axis != "skipped":
        p[axis] = "think" if axis == "rendering" else True
    leader = row(0, **p)
    if axis == "skipped":
        leader.user_attrs["writer_stats"] = {"3.0": {"skipped": True}}
    proposal, _ = sparrow_choices([other], [leader], .05)
    assert proposal["passes"] == 2 and proposal["clip_feedback"]


@pytest.mark.parametrize("collision", [False, True])
def test_pass_comparison_after_journal_reload(monkeypatch, tmp_path, collision):
    import optuna

    def reopen():
        storage = optuna.storages.JournalStorage(
            optuna.storages.journal.JournalFileBackend(str(tmp_path / "rotation.journal"))
        )
        return optuna.create_study(storage=storage, study_name="rotation", load_if_exists=True,
                                   directions=["maximize", "minimize"])

    def window(i):
        return dict(fit="sparrow", source=i, location=i//2, writers=[[i, 0], [i-1, 0]],
                    span=2, passes=2, gate=0., strength=1., reference_weight=10., ridge=.01)

    first, leader = plan = [window(1), window(3)]
    study = reopen()
    subset = dict(first, writers=[[1, 0]], subset=first["writers"])
    for p, score in [(first, .5), (subset, .625), (leader, .875)]:
        trial = study.ask()
        attrs = dict(parameters=p, phase="refinement", mean_kl=.01, digest=str(p))
        if p is subset:
            attrs.update(phase_reason="writer_prune", sparrow_parent=0)
        for k, v in attrs.items():
            trial.set_user_attr(k, v)
        study.tell(trial, [score, .01])

    monkeypatch.setattr(schedule, "locations", lambda *args, **kwargs: iter(plan))
    compared = dict(leader, passes=1)
    events = []

    def apply(p):
        events.append(p)
        return str(first if collision and p == compared else p)

    session = NS(sparrow_refinement=schedule.SPARROW_REFINEMENT, g=dict.fromkeys(range(4)),
                 sparrow_sites=tuple(range(4)), apply=apply, restore=lambda: events.append("restore"),
                 sparrow_stats={})
    propose = schedule.scheduler(session, None, 888, max_kld=.05, sparrow_trials=4)
    study = reopen()
    trial = study.ask()
    candidate = propose(trial)
    assert (candidate == compared) != collision
    trial.set_user_attr("parameters", candidate)
    trial.set_user_attr("mean_kl", .01)
    study.tell(trial, [1., .01])
    saved = reopen().trials
    assert len(saved) == 4
    attrs = saved[3].user_attrs
    assert attrs["digest"] == str(candidate)
    if collision:
        assert events[:2] == [compared, "restore"]
        assert attrs["phase_reason"] != "pass_compare"
        assert "sparrow_parent" not in attrs
        assert compared in attrs["rejected"]
        events.clear()
        propose(reopen().ask())
        assert compared not in events
    else:
        assert attrs["phase_reason"] == "pass_compare"
        assert attrs["sparrow_parent"] == 2


@pytest.mark.parametrize("kl,principal,refine", [
    (True, False, 6), (True, False, 0), (False, False, 0), (False, True, 0), (True, True, 6)
])
def test_comparison_protocol_only_changes_affected_plans(kl, principal, refine):
    from lucid2.search.study import _search_plan
    propose = NS(principal_plan="hash" if principal else None, sparrow_refinement=refine)
    protocol, _ = _search_plan(NS(), propose, kl=kl, paired=kl, applied=True, composition=False)
    assert bool(protocol & (1 << 81)) == bool(principal or refine)


@pytest.mark.parametrize("axis", ["gate", "clip_feedback"])
@pytest.mark.parametrize("prior", ["passes", "subset", "strength", "completed", "rejected"])
def test_matched_comparisons_use_actual_recipe(axis, prior):
    from lucid2.search.sampler import sparrow_choices

    leader = row(2, .875, location=0, source=5)
    p = leader.user_attrs["parameters"]
    if axis == "gate":
        target = dict(p, gate=0.)
    else:
        p.update(gate=0., passes=1, clip_feedback=True)
        leader.user_attrs["sparrow_stats"] = {"feedback_clipped": 1}
        target = {k: v for k, v in p.items() if k != axis}
    previous = target.copy()
    if prior == "passes":
        previous.update(passes=3 - p["passes"])
    elif prior == "subset":
        previous.update(writers=p["writers"][:1], subset=p["writers"])
    elif prior == "strength":
        previous.update(strength=.75)
    else:
        previous.update(location=1)
    history = [row(0, .5, **previous), leader]
    if prior in ("completed", "rejected"):
        history.insert(1, row(1, .25, **dict(p, strength=.75)))
        if prior == "rejected":
            history.pop(0)
            leader.user_attrs["rejected"] = [previous]
    proposal, _ = sparrow_choices([p], history, .05)
    if prior in ("completed", "rejected"):
        assert proposal != target
    else:
        assert proposal == target


def test_other_pass_does_not_stall_matched_direction():
    from lucid2.search.sampler import sparrow_choices

    p = dict(location=0, source=5, gate=0., passes=1)
    lower = row(0, .5, reference_weight=10., **p)
    leader = row(1, .875, reference_weight=20., **p)
    other = row(2, .25, reference_weight=10., **dict(p, passes=2))
    proposal, _ = sparrow_choices([leader.user_attrs["parameters"]], [lower, leader, other], .05)
    assert proposal and proposal["passes"] == 1 and proposal["reference_weight"] > 20.


def test_stock_pruning_matches_native_recipe_after_last_move_is_removed():
    from lucid2.search.sampler import proposal_key

    native = dict(fit="principal", basis="stock", location=1, writers=[[0, 0]], strength=1.,
                  output_mix=0., input_protection=0.)
    full = dict(native, location=0, writers=[[1, 0], [0, 0]], reused_writers=[[1, 0]],
                moves=[[1, 0, "input", 0, 1, .5]])
    parent = Observation(0, dict(parameters=full, mean_kl=.01), .75, .2)
    reduced, moved = schedule.stock_subsets([parent], .05)
    assert proposal_key(reduced) == proposal_key(native)
    assert proposal_key(moved) != proposal_key(dict(moved, moves=[]))
    assert proposal_key(reduced) != proposal_key(dict(native, output_mix=.25))


@pytest.mark.parametrize("passes", [1, 2])
def test_direct_neighbor_also_drops_dependent_norm_feedback(passes):
    from lucid2.search.sampler import sparrow_choices

    leader = row(0, source=3, location=0, writers=[[3, 0], [2, 0]], passes=passes)
    neighbor = dict(leader.user_attrs["parameters"], writers=[[2, 0], [1, 0]], source=2,
                    location=1, passes=2, clip_feedback=True, post_norm=True)
    proposal, _ = sparrow_choices([neighbor], [leader], .05)
    assert proposal["passes"] == passes
    assert "clip_feedback" not in proposal and "post_norm" not in proposal
    assert neighbor["post_norm"] and neighbor["clip_feedback"]


def test_stock_history_metadata_does_not_split_equivalent_proposals():
    from lucid2.search.sampler import proposal_key

    native = dict(fit="principal", basis="stock", writers=[[1, 1]], strength=1.)
    retained = dict(native, branch_gain=1., reused_writers=[[1, 1]])
    assert proposal_key(retained) == proposal_key(native)
    assert proposal_key(dict(retained, branch_gain=1.1)) != proposal_key(native)


@pytest.mark.parametrize("principal,tokens", [(False, 0), (True, 0), (False, 4), (True, 4)])
@pytest.mark.parametrize("kl", [True, False])
def test_recipe_protocol_includes_sampler_without_kl(principal, tokens, kl):
    from lucid2.search.study import _search_plan
    propose = NS(principal_plan="hash" if principal else None, sparrow_trials=tokens)
    protocol, _ = _search_plan(NS(), propose, kl=kl, paired=kl, applied=True, composition=False)
    assert bool(protocol & (1 << 82)) == bool(principal or tokens)
    assert bool(protocol & (1 << 83)) == bool(principal or tokens)
    assert bool(protocol & (1 << 84)) == bool((principal and kl) or tokens)
    assert bool(protocol & (1 << 85)) == bool(tokens)
    assert bool(protocol & (1 << 87)) == bool(tokens)
    assert bool(protocol & (1 << 88)) == kl
    with_memory, _ = _search_plan(NS(memory={1: 1}), propose, kl=kl, paired=kl, applied=True, composition=False)
    assert with_memory & (1 << 88)


@pytest.mark.parametrize("kl,tokens,refinement,additive,changed", [
    (True, 4, schedule.SPARROW_REFINEMENT, False, True),
    (True, 4, 2, True, True),
    (True, 4, 2, False, False),
    (True, 0, 0, True, False),
    (False, 4, 0, False, False),
])
def test_retained_branch_protocol(kl, tokens, refinement, additive, changed):
    from lucid2.search.study import _search_plan

    propose = NS(sparrow_trials=tokens, sparrow_refinement=refinement)
    protocol, _ = _search_plan(NS(), propose, kl=kl, paired=additive, applied=True, composition=additive)
    assert bool(protocol & (1 << 86)) == changed


@pytest.mark.parametrize("fit", ["principal", "sparrow"])
def test_complementary_first_donor_only_scheduled_once_per_gain(fit):
    trials = []
    for n, hits in enumerate(([0, 1, 2], [2, 3], [1])):
        attrs = row(n, fit=fit if n == 0 else "joint", writers=[[n, 0]]).user_attrs
        attrs.update(hit_indices=hits, matches=len(hits))
        trials.append(NS(number=n, values=[len(hits)/8, .01], user_attrs=attrs))
    specs = list(composition._additive(trials, [dict(trial=0, matches=3)], .05))
    keys = [composition._identity(p["composition"]) for p in specs]
    assert len(keys) == len(set(keys))
    assert specs[0]["composition"]["donor_trial"] == 1
    assert {p["composition"]["donor_trial"] for p in specs if p["composition"]["anchor_trial"] == 0} == {1, 2}


@pytest.mark.parametrize("passes", [1, 2])
@pytest.mark.parametrize("feedback", [False, True])
def test_backfit_proposals_validate_across_window_sizes_and_skipped_writers(passes, feedback):
    from lucid2.modifiers.shared_subspace_steering import sparrow
    from lucid2.search.sampler import sparrow_choices

    sites = tuple(range(12))
    session = NS(sparrow_refinement=schedule.SPARROW_REFINEMENT, g=dict.fromkeys(sites),
                 sparrow_sites=sites, sparrow_norms={(0, 0): True})

    def window(span, count, clipped):
        p = dict(fit="sparrow", source=sites[-1], location=span, span=span, passes=count,
                 writers=sparrow.window(sites, sites[-1], span), gate=.3, strength=1.,
                 reference_weight=10., ridge=.01)
        if clipped and span > 1:
            p["clip_feedback"] = True
            if span == len(sites):
                p["post_norm"] = True
        sparrow.validate(session, p)
        return p

    catalog = [window(n, 2 if n > 1 else 1, True) for n in range(1, len(sites) + 1)]
    for span in range(2, len(sites) + 1):
        leader = row(0, **window(span, passes, feedback))
        p = leader.user_attrs["parameters"]
        for skipped in range(span + 1):
            leader.user_attrs["writer_stats"] = {
                f"{i}.{j}": {"skipped": True} for i, j in p["writers"][:skipped]
            }
            for subset in sparrow_refine._subsets(leader, session):
                sparrow.validate(session, subset)
                assert 0 < len(subset["writers"]) < span - skipped
            history = [leader, NS(user_attrs=dict(phase_reason="writer_prune"))]
            move = sparrow_refine.refine([leader], history, .05, session=session)
            if span - skipped >= 2:
                assert move == (dict(p, passes=3-passes), 0, "pass_compare")
                history[-1].user_attrs["rejected"] = [move[0]]
                fallback = sparrow_refine.refine([leader], history, .05, session=session)
                assert fallback and fallback[2] == "writer_prune"
            else:
                assert move is None
            for other in catalog:
                if other["span"] == span:
                    continue
                neighbor, _ = sparrow_choices([other], [leader], .05)
                overlap = set(map(tuple, p["writers"][skipped:])) & set(map(tuple, other["writers"]))
                assert bool(neighbor) == bool(overlap)
                if neighbor:
                    sparrow.validate(session, neighbor)


@pytest.mark.parametrize("rejected", [False, True])
@pytest.mark.parametrize("other_pass", [False, True])
def test_token_variant_skips_equivalent_enclosures_only(rejected, other_pass):
    leader = row(0, 1., writers=[[3, 0], [2, 0]], source=3, location=0, span=2, passes=1)
    p = leader.user_attrs["parameters"]
    variant = dict(p, location=1, span=3, subset=[*p["writers"], [1, 0]],
                   passes=2 if other_pass else 1, benign_null=.5)
    previous = dict(p, strength=2.) if rejected else variant
    rows = [leader, row(1, .5, **previous)]
    if rejected:
        rows[1].user_attrs["rejected"] = [variant]
    q, parent = schedule.token_variant(NS(), rows, rows, .05)
    assert parent == 0
    assert q == (dict(p, benign_null=.5) if other_pass else dict(p, slide=1.))


@pytest.mark.parametrize("axis", ["strength", "reference_weight"])
@pytest.mark.parametrize("enclosed_leader", [False, True])
def test_sparrow_direction_uses_matching_enclosures(axis, enclosed_leader):
    from lucid2.search.sampler import sparrow_choices

    p = dict(fit="sparrow", source=3, writers=[[3, 0], [2, 0]], span=2, location=0, passes=1, gate=0.,
             strength=1., reference_weight=10.)
    enclosed = dict(p, location=1, span=3, subset=[*p["writers"], [1, 0]])
    lower, better = (p, enclosed) if enclosed_leader else (enclosed, p)
    leader = row(1, 1., **dict(better, **{axis: p[axis]*2}))
    plan = [leader.user_attrs["parameters"]]
    for change in [dict(passes=2), dict(source=4), dict(gate=.2), dict(writers=[[3, 0]])]:
        assert sparrow_choices(plan, [row(0, .5, **dict(lower, **change)), leader], .05)[0] is None
    proposal, _ = sparrow_choices(plan, [row(0, .5, **lower), leader], .05)
    assert proposal and proposal[axis] > p[axis]*2
    assert dict(proposal, **{axis: p[axis]}) == better


@pytest.mark.parametrize("slot", [0, 1])
def test_stock_omissions_ignore_gains_only_on_absent_branches(slot):
    from lucid2.search.sampler import proposal_key
    from lucid2.modifiers.shared_subspace_steering.principal import writer_strength

    p = dict(fit="principal", basis="stock", writers=[[3, 0], [3, 1]], location=0,
             strength=1., branch_gain=2., period=2, phase=1, modulation=1.25)
    parent = Observation(0, dict(parameters=p, mean_kl=.01), .75, .2)
    retained = next(q for q in schedule.stock_subsets([parent], .05) if q["writers"] == [[3, slot]])
    native = dict(fit="principal", basis="stock", writers=[[3, slot]], location=1, strength=1.)
    if slot:
        native["branch_gain"] = 2.
    else:
        native.update(period=2, phase=1, modulation=1.25)
    assert writer_strength(native, 3, slot) == writer_strength(retained, 3, slot)
    assert proposal_key(native) == proposal_key(retained)
    altered = dict(native, **{"branch_gain" if slot else "modulation": 1.5})
    assert proposal_key(native) != proposal_key(altered)


def test_stock_kl_bracket_matches_pruned_and_direct_windows():
    low = dict(fit="principal", basis="stock", location=0, strength=1., writers=[[1, 0]])
    high = dict(low, subset=True, location=1, strength=2., moves=[], output_mix=0.,
                input_protection=0., reused_writers=[[1, 0]])
    rows = [Observation(0, dict(parameters=low, mean_kl=.01), .5, .2),
            Observation(1, dict(parameters=high, mean_kl=.08), 1., .8)]
    result = schedule.bracket_step(rows, set(), .05)
    assert result is not None
    step, parent = result
    assert parent == 1 and 1. < step["strength"] < 2.
    assert dict(step, strength=2.) == high
    rows[0].user_attrs["rejected"] = [dict(low, strength=step["strength"])]
    assert schedule.bracket_step(rows, set(), .05) is None
    rows[0].user_attrs.clear()
    rows[0].user_attrs.update(parameters=dict(low, output_mix=.25), mean_kl=.01)
    assert schedule.bracket_step(rows, set(), .05) is None


def test_sparrow_gp_shares_evidence_only_for_same_retained_fit(monkeypatch):
    from lucid2.search import sampler

    p = dict(location=0, source=3, writers=[[3, 0], [2, 0]], span=2, passes=1,
             gate=0., reference_weight=10., ridge=.01)
    retained = dict(p, location=1, span=3, subset=[*p["writers"], [1, 0]], gate=.3)
    leader = row(0, 1., **p)
    rows = [leader, row(1, .5, **retained)]
    for change in [dict(passes=2), dict(source=4), dict(writers=[[3, 0]]),
                   dict(clip_feedback=True), dict(rendering="think")]:
        rows.append(row(len(rows), .25, **dict(retained, **change)))
    evidence = []

    def observe(params, anchor, space, count):
        evidence.append((anchor, count))
        return params

    monkeypatch.setattr(sampler, "regularize", observe)
    next(sampler.proposals([leader.user_attrs["parameters"]], rows, 18, max_kld=.05))
    assert evidence == [(leader.user_attrs["parameters"], 2)]


@pytest.mark.parametrize("method", ["stochastic", "other"])
def test_sparrow_log_step_respects_matching_encoded_upper_bound(method):
    from lucid2.search.sampler import sparrow_choices

    p = dict(source=3, writers=[[3, 0], [2, 0]], span=2, location=0, passes=1, gate=0.)
    low = row(1, .25, reference_weight=10., **p)
    high = row(0, .5, reference_weight=24., projection=method, **dict(
        p, location=1, span=3, subset=[*p["writers"], [1, 0]]))
    high.user_attrs["mean_kl"] = .08
    leader = row(2, 1., reference_weight=20., **p)
    plan = [leader.user_attrs["parameters"]]
    proposal, _ = sparrow_choices(plan, [high, low, leader], .05)
    expected = (20 * 24)**.5 if method == "stochastic" else 20 * 2**.5
    assert proposal["reference_weight"] == pytest.approx(expected)
    assert "projection" not in proposal


def test_stock_neutral_modulation_is_equivalent_to_unmodulated():
    from lucid2.search.sampler import proposal_key

    base = dict(fit="principal", basis="stock", writers=[[0, 0], [1, 0]], strength=1.)
    periodic = dict(base, period=2, phase=0, modulation=1.)
    assert proposal_key(base) == proposal_key(periodic)
    active = dict(periodic, modulation=1.2)
    assert proposal_key(active) == proposal_key(dict(active, periodic_branch="attention"))
    assert proposal_key(active) != proposal_key(base)


@pytest.mark.parametrize("blocked", ["managed", "rejected", "neither", "both"])
def test_local_step_keeps_other_measured_axis_available(blocked):
    from lucid2.search.sampler import sparrow_choices

    p = dict(source=5, location=0, gate=0., passes=1, reference_weight=20., strength=2.)
    leader = row(2, 1., **p)
    rows = [row(0, .4, **dict(p, reference_weight=10.)), row(1, .5, **dict(p, strength=1.)), leader]
    anchor = leader.user_attrs["parameters"]
    strength = dict(anchor, strength=2 * 2**.5)
    reference = dict(anchor, reference_weight=20 * 2**.5)
    if blocked in ("rejected", "both"):
        leader.user_attrs["rejected"] = [strength, reference] if blocked == "both" else [strength]
    result, _ = sparrow_choices([anchor], rows, .05, managed_strength=blocked == "managed")
    assert result == {"neither": strength, "both": None}.get(blocked, reference)


@pytest.mark.parametrize("alternative", [False, True])
def test_neighbor_skips_duplicate_after_transferring_controls(alternative):
    from lucid2.search.sampler import sparrow_choices

    leader = row(0, 1., source=3, writers=[[3, 0], [2, 0]], location=2, span=3,
                 subset=[[3, 0], [2, 0], [1, 0]], passes=1, gate=0.)
    direct = dict(leader.user_attrs["parameters"], span=2, location=0, passes=2, clip_feedback=True)
    direct.pop("subset")
    other = dict(direct, location=1, source=2, writers=[[2, 0], [1, 0]])
    plan = [direct, other] if alternative else [direct]
    result, _ = sparrow_choices(plan, [leader], .05)
    expected = dict(other, passes=1)
    expected.pop("clip_feedback")
    assert result == (expected if alternative else None)
    assert all(p["clip_feedback"] and p["passes"] == 2 for p in plan)
    # A different solve over the same sites is still eligible.
    distinct = dict(direct, ridge=.02)
    assert sparrow_choices([distinct, other], [leader], .05)[0]["ridge"] == .02


@pytest.mark.parametrize("measured,expected", [(None, 0.), (.049, 0.), (.05, .2)])
def test_pruned_gate_evidence_survives_journal_reload(tmp_path, measured, expected):
    import optuna
    from lucid2.search.balance import observations
    from lucid2.search.sampler import sparrow_choices

    def reopen():
        storage = optuna.storages.JournalStorage(
            optuna.storages.journal.JournalFileBackend(str(tmp_path / "gate.journal"))
        )
        return optuna.create_study(storage=storage, study_name="gate", load_if_exists=True,
                                   directions=["maximize", "minimize"])

    study = reopen()
    for t in (row(0, .5, source=6, location=1), row(1, .5, source=5, location=0, strength=.9),
              row(2, 1., source=5, location=0, slide=1., benign_null=.5)):
        trial = study.ask()
        for key, value in t.user_attrs.items():
            trial.set_user_attr(key, value)
        study.tell(trial, [t.score, .01])
    trial = study.ask()
    trial.set_user_attr("sparrow_attempt", True)
    if measured is not None:
        trial.set_user_attr("gate_probes", [dict(mean_kl=measured, gate=0.)])
    study.tell(trial, state=optuna.trial.TrialState.PRUNED)
    for history in (study.trials, reopen().trials):
        done = observations(history[:-1])
        anchor = done[-1].user_attrs["parameters"]
        assert sparrow_choices([anchor], done, .05, attempts=history)[0]["gate"] == expected
        assert sparrow_refine.gate_pair(done, history, .05, set())[0]["gate"] == expected
        anchor["passes"] = 1
        assert schedule.token_variant(NS(), done, history, .05)[0]["gate"] == expected


def _measurement(n, score, p, kl):
    return Observation(n, dict(parameters=p, mean_kl=kl), score, .2)


@pytest.mark.parametrize("rejected", [False, True])
def test_protection_step_moves_past_equivalent_stock_parent(rejected):
    p = dict(fit="principal", basis="stock", location=0, writers=[[3, 0]], strength=1.)
    first = _measurement(0, 1., p, .09)
    second = _measurement(1, 1., dict(p, strength=2.), .09)
    protected = dict(p, location=1, subset=[[3, 0], [2, 0]], input_protection=.5)
    child = _measurement(2, .5, dict(p, strength=.5), .01)
    child.user_attrs["rejected_strength_parent"] = second.number
    last = _measurement(3, .5, dict(p, strength=.3) if rejected else protected, .01)
    last.user_attrs["rejected_strength_parent"] = first.number
    if rejected:
        last.user_attrs["rejected"] = [protected]
    assert schedule.protection_step([first, second, child, last], .05) == (
        dict(second.user_attrs["parameters"], input_protection=.5), second.number)


@pytest.mark.parametrize("fit", ["sparrow", "principal"])
def test_strength_step_skips_equivalent_retained_fit(fit):
    p = dict(fit=fit, writers=[[3, 0]], location=0, strength=1.)
    if fit == "principal":
        p["basis"] = "stock"
    kl = .08 if fit == "principal" else .01
    leader = _measurement(1, 1., p, kl)
    candidate, parent = schedule.strength_step([leader], .05)
    assert parent == 1 and 0 < candidate["strength"] < 1
    earlier = _measurement(0, .25, dict(candidate, location=1, subset=[[3, 0], [2, 0]]), kl)
    assert schedule.strength_step([earlier, leader], .05) == (None, None)


def test_local_step_uses_strength_when_latest_reference_step_was_rejected():
    from lucid2.search.sampler import sparrow_choices

    p = dict(source=5, location=0, gate=0., passes=1, reference_weight=20., strength=2.)
    leader = row(2, 1., **p)
    anchor = leader.user_attrs["parameters"]
    rows = [row(0, .4, **dict(p, strength=1.)), row(1, .5, **dict(p, reference_weight=10.)), leader]
    rejected = dict(anchor, reference_weight=20 * 2**.5, span=7, location=1,
                    subset=[*anchor["writers"], [6, 0]])
    attempts = rows + [NS(number=3, user_attrs=dict(rejected=[rejected]))]
    assert sparrow_choices([anchor], rows, .05, attempts=attempts)[0] == dict(anchor, strength=2 * 2**.5)
    assert sparrow_choices([anchor], rows, .05, attempts=attempts, managed_strength=True)[0] is None


def test_neighbor_skips_rejected_subset_from_another_window():
    from lucid2.search.sampler import sparrow_choices

    leader = row(0, 1., source=3, writers=[[3, 0], [2, 0]], location=0, span=2, passes=1, gate=0.)
    nearest = dict(leader.user_attrs["parameters"], location=1, source=4)
    other = dict(nearest, location=2, source=5)
    rejected = dict(nearest, location=3, span=3, subset=[*nearest["writers"], [1, 0]])
    failed = NS(number=1, user_attrs=dict(rejected=[rejected]))
    # A stalled gate comparison triggers an overlapping neighbor probe.
    rows = [leader, row(2, .5, **dict(nearest, location=0, source=3, gate=.3))]
    assert sparrow_choices([nearest, other], rows, .05, attempts=[leader, failed, rows[-1]])[0] == other


@pytest.mark.parametrize("case", ["interpolate", "tie", "regression"])
def test_pruned_kl_recovery_leaves_other_parent_available(case):
    rows = []
    for source in (7, 9):
        p = dict(fit="regression" if case == "regression" else "sparrow",
                 writers=[[source, 0], [source-1, 0]], source=source)
        low = dict(p, strength=1.)
        if case != "interpolate":
            low["source"] -= 2
        rows.append(Observation(len(rows), dict(parameters=low, mean_kl=.01), .75, .2))
        high = dict(p, strength=2.)
        attrs = dict(parameters=high, mean_kl=.055, kl_measurement=dict(prompt_se=.01))
        rows.append(Observation(len(rows), attrs, .75 if case == "tie" else 1., .8))

    first, parent = schedule.strength_step(rows, .05)
    assert parent == 1
    failed = NS(user_attrs=dict(rejected=[first]))
    step, parent = schedule.strength_step(rows, .05, attempts=[*rows, failed])
    assert parent == 3 and step["source"] == 9
    assert step["strength"] == first["strength"]


def test_rejected_boundary_recovery_does_not_hide_second_best_projection():
    rows = [row(0, .125, source=2), row(1, .75, source=7), row(2, .875, source=9)]
    for t, kl in zip(rows, (.01, .07, .08)):
        t.user_attrs["mean_kl"] = kl
    step, parent = schedule.boundary_step(rows, set(), rows[:1], .05)
    assert parent == 2
    rows[-1].user_attrs["rejected"] = [step]
    assert schedule.boundary_step(rows, set(), rows[:1], .05)[1] == 1


@pytest.mark.parametrize("tied", [False, True])
def test_rejected_unscored_strength_only_rules_out_that_recovery(tied):
    rows = [row(0, .75 if tied else .125, source=2), row(1, .75, source=7)]
    rows[1].user_attrs.update(mean_kl=.07, kl_measurement=dict(prompt_se=.03))

    def recovery():
        if tied:
            return schedule.tied_boundary(rows, set(), .05)
        return schedule.boundary_step(rows, set(), rows[:1], .05)

    step, parent = recovery()
    assert parent == 1
    rows[-1].user_attrs["rejected"] = [dict(step, strength=step["strength"] * .5)]
    assert recovery() == (step, parent)
