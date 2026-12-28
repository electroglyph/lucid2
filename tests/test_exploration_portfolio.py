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
