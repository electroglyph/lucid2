# SPDX-License-Identifier: Apache-2.0
from lucid2.search.balance import Observation


def obs(i, score, loss=.2, **params):
    p = dict(fit="sparrow", writers=[[0, 0], [1, 0], [2, 0]], strength=1., location=0)
    p.update(params)
    return Observation(i, dict(parameters=p, mean_kl=loss*.01), score, loss)


def test_matched_sparrow_moves_use_observed_gains_and_paired_support():
    from lucid2.search.sparrow_refine import refine
    parent = obs(0, .75, rendering="think")
    child = obs(1, .95, rendering="think", slide=1.)
    assert refine([parent, child], [parent, child], .01)[0]["slide"] > 1.
    child = obs(1, .6, rendering="think", slide=1.)
    proposal, number, kind = refine([parent, child], [parent, child], .01)
    assert number == 0 and kind == "writer_prune" and len(proposal["writers"]) < 3
    child.user_attrs["sparrow_pilot"] = [
        dict(trial=0, matches=4, draws=10), dict(trial=1, matches=10, draws=10)]
    assert refine([parent, child], [parent, child], .01)[1] == 1
    assert not refine([obs(0, .9, 1.)], [], .01)


def test_memory_interpolates_and_skips_rejected_gain():
    from lucid2.search.sparrow_refine import refine
    rows = [obs(0, .5), obs(1, 1., 1.5, parent=0, read=1., write=0., balance=0.)]
    p, n, kind = refine(rows, rows, .01)
    assert kind == "memory_gain" and n == 1 and 0 < p["read"] < 1 and not p["write"]
    rows[1].user_attrs["rejected"] = [p]
    assert refine(rows, rows, .01)[0] != p


def test_gain_refinement_narrows_failed_bracket_and_updates_one_axis():
    from lucid2.search.sparrow_refine import refine
    rows = [obs(0, .5), obs(1, 1., parent=0, read=.6, write=.2, balance=0.)]
    rows[1].user_attrs["memory_upper"] = dict(read=1.2, write=.4)
    q, _, _ = refine(rows, rows, .01)
    assert .6 < q["read"] < 1.2 and .2 < q["write"] < .4
    rows[1].user_attrs["rejected"] = [q]
    q, _, _ = refine(rows, rows, .01)
    assert q["read"] == .3 and q["write"] == .2
    rows[1].user_attrs["rejected"].append(q)
    q, _, _ = refine(rows, rows, .01)
    assert q["read"] == .6 and q["write"] == .1


def test_subset_removes_contiguous_group_without_reordering_or_reintroducing_skips():
    from lucid2.search.sparrow_refine import refine
    t = obs(0, .9, writers=[[i, 0] for i in range(5, 0, -1)])
    t.user_attrs["writer_stats"] = {"3.0": {"skipped": "inactive"}}
    p, _, _ = refine([t], [t], .01)
    assert p["writers"] == [[2, 0], [1, 0]]
    assert p["subset"] == t.user_attrs["parameters"]["writers"]
    t.user_attrs["rejected"] = [p]
    assert refine([t], [t], .01)[0]["writers"] == [[5, 0], [4, 0]]


def test_failed_slide_shrinks_at_strict_limit_preserving_rendering():
    from lucid2.search.sparrow_refine import refine
    rows = [obs(0, .9, rendering="think"), obs(1, 1., 1., rendering="think", slide=1.)]
    q, n, kind = refine(rows, rows, .01)
    assert kind == "slide_step" and n == 0
    assert q == dict(rows[0].user_attrs["parameters"], slide=.5)
