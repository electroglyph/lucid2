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


def capped(number, score, loss, source=4, **options):
    row = obs(number, score, loss, source=source, location=number, span=2,
              writers=[[source, 0], [source - 1, 0]], answer_boundary=True,
              window_limit=.6, column_fraction=.075, **options)
    row.user_attrs["sparrow_stats"] = {"feedback_clipped": 2}
    return row


def test_capped_boundary_follows_paired_winner_and_rejections():
    from lucid2.search.sparrow_refine import refine

    a, b = capped(0, .91, .91), capped(1, .81, .21, source=7)
    rows = [a, b]
    pilot = [dict(trial=0, matches=292, draws=320), dict(trial=1, matches=224, draws=320)]
    b.user_attrs["sparrow_pilot"] = pilot
    plan = [t.user_attrs["parameters"] for t in rows]
    move = lambda: refine(rows, rows, .01, plan=plan)
    q, parent, kind = move()
    assert parent == 0 and kind == "window_limit"
    assert q == dict(plan[0], window_limit=q["window_limit"]) and 0 < q["window_limit"] < .6
    b.user_attrs["rejected"] = [q]
    q, parent, kind = move()
    assert parent == 0 and kind == "column_fraction"
    assert q == dict(plan[0], column_fraction=q["column_fraction"]) and q["column_fraction"] > .075
    pilot[0]["matches"] = 224
    assert move()[1] == 1
    b.user_attrs["mean_kl"] = .01
    assert move()[1] == 0
    a.user_attrs["sparrow_stats"]["feedback_clipped"] = 0
    assert move()[2] == "writer_prune"


def test_capped_subset_moves_source_only_to_matching_window():
    from lucid2.search.sparrow_refine import refine

    row = capped(0, .9, .5)
    p = row.user_attrs["parameters"]
    p.update(source=5, span=3, subset=[[5, 0], *p["writers"]], strength=2.5)
    other = capped(1, .5, .1).user_attrs["parameters"]
    q, parent, kind = refine([row], [row], .01, plan=[other])
    assert (parent, kind) == (0, "boundary_source")
    assert q == dict(other, strength=2.5)
    for wrong in (dict(other, writers=[[4, 1]]), dict(other, answer_boundary=False)):
        assert refine([row], [row], .01, plan=[wrong])[2] == "window_limit"


def test_boundary_mixed_moves_follow_paired_parent_and_preserve_omissions():
    from lucid2.search.sparrow_refine import refine

    a, b = capped(0, .9, .5), capped(1, .7, .2, source=9)
    p = a.user_attrs["parameters"]
    p.update(source=5, span=3, subset=[[5, 0], *p["writers"]], gate=.2, strength=1.7)
    mixed = dict(p, location=13, branches="mixed", strength=1., gate=.3,
                 writers=[[i, j] for i in (5, 4, 3) for j in (0, 1)])
    mixed.pop("subset")
    evidence = [dict(trial=0, matches=92, draws=100), dict(trial=1, matches=83, draws=100)]
    b.user_attrs["sparrow_pilot"] = evidence
    rows = [a, b]

    def move(window):
        return refine(rows, rows, .01, plan=[window])

    q, n, kind = move(mixed)
    assert (n, kind) == (0, "boundary_mixed")
    assert q == dict(mixed, writers=mixed["writers"][2:], subset=mixed["writers"], gate=.2, strength=1.7)
    for wrong in (dict(mixed, source=6), dict(mixed, writers=mixed["writers"][:-2]),
                  dict(mixed, answer_boundary=False), dict(mixed, storage_policy="exact")):
        assert move(wrong)[2] == "window_limit"
    evidence[0]["matches"] = 80
    assert move(mixed)[1:] == (1, "window_limit")
    evidence[0]["matches"] = 92
    b.user_attrs["rejected"] = [q]
    assert move(mixed)[2] == "window_limit"


def test_boundary_mixed_move_from_feed_forward_keeps_discovered_order():
    from lucid2.search.sparrow_refine import refine

    row = capped(0, .9, .5, branches="feed_forward", storage_policy="exact")
    p = row.user_attrs["parameters"]
    p["writers"] = [[4, 1], [3, 1]]
    mixed = dict(p, branches="mixed", writers=[[4, 0], [4, 1], [3, 0], [3, 1]], location=4)
    assert refine([row], [row], .01, plan=[mixed]) == (mixed, 0, "boundary_mixed")
    full = [[4, 0], [4, 1], [4, 2], [3, 0], [3, 1]]
    p["subset"] = [[4, 1], [4, 2], [3, 1]]
    q, _, kind = refine([row], [row], .01, plan=[dict(mixed, writers=full)])
    assert kind == "boundary_mixed" and q == dict(mixed, subset=full)
    row.user_attrs["parameters"] = mixed
    assert refine([row], [row], .01, plan=[mixed])[2] == "window_limit"


def test_slide_moves_compare_like_panels_even_after_partial_pilot():
    from lucid2.search.sparrow_refine import refine

    a, b = obs(0, .9, slide=.5), obs(1, .8, slide=1.)
    rows = [a, b]
    evidence = [dict(trial=0, matches=60, draws=100)]
    b.user_attrs["sparrow_pilot"] = evidence
    assert refine(rows, rows, .01)[1:] == (0, "slide_step")
    evidence.append(dict(trial=1, matches=70, draws=100))
    assert refine(rows, rows, .01)[1:] == (1, "slide_step")


def test_partial_pilot_cannot_create_a_capped_plateau():
    from lucid2.search.sparrow_refine import refine

    rows = [capped(0, .8, .2, slide=.5), capped(1, .9, .2, slide=1.)]
    rows[1].user_attrs["sparrow_pilot"] = [dict(trial=1, matches=80, draws=100)]
    assert refine(rows, rows, .01)[1:] == (1, "slide_step")


def test_memory_gain_needs_comparable_evidence():
    from lucid2.search.sparrow_refine import refine

    rows = [obs(0, .9), obs(1, .8, parent=0, read=.6, write=.2, balance=0.)]
    evidence = [dict(trial=0, matches=60, draws=100)]
    rows[1].user_attrs["sparrow_pilot"] = evidence
    assert refine(rows, rows, .01)[2] == "writer_prune"
    evidence.append(dict(trial=1, matches=70, draws=100))
    assert refine(rows, rows, .01)[2] == "memory_gain"


def test_sparse_cap_move_requires_a_deployed_limit():
    from lucid2.search.sparrow_refine import refine

    row = capped(0, .9, .2)
    p = row.user_attrs["parameters"]
    row.user_attrs["sparrow_stats"]["feedback_clipped"] = 0
    row.user_attrs["writer_stats"] = {"4.0": dict(cap_adjusted=True), "3.0": dict(clipped=False)}
    assert refine([row], [row], .01, plan=[p])[2] == "window_limit"
    row.user_attrs["writer_stats"]["4.0"]["skipped"] = "unchanged"
    row.user_attrs["sparrow_stats"]["feedback_clipped"] = 1
    assert refine([row], [row], .01, plan=[p]) is None


def test_unrelated_screening_rows_do_not_suppress_paired_slide_evidence():
    from lucid2.search.sparrow_refine import refine

    rows = [obs(0, .9, slide=.5), obs(1, .8, slide=1.), obs(2, .7, slide=.5, gate=.2)]
    rows[-1].user_attrs["sparrow_pilot"] = [
        dict(trial=0, matches=60, draws=100), dict(trial=1, matches=70, draws=100)]
    assert refine(rows, rows, .01)[1:] == (1, "slide_step")
    assert [r.score for r in rows] == [.9, .8, .7]


def test_slide_pilot_winner_survives_unrelated_strength_and_kl_miss():
    from lucid2.search.sparrow_refine import refine

    a, b = obs(0, .9, slide=.5), obs(1, .8, slide=1.)
    b.user_attrs["sparrow_pilot"] = [
        dict(trial=0, matches=60, draws=100), dict(trial=1, matches=70, draws=100)]
    for extra in (obs(2, .2, slide=.7, strength=2.), obs(2, .7, 1., slide=.7)):
        rows = [a, b, extra]
        assert refine(rows, rows, .01)[1:] == (1, "slide_step")
    # An eligible competitor at the same strength still requires screening.
    rows = [a, b, obs(2, .7, slide=.7)]
    assert refine(rows, rows, .01)[1:] == (0, "slide_step")


def test_paired_slide_preserves_screening_strength_plateau():
    from lucid2.search.sparrow_refine import refine

    a, b = capped(0, .9, .2, slide=.5), capped(1, .8, .2, slide=1.)
    b.user_attrs["sparrow_pilot"] = [
        dict(trial=0, matches=60, draws=100), dict(trial=1, matches=70, draws=100)]
    stronger = capped(2, .8, .3, slide=1., strength=2.)
    rows = [a, b, stronger]
    assert refine(rows, rows, .01)[2] == "writer_prune"
    # Once both strength settings have measured gains, the plateau clears.
    b.user_attrs["sparrow_pilot"].append(dict(trial=2, matches=80, draws=100))
    assert refine(rows, rows, .01)[1:] == (1, "slide_step")


def test_failed_slide_stays_available_for_backtracking_with_pilot():
    from lucid2.search.sparrow_refine import refine

    rows = [obs(0, .8), obs(1, .95, 1., slide=1.)]
    rows[1].user_attrs["sparrow_pilot"] = [dict(trial=0, matches=70, draws=100)]
    q, parent, kind = refine(rows, rows, .01)
    assert (q["slide"], parent, kind) == (.5, 0, "slide_step")
