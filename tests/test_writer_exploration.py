# SPDX-License-Identifier: Apache-2.0
"""Equal-budget synthetic searches. Scores depend on deployed sites and source."""
from types import SimpleNamespace as NS

import pytest

optuna = pytest.importorskip("optuna")
from lucid2.search import schedule
from lucid2.search.balance import observations


def window(source, layers, location, slots=(0, 1)):
    return dict(fit="sparrow", source=source, span=len(layers), location=location,
                writers=[[i, j] for i in layers for j in slots], branches="mixed",
                answer_boundary=True, passes=1, window_limit=.6, slide=1.,
                column_fraction=.075, reference_weight=64., strength=1.5, gate=.3, ridge=1.)


def trial(i, p, score, kl=.02, **extra):
    return NS(number=i, values=(score, kl), user_attrs=dict(
        parameters=p, mean_kl=kl, digest=str(i), **extra))


def test_capped_strength_does_not_keep_chasing_a_flat_slide():
    p = window(7, [7, 6], 0)
    def next_strength(other_score, clipped):
        stats = dict(feedback_clipped=clipped)
        rows = observations([trial(0, dict(p, slide=.75), other_score, sparrow_stats=stats),
                             trial(1, p, .75, sparrow_stats=stats)])
        return schedule.strength_step(rows, .1, sparrow=True)[0]
    assert next_strength(.75, 4) is None
    assert next_strength(.5, 4) is not None
    assert next_strength(.75, 3) is not None


def test_subset_does_not_consume_full_window(monkeypatch):
    p = window(4, [4, 3], 0)
    subset = dict(p, writers=p["writers"][2:], subset=p["writers"])
    plan = [p, window(7, [7, 6], 1)]
    monkeypatch.setattr(schedule, "locations", lambda *a, **kw: iter(plan))
    study = optuna.create_study(directions=["maximize", "minimize"])
    t = study.ask()
    for k, v in trial(0, subset, .7, phase="startup").user_attrs.items():
        t.set_user_attr(k, v)
    study.tell(t, [.7, .02])
    s = NS(sparrow_refinement=schedule.SPARROW_REFINEMENT, apply=str,
           restore=lambda: None, sparrow_stats={})
    assert schedule.scheduler(s, None, 1, max_kld=.1)(study.ask()) == p


def decoder(depth, peak):
    """Synthetic residual contrasts with a known split-half agreement order."""
    torch = pytest.importorskip("torch")
    g = {}
    for i in range(depth):
        distance = abs(i - peak) * 2 + (i > peak)
        cosine = 1 - distance / (2 * depth)
        g[i] = torch.tensor([[1., 0.], [cosine, (1 - cosine**2)**.5]] * 2)
    return NS(g=g, b={i: torch.zeros_like(v) for i, v in g.items()},
              sparrow_sites=tuple(range(depth)), sparrow_ff_sites=[(i, 1) for i in reversed(range(depth))],
              local=NS(tokenizer=NS(_lucid2_answer_prefix="answer")),
              injection=None, modes={}, sparrow_stats={}, writer_stats={},
              sparrow_refinement=schedule.SPARROW_REFINEMENT, restore=lambda: None)


def inventory(session, **kw):
    from lucid2.modifiers.shared_subspace_steering import sparrow

    for i, p in enumerate(sparrow.locations(session)):
        yield dict(p, location=i)


def simulate(depth, peak, seed, budget, resume=None, distant=False, flat=False, baseline=.5):
    from lucid2.modifiers.shared_subspace_steering import sparrow
    from lucid2.search.sampler import proposal_key

    session = decoder(depth, peak)
    study = optuna.create_study(directions=["maximize", "minimize"])

    def apply(p):
        sparrow.validate(session, p)
        session.sparrow_stats = {"feedback_clipped": len(p["writers"]) if "window_limit" in p else 0}
        return proposal_key({k: v for k, v in p.items() if k not in ("location", "span", "subset")})

    session.apply = apply
    results = []
    for i in range(budget):
        if i == 0 or i == resume:
            propose = schedule.scheduler(session, None, seed, max_kld=.06, sparrow_trials=budget)
        t = study.ask()
        t.set_user_attr("sparrow_attempt", True)
        p = propose(t)
        sites = {layer for layer, _ in p["writers"]}
        score = 1. if distant and max(sites) == depth - 1 else baseline
        if not (flat or distant) and p.get("branches") == "mixed" and p.get("answer_boundary"):
            if sites == {peak - 1, peak - 2}:
                score = .9
            if sites == {peak - 2, peak - 3}:
                score = 1.
        t.set_user_attr("parameters", p)
        t.set_user_attr("mean_kl", .02)
        study.tell(t, [score, .02])
        results.append((t.user_attrs["phase_reason"], p, score, t.user_attrs["digest"]))
    return results


@pytest.mark.parametrize("depth,peak,seed", [(19, 12, 11), (29, 17, 91)])
def test_reach_unseen_writers_and_change_only_the_source(monkeypatch, depth, peak, seed):
    monkeypatch.setattr(schedule, "locations", inventory)
    rows = simulate(depth, peak, seed, 16)
    assert rows == simulate(depth, peak, seed, 16, resume=7)
    assert len({r[3] for r in rows}) == 16
    assert any(reason == "coverage" for reason, *_ in rows[4:])
    winners = [p for _, p, score, _ in rows if score == 1.]
    assert len({p["source"] for p in winners}) >= 2
    assert len({str(p["writers"]) for p in winners}) == 1
    # Require the full recipes, including writer order, norm limit, gate
    # and enclosing window. Merely touching the same layers is insufficient.
    direct = window(peak - 2, [peak - 2, peak - 3], None)
    enclosing = window(peak, range(peak, peak - 4, -1), None)
    alternate = dict(direct, source=peak, span=4, subset=enclosing["writers"])
    deployed = [dict(p, location=None) for p in winners]
    assert direct in deployed and alternate in deployed
    assert any(reason == "writer_neighbor" and score == 1. for reason, _, score, _ in rows)
    assert any(reason == "source_compare" and score == 1. for reason, _, score, _ in rows)


def test_distant_signal_survives_misleading_calibration(monkeypatch):
    monkeypatch.setattr(schedule, "locations", inventory)
    rows = simulate(27, 5, 77, 16, distant=True)
    assert any(reason == "writer_explore" and score == 1. for reason, _, score, _ in rows)


def test_unavailable_neighbor_preserves_distance_turn():
    from lucid2.search.sparrow_refine import explore_window

    close = window(6, [6], 0)
    far = window(15, [15], 1)
    done = observations([trial(0, window(4, [4], 2), .5),
                         trial(1, window(5, [5], 3), .8, phase_reason="writer_explore"),
                         trial(2, window(3, [3], 4), .6)])
    assert explore_window(None, [close, far], [6, 15], done, done, set(), .06) == (
        far, None, "writer_explore")


def test_source_comparison_follows_eligible_results_and_preserves_controls():
    from lucid2.search.sparrow_refine import explore_window
    from lucid2.search.sampler import proposal_key

    session = decoder(17, 9)
    plan = list(inventory(session))
    order = list(range(16, -1, -1))
    def compare(score, kl, tried=(), **extra):
        done = observations([trial(0, window(6, [6, 5], 0), .8, phase_reason="writer_explore"),
                             trial(1, window(9, [9, 8], 1), score, kl, **extra)])
        p, parent, reason = explore_window(session, plan, order, done, done, tried, .06)
        assert reason == "source_compare"
        original = done[parent].user_attrs["parameters"]
        assert p["source"] != original["source"]
        assert p["writers"] == [site for site in p["subset"] if site in original["writers"]]
        assert all(v == p[k] for k, v in original.items() if k not in ("source", "location", "span"))
        return parent, p

    parent, first = compare(1., .059)
    assert parent == 1
    assert compare(1., .06)[0] == 0
    assert compare(.7, .01)[0] == 0
    assert compare(.8, .01)[0] == 1
    assert compare(1., .01, writer_stats={"8.1": {"skipped": "unchanged"}})[0] == 0
    assert compare(1., .059, {proposal_key(first)})[1] != first


@pytest.mark.parametrize("failure", ["duplicate", "ineligible"])
def test_unusable_writer_probe_falls_through_within_attempt(monkeypatch, failure):
    from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit
    from lucid2.search import sparrow_refine

    monkeypatch.setattr(schedule, "locations", inventory)
    explore = sparrow_refine.explore_window
    rejected = []

    def force_failure(session, *args):
        probe = explore(session, *args)
        if probe and not rejected:
            apply = session.apply
            def fail_once(p):
                session.apply = apply
                assert p == probe[0]
                rejected.append(p)
                if failure == "duplicate":
                    return args[2][0].user_attrs["digest"]
                raise IneligibleFit("no active writers")
            session.apply = fail_once
        return probe

    monkeypatch.setattr(sparrow_refine, "explore_window", force_failure)
    rows = simulate(19, 12, 11, 16)
    assert rejected and all(p != rejected[0] for _, p, *_ in rows)
    assert len({digest for *_, digest in rows}) == 16
    assert any(reason == "writer_explore" for reason, *_ in rows)


def test_long_search_preserves_broad_coverage_and_local_tuning(monkeypatch):
    def sparse(session, **kw):
        session.sparrow_ff_sites = []
        session.sparrow_sites = tuple(i for i in range(19) if i % 4 != 1)
        yield from inventory(session)

    monkeypatch.setattr(schedule, "locations", sparse)
    rows = simulate(19, 5, 11, 80, distant=True)
    endpoints = {max(i for i, _ in p["writers"]) for _, p, *_ in rows}
    assert endpoints == {i for i in range(19) if i % 4 != 1}
    assert len({digest for *_, digest in rows}) == 80
    assert any(score == 1. for _, _, score, _ in rows)
    for part in (rows[:40], rows[40:]):
        assert {"coverage", "refining", "writer_explore", "source_compare"} <= {r[0] for r in part}


def test_flat_results_cover_both_token_modes_and_writer_families(monkeypatch):
    monkeypatch.setattr(schedule, "locations", inventory)
    rows = simulate(40, 30, 888, 100, flat=True)
    assert sum(reason == "boundary_feedback" for reason, *_ in rows) == 1
    probes = [p for reason, p, *_ in rows if reason == "writer_explore"]
    assert len({max(i for i, _ in p["writers"]) for p in probes}) >= 20
    for family in ("mixed", "feed_forward", "attention"):
        group = [p for p in probes if p.get("branches", "attention") == family]
        assert {bool(p.get("answer_boundary")) for p in group} == {False, True}
        assert len({p["span"] for p in group}) >= 2
    assert any(p["span"] > 4 for p in probes)


def test_rejected_source_is_not_retried_with_a_larger_enclosure():
    from lucid2.search.sparrow_refine import explore_window
    from lucid2.search.sampler import proposal_key

    session = decoder(15, 8)
    plan = list(inventory(session))
    order = list(range(8, 15)) + list(range(8))
    done = observations([trial(0, window(6, [6, 5], 0), .9, phase_reason="writer_explore"),
                         trial(1, window(4, [4, 3], 1), .6)])
    first, _, _ = explore_window(session, plan, order, done, done, set(), .06)
    done[-1].user_attrs["rejected"] = [first]
    second, parent, reason = explore_window(session, plan, order, done, done, {proposal_key(first)}, .06)
    assert reason == "source_compare" and parent == 0
    assert first["source"] == 8 and second["source"] == 9


@pytest.mark.parametrize("boundary", [True, False])
def test_tuning_reanchored_single_writer_preserves_fit(boundary):
    from lucid2.modifiers.shared_subspace_steering import sparrow
    from lucid2.search.sparrow_refine import explore_window
    from lucid2.search.sampler import proposals, sparrow_choices, token_family

    session = decoder(12, 6)
    plan = list(inventory(session))
    parent = next(p for p in plan if p["writers"] == [[7, 0], [6, 0]]
                  and bool(p.get("answer_boundary")) == boundary)
    retained = dict(parent, writers=[[6, 0]], subset=parent["writers"])
    retained.pop("clip_feedback", None)
    if boundary:
        retained["layer_axes"] = True
    sparrow.validate(session, retained)
    done = observations([trial(0, parent, .6, phase_reason="writer_explore"),
                         trial(1, retained, .9, phase_reason="writer_prune")])
    order = [6] + [i for i in range(12) if i != 6]
    q, anchor, reason = explore_window(session, plan, order, done, done, set(), .06)
    assert (q["source"], anchor, reason) == (6, 1, "source_compare")
    rows = observations([trial(2, q, 1., phase_reason=reason)])
    _, windows = sparrow_choices(plan, rows, .06)
    base = next(windows)
    sparrow.validate(session, base)
    assert base["passes"] == q["passes"]
    assert base.get("window_limit") == q.get("window_limit")
    assert token_family(q) != token_family(next(w for w in plan if w["location"] == q["location"]))
    sampled = next(proposals([base for base in plan if base["location"] == q["location"]],
                             rows, 11, max_kld=.06))
    sparrow.validate(session, sampled)
    assert token_family(sampled) == token_family(q)


def test_shared_probe_keeps_full_window_after_subset():
    full = window(8, [8, 7, 6], 0)
    retained = dict(full, writers=full["writers"][2:], subset=full["writers"])
    done = observations([trial(0, window(3, [3, 2], 1), .8),
                         trial(1, retained, .7, phase_reason="source_compare")])
    other = observations([trial(2, dict(full, fit="joint"), .9)])
    assert schedule.shared_window([full], done, other, .06, coverage=False) == (full, 2)


def test_sampler_neighbor_still_considers_enclosing_window():
    from lucid2.search.sampler import sparrow_choices

    full = window(8, [8, 7, 6], 0)
    retained = dict(full, writers=full["writers"][2:], subset=full["writers"])
    rows = observations([trial(0, retained, .9, phase_reason="source_compare")])
    neighbor, _ = sparrow_choices([full], rows, .06)
    assert neighbor == full


def test_same_source_and_retained_writers_identify_one_fit():
    from lucid2.modifiers.shared_subspace_steering import sparrow
    from lucid2.search.sampler import proposal_key

    session = decoder(12, 8)
    plan = list(inventory(session))
    direct = next(w for w in plan if w["source"] == 8 and w.get("branches") == "mixed"
                  and w.get("answer_boundary") and w["span"] == 2)
    larger = next(w for w in plan if w["source"] == 8 and w.get("branches") == "mixed"
                  and w.get("answer_boundary") and w["span"] == 4)
    subset = dict(larger, subset=larger["writers"], writers=direct["writers"])
    sparrow.validate(session, subset)
    assert proposal_key(subset) == proposal_key(direct)
    assert proposal_key(subset) != proposal_key(larger)
    assert proposal_key(subset) != proposal_key(dict(direct, gate=.15))


def test_matched_probes_recognize_equivalent_enclosures():
    from lucid2.search.sparrow_refine import flat_gain, gate_anchor, _slide

    direct = window(8, [8, 7], 0)
    larger = window(8, [8, 7, 6], 1)
    retained = dict(larger, subset=larger["writers"], writers=direct["writers"])
    stats = {"feedback_clipped": 4}
    rows = observations([trial(0, direct, .9, sparrow_stats=stats),
                         trial(1, dict(retained, slide=.75), .9, sparrow_stats=stats)])
    assert gate_anchor(dict(retained, gate=.15), rows, .06) == rows[0]
    assert flat_gain(rows[0], rows, .06)
    better = observations([trial(0, direct, .9), trial(1, dict(retained, slide=.75), .5)])
    assert list(_slide(better[0], better, .06))


def test_full_token_leader_reaches_full_token_neighbor():
    from lucid2.search.sparrow_refine import explore_window

    session = decoder(15, 7)
    plan = list(inventory(session))
    full = next(p for p in plan if p["source"] == 7 and p["span"] == 2
                and p.get("branches") == "mixed" and not p.get("answer_boundary"))
    rows = observations([trial(0, full, .96, phase_reason="writer_explore"),
                         trial(1, window(6, [6, 5], 1), .7, phase_reason="source_compare"),
                         trial(2, window(2, [2, 1], 2), .6)])
    q, parent, reason = explore_window(session, plan, list(range(15)), rows, rows, set(), .06)
    assert (reason, parent) == ("writer_neighbor", 0)
    assert q["writers"] == [[i + 1, j] for i, j in full["writers"]]
    assert q.get("answer_boundary") == full.get("answer_boundary")
    assert q["passes"] == full["passes"]


def test_kl_bracket_uses_same_fit_across_enclosures():
    low = window(8, [8, 7], 0)
    larger = window(8, [8, 7, 6], 1)
    high = dict(larger, writers=low["writers"], subset=larger["writers"], strength=2.)
    rows = observations([trial(0, low, .9, .03), trial(1, high, 1., .08)])
    step = schedule.bracket_step(rows, set(), .06)
    assert step is not None
    q, parent = step
    assert parent == 1 and low["strength"] < q["strength"] < high["strength"]
    assert dict(q, strength=high["strength"]) == high
    rows[0].user_attrs["rejected"] = [dict(low, strength=q["strength"])]
    assert schedule.bracket_step(rows, set(), .06) is None
    # A closer failed measurement on the direct window blocks interpolation.
    rows = observations([trial(0, low, .9, .03), trial(1, high, 1., .08),
                         trial(2, dict(low, strength=1.8), .8, .07)])
    assert schedule.bracket_step(rows, set(), .06) is None
    for change in (dict(gate=.15), dict(writers=larger["writers"]), dict(source=9)):
        rows = observations([trial(0, dict(low, **change), .9, .03), trial(1, high, 1., .08)])
        assert schedule.bracket_step(rows, set(), .06) is None


def test_tied_kl_recovery_respects_weaker_equivalent_window():
    low = window(8, [8, 7], 0)
    larger = window(8, [8, 7, 6], 1)
    high = dict(larger, writers=low["writers"], subset=larger["writers"], strength=2.)
    rows = observations([trial(0, low, 1., .03),
                         trial(1, high, 1., .061, kl_measurement=dict(prompt_se=.005))])
    assert schedule.tied_boundary(rows, set(), .06) is None


@pytest.mark.parametrize("peak,seed", [(11, 31), (17, 93)])
def test_feedback_search_from_overlapping_base_writers(monkeypatch, peak, seed):
    """An independently scored base edit points at a useful region, one layer late."""
    from lucid2.modifiers.shared_subspace_steering import sparrow
    from lucid2.search.sampler import proposal_key

    monkeypatch.setattr(schedule, "locations", inventory)
    session = decoder(peak + 5, peak)
    donor = dict(fit="regression", source=peak, writers=[[i, 1] for i in range(peak, peak - 6, -1)])
    budget = 48

    def apply(p):
        sparrow.validate(session, p)
        return proposal_key(p)

    session.apply = apply

    def run(resume):
        study = optuna.create_study(directions=["maximize", "minimize"])
        t = study.ask()
        for k, v in trial(0, donor, .94, phase="startup").user_attrs.items():
            t.set_user_attr(k, v)
        study.tell(t, [.94, .02])
        trace = []
        for i in range(budget):
            if not i or i == resume:
                propose = schedule.scheduler(session, None, seed, max_kld=.05, sparrow_trials=budget)
            t = study.ask()
            p = propose(t, probe_kl=lambda _: .03)
            score, kl = .25, .01
            if (p.get("answer_boundary") and p.get("clip_feedback") and p.get("branches") == "feed_forward"
                    and p["span"] == 6 and p["gate"] == .3 and p["reference_weight"] == 1.
                    and p["ridge"] == .01 and p.get("slide") == 1.):
                score, kl = .875, .015
                if p["strength"] == 2.:
                    score, kl = (.96875 if p["source"] == peak - 1 else .90625), .035
            t.set_user_attr("parameters", p)
            t.set_user_attr("matches", round(score * 32))
            t.set_user_attr("mean_kl", kl)
            study.tell(t, [score, kl])
            trace.append((t.user_attrs["phase_reason"], p["source"], p["strength"], score, t.user_attrs["digest"]))
        return trace

    trace = run(None)
    assert trace == run(12)
    assert len(set(r[-1] for r in trace)) == budget
    assert any(r[0] == "coverage" for r in trace[12:])
    assert any(r[0] == "writer_explore" for r in trace)
    assert any(r[3] == .96875 for r in trace), [r[:4] for r in trace]


def feedback_window(p):
    return dict({k: v for k, v in p.items() if k not in ("window_limit", "column_fraction")},
                clip_feedback=True, strength=1., reference_weight=1., ridge=.01)


@pytest.mark.parametrize("score", [0., .5])
def test_flat_boundary_search_compares_feedback_once(score):
    from lucid2.search.sampler import proposal_key
    from lucid2.search.sparrow_refine import boundary_probe

    plan = [window(i, [i, i-1], i) for i in (3, 7)]
    done = observations([trial(i, p, score) for i, p in enumerate(plan)])
    q, parent, reason = boundary_probe(plan, done, [], set(), .05)
    assert (q, parent, reason) == (feedback_window(plan[0]), 0, "boundary_feedback")
    assert boundary_probe(plan, done, [], {proposal_key(q)}, .05) is None
    for t in done:
        t.user_attrs["mean_kl"] = .05
    assert boundary_probe(plan, done, [], set(), .05) is None


def test_transfer_uses_best_compatible_deployed_donor():
    from lucid2.search.sparrow_refine import boundary_probe

    p = window(5, [5, 4], 0)
    other = observations([trial(3, dict(p, fit="joint", writers=[[8, 0]]), 1.),
                          trial(4, dict(p, fit="regression"), .9)])
    assert boundary_probe([p], [], other, set(), .05) == (feedback_window(p), 4, "boundary_transfer")


def test_unmasked_borrow_does_not_consume_sparse_comparison():
    from lucid2.search.sampler import sparrow_choices

    p = window(5, [5, 4], 0)
    q = feedback_window(p)
    other = observations([trial(3, dict(p, fit="regression"), .9)])
    rows = observations([trial(4, q, .8, window_source=3, phase_reason="boundary_transfer"),
                         trial(5, dict(q, strength=1.1), .7)])
    assert schedule.shared_window([p], rows, other, .06, coverage=False) == (p, 3)
    matched, _ = sparrow_choices([p], rows[:1], .06)
    assert matched == p


def test_mixed_mode_tuning_preserves_both_leaders():
    from lucid2.search.sampler import sparrow_choices

    p = window(5, [5, 4], 0)
    q = feedback_window(p)
    rows = observations([trial(0, p, .75), trial(1, q, .9)])
    _, windows = sparrow_choices([p], rows, .06)
    assert [next(windows), next(windows)] == [q, p]


def test_feedback_plateau_counts_only_deployed_writers():
    from lucid2.search.sparrow_refine import flat_gain

    q = feedback_window(window(5, [5, 4], 0))
    stats = {"5.0": dict(clipped=True), "5.1": dict(cap_adjusted=True),
             "4.0": dict(skipped="unchanged"), "4.1": dict(skipped="unchanged")}
    rows = observations([trial(i, dict(q, slide=x), .75, writer_stats=stats)
                         for i, x in enumerate((.75, 1.))])
    assert flat_gain(rows[-1], rows, .05)
    assert schedule.strength_step(rows, .05, sparrow=True) == (None, None)
    stats["5.1"]["cap_adjusted"] = False
    assert not flat_gain(rows[-1], rows, .05)


def test_zero_score_feedback_preserves_independent_discovery_and_resume(monkeypatch):
    monkeypatch.setattr(schedule, "locations", inventory)
    rows = simulate(20, 14, 11, 48, flat=True, baseline=0.)
    reasons = [r[0] for r in rows]
    assert reasons.count("boundary_feedback") == 1
    first = reasons.index("boundary_feedback")
    assert reasons.index("writer_explore") < first
    assert rows == simulate(20, 14, 11, 48, resume=first, flat=True, baseline=0.)
    assert len({r[-1] for r in rows}) == 48
    assert len({r[1]["source"] for r in rows}) == 20


@pytest.mark.parametrize("feedback", [False, True])
def test_plateau_requires_same_deployed_writers(feedback):
    from lucid2.search.sparrow_refine import flat_gain

    p = window(5, [5, 4], 0, slots=(0,))
    if feedback:
        p = feedback_window(p)
    stats = {"5.0": dict(cap_adjusted=True), "4.0": dict(skipped="unchanged")}
    rows = observations([trial(i, dict(p, strength=x), .75, writer_stats=stats,
                               sparrow_stats=dict(feedback_clipped=1))
                         for i, x in enumerate((1., 1.5))])
    assert flat_gain(rows[1], rows, .05)
    rows[1].user_attrs["writer_stats"] = {"5.0": dict(skipped="unchanged"), "4.0": dict(clipped=True)}
    assert not flat_gain(rows[1], rows, .05)


def test_rejected_transfer_falls_back_to_distinct_competitive_donor():
    from lucid2.search.sampler import proposal_key
    from lucid2.search.sparrow_refine import boundary_probe

    a, b = [window(i, [i, i-1], i) for i in (3, 7)]
    other = observations([trial(i, dict(w, fit="regression"), score)
                          for i, (w, score) in enumerate(((a, .95), (a, .9), (b, .85)))])
    tried = {proposal_key(feedback_window(a))}
    assert boundary_probe([a, b], [], other, tried, .05) == (feedback_window(b), 2, "boundary_transfer")
    done = observations([trial(3, feedback_window(a), .6)])
    assert boundary_probe([a, b], done, other, tried, .05) is None
    tried.add(proposal_key(feedback_window(b)))
    assert boundary_probe([a, b], [], other, tried, .05) is None


def test_rejected_transfer_preserves_stronger_local_and_catalog_ties():
    from lucid2.search.sampler import proposal_key
    from lucid2.search.sparrow_refine import boundary_probe

    a, b = [window(i, [i, i-1], i) for i in (3, 7)]
    other = observations([trial(0, dict(a, fit="joint", writers=a["writers"] + b["writers"]), .95),
                          trial(1, dict(b, fit="joint"), .8)])
    for plan in ([a, b], [b, a]):
        assert boundary_probe(plan, [], other, set(), .05)[0] == feedback_window(plan[0])
    local = observations([trial(2, a, .9)])
    tried = {proposal_key(feedback_window(a))}
    assert boundary_probe([a, b], local, other, tried, .05) is None


def test_overlap_tie_uses_representative_order_across_families():
    from lucid2.search.sparrow_refine import boundary_probe

    wide = window(5, [5, 4], 0)
    ff = dict(window(5, [5, 4], 1, slots=(1,)), branches="feed_forward")
    mixed = window(5, [5], 2)
    other = observations([trial(0, dict(fit="regression", writers=[[5, 1]]), .9)])
    for first, second in ((ff, mixed), (mixed, ff)):
        assert boundary_probe([wide, first, second], [], other, set(), .05)[0] == feedback_window(first)


@pytest.mark.parametrize("branch", ["attention", "feed_forward", "recurrent", "other"])
def test_retained_solve_matches_across_writer_catalogs(branch):
    from lucid2.modifiers.shared_subspace_steering import sparrow
    from lucid2.search.sampler import proposal_key, token_family
    from lucid2.search.sparrow_refine import gate_anchor, refine

    s = decoder(12, 8)
    s.sparrow_protocol = 8
    s.sparrow_recurrent = set(range(0, 12, 2))
    plan = [p for p in inventory(s) if not p.get("answer_boundary") and p["source"] == 8]
    direct = next(p for p in plan if p["span"] >= 4 and
                  p.get("attention_group", p.get("branches", "attention")) == branch)
    enclosing = next(p for p in plan if p["span"] == direct["span"] and
                     p.get("branches") == ("mixed" if "attention_group" not in direct else None)
                     and "attention_group" not in p)
    retained = dict(enclosing, writers=direct["writers"], subset=enclosing["writers"])
    for p in (direct, retained):
        sparrow.validate(s, p)
    assert retained != direct
    # Compare actual ordered ridge solves on fixed synthetic activations.
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(71)
    inputs = {sparrow.writer_key(i, j): (torch.randn(8, 3, generator=gen),
              torch.randn(8, 2, generator=gen), torch.ones(8, 1)) for i, j in direct["writers"]}
    shift = torch.randn(8, generator=gen)
    reference = torch.arange(8) < 4
    left, right = [sparrow.backfit(shift, reference, inputs.__getitem__, p) for p in (direct, retained)]
    torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert proposal_key(retained) == proposal_key(direct)
    assert token_family(retained) == token_family(direct)
    assert proposal_key(retained) != proposal_key(enclosing)
    assert proposal_key(retained) != proposal_key(dict(direct, writers=direct["writers"][::-1]))
    assert proposal_key(retained) != proposal_key(dict(direct, passes=1))
    assert token_family(retained) != token_family(dict(direct, passes=1))
    rows = observations([trial(0, direct, .8)])
    assert gate_anchor(dict(retained, gate=0.), rows, .05) == rows[0]
    failed = NS(user_attrs=dict(phase_reason="writer_prune", rejected=[dict(retained, passes=1)]))
    result = refine(rows, [*rows, failed], .05, session=s)
    assert result and result[2] == "writer_prune"
    assert result[0].get("attention_group") == direct.get("attention_group")


def test_attention_only_remainder_can_compare_alternating_writers():
    from lucid2.modifiers.shared_subspace_steering import sparrow
    from lucid2.search.sparrow_refine import _subsets

    s = decoder(12, 8)
    parent = next(p for p in inventory(s) if p["source"] == 8 and p["span"] == 4
                  and p.get("branches") == "mixed" and not p.get("answer_boundary"))
    writers = [w for w in parent["writers"] if not w[1]]
    retained = dict(parent, writers=writers, subset=parent["writers"])
    sparrow.validate(s, retained)
    moves = list(_subsets(trial(0, retained, .8), s))
    for p in moves:
        sparrow.validate(s, p)
        assert p["branches"] == "mixed" and p["subset"] == parent["writers"]
    assert writers[::2] in [p["writers"] for p in moves]
    assert writers[1::2] in [p["writers"] for p in moves]
    assert [p["writers"][0] for p in moves if len(p["writers"]) == 1] == writers
    assert not any(len(p["writers"]) == 1 for p in _subsets(trial(1, parent, .8), s))


@pytest.mark.parametrize("size", [2, 24])
def test_sampler_retries_keep_untested_full_window_after_subset(size):
    from lucid2.search.sampler import proposals, sparrow_choices

    plan = [window(i, [i, i-1, i-2], n) for n, i in enumerate(range(8, 8 + size))]
    full = plan[0]
    retained = dict(full, writers=full["writers"][2:], subset=full["writers"])
    rows = observations([trial(0, retained, .9)] + [trial(i, plan[i], .5) for i in range(1, size)])
    neighbor, windows = sparrow_choices(plan, rows, .05)
    assert neighbor is None
    sequence = list(windows)
    assert sequence[0] == retained
    assert full in sequence and plan[1] in sequence
    retries = list(proposals(plan, rows, 17, max_kld=.05))
    assert retries[0]["writers"] == retained["writers"]
    assert any(p["writers"] == full["writers"] for p in retries)
    assert len(retries) == 16


@pytest.mark.parametrize("slot", [0, 1])
def test_gate_comparison_tracks_retained_branches(slot):
    from lucid2.modifiers.shared_subspace_steering import sparrow
    from lucid2.search.sparrow_refine import gate_pair

    s = decoder(12, 8)
    plan = [p for p in inventory(s) if not p.get("answer_boundary") and p["source"] == 8]
    first = next(p for p in plan if p["span"] == 4 and p.get("branches") == "mixed")
    comparison = dict(first, subset=first["writers"], gate=0.,
                      writers=[w for w in first["writers"] if w[1] == slot])
    same = next(p for p in plan if p["span"] == 2 and all(j == slot for _, j in p["writers"]))
    mixed = next(p for p in plan if p["span"] == 2 and p.get("branches") == "mixed")
    other = next(p for p in plan if p["span"] == 4 and all(j != slot for _, j in p["writers"]))
    for p in (comparison, same, mixed, other):
        sparrow.validate(s, p)
    rows = observations([trial(0, comparison, .7, phase_reason="gate_pair"),
                         trial(1, same, .95), trial(2, mixed, .8), trial(3, other, .5)])
    assert gate_pair(rows, rows, .05, set()) == (dict(mixed, gate=0.), 2)


@pytest.mark.parametrize("boundary", [False, True])
@pytest.mark.parametrize("catalog", ["mixed", "recurrent"])
def test_source_comparison_rebinds_retained_writers_to_destination_catalog(boundary, catalog):
    from lucid2.modifiers.shared_subspace_steering import sparrow
    from lucid2.search.sampler import proposal_key
    from lucid2.search.sparrow_refine import explore_window

    s = decoder(10, 4)
    s.sparrow_protocol = 8
    s.sparrow_recurrent = {0, 1, 2, 3, 4, 6, 8}
    s.sparrow_ff_sites = [(5, 1)]
    plan = [p for p in inventory(s) if bool(p.get("answer_boundary")) == boundary]
    target = next(p for p in plan if p["source"] == 4 and p["writers"] == [[4, 0], [3, 0], [2, 0]])
    base = next(p for p in plan if p["source"] == 5 and p["span"] == 4
                and p.get("branches", p.get("attention_group")) == catalog)
    retained = dict(base, gate=.17, strength=1.8)
    if catalog == "mixed":
        retained.update(writers=target["writers"], subset=base["writers"])
    expected = dict(target, gate=.17, strength=1.8)
    for p in (retained, expected):
        sparrow.validate(s, p)
    rows = observations([trial(0, retained, .9, phase_reason="writer_explore"), trial(1, plan[0], 0.)])
    order = [4] + [i for i in s.g if i != 4]
    tried = {proposal_key(t.user_attrs["parameters"]) for t in rows}
    assert explore_window(s, plan, order, rows, rows, tried, .05) == (expected, 0, "source_compare")
    tried.add(proposal_key(expected))
    assert explore_window(s, plan, order, rows, rows, tried, .05)[0]["source"] != 4


@pytest.mark.parametrize("catalog", ["mixed_attention", "mixed_ff", "recurrent"])
@pytest.mark.parametrize("move", ["boundary_mixed", "boundary_source"])
def test_capped_comparisons_depend_on_retained_writers(catalog, move):
    from lucid2.modifiers.shared_subspace_steering import sparrow
    from lucid2.search.sparrow_refine import refine

    s = decoder(10, 4)
    s.sparrow_protocol = 8
    s.sparrow_recurrent = {0, 1, 2, 3, 4, 6, 8}
    plan = [p for p in inventory(s) if "window_limit" in p]
    mixed = next(p for p in plan if p["source"] == 5 and p["span"] == 4 and p.get("branches") == "mixed")
    slot = int(catalog == "mixed_ff")
    sites = [[i, slot] for i in (4, 3, 2)]
    direct = next(p for p in plan if p["source"] == 4 and p["writers"] == sites)
    if catalog == "recurrent":
        base = next(p for p in plan if p["source"] == 5 and p["writers"] == sites)
        assert base["attention_group"] == catalog
    else:
        base = dict(mixed, writers=sites, subset=mixed["writers"])
    parent = dict(base, strength=2., gate=.2, layer_axes=True)
    combined = dict(mixed, writers=mixed["writers"][2:], subset=mixed["writers"])
    expected = dict(combined if move == "boundary_mixed" else direct, strength=2., gate=.2, layer_axes=True)
    for p in (parent, expected):
        sparrow.validate(s, p)
    rows = observations([trial(0, parent, .9, sparrow_stats=dict(feedback_clipped=3))])
    if move == "boundary_source":
        rows[0].user_attrs["rejected"] = [dict(combined, strength=2., gate=.2, layer_axes=True)]
    assert refine(rows, rows, .05, session=s, plan=plan) == (expected, 0, move)


def test_capped_source_move_requires_matching_storage_policy():
    from lucid2.search.sparrow_refine import refine

    s = decoder(8, 4)
    plan = [p for p in inventory(s) if "window_limit" in p]
    orig = next(p for p in plan if p["writers"] == [[5, 0], [4, 0], [3, 0]])
    dest = next(p for p in plan if p["writers"] == orig["writers"][1:])
    p = dict(orig, subset=orig["writers"], writers=dest["writers"])
    rows = observations([trial(0, p, .9, sparrow_stats=dict(feedback_clipped=2))])
    incompatible = dict(dest, storage_policy="exact")
    assert refine(rows, rows, .05, session=s, plan=[incompatible])[2] == "window_limit"
    assert refine(rows, rows, .05, session=s, plan=[incompatible, dest]) == (dest, 0, "boundary_source")


@pytest.mark.parametrize("slot", [0, 1])
@pytest.mark.parametrize("pruned", [True, False])
def test_additive_pilot_preserves_distinct_deployed_branches(slot, pruned):
    from lucid2.search.composition import pilot_pool

    s = decoder(6, 3)
    plan = list(inventory(s))
    mixed = next(p for p in plan if p.get("branches") == "mixed" and p["span"] == 2 and p["source"] == 3)
    retained = [site for site in mixed["writers"] if site[1] == slot]
    direct = next(p for p in plan if p["writers"] == retained)
    sibling = dict(mixed, strength=1.25)
    stats = {}
    if pruned:
        sibling.update(writers=retained, subset=mixed["writers"])
    else:
        stats = {f"{i}.{j}": dict(skipped=True) for i, j in mixed["writers"] if j != slot}
    rows = [trial(0, direct, 1., .01), trial(1, sibling, 1., .02, writer_stats=stats),
            trial(2, mixed, 1., .03)]
    assert pilot_pool(rows, .05, 2) == [rows[0], rows[2]]
    assert pilot_pool(rows, .03, 2) == rows[:2]
    assert pilot_pool(rows, .05, 1) == rows[:1]


@pytest.mark.parametrize("pruned", [False, True])
def test_bracket_does_not_cross_failed_probe_in_another_enclosure(pruned):
    low = window(8, [8, 7], 0)
    larger = window(8, [8, 7, 6], 1)
    high = dict(larger, writers=low["writers"], subset=larger["writers"], strength=2.)
    rows = [trial(0, low, .9, .03), trial(1, high, 1., .08)]
    failed = trial(2, window(7, [7], 2), .2, .01, rejected_strength_parent=0,
                   strength_probes=[dict(strength=1.55, mean_kl=.06)])
    done = observations(rows if pruned else [*rows, failed])
    if pruned:
        failed.user_attrs.pop("parameters")
    assert schedule.bracket_step(done, set(), .06, attempts=[*rows, failed]) is None
    failed.user_attrs["strength_probes"][0]["strength"] = 2.5
    assert schedule.bracket_step(done, set(), .06, attempts=[*rows, failed]) is not None


def test_source_comparison_can_use_another_fit_at_blocked_sites():
    from lucid2.modifiers.shared_subspace_steering import sparrow
    from lucid2.search.sampler import proposal_key
    from lucid2.search.sparrow_refine import explore_window

    s = decoder(8, 5)
    plan = list(inventory(s))
    parent = next(p for p in plan if p["writers"] == [[6, 0], [5, 0]] and p.get("answer_boundary"))
    done = observations([trial(0, parent, .9, phase_reason="writer_explore"),
                         trial(1, dict(parent, gate=.2), .8)])
    order = list(range(8))
    first, leader, reason = explore_window(s, plan, order, done, done, set(), .05)
    assert (first["source"], leader, reason) == (7, 0, "source_compare")
    tried = {proposal_key(first)}
    done[1].user_attrs["rejected"] = [first]
    second, leader, reason = explore_window(s, plan, order, done, done, tried, .05)
    assert (second, leader, reason) == (dict(first, gate=.2), 1, "source_compare")
    sparrow.validate(s, second)
    # A scored destination still counts as covered for the entire writer set.
    done.extend(observations([trial(2, second, .7)]))
    assert explore_window(s, plan, order, done, done, tried, .05)[2] in ("writer_explore", "writer_neighbor")


@pytest.mark.parametrize("score", [0., .9])
def test_rejected_local_feedback_can_use_overlapping_family(score):
    from lucid2.search.sampler import proposal_key
    from lucid2.search.sparrow_refine import boundary_probe

    a = window(5, [5, 4], 0)
    b = window(5, [5, 4], 1, slots=(0,))
    b.pop("branches")
    failed = feedback_window(a)
    done = observations([trial(0, a, score, rejected=[failed])])
    tried = {proposal_key(failed)}
    assert boundary_probe([a, b], done, [], tried, .05) == (feedback_window(b), 0, "boundary_feedback")
    done.extend(observations([trial(1, failed, 0.)]))
    assert boundary_probe([a, b], done, [], tried, .05) is None


@pytest.mark.parametrize("seed,protected", [(11, False), (91, True)])
def test_mixed_retry_history_survives_scheduler_rebuild(monkeypatch, tmp_path, seed, protected):
    """Exercise overlapping writer sets, memory, KL retries and collisions together."""
    from random import Random

    from lucid2.modifiers.shared_subspace_steering import sparrow
    from lucid2.search.sampler import proposal_key
    from lucid2.search.study import _open_study

    monkeypatch.setattr(schedule, "locations", inventory)

    def run(directory, resume):
        directory.mkdir()
        rng = Random(seed)
        s = decoder(8, 4)
        s.memory = {1: 1}
        s.readout_sites = {1: 1} if protected else {}
        s.sparrow_sites = (0, 1, 3, 4, 6, 7)
        s.sparrow_ff_sites = [(i, j) for i in reversed(range(7)) for j in (1, 2) if (i+j) % 3]
        study = _open_study(directory, directions=["maximize", "minimize"])
        seen = set()
        trace = []

        def apply(p):
            sparrow.validate(s, p)
            return None if rng.random() < .2 else proposal_key(p)

        s.apply = apply
        for i in range(24):
            if i == resume:
                study = _open_study(directory)
            if i in (0, resume):
                propose = schedule.scheduler(s, None, seed, max_kld=.05, sparrow_trials=24)
            t = study.ask()
            t.set_user_attr("sparrow_attempt", True)
            measured = {}

            def probe(digest):
                assert digest not in measured
                measured[digest] = rng.choice([.01, .05, .09])
                return measured[digest]

            p = propose(t, probe_kl=probe)
            key = proposal_key(p)
            assert key not in seen and key == t.user_attrs["digest"]
            seen.add(key)
            reason = t.user_attrs["phase_reason"]
            assert ("parent" in p) == (reason in ("memory", "memory_gain"))
            score = rng.choice([0., .5, .875, 1.])
            kl = measured.get(key, rng.choice([.01, .04, .05]))
            for k, v in dict(parameters=p, matches=int(score * 32), mean_kl=kl).items():
                t.set_user_attr(k, v)
            study.tell(t, [score, kl])
            trace.append(t.user_attrs)
        assert any("rejected" in attrs for attrs in trace)
        assert any("parent" in attrs["parameters"] for attrs in trace)
        assert any(len(attrs.get(k, ())) > 1 for attrs in trace
                   for k in ("readout_probes", "strength_probes", "gate_probes"))
        return trace

    assert run(tmp_path / "single", None) == run(tmp_path / "split", 12)
