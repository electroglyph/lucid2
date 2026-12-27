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
              sparrow_sites=tuple(range(depth)), sparrow_ff_sites=[(i, 1) for i in range(depth)],
              local=NS(tokenizer=NS(_lucid2_answer_prefix="answer")),
              injection=None, modes={}, sparrow_stats={}, writer_stats={},
              sparrow_refinement=schedule.SPARROW_REFINEMENT, restore=lambda: None)


def inventory(session, **kw):
    from lucid2.modifiers.shared_subspace_steering import sparrow

    for i, p in enumerate(sparrow.locations(session)):
        yield dict(p, location=i)


def simulate(depth, peak, seed, budget, resume=None, distant=False, flat=False):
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
        score = 1. if distant and max(sites) == depth - 1 else .5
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
    probes = [p for reason, p, *_ in rows if reason == "writer_explore"]
    assert len({max(i for i, _ in p["writers"]) for p in probes}) >= 20
    for family in ("mixed", "feed_forward", "attention"):
        group = [p for p in probes if p.get("branches", "attention") == family]
        assert {bool(p.get("answer_boundary")) for p in group} == {False, True}
        assert len({p["span"] for p in group}) >= 2
    assert any(p["span"] > 4 for p in probes)
