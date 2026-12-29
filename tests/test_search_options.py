# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual conditional search spaces and journal-driven retries."""

from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("optuna")
from lucid2.search import schedule, sampler
from lucid2.search.balance import Observation
from lucid2.modifiers.shared_subspace_steering.ptq import search_projections
from lucid2.modifiers.shared_subspace_steering.targets import GradientUnavailable


def fixture(**kwargs):
    return NS(
        **dict(
            dict(
                windows=[(0, [0, 1])],
                eligible=set(),
                memory=None,
                apply=lambda p: repr(p),
                restore=lambda: None,
            ),
            **kwargs,
        )
    )


def record(n, p, **attrs):
    return NS(
        number=n,
        value=0.5,
        state=NS(name="COMPLETE"),
        values=[0.5, 0.01],
        user_attrs=dict(parameters=p, mean_kl=0.01, digest=repr(p), **attrs),
    )


def ask(session, rows, startup=0, *, legacy=False):
    attrs = {}
    trial = NS(
        number=len(rows),
        set_user_attr=attrs.__setitem__,
        study=NS(get_trials=lambda *, deepcopy: rows),
    )
    proposal = schedule.scheduler(session, startup, 123, max_kld=0.1, legacy=legacy)(trial)
    return proposal, attrs


def test_every_conditional_option_is_reachable():
    session = fixture(
        eligible={(0, 0)},
        convolutions={(0, 0)},
        injection={},
        joint={(i, j) for i in range(2) for j in range(3)},
        modes={"other": {}},
        trace=[1, 2],
        visits={0: 1},
    )
    plan = list(schedule.locations(session, legacy=True))
    assert {p["fit"] for p in plan} == {
        "regression",
        "joint",
        "suppression",
        "redirection",
        "convolution",
    }
    assert {p["branches"] for p in plan if p["fit"] == "joint"} == {
        "all",
        "attention",
        "feed_forward",
        "shared",
        "routed",
    }

    def check(plan, categories, continuous, **options):
        draws = [
            p
            for seed in range(0, 128, 16)
            for p in sampler.proposals(plan, [], seed, **options)
        ]
        for name, expected in categories.items():
            assert {p[name] for p in draws if name in p} == set(expected), name
        for name, (low, high) in continuous.items():
            values = [p[name] for p in draws if name in p]
            assert low <= min(values) < max(values) <= high, name

    def fit(kind):
        return [p for p in plan if p["fit"] == kind]

    common = dict(rank=[1, 2, 4, 8], preservation=["balanced", "adaptive", "projected"])
    bounds = dict(decay=(0, 1), edge=(0, 1), ridge=(0.001, 100), strength=(0.5, 12))
    check(
        fit("regression"),
        dict(
            **common,
            geometry=["centroid", "translation", "covariance", "excess", "quantile"],
            normalize=[False, True],
            independent=[False, True],
        ),
        dict(bounds, local_fraction=(0, 1)),
        measured=True,
    )
    check(
        [dict(fit("regression")[0], rank=8)],
        dict(
            **common,
            geometry=["centroid", "translation", "covariance", "excess", "quantile"],
            guard=[True, False],
            input_fit=["gate", "scaled_gate", "displacement", "scaled_displacement"],
        ),
        bounds,
        parallel=True,
        guarded=True,
    )
    check(
        fit("regression"),
        dict(independent=[True, False], normalize=[False, True]),
        bounds,
        projections=("stochastic",),
        measured=True,
    )
    check(fit("suppression"), {}, dict(preserve=(0.001, 100)))
    check(
        fit("redirection"),
        dict(
            orientation=["contrast", "projection", "unsigned"],
            ranking=["power", "efficiency"],
        ),
        dict(gamma=(0.1, 4), fraction=(0, 1), preserve=(0.001, 100)),
    )
    check(fit("convolution"), {}, dict(strength=(0.1, 4)))
    check(
        fit("joint"),
        dict(
            weighted=[True, False],
            modes=[True, False],
            rank=[1, 2],
            basis=["local", "shared", "depth", "agreement"],
        ),
        dict(
            protection=(0, 1),
            start=(0, 1),
            width=(0, 1),
            strength=(0.1, 2),
            attenuation=(0, 1),
        ),
    )
    assert list(sampler.proposals([], [], 1)) == []
    assert len(list(sampler.stream_windows(fit("joint"), [], 1))) == 16


def test_all_projection_choices_reach_the_sampler():
    for n, attention in [(2, False), (4, False), (4, True)]:
        methods = search_projections(n, attention=attention)
        assert ("attention_redirect" in methods) == attention
        plan = list(schedule.locations(fixture()))
        seen = set()
        for seed in range(0, 512, 16):
            seen.update(
                p["projection"]
                for p in sampler.proposals(plan, [], seed, projections=methods)
            )
            if seen == set(methods):
                break
        assert seen == set(methods)


def test_memory_retry_and_exhaustion():
    session = fixture(memory={0: 1})
    base = next(schedule.locations(session))
    rows = [record(0, base)]
    first, _ = ask(session, rows)
    assert first["parent"] == 0
    rows[0].user_attrs["rejected"] = [first, base]
    second = schedule.memory_candidate(rows + [record(1, dict(base, fit="joint"))])
    assert second["parent"] == 0 and second != first
    rows[0].user_attrs["rejected"] = [
        dict(base, parent=0, read=r, write=w, balance=b)
        for r, w in [(1, 0), (0, 1), (1, 1), (0.5, 0.5)]
        for b in [0, 1]
    ]
    assert schedule.memory_candidate(rows) is None
    assert "parent" not in ask(session, rows)[0]
    assert (
        schedule.strength_candidate([Observation(1, dict(parameters=first), 0.7, 0.3)])
        is None
    )


def test_stream_probe_skips_rejected_second_scale():
    session = fixture(
        injection={0: True},
        guards={},
        g={0: torch.eye(2)[None]},
        b={0: torch.zeros(1, 2, 2)},
    )
    base = next(schedule.locations(session))
    row = record(0, base, phase="startup")
    probe, _ = ask(session, [row])
    assert probe == dict(base, strength=2.0)
    row.user_attrs["rejected"] = [probe]
    assert schedule.stream_probe(schedule.observations([row]), [base], 0.1) is None
    row.user_attrs["writer_stats"] = {"0.0": dict(clipped=False)}
    assert not schedule.saturated_fit(dict(base, writers=[[0, 0]]), [row])


def test_adaptive_startup_covers_unseen_joint_groups():
    session = fixture(injection={}, joint={(0, 0), (0, 1), (0, 2)}, modes={})
    plan = list(schedule.locations(session))
    rows = [record(i, p, cursor=i + 1) for i, p in enumerate(plan[:3])]
    proposal, attrs = ask(session, rows, startup=None)
    assert proposal == plan[3]
    assert attrs["phase_reason"] == "coverage"


def test_gradient_restart_exhausts_and_restores(monkeypatch):
    restored = []

    def unavailable(p):
        raise GradientUnavailable("unsupported")

    session = fixture(
        eligible={(0, 0)}, apply=unavailable, restore=lambda: restored.append(1)
    )
    plan = list(schedule.locations(session, legacy=True))
    calls = []

    def draws(active, *args, **kwargs):
        calls.append({p["fit"] for p in active})
        yield plan[-1]

    monkeypatch.setattr(sampler, "proposals", draws)
    p, attrs = ask(session, [record(i, v) for i, v in enumerate(plan[:-1])], legacy=True)
    assert (
        p is None and restored == [1] and attrs["redirect_unavailable"] == "unsupported"
    )
    assert len(calls) == 2 and "redirection" not in calls[-1]
    with pytest.raises(GradientUnavailable):
        ask(session, [], startup=1, legacy=True)


def test_rejected_packed_tune_falls_back_to_optimizer():
    session = fixture(
        projections=("stochastic", "nearest"), projection_stats={"0": "nearest"}
    )
    base = next(schedule.locations(session))
    first, details = ask(session, [])
    assert details["packed_action"] == "optimizer"
    row = record(0, base, packed_action="optimizer")
    attempts = []

    def apply(p):
        attempts.append(p)
        return repr(base) if len(attempts) == 1 else "fresh"

    session.apply = apply
    chosen, attrs = ask(session, [row])
    assert chosen == attempts[-1] and attrs["rejected_packed_action"] == "tune"
    assert attrs["encoded_projections"] == session.projection_stats
    assert attrs["packed_action"] == "optimizer"


def test_memory_without_regression_parent_returns_to_gp():
    session = fixture(memory={0: 1}, eligible={(0, 0)})
    base = list(schedule.locations(session))[1]
    assert base["fit"] == "suppression"
    chosen, _ = ask(session, [record(0, base)])
    assert chosen["fit"] != "suppression" and "parent" not in chosen


def test_retries_share_a_single_budget_in_fit_priority_order():
    session = fixture(eligible={(0, 0)}, convolutions={(0, 0)})
    plan = list(schedule.locations(session))
    single = list(sampler.proposals(plan[:1], [], 5))
    mixed = list(sampler.proposals(plan, [], 5))
    assert len(single) == len(mixed)
    assert [p["fit"] for p in mixed] == [
        plan[i % len(plan)]["fit"] for i in range(len(single))
    ]
    assert mixed[:: len(plan)] == single[: len(mixed[:: len(plan)])]


def test_manual_startup_enables_same_stream_refinement_as_adaptive():
    session = fixture(
        injection={0: True},
        guards={},
        g={0: torch.eye(2)[None]},
        b={0: torch.zeros(1, 2, 2)},
    )
    for startup in (None, 1):
        base, attrs = ask(session, [], startup=startup)
        row = record(0, base)
        row.user_attrs.update(attrs)
        probe, info = ask(session, [row], startup=startup)
        assert probe == dict(base, strength=2.0)
        assert attrs["phase"] == "startup" and info["phase"] == "refinement"


def test_rejected_window_counts_even_when_another_fit_succeeds():
    session = fixture(
        windows=[(0, [0]), (0, [1])], injection={}, joint={(0, 0), (1, 0)}, modes={}
    )
    plan = list(schedule.locations(session))
    regression = next(p for p in plan if p["fit"] == "regression")
    joint = [p for p in plan if p["fit"] == "joint"]

    def first_joint(rejected):
        rows = [record(0, regression, rejected=rejected)]
        return next(p for p in sampler.proposals(plan, rows, 7) if p["fit"] == "joint")

    first = first_joint([])
    assert first["location"] == joint[0]["location"]
    assert first_joint([first])["location"] != first["location"]


def test_joint_single_span_can_use_both_calibrated_axes():
    from lucid2.modifiers.shared_subspace_steering.joint import basis

    # The anchor span already covers every writer. An extra calibrated
    # direction still supplies a second independent axis at this site.
    session = fixture(
        windows=[(0, [0])], injection={}, joint={(0, 0), (0, 1)}, modes={"second": {}}
    )
    g = torch.zeros(3, 3)
    b = torch.eye(3)[0].expand_as(g)
    axes, _ = basis(g, b, [(g[0], torch.eye(3)[1])], 0.0)
    assert axes.size(1) == 2
    plan = [p for p in schedule.locations(session) if p["fit"] == "joint"]
    draws = list(sampler.proposals(plan, [], 123))
    assert any(p["modes"] and p["rank"] == 2 for p in draws)


@pytest.mark.parametrize("fit", ["joint","oblique"])
def test_packed_joint_sampling_excludes_regression_only_methods(fit):
    from lucid2.modifiers.shared_subspace_steering.ptq import projection_methods
    from lucid2.search import packed

    methods = search_projections(6, attention=True)
    session = fixture(
        joint={(0, 0), (0, 1)}, injection={}, modes={}, projections=methods, oblique=True
    )
    plan = [p for p in schedule.locations(session) if p["fit"] == fit]
    rows = [
        Observation(
            0, record(0, plan[0], packed_action="optimizer").user_attrs, 0.5, 0.1
        )
    ]
    proposal, details = packed.candidate(rows, methods, 0.1)
    assert details["packed_action"] == "tune"
    assert proposal["fit"] == fit and "companion" not in proposal
    seen = set()
    for seed in range(0, 512, 16):
        seen.update(
            p["projection"]
            for p in sampler.proposals(plan, rows, seed, projections=methods)
        )
        if seen == set(projection_methods(6)):
            break
    assert seen == set(projection_methods(6))


@pytest.mark.parametrize("fit", ["joint", "oblique", "convolution", "principal"])
def test_kl_recovery_uses_the_selected_fit_strength_range(fit):
    from lucid2.search.balance import observations

    p = dict(fit=fit, strength=0.25, writers=[[0, 0]], source=0)
    miss = record(1, p)
    miss.user_attrs["mean_kl"] = 0.11
    miss.values = [0.95, 0.11]
    proposal, parent = schedule.strength_step(observations([miss]), 0.1)
    assert parent == 1
    assert 0.1 <= proposal["strength"] < p["strength"]
    assert proposal == dict(p, strength=proposal["strength"])

    leader = record(0, dict(fit="regression", strength=1.0))
    leader.user_attrs["mean_kl"] = 0.07
    leader.values = [0.85, 0.07]
    child = record(2, dict(fit="regression", strength=0.75), strength_parent=0)
    child.user_attrs["mean_kl"] = 0.05
    child.values = [0.60, 0.05]
    proposal, parent = schedule.strength_step(observations([leader, miss, child]), 0.1)
    assert parent == 1
    assert 0.1 <= proposal["strength"] < p["strength"]
    assert proposal == dict(p, strength=proposal["strength"])


def test_tied_near_limit_edit_gets_one_recovery():
    from lucid2.search.balance import observations

    top = record(0, dict(fit="joint", strength=1.5))
    top.values = [0.5, 0.03566]
    top.user_attrs["mean_kl"] = top.values[1]
    miss = record(
        1, dict(fit="regression", strength=2.507), kl_measurement={"prompt_se": 0.026}
    )
    miss.values = [0.5, 0.10135]
    miss.user_attrs["mean_kl"] = miss.values[1]
    rows = observations([top, miss])
    step, parent = schedule.strength_step(rows, 0.1)
    assert parent == 1 and 0.5 <= step["strength"] < 2.507
    top.user_attrs["rejected_strength_parent"] = 1
    assert schedule.strength_step(rows, 0.1) == (None, None)
    top.user_attrs.pop("rejected_strength_parent")
    miss.user_attrs["kl_measurement"]["prompt_se"] = 0.0001
    assert schedule.strength_step(rows, 0.1) == (None, None)


def test_joint_basis_redirects_only_when_dominated():
    rows = [
        Observation(i, dict(parameters=dict(basis=b), mean_kl=0.02), score, 0.2)
        for i, (b, score) in enumerate(
            [("agreement", 0.125)] * 7 + [("local", 0.5)] * 3
        )
    ]
    assert sampler.preferred_basis("agreement", rows, 0.1) == "local"
    assert sampler.preferred_basis("depth", rows, 0.1) == "depth"
    assert sampler.preferred_basis("agreement", rows[:7], 0.1) == "agreement"


def test_joint_basis_reacts_to_repeated_misses_since_leader():
    rows = [
        Observation(i, dict(parameters=dict(basis=b), mean_kl=0.02), score, 0.2)
        for i, (b, score) in enumerate(
            [("local", 0.25)] * 8 + [("local", 0.5)] + [("agreement", 0.125)] * 3
        )
    ]
    assert sampler.preferred_basis("agreement", rows, 0.1) == "local"


def test_parallel_refinement_interrupts_joint_grid_and_resumes_deterministically():
    session = fixture(
        windows=[(2, [2]), (3, [2, 3]), (4, [4])],
        injection={2: True},
        guards={},
        modes={},
        trace=[1, 2],
        joint={(i, j) for i in (2, 3, 4) for j in (0, 1)},
        g={i: torch.eye(2)[None] for i in (2, 3, 4)},
        b={i: torch.zeros(1, 2, 2) for i in (2, 3, 4)},
    )
    plan = list(schedule.locations(session))
    rows = [record(i, p, cursor=i + 1, phase="startup") for i, p in enumerate(plan[:4])]
    for r in rows:
        r.values = [0, 0.046]
        r.user_attrs["mean_kl"] = 0.046
    probe, attrs = ask(session, rows, startup=None)
    assert attrs["phase"] == "refinement" and attrs["cursor"] == 4
    assert 1 < probe["strength"] < 2
    assert dict(probe, strength=1.0) == plan[2]
    assert ask(session, list(rows), startup=None) == (probe, attrs)
    assert ask(session, rows, startup=6)[0] == plan[4]


def test_bracket_uses_matching_measured_strengths_and_avoids_retries():
    def trial(n, strength, score, kl, source=7):
        p = dict(
            fit="regression", writers=[[6, 0], [7, 0]], source=source, strength=strength
        )
        return Observation(n, dict(parameters=p, mean_kl=kl), score, kl / (kl + 0.05))

    low = trial(0, 1, 0.125, 0.03)
    high = trial(1, 4, 0.75, 0.25)
    unrelated = trial(2, 3.9, 0, 0.01, source=8)
    rows = [low, high, unrelated]
    p, parent = schedule.strength_step(rows, 0.1)
    assert parent == 1 and 1 < p["strength"] < 3.9
    closer = trial(3, 2.5, 0.25, 0.08)
    next_p, parent = schedule.strength_step(rows + [closer], 0.1)
    assert parent == 1 and 2.5 < next_p["strength"] < 4
    assert next_p["strength"] > p["strength"]
    closer.user_attrs["rejected_strength_parent"] = 1
    assert schedule.strength_step(rows + [closer], 0.1)[1] != 1


def test_joint_basis_with_repeated_infeasible_hits_yields_to_viable_basis():
    def row(i, name, kl, score):
        attrs = dict(parameters=dict(basis=name), mean_kl=kl)
        return Observation(i, attrs, score, kl / (0.1 + kl))

    rows = [row(i, "depth", 0.12, 1.0) for i in range(3)]
    rows.append(row(3, "local", 0.02, 0.125))
    assert sampler.preferred_basis("depth", rows, 0.1) == "local"
    assert sampler.preferred_basis("depth", rows, 0.2) == "depth"


def test_stream_step_learns_from_measured_kl_at_the_same_span():
    base = dict(
        fit="regression",
        writers=[[2, 0], [3, 0]],
        source=3,
        rank=2,
        strength=1.0,
        location=0,
    )

    def trial(i, p, hits, kl):
        attrs = dict(parameters=p, mean_kl=kl, phase="refinement" if i else "startup")
        return Observation(i, attrs, hits / 8, 0.5)

    first = trial(0, base, 0, 0.05)
    step = schedule.stream_probe([first], [base], 0.1)

    def follow(kl, hits=2):
        rows = [first, trial(1, step, hits, kl)]
        return schedule.stream_probe(rows, [base], 0.1)

    assert step["strength"] < follow(0.09)["strength"] < follow(0.065)["strength"]
    assert follow(0.09, hits=0) is None
    assert follow(0.12) is None


def test_joint_branch_does_not_get_credit_for_over_limit_hits():
    choices = [
        dict(fit="joint", writers=[[1, j]], source=1, branches=name, location=j)
        for j, name in enumerate(("attention", "feed_forward"))
    ]
    history = [
        Observation(j, dict(parameters=p, mean_kl=kl), score, 0.5)
        for j, (p, kl, score) in enumerate(zip(choices, [0.3, 0.01], [1, 0.25]))
    ]
    assert next(sampler.stream_windows(choices, history, 0, limit=0.1)) == choices[1]
    assert next(sampler.stream_windows(choices, history, 0, limit=0.4)) == choices[0]


def test_auto_coverage_reaches_entire_plan_after_refinement_and_resume(monkeypatch):
    from copy import deepcopy

    session = fixture(
        windows=[(i, [i, i + 1]) for i in range(4)],
        joint={(i, j) for i in range(5) for j in (0, 1)},
        trace=[1, 2],
        modes={},
        injection={},
    )
    plan = sorted(schedule.locations(session), key=lambda p: p["location"])

    # Even an optimizer that never runs out of unique suggestions must
    # eventually yield to every remaining planned deployment.
    def fresh(active, history, *args, **kwargs):
        yield dict(active[0], strength=1.0 + len(history) / 1000)

    monkeypatch.setattr(sampler, "proposals", fresh)
    rows = []
    for _ in range(len(plan) * 10):
        p, attrs = ask(session, rows, startup=None)
        if len(rows) == 9:
            rows = deepcopy(rows)
            assert ask(session, rows, startup=None) == (p, attrs)
        t = record(len(rows), p)
        t.user_attrs.update(attrs)
        t.values = [0.0, 0.2]
        t.user_attrs["mean_kl"] = 0.2
        rows.append(t)
        if attrs["cursor"] == len(plan):
            break
    assert all(any(t.user_attrs["parameters"] == p for t in rows) for p in plan)
    assert any(t.user_attrs["phase"] == "refinement" for t in rows[:6])
    assert all(t.user_attrs["phase"] == "refinement" for t in rows[-3:])
    manual = []
    for p in plan:
        actual, attrs = ask(session, manual, startup=len(plan))
        assert actual == p
        t = record(len(manual), p)
        t.user_attrs.update(attrs)
        manual.append(t)


def test_stronger_multiwriter_miss_can_recover_before_refining_weak_leader():
    def row(n, strength, score, kl):
        p = dict(
            fit="regression",
            writers=[[n, 0], [n + 1, 0]],
            source=n + 1,
            strength=strength,
        )
        return Observation(n, dict(parameters=p, mean_kl=kl), score, kl / (0.04 + kl))

    safe = row(0, 1.0, 0.25, 0.002)
    miss = row(1, 6.58, 0.5, 0.232)
    p, parent = schedule.strength_step([safe, miss], 0.1)
    assert parent == 1
    assert 1 < p["strength"] < 6.58
    assert dict(p, strength=6.58) == miss.user_attrs["parameters"]
    assert schedule.strength_step([safe, row(1, 6.58, 0.125, 0.232)], 0.1)[1] == 0


def test_protected_memory_is_reachable_and_recovers_from_excess_kl():
    session = fixture(memory={0: object()}, readout_sites={0: 0})
    base = next(schedule.locations(session))
    parent = record(0, base)
    first, _ = ask(session, [parent])
    assert first["protect_read"] and first["read"] > 1 and 0 < first["write"] < 1
    assert first["parent"] == 0

    def propose(kls):
        measured = iter(kls)
        attrs = {}
        trial = NS(
            number=1,
            set_user_attr=attrs.__setitem__,
            study=NS(get_trials=lambda *, deepcopy: [parent]),
        )
        proposal = schedule.scheduler(session, 0, 123, max_kld=0.1)
        p = proposal(trial, probe_kl=lambda digest: next(measured))
        return p, attrs

    assert propose([0.05])[0] == first
    reduced, attrs = propose([0.45, 0.22, 0.08])
    assert attrs["digest"] == repr(reduced)
    assert attrs["proposal_attempts"] == 3
    assert reduced["protect_read"] and 0 < reduced["read"] < first["read"]
    assert reduced["write"] / first["write"] == pytest.approx(
        reduced["read"] / first["read"]
    )
    assert [m["mean_kl"] for m in attrs["readout_probes"]] == [0.45, 0.22, 0.08]
    assert propose([0.45, 0.22, 0.08])[0] == reduced
    assert propose([0.10, 0.09])[0]["read"] > reduced["read"]
    # Measured on a routed model. A smaller readout can briefly increase KL.
    crossed, bounced = propose([0.456, 0.239, 0.253, 0.08])
    assert 0 < crossed["read"] < reduced["read"]
    assert len(bounced["readout_probes"]) == 4
    done = record(1, reduced, readout_probes=attrs["readout_probes"])
    assert schedule.memory_candidate([parent, done], protect_read=True) != first
    parent.user_attrs["mean_kl"] = 0.12
    assert not propose([])[0].get("protect_read")
    session.readout_sites = {}
    assert "protect_read" not in ask(session, [record(0, base)])[0]


def test_protected_memory_stops_duplicating_rounded_edits():
    session = fixture(memory={0: object()}, readout_sites={0: 0})
    parent = record(0, next(schedule.locations(session)))
    first, _ = ask(session, [parent])
    session.apply = lambda p: "same" if p.get("protect_read") else repr(p)
    attrs = {}
    trial = NS(
        number=1,
        set_user_attr=attrs.__setitem__,
        study=NS(get_trials=lambda *, deepcopy: [parent]),
    )
    propose = schedule.scheduler(session, 0, 123, max_kld=0.1)
    readings = iter([0.4])
    next_edit = propose(trial, probe_kl=lambda digest: next(readings))
    assert "parent" not in next_edit
    assert first in attrs["rejected"] and attrs["duplicates"] == 1
    assert attrs["digest"] == repr(next_edit)
    # A constant rounded edit should not require an attempt per FP32 exponent.
    assert attrs["proposal_attempts"] < 32


def test_readout_equal_digest_preserves_the_next_adjacent_gain():
    session = fixture(memory={0: object()}, readout_sites={0: 0})
    parent = record(0, next(schedule.locations(session)))
    parent.user_attrs["mean_kl"] = 0.0
    attrs = {}

    def apply(p):
        if not p.get("protect_read"):
            return "fallback"
        if p["read"] > 0.6:
            return "same"
        return "viable" if p["read"] > 0.45 else ""

    session.apply = apply
    trial = NS(
        number=1,
        set_user_attr=attrs.__setitem__,
        study=NS(get_trials=lambda **kw: [parent]),
    )
    readings = iter([0.4, 0.04])
    proposal = schedule.scheduler(session, 0, 123, max_kld=0.1)
    p = proposal(trial, probe_kl=lambda digest: next(readings))
    assert attrs["digest"] == "viable" and p["read"] == pytest.approx(2.15 / 4)


def test_protected_memory_preserves_all_existing_directions_and_exhausts():
    base = next(schedule.locations(fixture()))
    rows = [record(0, base)]
    for i in range(1, 13):
        p = schedule.memory_candidate(rows, protect_read=True)
        assert p and p not in [t.user_attrs["parameters"] for t in rows]
        rows.append(record(i, p))
    assert schedule.memory_candidate(rows, protect_read=True) is None
    for balance in (0.0, 1.0):
        ps = [r.user_attrs["parameters"] for r in rows[1:]]
        selected = [p for p in ps if p["balance"] == balance]
        assert {
            (p["read"], p["write"]) for p in selected if not p.get("protect_read")
        } == {(1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.5)}
        assert {p["write"] > 0 for p in selected if p.get("protect_read")} == {
            True,
            False,
        }


@pytest.mark.parametrize("fit", ["joint", "oblique"])
def test_projection_parent_gets_protected_gain_search(fit):
    session = fixture(
        memory={0: object()},
        readout_sites={0: 0},
        joint={(0, 0): 1.0, (1, 0): 1.0},
        injection={},
        modes={},
        oblique=True,
    )
    base = next(p for p in schedule.locations(session) if p["fit"] == fit)
    parent = record(0, base)
    child, attrs = ask(session, [parent])
    assert child["parent"] == 0 and child["protect_read"]
    assert child["fit"] == fit and attrs["cursor"] == 0
    child_row = record(1, child)
    assert schedule.memory_candidate([parent, child_row], protect_read=True) != child
    parent.user_attrs["mean_kl"] = 0.11
    parent.values = [0.5, 0.11]
    parent.user_attrs["strength_parent"] = 0
    assert "parent" not in ask(session, [parent])[0]


def test_oblique_packed_comparison_avoids_regression_only_methods():
    from lucid2.search.packed import compare_projection

    p = {"fit": "oblique", "strength": 1.0, "projection": "nearest"}
    row = Observation(0, {"parameters": p, "mean_kl": 0.01}, 0.6, 0.2)
    result, _ = compare_projection(
        [row], ["attention_redirect", "nearest", "stochastic"], 0.1
    )
    assert result["projection"] == "stochastic"


def test_memory_search_only_uses_eligible_parents():
    session = fixture(memory={0: object()}, readout_sites={0: 0})
    p = next(schedule.locations(session))
    miss = record(0, p)
    miss.user_attrs.update(mean_kl=0.12, strength_parent=0)
    miss.values = [0.99, 0.12]
    safe = record(1, dict(p, strength=2.0))
    assert (
        schedule.memory_candidate([miss, safe], protect_read=True, max_kld=0.1)[
            "parent"
        ]
        == 1
    )


@pytest.mark.parametrize("packed", [False, True])
def test_oblique_refinement_anchors_healing_to_eligible_observations(packed):
    session = fixture(
        joint={(0, 0): 1.0, (0, 1): 1.0}, injection={}, modes={}, oblique=True
    )
    plan = [p for p in schedule.locations(session) if p["fit"] == "oblique"]
    methods = search_projections(6, attention=True) if packed else ()

    def propose(healing):
        history = [
            Observation(
                i, dict(parameters=dict(plan[i], healing=h), mean_kl=kl), score, 0.5
            )
            for i, (h, kl, score) in enumerate([(healing, 0.03, 0.1), (1.0, 0.3, 1.0)])
        ]
        return next(
            sampler.proposals(plan, history, 7, max_kld=0.1, projections=methods)
        )

    weak = propose(0.0)
    strong = propose(1.0)
    assert weak["healing"] < 0.5 < strong["healing"]
    assert weak["branches"] == strong["branches"] == "all"
    assert weak == propose(0.0)


def test_oblique_startup_and_summary_keep_separate_basis_evidence():
    from lucid2.search.convergence import summary

    session = fixture(
        joint={(0, 0): 1.0, (0, 1): 1.0}, injection={}, modes={}, oblique=True
    )
    plan = list(schedule.locations(session))
    first = next(p for p in plan if p["fit"] == "joint")
    second = next(p for p in plan if p["fit"] == "oblique")
    other = next(
        p for p in plan if p["fit"] == "oblique" and p["branches"] == "attention"
    )
    rows = [record(0, first), record(1, other)]
    assert schedule.initial_branches(rows, [second], 0.1)
    rows[1].user_attrs["rejected"] = [second]
    assert not schedule.initial_branches(rows, [second], 0.1)
    stats = summary([dict(t.user_attrs, score=0.5) for t in rows], 0.1, {})
    assert stats["by_oblique_basis"] == stats["by_joint_basis"] == {"local": 1}
    assert stats["by_writer_group"] == {"all": 1, "attention": 1}


@pytest.mark.parametrize("best", ["oblique", "joint"])
def test_projection_fit_priority_respects_kl_and_ignores_children(best):
    session = fixture(
        joint={(0, 0): 1.0, (1, 0): 1.0}, injection={}, modes={}, oblique=True
    )
    plan = [p for p in schedule.locations(session) if p["fit"] in ("joint", "oblique")]
    rows = [
        Observation(
            i,
            dict(parameters=p, mean_kl=0.02 if p["fit"] == best else 0.12),
            0.4 if p["fit"] == best else 1.0,
            0.5,
        )
        for i, p in enumerate(plan[:2])
    ]
    proposal = next(sampler.proposals(plan, rows, 17, max_kld=0.1))
    assert proposal["fit"] == best
    child = Observation(
        2, dict(parameters=dict(plan[0], parent=0), mean_kl=0.01), 1.0, 0.0
    )
    assert next(sampler.proposals(plan, rows + [child], 17, max_kld=0.1)) == proposal


def test_memory_over_limit_child_consumes_attempt_without_rewarding_direction():
    base = dict(fit="oblique", writers=[[0, 0]])
    parent = record(0, base)
    rows = [parent]
    for i, (read, write) in enumerate(
        [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.5)], 1
    ):
        p = dict(base, parent=0, read=read, write=write, balance=0.0)
        child = record(i, p)
        child.user_attrs["mean_kl"] = 0.2 if i == 1 else 0.03
        child.value = 1.0 / i
        rows.append(child)
    next_edit = schedule.memory_candidate(rows, max_kld=0.1)
    assert (next_edit["read"], next_edit["write"], next_edit["balance"]) == (
        0.0,
        1.0,
        1.0,
    )


@pytest.mark.parametrize("fit", ["regression", "joint", "oblique"])
@pytest.mark.parametrize("packed", [True, False])
def test_protection_recovery_uses_measured_strength_result(fit, packed):
    session = fixture(
        joint={(0, 0): 1.0, (1, 0): 1.0},
        injection={},
        modes={},
        oblique=True,
        projections=("stochastic",) if packed else (),
    )
    base = next(p for p in schedule.locations(session) if p["fit"] == fit)
    parent = record(0, base)
    parent.values = [0.875, 0.14]
    parent.user_attrs["mean_kl"] = 0.14
    step = dict(base, strength=base["strength"] / 2)
    child = record(
        1,
        step,
        **(
            dict(packed_action="tune", packed_parents=[0])
            if packed
            else dict(strength_parent=0)
        ),
    )
    rows = [parent, child]
    p, attrs = ask(session, rows)
    assert p == dict(base, input_protection=0.5)
    assert attrs["protection_parent"] == 0
    assert ask(session, rows)[0] == p
    assert (
        "protection_parent"
        not in ask(session, rows + [record(2, p, protection_parent=0)])[1]
    )
    child.values = [0.5, 0.11]
    child.user_attrs["mean_kl"] = 0.11
    assert ask(session, rows)[0] == dict(step, input_protection=0.5)
    child.values = [0.875, 0.05]
    child.user_attrs["mean_kl"] = 0.05
    assert "protection_parent" not in ask(session, rows)[1]


def test_duplicate_strength_recovery_protects_original_not_fallback():
    from lucid2.search.balance import Observation

    base = dict(fit="regression", strength=2.0)
    parent = record(0, base)
    parent.values = [0.875, 0.14]
    parent.user_attrs["mean_kl"] = 0.14
    fallback = record(
        1, dict(fit="convolution", strength=4.0), rejected_strength_parent=0
    )
    assert schedule.protection_step(
        [
            Observation(0, parent.user_attrs, 0.875, 0.14),
            Observation(1, fallback.user_attrs, 0.25, 0.03),
        ],
        0.1,
    ) == (dict(base, input_protection=0.5), 0)


def test_packed_rounded_tune_retains_parent_for_protection(monkeypatch):
    from lucid2.search import packed

    session = fixture(projections=("stochastic",))
    base = next(schedule.locations(session))
    parent = record(0, base)
    parent.values = [0.875, 0.14]
    parent.user_attrs["mean_kl"] = 0.14
    weak = dict(base, strength=base["strength"] / 2)
    session.apply = lambda p: repr(base if p == weak else p)
    monkeypatch.setattr(
        packed,
        "candidate",
        lambda *_, seed, coverage, limits, tried: (weak, dict(packed_action="tune", packed_parents=[0])),
    )
    fallback, attrs = ask(session, [parent])
    assert attrs["rejected_strength_parent"] == 0
    child = record(1, fallback)
    child.user_attrs.update(attrs)
    assert ask(session, [parent, child])[0] == dict(base, input_protection=0.5)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("fit", ["joint", "oblique"])
def test_full_protection_then_response_scaled_strength(fit, packed):
    session = fixture(
        joint={(0, 0): 1.0, (1, 0): 1.0},
        injection={},
        modes={},
        oblique=True,
        projections=("stochastic",) if packed else (),
    )
    base = next(p for p in schedule.locations(session) if p["fit"] == fit)
    parent = record(0, base)
    parent.values = [0.875, 0.08]
    parent.user_attrs["mean_kl"] = 0.08
    rows = [parent, record(1, next(schedule.locations(session)))]
    p, attrs = ask(session, rows)
    assert p == dict(base, input_protection=1.0)
    assert attrs["endpoint_parent"] == 0
    child = record(2, p, endpoint_parent=0)
    child.values = [0.75, 0.04]
    child.user_attrs["mean_kl"] = 0.04
    rows.append(child)
    step, attrs = ask(session, rows)
    assert step == dict(
        p, strength=pytest.approx(base["strength"] * (0.1 / 0.04) ** 0.5)
    )
    assert attrs["strength_parent"] == 2
    assert ask(session, rows)[0] == step
    child.values = [0.875, 0.04]
    assert ask(session, rows)[0] == step
    child.user_attrs["mean_kl"] = 0.09
    child.values = [0.75, 0.09]
    assert ask(session, rows)[0] != step


@pytest.mark.parametrize(
    "fit,key",
    [
        ("regression", "ridge"),
        ("oblique", "covariance_ridge"),
        ("convolution", "strength"),
        ("redirection", "gamma"),
        ("suppression", "preserve"),
    ],
)
def test_log_ranges_follow_eligible_improvements(fit, key):
    dist = sampler.space_for(fit, 1)[key]

    def row(n, x, score, kl=0.01):
        return Observation(n, dict(parameters={key: x}, mean_kl=kl), score, kl)

    assert sampler.adaptive_range(key, dist, [row(0, dist.high, 0.0)], 0.1) == dist
    a = row(0, dist.high, 0.6)
    b = row(1, dist.high * 2, 0.8)
    assert (
        sampler.adaptive_range(key, dist, [a, b], 0.1).high
        > b.user_attrs["parameters"][key]
    )
    assert (
        sampler.adaptive_range(
            key, dist, [a, row(1, dist.high * 2, 1.0, 0.2)], 0.1
        ).high
        == dist.high * 2
    )
    assert (
        sampler.adaptive_range(key, dist, [a, row(1, dist.low, 0.9)], 0.1).low
        < dist.low
    )


def test_memory_gain_keeps_moving_only_after_measured_improvement():
    base = dict(fit="joint", writers=[[0, 0]])
    rows = [Observation(0, dict(parameters=base, mean_kl=0.01), 0.4, 0.1)]
    p = dict(base, parent=0, read=1.0, write=0.0, balance=0.0)
    for i in range(1, 4):
        rows.append(
            Observation(i, dict(parameters=p, mean_kl=0.02), 0.4 + 0.1 * i, 0.15)
        )
        step = schedule.memory_candidate(rows, max_kld=0.1)
        assert step["read"] >= p["read"] and step["write"] == 0
        assert step != p
        p = step
    assert p["read"] > 1 and 0 < p["balance"] < 1
    rows.append(Observation(4, dict(parameters=p, mean_kl=0.2), 1.0, 0.9))
    assert schedule.memory_candidate(rows, max_kld=0.1)["read"] < p["read"]


def test_protected_strength_can_follow_improvements_past_initial_range():
    base = dict(fit="joint", strength=1.0)
    protected = dict(base, input_protection=1.0)
    rows = [
        Observation(0, dict(parameters=base, mean_kl=0.08), 0.85, 0.5),
        Observation(
            1, dict(parameters=protected, mean_kl=0.01, endpoint_parent=0), 0.7, 0.1
        ),
    ]
    for i in range(2, 5):
        p, parent, kind = schedule.endpoint_step(rows, 0.1)
        assert kind == "strength" and parent == i - 1
        assert p["strength"] > max(2.0, rows[-1].user_attrs["parameters"]["strength"])
        rows.append(
            Observation(
                i,
                dict(parameters=p, mean_kl=0.01 * i, strength_parent=parent),
                0.7 + 0.05 * i,
                0.15,
            )
        )
    p, parent, _ = schedule.endpoint_step(rows, 0.1)
    rows.append(
        Observation(
            5, dict(parameters=p, mean_kl=0.06, strength_parent=parent), 0.6, 0.2
        )
    )
    assert schedule.endpoint_step(rows, 0.1) is None


def test_gp_resumes_beyond_initial_ranges_and_responds_to_scores():
    plan = [p for p in schedule.locations(fixture()) if p["fit"] == "regression"]

    def draw(scores):
        rows = [
            Observation(
                n,
                dict(
                    parameters=dict(
                        plan[0], strength=x, ridge=x * 100, local_fraction=0.72
                    ),
                    mean_kl=0.02,
                ),
                score,
                0.2,
            )
            for n, (x, score) in enumerate(zip((0.25, 24.0), scores))
        ]
        return next(sampler.proposals(plan, rows, 214, max_kld=0.1))

    high = draw((0.1, 0.9))
    assert high == draw((0.1, 0.9))
    low = draw((0.9, 0.1))
    assert low["strength"] < high["strength"]
    assert low["ridge"] < high["ridge"]


def test_strength_probe_preserves_parent_and_screens_only_feasible_edit():
    session = fixture(joint={(0, 0): 1.0, (1, 0): 1.0}, injection={}, modes={})
    base = next(p for p in schedule.locations(session) if p["fit"] == "joint")
    parent = record(0, base)
    parent.values = [0.9, 0.08]
    parent.user_attrs["mean_kl"] = 0.08
    protected = dict(base, input_protection=1.0)
    child = record(1, protected, endpoint_parent=0)
    child.values = [0.8, 0.025]
    child.user_attrs["mean_kl"] = 0.025
    attrs = {}
    trial = NS(
        number=2,
        set_user_attr=attrs.__setitem__,
        study=NS(get_trials=lambda **kw: [parent, child]),
    )
    propose = schedule.scheduler(session, 0, 123, max_kld=0.1)
    measurements = iter([0.15, 0.07])
    p = propose(trial, probe_kl=lambda d: next(measurements))
    assert base["strength"] < p["strength"] < 2 * base["strength"]
    assert attrs["strength_parent"] == 1
    assert attrs["digest"] == repr(p)
    assert attrs["rejected"] == [dict(protected, strength=2 * base["strength"])]
    assert [v["mean_kl"] for v in attrs["strength_probes"]] == [0.15, 0.07]
    assert attrs["proposal_attempts"] == 2


def test_strength_retry_when_distinct_kl_values_have_equal_roots():
    import math

    parent = record(0, {"strength": 1.0})
    parent.user_attrs["mean_kl"] = 1.0
    limit = math.nextafter(1.0, math.inf)
    probes = [{"mean_kl": limit, "strength": 2.0}]
    retries = schedule.strength_retries(parent, {"strength": 2.0}, limit, probes)
    next(retries)
    assert 1 < next(retries)["strength"] < 2


@pytest.mark.parametrize("field", ["strength_probes", "readout_probes"])
def test_resume_skips_known_infeasible_deployed_probe(field):
    digests = iter(["miss"])
    session = fixture(apply=lambda p: next(digests, repr(p)))
    parent = record(0, next(iter(schedule.locations(session))))
    parent.user_attrs[field] = [dict(mean_kl=0.2, digest="miss", read=1, write=1)]
    p, attrs = ask(session, [parent])
    assert attrs["digest"] == repr(p)
    assert attrs["duplicates"] >= 1


@pytest.mark.parametrize("resumed", [False, True])
@pytest.mark.parametrize("axis", ["readout", "strength"])
def test_rounded_gain_plateau_does_not_discard_a_distinct_feasible_step(axis, resumed):
    # A saturating coordinate in a packed writer. A reduced gain can hit
    # the same codes before the next distinct deployment falls below the limit.
    readings, attempts, attrs = [], [], {}
    active = None

    def apply(p):
        nonlocal active
        assert active is None
        if axis == "readout" and p.get("protect_read"):
            gain = p["read"]
        elif axis == "strength" and p.get("input_protection") == 1:
            gain = p["strength"] - 1
        else:
            active = "fallback"
            return active
        attempts.append(gain)
        code = round(min(2, gain * 4))
        active = str(code)
        return active

    def restore():
        nonlocal active
        active = None

    def measure(digest):
        assert active == digest
        readings.append(digest)
        return {"2": 0.15, "1": 0.07, "0": 0.01}[digest]

    if axis == "readout":
        session = fixture(memory={0: object()}, readout_sites={0: 0})
        history = [record(0, next(schedule.locations(session)))]
    else:
        session = fixture(joint={(0, 0): 1.0, (1, 0): 1.0}, injection={}, modes={})
        base = next(p for p in schedule.locations(session) if p["fit"] == "joint")
        history = [
            record(0, base),
            record(1, dict(base, input_protection=1.0), endpoint_parent=0),
        ]
        for t, quality in zip(history, ([0.9, 0.08], [0.8, 0.025]), strict=True):
            t.values = quality
            t.user_attrs["mean_kl"] = quality[1]

    if resumed:
        history[0].user_attrs["strength_probes"] = [
            dict(digest="2", mean_kl=0.15, strength=2.0)
        ]
    session.apply, session.restore = apply, restore
    trial = NS(
        number=len(history),
        set_user_attr=attrs.__setitem__,
        study=NS(get_trials=lambda **kw: history),
    )
    p = schedule.scheduler(session, 0, 123, max_kld=0.1)(trial, probe_kl=measure)
    assert active == attrs["digest"] == "1"
    assert len(attempts) >= 3 and attrs["proposal_attempts"] == len(attempts)
    assert readings == (["1"] if resumed else ["2", "1"])
    assert attrs[axis + "_probes"][-1]["digest"] == "1"
    restore()
    assert apply(p) == "1"


def test_readout_rejection_after_kl_probe_preserves_its_measurement():
    from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit

    session = fixture(memory={0: object()}, readout_sites={0: 0})
    parent = record(0, next(schedule.locations(session)))
    attrs = {}

    def apply(p):
        if p.get("protect_read"):
            if p["read"] < 2:
                raise IneligibleFit("No readout change after rounding")
            return "high"
        return "fallback"

    session.apply = apply
    trial = NS(
        number=1,
        set_user_attr=attrs.__setitem__,
        study=NS(get_trials=lambda **kw: [parent]),
    )
    p = schedule.scheduler(session, 0, 123, max_kld=0.1)(trial, probe_kl=lambda _: 0.4)
    assert not p.get("protect_read")
    assert attrs["readout_probes"][0]["digest"] == "high"
    assert attrs["readout_probes"][0]["mean_kl"] == 0.4
    assert attrs["proposal_attempts"] == 3


@pytest.mark.parametrize("rounded", ["inactive", "duplicate", "empty"])
def test_stock_plateau_retries_do_not_jump_past_a_viable_gain(monkeypatch, rounded):
    from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit

    session = fixture()
    base = dict(
        next(schedule.locations(session)), fit="principal", basis="stock", strength=1.0
    )
    fallback = next(schedule.locations(session))
    monkeypatch.setattr(schedule, "locations", lambda _, **kw: iter([base, fallback]))
    attrs = {}

    def apply(p):
        if p["fit"] != "principal":
            return "fallback"
        if p["strength"] >= 0.25:
            return "miss"
        if p["strength"] >= 0.125:
            return "feasible"
        if rounded == "inactive":
            raise IneligibleFit("Unchanged after rounding")
        return "parent" if rounded == "duplicate" else ""

    session.apply = apply
    earlier = record(0, dict(fallback, strength=3))
    earlier.user_attrs["digest"] = "parent"
    trial = NS(
        number=1,
        set_user_attr=attrs.__setitem__,
        study=NS(get_trials=lambda **kw: [earlier]),
    )
    p = schedule.scheduler(session, 2, 123, max_kld=0.1)(
        trial, probe_kl=lambda digest: 0.4 if digest == "miss" else 0.04
    )
    assert p["fit"] == "principal" and attrs["digest"] == "feasible"
    assert p["strength"] == pytest.approx(0.125)


def test_stock_direction_search_never_decodes_packed_weights_for_shapes():
    from itertools import islice

    class Packed:
        in_features, out_features = 256, 5

        @property
        def weight(self):
            raise AssertionError("materialized a packed weight to read its shape")

    p = dict(writers=[[0, 0]], fit="principal", basis="stock")
    module = Packed()
    session = NS(writers={0: [module]})
    proposals = list(islice(schedule.stock_directions(session, p), 15))
    dense = NS(writers={0: [NS(weight=NS(shape=(5, 256)))]})
    assert proposals == list(islice(schedule.stock_directions(dense, p), 15))


def test_packed_layout_uses_storage_and_logical_shape_without_decompression():
    from lucid2.search.stock_windows import cycle_length

    class Packed:
        in_features = 256
        s3_storage = NS(shape=(1024,))

        @property
        def weight(self):
            raise AssertionError("decoded the packed matrix during layout detection")

    writers = {i: [Packed()] for i in range(5)}
    for i in writers:
        writers[i][0].out_features = 5 + i % 2
    session = NS(writers=writers, principal_sites={(i, 0) for i in writers})
    assert cycle_length(session) == 2


def test_scheduler_records_storage_policy_for_direct_and_memory_replay():
    session = fixture(codec=NS(project_refinement=lambda *a, **kw: None), memory={0: 1})
    base, _ = ask(session, [], startup=1)
    assert base["storage_policy"] == "exact"
    memory, _ = ask(session, [record(0, base)])
    assert memory["parent"] == 0 and memory["storage_policy"] == "exact"
    assert "storage_policy" not in ask(fixture(), [], startup=1)[0]


@pytest.mark.parametrize("history", ["completed", "rejected", "same_trial"])
@pytest.mark.parametrize("paired", [False, True])
def test_packed_scheduler_skips_equivalent_defaults_before_application(
    monkeypatch, history, paired
):
    from lucid2.search import packed

    attempts = []
    restored = []
    session = fixture(
        projections=("stochastic", "nearest"),
        restore=lambda: restored.append(True),
    )
    base = next(schedule.locations(session))
    if paired:
        base = dict(base, writers=[[0, 0]], companion=dict(base, writers=[[1, 0]]))
    defaults = dict(
        projection="stochastic", geometry="centroid", normalize=False,
        local_fraction=0.0, independent=False, input_protection=0,
    )
    repeated = dict(base)
    if paired:
        repeated["companion"] = dict(base["companion"], **defaults)
    else:
        repeated.update(defaults)
    fresh = dict(repeated, input_protection=0.25)
    prior = base if history == "completed" else dict(base, projection="nearest")
    row = record(0, prior, rejected=[base] if history == "rejected" else [])
    options = ([base] if history == "same_trial" else []) + [repeated, fresh]
    monkeypatch.setattr(sampler, "proposals", lambda *a, **kw: iter(options))
    monkeypatch.setattr(packed, "candidate", lambda *a, **kw: (None, {}))

    def apply(p):
        attempts.append(p)
        return "fresh" if p is fresh else repr(prior)

    session.apply = apply
    chosen, meta = ask(session, [row])
    assert chosen == fresh and meta["digest"] == "fresh"
    assert meta["proposal_attempts"] == len(options)
    assert meta["duplicates"] == len(options) - 1
    assert attempts == ([base, fresh] if history == "same_trial" else [fresh])
    assert len(restored) == len(attempts) - 1
    assert meta.get("rejected", []) == ([base] if history == "same_trial" else [])


@pytest.mark.parametrize("clipped", [False, True])
def test_native_single_writer_skips_equivalent_or_saturated_edits(monkeypatch, clipped):
    calls = []
    session = fixture(windows=[(0, [0])])
    base = next(schedule.locations(session))
    prior = record(0, base, writer_stats={"0.0": dict(clipped=clipped, applied=2.)})
    repeat = dict(base, strength=6.) if clipped else dict(
        base, geometry="centroid", independent=False, normalize=False,
        input_protection=0.0, local_fraction=0.0,
    )
    fresh = dict(base, strength=1.5)

    def apply(p):
        calls.append(p)
        return "different" if p == fresh else prior.user_attrs["digest"]

    session.apply = apply
    monkeypatch.setattr(sampler, "proposals", lambda *a, **kw: iter([repeat, fresh]))
    chosen, attrs = ask(session, [prior])
    assert chosen == fresh and attrs["duplicates"] == 1
    assert calls == [fresh]


def test_pruned_base_resume_skips_known_attempts_and_keeps_real_scores(monkeypatch, tmp_path):
    import optuna
    from lucid2.search.study import _open_study

    calls = []
    session = fixture()
    base = next(schedule.locations(session))
    duplicate = dict(base, strength=1.7)
    fresh = dict(base, strength=1.8)
    prior = record(0, base)
    study = _open_study(tmp_path, directions=["maximize", "minimize"])
    trial = study.ask()
    for key, value in prior.user_attrs.items():
        trial.set_user_attr(key, value)
    study.tell(trial, prior.values)
    options = [duplicate]

    def draws(plan, completed, *a, **kw):
        assert [t.number for t in completed] == [0]
        yield from options

    def apply(p):
        calls.append(p)
        return "fresh" if p == fresh else prior.user_attrs["digest"]

    monkeypatch.setattr(sampler, "proposals", draws)
    session.apply = apply
    trial = study.ask()
    propose = schedule.scheduler(session, 0, 123, max_kld=.1)
    assert propose(trial) is None and calls == [duplicate]
    study.tell(trial, state=optuna.trial.TrialState.PRUNED)
    options.append(fresh)
    resumed = _open_study(tmp_path)
    assert propose(resumed.ask()) == fresh
    assert calls == [duplicate, fresh]
    assert resumed.trials[1].user_attrs["rejected"] == [duplicate]


def test_pruned_redirection_failure_is_not_retried_on_resume(monkeypatch):
    calls = []
    session = fixture(eligible={(0, 0)})
    *plan, redir = schedule.locations(session, legacy=True)
    history = [record(i, p) for i, p in enumerate(plan)]
    monkeypatch.setattr(sampler, "proposals", lambda *a, **kw: iter([redir]))

    def apply(p):
        calls.append(p)
        raise GradientUnavailable("no gradients")

    session.apply = apply
    chosen, attrs = ask(session, history, legacy=True)
    assert chosen is None
    history.append(NS(number=len(history), state=NS(name="PRUNED"), user_attrs=attrs))
    assert ask(session, history, legacy=True)[0] is None
    assert calls == [redir]


@pytest.mark.parametrize("incompatible", ["rank", "projection", "taper"])
def test_window_regularization_uses_only_compatible_observations(monkeypatch, incompatible):
    base = next(schedule.locations(fixture()))
    options = dict(parallel=True, max_kld=.1)
    other = dict(base, strength=10., source=1)
    if incompatible == "rank":
        other["rank"] = 8
    elif incompatible == "projection":
        other.update(writers=[[2, 0], [3, 0]], projection="attention_redirect")
        options.update(projections=("stochastic", "attention_redirect"), attention_sites={2})
    else:
        other["writers"] = [[2, 0]]
        other.pop("decay")
        other.pop("edge", None)
    observations = [
        Observation(i, dict(parameters=p, mean_kl=.03), score, .2)
        for i, (p, score) in enumerate([(base, .4), (other, 1.)])
    ]
    leaders = []

    def anchor(params, leader, space, evidence):
        leaders.append((leader, evidence))
        return params

    monkeypatch.setattr(sampler, "regularize", anchor)
    next(sampler.proposals([base], observations, 31, **options))
    assert leaders == [(base, 1)]


@pytest.mark.parametrize("fit", ["joint", "oblique"])
def test_residual_fit_sampling_requires_compatible_storage(fit):
    sites = {(0, 0): 1.0, (0, 1): 1.0}
    session = fixture(
        windows=[(0, [0])], g={0: torch.ones(2, 3)}, modes={}, injection={},
        joint=sites, oblique=True, oblique_sites=sites, codec=NS(residual_fit=True),
    )
    choices = [p for p in schedule.locations(session) if p["fit"] == fit]
    assert {p["residual_fit"] for p in sampler.proposals(choices, [], 7)} == {False, True}
    session.visits = {(0, 0): torch.ones(4, 2, 3)}
    choices = [p for p in schedule.locations(session) if p["fit"] == fit]
    assert all("residual_fit" not in p for p in sampler.proposals(choices, [], 7))


def test_exact_regression_update_limit():
    dense = list(schedule.locations(fixture()))
    assert all("update_limit" not in p for p in dense)
    session = fixture(codec=NS(project_refinement=lambda *_: None))
    plan = list(schedule.locations(session))
    p = plan[0]
    assert p["update_limit"] == 0.4
    implicit = {k: v for k, v in p.items() if k != "update_limit"}
    assert sampler.proposal_key(implicit) == sampler.proposal_key(p)
    assert "update_limit" not in sampler.WINDOW_DEFAULTS
    assert sampler.proposal_key(dense[0]) != sampler.proposal_key(dict(dense[0], update_limit=0.4))
    limits = {q["update_limit"] for q in sampler.proposals(plan, [], 7)}
    assert len(limits) > 1 and 0.2 <= min(limits) < max(limits) <= 0.6

    trial = record(0, p, writer_stats={"0.0": {"clipped": False}})
    history = [trial]

    def probe():
        return schedule.update_limit_probe(schedule.observations(history), history, 0.1)

    assert probe() is None
    trial.user_attrs["writer_stats"]["0.0"]["clipped"] = True
    assert probe() == dict(p, update_limit=0.2)
    assert ask(session, history)[0] == probe()
    trial.values[0] = 0.0
    assert probe() is None
    trial.values[0] = 0.5
    history.append(record(1, probe()))
    assert probe() == dict(p, update_limit=0.6)
    assert ask(session, history)[0] == probe()
    history[-1].user_attrs["rejected"] = [probe()]
    assert probe() is None


def test_centered_rotated_regression_uses_screened_window_and_endpoint():
    writer = NS(decode_ternary=lambda: None)
    session = fixture(
        codec=NS(project_refinement=lambda *_: None),
        writers={i: [writer] for i in range(10, 20)},
        windows=[(14, [13, 14]), (16, [13, 14, 15, 16]), (17, [17]),
                 (12, list(range(11, 18)))],
    )
    p, attrs = ask(session, [], startup=None)
    assert p["writers"] == [[i, 0] for i in range(11, 18)]
    assert (p["source"], p["center"], p["ridge"], p["update_limit"]) == (17, 14, 0.1, 0.45)
    assert attrs["phase"] == "startup"
    plan = list(schedule.locations(session))
    assert [q["location"] for q in plan] == list(range(5))
    assert plan[1]["update_limit"] == 0.4
    assert ask(session, [record(0, p, cursor=1)], startup=None)[0] == plan[1]
    session.writers[15] = [NS()]
    assert list(schedule.locations(session)) == [dict(q, location=i) for i, q in enumerate(plan[1:])]
    session.writers[15] = [writer]
    session.windows.pop(2)
    assert next(schedule.locations(session))["source"] == 14


def test_retired_fits_and_local_startup():
    session = fixture(eligible={(0, 0)}, joint={(0, 0), (1, 1)}, oblique=True,
                      injection={}, modes={}, trace=[0, 1])
    current = schedule.scheduler(session, None, 123, max_kld=.1)
    assert "redirection" not in current.plan_counts
    old = schedule.scheduler(session, None, 123, max_kld=.1, legacy=True)
    assert old.plan_counts["redirection"]
    rows = []
    for _ in range(sum(current.plan_counts.values())):
        p, attrs = ask(session, rows, startup=100)
        assert p["fit"] != "redirection"
        if p["fit"] in ("joint", "oblique"):
            assert p["basis"] == "local"
        trial = record(len(rows), p)
        trial.user_attrs.update(attrs)
        rows.append(trial)
    plan = [p for p in schedule.locations(session) if p["fit"] == "oblique"]
    draws = list(sampler.proposals(plan, [], 42, depth_shape=(2, 1, 1), max_kld=.1))
    assert "depth" not in {p["basis"] for p in draws}


def test_projection_exploration_tracks_feasible_results():
    def row(basis, score, kl=.01):
        return Observation(0, dict(parameters=dict(basis=basis), mean_kl=kl), score, .1)

    local = row("local", .5)
    shared = row("shared", .2)
    assert sampler.allocate_basis("shared", [local], .1) == "shared"
    assert sampler.allocate_basis("shared", [local, shared], .1) == "local"
    assert sampler.allocate_basis("shared", [local, row("shared", .9)], .1) == "shared"
    assert sampler.allocate_basis("shared", [local, row("shared", .9, .2)], .1) == "local"
    assert sampler.allocate_basis("depth", [local, local, shared], .1) == "local"
    rows = [local, local, local, shared, row("agreement", .1)]
    assert sampler.allocate_basis("depth", rows, .1) == "depth"
    assert sampler.allocate_basis("depth", rows + [row("depth", .2)], .1) == "local"
    assert sampler.allocate_basis("depth", rows + [row("depth", .9)], .1) == "depth"


def test_suppression_follows_evidence_and_can_rescue_duplicates():
    session = fixture(windows=[(0, [0]), (1, [1]), (2, [2])], eligible={(0, 0), (1, 0)})
    plan = list(schedule.locations(session))
    rows = [record(i, p, cursor=i + 1) for i, p in enumerate(plan[:3])]
    assert plan[3]["fit"] == "suppression"
    assert ask(session, rows, startup=5)[0] == plan[3]  # tied
    rows[1].values = [.1, .01]
    assert ask(session, rows, startup=5)[0] == plan[4]
    session.apply = lambda p: "fresh" if p["fit"] == "suppression" else rows[0].user_attrs["digest"]
    assert ask(session, rows, startup=5)[0]["fit"] == "suppression"
    rows[1].values = [.9, .01]
    assert ask(session, rows, startup=5)[0] == plan[3]


def test_policy_protocol_and_diagnostics():
    from lucid2.search import audit, study

    session = fixture(eligible={(0, 0)})
    for legacy in (True, False):
        propose = schedule.scheduler(session, None, 1, legacy=legacy)
        protocol, bindings = study._search_plan(
            session, propose, kl=True, applied=True, composition=False, paired=True,
        )
        assert bool(protocol & (1 << study.LOCAL_FIRST_BIT)) is not legacy
        report = dict(study="id", baseline=0, max_kld=.1, convergence={}, early_stop=None,
                      trials=[], projection_bindings=bindings)
        assert bool(audit.payload(report)["architecture"].get("local_first")) is not legacy


def test_clipped_regression_leader_gets_matched_local_probes():
    session = fixture(codec=NS(project_refinement=lambda *_: None),
                      windows=[(1, [0, 1]), (2, [1, 2])])
    windows = [p for p in schedule.locations(session) if p["fit"] == "regression"]
    p = windows[0]
    leader = record(0, p, matches=31, writer_stats={"0.0": {"clipped": True}})
    leader.values[0] = 31 / 32
    leader.user_attrs["cursor"] = 1
    assert ask(session, [leader], startup=None)[0] == windows[1]
    q, attrs = ask(session, [leader])
    assert attrs["phase_reason"] == "regression_limit" and attrs["regression_parent"] == 0
    assert attrs["phase"] == "refinement" and attrs["cursor"] == 1
    assert .4 < q["update_limit"] < .6 and dict(q, update_limit=.4) == p
    leader.user_attrs["rejected"] = [q]
    lower, _ = ask(session, [leader])
    assert .2 < lower["update_limit"] < .4
    leader.user_attrs["rejected"].append(lower)
    neighbor, attrs = ask(session, [leader])
    assert attrs["phase_reason"] == "regression_neighbor" and neighbor == windows[1]
    leader.user_attrs["rejected"].append(neighbor)
    protected, attrs = ask(session, [leader])
    assert attrs["phase_reason"] == "regression_preservation"
    assert protected == dict(p, preservation="projected")
    leader.user_attrs["writer_stats"]["0.0"]["clipped"] = False
    # Unclipped windows can now refine preservation without changing the cap.
    assert ask(session, [leader])[0] == protected


def test_regression_probe_respects_perfect_ties_spacing_and_eligibility():
    s = fixture(codec=NS(project_refinement=lambda *_: None))
    p = next(schedule.locations(s))
    leader = record(0, p, matches=32, writer_stats={"0.0": {"clipped": True}})
    leader.values[0] = 1.
    q, attrs = ask(s, [leader])
    assert q == dict(p, update_limit=pytest.approx(.3))
    child = record(1, q, regression_parent=0, phase_reason="regression_limit")
    assert "regression_parent" not in ask(s, [leader, child])[1]
    other = record(2, dict(p, strength=2.))
    assert ask(s, [leader, child, other])[0]["update_limit"] > .4
    leader.values[1] = leader.user_attrs["mean_kl"] = .1
    assert "regression_parent" not in ask(s, [leader])[1]
    leader.values[1] = leader.user_attrs["mean_kl"] = .01
    leader.values[0] = 30 / 32
    leader.user_attrs["matches"] = 30
    assert "regression_parent" not in ask(s, [leader])[1]


def test_regression_neighbor_skips_previously_screened_overlap():
    session = fixture(codec=NS(project_refinement=lambda *_: None),
                      windows=[(1, [0, 1]), (2, [1, 2]), (3, [2, 3])])
    left, middle, right = [p for p in schedule.locations(session) if p["fit"] == "regression"]
    leader = record(1, middle, matches=31, writer_stats={"1.0": {"clipped": True}})
    leader.values[0] = 31 / 32
    rows = [record(0, left), leader]
    for _ in range(2):
        q, attrs = ask(session, rows)
        assert attrs["phase_reason"] == "regression_limit"
        leader.user_attrs.setdefault("rejected", []).append(q)
    q, attrs = ask(session, rows)
    assert q == right and attrs["phase_reason"] == "regression_neighbor"


def test_promote_clear_clipped_leader_only_between_coverage_turns():
    s = fixture(codec=NS(project_refinement=lambda *_: None),
                windows=[(1, [0, 1]), (2, [1, 2]), (3, [2, 3])])
    p, other, unseen = schedule.locations(s)
    leader = record(0, p, matches=30, cursor=1, writer_stats={"0.0": {"clipped": True}})
    leader.values = [30 / 32, .084]
    leader.user_attrs["mean_kl"] = .084
    rival = record(1, other, matches=16, cursor=2, phase="startup")
    history = [leader, rival]
    assert ask(s, history, startup=3)[0] == unseen
    q, attrs = ask(s, history)
    assert attrs["regression_parent"] == 0 and attrs["cursor"] == 2
    assert q == dict(p, update_limit=pytest.approx(.425))
    assert ask(s, history) == (q, attrs)
    child = record(2, q, **{k: v for k, v in attrs.items() if k != "digest"})
    history.extend([child, record(3, other, cursor=2)])
    assert "regression_parent" not in ask(s, history)[1]


@pytest.mark.parametrize("fit", ["joint", "oblique", "principal", "convolution", "regression", "sparrow"])
def test_leader_strength_follows_evidence_and_stops_on_stall(fit):
    p = dict(fit=fit, strength=1., source=0, writers=[[0, 0]], location=0)
    rival = record(0, dict(p, source=1, location=1), matches=16)
    leader = record(1, p, matches=30)
    leader.values[0] = 30 / 32

    def move(*rows):
        return schedule.leader_step(schedule.observations([rival, leader, *rows]), .1)

    q, parent = move()
    assert parent == 1 and q == dict(p, strength=pytest.approx(1.0625))
    assert move(record(2, q, strength_parent=1)) is None
    assert move(record(2, q, rejected_strength_parent=1)) is None
    rival.values[0] = leader.values[0]
    assert move() is None
    rival.values[0] = .5
    leader.user_attrs["mean_kl"] = .1
    assert move() is None


def test_strength_promotion_keeps_coverage_and_falls_back_on_duplicate():
    s = fixture(windows=[(i, [i]) for i in range(4)])
    p, other, unseen, _ = schedule.locations(s)
    leader = record(0, p, matches=29, cursor=1, phase="refinement")
    leader.values[0] = 29 / 32
    rival = record(1, other, matches=16, cursor=2, phase="startup")
    history = [leader, rival]
    q, attrs = ask(s, history, startup=None)
    assert attrs["phase_reason"] == "leader_strength" and attrs["strength_parent"] == 0
    assert attrs["cursor"] == 2
    child = record(2, q, matches=30)
    child.values[0] = 30 / 32
    child.user_attrs.update(attrs)
    assert ask(s, [*history, child], startup=None)[0] == unseen
    assert ask(s, [*history, child])[1]["phase_reason"] != "leader_strength"
    s.apply = lambda candidate: repr(p if candidate == q else candidate)
    fallback, attrs = ask(s, history)
    assert fallback != q and attrs["rejected_strength_parent"] == 0
    assert attrs["phase_reason"] != "leader_strength"


def test_clear_leader_counts_each_fit_once_and_requires_kl_headroom():
    p = dict(fit="joint", strength=1., writers=[[0, 0]], source=0)
    leader = record(0, p, matches=24)
    leader.values[0] = .75
    rivals = [record(i, dict(p, fit="principal", source=i)) for i in range(1, 6)]
    rows = schedule.observations([leader, *rivals])
    assert schedule.leader_step(rows, .1) is None
    rivals[-1].user_attrs["parameters"]["fit"] = "regression"
    leader.user_attrs["mean_kl"] = leader.values[1] = .099
    rows = schedule.observations([leader, *rivals])
    q, _ = schedule.leader_step(rows, .1)
    assert q["strength"] == pytest.approx((.1 / .099) ** .5)
    leader.user_attrs["writer_stats"] = {"0.0": {"clipped": True}}
    assert schedule.leader_step(rows, .1) is None


def test_interleaved_leader_comparison_preserves_budgets_and_resume(monkeypatch):
    from copy import deepcopy

    from lucid2.search.study import _next_sparrow

    session = fixture(codec=NS(project_refinement=lambda *_: None), sparrow_stats={})
    base = next(schedule.locations(session))
    rival = dict(base, source=1, location=1)
    tokens = [dict(fit="sparrow", source=i, writers=[[i, 0]], location=i, strength=1.)
              for i in range(3)]
    plan = [base, rival, *tokens]
    monkeypatch.setattr(schedule, "locations", lambda *args, **kwargs: plan)
    history = []
    used = 0
    for i, hits in enumerate([16, 30, 29, 16, 32]):
        token = _next_sparrow(6, 3, i, used, False)
        cursor = used if token else i - used
        p = (tokens if token else plan)[cursor]
        t = record(i, p, matches=hits, phase="startup", cursor=cursor + 1, sparrow_attempt=token)
        t.values[0] = hits / 32
        history.append(t)
        used += token
    # Even a perfect SPARROW result cannot become the base refinement parent.
    history[1].user_attrs["writer_stats"] = {"0.0": {"clipped": True}}

    def next_base(rows):
        attrs = {"sparrow_attempt": _next_sparrow(6, 3, len(rows), used, False)}
        trial = NS(number=len(rows), user_attrs=attrs, set_user_attr=attrs.__setitem__,
                   study=NS(get_trials=lambda *, deepcopy: rows))
        return schedule.scheduler(session, 2, 123, max_kld=.1, sparrow_trials=3)(trial), attrs

    q, attrs = next_base(history)
    assert used == 3 and not attrs["sparrow_attempt"]
    assert next_base(deepcopy(history)) == (q, attrs)
    assert attrs["regression_parent"] == 1 and q["update_limit"] > base["update_limit"]


def test_rotated_leader_reaches_kl_bounded_cap_through_automatic_exploration():
    writer = NS(decode_ternary=lambda: None)
    session = fixture(
        codec=NS(project_refinement=lambda *_: None),
        writers={i: [writer] for i in range(10, 20)},
        windows=[(14, [13, 14]), (16, [13, 14, 15, 16]), (17, [17])],
    )
    p, _ = ask(session, [], startup=None)
    leader = record(0, p, matches=29, cursor=1, phase="startup",
                    writer_stats={f"{i}.0": {"clipped": True} for i, _ in p["writers"]})
    leader.values = [29 / 32, .08936]
    leader.user_attrs["mean_kl"] = leader.values[1]
    rival, _ = ask(session, [leader], startup=None)
    rows = [leader, record(1, rival, matches=8, phase="startup", cursor=2)]
    rows[1].values[0] = 8 / 32
    q, attrs = ask(session, rows, startup=None)
    assert q == dict(p, update_limit=pytest.approx(.475))
    assert attrs["regression_parent"] == 0 and attrs["cursor"] == 2
    assert ask(session, rows, startup=None) == (q, attrs)
