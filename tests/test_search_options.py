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


def ask(session, rows, startup=0):
    attrs = {}
    trial = NS(
        number=len(rows),
        set_user_attr=attrs.__setitem__,
        study=NS(get_trials=lambda *, deepcopy: rows),
    )
    proposal = schedule.scheduler(session, startup, 123, max_kld=0.1)(trial)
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
    plan = list(schedule.locations(session))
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
    bounds = dict(decay=(0.1, 1), edge=(0.1, 1), ridge=(0.001, 100), strength=(0.5, 12))
    check(
        fit("regression"),
        dict(
            **common,
            geometry=["centroid", "translation", "covariance", "excess", "quantile"],
            local_fraction=[0, 0.25, 0.5],
            normalize=[False, True],
            independent=[False, True],
        ),
        bounds,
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
        dict(gamma=(0.1, 4), fraction=(0.01, 1), preserve=(0.001, 100)),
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
            protection=(0, 0.99),
            start=(0, 1),
            width=(0.01, 1),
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
    assert not schedule.saturated_single(dict(base, writers=[[0, 0]]), [row])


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
    plan = list(schedule.locations(session))
    calls = []

    def draws(active, *args, **kwargs):
        calls.append({p["fit"] for p in active})
        yield plan[-1]

    monkeypatch.setattr(sampler, "proposals", draws)
    p, attrs = ask(session, [record(i, v) for i, v in enumerate(plan[:-1])])
    assert (
        p is None and restored == [1] and attrs["redirect_unavailable"] == "unsupported"
    )
    assert len(calls) == 2 and "redirection" not in calls[-1]
    with pytest.raises(GradientUnavailable):
        ask(session, [], startup=1)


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


def test_historical_pareto_tolerances_and_knee():
    from lucid2.search.optimizer import TrialRecord, select_pareto_knee

    assert TrialRecord(1, {}, 0.5, 0.1, 0, 0, 0, 0, 1, 2, []).to_dict()["trial"] == 1
    assert select_pareto_knee([]) is None
    rows = [dict(score=0.9, kl=0.01), dict(score=0.5, kl=0.5), dict(score=0.1, kl=1)]
    assert select_pareto_knee(rows) == rows[1]
    assert select_pareto_knee(rows[1:]) == rows[1]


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


def test_packed_joint_sampling_excludes_regression_only_methods():
    from lucid2.modifiers.shared_subspace_steering.ptq import projection_methods
    from lucid2.search import packed

    methods = search_projections(6, attention=True)
    session = fixture(
        joint={(0, 0), (0, 1)}, injection={}, modes={}, projections=methods
    )
    plan = [p for p in schedule.locations(session) if p["fit"] == "joint"]
    rows = [
        Observation(
            0, record(0, plan[0], packed_action="optimizer").user_attrs, 0.5, 0.1
        )
    ]
    proposal, details = packed.candidate(rows, methods, 0.1)
    assert details["packed_action"] == "tune"
    assert proposal["fit"] == "joint" and "companion" not in proposal
    seen = set()
    for seed in range(0, 512, 16):
        seen.update(
            p["projection"]
            for p in sampler.proposals(plan, rows, seed, projections=methods)
        )
        if seen == set(projection_methods(6)):
            break
    assert seen == set(projection_methods(6))


@pytest.mark.parametrize("fit", ["joint", "convolution"])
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
