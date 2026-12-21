"""Synthetic packed search histories. No model, codec or Hub required."""

from types import SimpleNamespace as NS

import pytest

pytest.importorskip("torch")
pytest.importorskip("optuna")

from lucid2.search.balance import Observation
from lucid2.search.packed import combine, tune, compare_projection


def trial(
    n, score, kl, *, layer=0, strength=2.0, second=None, method="a", hits=(), **attrs
):
    p = dict(
        fit="regression",
        writers=[[layer, 0]],
        location=layer,
        strength=strength,
        projection=method,
    )
    if second is not None:
        p["companion"] = dict(
            p, location=4, writers=[[4, 0]], strength=second, projection="b"
        )
    return Observation(
        n,
        dict(parameters=p, mean_kl=kl, hit_indices=list(hits), **attrs),
        score,
        kl / (kl + 0.1),
    )


def test_pair_requires_disjoint_writes_and_complementary_hits():
    a = trial(0, 0.75, 0.07, hits=[0, 1, 2])
    b = trial(1, 0.5, 0.05, hits=[2, 3], method="b", layer=4)
    assert combine([a, trial(2, 0.5, 0.03, hits=[1, 3])], 0.1) is None
    assert combine([a, trial(2, 0.5, 0.03, layer=4, hits=[0, 1])], 0.1) is None
    p, parents = combine([a, b], 0.1)
    assert parents == [0, 1]
    assert p["companion"] == b.user_attrs["parameters"]
    assert "companion" not in a.user_attrs["parameters"]


def test_progress_earns_second_turn_and_switches_axes():
    a = trial(0, 0.925, 0.09075, second=2.0)
    b = trial(1, 0.975, 0.0911, strength=2.075, second=2.0, packed_parents=[0])
    fresh = trial(2, 0.925, 0.09, second=2.0, layer=1)
    p, parents = tune([a, b, fresh], 0.1)
    assert parents == [1]
    assert p["strength"] == 2.075 and p["companion"]["strength"] > 2.0
    bad = trial(1, 0.0, 0.12, strength=2.075, second=2.0, packed_parents=[0])
    assert tune([a, bad, fresh], 0.1)[1] == [2]


def test_over_limit_backoff_nonmonotonic_and_measured_bracket():
    a = trial(0, 0.95, 0.117, second=2.0)
    p, _ = tune([a], 0.1)
    k = p["strength"]
    assert k == p["companion"]["strength"] < 2.0
    miss = trial(1, 0.925, 0.12, strength=k, second=k, packed_parents=[0])
    p, _ = tune([a, miss], 0.1)
    assert p["strength"] < 2.0 and p["companion"]["strength"] == 2.0
    safe = trial(2, 0.9, 0.095, strength=k, second=2.0, packed_parents=[0])
    p, _ = tune([a, miss, safe], 0.1)
    assert k < p["strength"] < 2.0 and p["companion"]["strength"] == 2.0
    single = trial(3, 0.7, 0.11)
    assert tune([single], 0.1)[0]["strength"] < 2.0


def test_projection_comparison_follows_measured_feasibility():
    leader = trial(0, 0.975, 0.09)
    weak = trial(1, 0.9, 0.21, layer=2, method="b")
    good = trial(2, 0.9, 0.08, layer=3, method="c")

    def choose():
        return compare_projection([leader, weak, good], ("a", "b", "c"), 0.1)[0][
            "projection"
        ]

    assert choose() == "c"
    weak.user_attrs["mean_kl"], good.user_attrs["mean_kl"] = 0.08, 0.21
    assert choose() == "b"


def test_packed_pair_restores_both_writers_and_replays(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering.ptq import PackedSession

    session = PackedSession.__new__(PackedSession)

    class Matrix:
        packed = b"stock"

    matrices = {0: Matrix(), 4: Matrix()}
    session.writers = {i: NS(matrix=m) for i, m in matrices.items()}
    session.original, session.changes = {}, {}

    def edit(p, digest):
        i = p["writers"][0][0]
        matrix = matrices[i]
        session.original[matrix] = matrix.packed
        matrix.packed = p["projection"].encode()
        session.changes[str(i)] = matrix.packed
        digest.update(matrix.packed)

    monkeypatch.setattr(session, "_edit_window", edit)
    params = trial(0, 0.9, 0.08, second=2.0).user_attrs["parameters"]
    first = session.apply(params)
    assert [m.packed for m in matrices.values()] == [b"a", b"b"]
    session.restore()
    assert session.apply(params) == first
    session.restore()
    with pytest.raises(ValueError, match="disjoint"):
        session.apply(
            dict(params, companion=dict(params["companion"], writers=[[0, 0]]))
        )
    assert all(m.packed == b"stock" for m in matrices.values())
    assert not session.changes


def test_schedule_replays_pairs_without_contaminating_gp(monkeypatch):
    from lucid2.search import sampler
    from lucid2.search.schedule import scheduler, locations

    session = NS(
        windows=((0, (0,)), (4, (4,))),
        eligible=set(),
        projections=("stochastic", "b"),
        memory=None,
        apply=lambda p: repr(p),
        restore=lambda: None,
    )
    plan = list(locations(session))
    history = []
    for n, (p, action) in enumerate(zip(plan, ("optimizer", "tune"))):
        history.append(
            NS(
                number=n,
                state=NS(name="COMPLETE"),
                values=(0.5, 0.05),
                user_attrs=dict(
                    parameters=p,
                    digest=repr(p),
                    hit_indices=[n],
                    mean_kl=0.05,
                    packed_action=action,
                ),
            )
        )

    def propose():
        attrs = {}
        t = NS(
            study=NS(get_trials=lambda *, deepcopy: history),
            number=2,
            set_user_attr=attrs.__setitem__,
        )
        return scheduler(session, 0, 888, max_kld=0.1)(t), attrs

    p, attrs = propose()
    assert (p, attrs) == propose()
    assert p["companion"] == plan[1]
    assert attrs["packed_action"] == "combine" and attrs["packed_parents"] == [0, 1]
    attrs["parameters"] = p
    pair = Observation(2, attrs, 0.975, 0.01)
    calls = []
    original = sampler.optuna.study.Study.add_trial

    def count(self, t):
        calls.append(t.values)
        return original(self, t)

    monkeypatch.setattr(sampler.optuna.study.Study, "add_trial", count)
    single = Observation(0, history[0].user_attrs, 0.5, 0.5)
    next(sampler.proposals(plan, [single, pair], 1, projections=session.projections))
    assert calls == [[0.5, 0.5]]


def test_projection_recovery_receives_credit_but_failed_retries_do_not():
    leader = trial(0, 0.99, 0.09)
    a = trial(1, 0.975, 0.13, layer=3, method="b")
    b = trial(2, 0.975, 0.13, layer=4, method="c")
    x = trial(3, 0.9, 0.08, strength=1.5, layer=3, method="b", packed_parents=[1])
    y = trial(4, 0.9, 0.08, strength=1.5, layer=5, method="c")
    p, _ = compare_projection([leader, a, b, x, y], ("a", "c", "b"), 0.1)
    assert p["projection"] == "b"


def test_pair_rolls_back_on_second_window_failure(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering.ptq import PackedSession

    class Matrix:
        packed = b"stock"

    session = PackedSession.__new__(PackedSession)
    m = Matrix()
    session.writers = {0: NS(matrix=m), 4: NS(matrix=Matrix())}
    session.original, session.changes = {}, {}

    def edit(p, digest):
        if p["writers"][0][0] == 4:
            raise RuntimeError("second writer failed")
        session.original[m] = m.packed
        m.packed = b"edited"
        session.changes["first"] = m.packed

    monkeypatch.setattr(session, "_edit_window", edit)
    with pytest.raises(RuntimeError, match="second writer"):
        session.apply(trial(0, 0.9, 0.08, second=2.0).user_attrs["parameters"])
    assert not session.original and not session.changes and m.packed == b"stock"


def test_implicit_stochastic_projection_is_not_a_new_comparison():
    stock = trial(0, 0.8, 0.04)
    del stock.user_attrs["parameters"]["projection"]
    alternate = trial(1, 0.9, 0.05, method="b")
    assert compare_projection([stock, alternate], ("stochastic", "b"), 0.1) is None


def test_exhausted_actions_return_to_optimizer():
    from lucid2.search.packed import candidate, _steps

    blank = trial(0, 0, 0, packed_action="optimizer", rejected_packed_action="tune")
    assert candidate([blank], ("a", "b"), 0.1) == (None, {})
    weak = trial(1, 0.5, 0.2, strength=0.5, packed_action="optimizer")
    assert 0 < tune([weak], 0.1)[0]["strength"] < 0.5
    assert compare_projection([weak], ("a",), 0.1) is None
    safe = trial(2, 0.4, 0.01, strength=1.0)
    assert list(_steps([safe, weak], weak, 0.1))[0][0] < 0.5
    assert list(_steps([safe], safe, 0.1))[-1][0] < 1.0
    assert candidate([weak], ("a", "b"), 0.1)[1]["packed_action"] == "tune"
    weak.user_attrs["rejected"] = [
        dict(weak.user_attrs["parameters"], strength=v)
        for (v,) in _steps([weak], weak, 0.1)
    ]
    assert candidate([weak], ("a", "b"), 0.1)[1]["packed_action"] == "projection"
    other = trial(3, 0.6, 0.02, method="b", packed_parents=[1])
    assert compare_projection([weak, other], ("a", "b"), 0.1)[0]["projection"] == "a"


def test_packed_combinations_respect_recorded_and_rejected_pairs():
    a = trial(0, 0.5, 0.01, hits=[1])
    b = trial(1, 0.5, 0.02, hits=[2], layer=2)
    c = trial(2, 0.4, 0.03, hits=[3], layer=4)
    pair, parents = combine([a, b, c], 0.1)
    assert parents == [0, 1]
    previous = trial(3, 0.6, 0.03, second=2, packed_parents=parents)
    assert combine([a, b, previous], 0.1) is None
    c.user_attrs["rejected"] = [pair]
    assert combine([a, b, c], 0.1)[1] == [0, 2]


def test_zero_hit_probes_supply_no_tuning_target():
    from lucid2.search.packed import candidate

    blank = trial(0, 0, 0.01)
    assert candidate([blank], ("a", "b"), 0.1) == (None, {})
    assert tune([blank], 0.1) is None


@pytest.mark.parametrize("paired", [False, True])
def test_tune_narrows_measured_bracket_after_a_failed_midpoint(paired):
    def point(n, strength, score, kl):
        return trial(
            n, score, kl, strength=strength, second=strength / 2 if paired else None
        )

    history = [point(0, 4.0, 0.95, 0.3), point(1, 2.0, 0.7, 0.06)]
    assert tune(history, 0.1)[0]["strength"] == 3.0
    history.append(point(2, 3.0, 0.9, 0.14))
    step, parents = tune(history, 0.1)
    assert step["strength"] == 2.5
    assert parents == [2]
    if paired:
        assert step["companion"]["strength"] == 1.25
    history.append(point(3, 2.5, 0.8, 0.08))
    assert tune(history, 0.1)[0]["strength"] == 2.75


def test_packed_startup_and_explicit_defaults_share_kl_evidence():
    safe = trial(0, 0.7, 0.05, strength=2.0)
    miss = trial(1, 0.95, 0.18, strength=4.0)
    miss.user_attrs["parameters"].update(geometry="centroid", local_fraction=0.0)
    assert tune([safe, miss], 0.1)[0]["strength"] == 3.0


def test_audit_reports_rejected_packed_actions():
    from lucid2.search.audit import payload

    report = dict(
        study="fixture",
        baseline=0.0,
        max_kld=0.1,
        convergence={},
        early_stop=None,
        trials=[dict(packed_action="optimizer", rejected_packed_action="tune")],
    )
    assert payload(report)["trials"][0]["rejected_packed_action"] == "tune"


def test_joint_bracket_ignores_off_axis_measurements():
    safe = trial(0, 0.7, 0.05, strength=2.0, second=1.0)
    high = trial(1, 0.99, 0.2, strength=4.0, second=2.0)
    off = trial(2, 0.8, 0.12, strength=3.0, second=2.0)
    lower = trial(3, 0.6, 0.08, strength=3.0, second=1.5)
    step, parents = tune([safe, high, off, lower], 0.1)
    assert parents == [1]
    assert (step["strength"], step["companion"]["strength"]) == (3.5, 1.75)


@pytest.mark.parametrize("packed", [True, False])
def test_kl_refinement_protocol_resumes_and_allows_legacy_replay(tmp_path, packed):
    import optuna
    from check_optimizer import (
        Landscape,
        ComplianceScorer,
        run_study,
        scheduler,
        S3Sampler,
    )

    def run(budget):
        session = Landscape("tradeoff", 12)
        if packed:
            session.projections = ("stochastic",)
        else:
            session.convolutions = {(0, 0)}
        return run_study(
            tmp_path,
            identity={"case": "packed"},
            budget=budget,
            seed=12,
            scorer=ComplianceScorer([{"text": "fixture", "keywords": ["hit"]}]),
            session=session,
            sampler=S3Sampler(seed=12, n_startup_trials=2),
            propose=scheduler(session, 2, 12, max_kld=0.1),
            applied=True,
            kl_prompts=("control",),
            max_kld=0.1,
        )

    run(1)
    assert run(2) is not None
    storage = optuna.storages.JournalStorage(
        optuna.storages.journal.JournalFileBackend(str(tmp_path / "s3.journal"))
    )
    journal = optuna.load_study(storage=storage, study_name="s3")
    journal.set_user_attr("protocol", journal.user_attrs["protocol"] - (2048 if packed else 4096))
    with pytest.raises(ValueError, match="protocol"):
        run(3)
    assert run(None) is None


def test_packed_joint_revisits_kl_misses_and_compares_direct_projections():
    from lucid2.search.packed import candidate

    row = trial(
        0, 0.9, 0.4, strength=0.3, method="nearest", hits=[0], packed_action="optimizer"
    )
    row.user_attrs["parameters"].update(fit="joint", branches="all")
    methods = ("iterative", "nearest", "stochastic")
    p, details = candidate([row], methods, 0.1)
    assert details == {"packed_action": "tune", "packed_parents": [0]}
    assert p["strength"] == pytest.approx(0.15)
    assert p["fit"] == "joint"
    p, parents = compare_projection([row], methods, 0.1)
    assert parents == [0] and p["projection"] == "stochastic"
    other = trial(1, 0.8, 0.08, hits=[1], layer=4)
    assert combine([row, other], 0.1) is None


def test_projection_comparisons_require_a_live_attention_site():
    a, b = trial(0, .95, .02), trial(1, .8, .03, layer=1)
    p, ids = compare_projection([a, b], ("a", "attention_redirect"), .1, attention_sites={1})
    assert ids == [1] and p["projection"] == "attention_redirect"
    assert compare_projection([a], ("a", "attention_redirect"), .1, attention_sites={1}) is None
