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
    import torch
    from lucid2.modifiers.shared_subspace_steering.ptq import PackedSession, writer_names

    session = PackedSession.__new__(PackedSession)

    class Matrix:
        packed = b"stock"

    matrices = {0: Matrix(), 4: Matrix()}
    session.writers = {i: NS(matrix=m) for i, m in matrices.items()}
    session.local = NS(
        model=NS(source=NS(meta={"qwen35.full_attention_interval": 4})),
        branches={(i, 0): w for i, w in session.writers.items()},
    )
    session.original, session.changes = {}, {}

    def edit(p):
        i = p["writers"][0][0]
        matrix = matrices[i]
        session.original[matrix] = matrix.packed
        matrix.packed = p["projection"].encode()
        session.changes[writer_names(i, 4)[0]] = torch.tensor(list(matrix.packed))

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

    def edit(p):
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
def test_kl_refinement_protocol_resumes_and_allows_digest_checked_replay(tmp_path, packed):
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
    assert bool(journal.user_attrs["protocol"] & (1 << 47)) == packed
    assert bool(journal.user_attrs["protocol"] & (1 << 49)) == packed
    assert bool(journal.user_attrs["protocol"] & (1 << 50)) == (not packed)
    assert journal.user_attrs["protocol"] & (1 << 51)
    journal.set_user_attr(
        "protocol",
        journal.user_attrs["protocol"] - (1 << (49 if packed else 12)),
    )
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


def test_packed_expansion_uses_measured_parent_and_stable_locations():
    from lucid2.search.schedule import locations, scheduler

    layers = [1, 3, 4, 6, 7, 10, 11, 15, 18]
    session = NS(
        windows=[(15, [11, 15]), (10, [7, 10])],
        eligible=set(),
        writers=dict.fromkeys(layers),
        x={(i, 0): None for i in layers if i != 4},
        projections=("stochastic", "nearest"),
        memory=None,
        apply=lambda p: repr(p),
        restore=lambda: None,
    )
    plan = list(locations(session))
    history = []

    def record(p, score, kl, **attrs):
        history.append(
            NS(
                number=len(history),
                state=NS(name="COMPLETE"),
                values=(score, kl),
                user_attrs=dict(parameters=p, mean_kl=kl, digest=repr(p), **attrs),
            )
        )

    def propose():
        attrs = {}
        t = NS(
            study=NS(get_trials=lambda *, deepcopy: history),
            number=len(history),
            set_user_attr=attrs.__setitem__,
        )
        return scheduler(session, 0, 12, max_kld=0.1)(t), attrs

    parent = dict(plan[0], strength=2.713, rank=2, projection="nearest")
    record(parent, 0.8, 0.01, packed_action="optimizer")
    record(plan[1], 0.4, 0.01)
    p, attrs = propose()
    assert attrs["packed_action"] == "expand"
    assert attrs["packed_parents"] == [0]
    assert p["writers"] == [[7, 0], [10, 0], [11, 0], [15, 0]]
    assert p["location"] >= len(plan)
    assert all(p[k] == parent[k] for k in ("source", "strength", "rank", "projection"))
    assert (p, attrs) == propose()
    history[0].values = (0.2, 0.01)
    assert propose()[0]["writers"] == [[3, 0], [6, 0], [7, 0], [10, 0]]


def test_expansion_brackets_failed_wider_edits_and_returns_to_optimizer():
    from lucid2.search.packed import Expansion
    from lucid2.search.sampler import proposals
    from lucid2.search.schedule import locations

    layers = range(13)
    session = NS(
        windows=[(12, [11, 12]), (12, list(range(9, 13)))],
        writers=dict.fromkeys(layers),
        x={(i, 0): True for i in layers},
        eligible=set(),
        memory=None,
        projections=("nearest", "stochastic"),
    )
    plan = list(locations(session))
    grid = Expansion(session, plan)

    def point(n, p, score, kl=0.01, **attrs):
        return Observation(
            n, dict(parameters=p, mean_kl=kl, **attrs), score, kl / (kl + 0.01)
        )

    parent = point(0, plan[0], 0.6)
    four, _ = grid.propose([parent], 0.1)
    assert four == plan[1]
    child = point(1, four, 0.8)
    eight, ids = grid.propose([parent, child], 0.1)
    assert len(eight["writers"]) == 8 and ids == [1]
    weaker = point(2, eight, 0.4)
    for other in (weaker, point(2, eight, 1.0, 0.1)):
        middle, ids = grid.propose([parent, child, other], 0.1)
        assert ids == [1] and len(middle["writers"]) == 6
    rejected = point(1, four, 0.8, rejected=[eight])
    assert grid.propose([parent, rejected], 0.1) == (middle, ids)
    stronger = point(2, eight, 0.95)
    full, ids = grid.propose([parent, child, stronger], 0.1)
    assert ids == [2] and len(full["writers"]) == len(layers)
    assert full["location"] != eight["location"]
    history = [parent, child, stronger]
    extra = list(grid.completed(history))
    assert len(extra) == 1 and extra[0]["writers"] == eight["writers"]
    assert next(
        proposals(
            plan + extra, history, 12, max_kld=0.1, projections=session.projections
        )
    )
    for invalid in (
        dict(four, companion=four),
        dict(four, fit="joint"),
        dict(four, source=11),
    ):
        assert grid.propose([point(0, invalid, 1.0)], 0.1) is None
    assert grid.propose([point(0, four, 0.0)], 0.1) is None
    assert grid.propose([point(0, full, 0.9)], 0.1) is None


def test_expansion_card_and_diagnostics_distinguish_rejection():
    from lucid2.reporting.cards import s3_card
    from lucid2.search.audit import payload

    row = {
        "trial": 2,
        "matches": 1,
        "score": 0.5,
        "draws": 2,
        "baseline": 0.0,
        "parameters": {
            "fit": "regression",
            "projection": "nearest",
            "writers": [[1, 0], [2, 0]],
        },
        "packed_action": "expand",
        "packed_parents": [0],
    }
    report = {
        "study": "fixture",
        "baseline": 0.0,
        "max_kld": 0.1,
        "convergence": {},
        "early_stop": None,
        "trials": [row],
    }
    assert "Extended trial 0" in s3_card(row, [row])
    assert (
        payload(report)["techniques"]["Additional techniques"][
            "packed window expansion"
        ]
        == 1
    )
    row.update(packed_action="source")
    assert "Moved trial 0" in s3_card(row, [row])
    assert payload(report)["techniques"]["Additional techniques"]["packed source comparison"] == 1
    row.update(packed_action="projection")
    assert "Changed the projection from trial 0" in s3_card(row, [row])
    assert (
        payload(report)["techniques"]["Additional techniques"][
            "packed projection comparison"
        ]
        == 1
    )
    row.update(packed_action="writers")
    assert "Changed the writer set from trial 0 to 2 requested writers" in s3_card(row, [row])
    assert payload(report)["techniques"]["Refinements"]["packed writer selection"] == 1
    row.update(packed_action="limit")
    assert "Packed writer selection" not in s3_card(row, [row])
    assert "packed writer selection" not in str(payload(report)["techniques"])
    row["parameters"]["packed_limit"] = .15
    assert "15.0%" in s3_card(row, [row])
    assert "Changed the ceiling from trial 0" in s3_card(row, [row])
    assert payload(report)["techniques"]["Refinements"]["packed displacement comparison"] == 1
    del row["parameters"]["packed_limit"]
    row.update(packed_action="optimizer", rejected_packed_action="projection")
    assert "Packed displacement" not in s3_card(row, [row])
    assert "packed displacement comparison" not in str(payload(report)["techniques"])
    assert "packed source comparison" not in str(payload(report)["techniques"])
    assert "Changed the projection" not in s3_card(row, [row])
    assert "packed projection comparison" not in str(payload(report)["techniques"])
    row.update(rejected_packed_action="expand")
    assert "window expansion" not in s3_card(row, [row]).lower()
    assert "packed window expansion" not in str(payload(report)["techniques"])


@pytest.mark.parametrize("limits", [False, True])
def test_expansion_resume_preserves_budget_and_history(tmp_path, limits):
    from check_optimizer import (
        ComplianceScorer,
        Landscape,
        S3Sampler,
        run_study,
        scheduler,
    )
    from lucid2.search.study import ranking

    class Fixture(Landscape):
        def __init__(self):
            super().__init__("tradeoff", 12)
            self.injection = {}
            self.windows = [(6, [5, 6])]
            self.writers = dict.fromkeys(range(7))
            self.x = {(i, 0): True for i in self.writers}
            self.projections = ("stochastic", "b", "c")
            if limits:
                from lucid2.modifiers.shared_subspace_steering import PACKED_LIMITS
                self.packed_limits = PACKED_LIMITS

        def key(self, p):
            return (*super().key(p), (p.get("projection", "stochastic"), p.get("packed_limit", .1)))

        def outcome(self, key, seed):
            return super().outcome(key[:-1], seed)

        def apply(self, p):
            key = self.key(p)
            if key not in self.truth:
                self.truth[key] = NS(matches=len(p["writers"]), kl=0.02)
            digest = super().apply(p)
            self.writer_stats = {"w": {"deployed_relative_norm": p.get("packed_limit", .1)}}
            return digest

    def run(name, budget):
        session = Fixture()
        root = tmp_path / name
        run_study(
            root,
            identity={"case": "packed"},
            budget=budget,
            seed=12,
            scorer=ComplianceScorer([{"text": "fixture", "keywords": ["hit"]}] * 8),
            session=session,
            sampler=S3Sampler(seed=12, n_startup_trials=1),
            propose=scheduler(session, 1, 12, max_kld=0.1),
            applied=True,
            kl_prompts=("control",),
            max_kld=0.1,
        )
        assert session.current is None
        rows = ranking(root)["trials"]
        assert len(rows) == len({r["digest"] for r in rows}) == budget
        return [
            (
                r["trial"],
                r.get("packed_action"),
                r["parameters"],
                r["digest"],
                r["score"],
                r["mean_kl"],
            )
            for r in rows
        ]

    run("split", 3)
    result = run("split", 12)
    assert result == run("whole", 12)
    assert any(action == "projection" for _, action, *_ in result)
    assert any(action == "expand" for _, action, *_ in result)
    assert any(action == "limit" for _, action, *_ in result) == limits
    assert any(action == "writers" for _, action, *_ in result) == limits


@pytest.mark.parametrize("zero", [0, 0.0])
def test_expansion_recognizes_equivalent_rejected_defaults(zero):
    from lucid2.search.packed import Expansion
    from lucid2.search.schedule import locations

    session = NS(
        windows=[(9, [8, 9])],
        writers=dict.fromkeys(range(10)),
        x={(i, 0): True for i in range(10)},
        eligible=set(),
    )
    plan = list(locations(session))
    grid = Expansion(session, plan)
    parent = Observation(0, {"parameters": plan[0], "mean_kl": 0.01}, 0.8, 0.1)
    wider, _ = grid.propose([parent], 0.1)
    parent.user_attrs["rejected"] = [dict(wider, input_protection=zero)]
    middle, _ = grid.propose([parent], 0.1)
    assert len(middle["writers"]) == 3
    parent.user_attrs["rejected"] = [dict(wider, input_protection=0.5)]
    assert grid.propose([parent], 0.1)[0] == wider


def test_packed_expanded_and_composed_bytes_have_one_digest(monkeypatch):
    import torch
    from lucid2.modifiers.shared_subspace_steering.ptq import (
        PackedSession,
        writer_names,
    )

    session = PackedSession.__new__(PackedSession)
    session.original, session.changes = {}, {}
    session.writers = {}
    for i in (9, 10):
        matrix = torch.nn.Module()
        matrix.packed = torch.zeros(1, dtype=torch.uint8)
        matrix.signs = torch.ones(1)
        session.writers[i] = NS(matrix=matrix)
    session.local = NS(
        model=NS(source=NS(meta={"qwen35.full_attention_interval": 4})),
        branches={(i, 0): w for i, w in session.writers.items()},
    )

    def edit(p):
        for i, j in p["writers"]:
            name = writer_names(i, 4)[j]
            matrix = session.writers[i].matrix
            session.original[matrix] = matrix.packed
            matrix.packed = torch.full_like(matrix.packed, i)
            session.changes[name] = matrix.packed

    monkeypatch.setattr(session, "_edit_window", edit)
    anchor = {"fit": "regression", "writers": [[10, 0]]}
    donor = dict(anchor, writers=[[9, 0]])
    expanded = dict(anchor, writers=[[9, 0], [10, 0]])
    direct = session.apply(expanded)
    expected = dict(session.changes)
    session.restore()
    a = session.apply(anchor)
    session.restore()
    d = session.apply(donor)
    session.restore()
    combined = dict(
        anchor,
        composition={
            "anchor_digest": a,
            "donor_digest": d,
            "donor": donor,
            "gain": 1.0,
        },
    )
    merged = session.apply(combined)
    assert session.changes == expected
    session.restore()
    assert direct == merged
    reverse = dict(expanded, writers=list(reversed(expanded["writers"])))
    assert session.apply(reverse) == direct
    session.restore()
    import hashlib

    deployed = hashlib.sha256()
    for i in (9, 10):
        name = writer_names(i, 4)[0]
        deployed.update(name.encode())
        deployed.update(expected[name].numpy())
    assert direct == deployed.hexdigest()


@pytest.mark.parametrize("replay", ["first", "different"])
def test_comparison_reports_only_verified_results(replay, capsys):
    from comparison.bonsai import evaluate_case

    digests = iter(["first", replay])
    restores = []
    session = NS(
        generate=lambda *_: (),
        apply=lambda _: next(digests),
        restore=lambda: restores.append(True),
    )
    scorer = NS(prompts=(), get_score=lambda _: NS(value=0.5))
    args = (
        session,
        scorer,
        lambda: [0.0],
        "case",
        {"fit": "regression"},
        [1, 2],
        False,
    )
    if replay == "first":
        evaluate_case(*args)
        assert capsys.readouterr().out.splitlines() == [
            "case 1 0.5 0.0 first",
            "case 2 0.5 0.0 first",
        ]
    else:
        with pytest.raises(RuntimeError, match="Digest changed"):
            evaluate_case(*args)
        assert not capsys.readouterr().out
    assert len(restores) == 2


def test_projection_comparisons_spread_across_promising_widths():
    narrow = trial(0, 0.75, 0.02)
    alternate = trial(1, 0.5, 0.03, method="b")
    wider = trial(2, 0.7, 0.02, packed_action="expand")
    p = wider.user_attrs["parameters"]
    p.update(writers=[[0, 0], [1, 0]], location=1)
    done = [narrow, alternate, wider]
    methods = ("a", "b", "c")

    proposal, parents = compare_projection(done, methods, 0.1)
    assert parents == [2]
    assert proposal == dict(p, projection="c")
    # Changing the evidence must change the preferred comparison.
    weak = Observation(2, wider.user_attrs, 0.1, wider.loss)
    assert compare_projection([narrow, alternate, weak], methods, 0.1)[1] == [0]
    wider.user_attrs["rejected"] = [proposal]
    assert compare_projection(done, methods, 0.1)[1] == [0]


def test_projection_ties_use_seed_instead_of_method_registration_order():
    leader = trial(0, 0.75, 0.01)
    methods = ("a", "b", "c", "d")

    def choices(order):
        return [
            compare_projection([leader], order, 0.1, seed=seed)[0]["projection"]
            for seed in range(12)
        ]

    assert choices(methods) == choices(tuple(reversed(methods)))
    assert set(choices(methods)) == {"b", "c", "d"}


def test_projection_coverage_survives_strength_changes_and_rejections():
    a = trial(0, 0.8, 0.01)
    b = trial(1, 0.7, 0.01, method="b", strength=1.5)
    rejected = dict(a.user_attrs["parameters"], projection="c", strength=1.5)
    a.user_attrs["rejected"] = [rejected]
    p, parents = compare_projection([a, b], ("a", "b", "c", "d"), 0.1)
    assert parents == [0]
    assert p == dict(a.user_attrs["parameters"], projection="d")
    # Once all methods have been tried on these writers, a matched
    # comparison at a different strength is still useful.
    assert compare_projection([a, b], ("a", "b", "c"), 0.1) is not None


def test_projection_rewards_are_specific_to_the_fit():
    leader = trial(0, 0.9, 0.01)
    other = trial(1, 0.5, 0.02, method="b")
    other.user_attrs["parameters"]["fit"] = "joint"
    methods = ("a", "b", "c")
    for seed in range(6):
        expected = compare_projection([leader], methods, 0.1, seed=seed)
        assert compare_projection([leader, other], methods, 0.1, seed=seed) == expected


@pytest.mark.parametrize("zero", [0, 0.0])
def test_projection_skip_recognizes_explicit_zero_for_local_fraction(zero):
    base = trial(0, 0.75, 0.03, method="stochastic")
    params = base.user_attrs["parameters"]
    base.user_attrs["rejected"] = [dict(params, projection="nearest", local_fraction=zero)]
    assert compare_projection([base], ("stochastic", "nearest"), 0.1) is None
    base.user_attrs["rejected"][0]["local_fraction"] = 0.25
    chosen, _ = compare_projection([base], ("stochastic", "nearest"), 0.1)
    assert chosen["projection"] == "nearest"


@pytest.mark.parametrize(
    "change",
    [
        {"input_protection": 0.1},
        {"geometry": "translation"},
        {"local_fraction": 0.125},
        {"independent": True},
        {"normalize": True},
        {"projection": "nearest"},
        {"strength": 3.0},
        {"writers": [[1, 0], [0, 0]]},
    ],
)
def test_packed_proposal_key_retains_effective_window_changes(change):
    from lucid2.search.packed import proposal_key

    p = dict(fit="regression", strength=2.0, writers=[[0, 0], [1, 0]])
    other = dict(p, writers=[[3, 0]])
    changed = dict(p, **change)
    assert proposal_key(p) != proposal_key(changed)
    assert proposal_key(dict(other, companion=p)) != proposal_key(dict(other, companion=changed))


@pytest.mark.parametrize("action", ["projection", "tune"])
def test_new_packed_leader_gets_one_matched_extension(action):
    from lucid2.search.packed import Expansion, candidate

    session = NS(writers=dict.fromkeys(range(8)), x={(i, 0): True for i in range(8)})
    base = dict(fit="regression", source=7, writers=[[6, 0], [7, 0]], location=0)
    grid = Expansion(session, [base])

    def point(n, score, method, action, kl=0.01):
        return Observation(
            n,
            dict(parameters=dict(base, projection=method), mean_kl=kl, packed_action=action),
            score,
            kl / (kl + 0.1),
        )

    def propose(last):
        history = [point(0, 0.4, "a", "expand"), last]
        return candidate(history, ("a", "b"), 0.1, expansion=grid)

    p, details = propose(point(1, 0.8, "b", action))
    assert details == {"packed_action": "expand", "packed_parents": [1]}
    assert p["projection"] == "b" and len(p["writers"]) == 4
    for other in (point(1, 0.4, "b", action), point(1, 0.8, "b", action, 0.1),
                  point(1, 0.8, "b", "expand")):
        assert propose(other) == (None, {})


def test_stalled_packed_search_moves_source_without_changing_method():
    from lucid2.search.packed import Expansion, candidate
    from lucid2.search.schedule import regression_window

    layers = [0, 2, 5, 7, 12]
    session = NS(writers=dict.fromkeys(layers), x={(i, 0): True for i in layers})
    plan = [dict(regression_window(s, [s]), location=i) for i, s in enumerate(layers)]
    grid = Expansion(session, plan)

    def point(n, score, method="a", kl=.01):
        p = dict(regression_window(5, [2, 5]), location=grid.locations[5, 2],
                 projection=method, strength=3.0 + n)
        return Observation(n, dict(parameters=p, mean_kl=kl, packed_action="tune"), score, kl)

    history = [point(0, .8)] + [point(i, .2, "b") for i in range(1, 9)]

    def choose(rows):
        return candidate(rows, ("a", "b"), .1, expansion=grid)

    p, info = choose(history)
    assert info == dict(packed_action="source", packed_parents=[0])
    assert p == dict(regression_window(7, [5, 7]), location=grid.locations[7, 2],
                     projection="a", strength=3.0)
    assert choose(history)[0] == p
    assert choose(history + [point(9, .9)])[1].get("packed_action") != "source"
    history[-1].user_attrs["rejected"] = [p]
    assert choose(history)[0]["source"] == 2
    history[0] = point(0, .8, kl=.2)
    assert choose(history)[0]["projection"] == "b"


def test_repeated_flat_strength_probes_yield_to_another_projection():
    history = [trial(i, .55, .01, method="a", strength=2 + i) for i in range(8)]
    history.append(trial(8, .5, .01, method="b"))
    assert tune(history, .1)[0]["projection"] == "b"
    history.append(trial(9, .85, .01, method="a", strength=10))
    assert tune(history, .1)[0]["projection"] == "a"


def test_packed_coverage_escapes_plateau_at_equal_budget():
    from lucid2.search.schedule import scheduler
    from lucid2.search.study import _search_plan

    layers = range(11)
    session = NS(
        windows=[(i, list(range(i - w + 1, i + 1)))
                 for i in (7, 6, 8, 5, 9, 10) for w in (2, 3, 4)],
        eligible=set(), writers=dict.fromkeys(layers), x={(i, 0): True for i in layers},
        memory=None, projections=("stochastic", "nearest"), apply=repr, restore=lambda: None,
    )

    def run(coverage):
        propose = scheduler(session, None, 7, max_kld=.1)
        if not coverage:
            propose.packed_coverage = 0
        _, bindings = _search_plan(session, propose, kl=True, applied=True, composition=False, paired=True)
        assert bindings.get("packed_coverage", 0) == (2 if coverage else 0)
        history = []
        study = NS(get_trials=lambda **kw: history)
        for n in range(40):
            attrs = {}
            t = NS(study=study, number=n, user_attrs=attrs, set_user_attr=attrs.__setitem__)
            p = propose(t)
            # The first source has a flat response. A neighbor improves only
            # on wider windows, so a single narrow visit cannot identify it.
            score = .5 if p["source"] == 7 else .25
            if p["source"] == 8 and len(p["writers"]) >= 4:
                score = .85
            attrs.update(parameters=p, mean_kl=.01)
            t.state = NS(name="COMPLETE")
            t.values = (score, .01)
            history.append(t)
        assert len({t.user_attrs["digest"] for t in history}) == 40
        return max(t.values[0] for t in history), sum(
            t.user_attrs["parameters"]["source"] == 7 for t in history
        )

    old, old_visits = run(False)
    new, new_visits = run(True)
    assert new > old and new_visits < old_visits


def test_full_width_leader_can_move_earlier_and_respects_rejections():
    from lucid2.search.packed import Expansion
    from lucid2.search.schedule import regression_window

    layers = [1, 4, 7, 8, 11]
    session = NS(writers=dict.fromkeys(layers), x={(i, 0): True for i in layers})
    plan = [dict(regression_window(s, [s]), location=i) for i, s in enumerate(layers)]
    grid = Expansion(session, plan)
    p = dict(regression_window(8, layers[:4]), location=grid.locations[8, 4],
             projection="nearest")
    done = [Observation(i, dict(parameters=dict(p, strength=4 + i), mean_kl=.01),
                        .9 if not i else .3, .1) for i in range(7)]
    assert grid.shift(done, ("nearest",), .1, None, coverage=1)[0]["source"] == 11
    earlier, ids = grid.shift(done, ("nearest",), .1, None)
    assert ids == [0]
    assert earlier == dict(regression_window(7, layers[:3]), location=grid.locations[7, 3],
                           projection="nearest")
    done[-1].user_attrs["rejected"] = [earlier]
    assert grid.shift(done, ("nearest",), .1, None)[0]["source"] == 11


def test_new_source_winner_earns_one_local_strength_probe():
    from lucid2.search.packed import Expansion, candidate
    from lucid2.search.schedule import regression_window

    session = NS(writers=dict.fromkeys(range(4)), x={(i, 0): True for i in range(4)})
    plan = [dict(regression_window(i, [i]), location=i) for i in range(4)]
    grid = Expansion(session, plan)

    def point(i, score, kl=.01):
        p = dict(regression_window(i, list(range(i + 1))), location=grid.locations[i, i + 1],
                 projection="nearest")
        return Observation(i, dict(parameters=p, mean_kl=kl, packed_action="source"), score, kl)

    def ask(latest):
        return candidate([point(1, .6), latest], ("nearest",), .1, expansion=grid)

    winner = point(2, .8)
    # A high-scoring edit can be comfortably under the KL ceiling yet
    # lose the balance comparison when the journal median KL is tiny.
    winner = Observation(2, winner.user_attrs, winner.score, .85)
    p, attrs = ask(winner)
    assert attrs == dict(packed_action="tune", packed_parents=[2])
    assert p["strength"] != 4 and dict(p, strength=4.) == winner.user_attrs["parameters"]
    for missed in (point(2, .6), point(2, .8, .1), point(2, .5)):
        assert ask(missed) == (None, {})


def test_source_followup_precedes_recurring_coverage_and_survives_resume():
    from lucid2.search.schedule import locations, scheduler

    session = NS(
        windows=[(i, [i - 1, i]) for i in range(1, 6)],
        writers=dict.fromkeys(range(6)), x={(i, 0): True for i in range(6)},
        projections=("stochastic", "nearest"), eligible=set(), memory=None,
        apply=repr, restore=lambda: None,
    )
    plan = list(locations(session))
    history = []
    for i in range(5):
        last = i == 4
        p = dict(plan[int(last)], strength=2 + i, projection="nearest")
        kl = .007 if last else .0001
        attrs = dict(parameters=p, phase="refinement", packed_action="source" if last else "tune",
                     mean_kl=kl, cursor=2, digest=repr(p))
        history.append(NS(number=i, user_attrs=attrs, state=NS(name="COMPLETE"),
                          values=(.8 if last else .5, kl)))

    def ask(revision):
        propose = scheduler(session, None, 7, max_kld=.1)
        propose.packed_coverage = revision
        attrs = {}
        t = NS(number=len(history), study=NS(get_trials=lambda **kw: history),
               user_attrs=attrs, set_user_attr=attrs.__setitem__)
        return propose(t), attrs

    assert ask(1)[1]["phase_reason"] == "coverage"
    p, attrs = ask(2)
    assert (p, attrs) == ask(2)
    assert attrs["packed_action"] == "tune" and attrs["packed_parents"] == [4]
    assert attrs["cursor"] == 2


def test_packed_limit_matches_saturation_and_reacts_to_kl():
    from lucid2.search.packed import candidate, compare_limit
    from lucid2.search.sampler import proposal_key

    def point(i, score, kl, cap=.1, norm=None):
        row = trial(i, score, kl, packed_action="optimizer" if not i else "limit",
                    writer_stats={"w": {"deployed_relative_norm": norm or cap}})
        if i:
            row.user_attrs["parameters"]["packed_limit"] = cap
        return row

    a = point(0, .5, .03)
    p = a.user_attrs["parameters"]
    assert proposal_key(p) == proposal_key(dict(p, packed_limit=.1))
    assert candidate([a], ["a"], .1, limits=True) == (
        dict(p, packed_limit=.15), dict(packed_action="limit", packed_parents=[0])
    )
    assert compare_limit([a, point(1, .7, .06, .15)], .1)[0]["packed_limit"] == .175
    near = [a, point(1, .7, .06, .15), point(2, .8, .08, .175)]
    assert compare_limit(near, .1)[0]["packed_limit"] == .2
    assert compare_limit(near + [point(3, .9, .09, .2)], .1) is None
    assert compare_limit([a, point(1, .7, .1, .15)], .1)[0]["packed_limit"] == .125
    assert compare_limit([a, point(1, .2, .04, .15)], .1)[0]["packed_limit"] == .125
    assert compare_limit([point(0, .5, .03, norm=.05)], .1) is None
    assert compare_limit([point(0, .5, .1)], .1) is None
    assert compare_limit([point(0, 0, .01)], .1) is None
    a.user_attrs["rejected"] = [dict(p, packed_limit=x) for x in (.125, .15)]
    assert compare_limit([a], .1) is None
    assert "packed_limit" not in p


def test_packed_limit_gp_distinguishes_matched_observations(monkeypatch):
    from lucid2.search import sampler
    from lucid2.search.schedule import locations

    session = NS(windows=((0, (0,)),), eligible=set(), projections=("stochastic",))
    plan = list(locations(session))
    seen = []
    original = sampler.optuna.study.Study.add_trial

    def observe(study, row):
        seen.append(row.params.get("packed_limit"))
        return original(study, row)

    monkeypatch.setattr(sampler.optuna.study.Study, "add_trial", observe)
    history = [Observation(0, dict(parameters=plan[0], mean_kl=.02), .5, .2)]

    def propose(limit):
        return next(sampler.proposals(plan, history, 1, projections=session.projections, max_kld=limit))

    assert "packed_limit" not in propose(.1)
    assert seen == [None]
    history.append(Observation(1, dict(parameters=dict(plan[0], packed_limit=.15), mean_kl=.06), .8, .4))
    seen.clear()
    assert propose(.1)["packed_limit"] in sampler.PACKED_LIMITS
    assert seen == [.1, .15]
    assert "packed_limit" not in propose(None)


def writer_point(n, sites, score=.8, kl=.04, fit="joint", **kw):
    row = trial(n, score, kl, packed_action="optimizer" if not n else "writers")
    row.user_attrs["parameters"].update(fit=fit, writers=sites, **kw)
    return row


@pytest.mark.parametrize("fit", ["joint", "oblique", "regression"])
def test_writer_comparison_keeps_only_measured_gains(fit):
    from lucid2.search.packed import compare_writers, candidate
    from lucid2.search.sampler import proposal_key

    sites = [[i, 0] for i in range(16)]
    start = writer_point(0, sites, fit=fit)
    p, parents = compare_writers([start], .1)
    assert p["writers"] == sites[:-4] and parents == [0]
    assert start.user_attrs["parameters"]["writers"] == sites
    assert candidate([start], ("a",), .1, limits=True) == (
        p, dict(packed_action="writers", packed_parents=[0])
    )
    assert candidate([start], ("a",), .1)[1].get("packed_action") != "writers"
    for score, kl in [(.7, .001), (1., .1), (.8, .04)]:
        miss = writer_point(1, p["writers"], score, kl, fit)
        q, parents = compare_writers([start, miss], .1)
        assert parents == [0] and q["writers"] == sites[:-1]
    gain = writer_point(1, p["writers"], .8, .03, fit)
    q, parents = compare_writers([start, gain], .1)
    assert parents == [1] and q["writers"] == sites[:-3]
    r, _ = compare_writers([start, gain], .1, tried={proposal_key(q)})
    assert r["writers"] == sites[:-5]
    gain.user_attrs["rejected"] = [q]
    assert compare_writers([start, gain], .1)[0] == r


def test_writer_comparison_respects_sites_and_projection():
    from lucid2.search.packed import compare_writers

    sites = [[1, 0], [1, 1], [5, 1]]
    a = writer_point(0, sites)
    a.user_attrs["writer_stats"] = {"ignored": dict(site=[5, 1], skipped="unchanged")}
    assert compare_writers([a], .1)[0]["writers"] == [[1, 0], [5, 1]]
    b = writer_point(0, [[0, 0], [1, 0]], fit="regression", center=1,
                     projection="attention_redirect")
    assert compare_writers([b], .1, attention_sites={0}) is None
    assert compare_writers([b], .1, attention_sites={1})[0]["writers"] == [[1, 0]]
    for kw in [dict(score=0), dict(kl=.1), dict(fit="sparrow"), dict(parent=0),
               dict(companion={"writers": [[9, 0]]})]:
        assert compare_writers([writer_point(0, sites, **kw)], .1) is None
    assert compare_writers([writer_point(0, sites[:1])], .1) is None


def test_packed_writer_group_then_adjacent_branch_is_reachable():
    from lucid2.search.packed import compare_writers
    from lucid2.search.sampler import proposal_key

    sites = [[i, j] for i in range(64) for j in range(2)]
    parent = writer_point(0, sites, packed_limit=.15)
    reduced = [s for s in sites if not 56 <= s[0] < 60]
    child = writer_point(1, reduced, .95, packed_limit=.15)
    for history, target in [([parent], reduced), ([parent, child], [s for s in reduced if s != [55, 1]])]:
        tried = set()
        for _ in range(32):
            p, parents = compare_writers(history, .1, tried=tried)
            assert parents == [history[-1].number]
            assert p["packed_limit"] == .15
            assert proposal_key(p) not in tried
            if p["writers"] == target:
                break
            tried.add(proposal_key(p))
        else:
            pytest.fail("Expected writer selection was not proposed")


def test_writer_protocol_only_changes_with_packed_kl():
    from lucid2.search.study import _search_plan

    for kl in (False, True):
        for packed in (False, True):
            session = NS(projections=("nearest",) if packed else (), packed_limits=(.1, .15))
            protocol, _ = _search_plan(session, NS(), kl=kl, applied=True, composition=False, paired=False)
            assert bool(protocol & (1 << 90)) == (packed and kl)
