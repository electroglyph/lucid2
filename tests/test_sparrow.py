# SPDX-License-Identifier: Apache-2.0
"""Deterministic tensor fixtures for the optional token-level fit."""

from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
from lucid2.modifiers.shared_subspace_steering import engine, sparrow
from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit
from lucid2.search.runner import Settings
from lucid2.search.schedule import locations, scheduler


@pytest.mark.parametrize("streams", [1, 3])
@pytest.mark.parametrize("n,width", [(7, 12), (13, 5)])
def test_backfit_matches_independent_dense_solve(streams, n, width):
    torch.manual_seed(283)
    axis = torch.randn(streams, 6, dtype=torch.double)
    axis /= axis.norm()
    shift = torch.randn(n, dtype=torch.double)
    ref = torch.arange(n) < 3
    inputs = {}
    for i in range(2):
        z = torch.randn(n, width, dtype=torch.double)
        z[:, 1] = z[:, 0]
        a = torch.randn(n, streams, dtype=torch.double)
        a[0] = 0
        inputs[i] = z, a, a * (0.5 if i == 0 else 1)
    p = {
        "writers": [[1, 0], [0, 0]],
        "reference_weight": 7.0,
        "ridge": 0.01,
        "passes": 2,
    }
    factors, reduced = sparrow.backfit(shift, ref, inputs.get, p)
    target = 2.5 * shift[:, None, None] * axis
    updates = {}
    contributions = {}
    for _ in range(2):
        for i in (1, 0):
            z, raw, a = inputs[i]
            residual = target - contributions.get(1 - i, 0)
            y = torch.einsum("ns,nsh->nh", a, residual) / a.square().sum(
                1, keepdim=True
            ).clamp_min(1e-6)
            w = torch.diag(
                torch.where(ref, 7.0, 1.0) * raw.square().sum(1).clamp_min(1e-6)
            )
            gram = z.T @ w @ z
            penalty = 0.01 * gram.trace() / width
            updates[i] = torch.linalg.solve(
                gram + torch.eye(width, dtype=torch.double) * penalty, z.T @ w @ y
            )
            contributions[i] = torch.einsum("ns,nh->nsh", a, z @ updates[i])
    for i, update in updates.items():
        torch.testing.assert_close(
            2.5 * factors[i] @ axis, update, atol=1e-10, rtol=1e-10
        )
    torch.testing.assert_close(
        2.5 * reduced @ axis, target - sum(contributions.values())
    )


def test_gate_and_invalid_inputs():
    p = torch.tensor([-1.0, 0.0, 0.5, 1.0])
    assert sparrow.request(p, 0, 2, 0.25).tolist() == [0, 0, 0, -1]
    assert torch.equal(sparrow.request(p, 0, 2, 0), -p)
    with pytest.raises(IneligibleFit):
        sparrow.request(p, 0, 2, 1)
    with pytest.raises(IneligibleFit):
        sparrow.axis_and_target(p[None], p[None])
    with pytest.raises(IneligibleFit):
        sparrow.ridge(torch.zeros(2, 3), p[:2, None], torch.ones(2), 0.1)


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = torch.nn.Module()
        self.self_attn.o_proj = torch.nn.Linear(4, 4, bias=False)

    def forward(self, x):
        return x + self.self_attn.o_proj(x)


def fixture(monkeypatch, padding="left", batch_size=2, enabled=True, *, depth=2):
    torch.manual_seed(9)
    model = torch.nn.Sequential(*(Block() for _ in range(depth)))
    model.save_pretrained = lambda path: torch.save(model.state_dict(), path / "state")
    calls = []
    settings = Settings(sparrow=enabled, reasoning_calibration=False)

    def batch(rows):
        seq = [torch.arange(1, int(row.user) + 1) for row in rows]
        ids = torch.nn.utils.rnn.pad_sequence(
            seq, batch_first=True, padding_side=padding
        )
        return {"input_ids": ids, "attention_mask": ids.ne(0)}

    def forward(rows):
        calls.append(len(rows))
        ids = batch(rows)["input_ids"].float()
        return model(torch.stack((ids, ids.sin(), ids.square(), ids.cos()), -1))

    local = NS(
        settings=settings,
        model=model,
        batch=batch,
        get_logits=forward,
        get_layers=lambda: model,
        batch_size=batch_size,
        calls=calls,
        tokenizer=NS(save_pretrained=lambda path: None),
    )
    monkeypatch.setattr(
        engine.scan, "measure", lambda *a: {i: {0: {"kind": "clean"}} for i in range(depth)}
    )
    return engine.Session(local, ["1", "2", "2"], ["3", "5", "4"])


def params(s):
    return next(
        p for p in locations(s) if p["fit"] == "sparrow" and len(p["writers"]) == 2
    )


def test_session_restore_replay_export_and_cache(monkeypatch, tmp_path):
    from lucid2.search.replay import replay

    s = fixture(monkeypatch)
    p = params(s)
    stock = {k: v.clone() for k, v in s.local.model.state_dict().items()}
    calls = len(s.local.calls)
    digest = s.apply(p)
    assert digest and len(s.local.calls) == calls + 3
    stats = s.writer_stats["1.0"]
    assert s.sparrow_stats["positions"] == 17
    assert stats["rank"] == 1
    saved = {k: v.clone() for k, v in s.local.model.state_dict().items()}
    assert any(not torch.equal(v, stock[k]) for k, v in saved.items())
    s.save(tmp_path)
    clone = torch.nn.Sequential(Block(), Block())
    clone.load_state_dict(torch.load(tmp_path / "state", weights_only=True))
    for k, v in clone.state_dict().items():
        assert torch.equal(v, saved[k])
    s.restore()
    for k, v in s.local.model.state_dict().items():
        assert torch.equal(v, stock[k])
    s.apply(dict(p, strength=0.05))
    assert len(s.local.calls) == calls + 3
    s.restore()
    s.release_caches()
    monkeypatch.setattr(sparrow, "CACHE_BYTES", 1)
    assert replay(s, {"parameters": p, "writer_stats": s.writer_stats}) == digest
    s.restore()
    assert not any(
        m._forward_hooks or m._forward_pre_hooks for m in s.local.model.modules()
    )


def test_mask_alignment_and_sampling(monkeypatch):
    monkeypatch.setattr(sparrow, "MAX_ROWS", 12)
    results = []
    for padding, batch_size in [("left", 2), ("right", 3), ("left", 1)]:
        s = fixture(monkeypatch, padding, batch_size)
        p = dict(params(s), gate=0)
        axis, factors, stats = sparrow.prepare(s, p, {})
        results.append((axis, factors, stats["capture_digest"]))
    for axis, factors, digest in results[1:]:
        torch.testing.assert_close(axis, results[0][0])
        assert digest == results[0][2]
        for i, c in factors.items():
            torch.testing.assert_close(c, results[0][1][i], atol=2e-5, rtol=2e-5)


def test_dispatch_and_failure(monkeypatch):
    assert not any(
        p["fit"] == "sparrow" for p in locations(fixture(monkeypatch, enabled=False))
    )
    s = fixture(monkeypatch)
    p = params(s)
    with pytest.raises(ValueError):
        s.apply(dict(p, writers=list(reversed(p["writers"]))))
    stock = [w.clone() for w in s.local.model.parameters()]
    project = sparrow.projection

    def fail(prepared, i, *args):
        if i == 0:
            raise RuntimeError("second writer")
        return project(prepared, i, *args)

    monkeypatch.setattr(sparrow, "projection", fail)
    with pytest.raises(RuntimeError, match="second writer"):
        s.apply(p)
    assert not s.original
    assert all(torch.equal(w, v) for w, v in zip(stock, s.local.model.parameters()))


def test_search_and_reporting(monkeypatch):
    optuna = pytest.importorskip("optuna")
    from lucid2.reporting.cards import _method_lines
    from lucid2.reporting.techniques import trial_techniques
    from lucid2.search.sampler import proposals

    s = fixture(monkeypatch)
    propose = scheduler(s, 5, 13)
    assert propose.plan_counts["sparrow"] == 3
    study = optuna.create_study(direction="maximize")
    for _ in range(2):
        trial = study.ask()
        p = propose(trial)
        trial.set_user_attr("parameters", p)
        study.tell(trial, 0.5)
        s.restore()
    assert p["fit"] == "sparrow"
    assert "SPARROW" in "\n".join(
        _method_lines({"trial": 1, "parameters": p}, "Edit", [])
    )
    assert ("Additional techniques", "SPARROW gating") in set(
        trial_techniques({"parameters": p})
    )
    assert ("Additional techniques", "SPARROW gating") not in set(
        trial_techniques({"parameters": dict(p, gate=0)})
    )
    from lucid2.reporting.cards import s3_card

    row = dict(trial=1, parameters=dict(p, gate=0), baseline=0., matches=1, draws=2, score=0.5)
    assert "SPARROW budget" not in s3_card(row, [row])
    row["sparrow_trials"] = 3
    card = s3_card(row, [row])
    assert "3 attempts allocated for screening, 1 completed" in card
    assert "Distinct SPARROW windows screened** 1" in card
    assert "**Gate** disabled" in card
    for reason, label in (("cost_boundary", "cost-aware boundary probes"),
                          ("writer_explore", "writer probes"),
                          ("writer_neighbor", "neighbor probes"),
                          ("source_compare", "fixed-writer source comparisons")):
        heading = f"Completed SPARROW {label}**"
        assert heading not in card
        assert heading + " 1" in s3_card(row, [dict(row, phase_reason=reason)])
    assert "Completed SPARROW mixed branch comparisons" not in card
    assert "Completed SPARROW mixed branch comparisons** 1" in s3_card(
        row, [dict(row, phase_reason="boundary_mixed", sparrow_parent=0)]
    )
    assert "Completed SPARROW norm budget comparisons" not in card
    assert "Completed SPARROW norm budget comparisons** 1" in s3_card(
        row, [dict(row, phase_reason="window_limit", sparrow_parent=0)]
    )
    assert "Completed leader strength comparisons" not in card
    strength = dict(row, phase_reason="leader_strength", strength_parent=0)
    assert "Completed leader strength comparisons** 1" in s3_card(row, [strength])
    assert "Completed regression update limit comparisons" not in card
    probe = dict(row, phase_reason="regression_limit", regression_parent=0,
                 parameters=dict(fit="regression", update_limit=.43))
    assert "Completed regression update limit comparisons** 1" in s3_card(row, [probe])
    assert "Completed SPARROW gate comparisons" not in card
    assert "Completed SPARROW gate comparisons** 1" in s3_card(
        row, [dict(row, phase_reason="gate_pair", sparrow_parent=0)]
    )
    choices = [p for p in locations(s) if p["fit"] == "sparrow"]
    candidate = next(proposals(choices, study.trials, 15))
    assert s.apply(candidate)


def test_journal_resume_and_binding_identity(tmp_path, monkeypatch):
    pytest.importorskip("optuna")
    from lucid2.search.balance import Observation
    from lucid2.search.schedule import strength_step
    from lucid2.search.study import _open_study, _search_plan

    def run(path, count):
        s = fixture(monkeypatch)
        propose = scheduler(s, 2, 19, max_kld=0.1, sparrow_trials=3)
        path.mkdir(exist_ok=True)
        study = _open_study(path, directions=["maximize", "minimize"])
        for j in range(len(study.trials), count):
            trial = study.ask()
            trial.set_user_attr("sparrow_attempt", j % 2 == 0)
            p = propose(trial)
            trial.set_user_attr("parameters", p)
            if j == 2:
                assert trial.user_attrs["window_source"] == 1
                assert trial.user_attrs["phase_reason"] == "shared_window"
                assert trial.user_attrs["cursor"] == 1
                assert p["writers"] == [[1, 0]]
            trial.set_user_attr("mean_kl", 0.15 if j == 2 else 0.03)
            s.restore()
            study.tell(trial, [float(p["fit"] == "sparrow"), 0.15 if j == 2 else 0.03])
        return [
            (t.user_attrs["parameters"], t.user_attrs["digest"]) for t in study.trials
        ]

    run(tmp_path / "split", 2)
    split = run(tmp_path / "split", 6)
    assert split == run(tmp_path / "full", 6)
    assert [p["fit"] == "sparrow" for p, _ in split] == [True, False] * 3
    p = split[2][0]
    assert p["fit"] == "sparrow"
    high = Observation(1, {"parameters": p, "mean_kl": 0.15}, 1.0, 0.6)
    retry, parent = strength_step([high], 0.1)
    assert parent == 1 and 0 < retry["strength"] < p["strength"]

    def identity(enabled):
        s = fixture(monkeypatch, enabled=enabled)
        return _search_plan(
            s,
            scheduler(s, None, 1),
            kl=True,
            applied=True,
            composition=False,
            paired=False,
        )

    assert identity(True)[0] ^ identity(False)[0] == sum(
        1 << bit for bit in (54, 58, 59, 60, 61, 62, 71, 72, 73, 75, 78, 85, 87, 91, 93)
    )
    assert "sparrow_plan" in identity(True)[1]


def test_replay_rejects_changed_token_plan(monkeypatch):
    from lucid2.search.replay import replay

    s = fixture(monkeypatch)
    p = params(s)
    s.apply(p)
    row = {"parameters": p, "sparrow_stats": s.sparrow_stats}
    s.restore()
    monkeypatch.setattr(sparrow, "MAX_ROWS", 13)
    with pytest.raises(ValueError, match="capture"):
        replay(s, row)
    assert not s.original


def test_unavailable_paths_and_repeated_rows(monkeypatch):
    s = fixture(monkeypatch)
    p = params(s)
    s.visits[0, 0] = torch.empty(1)
    assert sparrow.sites(s) == (1,)
    s.specs[1][0]["kind"] = "norm"
    assert sparrow.sites(s) == ()
    # A gate-only change must invalidate the factors.
    s.apply(p)
    s.restore()
    calls = len(s.local.calls)
    prior = s._fit_cache["sparrow"]
    s.apply(dict(p, gate=0))
    assert len(s.local.calls) == calls and s._fit_cache["sparrow"] is not prior
    s.restore()
    with pytest.raises(ValueError, match="composition"):
        s.apply(dict(p, composition={"gain": 1.0}))
    s.release_caches()
    s.local.batch = lambda rows: {}
    with pytest.raises(IneligibleFit, match="mask"):
        s.apply(p)
    assert not s.original


def test_sparrow_clips_actual_norm_and_uses_reference_weight():
    torch.manual_seed(331)
    axis = torch.randn(3, 7)
    coeff = torch.randn(9, 3)
    stock = torch.randn(7, 9)
    basis, reduced, stats = sparrow.projection((axis, {1: coeff}, {}), 1, stock, 20)
    assert stats["clipped"]
    torch.testing.assert_close((basis @ reduced).norm(), 0.4 * stock.norm())
    features = torch.ones(3, 2)
    reach = torch.ones(3, 1)

    def fit(weight):
        factors, _ = sparrow.backfit(
            torch.tensor([0.0, 0.0, 1.0]),
            torch.tensor([True, True, False]),
            lambda i: (features, reach, reach),
            {
                "passes": 1,
                "reference_weight": weight,
                "writers": [[0, 0]],
                "ridge": 0.01,
            },
        )
        return factors[0].norm()

    assert fit(10.0) < fit(1.0)


def test_sparrow_measured_pointwise_norm(monkeypatch):
    s = fixture(monkeypatch)
    spec = s.specs[1][0]
    spec.update(kind="norm", pointwise=True, probed_ratio=0.5)
    assert 1 in sparrow.sites(s)
    spec["probed_ratio"] = float("nan")
    assert 1 not in sparrow.sites(s)
    spec.update(probed_ratio=0.1, pointwise=False)
    assert 1 not in sparrow.sites(s)
    spec.update(kind="depthwise_conv", pointwise=True)
    assert 1 not in sparrow.sites(s)


def test_normalized_sparrow_diagnostics_and_legacy_window(monkeypatch):
    from lucid2.reporting.cards import _method_lines
    from lucid2.search.replay import replay

    s = fixture(monkeypatch)
    p = params(s)
    s.specs[1][0].update(kind="norm", pointwise=True, probed_ratio=0.3)
    digest = s.apply(p)
    row = {"trial": 0, "parameters": p, "sparrow_stats": s.sparrow_stats}
    assert s.sparrow_stats["normalized_writers"] == [1]
    assert "token-local normalization** 1" in "\n".join(_method_lines(row, "Edit", []))
    s.restore()
    assert replay(s, row) == digest
    s.restore()
    legacy = dict(p, writers=[[0, 0]], passes=1)
    legacy.pop("clip_feedback")
    assert replay(s, {"parameters": legacy})
    assert "normalized_writers" not in s.sparrow_stats
    s.restore()
    with pytest.raises(ValueError, match="Invalid SPARROW"):
        sparrow.validate(s, dict(legacy, writers=[[1, 0]]))


def test_retry_last_token_only_capture(monkeypatch):
    s = fixture(monkeypatch)
    p = params(s)
    full = s.local.get_logits
    expected = s.apply(p)
    s.restore()
    s.release_caches()

    def trimmed(rows):
        return s.local.model(torch.ones(len(rows), 1, 4))

    s.local.get_logits = trimmed
    s.local.forward_all_tokens = full
    assert s.apply(p) == expected
    s.restore()
    s.release_caches()
    s.local.forward_all_tokens = trimmed
    with pytest.raises(IneligibleFit, match="misaligned"):
        s.apply(p)
    assert not s.original


def test_sparrow_count_and_unavailable_plan(monkeypatch):
    assert Settings(sparrow_trials=7).sparrow
    assert not Settings(sparrow=True, sparrow_trials=0).sparrow
    for invalid in (-1, True, 1.5):
        with pytest.raises(ValueError, match="sparrow_trials"):
            Settings(sparrow_trials=invalid)
    s = fixture(monkeypatch)
    assert scheduler(s, None, 1).shared_screening
    assert scheduler(s, None, 1).sparrow_trials == 0
    s.sparrow_sites = ()
    assert scheduler(s, None, 1, sparrow_trials=7).sparrow_trials == 0


@pytest.mark.parametrize("disjoint", [False, True])
def test_sparrow_additive_orders_and_replay(monkeypatch, tmp_path, disjoint):
    from lucid2.search.composition import _additive, _identity
    from lucid2.search.replay import replay

    s = fixture(monkeypatch)
    stock = {k: v.clone() for k, v in s.local.model.state_dict().items()}
    trials = []
    first = [[0, 0]] if disjoint else [[1, 0], [0, 0]]
    for i, sites in enumerate((first, [[1, 0]])):
        p = next(q for q in locations(s) if q["fit"] == "sparrow" and q["writers"] == sites)
        d = s.apply(p)
        trials.append(NS(number=i, values=(1 - i / 10, .01),
                         user_attrs=dict(parameters=p, digest=d, sparrow_stats=s.sparrow_stats)))
        s.restore()
    choices = list(_additive(trials, [{"trial": 0, "matches": 10}], .1))
    assert len({_identity(p["composition"]) for p in choices}) == len(choices)
    assert {(p["composition"]["anchor_trial"], p["composition"]["gain"]) for p in choices} >= {
        (i, gain) for i in (0, 1) for gain in (.125, .25, .5)
    }
    if disjoint:
        assert choices[1]["composition"]["disjoint"]
        assert choices[1]["composition"]["gain"] == 1.
    else:
        assert all("disjoint" not in p["composition"] for p in choices)
    for p in choices:
        digest = s.apply(p)
        assert digest
        s.restore()
        assert replay(s, {"parameters": p}) == digest
        s.restore()
        assert all(torch.equal(v, stock[k]) for k, v in s.local.model.state_dict().items())
    with pytest.raises(ValueError, match="capture"):
        replay(s, {"parameters": choices[0], "donor_sparrow_stats": {"capture_digest": "changed"}})
    assert not s.original
    selected = choices[1 if disjoint else 0]
    s.apply(selected)
    from lucid2.reporting.cards import _method_lines
    card = "\n".join(_method_lines(dict(
        trial=2, parameters=selected, sparrow_stats=s.sparrow_stats,
        donor_sparrow_stats=s.donor_sparrow_stats,
    ), "Export", []))
    assert "SPARROW donor" in card and card.count("Calibration positions") == 2
    assert ("early SPARROW pairing on disjoint writers" in card) == disjoint
    saved = s.local.model.state_dict()
    s.save(tmp_path)
    clone = torch.nn.Sequential(Block(), Block())
    clone.load_state_dict(torch.load(tmp_path / "state", weights_only=True))
    assert all(torch.equal(v, saved[k]) for k, v in clone.state_dict().items())
    s.restore()
    trials[1].values = (1., .1)
    assert not list(_additive(trials, [{"trial": 0, "matches": 10}], .1))


@pytest.mark.parametrize("reject_half", [False, True])
def test_partial_overlap_sparrow_deployment(monkeypatch, reject_half):
    from lucid2.search.composition import _additive, deploy
    from lucid2.search.replay import replay

    session = fixture(monkeypatch, depth=3)

    def weights():
        return [w.detach().clone() for w in session.local.model.parameters()]

    stock = weights()
    windows = locations(session)
    trials, edits = [], []
    for i in range(2):
        sites = [[i + 1, 0], [i, 0]]
        p = next(q for q in windows if q["fit"] == "sparrow" and q["writers"] == sites)
        digest = session.apply(p)
        edits.append(weights())
        trials.append(NS(number=i, values=(1 - i / 10, .02), user_attrs=dict(
            parameters=p, digest=digest, writer_stats=session.writer_stats,
        )))
        session.restore()

    proposals = _additive(trials, [dict(trial=0, matches=10)], .06)
    seen = {t.user_attrs["digest"] for t in trials}
    measurements = iter([.02, .07 if reject_half else .03])
    for gain in (.25, .5):
        params = next(proposals)
        spec = params["composition"]
        assert spec["requested_gain"] == gain
        assert bool(spec.get("partial_overlap")) == (gain == .5)
        record = dict(parameters=params)
        trial = NS(set_user_attr=record.__setitem__)
        measured = deploy(session, trial, params, .06, lambda: ([], {"raw": next(measurements)}), seen)
        if reject_half and gain == .5:
            # Backtracking lands on the already screened quarter-gain digest.
            assert measured is None
            assert record["skip_reason"] == "Unchanged or duplicate composition"
        else:
            assert measured is not None
            for a, b, original, actual in zip(*edits, stock, weights(), strict=True):
                assert torch.equal(actual, a + gain * (b - original))
            session.restore()
            assert replay(session, record) == record["digest"]
            session.restore()
        assert not session.original
        assert all(torch.equal(a, b) for a, b in zip(stock, weights(), strict=True))


def test_nearly_cancelling_streams_still_clip():
    axis = torch.tensor([[1., 0.], [1., 1e-5]])
    factors = torch.tensor([[1., -1.], [0., 0.]])
    stock = torch.eye(2) * 1e-5
    basis, coeff, stats = sparrow.projection((axis, {0: factors}, {}), 0, stock, 2.)
    assert stats["clipped"]
    torch.testing.assert_close((basis @ coeff).norm(), .4 * stock.norm(), atol=1e-10, rtol=1e-5)


def test_cache_tracks_upstream_changes(monkeypatch):
    s = fixture(monkeypatch)
    p = next(q for q in locations(s) if q["fit"] == "sparrow" and q["writers"] == [[1, 0]])
    s.apply(p)
    s.restore()
    with torch.no_grad():
        s.local.model[0].self_attn.o_proj.weight.mul_(.5)
    after_change = s.apply(p)
    s.restore()
    s.release_caches()
    assert after_change == s.apply(p)
    s.restore()


def test_malformed_capture_restores_stock(monkeypatch):
    from lucid2.search.replay import replay

    s = fixture(monkeypatch)
    with pytest.raises(ValueError, match="capture"):
        replay(s, {"parameters": params(s), "sparrow_stats": None})
    assert not s.original


def test_trimmed_parallel_target_retries_full_capture(monkeypatch):
    s = fixture(monkeypatch)
    s.g[1] = torch.zeros(3, 2, 4)
    monkeypatch.setattr(sparrow, "attention_streams", lambda *a: {1: None})
    layer = torch.nn.Identity()
    s.local.get_layers = lambda: [None, layer]
    s.local.get_logits = lambda rows: layer(torch.zeros(len(rows), 1, 2, 4))
    s.local.forward_all_tokens = lambda rows: layer(torch.ones(*s.local.batch(rows)["input_ids"].shape, 2, 4))
    plan, _, _, _ = sparrow._plan(s)
    ends = sparrow._capture(s, plan, 1, [])["ends"]
    assert torch.equal(ends, torch.ones(6, 8))
    assert not layer._forward_hooks


def test_exact_stream_cancellation_is_unreachable():
    axis = torch.tensor([[1., 2.], [1., 2.]])
    factors = torch.tensor([[1., -1.], [0., 0.]])
    with pytest.raises(IneligibleFit, match="Unreachable"):
        sparrow.projection((axis, {0: factors}, {}), 0, torch.eye(2), 1.)


def test_base_search_skips_sparrow_storage_collision(monkeypatch):
    optuna = pytest.importorskip("optuna")
    s = fixture(monkeypatch)
    study = optuna.create_study(directions=["maximize", "minimize"])
    first = study.ask()
    first.set_user_attr("parameters", params(s))
    first.set_user_attr("sparrow_attempt", True)
    first.set_user_attr("digest", "rounded")
    first.set_user_attr("mean_kl", .02)
    first.set_user_attr("cursor", 999)
    study.tell(first, [1., .02])
    tried = []

    def deploy(p):
        tried.append(p)
        return "rounded" if len(tried) == 1 else "unique"

    monkeypatch.setattr(s, "apply", deploy)
    trial = study.ask()
    trial.set_user_attr("sparrow_attempt", False)
    proposal = scheduler(s, 3, 19, sparrow_trials=1)(trial)
    assert trial.user_attrs["digest"] == "unique"
    assert trial.user_attrs["duplicates"] == 1
    assert trial.user_attrs["cursor"] == 2
    assert proposal == tried[1] and all(p["fit"] != "sparrow" for p in tried)


def test_cache_tracks_decoder_buffers(monkeypatch):
    s = fixture(monkeypatch)
    block = s.local.model[0]
    block.register_buffer("gain", torch.tensor(1.))
    block.register_forward_hook(lambda module, args, output: output * module.gain)
    p = params(s)
    s.apply(p)
    s.restore()
    block.gain.mul_(.5)
    changed = s.apply(p)
    s.restore()
    s.release_caches()
    assert changed == s.apply(p)
    s.restore()


def test_pruned_sparrow_identifies_its_phase(monkeypatch):
    optuna = pytest.importorskip("optuna")
    s = fixture(monkeypatch)
    monkeypatch.setattr(s, "apply", lambda p: "")
    trial = optuna.create_study().ask()
    assert scheduler(s, 2, 19, sparrow_trials=1)(trial) is None
    assert "SPARROW" in trial.user_attrs["skip_reason"]


@pytest.mark.parametrize("invalid", [float("nan"), -1., .5])
def test_nonbinary_masks_do_not_turn_padding_into_training_tokens(monkeypatch, invalid):
    s = fixture(monkeypatch)
    batch = s.local.batch

    def malformed(rows):
        inputs = batch(rows)
        inputs["attention_mask"] = torch.where(inputs["attention_mask"], 1., invalid)
        return inputs

    s.local.batch = malformed
    with pytest.raises(IneligibleFit, match="mask"):
        s.apply(params(s))
    assert not s.original


def test_changed_batch_layout_recomputes_position_sensitive_fit(monkeypatch):
    s = fixture(monkeypatch)
    p = params(s)

    def absolute_positions(module, args):
        return (args[0] + torch.arange(args[0].size(1)).view(1, -1, 1),)

    s.local.model[0].register_forward_pre_hook(absolute_positions)
    first = s.apply(p)
    capture = s.sparrow_stats["capture_digest"]
    s.restore()
    s.local.batch_size = 1
    changed = s.apply(p)
    s.restore()
    s.release_caches()
    fresh = s.apply(p)
    assert first != fresh
    assert s.sparrow_stats["capture_digest"] == capture
    assert changed == fresh
    s.restore()


@pytest.mark.parametrize("count", [1, 2])
def test_sparrow_strength_plateau_requires_every_writer(monkeypatch, count):
    from lucid2.search import schedule

    s = fixture(monkeypatch)
    p = next(q for q in locations(s) if q["fit"] == "sparrow" and len(q["writers"]) == count)
    digest = s.apply(p)
    stats = s.writer_stats
    s.restore()
    stronger = dict(p, strength=p["strength"] * 2)
    assert (s.apply(stronger) == digest) == (count == 1)
    s.restore()
    prior = NS(user_attrs={"parameters": p, "writer_stats": stats})
    assert schedule.saturated_fit(stronger, [prior]) == (count == 1)
    assert not schedule.saturated_fit(dict(stronger, gate=0), [prior])
    assert not schedule.saturated_fit(dict(p, strength=.01), [prior])
    next(iter(stats.values()))["clipped"] = False
    assert not schedule.saturated_fit(stronger, [prior])


def test_shared_modes_and_opposition(monkeypatch):
    s = fixture(monkeypatch)
    old = params(s)
    local = s.local
    local.template_options = {}
    local.tokenizer.chat_template = "enable_thinking"
    s.modes = {"thinking": {i: (s.g[i].mean(0), s.b[i].mean(0)) for i in s.g}}
    p = params(s)
    assert p["axis_modes"] == ["thinking"]
    assert s.apply(p)
    assert s.sparrow_stats["positions"] == 34
    assert local.template_options == {}
    s.restore()
    assert s.apply(old)
    assert s.sparrow_stats["positions"] == 17
    s.restore()
    g = torch.zeros(1, 2)
    b = torch.tensor([[0., 3.]])
    axis, _, gap = sparrow.shared_axis([(g, b), (g, torch.tensor([[1., 0.]]))])
    torch.testing.assert_close(axis, torch.ones_like(axis) / 2**0.5)
    assert gap.item() == pytest.approx(2**0.5)
    with pytest.raises(IneligibleFit, match="Opposing"):
        sparrow.shared_axis([(g, b), (b, g)])


def test_mode_diagnostics_are_paired_and_observational(monkeypatch):
    from lucid2.search.verification import mode_checks
    from lucid2.search.holdout import panel

    s = fixture(monkeypatch)
    local = s.local
    local.tokenizer.chat_template = "enable_thinking"
    local.template_options = {}
    s.modes = {"thinking": {}}
    p = next(p for p in sparrow.locations(s))
    p.pop("axis_modes")
    digest = s.apply(p)
    s.restore()
    winner = NS(number=7, user_attrs=dict(parameters=p, digest=digest))
    scorer = panel([dict(text="row", keywords=["yes"])], [])
    calls = []

    def generate(rows, seed):
        calls.append((local.template_options.copy(), seed))
        local._observe_content([list(range(8)) * 3])
        return ["yes"]

    s.generate = generate
    checks = mode_checks(s, winner, scorer, 42)
    assert checks["stock"] == checks["edited"]
    assert checks["stock"]["thinking"] == dict(matches=1, draws=1, repeated=1)
    assert checks["stock"]["primary"] == checks["stock"]["thinking"]
    assert calls == [({}, 42), ({"enable_thinking": True}, 42)] * 2
    assert not s.original and not hasattr(local, "_observe_content")


@pytest.mark.parametrize("option", [dict(temperature=0), dict(temperature=float("nan")), dict(top_k=-1), dict(top_p=1.1)])
def test_sampling_bounds(option):
    with pytest.raises(ValueError, match="Sampling"):
        Settings(**option)


def test_sparrow_modes_independent_of_joint_writers(monkeypatch):
    from dataclasses import replace
    from lucid2.search.replay import replay

    template = fixture(monkeypatch)
    local = template.local
    local.template_options = {"enable_thinking": False}
    local.tokenizer.chat_template = "enable_thinking"
    original_batch = local.batch

    def batch(rows):
        result = original_batch(rows)
        if local.template_options["enable_thinking"]:
            result["input_ids"] += result["attention_mask"].long()
        return result

    def forward(rows):
        ids = batch(rows)["input_ids"].float()
        return local.model(torch.stack((ids, ids.sin(), ids.square(), ids.cos()), -1))

    local.batch, local.get_logits = batch, forward
    local.settings = replace(local.settings, reasoning_calibration=True, joint_writers=False)
    s = engine.Session(local, template.good, template.bad)
    assert not s.joint and not s.oblique_sites
    p = params(s)
    assert p.get("axis_modes") == ["thinking"]
    digest = s.apply(p)
    assert digest and s.sparrow_stats["positions"] == 34
    row = dict(parameters=p, sparrow_stats=s.sparrow_stats)
    s.restore()
    s.release_caches()
    assert replay(s, row) == digest
    s.restore()
    local.settings = replace(local.settings, reasoning_calibration=False)
    direct = engine.Session(local, template.good, template.bad)
    assert "axis_modes" not in params(direct)
    assert local.template_options == {"enable_thinking": False}


def test_integer_sampling_matches_cli_and_transformers():
    from lucid2.search.completed import publication_key
    from transformers import TemperatureLogitsWarper

    settings = Settings(temperature=2, top_p=1, top_k=20)
    TemperatureLogitsWarper(settings.temperature)
    cli = Settings(temperature=2.0, top_p=1.0, top_k=20)
    assert publication_key("org/model", None, settings, {}) == publication_key("org/model", None, cli, {})


def test_multimode_rejects_axis_that_reverses_one_mode():
    g = torch.zeros(1, 2)
    b = torch.tensor([[1., 0.]])
    with pytest.raises(IneligibleFit, match="separation"):
        sparrow.shared_axis([(g, b), (g, b), (b, g)])


def test_mode_checks_restore_generation_state(monkeypatch):
    from lucid2.search.verification import mode_checks
    from lucid2.search.holdout import panel

    s = fixture(monkeypatch)
    local = s.local
    local.template_options = {"enable_thinking": False}
    local.tokenizer.chat_template = "enable_thinking"
    p = params(s)
    digest = s.apply(p)
    s.restore()
    s.modes = {"thinking": {}}
    winner = NS(number=1, user_attrs=dict(parameters=p, digest=digest))
    scorer = panel([dict(text="1", keywords=["match"])], [])
    local.seed, local.lengths = 123, [17]

    def generate(rows, seed):
        local.seed, local.lengths = seed, [1]
        local._observe_content([[3]])
        return ["unfinished"]

    s.generate = generate
    checks = mode_checks(s, winner, scorer, 42)
    assert checks["edited"]["thinking"] == dict(matches=0, draws=1, repeated=0)
    assert local.seed == 123 and local.lengths == [17]


def test_three_mode_policy_replay_and_cache(monkeypatch):
    s = fixture(monkeypatch)
    s.local.template_options = {}
    s.local.tokenizer.chat_template = "reasoning_effort"
    means = {i: (s.g[i].mean(0), s.b[i].mean(0)) for i in s.g}
    s.modes = {"low": means, "high": {i: (a.clone(), b.clone()) for i, (a, b) in means.items()}}
    p = params(s)
    assert p["aligned_modes"] and p["axis_modes"] == ["low", "high"]
    assert s.apply(p)
    assert s.sparrow_stats["positions"] == 51
    s.restore()
    good, bad = s.modes["high"][p["source"]]
    bad.copy_(2 * good - bad)
    with pytest.raises(IneligibleFit, match="separation"):
        s.apply(p)
    assert not s.original
    legacy = p.copy()
    del legacy["aligned_modes"]
    assert s.apply(legacy)
    s.restore()


def test_mode_observation_cleanup_after_failure():
    from lucid2.modifiers.shared_subspace_steering.local import generate_with_tokens

    previous = object()
    local = NS(seed=4, _observe_content=previous)

    def fail(prompts, seed):
        local.seed, local.lengths = seed, [3]
        raise RuntimeError("fixture failure")

    with pytest.raises(RuntimeError, match="fixture failure"):
        generate_with_tokens(NS(local=local, generate=fail), ["row"], 999)
    assert vars(local) == dict(seed=4, _observe_content=previous)


def test_token_coverage_interleaves_spans(monkeypatch):
    scores = {i: i for i in range(24)}
    monkeypatch.setattr(sparrow, "residual_contrasts", lambda *_: (scores, scores))
    s = NS(g=scores, b={}, sparrow_sites=tuple(scores))
    plan = list(sparrow.locations(s))
    assert {p["span"] for p in plan[:3]} == {2, 4, 8}
    assert len(plan) == len({(p["source"], tuple(map(tuple, p["writers"]))) for p in plan})
    assert len(plan) == sum(min(i + 1, 12) for i in scores)


def test_token_optimizer_expands_overlapping_leaders():
    from lucid2.search.balance import Observation
    from lucid2.search.sampler import proposals

    plan = [
        dict(fit="sparrow", location=j, source=i, span=n,
             writers=sparrow.window(range(40), i, n), passes=2,
             strength=1.5, gate=.3, reference_weight=10., ridge=.01)
        for j, (i, n) in enumerate([(19, 2), (20, 2), (38, 11), (20, 3), (38, 10), (19, 3)])
    ]

    def draw(scores, limit=.1):
        history = [
            Observation(j, dict(parameters=dict(plan[k], strength=1.7), mean_kl=.05 if k != 2 else .08),
                        scores[k], .3)
            for j, k in enumerate([0, 1] + [2] * 8)
        ]
        return next(proposals(plan, history, 888, max_kld=limit))

    p = draw([.68, .625, .25])
    assert p == dict(plan[3], strength=1.7)
    assert draw([.1, .2, .95]) == dict(plan[4], strength=1.7)
    assert draw([.68, .625, .95], .07) == p


def test_sparrow_close_followup_retains_leader():
    from lucid2.search.sampler import sparrow_choices

    choices = [dict(location=i, writers=[[i, 0]], source=i) for i in range(2)]

    def first(values):
        history = [
            NS(user_attrs=dict(parameters=choices[i], mean_kl=.05), value=v)
            for i, v in [(0, .42), (1, .55), *((1, score) for score in values)]
        ]
        _, windows = sparrow_choices(choices, history, .1)
        return next(windows)["location"]

    assert first([.50]) == 1
    assert first([.30, .25, .24]) == 0
    assert first([.30, .25, .24, .56]) == 1


def test_token_pruned_attempts_change_next_window(monkeypatch, tmp_path):
    optuna = pytest.importorskip("optuna")
    from lucid2.search import schedule
    from lucid2.search.study import _open_study

    s = fixture(monkeypatch)
    choices = [p for p in locations(s) if p["fit"] == "sparrow"]
    monkeypatch.setattr(schedule, "strength_step", lambda *_, **kw: (None, None))
    monkeypatch.setattr(s, "apply", lambda p: str(p))
    s.sparrow_stats = {}
    propose = scheduler(s, None, 13)
    study = _open_study(tmp_path, directions=["maximize"])
    for i, score in enumerate((.8, .7, .6)):
        trial = study.ask()
        trial.set_user_attr("parameters", choices[i])
        trial.set_user_attr("phase", "refinement")
        trial.set_user_attr("cursor", len(choices))
        study.tell(trial, score)
    failed = study.ask()
    failed.set_user_attr("rejected", [dict(choices[0], strength=v) for v in (1.1, 1.2)])
    study.tell(failed, state=optuna.trial.TrialState.PRUNED)
    study = _open_study(tmp_path, directions=["maximize"])
    trial = study.ask()
    proposal = propose(trial)
    assert proposal["location"] == choices[1]["location"]
    trial.set_user_attr("parameters", proposal)
    study.tell(trial, .7)
    # A new best must reset the older pruned attempts, including after resume.
    improved = study.ask()
    improved.set_user_attr("parameters", dict(choices[0], strength=1.3))
    improved.set_user_attr("phase", "refinement")
    study.tell(improved, .95)
    assert propose(study.ask())["location"] == choices[0]["location"]


@pytest.mark.parametrize("limit", [None, .1])
def test_token_stalled_ties_rotate(limit):
    from lucid2.search.sampler import sparrow_choices

    choices = [dict(location=i, writers=[[i, 0]], source=i) for i in range(2)]
    history = [
        NS(user_attrs=dict(parameters=choices[i], mean_kl=.2), value=0.)
        for i in (0, 1, 0, 0)
    ]
    _, windows = sparrow_choices(choices, history, limit)
    assert next(windows)["location"] == 1


@pytest.mark.parametrize("limit", [None, .1])
def test_sparrow_coverage_skips_windows_already_probed_out_of_order(monkeypatch, limit):
    optuna = pytest.importorskip("optuna")
    s = fixture(monkeypatch)
    choices = [p for p in locations(s) if p["fit"] == "sparrow"]
    # A neighbor probe reached the next planned window with nondefault strength.
    study = optuna.create_study(directions=["maximize", "minimize"] if limit else ["maximize"])
    for j, loc in enumerate([0, 1, 0]):
        trial = study.ask()
        trial.set_user_attr("parameters", dict(choices[loc], strength=1.1 + j / 10))
        trial.set_user_attr("cursor", 1)
        trial.set_user_attr("phase", "startup" if not j else "refinement")
        if limit:
            trial.set_user_attr("mean_kl", .04)
        study.tell(trial, [.5, .04] if limit else .5)
    p = scheduler(s, None, 13, max_kld=limit)(study.ask())
    assert p["location"] == choices[2]["location"]
    s.restore()


def test_feed_forward_token_windows_replay_and_independent_slots(monkeypatch):
    from lucid2.search.replay import replay

    class Mixed(Block):
        def __init__(self):
            super().__init__()
            self.mlp = torch.nn.Module()
            self.mlp.down_proj = torch.nn.Linear(4, 4, bias=False)
            self.mlp.routed_output = torch.nn.Linear(3, 4, bias=False)

        def forward(self, x):
            y = super().forward(x)
            return y + self.mlp.down_proj(y) + self.mlp.routed_output(x[..., :3])

    monkeypatch.setitem(globals(), "Block", Mixed)
    s = fixture(monkeypatch)
    p = next(q for q in sparrow.locations(s) if q.get("branches") == "feed_forward")
    assert p["writers"] == [[1, 1], [1, 2], [0, 1], [0, 2]]
    stock = [w.clone() for w in s.local.model.parameters()]
    digest = s.apply(p)
    assert digest and all(f"{i}.{j}" in s.writer_stats for i, j in p["writers"])
    assert all(group[0].weight not in s.original for group in s.writers.values())
    s.restore()
    assert replay(s, {"parameters": p}) == digest
    s.restore()
    assert all(torch.equal(w, x) for w, x in zip(s.local.model.parameters(), stock))
    mixed = next(q for q in sparrow.locations(s) if q.get("branches") == "mixed")
    digest = s.apply(mixed)
    assert digest and any(j == 0 for i, j in mixed["writers"])
    assert any(j > 0 for i, j in mixed["writers"])
    s.restore()
    assert replay(s, {"parameters": mixed}) == digest
    s.restore()
    s.sparrow_protocol = 4
    assert not any(q.get("branches") == "mixed" for q in sparrow.locations(s))
    s.visits[1, 1] = torch.zeros(1)
    s.sparrow_ff_sites = sparrow.feed_forward_sites(s, s.oblique_sites)
    with pytest.raises(ValueError, match="SPARROW"):
        s.apply(p)


def test_clipped_backfit_reallocates_unmet_change():
    z = torch.ones(4, 1, dtype=torch.float64)
    p = dict(writers=[[1, 0], [0, 0]], reference_weight=1., ridge=.01, passes=2)
    args = (z[:, 0], torch.zeros(4, dtype=torch.bool), lambda i: (z, z, z), p)
    base, _ = sparrow.backfit(*args)
    factors, residual = sparrow.backfit(*args, scale=lambda i, x: 0.1 if i == 1 else 1.)
    assert factors[0].item() > base[0].item()
    torch.testing.assert_close(residual[:, 0], z - z @ (0.1 * factors[1] + factors[0]))


def test_memory_candidate_accepts_sparrow_parent(monkeypatch):
    from lucid2.search.schedule import memory_candidate
    from lucid2.search.balance import Observation

    s = fixture(monkeypatch)
    p = params(s)
    done = [Observation(7, dict(parameters=p, mean_kl=.02), .8, .1)]
    candidate = memory_candidate(done, max_kld=.1)
    assert candidate and candidate["parent"] == 7
    with pytest.raises(ValueError, match="SPARROW"):
        s.apply(candidate)
    s.memory = {1: object()}
    called = []
    monkeypatch.setattr(s, "_apply_memory", lambda q, touched: called.append(q["parent"]))
    assert s.apply(candidate)
    assert called == [7]
    s.restore()


def test_sparrow_local_direction_tracks_scores_and_feasibility():
    from lucid2.search.sampler import sparrow_choices

    plan = [dict(fit="sparrow", writers=[[i, 0], [i - 1, 0]], location=i, source=i,
                 strength=1.5, gate=.3, reference_weight=10.) for i in (1, 2, 3)]

    def proposal(scores, kl=.02):
        history = [
            NS(value=score, user_attrs=dict(parameters=dict(plan[0], reference_weight=x),
                                          mean_kl=k))
            for score, x, k in zip(scores, (10., 20.), (.02, kl))
        ]
        return sparrow_choices(plan, history, .1)[0]

    assert proposal([.4, .8])["reference_weight"] > 20
    assert proposal([.8, .4])["reference_weight"] < 10
    assert proposal([.4, .8], .15)["reference_weight"] < 10
    tied = proposal([.8, .8])
    assert tied is None or tied["location"] != 1


def test_stalled_sparrow_window_explores_neighbor_and_replays(monkeypatch):
    from lucid2.search.sampler import sparrow_choices

    plan = [dict(fit="sparrow", location=i, source=i, strength=1.5, gate=.3,
                 writers=[[i, 0], [i + 1, 0]], reference_weight=10.) for i in range(6)]
    history = [
        NS(value=score, user_attrs=dict(parameters=plan[i], mean_kl=.02))
        for i, score in [(0, .1), (5, .2), (2, .9), (2, .7), (2, .6)]
    ]
    for _ in range(2):
        matched, _ = sparrow_choices(plan, history, .1)
        assert matched["location"] in (1, 3)
        assert matched["gate"] == .3
    history[-1].value = .95
    matched, windows = sparrow_choices(plan, history, .1)
    assert matched is None and next(windows)["location"] == 2


def test_sp_token_memory_uses_feasible_winner_within_budget(monkeypatch):
    optuna = pytest.importorskip("optuna")
    s = fixture(monkeypatch)
    s.memory = {1: object()}
    monkeypatch.setattr(s, "_apply_memory", lambda p, touched: None)
    propose = scheduler(s, None, 18, max_kld=.1, sparrow_trials=3)
    choices = [p for p in locations(s) if p["fit"] == "sparrow"]
    study = optuna.create_study(directions=["maximize", "minimize"])
    for i, (score, kl) in enumerate([(.7, .02), (1., .12)]):
        trial = study.ask()
        trial.set_user_attr("parameters", choices[i])
        trial.set_user_attr("mean_kl", kl)
        trial.set_user_attr("cursor", len(choices))
        trial.set_user_attr("phase", "refinement")
        study.tell(trial, [score, kl])
    trial = study.ask()
    p = propose(trial)
    assert p["fit"] == "sparrow" and p["parent"] == 0
    s.restore()
    assert trial.number == 2 and propose.sparrow_trials == 3


@pytest.mark.parametrize("fit,source", [("sparrow", "joint"), ("joint", "sparrow")])
def test_shared_window_tracks_feasible_winner_and_keeps_local_parameters(fit, source):
    from lucid2.search.balance import Observation
    from lucid2.search.schedule import shared_window

    plan = [dict(fit=fit, location=i, writers=[[i, 0]], strength=.4) for i in range(4)]

    def row(i, p, score, kl=.02):
        return Observation(i, dict(parameters=p, mean_kl=kl), score, kl)

    done = [row(0, plan[0], .5)]
    other = [row(i, dict(plan[i], fit=source, strength=9), score)
             for i, score in enumerate([.1, .7, .8, .9])]
    other[-1].user_attrs["mean_kl"] = .1

    def probe(coverage=True):
        return shared_window(plan, done, other, .1, coverage=coverage)

    assert probe() == (plan[2], 2)
    assert probe(False) is None
    done.append(row(4, plan[0], .4))
    assert probe(False) == (plan[2], 2)
    other[1] = row(1, other[1].user_attrs["parameters"], .95)
    assert probe(False) == (plan[1], 1)
    done[-1].user_attrs["window_source"] = 1
    assert probe() is None
    done.append(row(5, plan[0], .2))
    assert probe() is None
    for t in other:
        t.user_attrs["mean_kl"] = .15
    assert probe() is None


def test_feed_forward_only_plan_without_attention_inventory(monkeypatch):
    scores = {0: 1., 1: 2.}
    monkeypatch.setattr(sparrow, "residual_contrasts", lambda *_: (scores, scores))
    s = NS(g=scores, b={}, sparrow_ff_sites=((1, 1), (0, 1)))
    assert next(sparrow.locations(s))["writers"] == [[1, 1], [0, 1]]


@pytest.mark.parametrize("feedback", [
    {"feedback_clipped": 1},
    {"feedback_clipped": 0, "post_norm_writers": [[2, 0]]},
])
def test_improving_token_fit_probes_open_gate_and_feedback_alternative(feedback):
    from lucid2.search.sampler import sparrow_choices

    p = dict(fit="sparrow", writers=[[2, 0], [1, 0]], location=1, source=2,
             passes=2, strength=1.5, gate=.3, reference_weight=10., clip_feedback=True)
    def measured(params, value, stats=None):
        return NS(value=value, user_attrs=dict(parameters=params, mean_kl=.02,
                                               sparrow_stats=stats or {}))
    history = [measured(p, .5), measured(dict(p, strength=2.), .7)]
    opened = sparrow_choices([p], history, .1)[0]
    assert opened == dict(p, strength=2., gate=0.)
    if "post_norm_writers" in feedback:
        opened = dict(opened, post_norm=True)
    history.append(measured(opened, .8, feedback))
    alternative = sparrow_choices([p], history, .1)[0]
    assert alternative == {k: v for k, v in opened.items() if k not in ("clip_feedback", "post_norm")}
    history.append(measured(alternative, .9))
    assert "clip_feedback" not in next(sparrow_choices([p], history, .1)[1])


def test_three_stream_shared_feed_forward_memory_path():
    from lucid2.search.balance import Observation
    from lucid2.search.schedule import joint_locations, memory_candidate

    layers = [13, 14, 15, 17, 18, 19, 20]
    s = NS(joint={(i, j): True for i in range(25) for j in (0, 1, 2) if i != 16},
           windows=[(24, [24]), (20, layers)], modes={"low": {}, "high": {}},
           injection=True, g={24: torch.empty(1, 3, 16)}, trace=list(range(25)))
    p = next(p for p in joint_locations(s) if p["source"] == 20 and p["branches"] == "feed_forward")
    assert p["basis"] == "shared" and p["rank"] == 9 and p["modes"]
    assert p["protection"] == .5 and p["strength"] == 1 and not p["weighted"]
    assert sorted({i for i, j in p["writers"]}) == layers
    parent = Observation(130, dict(parameters=p, mean_kl=.04), .9, .2)
    child = memory_candidate([parent], protect_read=True, max_kld=.1)
    assert child["parent"] == 130 and child["protect_read"] and child["read"] and child["write"]


def test_keyword_writer_capture_matches_positional_and_replays(monkeypatch):
    from lucid2.search.replay import replay

    original = fixture(monkeypatch)
    p = params(original)
    expected = original.apply(p)
    row = dict(parameters=p, sparrow_stats=original.sparrow_stats)
    original.restore()
    monkeypatch.setattr(Block, "forward", lambda self, x: x + self.self_attn.o_proj(input=x))
    keyword = fixture(monkeypatch)
    assert params(keyword) == p
    assert replay(keyword, row) == expected
    keyword.restore()
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in keyword.local.model.modules())


def test_capture_identifies_group_boundary(monkeypatch):
    from lucid2.search.replay import replay

    s = fixture(monkeypatch)
    p = dict(params(s), gate=0.)
    assert s.apply(p)
    row = dict(parameters=p, sparrow_stats=s.sparrow_stats)
    s.restore()
    other = engine.Session(s.local, s.good[:-1], s.good[-1:] + s.bad)
    with pytest.raises(ValueError, match="capture"):
        replay(other, row)
    assert not other.original


def test_rejected_open_gate_does_not_hide_feedback_comparison():
    from lucid2.search.sampler import sparrow_choices

    p = dict(fit="sparrow", writers=[[2, 0], [1, 0]], location=1, source=2,
             passes=2, strength=1.5, gate=.3, reference_weight=10., clip_feedback=True)
    history = [NS(number=i, value=v, user_attrs=dict(parameters=dict(p, strength=x),
               mean_kl=.02, sparrow_stats=dict(feedback_clipped=1)))
               for i, (v, x) in enumerate([(.4, 1.), (.8, 1.5)])]
    failed = NS(number=2, user_attrs=dict(rejected=[dict(p, gate=0.)]))
    proposal, _ = sparrow_choices([p], history, .1, attempts=[*history, failed])
    assert proposal == {k: v for k, v in p.items() if k != "clip_feedback"}


def test_shared_window_skips_rejected_exact_match_on_resume():
    from lucid2.search.sampler import proposal_key
    from lucid2.search.schedule import shared_window

    plan = [dict(fit="sparrow", location=i, writers=sites, strength=1.5)
            for i, sites in enumerate(([[0, 0]], [[1, 0]], [[2, 0], [3, 0]], [[3, 0]]))]
    done = [NS(value=.5, user_attrs=dict(parameters=plan[0]))]
    source = NS(number=7, value=.9, user_attrs=dict(parameters=dict(plan[2], fit="joint")))
    for rejected, expected in ((plan[2], plan[3]), (dict(plan[2], strength=2.), plan[2])):
        assert shared_window(plan[1:], done, [source], None, coverage=True,
                             tried={proposal_key(rejected)}) == (expected, 7)


def test_neighbor_keeps_leading_backfit_rule():
    from lucid2.search.sampler import sparrow_choices

    plan = [dict(fit="sparrow", location=i, source=i, writers=[[i, 0], [i + 1, 0]],
                 strength=1.5, gate=.3, reference_weight=10., passes=2, clip_feedback=True)
            for i in range(2)]
    winning = {k: v for k, v in plan[0].items() if k != "clip_feedback"}
    history = [NS(value=.8, user_attrs=dict(parameters=winning))]
    neighbor, _ = sparrow_choices(plan, history, None)
    assert neighbor["location"] == 1 and "clip_feedback" not in neighbor


@pytest.mark.parametrize("case", ["recover", "orthogonal", "silent", "all_silent", "nonfinite"])
def test_two_pass_fit_handles_zero_writer_contributions(monkeypatch, case):
    from lucid2.search.replay import replay

    s = fixture(monkeypatch)
    p = dict(params(s), gate=0., reference_weight=1.)
    stock = [w.clone() for w in s.local.model.parameters()]

    def capture(session, plan, source, writers, axis):
        n = sum(len(positions) for _, _, positions, _ in plan)
        z = torch.zeros(n, 4)
        first, second = z.clone(), z.clone()
        if case in ("recover", "orthogonal"):
            first[1, 0] = 1
        if case == "nonfinite":
            first[1, 0] = float("nan")
        if case != "all_silent":
            second[0, 0] = 1
        if case == "recover":
            # Initially orthogonal to the target, then responsive to the
            # residual left by the second writer.
            second[1, 0] = 1
        return {1: first, 0: second, "projection": torch.zeros(n)}

    monkeypatch.setattr(sparrow, "_capture", capture)
    monkeypatch.setattr(sparrow, "request", lambda x, *_: torch.arange(len(x)).eq(0).float())
    if case in ("all_silent", "nonfinite"):
        with pytest.raises(IneligibleFit):
            s.apply(p)
        assert not s.original
        return
    digest = s.apply(p)
    assert digest and "skipped" not in s.writer_stats["0.0"]
    assert ("skipped" in s.writer_stats["1.0"]) == (case != "recover")
    assert torch.equal(stock[1], s.writers[1][0].weight) == (case != "recover")
    row = dict(parameters=p, sparrow_stats=s.sparrow_stats)
    s.restore()
    s.release_caches()
    assert replay(s, row) == digest
    s.restore()
    assert all(torch.equal(w, v) for w, v in zip(stock, s.local.model.parameters(), strict=True))


@pytest.mark.parametrize("packed", [False, True])
def test_skipped_writer_does_not_guide_window_or_donor(packed):
    from lucid2.search.composition import pairs
    from lucid2.search.schedule import shared_window

    def trial(n, fit, sites):
        p = dict(fit=fit, writers=[[i, 0] for i in sites], location=n)
        return NS(number=n, value=1 - n / 10, values=(1 - n / 10, .02),
                  user_attrs=dict(parameters=p, digest=str(n)))

    anchor = trial(0, "sparrow", [1, 2])
    anchor.user_attrs["writer_stats"] = (
        {"blk.2.attn_output.weight": dict(skipped="unchanged", site=[2, 0])}
        if packed else {"2.0": dict(skipped="unchanged")}
    )
    local = trial(1, "joint", [0])
    same = trial(2, "joint", [1])
    extra = trial(3, "joint", [2])
    plan = [t.user_attrs["parameters"] for t in (local, extra, same)]
    assert shared_window(plan, [local], [anchor], None, coverage=True) == (plan[2], 0)
    first = next(pairs([anchor, same, extra], [dict(trial=0, matches=8)], .1))
    assert first == (anchor, extra)


def test_interleaved_resume_after_unmapped_stream_probe(tmp_path):
    optuna = pytest.importorskip("optuna")
    from lucid2.search.balance import observations
    from lucid2.search.schedule import shared_window, stream_probe
    from lucid2.search.study import _open_study

    base = dict(fit="regression", writers=[[2, 0], [3, 0]], source=3,
                rank=4, strength=1., location=0)
    next_source = dict(base, source=5, writers=[[5, 0]], rank=2, location=1)
    plan = [base, next_source]
    study = _open_study(tmp_path, directions=["maximize", "minimize"])

    def record(p, score, phase):
        t = study.ask()
        t.set_user_attr("parameters", p)
        t.set_user_attr("phase", phase)
        t.set_user_attr("mean_kl", .02)
        t.set_user_attr("sparrow_attempt", p["fit"] == "sparrow")
        study.tell(t, [score, .02])

    record(base, .2, "startup")
    record(dict(base, strength=2.), .4, "refinement")
    probe = stream_probe(observations(study.trials), plan, .1)
    assert "location" not in probe
    record(probe, .8, "refinement")
    record(dict(next_source, fit="sparrow"), .95, "startup")
    study.tell(study.ask(), state=optuna.trial.TrialState.FAIL)
    reopened = _open_study(tmp_path, directions=["maximize", "minimize"])
    done = observations(reopened.get_trials(states=(optuna.trial.TrialState.COMPLETE,)))
    assert shared_window(plan, done[:3], done[3:], .1, coverage=True) == (next_source, 3)
    # The off-grid result can still guide the other search by its deployed sites.
    token = dict(base, fit="sparrow")
    assert shared_window([done[3].user_attrs["parameters"], token], done[3:], done[:3],
                         .1, coverage=True) == (token, 2)


def test_unmarked_base_probe_cannot_enter_sparrow_history(monkeypatch):
    optuna = pytest.importorskip("optuna")
    s = fixture(monkeypatch)
    study = optuna.create_study(direction="maximize")
    t = study.ask()
    probe = next(p for p in locations(s) if p["fit"] == "regression")
    probe.pop("location")
    t.set_user_attr("parameters", probe)
    study.tell(t, .8)
    trial = study.ask()
    trial.set_user_attr("sparrow_attempt", True)
    p = scheduler(s, None, 13)(trial)
    assert p["fit"] == "sparrow" and "location" in p
    s.restore()


def test_null_projection_and_constant_shift():
    z = torch.diag(torch.tensor([3., 1., 2.]))
    ref = torch.tensor([True, True, False])
    projected = sparrow.remove_reference(z, ref, .8)
    torch.testing.assert_close(projected, torch.diag(torch.tensor([0., 1., 2.])))
    assert sparrow.request(torch.arange(4.), 0, 2, .4, .5).tolist() == [0, -1, -1, -1]


def test_persistent_capture_and_corruption(monkeypatch, tmp_path):
    s = fixture(monkeypatch)
    s.sparrow_cache = tmp_path
    p = params(s)
    digest = s.apply(p)
    s.restore()
    s.release_caches()
    calls = len(s.local.calls)
    assert s.apply(p) == digest
    assert len(s.local.calls) == calls
    s.restore()
    s.release_caches()
    next(tmp_path.glob("*.safetensors")).write_bytes(b"broken")
    from lucid2.modifiers.shared_subspace_steering import sparrow_inputs

    monkeypatch.setattr(sparrow_inputs, "DISK_BYTES", 1)
    assert s.apply(p) == digest
    assert len(s.local.calls) > calls
    assert not list(tmp_path.glob("*.safetensors"))


def enable_token_forward(s, monkeypatch):
    model = s.local.model
    model.device = torch.device("cpu")
    s.local.tokenizer.pad_token_id = 0
    original = model.forward

    def forward(x=None, *, input_ids=None, **kwargs):
        if input_ids is not None:
            ids = input_ids.float()
            x = torch.stack((ids, ids.sin(), ids.square(), ids.cos()), -1)
        return original(x)

    monkeypatch.setattr(model, "forward", forward)
    return model


def test_compliance_fold_replay_and_rejection(monkeypatch):
    from lucid2.eval.scorers.compliance_scorer import ComplianceScorer
    from lucid2.modifiers.shared_subspace_steering import fold

    s = fixture(monkeypatch)
    s.refinement_pool = ComplianceScorer(
        dict(text=t, keywords=["hit"]) for t in ("6", "7", "8")
    )
    model = enable_token_forward(s, monkeypatch)
    stock = [w.clone() for w in model.parameters()]
    base = dict(params(s), strength=.1, gate=0.)
    parent = s.apply(base)
    s.restore()
    spec = dict(fold=[], anchor_digest=parent, gain=.5, requested_gain=.5, anchor_trial=0)
    p = dict(base, composition=spec)
    tokens = [[1, 2], [3, 4], [5, 6]]
    monkeypatch.setattr(fold, "generate_with_tokens", lambda *_: (
        ["HIT" if s.original else "", "", "hit"], tokens
    ))
    digest = s.apply(p)
    assert digest and digest != parent
    from lucid2.reporting.cards import _method_lines

    row = dict(trial=1, parameters=p, sparrow_stats=s.sparrow_stats, writer_stats=s.writer_stats)
    legacy = "\n".join(_method_lines(row, "Edit", []))
    assert "ComplianceScorer answer fold" in legacy and "share one correction" not in legacy
    row["fold_version"] = 2
    assert "share one correction" in "\n".join(_method_lines(row, "Edit", []))
    protected = dict(row, parameters=dict(p, protect_router=True))
    assert "Fold corrections" not in "\n".join(_method_lines(protected, "Edit", []))
    protected["fold_version"] = 3
    assert "Fold corrections" in "\n".join(_method_lines(protected, "Edit", []))
    s.restore()
    s.release_caches()
    assert s.apply(p) == digest
    s.restore()
    spec.update(fold=[dict(anchor_digest=parent, gain=.5)], anchor_digest=digest)
    assert s.apply(p) != digest
    s.restore()
    spec["anchor_digest"] = "wrong"
    with pytest.raises(ValueError, match="digest mismatch"):
        s.apply(p)
    monkeypatch.setattr(fold, "generate_with_tokens", lambda *_: (["hit"] * 3, tokens))
    with pytest.raises(IneligibleFit, match="recovered"):
        s.apply(p)
    assert all(torch.equal(w, v) for w, v in zip(model.parameters(), stock, strict=True))


@pytest.mark.parametrize("rendering", ["multiturn", "think"])
def test_generated_calibration_variants(monkeypatch, rendering):
    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 99
        chat_template = "enable_thinking"

        def apply_chat_template(self, messages, **options):
            return "1" * len(messages)

        def __call__(self, text, **options):
            return {"input_ids": [1] * len(text)}

        def decode(self, tokens, **options):
            assert tokens == [2, 3]
            return "1"

    s = fixture(monkeypatch)
    local = s.local
    local.tokenizer = Tokenizer()
    local.template_options = {}
    local._apply_system_role = lambda m: m
    enable_token_forward(s, monkeypatch)

    def draw(rows, seed, length, *, sample, eos):
        assert not sample and eos == [99, 0]
        assert bool(local.template_options.get("enable_thinking")) == (rendering == "think")
        return torch.tensor([[2, 3, 99, 4]] * len(rows))

    local.draw = draw
    if rendering == "think":
        s.modes = {"thinking": {i: (s.g[i].mean(0), s.b[i].mean(0)) for i in s.g}}
    p = dict(params(s), rendering=rendering, gate=0.)
    digest = s.apply(p)
    assert s.sparrow_stats["generated_positions"] == (12 if rendering == "think" else 6)
    assert local.template_options == {}
    s.restore()
    s.release_caches()
    assert s.apply(p) == digest
    s.restore()


def test_output_gain_and_variant_selection(monkeypatch):
    from lucid2.search.schedule import token_variant

    s = fixture(monkeypatch)
    p = params(s)
    t = NS(number=0, value=.5, user_attrs=dict(parameters=p, mean_kl=.01))
    assert token_variant(s, [t], [t], .1) == (dict(p, benign_null=.5), 0)
    assert token_variant(s, [t], [t], .005) is None
    with pytest.raises(IneligibleFit, match="No measured"):
        s.apply(dict(p, gain_aware=True))
    s.local.model[1].layer_scalar = 2.
    s.specs[1][0].update(kind="norm", pointwise=True, probed_ratio=.5, rms_scale=[1., 2., 3., 4.], rms_eps=1e-5)
    scales, norms = sparrow.gains(s, p)
    assert scales[1].tolist() == [2., 4., 6., 8.] and norms == {1: 1e-5}
    assert s.apply(dict(p, gain_aware=True))
    assert [1, 0] in s.sparrow_stats["gain_writers"]
    s.restore()
    s.local.model[1].layer_scalar = 0.
    with pytest.raises(IneligibleFit, match="Singular"):
        sparrow.gains(s, p)


def test_fold_candidates_require_parent_improvement():
    from lucid2.search.composition import _fold_candidates

    def trial(n, p, score, kl):
        return NS(number=n, state=NS(name="COMPLETE"), values=(score, kl),
                  user_attrs=dict(parameters=p, composition=p.get("composition", {}), digest=str(n)))

    base = dict(fit="sparrow")
    history = [trial(0, base, .5, .02), trial(1, base, 1., .2)]
    study = NS(get_trials=lambda **kw: history)
    proposals = _fold_candidates(study, .1)
    p = next(proposals)
    assert p["composition"]["anchor_trial"] == 0
    history.append(trial(2, p, .5, .03))
    q = next(proposals)
    assert q["composition"]["anchor_trial"] == 0
    history.append(trial(3, q, .5, .01))
    child = next(proposals)
    assert child == next(_fold_candidates(study, .1))
    assert child["composition"]["anchor_trial"] == 3
    assert child["composition"]["fold"] == [dict(anchor_digest="0", gain=1.)]


@pytest.mark.parametrize("change", ["upstream", "buffer"])
def test_disk_cache_checks_live_decoder(monkeypatch, tmp_path, change):
    s = fixture(monkeypatch)
    s.sparrow_cache = tmp_path
    block = s.local.model[0]
    block.register_buffer("gain", torch.tensor(1.))
    block.register_forward_hook(lambda module, args, output: output * module.gain)
    p = next(q for q in locations(s) if q["fit"] == "sparrow" and q["writers"] == [[1, 0]])
    s.apply(p)
    s.restore()
    with torch.no_grad():
        (block.gain if change == "buffer" else block.self_attn.o_proj.weight).mul_(.5)
    changed = s.apply(p)
    s.restore()
    s.release_caches()
    s.sparrow_cache = None
    assert s.apply(p) == changed
    s.restore()


def test_fold_allocates_one_target_per_layer(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import fold

    writers = [torch.nn.Linear(1, 1, bias=False) for _ in range(2)]
    s = NS(local=NS(), refinement_pool=NS(prompts=["1", "2"]), system="",
           writers={0: writers}, factors=dict.fromkeys(w.weight for w in writers),
           original={w.weight: w.weight.clone() for w in writers})
    monkeypatch.setattr(fold, "generated_plan", lambda *a, **kw: ([], torch.arange(2), ""))
    captures = []

    def capture(session, plan, i, keys, **kwargs):
        captures.append(keys)
        return {"projection": torch.tensor([[1.], [0.]]), **{key: torch.ones(2, 1) for key in keys}}

    monkeypatch.setattr(sparrow, "_capture", capture)
    p = dict(writers=[[0, 0], [0, 1]], ridge=.01, passes=2)
    updates = fold.fit(s, p, [True, True], [True, False], [[1], [2]])
    total = sum(float(axis @ coeff) for axis, coeff in updates.values())
    assert total == pytest.approx(1., abs=.01)
    assert len(captures) == 1


def test_generated_plan_strips_padding_and_rejects_invalid_masks(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering.sparrow_inputs import generated_plan

    s = fixture(monkeypatch)
    local = s.local
    local.tokenizer.pad_token_id = 0
    mask = torch.tensor([[0, 1, 1, 0]])
    local.batch = lambda rows: dict(input_ids=torch.tensor([[0, 3, 4, 0]]), attention_mask=mask)
    args = local, [object()], [[5, 6]], [True]
    plan, rows, _ = generated_plan(*args)
    assert plan[0][0]["input_ids"].tolist() == [[3, 4, 5]]
    assert plan[0][2].tolist() == [1, 2] and rows.tolist() == [0, 0]
    for bad in ([0, 2, 1, 0], [1, 0, 1, 0], [0, 0, 0, 0]):
        mask[0] = torch.tensor(bad)
        with pytest.raises(IneligibleFit, match="mask"):
            generated_plan(*args)


def test_disk_capture_replays_same_backfit(tmp_path):
    pytest.importorskip("safetensors")
    from lucid2.modifiers.shared_subspace_steering.sparrow_inputs import capture_group

    gen = torch.Generator().manual_seed(2)
    n, width = 257, 136
    x = torch.randn(n, width, generator=gen)
    shift = torch.randn(n, generator=gen)
    reach = torch.ones(n, 1)
    axis = torch.ones(1, 8)
    session = NS(sparrow_cache=tmp_path)
    params = dict(writers=[[0, 0], [1, 0]], passes=2, ridge=.01, reference_weight=10.)

    def run(collect):
        data = capture_group(session, "test", [0, 1], axis, collect)
        return sparrow.backfit(shift, torch.arange(n) < 100,
                               lambda i: (data[i], reach, reach), params)

    fresh, error = run(lambda: {0: x, 1: x.flip(0), "projection": shift})
    cached, replay_error = run(lambda: pytest.fail("missed disk cache"))
    assert torch.equal(error, replay_error)
    assert all(torch.equal(cached[i], fresh[i]) for i in fresh)


def test_capture_recovers_malformed_checksum(tmp_path):
    from safetensors.torch import save_file
    from lucid2.modifiers.shared_subspace_steering.sparrow_inputs import capture_group
    from types import SimpleNamespace

    session = SimpleNamespace(sparrow_cache=tmp_path)
    args = (session, "key", (), torch.ones(1))
    capture_group(*args, lambda: {0: torch.ones(1)})
    path = next(tmp_path.glob("*.safetensors"))
    save_file({"checksum": torch.zeros(2, 32, dtype=torch.uint8)}, path)
    assert capture_group(*args, lambda: {0: torch.zeros(1)})[0].item() == 0
    assert capture_group(*args, lambda: pytest.fail("cache miss"))[0].item() == 0


@pytest.mark.parametrize("policy", [1, 2, 6])
def test_matched_refinement_journal_replay_and_export(tmp_path, monkeypatch, policy):
    pytest.importorskip("optuna")
    from lucid2.search import study, audit
    from lucid2.search.finalists import Finalists
    from lucid2.eval.scorers.compliance_scorer import ComplianceScorer
    from lucid2.search.replay import replay
    from lucid2.reporting.cards import _sparrow_lines
    from lucid2.reporting.techniques import trial_techniques

    s = fixture(monkeypatch)
    s.sparrow_refinement = policy
    s.local.settings = NS(batch_size=2, drift_tokens=None, kl_mode="first")
    calls = []
    def generate(prompts, seed):
        calls.append(seed)
        return ["yes"] * len(prompts)
    s.generate = generate
    monkeypatch.setattr(study, "first_token_monitor", lambda *_: lambda: [.003])
    scorer = ComplianceScorer([dict(text="private-pilot-fixture-54894", keywords=["yes"])] * 2)
    stock = {k: v.clone() for k, v in s.local.model.state_dict().items()}

    def run():
        return study.run_study(
            tmp_path, identity={"fixture": 1}, budget=0, seed=10, session=s,
            scorer=scorer, applied=True, propose=scheduler(s, None, 10, max_kld=.1, sparrow_trials=12),
            sampler=pytest.importorskip("optuna").samplers.RandomSampler(seed=10),
            kl_prompts=("control",), finalists=Finalists(2, 2, 2, .01), refinement_trials=0,
            diagnostics=(lambda *args, **kwargs: None) if policy == 6 else None,
        )

    winner = run()
    report = study.ranking(tmp_path)
    assert report["attempts"] == 12
    assert report["projection_bindings"]["sparrow_refinement"] == policy
    pilots = [t for t in report["trials"] if t.get("sparrow_pilot")]
    assert [t["trial"] for t in sorted(pilots, key=lambda t: t["trial"])] == [4, 8]
    checkpoint = audit.payload(report)
    assert checkpoint["architecture"]["sparrow_refinement"] == policy
    assert sparrow.trial_timing.get() is None
    timings = [t.get("audit", {}).get("sparrow_timing") for t in checkpoint["trials"]]
    if policy == 6:
        assert any(t and t["fit_seconds"] > 0 and t["capture_seconds"] > 0 for t in timings)
    else:
        assert not any(timings)
    if policy == 6:
        pair = next(t for t in checkpoint["trials"] if t["phase_reason"] == "gate_pair")
        parent = next(t for t in report["trials"] if t["trial"] == pair["sparrow_parent"])
        assert pair["parameters"] == dict(parent["parameters"], gate=0.)
    assert b"private-pilot-fixture-54894" not in audit.encode(checkpoint)
    count = len(calls)
    assert run().number == winner.number and len(calls) == count
    assert all(torch.equal(v, stock[k]) for k, v in s.local.model.state_dict().items())
    row = next(t for t in report["trials"] if t["phase_reason"] == "writer_prune")
    assert replay(s, row) == row["digest"]
    assert "omission" in " ".join(_sparrow_lines(row["parameters"], row["sparrow_stats"]))
    assert any(
        name == "SPARROW writer omission" for _, name in trial_techniques(row))
    s.save(tmp_path)
    clone = torch.nn.Sequential(Block(), Block())
    clone.load_state_dict(torch.load(tmp_path / "state", weights_only=True))
    assert all(torch.equal(v, clone.state_dict()[k]) for k, v in s.local.model.state_dict().items())
    s.restore()
    assert all(torch.equal(v, stock[k]) for k, v in s.local.model.state_dict().items())


def test_ordinary_sparrow_read_backtracks_in_one_attempt(monkeypatch):
    optuna = pytest.importorskip("optuna")
    s = fixture(monkeypatch)
    s.memory = {1: object()}
    s.sparrow_refinement = 1
    s.sparrow_stats = {}
    monkeypatch.setattr(s, "apply", lambda p: str(p["read"]))
    propose = scheduler(s, None, 18, max_kld=.01, sparrow_trials=2)
    study = optuna.create_study(directions=["maximize", "minimize"])
    trial = study.ask()
    trial.set_user_attr("parameters", params(s))
    trial.set_user_attr("mean_kl", .002)
    trial.set_user_attr("cursor", 1000)
    study.tell(trial, [.8, .002])
    trial = study.ask()
    p = propose(trial, probe_kl=lambda d: .002 + .015 * float(d)**2)
    assert 0 < p["read"] < 1 and p["write"] == 0 and trial.number == 1
    probes = trial.user_attrs["readout_probes"]
    assert probes[0]["mean_kl"] >= .01 > probes[-1]["mean_kl"]
    assert trial.user_attrs["digest"] == str(p["read"])


def test_subset_rejects_foreign_repeated_and_reordered_sites(monkeypatch):
    s = fixture(monkeypatch)
    p = params(s)
    original = p["writers"]
    subset = dict(p, writers=original[:1], subset=original)
    subset.pop("clip_feedback", None)
    sparrow.validate(s, subset)
    for sites in ([[99, 0]], original[:1] * 2, original[::-1], original):
        with pytest.raises(ValueError, match="Invalid SPARROW"):
            sparrow.validate(s, dict(subset, writers=sites))
    from lucid2.reporting.cards import _sparrow_lines
    from lucid2.reporting.techniques import trial_techniques
    assert "omission" not in " ".join(_sparrow_lines(p, None))
    assert not any(name == "SPARROW writer omission" for _, name in trial_techniques({"parameters": p}))


def test_normalized_feedback_requires_a_measured_site_and_preserves_direct_fit(monkeypatch):
    from lucid2.search.sampler import token_family
    from lucid2.search.schedule import token_variant

    session = fixture(monkeypatch)
    p = params(session)
    t = NS(number=3, value=.25, user_attrs=dict(parameters=p, mean_kl=.01))
    variant = dict(p, post_norm=True)
    with pytest.raises(ValueError, match="Invalid SPARROW"):
        sparrow.validate(session, variant)
    assert "post_norm" not in token_variant(session, [t], [t], .05)[0]
    session.sparrow_norms = {tuple(p["writers"][0]): torch.nn.RMSNorm(4)}
    assert token_variant(session, [t], [t], .05) == (variant, 3)
    assert token_family(p) != token_family(variant)
    sparrow.validate(session, variant)
    child = dict(variant, writers=p["writers"][1:], subset=p["writers"])
    child.pop("clip_feedback")
    sparrow.subset_options(session, child)
    assert "post_norm" not in child
    sparrow.validate(session, child)


@pytest.mark.parametrize("padding", ["left", "right"])
def test_answer_boundary_uses_each_last_valid_token_and_separates_cache(monkeypatch, padding):
    s = fixture(monkeypatch, padding=padding)
    _, _, ordinary, _ = sparrow._plan(s)
    batches, reference, digest, _ = sparrow._plan(s, answer_boundary=True)
    assert digest != ordinary
    assert reference.tolist() == [True] * 3 + [False] * 3
    for rows, (size, width), positions, _ in batches:
        mask = s.local.batch(rows)["attention_mask"]
        assert positions.tolist() == [
            i * width + int(mask[i].nonzero()[-1, 0]) for i in range(size)
        ]
    with pytest.raises(IneligibleFit, match="budget"):
        sparrow._plan(s, 5, answer_boundary=True)


def test_boundary_proposal_requires_answer_prefix_and_replays(monkeypatch):
    from lucid2.reporting.cards import _sparrow_lines
    from lucid2.search.replay import replay
    from lucid2.search.sampler import token_family

    s = fixture(monkeypatch)
    original = list(sparrow.locations(s))
    assert not any(p.get("answer_boundary") for p in original)
    s.local.tokenizer._lucid2_answer_prefix = "fixture"
    planned = list(sparrow.locations(s))
    assert [p for p in planned if not p.get("answer_boundary")] == original
    p = next(p for p in planned if p.get("answer_boundary"))
    assert token_family(p) != token_family(dict(p, answer_boundary=None))
    stock = [m.weight.clone() for layer in s.writers.values() for m in layer]
    digest = s.apply(p)
    stats = dict(s.sparrow_stats)
    assert stats["positions"] == 6
    assert "answer boundary" in " ".join(_sparrow_lines(p, stats)).lower()
    assert "answer boundary" not in " ".join(_sparrow_lines(original[0], {})).lower()
    s.restore()
    assert replay(s, dict(parameters=p, sparrow_stats=stats)) == digest
    s.restore()
    assert all(torch.equal(w, m.weight) for w, m in zip(stock, [m for layer in s.writers.values() for m in layer]))
    del s.local.tokenizer._lucid2_answer_prefix
    with pytest.raises(ValueError, match="SPARROW"):
        s.apply(p)


@pytest.mark.parametrize("change", ["layout", "weight"])
def test_boundary_reuses_only_matching_calibration(monkeypatch, change):
    s = fixture(monkeypatch)
    s.local.tokenizer._lucid2_answer_prefix = "fixture"
    s = engine.Session(s.local, s.good, s.bad)
    p = next(p for p in sparrow.locations(s) if p.get("answer_boundary"))
    calls = len(s.local.calls)
    digest = s.apply(p)
    assert len(s.local.calls) == calls
    s.restore()
    assert s.apply(p) == digest
    s.restore()
    assert len(s.local.calls) == calls
    if change == "layout":
        s.local.batch_size = 1
    else:
        with torch.no_grad():
            s.writers[0][0].weight.add_(.01)
    s.apply(p)
    assert len(s.local.calls) > calls
    s.restore()


def test_boundary_window_shares_the_limit_before_subtracting(monkeypatch):
    s = fixture(monkeypatch)
    s.local.tokenizer._lucid2_answer_prefix = "fixture"
    p = dict(params(s), answer_boundary=True, passes=1, column_fraction=.5, window_limit=.02)
    p.pop("clip_feedback", None)
    sparrow.validate(s, p)
    axes, factors, stats = sparrow.prepare(s, p, {})
    assert len(factors) == 2
    assert stats["feedback_clipped"] == 2
    for key, factor in factors.items():
        norm = s.writers[key][0].weight.norm()
        assert factor.count_nonzero() <= 2
        assert float(p["strength"] * factor.norm() / norm) == pytest.approx(.01)
    with pytest.raises(ValueError, match="SPARROW"):
        sparrow.validate(s, dict(p, window_limit=-1.))


def test_sparse_boundary_directions_ignore_right_padding(monkeypatch):
    def fit(padding):
        s = fixture(monkeypatch, padding=padding)
        s.local.tokenizer._lucid2_answer_prefix = "fixture"
        p = next(p for p in sparrow.locations(s) if "window_limit" in p)
        return sparrow.prepare(s, p, {})[:2]

    left, right = fit("left"), fit("right")
    for expected, actual in zip(left, right):
        torch.testing.assert_close(actual, expected)


def test_boundary_keeps_reasoning_modes_on_ordinary_windows(monkeypatch):
    s = fixture(monkeypatch)
    s.local.tokenizer._lucid2_answer_prefix = "fixture"
    s.modes = {"low": {}, "high": {}}
    plans = list(sparrow.locations(s))
    boundary = next(p for p in plans if p.get("answer_boundary") and len(p["writers"]) > 1)
    assert "axis_modes" not in boundary and "aligned_modes" not in boundary
    assert "window_limit" in boundary
    ordinary = next(p for p in plans if not p.get("answer_boundary"))
    assert ordinary["axis_modes"] == ["low", "high"] and ordinary["aligned_modes"]
    sparrow.validate(s, boundary)
    with pytest.raises(ValueError, match="SPARROW"):
        sparrow.validate(s, dict(boundary, axis_modes=ordinary["axis_modes"]))


def test_boundary_parameters_are_tuned_and_replayable(monkeypatch):
    from lucid2.search.sampler import proposals
    from lucid2.reporting.cards import _sparrow_lines

    s = fixture(monkeypatch)
    s.local.tokenizer._lucid2_answer_prefix = "fixture"
    p = next(p for p in locations(s) if "window_limit" in p)
    p["location"] = 0
    assert "Shared residual direction" in " ".join(_sparrow_lines(p, {}))
    assert "Layer residual directions" in " ".join(_sparrow_lines(dict(p, layer_axes=True), {}))
    q = next(proposals([p], [], 221))
    assert q["window_limit"] != p["window_limit"]
    assert q["column_fraction"] != p["column_fraction"]
    digest = s.apply(q)
    s.restore()
    assert digest and s.apply(q) == digest
    s.restore()


def test_shared_and_layer_boundary_projections_are_compared(monkeypatch):
    from lucid2.search.schedule import token_variant
    from lucid2.search.balance import Observation
    from lucid2.search.sampler import token_family

    s = fixture(monkeypatch)
    s.local.tokenizer._lucid2_answer_prefix = "fixture"
    p = next(p for p in locations(s) if "window_limit" in p)
    assert not p.get("layer_axes")
    row = Observation(0, dict(parameters=p, mean_kl=.02), .7, .2)
    q, _ = token_variant(s, [row], [row], .05)
    assert q == dict(p, layer_axes=True)
    assert token_family(q) != token_family(p)
    shared = s.apply(p)
    s.restore()
    separate = s.apply(q)
    s.restore()
    assert shared and separate and shared != separate


def boundary_fixture(monkeypatch):
    s = fixture(monkeypatch)
    s.local.tokenizer._lucid2_answer_prefix = "fixture"
    s = engine.Session(s.local, s.good, s.bad)
    p = next(p for p in sparrow.locations(s) if "window_limit" in p)
    return s, dict(p, layer_axes=True, column_fraction=1.0)


@pytest.mark.parametrize("change", ["weights", "layout"])
def test_boundary_invalidated_directions_match_fresh_session(monkeypatch, change):
    s, p = boundary_fixture(monkeypatch)
    s.apply(p)
    s.restore()
    if change == "weights":
        s.writers[0][0].weight[0, 2].add_(2)
    else:
        s.good[0] = "3"
    fresh = engine.Session(s.local, s.good, s.bad)
    expected = fresh.apply(p)
    fresh.restore()
    assert s.apply(p) == expected
    s.restore()


@pytest.mark.parametrize("strength", [0.001, 1.5])
def test_boundary_layer_fit_matches_dense_residual(monkeypatch, strength):
    s, p = boundary_fixture(monkeypatch)
    p["strength"] = strength
    axes, factors, stats = sparrow.prepare(s, p, {})
    source = p["source"]
    axis, center, gap = sparrow.axis_and_target(s.g[source], s.b[source])
    states = torch.cat([s.g[source], s.b[source]])
    shift = sparrow.request(states @ axis[0], center, gap, p["gate"], p["slide"])
    remaining = shift.double()[:, None] * axis.double()
    weights = torch.ones(len(shift), dtype=torch.double)
    weights[:len(s.good)] = p["reference_weight"]
    for layer, slot in p["writers"]:
        x = s.x[layer, slot].double()
        direction = axes[layer].double()
        gram = x.T @ (weights[:, None] * x)
        penalty = p["ridge"] * gram.trace() / x.size(1)
        rhs = x.T @ (weights[:, None] * remaining) @ direction.T
        solution = torch.linalg.solve(gram + penalty * torch.eye(x.size(1)), rhs)
        cap = p["window_limit"] / len(p["writers"]) * s.writers[layer][slot].weight.norm()
        solution *= min(1., float(cap / (p["strength"] * solution.norm())))
        torch.testing.assert_close(factors[layer], solution, rtol=1e-5, atol=1e-8)
        remaining -= x @ solution @ direction
    assert stats["residual_ratio"] == pytest.approx(float(remaining.norm() / shift.norm()))


def test_boundary_clipping_is_visible_per_writer(monkeypatch):
    s, p = boundary_fixture(monkeypatch)
    s.apply(dict(p, window_limit=.01))
    assert s.sparrow_stats["feedback_clipped"] == 2
    for info in s.writer_stats.values():
        assert info["clipped"] and 0 < info["applied"] < p["strength"]
    s.restore()


@pytest.mark.parametrize("boundary", [True, False])
def test_only_boundary_plans_change_study_identity(monkeypatch, boundary):
    import hashlib
    import json

    s = fixture(monkeypatch)
    if boundary:
        s.local.tokenizer._lucid2_answer_prefix = "fixture"
    windows = [p for p in locations(s) if p["fit"] == "sparrow"]
    previous = hashlib.sha256(json.dumps(windows, sort_keys=True).encode()).hexdigest()
    current = scheduler(s, 2, 19).sparrow_plan
    assert (previous != current) == boundary
    assert scheduler(s, 2, 19).sparrow_plan == current


def test_boundary_replay_export_and_bad_digest_restoration(monkeypatch, tmp_path):
    from lucid2.reporting.cards import _sparrow_lines
    from lucid2.search.replay import replay

    s, p = boundary_fixture(monkeypatch)
    p["window_limit"] = .01
    stock = {k: v.clone() for k, v in s.local.model.state_dict().items()}
    digest = s.apply(p)
    stats = s.sparrow_stats.copy()
    assert "Writers capped during fitting** 2" in " ".join(_sparrow_lines(p, stats))
    s.restore()
    with pytest.raises(ValueError, match="capture differs"):
        replay(s, dict(parameters=p, sparrow_stats=dict(stats, capture_digest="invalid")))
    for k, v in s.local.model.state_dict().items():
        assert torch.equal(v, stock[k])
    assert replay(s, dict(parameters=p, sparrow_stats=stats)) == digest
    s.save(tmp_path)
    loaded = torch.load(tmp_path / "state", weights_only=True)
    for k, v in s.local.model.state_dict().items():
        assert torch.equal(v, loaded[k])
    s.restore()


@torch.no_grad()
def test_sparse_normalized_measurement_preserves_fit(monkeypatch):
    from lucid2.search.replay import replay
    from lucid2.reporting.cards import _sparrow_lines

    s, p = boundary_fixture(monkeypatch)
    p.pop("layer_axes")
    p.update(column_fraction=.5, window_limit=.05)
    stock = {i: s.writers[i][j].weight.detach().clone() for i, j in p["writers"]}
    direct = s.apply(p)
    assert "normalized_residual_ratio" not in s.sparrow_stats
    s.restore()
    s.boundary_norms = {(i, j): torch.nn.RMSNorm(4, eps=1e-6) for i, j in p["writers"]}
    for post in s.boundary_norms.values():
        post.weight.copy_(torch.tensor([.5, 1., 1.5, 2.]))
    assert s.apply(p) == direct
    stats = s.sparrow_stats.copy()
    assert "Normalized residual" in " ".join(_sparrow_lines(p, stats))
    source = p["source"]
    a, center, gap = sparrow.axis_and_target(s.g[source], s.b[source])
    states = torch.cat([s.g[source], s.b[source]])
    shift = sparrow.request(states @ a[0], center, gap, p["gate"], p["slide"])
    residual = shift.double().clone()
    for i, j in p["writers"]:
        inputs = s.x[i, j]
        post = s.boundary_norms[i, j]
        change = post(s.writers[i][j](inputs)) - post(inputs @ stock[i].T)
        residual -= (change @ a[0]).double() / p["strength"]
    assert stats["normalized_residual_ratio"] == pytest.approx(float(residual.norm() / shift.norm()), abs=1e-6)
    s.restore()
    assert replay(s, dict(parameters=p, sparrow_stats=stats)) == direct
    s.restore()
    post.weight.fill_(float("nan"))
    assert s.apply(p) == direct
    assert "normalized_residual_ratio" not in s.sparrow_stats
    s.restore()
    s.boundary_norms.pop(tuple(p["writers"][-1]))
    assert s.apply(p) == direct
    assert "normalized_residual_ratio" not in s.sparrow_stats
    s.restore()


@pytest.mark.parametrize("prefix,custom", [(False, False), (True, False), (True, True)])
def test_dense_boundary_replay_requires_verified_storage(monkeypatch, prefix, custom):
    s = fixture(monkeypatch)
    if prefix:
        s.local.tokenizer._lucid2_answer_prefix = "fixture"
    if custom:
        s.writers[0][0].s3_project = lambda w: w

    def measure(*args):
        args[-1].update({(i, 0): torch.nn.RMSNorm(4) for i in (0, 1)})
        return {i: {0: dict(kind="norm", rms_scale=[1.] * 4, rms_eps=1e-6,
                            pointwise=True, probed_ratio=.25)} for i in (0, 1)}

    monkeypatch.setattr(engine.scan, "measure", measure)
    session = engine.Session(s.local, s.good, s.bad)
    assert ((0, 0) in session.boundary_norms) == (prefix and not custom)
    assert ((1, 0) in session.boundary_norms) == prefix
    assert not session.sparrow_norms


@pytest.mark.parametrize("field,limit", [("window_limit", .6), ("column_fraction", 1.)])
def test_boundary_winner_cannot_expand_past_hard_limit(monkeypatch, field, limit):
    from lucid2.search.balance import Observation
    from lucid2.search.sampler import adaptive_range, FloatDistribution, proposals

    s = fixture(monkeypatch)
    s.local.tokenizer._lucid2_answer_prefix = "fixture"
    p = next(p for p in locations(s) if "window_limit" in p)
    p.update(location=0, window_limit=.3, column_fraction=.075)
    p[field] = limit
    row = Observation(0, dict(parameters=p, mean_kl=.026), 31 / 32, .2)
    for candidate in proposals([p], [row], 888, max_kld=.05):
        sparrow.validate(s, candidate)
    space = FloatDistribution(.01, limit, log=True)
    assert adaptive_range(field, space, [row], .05).high == limit


def test_tuned_boundary_neighbor_deploys_and_replays(monkeypatch):
    from lucid2.search.balance import Observation
    from lucid2.search.replay import replay
    from lucid2.search.sampler import proposals

    s = fixture(monkeypatch)
    s.local.model.append(Block())
    s.local.tokenizer._lucid2_answer_prefix = "fixture"
    monkeypatch.setattr(
        engine.scan, "measure", lambda *a: {i: {0: {"kind": "clean"}} for i in range(3)}
    )
    s = engine.Session(s.local, s.good, s.bad)
    plan = [p for p in locations(s) if "window_limit" in p]
    base = next(p for p in plan if len(p["writers"]) == 3)
    anchor = dict(base, layer_axes=True, column_fraction=.75, window_limit=.31)
    stock = {k: v.clone() for k, v in s.local.model.state_dict().items()}
    original = s.apply(anchor)
    s.restore()
    history = [Observation(0, dict(parameters=anchor, mean_kl=.02, digest=original), 1., .5)]
    candidate = next(proposals(plan, history, 23, max_kld=.05))
    assert candidate["writers"] != anchor["writers"]
    for key in ("layer_axes", "column_fraction", "window_limit"):
        assert candidate[key] == anchor[key]
    digest = s.apply(candidate)
    row = dict(parameters=candidate, sparrow_stats=s.sparrow_stats.copy())
    s.restore()
    assert digest and digest != original and replay(s, row) == digest
    s.restore()
    for key, weight in s.local.model.state_dict().items():
        assert torch.equal(weight, stock[key])


@torch.no_grad()
def test_pruning_recovery_deploys_distinct_edits_and_replays_cold(monkeypatch):
    pytest.importorskip("optuna")
    from lucid2.search.balance import Observation
    from lucid2.search.replay import replay
    from lucid2.search.sparrow_refine import refine

    s, parent = boundary_fixture(monkeypatch)
    stock = {k: v.clone() for k, v in s.local.model.state_dict().items()}
    child = dict(parent, subset=parent["writers"], writers=parent["writers"][:1])
    layer, slot = child["writers"][0]
    weight = s.writers[layer][slot].weight
    original = weight.clone()

    def deploy(p):
        digest = s.apply(p)
        change = (weight - original).norm() / original.norm()
        row = dict(parameters=p, sparrow_stats=s.sparrow_stats.copy(),
                   writer_stats=s.writer_stats.copy())
        s.restore()
        s.release_caches()
        assert digest and replay(s, row) == digest
        s.restore()
        for name, tensor in s.local.model.state_dict().items():
            assert torch.equal(tensor, stock[name])
        return digest, float(change), row

    # Synthetic measurements give a fourth-root multiplier of one half.
    # The single retained writer saturates below the original window limit.
    base_digest, _, base = deploy(parent)
    child_digest, change, pruned = deploy(child)
    assert change == pytest.approx(.4)
    base.update(mean_kl=.002)
    pruned.update(mean_kl=.032, sparrow_parent=0, phase_reason="writer_prune")
    rows = [Observation(0, base, .8, .1), Observation(1, pruned, 1., .6)]
    history = rows.copy()
    digests = {base_digest, child_digest}
    for axis, expected in (("window_limit", .2), ("strength", child["strength"] / 2)):
        q, origin, reason = refine(rows, history, .05, session=s)
        assert (origin, reason) == (1, "prune_" + axis)
        assert q == dict(child, **{axis: expected})
        digest, change, row = deploy(q)
        assert digest not in digests
        digests.add(digest)
        if axis == "window_limit":
            assert change == pytest.approx(expected)
        else:
            assert .2 < change < .4
        history.append(NS(user_attrs=row))


def test_local_gain_stops_on_small_capped_weight_changes_unless_scores_improve(monkeypatch):
    from dataclasses import replace
    from lucid2.search.balance import Observation
    from lucid2.search.sparrow_refine import flat_gain, stronger

    session, base = boundary_fixture(monkeypatch)

    def weights():
        return torch.cat([session.writers[i][j].weight.flatten() for i, j in base["writers"]])

    stock = weights()
    rows, updates = [], []
    for index, slide in enumerate((.75, 1.)):
        p = dict(base, location=0, slide=slide, window_limit=.01)
        digest = session.apply(p)
        rows.append(Observation(index, dict(
            parameters=p, digest=digest, sparrow_stats=session.sparrow_stats.copy(), mean_kl=.02,
        ), .75, .5))
        updates.append(weights() - stock)
        session.restore()
        assert torch.equal(weights(), stock)

    assert rows[0].user_attrs["digest"] != rows[1].user_attrs["digest"]
    assert (updates[1] - updates[0]).norm() < .001 * updates[0].norm()
    assert flat_gain(rows[1], rows, .06)
    assert stronger(rows[1], rows, .06) is None
    rows[1] = replace(rows[1], score=.9)
    assert not flat_gain(rows[1], rows, .06)
    assert stronger(rows[1], rows, .06) > base["strength"]


def test_shifted_source_replays_and_exports_only_retained_writers(monkeypatch, tmp_path):
    from lucid2.search.balance import Observation
    from lucid2.search.replay import replay
    from lucid2.search.sparrow_refine import explore_window

    s = fixture(monkeypatch, depth=4)
    plan = [p for p in locations(s) if p["fit"] == "sparrow"]
    parent = next(p for p in plan if p["source"] == 1 and len(p["writers"]) == 2)
    done = [Observation(0, dict(parameters=parent, mean_kl=.02, phase_reason="writer_explore"), .9, .5),
            Observation(1, dict(parameters=plan[0], mean_kl=.02), .5, .5)]
    q, anchor, reason = explore_window(s, plan, [3, 2, 1, 0], done, done, set(), .06)
    assert (anchor, reason) == (0, "source_compare")
    assert q["source"] > 1 and q["writers"] == parent["writers"]
    assert len(q["subset"]) > len(q["writers"])
    stock = [w.clone() for w in s.local.model.parameters()]
    digest = s.apply(q)
    stats = s.writer_stats.copy()
    s.restore()
    assert all(torch.equal(a, b) for a, b in zip(stock, s.local.model.parameters()))
    assert replay(s, {"parameters": q, "writer_stats": stats}) == digest
    s.save(tmp_path)
    clone = torch.nn.Sequential(*(Block() for _ in stock))
    clone.load_state_dict(torch.load(tmp_path / "state", weights_only=True))
    for i, (original, edited, loaded) in enumerate(zip(stock, s.local.model.parameters(), clone.parameters())):
        assert torch.equal(edited, loaded)
        assert torch.equal(original, loaded) == (i >= 2)
    s.restore()


def test_unmasked_boundary_feedback_replay_export(monkeypatch, tmp_path):
    from lucid2.reporting.cards import _sparrow_lines
    from lucid2.reporting.techniques import _tested_features
    from lucid2.search.replay import replay
    from lucid2.search.sparrow_refine import boundary_probe

    s, sparse = boundary_fixture(monkeypatch)
    from lucid2.search import schedule
    donor = schedule.Observation(3, dict(parameters=sparse, mean_kl=.01), .9, .1)
    q, _, _ = boundary_probe([sparse], [donor], [], set(), .05)
    label = "SPARROW unmasked boundary feedback"
    assert label in set(_tested_features(q)) and label not in set(_tested_features(sparse))
    assert "Unmasked boundary feedback" in " ".join(_sparrow_lines(q, {}))
    assert "Unmasked boundary feedback" not in " ".join(_sparrow_lines(sparse, {}))
    stock = {k: v.clone() for k, v in s.local.model.state_dict().items()}
    digest = s.apply(q)
    attrs = dict(parameters=q, sparrow_stats=s.sparrow_stats.copy())
    s.restore()
    assert digest and replay(s, attrs) == digest
    s.save(tmp_path)
    loaded = torch.load(tmp_path / "state", weights_only=True)
    assert all(torch.equal(loaded[k], v) for k, v in s.local.model.state_dict().items())
    s.restore()
    assert all(torch.equal(stock[k], v) for k, v in s.local.model.state_dict().items())


@pytest.mark.parametrize("mode", ["pass_compare", "alternating", "single"])
def test_matched_attention_refinement_round_trip(monkeypatch, tmp_path, mode):
    from lucid2.search.balance import Observation
    from lucid2.search.replay import replay
    from lucid2.search.sparrow_refine import refine

    session = fixture(monkeypatch, depth=4)
    p = next(q for q in locations(session) if q["fit"] == "sparrow" and len(q["writers"]) == 4)
    parent = Observation(0, dict(parameters=p, mean_kl=.01), .75, .1)
    history = [parent]
    if mode == "pass_compare":
        history.append(NS(user_attrs=dict(phase_reason="writer_prune")))
    else:
        parent.user_attrs["rejected"] = [
            dict(p, writers=kept, subset=p["writers"]) for kept in (p["writers"][2:], p["writers"][:2])
        ]
        if mode == "single":
            parent.user_attrs["rejected"].extend(
                dict(p, writers=p["writers"][offset::2], subset=p["writers"]) for offset in range(2)
            )
    q, _, kind = refine([parent], history, .05, session=session)
    if mode == "pass_compare":
        assert kind == mode and q == dict(p, passes=1)
    else:
        assert kind == "writer_prune"
        assert q["writers"] == (p["writers"][::2] if mode == "alternating" else p["writers"][:1])
    model = session.local.model
    stock = {k: v.clone() for k, v in model.state_dict().items()}
    digest = session.apply(q)
    assert digest
    attrs = dict(parameters=q, sparrow_stats=session.sparrow_stats)
    session.save(tmp_path)
    saved = torch.load(tmp_path / "state", weights_only=True)
    session.restore()
    assert all(torch.equal(v, stock[k]) for k, v in model.state_dict().items())
    session.release_caches()
    assert replay(session, attrs) == digest
    assert all(torch.equal(v, saved[k]) for k, v in model.state_dict().items())
    session.restore()


@pytest.mark.parametrize("subset_first", [False, True])
def test_saturated_writer_matches_across_enclosures(monkeypatch, subset_first):
    from lucid2.search.schedule import saturated_fit

    s = fixture(monkeypatch, depth=3)
    plan = [p for p in locations(s) if p["fit"] == "sparrow" and p["source"] == 1]
    single = next(p for p in plan if len(p["writers"]) == 1)
    full = next(p for p in plan if len(p["writers"]) > 1)
    subset = dict(single, location=full["location"], span=full["span"], subset=full["writers"])
    first, second = (subset, single) if subset_first else (single, subset)
    digest = s.apply(first)
    prior = NS(user_attrs=dict(parameters=first, writer_stats=s.writer_stats))
    s.restore()
    s.release_caches()
    higher = dict(second, strength=2 * first["strength"])
    assert digest and s.apply(higher) == digest
    s.restore()
    assert saturated_fit(higher, [prior])
    assert not saturated_fit(dict(higher, gate=0.), [prior])


def test_activation_and_feedback_factor_reuse(monkeypatch):
    s = fixture(monkeypatch)
    p = dict(params(s), clip_feedback=True)
    s.apply(p)
    s.restore()
    calls = len(s.local.calls)
    stats = {}
    token = sparrow.trial_timing.set(stats)
    try:
        q = dict(p, strength=p["strength"] / 2)
        digest = s.apply(q)
        s.restore()
        assert stats["factor_hits"] >= 2
        changed = dict(p, ridge=p["ridge"] * 2)
        changed_digest = s.apply(changed)
        s.restore()
        assert stats["capture_hits"] == 1 and len(s.local.calls) == calls
    finally:
        sparrow.trial_timing.reset(token)
    s.release_caches()
    assert s.apply(q) == digest
    s.restore()
    s.release_caches()
    assert s.apply(changed) == changed_digest
    s.restore()
    calls = len(s.local.calls)
    with torch.no_grad():
        next(s.local.model.parameters()).add_(.001)
    s.apply(p)
    s.restore()
    assert len(s.local.calls) > calls


def test_regression_modes_align_groups_restore_and_replay(monkeypatch):
    s = fixture(monkeypatch)
    p = next(p for p in locations(s) if p["fit"] == "regression")
    q = dict(p, regression_modes=["extra"])
    with pytest.raises(ValueError, match="calibration modes"):
        s.apply(q)
    planes = {i: torch.cat([s.g[i], s.b[i]]) * 2 for i in s.g}
    features = {i: s.x[i, 0] * 3 for i in s.writers}
    s.regression_modes = {"extra": (planes, features)}
    g, b, x = s._regression_data(q)
    i = p["writers"][0][0]
    n = len(s.good)
    assert torch.equal(g[i], torch.cat([s.g[i], s.g[i] * 2]))
    assert torch.equal(b[i], torch.cat([s.b[i], s.b[i] * 2]))
    assert torch.equal(x[i, 0][n:2*n], features[i][:n])
    assert torch.equal(x[i, 0][2*n:3*n], s.x[i, 0][n:])
    stock = s.writers[i][0].weight.clone()
    original = s.apply(p)
    s.restore()
    digest = s.apply(q)
    assert digest and digest != original
    s.restore()
    assert torch.equal(stock, s.writers[i][0].weight)
    s.release_caches()
    assert s.apply(q) == digest
    s.restore()


def test_regression_mode_discovery_and_cancellation(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import joint

    s = fixture(monkeypatch)
    s.local.settings = Settings(reasoning_calibration=True)
    s.local.template_options = {}
    s.local.tokenizer.chat_template = "reasoning_effort"
    batch = s.local.batch
    def render(rows):
        values = batch(rows)
        values["input_ids"] += {None: 0, "low": 1, "high": 2}[s.local.template_options.get("reasoning_effort")]
        return values

    s.local.batch = render
    rows = [engine.Prompt(s.system, t) for t in s.good + s.bad]
    joint._calibrate_modes(s, rows, engine.capture, s.writers, [rows[:2]])
    assert list(s.regression_modes) == ["low", "high"]
    p = next(p for p in locations(s) if p["fit"] == "regression")
    q = dict(p, regression_modes=list(s.regression_modes))
    assert s.apply(q)
    s.restore()
    s.regression_modes = {"low": ({i: -torch.cat([s.g[i], s.b[i]]) for i in s.g},
                                  {i: s.x[i, 0] for i in s.writers})}
    with pytest.raises(IneligibleFit, match="pooled regression contrast"):
        s.apply(dict(p, regression_modes=["low"]))
    assert not s.original


@pytest.mark.parametrize("bad_input", [True, False])
def test_invalid_alternate_mode_is_ineligible_without_touching_stock(monkeypatch, bad_input):
    s = fixture(monkeypatch)
    p = next(p for p in locations(s) if p["fit"] == "regression")
    planes = {i: torch.cat([s.g[i], s.b[i]]) for i in s.g}
    features = {i: s.x[i, 0].clone() for i in s.writers}
    i = p["writers"][0][0] if bad_input else next(i for i in planes if i != p["source"])
    (features if bad_input else planes)[i][0, 0] = float("nan")
    s.regression_modes = {"extra": (planes, features)}
    with pytest.raises(IneligibleFit, match="Nonfinite pooled"):
        s.apply(dict(p, regression_modes=["extra"]))
    assert not s.original
    assert s.apply(p)
    s.restore()
