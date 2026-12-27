# SPDX-License-Identifier: Apache-2.0
"""Numerical regression tests for fractional Q4 deployment."""

import json
from contextlib import ExitStack

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from safetensors.torch import save_file

from lucid2.modifiers.shared_subspace_steering.q4_codec import PackedQ4
from lucid2.modifiers.shared_subspace_steering.q4_linear import FractionalLinear, decode


@pytest.fixture
def writer(tmp_path):
    gen = torch.Generator().manual_seed(888)
    codes = torch.randint(256, (512, 256), dtype=torch.uint8, generator=gen)
    scales = torch.full((512, 2), 0.125, dtype=torch.half)
    parts = codes, scales, torch.full_like(scales, -7.5)
    model = torch.nn.Module()
    model.text = FractionalLinear(torch.nn.Linear(512, 512, bias=False), parts, "cpu")
    tensors = dict(zip(PackedQ4.composition_keys("text"), parts, strict=True))
    other = codes.flip(0), scales.clone(), parts[2].clone()
    model.second = FractionalLinear(torch.nn.Linear(512, 512, bias=False), other, "cpu")
    tensors.update(zip(PackedQ4.composition_keys("second"), other, strict=True))
    save_file(tensors, tmp_path / "stock.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, "stock.safetensors")})
    )
    with ExitStack() as stack:
        codec = PackedQ4(tmp_path, model, stack)
        codec.record = True
        yield codec, model


@pytest.mark.parametrize("rank,ratio", [(1, 0.05), (3, 0.1), (1, 0.4)])
def test_directional_projection(writer, rank, ratio):
    codec, model = writer
    module = model.text
    w = module.weight
    gen = torch.Generator().manual_seed(97)
    basis = torch.linalg.qr(torch.randn(len(w), rank, generator=gen)).Q
    change = basis @ torch.randn(rank, w.size(1), generator=gen)
    target = w.float() + change * (ratio * w.float().norm() / change.norm())
    plain = module.s3_project(target).float()
    codec.edited.clear()
    preview, _ = codec.project_fit(module, w, target, basis, 0.4, preview=True)
    assert not codec.edited
    fitted, stats = codec.project_fit(module, w, target, basis, 0.4)
    assert torch.equal(preview, fitted)
    assert torch.equal(fitted, decode(*(codec.edited[k] for k in codec.composition_keys("text"))))
    assert (fitted.double() - w.double()).norm() <= 0.4 * w.double().norm()
    if ratio == 0.4:
        assert (plain - w.float()).norm() > 0.4 * w.float().norm()
        assert stats["cap_adjusted"]
        assert stats["deployed_update_ratio"] > 0.38
    else:
        assert stats["q4_corrected_columns"] > 0
        before, after = target - plain, target - fitted.float()
        assert (basis.T @ after).norm() < (basis.T @ before).norm()
        assert after.norm() <= (target - w.float()).norm()

        def objective(error):
            return error.square().sum() + (basis.T @ error).square().sum()

        assert objective(after) < objective(before)
    assert torch.equal(w, module.weight)


def test_noop_and_zero_cap(writer):
    codec, model = writer
    module = model.text
    w = module.weight
    basis = torch.ones(len(w), 1)
    for step, limit in [(0.0, 0.4), (0.1, 0.0)]:
        actual, _ = codec.project_fit(module, w, w.float() + step, basis, limit)
        assert torch.equal(actual, w)
        assert not codec.edited


@pytest.mark.parametrize("normalized,boundary", [(False, False), (True, False), (True, True)])
def test_sparrow_subtracts_deployed_prediction(writer, monkeypatch, normalized, boundary):
    from functools import partial
    from types import SimpleNamespace

    from lucid2.modifiers.shared_subspace_steering import sparrow
    from lucid2.modifiers.shared_subspace_steering.engine import Session
    from lucid2.reporting.cards import _method_lines
    from lucid2.reporting.techniques import trial_techniques
    from lucid2.search.replay import replay

    codec, model = writer
    module = model.text
    gen = torch.Generator().manual_seed(211)
    n = 16
    ref = torch.arange(n) < 4
    axis = torch.nn.functional.normalize(torch.randn(1, 512, generator=gen))
    z = torch.randn(n, 512, generator=gen)
    shift = 50 * torch.randn(n, generator=gen)
    p = {
        "source": 1,
        "writers": [[1, 1], [0, 1]],
        "passes": 2,
        "strength": 1.7,
        "gate": 0.0,
        "reference_weight": 1.0,
        "ridge": 0.01,
        "clip_feedback": True,
    }
    for name, item in model.named_children():
        item.s3_deploy = partial(codec.deploy, name, "cpu")
    session = Session.__new__(Session)
    session.__dict__.update(
        codec=codec,
        writers={1: {1: module}, 0: {1: model.second}},
        local=SimpleNamespace(model=model),
        injection={},
        visits={},
        original={},
        sparrow_ff_sites=[(1, 1), (0, 1)],
        x={(i, 1): z for i in (0, 1)},
        g={1: axis * 0},
        b={1: axis},
    )
    monkeypatch.setattr(sparrow, "_plan", lambda *a, answer_boundary=False: ([], ref, "digest", ()))
    monkeypatch.setattr(
        sparrow,
        "_capture",
        lambda *a, **kw: {
            "projection": -shift,
            (1, 1): z,
            (0, 1): z,
        },
    )
    if normalized:
        norm = torch.nn.RMSNorm(512, eps=1e-5, dtype=torch.bfloat16)
        norm.requires_grad_(False)
        norm.weight.copy_(torch.linspace(0.3, 2., 512))
        session.sparrow_norms = {(1, 1): norm}
        session.specs = {1: {1: dict(kind="norm", rms_scale=norm.weight.tolist(), rms_eps=norm.eps)}}
        session.local.get_layers = lambda: [model.second, model.text]
        # Simulate the exact inputs seen by the packed writer.
        z = z.bfloat16().float()
    session._local_fit = lambda params: {}
    p.update(fit="sparrow", branches="feed_forward", span=2)
    without = p.copy()
    without.pop("clip_feedback")
    if boundary:
        session.local.tokenizer = SimpleNamespace(_lucid2_answer_prefix="fixture")
        session.sparrow_norms[0, 1] = norm
        session._boundary_key = ("digest", ())
        states = -shift[:, None] * axis
        reference, target = states[ref], states[~ref]
        session.g = dict.fromkeys((0, 1), reference)
        session.b = dict.fromkeys((0, 1), target)
        session.x = {(i, 1): z for i in (0, 1)}
        axis, center, _ = sparrow.axis_and_target(reference, target)
        shift = center - states @ axis[0]
        without.update(answer_boundary=True, window_limit=.4, column_fraction=.2, passes=1, ridge=1.)
        p = without.copy()
    plain = sparrow.prepare(session, without, {})
    assert "encoded_feedback" not in plain[2]
    if normalized and not boundary:
        direct = sparrow.prepare(session, p, {})
        assert "post_norm_writers" not in direct[2]
        p["post_norm"] = True
    prepared = sparrow.prepare(session, p, {})
    if normalized and not boundary:
        assert not torch.equal(prepared[1][0, 1], direct[1][0, 1])
    if not boundary:
        assert not torch.equal(prepared[1][0, 1], plain[1][0, 1])
    assert not codec.edited
    residual = shift.clone()
    gains = {}
    for key in ((1, 1), (0, 1)):
        module = session.writers[key[0]][1]
        w = module.weight
        a, b, _ = sparrow.projection(prepared, key, w, p["strength"])
        actual, _ = codec.project_fit(module, w, torch.addmm(w.float(), a, b), a, 0.4, preview=True)
        if normalized and (boundary or key == (1, 1)):
            base = norm(z.bfloat16() @ w.T).float()
            changed = norm(z.bfloat16() @ actual.T).float()
            residual -= (changed - base) @ axis[0] / p["strength"]
        else:
            residual -= z @ ((actual.float() - w.float()).T @ axis[0]) / p["strength"]
        requested = a.T @ (torch.addmm(w.float(), a, b) - w.float())
        observed = a.T @ (actual.float() - w.float())
        gains[f"{key[0]}.{key[1]}"] = float((requested * observed).sum() / requested.square().sum())
    expected = float(residual.norm() / shift.norm())
    if boundary:
        session.boundary_norms = session.sparrow_norms
    else:
        assert prepared[2]["residual_ratio"] == pytest.approx(expected, abs=1e-5)
        assert prepared[2]["encoded_feedback"]
        assert prepared[2].get("post_norm_writers", []) == ([[1, 1]] if normalized else [])
    assert "post_norm_writers" not in plain[2]
    stock = {name: value.clone() for name, value in model.state_dict().items()}
    digest = session.apply(p)
    assert digest and codec.edited
    if boundary:
        assert session.sparrow_stats["normalized_residual_ratio"] == pytest.approx(expected, abs=1e-5)
    for site, gain in gains.items():
        assert session.writer_stats[site]["projection_gain"] == pytest.approx(gain, abs=1e-6)
    row = {
        "parameters": p,
        "sparrow_stats": session.sparrow_stats,
        "writer_stats": session.writer_stats,
        "trial": 1,
    }
    card = "\n".join(_method_lines(row, "Winner", []))
    assert ("Encoding feedback" in card) == (not boundary)
    assert "Fractional Q4" in card
    assert ("Post-normalization feedback" in card) == (normalized and not boundary)
    technique = "Additional techniques", "post-normalization feedback"
    assert (technique in trial_techniques(row)) == (normalized and not boundary)
    assert "Grid refitting" in card and "Projection gain" in card
    live = {name: value.clone() for name, value in model.state_dict().items()}
    out = codec.source / "export"
    codec.export(out, model, session.original)
    with ExitStack() as stack:
        reloaded = PackedQ4(out, torch.nn.Module(), stack)
        for name, item in model.named_children():
            assert torch.equal(
                item.weight,
                decode(
                    *(
                        reloaded.files[reloaded.index[k]].get_tensor(k)
                        for k in codec.composition_keys(name)
                    )
                ),
            )
    session.restore()
    assert not codec.edited
    assert all(torch.equal(value, stock[k]) for k, value in model.state_dict().items())
    assert replay(session, row) == digest
    assert all(torch.equal(value, live[k]) for k, value in model.state_dict().items())
    session.restore()

    def fail():
        raise ValueError("injected second writer failure")

    monkeypatch.setattr(model.second, "s3_deploy", fail)
    with pytest.raises(ValueError, match="injected"):
        session.apply(p)
    assert not codec.edited
    assert all(torch.equal(value, stock[k]) for k, value in model.state_dict().items())


def test_corrections_cannot_spend_other_columns_reconstruction_budget():
    from lucid2.modifiers.shared_subspace_steering.q4_codec import _fit_direction

    gen = torch.Generator().manual_seed(34)
    codes = torch.randint(256, (512, 128), dtype=torch.uint8, generator=gen)
    scale = torch.rand(512, 1, generator=gen).add(0.3).half()
    offset = (torch.randn(512, 1, generator=gen) - 7).half()
    parts = codes, scale, offset
    w = decode(*parts)
    a = torch.nn.functional.normalize(torch.randn(1, 512, generator=gen)).T
    b = torch.nn.functional.normalize(torch.randn(1, 256, generator=gen))
    target = w.float() + a @ (b * w.float().norm() * 0.01)
    actual, encoded, _ = _fit_direction(w, target, a, parts, None)
    assert torch.equal(actual, decode(*encoded))
    assert (target.double() - actual).norm() <= (target.double() - w).norm()
    assert not torch.equal(actual, w)


def test_cap_skips_unaffordable_group_and_keeps_smaller_improvement():
    from lucid2.modifiers.shared_subspace_steering.q4_codec import _fit_direction

    codes = torch.full((2, 128), 0x11, dtype=torch.uint8)
    scale = torch.ones(2, 1, dtype=torch.half)
    parts = codes, scale, torch.zeros_like(scale)
    w = decode(*parts)
    target = w.float() + torch.tensor([[0.561], [0.038]])
    limit = float((target - w).norm() / w.float().norm())
    actual, encoded, stats = _fit_direction(w, target, torch.eye(2), parts, limit)
    assert stats["cap_adjusted"]
    assert 0 < stats["deployed_update_ratio"] <= limit
    assert torch.equal(actual, decode(*encoded))
    assert (target[1] - actual[1]).norm() < (target[1] - w[1]).norm()


def test_fit_checks_bf16_error_on_neighboring_fp16_grids():
    from lucid2.modifiers.shared_subspace_steering.q4_codec import _fit_groups

    gen = torch.Generator().manual_seed(142)
    codes = torch.randint(256, (64, 128), dtype=torch.uint8, generator=gen)
    scale = torch.full((64, 1), 0.07, dtype=torch.half)
    offset = torch.full_like(scale, -7.7)
    stock = decode(codes, scale, offset)
    target = stock.float() + 0.003 * torch.randn(stock.shape, generator=gen)
    fitted = _fit_groups(target, codes, scale, offset)[0]
    baseline = (target - stock).square().sum(1)
    for step in (-torch.inf, torch.inf):
        for i in (0, 1):
            grid = [scale, offset]
            grid[i] = torch.nextafter(grid[i], torch.full_like(grid[i], step))
            alternative = decode(codes, *grid)
            baseline = torch.minimum(baseline, (target - alternative).square().sum(1))
    assert ((target - fitted).square().sum(1) <= baseline).all()


def test_budget_selection_matches_independent_greedy_reference():
    from lucid2.modifiers.shared_subspace_steering.q4_codec import _within_budget

    # The first column creates room, the next is too expensive. Later ties
    # must resolve in input order, including after skipping a group.
    costs = [-2, 16, 4, 3, 3, 2, 0, 1]
    gains = [1, 64, 12, 6, 6, 3, 1, -1]
    for budget in range(25):
        expected = [gain > 0 and cost <= 0 for cost, gain in zip(costs, gains, strict=True)]
        remaining = budget - sum(c for c, keep in zip(costs, expected, strict=True) if keep)
        order = [i for i, c in enumerate(costs) if c > 0 and gains[i] > 0]
        for i in sorted(order, key=lambda i: -gains[i] / costs[i]):
            if costs[i] <= remaining:
                expected[i] = True
                remaining -= costs[i]
        result = _within_budget(torch.tensor(costs), torch.tensor(gains), torch.tensor(budget))
        assert result.tolist() == expected


@pytest.mark.parametrize("rank, ratio", [(1, 0.01), (1, 0.025), (1, 0.05), (3, 0.025)])
def test_weak_update_recovers_signal_beyond_fixed_grid(rank, ratio):
    from lucid2.modifiers.shared_subspace_steering.q4_codec import (
        _correct,
        _fit_direction,
        _fit_groups,
    )

    gen = torch.Generator().manual_seed(198)
    rows = 1024
    parts = (
        torch.randint(256, (rows, 128), dtype=torch.uint8, generator=gen),
        torch.rand(rows, 1, generator=gen).add(0.5).half(),
        torch.randn(rows, 1, generator=gen).sub(7).half(),
    )
    w = decode(*parts)
    a = torch.linalg.qr(torch.randn(rows, rank, generator=gen)).Q
    b = torch.randn(rank, 256, generator=gen)
    x = w.float() + a @ (b * (w.float().norm() * ratio / b.norm()))
    first = _fit_groups(x, *parts)
    before = _correct(w, x, a, *first)[0]
    y, encoded, stats = _fit_direction(w, x, a, parts, 0.4)

    old = x.double() - before.double()
    new = x.double() - y.double()
    signal = x.double() - w.double()
    axis = a.double().T
    assert (axis @ new).norm() < (axis @ old).norm()
    assert new.norm() <= signal.norm()
    assert new.square().sum() + (axis @ new).square().sum() < (
        old.square().sum() + (axis @ old).square().sum()
    )
    assert ((axis @ new) * (axis @ signal)).sum() < ((axis @ old) * (axis @ signal)).sum()
    assert stats["q4_refit_groups"] > 0
    assert torch.equal(y, decode(*encoded))
    assert all(t.dtype == src.dtype for t, src in zip(encoded, parts, strict=True))
    assert any(not torch.equal(t, src) for t, src in zip(encoded[1:], first[2:], strict=True))


def test_metadata_search_matches_exhaustive_bf16_comparison():
    from lucid2.modifiers.shared_subspace_steering.q4_codec import _metadata_fit

    gen = torch.Generator().manual_seed(21)
    codes = torch.randint(256, (32, 128), dtype=torch.uint8, generator=gen)
    scale = torch.rand(32, 1, generator=gen).add(0.5).half()
    offset = torch.randn(32, 1, generator=gen).sub(7).half()
    src = codes, scale, offset
    w = decode(*src)
    x = w.float() + torch.randn(w.shape, generator=gen) * 0.035
    y, cc, ss, oo = _metadata_fit(x, src, (w, *src))
    assert torch.equal(cc, codes)
    assert torch.equal(y, decode(cc, ss, oo))

    def neighbors(v):
        yield v
        for sign in (-torch.inf, torch.inf):
            step = v
            for _ in range(4):
                step = torch.nextafter(step, torch.full_like(step, sign))
                yield step

    def loss(y):
        return (x.double() - y).square().sum(1)

    best = loss(w)
    for s in neighbors(scale):
        for o in neighbors(offset):
            best = torch.minimum(best, loss(decode(codes, s, o)))
    torch.testing.assert_close(loss(y), best)
    assert (loss(y) < loss(w)).any()
    # Exact targets retain their original bytes even if other grids decode identically.
    assert all(
        torch.equal(a, b)
        for a, b in zip(_metadata_fit(w.float(), src, (w, *src)), (w, *src), strict=True)
    )


def test_exact_or_missing_signal_never_reopens_grid(writer, monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import q4_codec

    codec, model = writer
    module = model.text
    w = module.weight
    basis = torch.ones(len(w), 1)
    monkeypatch.setattr(q4_codec, "_metadata_fit", lambda *a: pytest.fail("unexpected grid search"))
    for step in (0.0, 0.03125):
        target = w.float() + step
        y, stats = codec.project_fit(module, w, target, basis, 0.4)
        assert torch.equal(y, target)
        assert stats["q4_refit_groups"] == 0


def test_unrepresentable_change_does_not_force_larger_weight_change(writer):
    codec, model = writer
    module = model.text
    w = module.weight
    basis = torch.ones(len(w), 1)
    target = w.float() + 1e-6
    assert not torch.equal(target, w)
    y, stats = codec.project_fit(module, w, target, basis, 0.4)
    assert torch.equal(y, w)
    assert not codec.edited
    assert stats["q4_refit_groups"] == 0


def test_grid_refit_rejects_a_larger_overshoot_even_if_total_error_falls(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import q4_codec

    # A rank-one tile with two occupied input columns. The alternative
    # removes cross-column error but doubles the error along the request.
    w = torch.zeros(1, 256, dtype=torch.bfloat16)
    target = w.float()
    target[0, 0] = 1.0
    fitted = w.clone()
    fitted[0, :2] = torch.tensor([0.875, -0.375])
    alt = w.clone()
    alt[0, 0] = 1.25
    codes = torch.zeros(1, 128, dtype=torch.uint8)
    codes[0, 0] = 10
    scale = torch.tensor([[0.125]], dtype=torch.half)
    offset = torch.tensor([[-3.0]], dtype=torch.half)
    codes[:, 1:] = 0x33
    assert torch.equal(decode(codes, scale, offset), fitted)
    alt_codes = torch.zeros_like(codes)
    alt_codes[0, 0] = 10
    other = alt, alt_codes, scale, torch.zeros_like(offset)
    assert torch.equal(decode(*other[1:]), alt)
    monkeypatch.setattr(
        q4_codec, "_correct", lambda *a: (fitted, codes, torch.zeros(256, dtype=torch.bool))
    )
    monkeypatch.setattr(q4_codec, "_fit_groups", lambda *a: other)
    monkeypatch.setattr(q4_codec, "_metadata_fit", lambda *a: other)
    result, _, use = q4_codec._refit_weak(
        w,
        target,
        torch.ones(1, 1),
        (torch.zeros_like(codes), scale, torch.zeros_like(offset)),
        (fitted, codes, scale, offset),
    )
    assert not use.any()
    assert torch.equal(result[0], fitted)


def test_norm_response_matches_autograd_and_finite_replay():
    from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit
    from lucid2.modifiers.shared_subspace_steering.sparrow import _norm_response

    gen = torch.Generator().manual_seed(293)
    x = torch.randn(19, 8, generator=gen)
    writer = torch.nn.Linear(8, 6).requires_grad_(False)
    writer.weight.copy_(torch.randn(6, 8, generator=gen))
    writer.bias.copy_(torch.randn(6, generator=gen))
    post = torch.nn.RMSNorm(6, eps=0.1).requires_grad_(False)
    post.weight.copy_(torch.tensor([0., -0.5, 1., 2., 3., 4.]))
    spec = dict(rms_scale=post.weight.tolist(), rms_eps=post.eps)
    axis = torch.nn.functional.normalize(torch.randn(1, 6, generator=gen))
    direction = torch.randn(1, 6, generator=gen)
    gain = -1.5
    y = writer(x)
    step = torch.zeros(len(x), 1, requires_grad=True)
    loss = (post(y + step * direction) @ axis.T).sum() * gain
    expected, = torch.autograd.grad(loss, step)
    args = writer, post, x, writer.weight, axis, gain
    slope = _norm_response(*args, direction=direction, spec=spec)
    torch.testing.assert_close(slope, expected)
    edited = writer.weight + torch.randn(6, 8, generator=gen)
    actual = _norm_response(*args, edited=edited)
    expected = (post(x @ edited.T + writer.bias) - post(y)) @ axis.T * gain
    torch.testing.assert_close(actual, expected)
    assert not _norm_response(*args, edited=writer.weight).any()
    with pytest.raises(IneligibleFit, match="Nonfinite"):
        _norm_response(*args, edited=edited * torch.nan)


def test_regression_uses_limit_enforced_only_after_encoding(writer):
    from functools import partial
    from types import SimpleNamespace

    from lucid2.modifiers.shared_subspace_steering.engine import Session
    from lucid2.search.balance import Observation
    from lucid2.search.schedule import (
        regression_probe, regression_window, saturated_fit, update_limit_probe,
    )

    codec, model = writer
    module = model.text
    module.s3_deploy = partial(codec.deploy, "text", "cpu")
    stock = module.weight.clone()
    gen = torch.Generator().manual_seed(97)
    basis = torch.linalg.qr(torch.randn(len(stock), 1, generator=gen)).Q
    coeff = torch.randn(1, stock.size(1), generator=gen)
    # A 39.5% update fits below the 40% limit until rounding to the storage grid.
    coeff *= .395 * stock.float().norm() / coeff.norm()
    session = Session.__new__(Session)
    session.__dict__.update(codec=codec, writers={0: [module]}, local=SimpleNamespace(model=model),
                            injection={}, original={})
    session._local_fit = lambda _: {"regression": ({0: (basis, coeff)}, {})}
    p = dict(regression_window(0, [0]), storage_policy="exact", update_limit=.4,
             strength=1., location=0)
    digest = session.apply(p)
    stats = session.writer_stats
    session.restore()
    assert digest and torch.equal(module.weight, stock) and not codec.edited
    assert not stats["0.0"]["clipped"] and stats["0.0"]["cap_adjusted"]
    attrs = dict(parameters=p, matches=31, mean_kl=.04, writer_stats=stats)
    done = [Observation(0, attrs, 31 / 32, .5)]
    assert not saturated_fit(dict(p, strength=1.1), done)
    probe = regression_probe(done, [p], .06, set())
    assert probe is not None and probe[2] == "regression_limit"
    assert update_limit_probe(done, done, .06)["update_limit"] == .2
    changed = session.apply(probe[0])
    assert changed and changed != digest
    encoded = {key: value.clone() for key, value in codec.edited.items()}
    session.restore()
    assert session.apply(probe[0]) == changed
    assert encoded.keys() == codec.edited.keys()
    assert all(torch.equal(codec.edited[k], v) for k, v in encoded.items())
    session.restore()
    assert torch.equal(module.weight, stock) and not codec.edited
    stats["0.0"]["skipped"] = "Unchanged after rounding"
    assert regression_probe(done, [p], .06, set()) is None
    assert update_limit_probe(done, done, .06) is None
