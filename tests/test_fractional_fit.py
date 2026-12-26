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


def test_sparrow_subtracts_deployed_prediction(writer, monkeypatch):
    from functools import partial
    from types import SimpleNamespace

    from lucid2.modifiers.shared_subspace_steering import sparrow
    from lucid2.modifiers.shared_subspace_steering.engine import Session
    from lucid2.reporting.cards import _method_lines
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
    monkeypatch.setattr(sparrow, "_plan", lambda *a: ([], ref, "digest", ()))
    monkeypatch.setattr(
        sparrow,
        "_capture",
        lambda *a, **kw: {
            "projection": -shift,
            (1, 1): z,
            (0, 1): z,
        },
    )
    session._local_fit = lambda params: {}
    p.update(fit="sparrow", branches="feed_forward", span=2)
    without = p.copy()
    without.pop("clip_feedback")
    plain = sparrow.prepare(session, without, {})
    assert "encoded_feedback" not in plain[2]
    prepared = sparrow.prepare(session, p, {})
    assert not torch.equal(prepared[1][0, 1], plain[1][0, 1])
    assert not codec.edited
    residual = shift.clone()
    for key in ((1, 1), (0, 1)):
        module = session.writers[key[0]][1]
        w = module.weight
        a, b, _ = sparrow.projection(prepared, key, w, p["strength"])
        actual, _ = codec.project_fit(module, w, torch.addmm(w.float(), a, b), a, 0.4, preview=True)
        residual -= z @ ((actual.float() - w.float()).T @ axis[0]) / p["strength"]
    assert prepared[2]["residual_ratio"] == pytest.approx(
        float(residual.norm() / shift.norm()), abs=1e-5
    )
    assert prepared[2]["encoded_feedback"]
    stock = {name: value.clone() for name, value in model.state_dict().items()}
    digest = session.apply(p)
    assert digest and codec.edited
    row = {
        "parameters": p,
        "sparrow_stats": session.sparrow_stats,
        "writer_stats": session.writer_stats,
        "trial": 1,
    }
    card = "\n".join(_method_lines(row, "Winner", []))
    assert "Encoding feedback" in card and "Fractional Q4" in card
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
