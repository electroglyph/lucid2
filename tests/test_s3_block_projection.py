# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph

import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from lucid2.modifiers.shared_subspace_steering.block_projection import (
    METHODS,
    exchange,
    project,
)
from lucid2.modifiers.shared_subspace_steering.packed_projection import methods


def test_native_controls_and_legacy_space():
    ridges = {"scales": 0.1, "bounded_scales": 0.1}
    old = methods(ridges, row_hybrid=True)
    space = methods(ridges, row_hybrid=True, native=True)
    assert space == (*old, *METHODS)


def test_exchange_preserves_reference_and_budget():
    codes = torch.zeros(2, 1, 128)
    x = torch.zeros(2, 128)
    x[0, :2] = 3
    x[1, :2] = torch.tensor([1.0, -1.0])
    for cap, expected in [(1.0, 0), (1.5, 1), (2.0, 2)]:
        out, count = exchange(
            codes,
            torch.ones(2, 1),
            x,
            torch.tensor([[0.0, 2.0]]).repeat(2, 1),
            torch.tensor(cap),
        )
        assert count == expected
        assert (out - codes).norm() <= cap
        assert not (out.flatten(1) @ x[0]).any()
        assert (out.flatten(1) @ x[1]).sum() == 2 * expected


def test_native_replay_and_guard_refit():
    g = torch.Generator().manual_seed(491)
    x = torch.randn(32, 512, generator=g)
    x[16:] += 0.5
    w = SimpleNamespace(matrix=SimpleNamespace(rotate=lambda t: t), examples=x)
    base = torch.randint(-1, 2, (12, 4, 128), generator=g).float()
    delta = torch.randn(base.shape, generator=g) * 0.3
    extra = torch.randn(4, 3, 512, generator=g)
    for method in METHODS:
        carry = torch.ones(12, 32) if method == "block_carry" else None

        def run(method=method, carry=carry):
            return project(
                w,
                base,
                torch.ones(12, 4),
                delta,
                method,
                0.1,
                0.3 * base.norm(),
                carry,
                extra,
            )

        q, d, stats = run()
        assert stats == run()[2]
        json.dumps(stats, allow_nan=False)
        assert d.dtype == torch.float16 and d.min() >= 0
        assert (q * d[..., None] - base).norm() <= 0.3 * base.norm()
        if method != "block_contrast":
            weights = torch.tensor(stats["attempts"][-1]["weights"])
            assert len(weights) == 44 and weights[:16].max() > 1
            assert (weights[16:32] == 1).all()
            losses = [weights @ torch.tensor(a["errors"]) for a in stats["attempts"]]
            assert losses[stats["selected_attempt"]] == min(losses)


def test_exchange_skips_unaffordable_pairs():
    x = torch.zeros(1, 128)
    x[0, :2] = torch.tensor([1.0, -1.0])
    result, count = exchange(
        torch.zeros(3, 1, 128),
        torch.tensor([[1.0], [2.0], [1.0]]),
        x,
        torch.tensor([[10.0], [12.0], [2.0]]),
        torch.tensor(3.0),
    )
    assert count == 2
    assert result.abs().sum((1, 2)).tolist() == [2, 0, 2]
