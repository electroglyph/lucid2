# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
import pytest

torch = pytest.importorskip("torch")
from lucid2.modifiers.shared_subspace_steering.packed_projection import _round
from lucid2.modifiers.shared_subspace_steering.ptq import writer_names


def test_interval_writer_names():
    assert writer_names(2, 4) == ["blk.2.ssm_out.weight", "blk.2.ffn_down.weight"]
    assert writer_names(3, 4)[0] == "blk.3.attn_output.weight"


def test_stochastic_rounding_replays_within_budget():
    codes = torch.zeros(4, 8, 128)
    scale = torch.ones(4, 8)
    limit = torch.tensor(5.0)
    target = codes + 0.2

    def draw(seed):
        return _round(codes, scale, target, limit, seed, False)

    a = draw(17)
    assert 0 < a.norm() <= limit and torch.equal(a, draw(17))
    assert not torch.equal(a, draw(18))
    assert torch.equal(codes, torch.zeros_like(codes))


def test_every_packed_search_projection_replays_and_preserves_zero_scale_groups():
    from types import SimpleNamespace

    from lucid2.modifiers.shared_subspace_steering.ptq import (
        encode_projection,
        projection_methods,
    )

    generator = torch.Generator().manual_seed(21)

    def random(*shape):
        return torch.randn(*shape, generator=generator)

    writer = SimpleNamespace(
        matrix=SimpleNamespace(rotate=lambda x: x),
        examples=random(8, 256),
        probes=random(4, 256),
    )
    codes = random(6, 2, 128).round().clamp(-1, 1)
    scales = random(6, 2).abs().half().float()
    scales[0, 0] = 0
    delta = random(*codes.shape) * 0.02
    for method in projection_methods(8):
        args = (writer, codes, scales, delta, method, 23)
        q, d, stats, carry = encode_projection(*args)
        repeat = encode_projection(*args)
        assert (
            stats == repeat[2]
            and torch.equal(q, repeat[0])
            and torch.equal(d, repeat[1])
        )
        assert 0 <= stats["deployed_relative_norm"] <= 0.10001
        assert torch.equal(q[0, 0], codes[0, 0]) and not d[0, 0]
        if method == "block_carry":
            assert carry.shape == (6, 8)
            assert torch.isfinite(encode_projection(*args, carry)[3]).all()
