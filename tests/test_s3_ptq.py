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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_decode_unpack_matches_codec_and_original_linear():
    pytest.importorskip("triton")
    kernels = pytest.importorskip("bonsai_trainer.kernels")
    from types import SimpleNamespace as NS
    from lucid2.modifiers.shared_subspace_steering.ptq_kernels import unpack, linear

    generator = torch.Generator(device="cuda").manual_seed(3)
    # Exercise every byte, including noncanonical trits and a partial launch.
    blocks = torch.empty(257, 3, 28, device="cuda", dtype=torch.uint8)
    blocks[..., :26] = torch.arange(257, device="cuda")[:, None, None].byte()
    scales = torch.rand(257, 3, 1, generator=generator, device="cuda").half()
    scales[0] = 0
    blocks[..., 26:] = scales.view(torch.uint8)
    expected = kernels.dequant(blocks, torch.bfloat16)
    assert torch.equal(unpack(blocks), expected)

    m = NS(
        packed=blocks,
        compute_dtype=torch.bfloat16,
        rows=257,
        width=384,
        shadows=None,
        scales=None,
        tiles=lambda: [(0, 128), (128, 257)],
    )
    x = torch.randn((40, 1, 384), device="cuda", generator=generator)
    for _ in range(2):
        original = torch.cat(
            [
                torch.nn.functional.linear(
                    x.bfloat16(), kernels.dequant(m.packed[a:b], torch.bfloat16)
                )
                for a, b in m.tiles()
            ],
            dim=-1,
        )
        assert torch.equal(linear(m, x, rotated=True), original.float())
        m.packed = blocks.flip(0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("width,block", [(5120, 1024), (17408, 1024), (6144, 512)])
def test_ptq_rotation_matches_original_butterflies(width, block):
    from types import SimpleNamespace

    pytest.importorskip("triton")
    weights = pytest.importorskip("bonsai_trainer.weights")
    from lucid2.modifiers.shared_subspace_steering.ptq_kernels import rotate

    rng = torch.Generator(device="cuda").manual_seed(888)
    x = torch.randn((8, 1, width), device="cuda", generator=rng)
    signs = torch.randn(width, device="cuda", generator=rng).sign()
    original = lambda t: weights.fwht(t.float() * signs, block)
    matrix = SimpleNamespace(signs=signs, block_size=block, rotate=original)
    assert torch.equal(rotate(matrix, x), original(x))
    view = x.expand(8, 2, width)
    assert torch.equal(rotate(matrix, view), original(view))


def test_packed_replay_preserves_probe_rounding_and_selection(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import ptq
    from lucid2.search.replay import replay

    codes = torch.ones(4, 2, 128)
    scales = torch.ones(4, 2)
    delta = -torch.ones_like(codes) * 0.5
    from types import SimpleNamespace

    args = (SimpleNamespace(matrix=None), codes, scales, delta, "probe_fit", 88)
    seen = []

    def apply(p):
        return ptq.encode_projection(
            *args, selected=p["_encoded_projections"]["weight"]
        )

    original = ptq.packed_projection._round

    def capture(*a):
        seen.append(a[3])
        return original(*a)

    monkeypatch.setattr(ptq.packed_projection, "_round", capture)

    class Session:
        pass

    session = Session()
    session.apply = apply
    row = {"parameters": {}, "encoded_projections": {"weight": "stochastic"}}
    _, _, stats, _ = replay(session, row)
    assert stats["selected"] == "stochastic"
    assert seen == [pytest.approx(0.999 * 0.1 * codes.norm().item())]
    assert row["parameters"] == {}


def test_bonsai_teacher_uses_stock_prefix_at_each_position(monkeypatch):
    import sys
    from types import SimpleNamespace as NS
    from lucid2.modifiers.shared_subspace_steering.ptq import _Bonsai

    monkeypatch.setitem(sys.modules, "bonsai_trainer.graph", NS(rms=lambda x, w, e: x))
    local = _Bonsai.__new__(_Bonsai)
    local.sequences = lambda rows: [torch.tensor([5, 4])]
    local.model = NS(
        _backbone=lambda ids, pos: torch.stack([ids, pos], 1),
        final_norm=None,
        spec=NS(eps=1e-5),
        lm_head=lambda x: x,
    )
    assert local.teacher_logits(None, torch.tensor([6, 7, 8])).tolist() == [
        [4, 1],
        [6, 2],
        [7, 3],
    ]
