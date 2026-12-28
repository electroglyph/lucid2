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


@pytest.mark.parametrize("group", [128, 256])
@pytest.mark.parametrize("cap", [.1, .15, .2])
def test_every_packed_search_projection_replays_and_preserves_zero_scale_groups(group, cap):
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
        examples=random(8, 2 * group),
        probes=random(4, 2 * group),
    )
    codes = random(6, 2, group).round().clamp(-1, 1)
    scales = random(6, 2).abs().half().float()
    scales[0, 0] = 0
    delta = random(*codes.shape) * 0.02
    for method in projection_methods(8):
        args = (writer, codes, scales, delta, method, 23)
        q, d, stats, carry = encode_projection(*args, cap=cap)
        repeat = encode_projection(*args, cap=cap)
        assert (
            stats == repeat[2]
            and torch.equal(q, repeat[0])
            and torch.equal(d, repeat[1])
        )
        assert 0 <= stats["deployed_relative_norm"] <= cap + .00001
        actual = (q * d.float()[..., None] - codes * scales[..., None]).norm()
        assert stats["deployed_relative_norm"] == pytest.approx(float(actual / (codes * scales[..., None]).norm()))
        assert torch.equal(q[0, 0], codes[0, 0]) and not d[0, 0]
        if method == "block_carry":
            assert carry.shape == (6, 8)
            assert torch.isfinite(encode_projection(*args, carry)[3]).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("legacy", [False, True])
def test_decode_unpack_matches_codec_and_fp64_linear(monkeypatch, legacy):
    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering import ptq_kernels
    if legacy:
        monkeypatch.setattr(ptq_kernels, "_MM_OUT_DTYPE", False)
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
        actual = linear(m, x, rotated=True)
        decoded = kernels.dequant(m.packed, torch.bfloat16)
        ref = (x.bfloat16().double() @ decoded.double().T).bfloat16().float()
        assert (actual - ref).norm() < 0.0005 * ref.norm()
        m.packed = blocks.flip(0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("width,block", [(5120, 1024), (17408, 1024), (6144, 512)])
@pytest.mark.parametrize("post", [False, True])
def test_ptq_rotation_matches_original_butterflies(width, block, post):
    from types import SimpleNamespace

    pytest.importorskip("triton")
    weights = pytest.importorskip("bonsai_trainer.weights")
    from lucid2.modifiers.shared_subspace_steering.ptq_kernels import rotate

    rng = torch.Generator(device="cuda").manual_seed(888)
    x = torch.randn((8, 1, width), device="cuda", generator=rng)
    signs = torch.randn(width, device="cuda", generator=rng).sign()
    def original(t):
        return weights.fwht(t, block) * signs if post else weights.fwht(t.float() * signs, block)

    matrix = SimpleNamespace(signs=signs, block_size=block, rotate=original, post_signs=post)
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


@torch.no_grad()
def test_hybrid_cache_matches_independent_full_prefixes():
    from types import SimpleNamespace as NS

    pytest.importorskip("triton")
    pytest.importorskip("bonsai_trainer.graph")
    from lucid2.modifiers.shared_subspace_steering.ptq_decode import Decoder

    rng = torch.Generator().manual_seed(128)

    def rand(*shape):
        return torch.randn(*shape, generator=rng) * 0.2

    class Matrix:
        def __init__(self, width):
            self.w = rand(8, width)

        def rotate(self, x):
            return x

        def __call__(self, x, rotated=False):
            return x @ self.w

    spec = NS(eps=1e-6, heads=2, kv_heads=1, head_dim=4, conv=3,
              key_heads=1, key_dim=4, value_heads=2, inner=8, gdn_grouped=False)
    common = dict(spec=spec, attn_norm=torch.ones(8), post_attention_norm=torch.ones(8),
                  ffn_gate=Matrix(8), ffn_up=Matrix(8), ffn_down=Matrix(8))
    attention = NS(**common, full=True, q=Matrix(16), k=Matrix(4), v=Matrix(4),
                   q_norm=torch.ones(4), k_norm=torch.ones(4), attn_output=Matrix(8))
    recurrent = NS(**common, full=False, qkv=Matrix(16), z=Matrix(8),
                   beta=rand(2, 8), alpha=rand(2, 8), dt=rand(2), decay=-torch.ones(2),
                   conv=rand(16, 3), ssm_norm=torch.ones(4), ssm_out=Matrix(8))
    model = NS(spec=spec, layers=[recurrent, attention], final_norm=torch.ones(8),
               lm_head=Matrix(16), rope_freq=torch.tensor([1., 0.01]),
               embed_tokens=torch.nn.Embedding.from_pretrained(rand(16, 8)))
    decoder = Decoder(model)
    prefixes = [torch.tensor([1]), torch.tensor([2, 3, 4])]
    decoder.forward(prefixes)
    keep = [1, 0, 1]
    prefixes = [prefixes[i] for i in keep]
    for step in range(8):
        if step == 4:
            keep = [2, 1, 1]
            prefixes = [prefixes[i] for i in keep]
        tokens = (torch.arange(3) + 5 + step).reshape(3, 1).unbind()
        actual = decoder.forward(tokens, keep=keep if step in (0, 4) else None)
        prefixes = [torch.cat((p, t)) for p, t in zip(prefixes, tokens)]
        expected = torch.cat([Decoder(model).forward([p]) for p in prefixes])
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("group", [128, 256])
def test_ptq_file_roundtrip_and_failed_export(tmp_path, group):
    codec = pytest.importorskip("bonsai_trainer.codec")
    from bonsai_trainer import gguf
    from bonsai_trainer.gguf import GGUF

    kind = gguf.PTQ1_0 if group == 128 else gguf.TQ1_0
    from lucid2.edit.gguf_io import write_gguf
    from lucid2.modifiers.shared_subspace_steering.ptq import export, writer_names

    key, other = writer_names(0, 1)
    codes = torch.arange(4 * group).reshape(2, 2, group) % 3 - 1
    scales = torch.tensor([[0.25, 0.5], [1.0, 2.0]], dtype=torch.float16)
    stock = codec.pack(codes, scales)
    edited = torch.from_numpy(codec.pack(-codes, scales))
    meta = {
        "qwen35.block_count": (4, 1),
        "qwen35.nextn_predict_layers": (4, 0),
        "qwen35.full_attention_interval": (4, 1),
    }
    source = tmp_path / "original.gguf"
    write_gguf(
        source, meta, {k: (kind, [2 * group, 2], stock.tobytes()) for k in (key, other)}
    )
    original = GGUF(source)
    target = tmp_path / "edited.gguf"
    export(original, {key: edited}, target)
    saved = GGUF(target)
    assert saved.blocks(saved.tensors[other]).tobytes() == stock.tobytes()
    assert original.blocks(original.tensors[key]).tobytes() == stock.tobytes()
    assert saved.blocks(saved.tensors[key]).tobytes() == edited.numpy().tobytes()
    from lucid2.infra import compact
    from lucid2.infra.weight_format import checkpoint_path, verify_staged

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "renamed.GGUF").symlink_to(source)
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "model.gguf").write_bytes(target.read_bytes())
    verify_staged(stage, stage, snapshot)
    compact.build(checkpoint_path(snapshot), stage, {"checkpoint": original.digest()}, None)
    restored = compact.apply_compact_edit(snapshot, stage / compact.NAME, tmp_path / "restored")
    assert (restored / "model.gguf").read_bytes() == target.read_bytes()

    broken = tmp_path / "broken.gguf"
    with pytest.raises(ValueError, match="payload"):
        export(original, {key: edited, other: edited[:1]}, broken)
    assert not broken.exists()


def test_packed_kl_keeps_each_recurrent_prefix_independent(monkeypatch):
    import sys
    from types import SimpleNamespace as NS
    from lucid2.modifiers.shared_subspace_steering.ptq import _Bonsai

    monkeypatch.setitem(sys.modules, "bonsai_trainer.graph", NS(rms=lambda x, *_: x))

    def backbone(ids, positions, *, batch=1):
        state = ids.view(batch, -1).cumsum(1).flatten()
        return torch.stack((state, positions), dim=1)

    model = NS(
        layers=[],
        _backbone=backbone,
        lm_head=lambda x: x,
        final_norm=None,
        spec=NS(eps=0),
    )
    local = _Bonsai(None, model, None)
    local.sequences = lambda rows: rows
    rows = [torch.tensor([1, 2]), torch.tensor([5]), torch.tensor([4, 3, 2])]
    expected = torch.cat([local.get_logits([row]) for row in rows])
    assert torch.equal(local.get_logits(rows), expected)
    assert torch.equal(local.get_logits(rows[::-1]), expected.flip(0))
    model._backbone = lambda ids, positions: backbone(ids, positions)
    assert torch.equal(local.get_logits(rows), expected)


def test_calibration_only_adds_packed_projections():
    from types import SimpleNamespace
    from lucid2.modifiers.shared_subspace_steering import ptq

    rng = torch.Generator().manual_seed(9)
    codes = torch.randint(-1, 2, (8, 2, 128), generator=rng).float()
    scales = torch.ones(8, 2)
    delta = torch.randn(codes.shape, generator=rng) * 0.025
    writer = SimpleNamespace(
        matrix=SimpleNamespace(rotate=lambda x: x),
        examples=torch.randn(4, 256, generator=rng),
        probes=torch.empty(0, 256),
    )
    direct = {
        "nearest",
        "stochastic",
        "hybrid",
        "row_hybrid",
        *ptq.RIDGES,
        *ptq.block_projection.METHODS,
    }
    for method in sorted(direct):
        args = writer, codes, scales, delta, method, 41
        q, d, stats, _ = ptq.encode_projection(*args)
        assert stats["deployed_relative_norm"] <= 0.10001
        replay = ptq.encode_projection(*args, selected=stats["selected"])
        assert torch.equal(q, replay[0]) and torch.equal(d, replay[1])
    assert set(ptq.projection_methods(2)) == direct
    assert direct <= set(ptq.projection_methods(3))


@pytest.mark.parametrize(
    "device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
)
@pytest.mark.parametrize("tq", [False, True])
@torch.no_grad()
def test_grouped_recurrent_cache_matches_trainer_scan(device, tq):
    from inspect import signature
    from types import SimpleNamespace as NS

    pytest.importorskip("triton")
    graph = pytest.importorskip("bonsai_trainer.graph")
    from lucid2.modifiers.shared_subspace_steering.ptq_decode import Decoder

    rng = torch.Generator().manual_seed(182)

    def rand(*shape):
        return torch.randn(*shape, generator=rng).to(device) * 0.2

    class Matrix:
        def __init__(self, width, output):
            self.weight = rand(width, output)

        def rotate(self, x):
            return x

        def __call__(self, x, rotated=False):
            return x @ self.weight

    # Three value heads per key head, with unequal key and value dimensions.
    spec = NS(
        key_heads=2,
        value_heads=6,
        key_dim=4,
        inner=18,
        eps=1e-6,
        conv=4,
        scan_chunk=5,
        gdn_grouped=True,
    )
    block = NS(
        spec=spec,
        qkv=Matrix(8, 34),
        z=Matrix(8, 18),
        beta=rand(6, 8),
        alpha=rand(6, 8),
        dt=rand(6),
        decay=-rand(6).abs(),
        conv=rand(34, 4),
        ssm_norm=rand(3),
        ssm_out=Matrix(18, 8),
    )
    if tq:
        from lucid2.edit.gguf_blocks import GGMLType

        block.qkv.tensor = NS(kind=GGMLType.TQ1_0)
        spec.eps = 0.003
    h = rand(2, 32, 8)
    decoder = Decoder(None)
    lengths = torch.tensor([2, 9], device=device)
    _, state = decoder.recurrent(block, h[:, :9], lengths, None, True)
    results = []
    for i in range(9, 32):
        y, state = decoder.recurrent(
            block, h[:, i : i + 1], torch.ones_like(lengths), state, False
        )
        results.append(y)
    actual = torch.cat(results, dim=1)
    # The original trainer scans a single sequence without a batch argument.
    scan = graph.Block.linear_attention
    batch = () if len(signature(scan).parameters) == 2 else (1,)
    for row, length in enumerate(lengths.tolist()):
        unpadded = torch.cat([h[row, :length], h[row, 9:]])
        reference = scan(block, unpadded, *batch)
        torch.testing.assert_close(
            actual[row], reference[length:], rtol=1e-4, atol=1e-6
        )


@pytest.mark.parametrize("alpha", [0.0, 0.5])
def test_packed_oblique_uses_rotated_reference_examples_and_replays(monkeypatch, alpha):
    import sys
    from types import SimpleNamespace as NS
    import numpy as np
    from lucid2.modifiers.shared_subspace_steering.ptq import PackedSession
    from lucid2.search.replay import replay

    # Synthetic codec isolates the backend's coordinate and byte handling.
    rng = torch.Generator().manual_seed(19)
    codes = torch.randint(-1, 2, (8, 2, 128), generator=rng).numpy()
    scales = np.ones((8, 2), dtype=np.float16)
    blocks = np.full((8, 2, 28), 51, dtype=np.uint8)

    def pack(c, d):
        data = blocks.copy()
        data[..., 0] = (c != codes).sum(-1)
        return data

    monkeypatch.setitem(
        sys.modules,
        "bonsai_trainer.codec",
        NS(pack=pack, unpack=lambda b: (codes, scales)),
    )
    source = NS(
        meta={"qwen35.full_attention_interval": 4},
        blocks=lambda t: blocks,
        tensors={"blk.0.ffn_down.weight": None},
    )
    s = PackedSession.__new__(PackedSession)
    s.local = NS(model=NS(source=source), settings=NS(seed=7))
    s.original, s.changes, s.joint_cache = {}, {}, {}
    s.good, s.bad = range(4), range(4)
    s.g = {0: torch.randn(4, 8, generator=rng)}
    s.b = {0: s.g[0] + torch.eye(8)[0]}
    s.joint = {(0, 1): 0.5}
    stock = torch.from_numpy(blocks)
    matrix = torch.nn.Module()
    matrix.packed = stock
    matrix.signs = torch.ones(1)
    rotated = []

    def rotate(x):
        rotated.append(x.clone())
        return x.flip(1)

    matrix.rotate = rotate
    examples = torch.randn(6, 256, generator=rng)
    s.local.branches = {(0, 1): NS(matrix=matrix, examples=examples)}
    s.writers = {0: object()}
    p = dict(
        fit="oblique",
        rank=1,
        source=0,
        writers=[[0, 1]],
        basis="local",
        modes=False,
        strength=1.0,
        weighted=False,
        protection=0.0,
        covariance_ridge=0.1,
        healing=0.7,
        input_protection=alpha,
    )
    digest = s.apply(p)
    assert digest and torch.equal(rotated[0], examples[:3])
    assert not torch.equal(stock, matrix.packed)
    assert s.writer_stats["blk.0.ffn_down.weight"]["rank"] == 1
    row = {"parameters": p, "encoded_projections": s.projection_stats}
    s.restore()
    assert matrix.packed is stock and not s.changes
    assert replay(s, row) == digest
    s.restore()
    for cap in (True, float("nan"), .21, -.1, "0.15"):
        with pytest.raises(ValueError, match="packed displacement"):
            s.apply(dict(p, packed_limit=cap))
        assert matrix.packed is stock
    wider = dict(p, packed_limit=.15)
    wider_digest = s.apply(wider)
    assert wider_digest != digest
    assert .1 < next(iter(s.writer_stats.values()))["deployed_relative_norm"] <= .15
    s.restore()
    assert replay(s, {"parameters": wider, "encoded_projections": s.projection_stats}) == wider_digest
    s.restore()


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("group", [128, 256])
@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")),
])
def test_startup_and_explicit_packed_defaults_deploy_identical_bytes(paired, group, device, monkeypatch):
    from types import SimpleNamespace as NS

    codec = pytest.importorskip("bonsai_trainer.codec")
    pytest.importorskip("optuna")
    from lucid2.modifiers.shared_subspace_steering.ptq import PackedSession
    from lucid2.search.packed import proposal_key
    from lucid2.search.sampler import WINDOW_DEFAULTS
    from lucid2.search.schedule import locations

    rng = torch.Generator().manual_seed(74)
    codes = torch.randint(-1, 2, (8, 2, group), generator=rng)
    scales = torch.full((8, 2), 0.125, dtype=torch.float16)
    blocks = codec.pack(codes, scales)
    stock = torch.from_numpy(blocks.copy()).to(device)
    s = PackedSession.__new__(PackedSession)
    s.windows = [(0, [0]), (1, [1])]
    s.original, s.changes, s.x, s.g, s.b = {}, {}, {}, {}, {}
    s.writers, s.injection, s.eligible = {}, {}, set()
    s.good = s.bad = range(4)
    source = NS(
        meta={"qwen35.full_attention_interval": 4},
        blocks=lambda _: blocks,
        tensors={writer_names(i, 4)[0]: None for i in range(2)},
    )
    s.local = NS(model=NS(source=source), settings=NS(seed=7), branches={})
    for i in range(2):
        matrix = torch.nn.Module()
        matrix.packed = stock.clone()
        matrix.signs = torch.ones(1, device=device)
        matrix.rotate = lambda x: x
        s.local.branches[i, 0] = s.writers[i] = NS(matrix=matrix)
        s.g[i] = torch.randn(4, 8, generator=rng)
        s.b[i] = s.g[i] + torch.eye(8)[i]
        s.x[i, 0] = torch.randn(8, 2 * group, generator=rng)
    left, right = locations(s)
    implicit = dict(left, companion=right) if paired else left
    explicit = dict(left, **WINDOW_DEFAULTS)
    if paired:
        explicit["companion"] = dict(right, **WINDOW_DEFAULTS)
    assert proposal_key(implicit) == proposal_key(explicit)
    digest = s.apply(implicit)
    before = {k: v.clone() for k, v in s.changes.items()}
    assert digest and len(before) == (2 if paired else 1)
    s.restore()
    if device == "cuda":
        from lucid2.modifiers.shared_subspace_steering import ptq
        assert ptq._edit_codec(blocks, stock.device) is not None
        monkeypatch.setattr(ptq, "_edit_codec", lambda *_: None)
    assert s.apply(explicit) == digest
    assert all(torch.equal(s.changes[k], v) for k, v in before.items())
    s.restore()
    assert all(torch.equal(w.matrix.packed, stock) for w in s.writers.values())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("groups, size", [(40, 28), (20, 54)])
def test_ptq_fused_products_and_cache(groups, size):
    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering.ptq_kernels import TileCache, packed_mm, unpack

    torch.manual_seed(31)
    b = torch.randint(256, (67, groups, size), device="cuda", dtype=torch.uint8)
    b[..., -2:] = torch.rand(67, groups, 1, device="cuda").half().view(torch.uint8)
    w = unpack(b)
    for count in (1, 16, 40, 80):
        x = torch.randn(count, 5120, device="cuda").bfloat16()
        ref = (x.double() @ w.double().T).bfloat16().float()
        actual = packed_mm(b, x)
        assert (actual - ref).norm() < 0.0005 * ref.norm()
    cache = TileCache(w.numel() * 2)
    first = cache.get(b)
    assert torch.equal(first, w) and cache.get(b) is first
    assert cache.get(b.clone()) is None
    b[0, 0, 0] ^= 255
    assert torch.equal(cache.get(b), unpack(b))
    assert cache.get(b.flip(0)) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("key_width", [4, 63, 96, 128, 256])
def test_ptq_recurrent_scan(key_width):
    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering.ptq_kernels import scan

    torch.manual_seed(31)
    q, k = [torch.nn.functional.normalize(torch.randn(3, 9, 4, key_width, device="cuda"), dim=-1) for _ in range(2)]
    v = torch.randn(3, 9, 4, 71, device="cuda")
    state = torch.randn(3, 4, 71, key_width, device="cuda")
    beta, decay = [torch.rand(3, 9, 4, device="cuda") for _ in range(2)]
    lengths = torch.tensor([1, 5, 9], device="cuda")
    out, final = scan(state, q, k, v, beta, decay, lengths)
    for i in range(9):
        a = state * decay[:, i, :, None, None]
        key = k[:, i, :, None, :]
        delta = (v[:, i] - (a * key).sum(-1)) * beta[:, i, :, None]
        state = torch.where((lengths > i)[:, None, None, None], a + key * delta[..., None], state)
        torch.testing.assert_close(out[:, i], (state * q[:, i, :, None, :]).sum(-1), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(final, state, atol=1e-5, rtol=1e-5)


def test_ptq_attention_buffer_reuses_storage_and_grows():
    pytest.importorskip("triton")
    pytest.importorskip("bonsai_trainer.graph")
    from lucid2.modifiers.shared_subspace_steering.ptq_decode import append_kv

    x = torch.arange(24).reshape(2, 2, 3, 2)
    block = None
    expected = x
    for i in range(10):
        token = x[:, :, :1] + i
        old = block
        block = append_kv(block, expected, token)
        if old is not None and old.size(2) > expected.size(2):
            assert block is old
        expected = torch.cat((expected, token), 2)
        assert torch.equal(block[:, :, :expected.size(2)], expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_ptq_dispatch_reads_live_weights(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering import ptq_kernels as kernels

    torch.manual_seed(21)
    b = torch.randint(256, (2048, 8, 28), device="cuda", dtype=torch.uint8)
    b[..., 26:] = torch.rand(2048, 8, 1, device="cuda").half().view(torch.uint8)
    matrix = SimpleNamespace(
        packed=b, rows=2048, width=1024, compute_dtype=torch.bfloat16,
        shadows=None, scales=None, tiles=lambda: [(0, 2048)],
    )
    fused = Mock(wraps=kernels.packed_mm)
    monkeypatch.setattr(kernels, "packed_mm", fused)
    cache = kernels.TileCache(16 << 20)
    x = torch.randn(80, 1024, device="cuda").bfloat16()
    for count in (16, 80):
        def run(count=count):
            return kernels.linear(matrix, x[:count], rotated=True, cache=cache)

        stock = run()
        matrix.packed = b.flip(0)
        torch.testing.assert_close(run(), stock.flip(-1), rtol=0.01, atol=1e-4)
        matrix.packed = b
        assert torch.equal(run(), stock)
    assert fused.call_count == (3 if torch.cuda.get_device_capability()[0] >= 8 else 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_ptq_logical_views_and_odd_storage():
    pytest.importorskip("triton")
    from types import SimpleNamespace
    from lucid2.modifiers.shared_subspace_steering.ptq_kernels import packed_mm, rotate, scan, unpack

    torch.manual_seed(92)
    def rand(*size):
        return torch.randn(*size, device="cuda")

    b = torch.randint(256, (17, 4, 28), device="cuda", dtype=torch.uint8)
    b[..., 26:] = rand(17, 4, 1).abs().half().view(torch.uint8)
    x = rand(3, 512).bfloat16()
    assert torch.equal(packed_mm(b, x._neg_view()), packed_mm(b, -x))
    m = SimpleNamespace(block_size=512, signs=rand(512))
    assert torch.equal(rotate(m, x._neg_view()), rotate(m, -x))
    args = (rand(2, 4, 16, 128), rand(2, 3, 4, 128), rand(2, 3, 4, 128),
            rand(2, 3, 4, 16), rand(2, 3, 4), rand(2, 3, 4))
    lengths = torch.tensor([3, 1], device="cuda")
    actual = scan(*(v._neg_view() for v in args), lengths)
    expected = scan(*(-v for v in args), lengths)
    for a, e in zip(actual, expected, strict=True):
        assert torch.equal(a, e)
    odd = torch.empty(b.numel() + 1, device=b.device, dtype=b.dtype)[1:].view_as(b)
    odd.copy_(b)
    assert torch.equal(unpack(odd), unpack(b))
    assert torch.equal(packed_mm(odd, x), packed_mm(b, x))


def test_ptq_first_token_monitor_uses_generation_decoder(monkeypatch):
    import sys
    from types import SimpleNamespace as NS

    from lucid2.modifiers.shared_subspace_steering.ptq import _Bonsai
    from lucid2.search.study import first_token_monitor

    class Decoder:
        def __init__(self, model):
            self.model = model

        def forward(self, rows):
            return self.model.values

    monkeypatch.setitem(sys.modules, "lucid2.modifiers.shared_subspace_steering.ptq_decode", NS(Decoder=Decoder))
    local = _Bonsai.__new__(_Bonsai)
    local.model = NS(values=torch.zeros(2, 2))
    local.settings = NS(system_prompt=None, batch_size=2)
    local.sequences = lambda rows: rows
    local.get_logits = lambda rows: pytest.fail("used calibration backbone")
    measure = first_token_monitor(local, [None, None])
    local.model.values = torch.tensor([[0., 0.], [1., 0.]])
    assert measure() == pytest.approx([0., 0.12011450695827755])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_ptq_first_use_matches_resident_and_teacher(monkeypatch):
    from types import SimpleNamespace as NS

    pytest.importorskip("triton")
    pytest.importorskip("bonsai_trainer.graph")
    from lucid2.modifiers.shared_subspace_steering import ptq, ptq_decode, ptq_kernels

    torch.manual_seed(18)
    b = torch.randint(256, (2048, 8, 28), device="cuda", dtype=torch.uint8)
    b[..., 26:] = torch.rand(2048, 8, 1, device="cuda").half().view(torch.uint8)
    matrix = NS(
        packed=None, resident=True, rows=2048, width=1024, compute_dtype=torch.bfloat16,
        shadows=None, scales=None, tiles=lambda: [(0, 2048)],
    )

    def load(start, end, device):
        matrix.packed = b
        return b[start:end]

    matrix._packed_slice = load
    x = torch.randn(8, 1024, device="cuda")
    cold = ptq_kernels.linear(matrix, x, rotated=True)
    assert torch.equal(cold, ptq_kernels.linear(matrix, x, rotated=True))
    with pytest.raises(ValueError, match="product"):
        ptq_kernels.packed_mm(b, x[:, :-1].bfloat16())

    class Decoder:
        def __init__(self, model):
            self.seen = None

        def forward(self, rows):
            assert len(rows) == 1
            self.seen = rows[0] if self.seen is None else torch.cat((self.seen, rows[0]))
            return torch.stack((self.seen[-1], self.seen.sum()))[None]

    monkeypatch.setattr(ptq_decode, "Decoder", Decoder)
    local = ptq._Bonsai.__new__(ptq._Bonsai)
    local.sequences = lambda rows: [torch.tensor([5, 4], device="cuda")]
    local.model = None
    assert local.teacher_logits(None, torch.tensor([6, 7, 8])).tolist() == [
        [4, 9], [6, 15], [7, 22]
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_ptq_scan_split_matches_padded_prefill():
    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering.ptq_kernels import scan

    generator = torch.Generator(device="cuda").manual_seed(277)

    def rand(*shape):
        return torch.rand(*shape, device="cuda", generator=generator)

    state = rand(3, 48, 128, 128)
    q, k = [torch.nn.functional.normalize(rand(3, 8, 48, 128), dim=-1) for _ in range(2)]
    args = (q, k, rand(3, 8, 48, 128), rand(3, 8, 48), rand(3, 8, 48))
    lengths = torch.tensor([4, 8, 1], device="cuda")
    full, final = scan(state, *args, lengths)
    # Hold the gate values fixed to isolate the scan from GEMM rounding.
    last = lengths - 1
    rows = torch.arange(3, device="cuda")
    _, prefix = scan(state, *(x[:, :-1] for x in args), last)
    token, resumed = scan(
        prefix, *(x[rows, last].unsqueeze(1) for x in args), torch.ones_like(lengths)
    )
    assert torch.equal(token[:, 0], full[rows, last])
    assert torch.equal(resumed, final)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@torch.no_grad()
def test_ptq_checkpoint_kernels():
    import os

    path = os.getenv("LUCID2_PTQ_CHECKPOINT")
    if not path:
        pytest.skip("Set LUCID2_PTQ_CHECKPOINT to a local PTQ1_0 or TQ1_0 GGUF")
    pytest.importorskip("triton")
    from bonsai_trainer import BonsaiForCausalLM, codec, kernels
    from bonsai_trainer.weights import PackedWeight
    from lucid2.edit.gguf_blocks import GGMLType
    from lucid2.modifiers.shared_subspace_steering import ptq_decode, ptq_kernels

    model = BonsaiForCausalLM(path, resident=True, precision="bfloat16").eval().cuda()
    embedding = model.embed_tokens
    if getattr(getattr(embedding, "tensor", None), "kind", None) == GGMLType.Q2_K:
        ids = torch.linspace(0, embedding.rows - 1, 17, device="cuda").long()
        for sequences in ([ids[:5], ids[4:]], ids[:, None].unbind()):
            expected = torch.nn.utils.rnn.pad_sequence(
                [embedding(row) for row in sequences], batch_first=True
            )
            assert torch.equal(ptq_decode.embed_rows(model, sequences), expected)

    generator = torch.Generator(device="cuda").manual_seed(277)
    seen = set()
    for matrix in model.modules():
        if not isinstance(matrix, PackedWeight):
            continue
        blocks = matrix._packed_slice(0, matrix.rows, model.final_norm.device)
        for start, end in matrix.tiles():
            tile = blocks[start:end]
            assert torch.equal(
                ptq_kernels.unpack(tile), kernels.dequant(tile, torch.bfloat16)
            ), matrix.tensor.name

        # Exercise changed and unchanged blocks without writing to checkpoint storage.
        sample = blocks[::max(1, matrix.rows // 7)].clone()
        raw = sample.cpu().numpy()
        values, scales = codec.unpack(raw)
        codes, weights = ptq_kernels.edit_unpack(sample)
        assert torch.equal(codes.cpu(), torch.from_numpy(values))
        assert torch.equal(weights.cpu(), torch.from_numpy(scales))
        codes[::2].neg_()
        changed = codes.char().cpu().numpy()
        same = (changed == values).all(-1)
        expected = codec.pack(changed, scales)
        expected[..., :-2][same] = raw[..., :-2][same]
        packed = ptq_kernels.edit_pack(sample, codes, weights.half(), torch.from_numpy(same).cuda())
        assert torch.equal(packed.cpu(), torch.from_numpy(expected)), matrix.tensor.name

        shape = matrix.rows, matrix.width
        if matrix.embedding or shape in seen:
            continue
        seen.add(shape)
        # Use the independent CPU codec and sample across the entire output axis.
        rows = torch.linspace(0, matrix.rows - 1, min(131, matrix.rows)).long()
        codes, scales = codec.unpack(model.source.blocks(matrix.tensor)[rows.numpy()])
        weights = torch.from_numpy(codes) * torch.from_numpy(scales).float().unsqueeze(-1)
        weights = weights.reshape(len(rows), matrix.width).cuda().bfloat16()
        x = torch.randn(65, matrix.width, device="cuda", generator=generator)
        rotated = matrix.rotate(x)
        assert torch.equal(ptq_kernels.rotate(matrix, x), rotated)
        ref = (rotated.bfloat16().double() @ weights.double().T).bfloat16().float()
        for count in (1, 8, 33, 64, 65):
            result = ptq_kernels.linear(matrix, x[:count])[:, rows]
            error = (result - ref[:count]).norm()
            assert error <= 0.0005 * ref[:count].norm(), (matrix.tensor.name, count)
    assert seen


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("layout", ["transpose", "negative", "dtype"])
def test_ptq_cache_distinguishes_views_of_same_storage(layout):
    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering.ptq_kernels import TileCache, unpack

    blocks = torch.arange(4 * 4 * 28, device="cuda").byte().reshape(4, 4, 28)
    blocks[..., 26:] = torch.tensor([0, 60], device="cuda", dtype=torch.uint8)
    cache = TileCache(4 * 4 * 256)
    first = cache.get(blocks)
    assert cache.get(blocks.view_as(blocks)) is first
    if layout == "dtype":
        with pytest.raises(ValueError, match="PTQ"):
            cache.get(blocks.view(torch.int8))
        return
    view = blocks.transpose(0, 1) if layout == "transpose" else blocks._neg_view()
    assert torch.equal(cache.get(view), unpack(view))
    assert torch.equal(cache.get(blocks), unpack(blocks))
    assert cache.remaining == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_single_token_teacher_skips_empty_decode(monkeypatch):
    from types import SimpleNamespace as NS

    pytest.importorskip("triton")
    pytest.importorskip("bonsai_trainer.graph")
    from lucid2.modifiers.shared_subspace_steering import ptq, ptq_decode

    local = ptq._Bonsai.__new__(ptq._Bonsai)
    local.model = None
    local.sequences = lambda rows: [torch.tensor([1, 2], device="cuda")]
    calls = []

    def forward(rows):
        calls.append(rows[0].numel())
        return torch.zeros(1, 8)

    monkeypatch.setattr(ptq_decode, "Decoder", lambda model: NS(forward=forward))
    assert local.teacher_logits(None, torch.tensor([3])).shape == (1, 8)
    assert calls == [2]


def test_tq_requires_correct_recurrence_before_loading(monkeypatch):
    from types import SimpleNamespace as NS
    from lucid2.modifiers.shared_subspace_steering import ptq

    gguf = pytest.importorskip("bonsai_trainer.gguf")
    graph = pytest.importorskip("bonsai_trainer.graph")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.delattr(graph, "normalize_recurrent", raising=False)
    monkeypatch.setattr(gguf, "TQ1_0", 34, raising=False)
    source = NS(meta={"general.architecture": "qwen35"}, tensors={"projection": NS(kind=34)})
    monkeypatch.setattr(gguf, "GGUF", lambda _: source)
    with pytest.raises(ImportError, match="0.7.1"):
        ptq.load("renamed.gguf", None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU ternary codec")
@pytest.mark.parametrize("size", [28, 54])
def test_ternary_edit_codec_exact_bytes(size):
    import numpy as np
    codec = pytest.importorskip("bonsai_trainer.codec")
    from lucid2.modifiers.shared_subspace_steering import ptq_kernels as kernels

    rng = np.random.default_rng(48)
    raw = rng.integers(0, 256, (37, 7, size), dtype=np.uint8)
    raw[..., 0] = np.arange(259).reshape(37, 7).astype(np.uint8)
    raw[..., -2:] = 0
    raw[0, :4, -2:] = [[0, 128], [1, 0], [255, 123], [1, 60]]
    values, scales = codec.unpack(raw)
    odd = torch.empty(raw.size + 1, device="cuda", dtype=torch.uint8)[1:].view(raw.shape)
    odd.copy_(torch.from_numpy(raw))
    for stock, axes in [(odd, (0, 1)), (odd.transpose(0, 1), (1, 0))]:
        codes, weights = kernels.edit_unpack(stock)
        assert torch.equal(codes.cpu(), torch.from_numpy(values).permute(*axes, 2))
        assert torch.equal(weights.cpu(), torch.from_numpy(scales).permute(*axes))
        changed = values.copy()
        changed[::2] = rng.integers(-1, 2, changed[::2].shape, dtype=np.int8)
        next_scales = scales.copy()
        next_scales[1::2] = np.float16(0.25)
        same = (changed == values).all(-1)
        expected = codec.pack(changed, next_scales)
        expected[..., :-2][same] = raw[..., :-2][same]
        q = torch.from_numpy(changed).cuda().permute(*axes, 2).float()
        d = torch.from_numpy(next_scales).cuda().permute(*axes)
        packed = kernels.edit_pack(stock, q, d, (codes == q).all(-1))
        assert torch.equal(packed.cpu(), torch.from_numpy(expected).permute(*axes, 2))
        assert torch.equal(stock.cpu(), torch.from_numpy(raw).permute(*axes, 2))
    with pytest.raises(ValueError, match="Incompatible"):
        kernels.edit_pack(stock, q[..., :-1], d, (codes == q).all(-1))
    with pytest.raises(ValueError, match="Invalid ternary"):
        kernels.edit_pack(stock, q + 3, d, (codes == q).all(-1))


def test_ternary_edit_dispatch_without_gpu(monkeypatch):
    import numpy as np
    from lucid2.modifiers.shared_subspace_steering import ptq

    renamed = object()
    calls = []

    def load(name, package):
        calls.append(name)
        return renamed

    monkeypatch.setattr(ptq, "import_module", load)
    cuda = torch.device("cuda")
    blocks = np.zeros((1, 3, 54), dtype=np.uint8)
    assert ptq._edit_codec(blocks, torch.device("cpu")) is None
    for invalid in (blocks[0], blocks[:0], blocks[..., :-1], blocks.astype(float), blocks[::-1]):
        assert ptq._edit_codec(invalid, cuda) is None
    assert not calls
    for size in (28, 54):
        assert ptq._edit_codec(blocks[..., :size], cuda) is renamed
    assert calls == [".ptq_kernels"] * 2

    def missing(*args):
        raise ImportError("No Triton")

    monkeypatch.setattr(ptq, "import_module", missing)
    assert ptq._edit_codec(blocks, cuda) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("group", [128, 256])
def test_packed_fit_terms_match_reference(monkeypatch, group):
    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering import (
        block_projection, packed_projection, ptq_kernels as kernels,
    )

    torch.manual_seed(718)
    q = torch.randint(-1, 2, (31, 7, group), device="cuda").float()
    q[0] = -1
    q[1] = 1
    grad = torch.randint(-3, 4, q.shape, device=q.device).float()
    up, a, down, b = kernels.exchange_extrema(q, grad)
    hi, plus = grad.masked_fill(q >= 1, -torch.inf).max(-1)
    lo, minus = grad.masked_fill(q <= -1, torch.inf).min(-1)
    assert torch.equal(up, hi) and torch.equal(a, plus)
    assert torch.equal(down, lo) and torch.equal(b, minus)
    scales = torch.rand(q.shape[:2], device=q.device).half().float()
    base = q.flip(0) * scales[..., None]
    offset, mass = kernels.scale_terms(q, scales, base)
    assert torch.equal(offset, q * scales[..., None] - base)
    assert torch.equal(mass, q.square().sum(-1))
    x = torch.randn(8, group * 7, device=q.device)
    y = torch.randn(31, 8, device=q.device)
    limit = base.norm() * .1
    args = q, scales, base, None, x, y, .1, limit, "hybrid"
    actual = packed_projection._fit(*args, validation=(x, y.T))
    swapped, count = block_projection.exchange(q, scales, x, y, limit)
    assert packed_projection._fit_kernels(q, grad) is kernels
    assert packed_projection._fit_kernels(q, grad.transpose(0, 1)) is None
    assert packed_projection._fit_kernels(q._neg_view(), grad) is None
    monkeypatch.setattr(packed_projection, "_fit_kernels", lambda *_: None)
    assert torch.equal(actual, packed_projection._fit(*args, validation=(x, y.T)))
    expected, pairs = block_projection.exchange(q, scales, x, y, limit)
    assert pairs == count and torch.equal(swapped, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@torch.no_grad()
def test_q2_gpu_lookup_padding_repeats_and_reload(monkeypatch):
    from types import SimpleNamespace as NS

    import numpy as np
    pytest.importorskip("triton")
    pytest.importorskip("bonsai_trainer.graph")
    gguf = pytest.importorskip("gguf")
    from lucid2.modifiers.shared_subspace_steering import ptq_decode, ptq_kernels

    rng = np.random.default_rng(92)
    raw = rng.integers(0, 256, (17, 3, 84), dtype=np.uint8)
    raw[..., -4:] = rng.normal(size=(17, 3, 2)).astype("<f2").view(np.uint8)

    class Renamed:
        tensor = NS(kind=gguf.GGMLQuantizationType.Q2_K)
        source = NS(blocks=lambda t: raw)
        cache_head = True
        rows, width = 17, 768

        def __call__(self, ids):
            blocks = self.source.blocks(self.tensor)[ids.cpu().numpy()].reshape(-1, 252)
            return torch.from_numpy(gguf.dequantize(blocks, self.tensor.kind)).to(ids.device)

    m = Renamed()
    model = NS(embed_tokens=m, final_norm=torch.zeros(1, device="cuda"))
    ids = torch.arange(320, device="cuda") % m.rows
    for seq in ([ids[:7], ids[:2], ids[4:9]], ids[:, None].unbind()):
        ref = torch.nn.utils.rnn.pad_sequence([m(row) for row in seq], batch_first=True)
        assert torch.equal(ptq_decode.embed_rows(model, seq), ref)
    table = ptq_decode._q2_table(m, ids.device)
    assert table is ptq_decode._q2_table(m, ids.device)
    assert torch.equal(ptq_kernels.q2_lookup(table, ids[::2]), m(ids[::2]))
    m.source = NS(blocks=lambda t: raw[::-1].copy())
    assert torch.equal(ptq_decode.embed_rows(model, seq)[:, 0], m(ids))
    assert table is not ptq_decode._q2_table(m, ids.device)
    with pytest.raises(ValueError, match="Invalid Q2_K"):
        ptq_kernels.q2_lookup(table[..., :-1], ids)
    m.source = NS(blocks=lambda t: raw)

    def oom(*args, **kwargs):
        raise torch.OutOfMemoryError

    monkeypatch.setattr(torch, "tensor", oom)
    assert torch.equal(ptq_decode.embed_rows(model, seq)[:, 0], m(ids))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("width", [64, 128, 192, 512])
@torch.no_grad()
def test_packed_gate_fusions(width):
    from types import SimpleNamespace as NS
    pytest.importorskip("triton")
    pytest.importorskip("bonsai_trainer.graph")
    from lucid2.modifiers.shared_subspace_steering import ptq_decode, ptq_kernels as k

    torch.manual_seed(254)
    x = torch.randn(5, 13, width, device="cuda")
    gate = torch.randn_like(x)
    scale = 96**-0.5
    w = torch.randn(width, device=x.device)
    result = k.gated_response(x, gate, w, scale, 1e-6)
    expected = ptq_decode.rms(x * scale, w, 1e-6) * torch.nn.functional.silu(gate)
    torch.testing.assert_close(result, expected, rtol=1e-6, atol=1e-6)
    assert k.gated_response(x, gate.half(), w, scale, 1e-6) is None
    for post in (True, False):
        matrix = NS(signs=w.sign(), post_signs=post, block_size=min(width, 64))
        before = k.rotate(matrix, torch.nn.functional.silu(gate) * x)
        after = k.rotate(matrix, gate, up=x)
        torch.testing.assert_close(before, after, rtol=1e-6, atol=1e-6)
        assert k.rotate(matrix, gate, up=x.transpose(0, 1)) is None
        assert k.rotate(NS(), gate, up=x) is None


def test_packed_sampling_retries_sort_without_splitting_random_draw(monkeypatch):
    import sys
    from types import SimpleNamespace as NS

    hf = pytest.importorskip("transformers")
    from lucid2.modifiers.shared_subspace_steering import ptq

    scores = torch.arange(85, dtype=torch.float32).reshape(5, 17) / 19
    local = ptq._Bonsai.__new__(ptq._Bonsai)
    local.model = None
    local.settings = NS(top_k=0)
    local.tokenizer = NS(pad_token_id=0, eos_token_id=16)
    decoder = NS(forward=lambda *a, **kw: scores.clone())
    monkeypatch.setitem(sys.modules, ptq.__package__ + ".ptq_decode", NS(Decoder=lambda _: decoder))
    batch = hf.BatchEncoding({"input_ids": torch.ones(5, 1, dtype=torch.long)})

    def run():
        torch.manual_seed(81)
        result = local.generate(batch, max_new_tokens=3, do_sample=True, temperature=.7, top_p=.9)
        return result[1], torch.get_rng_state()

    before = run()
    original = hf.TopPLogitsWarper.__call__
    calls = []

    def limited(self, ids, logits):
        calls.append(len(logits))
        if len(logits) > 2:
            raise torch.OutOfMemoryError("sort workspace")
        return original(self, ids, logits)

    monkeypatch.setattr(hf.TopPLogitsWarper, "__call__", limited)
    after = run()
    assert all(torch.equal(a, b) for a, b in zip(before, after))
    assert calls.count(5) == 1 and calls[-3:] == [2, 2, 1]


def test_packed_fit_dispatch_without_accelerator(monkeypatch):
    from types import SimpleNamespace as NS
    from lucid2.modifiers.shared_subspace_steering import packed_projection as p

    assert p._fit_kernels(torch.empty(1, 1, 256)) is None
    fake = NS(is_cuda=True, ndim=3, shape=(5, 2, 256), numel=lambda: 2560,
              size=lambda i: 256, dtype=torch.float32, device=torch.device("cuda"),
              is_neg=lambda: False, is_contiguous=lambda: True, requires_grad=False)
    kernels = object()
    monkeypatch.setattr(p, "import_module", lambda *_: kernels)
    assert p._fit_kernels(fake, fake) is kernels
    assert p._fit_kernels(fake, torch.empty(1)) is None

    def missing(*args):
        raise ImportError

    monkeypatch.setattr(p, "import_module", missing)
    assert p._fit_kernels(fake) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("size", [28, 54])
def test_ternary_tile_choice_preserves_product(size, monkeypatch):
    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering import ptq_kernels as k

    torch.manual_seed(45)
    blocks = torch.randint(256, (2051, 5, size), device="cuda", dtype=torch.uint8)
    blocks[..., -2:] = torch.rand(2051, 5, 1, device="cuda").half().view(torch.uint8)
    x = torch.randn(64, 5 * k._GROUP[size], device="cuda").bfloat16()
    assert k._product_tile(64, len(blocks), 48) == (64, 64)
    assert k._product_tile(64, len(blocks), 16) == (64, 32)
    original = k._product_tile
    monkeypatch.setattr(k, "_product_tile", lambda b, r, _: original(b, r, 48))
    wide = k.packed_mm(blocks, x)
    monkeypatch.setattr(k, "_product_tile", lambda b, r, _: original(b, r, 16))
    assert torch.equal(wide, k.packed_mm(blocks, x))
