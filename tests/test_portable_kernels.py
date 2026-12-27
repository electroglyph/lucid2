# SPDX-License-Identifier: Apache-2.0
"""Generation primitives shared by CUDA and ROCm."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA or ROCm required"
)


@pytest.mark.parametrize("channels,taps,bias", [(257, 3, True), (8192, 4, False)])
@torch.no_grad()
def test_causal_step(channels, taps, bias):
    from lucid2.modifiers.shared_subspace_steering.conv_step import step

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    torch.manual_seed(0)
    batch = 32 if bias else 2
    state = rand(batch, channels, taps)
    w = rand(channels, taps)
    b = rand(channels) if bias else None
    for _ in range(3):
        x = rand(batch, channels, 1)
        expected = torch.cat([state[:, :, 1:], x], -1)
        ref = torch.nn.functional.conv1d(expected, w[:, None], b, groups=channels)
        y = step(x, state, w, b, "silu")
        assert torch.equal(state, expected)
        torch.testing.assert_close(
            y, torch.nn.functional.silu(ref), atol=0.002, rtol=0.01
        )
    assert step(x, state, w, b, "relu") is None
    assert torch.equal(state, expected)


@pytest.mark.parametrize("width,values", [(64, 32), (128, 128)])
@torch.no_grad()
def test_grouped_delta(width, values):
    from lucid2.modifiers.shared_subspace_steering.gated_delta import decode

    torch.manual_seed(23)
    state = torch.randn(3, 4, width, values, device="cuda")
    ref = state.clone()
    for _ in range(512 if width == 64 else 6):
        q, k = torch.randn(2, 3, 1, 2, width, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(3, 1, 4, values, device="cuda", dtype=q.dtype)
        g = -torch.rand(3, 1, 4, device="cuda")
        b = torch.rand_like(g)
        old = state.clone()
        y, new = decode(q, k, v, g, b, state)
        assert torch.equal(state, old)
        state = new
        q, k = [z.float().squeeze(1).repeat_interleave(2, 1) for z in (q, k)]
        q, k = [z * torch.rsqrt((z * z).sum(-1, keepdim=True) + 1e-6) for z in (q, k)]
        ref = ref * g[:, 0, :, None, None].exp()
        delta = (v[:, 0].float() - (ref * k[..., None]).sum(-2)) * b[:, 0, :, None]
        ref = ref + k[..., None] * delta.unsqueeze(-2)
        expected = (ref * (q[..., None] * width**-0.5)).sum(-2)
        torch.testing.assert_close(ref, state, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(y[:, 0].float(), expected, atol=0.001, rtol=0.005)


@torch.no_grad()
def test_chunk_boundary_and_continuation():
    from lucid2.modifiers.shared_subspace_steering.gated_delta import prefill

    hf = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    torch.manual_seed(888)
    q, k = torch.randn(2, 2, 71, 2, 64, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(2, 71, 4, 64, device="cuda", dtype=q.dtype)
    g = -torch.rand(2, 71, 4, device="cuda")
    b = torch.rand_like(g)
    args = (q, k, v, g, b)
    opts = {
        "output_final_state": True,
        "use_qk_l2norm_in_kernel": True,
        "output_router_logits": False,
    }
    y, state = prefill(*args, **opts)
    # On GPU Transformers can delegate this reference to an installed FLA
    # kernel. Use the CPU PyTorch path for the FP32 recurrence comparison.
    ref, expected = hf.torch_chunk_gated_delta_rule(*(x.cpu() for x in args), **opts)
    torch.testing.assert_close(y.cpu(), ref, atol=0.001, rtol=0.01)
    torch.testing.assert_close(state.cpu(), expected, atol=2e-6, rtol=1e-5)
    a, s = prefill(*(x[:, :65] for x in args), **opts)
    z, last = prefill(*(x[:, 65:] for x in args), initial_state=s, **opts)
    viewed, cache = prefill(
        *(torch._neg_view(-x[:, 65:]) for x in args), initial_state=torch._neg_view(-s), **opts
    )
    assert torch.equal(viewed, z) and torch.equal(cache, last)
    torch.testing.assert_close(y, torch.cat((a, z), 1), atol=0.001, rtol=0.01)
    torch.testing.assert_close(last, state, atol=2e-6, rtol=1e-5)
    assert prefill(*args, cu_seqlens=torch.ones(1), **opts) is None
    assert prefill(*args, use_qk_l2norm_in_kernel=True)[1] is None


@torch.no_grad()
@pytest.mark.parametrize("gate_kind", ["silu", "sigmoid"])
def test_gated_norm_discovery_and_restoration(gate_kind):
    from lucid2.modifiers.shared_subspace_steering.fast_decode import (
        accelerated,
        backends,
    )

    class Norm(torch.nn.Module):
        activation = gate_kind
        variance_epsilon = 1e-6

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.randn(128, device="cuda", dtype=torch.bfloat16)
            )

        def forward(self, hidden_states, gate):
            n = torch.nn.functional.rms_norm(
                hidden_states.float(), (128,), eps=self.variance_epsilon
            )
            return (
                self.weight
                * n.to(hidden_states)
                * (
                    torch.nn.functional.silu(gate.float())
                    if self.activation == "silu"
                    else gate.float().sigmoid()
                )
            ).to(hidden_states)

    class Other(Norm):
        def forward(self, hidden_states, gate):
            return hidden_states + gate

    torch.manual_seed(0)
    model = Norm().eval()
    ops = backends(model)
    assert ops and not backends(Other().eval())
    x, g = torch.randn(2, 1024, 128, device="cuda", dtype=torch.bfloat16)
    expected = model(x, g)
    with accelerated(ops):
        assert "forward" in vars(model)
        torch.testing.assert_close(model(x, g), expected, atol=0.002, rtol=0.012)
    assert "forward" not in vars(model)


@pytest.mark.parametrize("streams,combine", [(2, False), (4, True)])
@torch.no_grad()
def test_stream_mixing(streams, combine):
    from types import SimpleNamespace

    from lucid2.modifiers.shared_subspace_steering.fast_decode import (
        accelerated,
        backends,
    )

    hf = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    cfg = SimpleNamespace(
        hc_count=streams, hidden_size=512, hc_lowrank=32, rms_norm_eps=1e-6
    )
    torch.manual_seed(0)
    layer = hf.Qwen4MoeTextGatedResidual(cfg, combine).eval().cuda().bfloat16()
    x = torch.randn(2, 32, 512 * streams, device="cuda", dtype=torch.bfloat16)
    expected = layer(x)
    ops = backends(layer)
    assert ops
    with accelerated(ops):
        actual = layer(x)
        if combine:
            assert actual[1] is x
            assert torch.equal(actual[2], expected[2])
        torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.012)


@pytest.mark.parametrize("length,budget,group", [(1, 2048, 4), (13, 9, 4), (5, 6, 2)])
@torch.no_grad()
def test_sparse_selection(length, budget, group):
    from lucid2.modifiers.shared_subspace_steering.sparse_selection import select

    hf = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    mask = torch.tensor(
        [
            [0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 7, 8, 9, 10],
            [0, 1, 2, 3, 4, 9, 10, 11, 12, 13, 14, 15, 16, 17],
        ],
        device="cuda",
    )
    scores = torch.randint(3, (2, length, 9), device="cuda").float()
    for tail in (False, True):
        args = (scores, mask, budget, group, tail)
        expected = hf.select_compression_indices(*args)
        assert select(*args, unknown_layout=True) is None
        actual = select(*args, output_router_logits=False)
        assert actual.dtype == expected.dtype and torch.equal(actual, expected)


@torch.no_grad()
def test_routed_experts():
    from lucid2.modifiers.shared_subspace_steering.fast_decode import (
        accelerated,
        backends,
    )

    hf = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    cfg = hf.Qwen4MoeTextConfig(
        hidden_size=256, num_experts=8, num_experts_per_tok=4, moe_intermediate_size=128
    )
    cfg._experts_implementation = "eager"
    layer = hf.Qwen4MoeTextExperts(cfg).cuda().bfloat16().eval()
    for w in layer.parameters():
        w.normal_(0, 0.05)
    ops = backends(layer)
    assert ops
    x = torch.randn(57, 256, device="cuda", dtype=torch.bfloat16)
    ids = torch.rand(57, 8, device="cuda").topk(4).indices
    ids[-1] = 8
    weights = torch.rand(57, 4, device="cuda").softmax(-1).bfloat16()
    ref = layer(x, ids, weights)
    with accelerated(ops):
        result = layer(x, ids, weights)
    # Sorting a transposed routing matrix can preserve its column-major layout.
    strided = ids.T.contiguous().T
    assert not strided.is_contiguous()
    with accelerated(ops):
        transposed = layer(x, strided, weights.T.contiguous().T)
    assert torch.equal(transposed, result)
    assert not result[-1].any()
    torch.testing.assert_close(result, ref, atol=0.005, rtol=0.015)
    layer.gate_up_proj = torch.nn.Parameter(layer.gate_up_proj.transpose(1, 2))
    assert not backends(layer)


@torch.no_grad()
def test_grouped_offset_normalization():
    from lucid2.modifiers.shared_subspace_steering.fast_decode import (
        accelerated,
        backends,
    )

    hf = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    layer = hf.Qwen4MoeTextRMSNorm(8192, 2048).eval().cuda().bfloat16()
    layer.weight.uniform_(-0.5, 0.5)
    x = torch.randn(2, 8, 8192, device="cuda", dtype=torch.bfloat16)
    x[..., 2048:4096] *= 100
    x[..., :2048] = 0
    expected = layer(x)
    ops = backends(layer)
    assert ops
    with accelerated(ops):
        torch.testing.assert_close(layer(x), expected, atol=0.002, rtol=0.012)


@pytest.mark.parametrize("length", [1, 77, 1024])
@torch.no_grad()
def test_sparse_sdpa_mask(length):
    from types import SimpleNamespace

    from lucid2.modifiers.shared_subspace_steering.sparse_mask import mask

    cfg = SimpleNamespace(_attn_implementation="sdpa")
    ids = torch.randint(-2, length + 3, (2, 3, 705), device="cuda", dtype=torch.int32)
    ids[0, 0] = -1
    ids[1, 1, :300] = 0
    expected = torch.zeros(2, 1, 3, length + 1, device="cuda", dtype=torch.bool)
    expected.scatter_(
        -1, torch.where((ids >= 0) & (ids < length), ids, length).long()[:, None], True
    )
    actual = mask(cfg, ids, None, length)
    assert torch.equal(actual, expected[..., :length])
    cfg._attn_implementation = "eager"
    assert mask(cfg, ids, None, length) is None


@torch.no_grad()
@pytest.mark.parametrize("use_flash", [False, True])
def test_hybrid_generation_dispatch(monkeypatch, use_flash):
    from lucid2.modifiers.shared_subspace_steering import fast_decode, gated_delta

    hf = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    torch.manual_seed(999)
    config = hf.Qwen4MoeTextConfig(
        vocab_size=128,
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "indexed_attention"],
        hc_count=4,
        hc_lowrank=32,
        ple_layer_ids=[],
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        indexer_head_dim=64,
        indexer_n_heads=2,
        pad_token_id=0,
        output_gate_type="sigmoid",
    )
    config._attn_implementation = "sdpa"
    config._experts_implementation = "eager"
    model = hf.Qwen4MoeForCausalLM(config).cuda().bfloat16().eval()
    ids = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], device="cuda")

    def run():
        return model.generate(
            ids,
            attention_mask=ids.ne(0).long(),
            max_new_tokens=3,
            min_new_tokens=3,
            do_sample=False,
            pad_token_id=0,
        )

    calls = []

    def record(fn, name):
        from functools import wraps

        @wraps(fn)
        def wrapped(*args, **kwargs):
            result = fn(*args, **kwargs)
            if result is not None:
                calls.append(name)
            return result

        return wrapped

    flash = ()
    if use_flash:
        kernels = fast_decode.flash_kernels(model.device)
        if not kernels:
            pytest.skip("requires compatible CUDA or ROCm with FLA")
        version, chunk, step = kernels
        flash = version, record(chunk, "prefill"), record(step, "decode")
    else:
        for name in ("prefill", "decode"):
            monkeypatch.setattr(gated_delta, name, record(getattr(gated_delta, name), name))
    monkeypatch.setattr(fast_decode, "flash_kernels", lambda device: flash)
    ops = fast_decode.backends(model)
    assert {"select_compression_indices", "build_attention_mask_from_topk"} <= {
        key for (_, key), _ in ops
    }
    assert {"group_rms", "gated_norm", "mix_streams", "experts"} <= {
        f.__name__ for _, f in ops
    }
    with fast_decode.accelerated(ops):
        # Without normalization this falls through to Transformers, which may
        # forward the sixth positional argument to FLA as the attention scale.
        q = torch.randn(2, 4, 2, 64, device="cuda", dtype=torch.bfloat16) * 0.1
        v = torch.randn(2, 4, 4, 64, device="cuda", dtype=q.dtype)
        g = -torch.rand(2, 4, 4, device="cuda")
        args = q, q, v, g, g.sigmoid().to(q)
        chunk = hf.torch_chunk_gated_delta_rule
        assert torch.equal(chunk(*args, 64)[0], chunk(*args, chunk_size=64)[0])
        first = run()
        assert calls == ["prefill", "decode", "decode"]
        assert torch.equal(run(), first)
    calls.clear()
    assert torch.equal(run(), first)
    assert not calls


def test_sparse_signature_requires_keyword_support():
    from lucid2.modifiers.shared_subspace_steering.fast_decode import compatible

    def fixed(scores):
        pass

    def extended(scores, **kwargs):
        pass

    assert compatible(fixed, extended)
    assert compatible(extended, extended)
    assert not compatible(extended, fixed)


@torch.no_grad()
def test_row_norm_dispatch(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import fast_decode, row_norm

    class Scale(torch.nn.Module):
        variance_epsilon = 1e-6

        def forward(self, hidden_states):
            x = hidden_states.float()
            y = x * torch.rsqrt(x.square().mean(-1, True) + self.variance_epsilon)
            return (getattr(self, "weight", 1) * y).to(hidden_states)

    class Different(Scale):
        def forward(self, hidden_states):
            return hidden_states

    monkeypatch.setenv("LUCID2_TRITON_DECODE", "1")
    layers = torch.nn.ModuleList([Scale(), Scale(), Different()]).eval()
    layers[0].weight = torch.nn.Parameter(torch.randn(2304, device="cuda"))
    targets = fast_decode.backends(layers)
    assert [m for (m, _), _ in targets] == list(layers[:2])
    for layer, width in zip(layers[:2], (2304, 128), strict=True):
        x = torch.randn(4, 3, width, device="cuda", dtype=torch.bfloat16)
        expected = layer(x)
        with fast_decode.accelerated(targets):
            torch.testing.assert_close(layer(x), expected)
            assert row_norm.rms(layer, x[..., ::2]) is None
        assert "forward" not in vars(layer)


@torch.no_grad()
def test_head_clipping(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import fast_decode, head_clip

    class Clip(torch.nn.Module):
        threshold = 8.0

        def forward(self, hidden_states):
            x = hidden_states.float()
            norm = x.norm(dim=-1, keepdim=True)
            return (x * (self.threshold / (norm + 1e-6)).clamp(max=1)).to(hidden_states)

    class Scaled(Clip):
        def forward(self, hidden_states, position_ids=None):
            return super().forward(hidden_states.float() * self.scale).to(hidden_states)

    class Dynamic(Scaled):
        def forward(self, hidden_states, position_ids=None):
            return super().forward(hidden_states) + position_ids[..., None, None]

    layers = torch.nn.ModuleList([Clip(), Scaled(), Dynamic()]).eval()
    for layer in layers[1:]:
        layer.scale = torch.nn.Parameter(torch.randn(8, 128, device="cuda"))
    monkeypatch.setenv("LUCID2_TRITON_DECODE", "1")
    targets = fast_decode.backends(layers)
    assert [m for (m, _), _ in targets] == list(layers[:2])
    x = torch.randn(4, 3, 8, 128, device="cuda", dtype=torch.bfloat16)
    x[0].zero_()
    for layer in layers[:2]:
        expected = layer(x)
        with fast_decode.accelerated(targets):
            torch.testing.assert_close(layer(x), expected)
            assert head_clip.clip(layer, x.transpose(1, 2)) is None


@torch.no_grad()
def test_softcapped_gate():
    from lucid2.modifiers.shared_subspace_steering import capped_gate, fast_decode

    class Cap(torch.nn.Module):
        def __init__(self, cap):
            super().__init__()
            self.softcap = cap

        def forward(self, x):
            return (x / self.softcap).tanh() * self.softcap

    class Gate(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_softcap = Cap(4.0)
            self.up_softcap = Cap(25.0)

        def forward(self, gate, up):
            a = self.gate_softcap(gate.float()) * gate.float().sigmoid()
            return (a * self.up_softcap(up.float())).to(gate)

    layer = Gate().eval()
    targets = {}
    fast_decode.check_forward(
        targets, layer, capped_gate.probe(layer, "cuda"), capped_gate.capped_gate
    )
    assert targets
    pair = torch.randn(11, 2304, dtype=torch.bfloat16, device="cuda") * 30
    gate, up = pair.chunk(2, dim=1)
    expected = layer(gate, up)
    with fast_decode.accelerated(tuple(targets.items())):
        torch.testing.assert_close(layer(gate, up), expected)
        assert capped_gate.capped_gate(layer, gate.T, up.T) is None


@pytest.mark.parametrize("k", [1, 3, 8, 16])
@torch.no_grad()
def test_weighted_expert_sum(k):
    from lucid2.modifiers.shared_subspace_steering.bank_kernel import combine

    ids = torch.randint(4, (40, k), device="cuda")
    weights = torch.randn(40, k, device="cuda")
    values = torch.randn(40 * k, 513, device="cuda", dtype=torch.bfloat16)
    parts = values.view(40, k, -1) * weights[..., None]
    order = ids.argsort(dim=1, stable=True)
    expected = torch.zeros_like(parts[:, 0])
    for part in parts.gather(1, order[..., None].expand_as(parts)).unbind(1):
        expected.add_(part)
    assert combine(values, weights, ids).equal(expected.bfloat16())
    assert combine(values, weights.half(), ids) is None
    with torch.enable_grad():
        assert combine(values, weights, ids) is None


@torch.no_grad()
def test_independent_float_convolution(monkeypatch):
    import sys

    from lucid2.modifiers.shared_subspace_steering import conv_step, fast_decode

    class Filter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1d = torch.nn.Conv1d(
                32, 32, 4, groups=32, bias=False, device="cuda"
            )

        def forward(self, x, state):
            return module.causal_conv1d_update(x, state, self.conv1d.weight[:, 0])

    def update(hidden_states, conv_state, weight, bias=None, activation=None):
        conv_state.copy_(torch.cat([conv_state[:, :, 1:], hidden_states], 2))
        return (conv_state * weight).sum(-1, keepdim=True)

    module = sys.modules[__name__]
    monkeypatch.setattr(module, "causal_conv1d_update", update, raising=False)
    monkeypatch.setenv("LUCID2_TRITON_DECODE", "1")
    layer = Filter().eval()
    targets = fast_decode.backends(layer)
    assert len(targets) == 1
    x = torch.randn(3, 32, 1, device="cuda")
    state = torch.randn(3, 32, 4, device="cuda")
    ref = state.clone()
    expected = layer(x, ref)
    with fast_decode.accelerated(targets):
        torch.testing.assert_close(layer(x, state), expected)
    assert torch.equal(state, ref) and module.causal_conv1d_update is update
    assert not conv_step.matches_update(lambda x, s, w: x, layer.conv1d)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@torch.no_grad()
def test_rms_dispatch_preserves_round_before_scale(dtype, monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import fast_decode

    class RoundFirst(torch.nn.Module):
        variance_epsilon = 1e-6

        def forward(self, hidden_states):
            x = hidden_states.float()
            y = x * torch.rsqrt(x.square().mean(-1, True) + self.variance_epsilon)
            return self.weight * y.to(hidden_states.dtype)

    monkeypatch.setenv("LUCID2_TRITON_DECODE", "1")
    layer = RoundFirst().eval()
    layer.weight = torch.nn.Parameter(
        torch.full((128,), 1.375, dtype=dtype, device="cuda")
    )
    x = torch.arange(128, device="cuda").float().sin().bfloat16().view(1, 1, -1)
    expected = layer(x)
    with fast_decode.accelerated(fast_decode.backends(layer)):
        actual = layer(x)
    assert actual.dtype == expected.dtype
    assert actual.equal(expected)


@torch.no_grad()
def test_rms_probe_declines_unsupported_precision(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import fast_decode

    class Restricted(torch.nn.Module):
        variance_epsilon = 1e-6

        def forward(self, hidden_states):
            if hidden_states.dtype == torch.float16:
                raise RuntimeError("FP16 unsupported")
            x = hidden_states.float()
            return (x * torch.rsqrt(x.square().mean(-1, True) + self.variance_epsilon)).to(hidden_states)

    monkeypatch.setenv("LUCID2_TRITON_DECODE", "1")
    layer = Restricted().eval()
    layer.weight = torch.nn.Parameter(torch.ones(128, device="cuda"))
    assert not fast_decode.backends(layer)
    assert "forward" not in vars(layer)


@torch.no_grad()
def test_scaled_clipping_preserves_promoted_output(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import fast_decode

    class Promote(torch.nn.Module):
        threshold = 8.0

        def forward(self, hidden_states, position_ids=None):
            x = hidden_states * self.scale
            norm = x.norm(dim=-1, keepdim=True)
            return x * (self.threshold / (norm + 1e-6)).clamp(max=1)

    layer = Promote().eval()
    layer.scale = torch.nn.Parameter(torch.full((2, 128), 1.3, device="cuda"))
    monkeypatch.setenv("LUCID2_TRITON_DECODE", "1")
    x = torch.ones(2, 1, 2, 128, device="cuda", dtype=torch.bfloat16)
    expected = layer(x)
    with fast_decode.accelerated(fast_decode.backends(layer)):
        torch.testing.assert_close(layer(x), expected)


@torch.no_grad()
def test_capped_gate_preserves_promoted_dtype(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import fast_decode

    class Cap(torch.nn.Module):
        softcap = 4.0

        def forward(self, x):
            return (x.float() / self.softcap).tanh() * self.softcap

    class Gate(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_softcap = Cap()
            self.up_softcap = Cap()

        def forward(self, gate, up):
            return (
                self.gate_softcap(gate) * gate.float().sigmoid() * self.up_softcap(up)
            )

    layer = Gate()
    model = torch.nn.ModuleList([torch.nn.Linear(1, 1, device="cuda"), layer]).eval()
    monkeypatch.setenv("LUCID2_TRITON_DECODE", "1")
    x = torch.ones(4, 128, dtype=torch.bfloat16, device="cuda")
    expected = layer(x, x)
    with fast_decode.accelerated(fast_decode.backends(model)):
        torch.testing.assert_close(layer(x, x), expected)


@pytest.mark.parametrize("strided", ["codes", "scale", "offset"])
@torch.no_grad()
def test_fractional_decode_respects_strided_parts(strided):
    from lucid2.modifiers.shared_subspace_steering.q4_linear import decode

    parts = dict(
        codes=torch.arange(4 * 256, device="cuda").reshape(4, 256).byte(),
        scale=torch.arange(1, 9, device="cuda").reshape(4, 2).half(),
        offset=torch.arange(8, device="cuda").reshape(4, 2).half(),
    )
    expected = decode(*(v.cpu() for v in parts.values()))
    part = parts[strided]
    parts[strided] = torch.stack((part, torch.zeros_like(part)), -1)[..., 0]
    torch.testing.assert_close(decode(**parts).cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.no_grad()
def test_grouped_delta_rebatching_and_nonsquare_state(dtype):
    from lucid2.modifiers.shared_subspace_steering.gated_delta import prefill, decode

    gen = torch.Generator(device="cuda").manual_seed(13)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", generator=gen)

    # Strided activations, three value heads per key and unequal head widths.
    q, k = rand(2, 3, 9, 2, 64).to(dtype)[..., ::2]
    v = rand(3, 9, 6, 96).to(dtype)[..., ::2]
    g, b = rand(2, 3, 9, 6)
    args = (q, k, v, -g.abs(), b.sigmoid())
    state = rand(3, 6, 32, 48)
    original = state.clone()
    y, last = prefill(
        *args,
        initial_state=state,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    order = torch.tensor([2, 0, 2, 1], device="cuda")
    carry = state[order]
    outputs = []
    for i in range(9):
        out, carry = decode(*(x[order, i : i + 1] for x in args), carry)
        outputs.append(out)
    torch.testing.assert_close(torch.cat(outputs, 1), y[order], atol=0.001, rtol=0.01)
    torch.testing.assert_close(carry, last[order], atol=2e-6, rtol=1e-5)
    assert torch.equal(state, original)


@torch.no_grad()
def test_unsupported_probe_shape_leaves_module_untouched():
    from lucid2.modifiers.shared_subspace_steering.fast_decode import backends

    class FixedRank(torch.nn.Module):
        variance_epsilon = 1e-6

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(64, device="cuda"))

        def forward(self, hidden_states):
            return torch.mm(hidden_states, self.weight.diag())

    layer = FixedRank().eval()
    x = torch.ones((4, 64), device="cuda")
    assert torch.equal(layer(x), x)
    assert not backends(layer)
    assert torch.equal(layer(x), x)


@torch.no_grad()
def test_gated_probe_rejects_incompatible_rank():
    from lucid2.modifiers.shared_subspace_steering.fast_decode import backends

    class SequenceGate(torch.nn.Module):
        activation = "sigmoid"
        variance_epsilon = 1e-6

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.ones(64, device="cuda", dtype=torch.bfloat16)
            )

        def forward(self, hidden_states, gate):
            return torch.bmm(hidden_states, gate.transpose(-2, -1))

    layer = SequenceGate().eval()
    x = torch.ones((2, 3, 64), device="cuda", dtype=torch.bfloat16)
    assert layer(x, x).shape == (2, 3, 3)
    assert not backends(layer)


@torch.no_grad()
def test_recurrent_dispatch_checks_real_cache_semantics(monkeypatch):
    import sys
    from lucid2.modifiers.shared_subspace_steering import fast_decode, properties

    module = sys.modules[__name__]

    def causal_conv1d_update(
        hidden_states, conv_state, weight, bias=None, activation=None
    ):
        conv_state.copy_(torch.cat([hidden_states, conv_state[:, :, :-1]], -1))
        return (conv_state * weight).sum(-1, keepdim=True)

    class Recurrent(torch.nn.Module):
        head_k_dim = head_v_dim = 64

        def forward(self, x, state, w):
            return module.causal_conv1d_update(x, state, w)

    layer = Recurrent().eval()
    monkeypatch.setattr(
        module, "causal_conv1d_update", causal_conv1d_update, raising=False
    )
    monkeypatch.setattr(properties, "fused_delta_writer", lambda mod: mod is layer)
    x = torch.ones(2, 64, 1, dtype=torch.bfloat16, device="cuda")
    state = x.new_zeros(2, 64, 4)
    w = torch.arange(4, device="cuda").to(x).repeat(64, 1)
    ref = state.clone()
    with fast_decode.accelerated(fast_decode.backends(layer)):
        assert not layer(torch.zeros_like(x), state, w).any()
        for _ in range(3):
            expected = causal_conv1d_update(x, ref, w)
            actual = layer(x, state, w)
            assert torch.equal(state, ref)
            assert torch.equal(actual, expected)


@torch.no_grad()
def test_convolution_rechecks_precision_after_rebatching():
    from lucid2.modifiers.shared_subspace_steering.conv_step import step
    from lucid2.modifiers.shared_subspace_steering.fast_decode import checked_convolution

    # A change in batch shape requires an independent check.
    channels, taps = 257, 4
    generator = torch.Generator(device="cuda").manual_seed(10)
    weight = torch.randn(
        channels, taps, device="cuda", dtype=torch.bfloat16, generator=generator
    )

    def original(x, state, w, bias, activation):
        state.copy_(torch.cat([state[..., 1:], x], dim=-1))
        return torch.nn.functional.conv1d(state, w[:, None], groups=channels)

    calls = []

    def reference(x, state, *args):
        calls.append(len(x))
        return original(x, state, *args)

    run = checked_convolution(reference, step)
    for batch in (1, 8):
        z = torch.arange(batch * channels * taps, device="cuda").float()
        z = z.view(batch, channels, taps)
        x = z[..., -1:].cos().bfloat16().contiguous()
        state = z.sin().bfloat16()
        ref = state.clone()
        expected = original(x, ref, weight, None, None)
        assert torch.equal(run(x, state, weight), expected)
        assert torch.equal(state, ref)
    assert set(calls) == {1, 8}


@pytest.mark.skipif(not torch.version.hip, reason="ROCm FP16 convolution")
@torch.no_grad()
def test_rocm_fp16_convolution_defers_without_mutating_cache():
    from lucid2.modifiers.shared_subspace_steering.conv_step import step

    state = torch.randn(4, 2048, 4, device="cuda", dtype=torch.float16)
    original = state.clone()
    x = torch.randn_like(state[..., :1]).contiguous()
    weight = torch.randn_like(state[0])
    assert step(x, state, weight) is None
    assert torch.equal(state, original)


@torch.no_grad()
def test_float_causal_prefill_dispatch(monkeypatch):
    import sys

    from lucid2.modifiers.shared_subspace_steering import fast_decode

    module = sys.modules[__name__]
    calls = []

    def causal_conv1d_fn(
        hidden_states, weight, bias=None, activation=None, dilation=1, **kwargs
    ):
        calls.append(dilation)
        pad = (weight.size(1) - 1) * dilation
        return torch.nn.functional.conv1d(
            hidden_states,
            weight[:, None],
            padding=pad,
            groups=weight.size(0),
            dilation=dilation,
        )[..., : hidden_states.size(-1)]

    class Filter(torch.nn.Module):
        def forward(self, x, **kwargs):
            return module.causal_conv1d_fn(x, self.conv1d.weight[:, 0], **kwargs)

    monkeypatch.setattr(module, "causal_conv1d_fn", causal_conv1d_fn, raising=False)
    monkeypatch.setenv("LUCID2_TRITON_DECODE", "1")
    layer = Filter()
    layer.conv1d = torch.nn.Conv1d(257, 257, 4, groups=257, bias=False, device="cuda")
    targets = fast_decode.backends(layer.eval())
    x = torch.randn(8, 37, 257, device="cuda").transpose(1, 2)
    expected = layer(x)
    calls.clear()
    with fast_decode.accelerated(targets):
        torch.testing.assert_close(
            layer(x, position_ids=torch.arange(37, device="cuda")[None]), expected
        )
        assert not calls
        layer(x, dilation=2)
        layer(x, custom=True)
        assert calls == [2, 1]
    assert module.causal_conv1d_fn is causal_conv1d_fn

    def incompatible(
        hidden_states, weight, bias=None, activation=None, dilation=1, **kwargs
    ):
        return hidden_states

    monkeypatch.setattr(module, "causal_conv1d_fn", incompatible)
    assert not fast_decode.backends(layer)


@torch.no_grad()
def test_fused_silu_convolution_dispatch():
    from lucid2.modifiers.shared_subspace_steering.conv_step import step
    from lucid2.modifiers.shared_subspace_steering.fast_decode import checked_convolution

    def fused(x, state, w, bias, activation):
        state.copy_(torch.cat([state[..., 1:], x], -1))
        y = (state.float() * w.float()).sum(-1, keepdim=True)
        return torch.nn.functional.silu(y).to(x.dtype)

    run = checked_convolution(fused, step)
    z = torch.arange(8 * 8192 * 4, device="cuda").float().reshape(8, 8192, 4)
    x = z[..., -1:].cos().bfloat16().contiguous()
    w = z[0].cos().bfloat16()
    state = z.sin().bfloat16()
    ref = state.clone()
    expected = fused(x, ref, w, None, "silu")
    assert torch.equal(run(x, state, w, activation="silu"), expected)
    assert torch.equal(state, ref)
    assert list(run._convolution_checks.values()) == [True]


@torch.no_grad()
@pytest.mark.parametrize("zero", ["weight", "bias"])
def test_convolution_rounding_probe_survives_zero_first_layer(zero):
    from lucid2.modifiers.shared_subspace_steering.conv_step import step
    from lucid2.modifiers.shared_subspace_steering.fast_decode import checked_convolution

    def fused(x, state, w, bias, activation):
        state.copy_(torch.cat([state[..., 1:], x], -1))
        y = (state.float() * w.float()).sum(-1, keepdim=True)
        if bias is not None:
            y = y + bias.float()[None, :, None]
        return torch.nn.functional.silu(y).to(x.dtype)

    run = checked_convolution(fused, step)
    z = torch.arange(4 * 512 * 4, device="cuda").float().reshape(4, 512, 4)
    x = z[..., -1:].cos().bfloat16().contiguous()
    state = z.sin().bfloat16()
    ref = state.clone()
    w = torch.zeros_like(state[0])
    bias = w.new_zeros(512) if zero == "bias" else None
    assert torch.equal(run(x, state, w, bias, "silu"), fused(x, ref, w, bias, "silu"))
    w.copy_(z[0].cos())
    if bias is not None:
        bias.copy_(z[0, :, 1].sin())
    actual = run(x, state, w, bias, "silu")
    expected = fused(x, ref, w, bias, "silu")
    assert torch.equal(state, ref)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@torch.no_grad()
@pytest.mark.parametrize("stage", ["update", "prefill"])
def test_convolution_probe_declines_fixed_channels_and_propagates_oom(stage):
    from lucid2.modifiers.shared_subspace_steering import conv_step

    conv = torch.nn.Conv1d(64, 64, 4, groups=64, bias=False, device="cuda")
    check = getattr(conv_step, "matches_" + stage)

    def fixed(x, *args, **kw):
        if x.shape[1] != 64:
            raise RuntimeError("fixed channel count")
        return x

    def oom(*args, **kw):
        raise torch.OutOfMemoryError("fixture")

    assert not check(fixed, conv)
    with pytest.raises(torch.OutOfMemoryError):
        check(oom, conv)


@torch.no_grad()
def test_prefill_probe_declines_position_sensitive_convolution():
    from lucid2.modifiers.shared_subspace_steering.conv_step import matches_prefill

    def segmented(x, w, *, position_ids):
        y = torch.nn.functional.conv1d(
            x, w[:, None], padding=w.shape[1] - 1, groups=w.shape[0]
        )[..., :x.size(-1)]
        # A position reset starts an independent segment without prior context.
        return torch.where(position_ids[:, None] == 0, x * w[None, :, -1:], y)

    conv = torch.nn.Conv1d(32, 32, 4, groups=32, bias=False, device="cuda")
    assert not matches_prefill(segmented, conv)


@torch.no_grad()
def test_chat_rms_variants(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import fast_decode

    class RoundFirst(torch.nn.Module):
        variance_epsilon = 1e-5

        def forward(self, hidden_states):
            x = hidden_states.float()
            y = x * torch.rsqrt(x.square().mean(-1, True) + self.variance_epsilon)
            return self.weight * y.to(hidden_states)

    class Centered(torch.nn.Module):
        eps = 1e-6

        def forward(self, x):
            y = x.float()
            y = y * torch.rsqrt(y.square().mean(-1, True) + self.eps)
            return (y * (1 + self.weight.float())).to(x)

    class Other(Centered):
        def forward(self, x):
            return x + self.weight

    monkeypatch.setenv("LUCID2_TRITON_DECODE", "1")
    layers = torch.nn.ModuleList([RoundFirst(), Centered(), Other()]).eval()
    x = torch.arange(3 * 2304, device="cuda").float().sin().view(1, 3, -1)
    for layer in layers:
        layer.weight = torch.nn.Parameter(x[0, 0].bfloat16())
    targets = fast_decode.backends(layers)
    assert [layer for (layer, _), _ in targets] == list(layers[:2])
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        inputs = x.to(dtype)
        expected = [layer(inputs) for layer in layers]
        with fast_decode.accelerated(targets):
            for layer, ref in zip(layers, expected, strict=True):
                torch.testing.assert_close(layer(inputs), ref)
    assert all("forward" not in vars(layer) for layer in layers)


@torch.no_grad()
def test_standalone_depthwise_cache_dispatch(monkeypatch):
    import sys
    from lucid2.modifiers.shared_subspace_steering import fast_decode

    mod = sys.modules[__name__]

    def update(hidden_states, conv_state, weight, bias=None, activation=None):
        window = torch.cat([conv_state, hidden_states], -1)
        conv_state.copy_(window[..., 1:])
        return torch.nn.functional.conv1d(window, weight[:, None], groups=len(weight))[
            ..., -1:
        ]

    class Layer(torch.nn.Module):
        def forward(self, x, cache):
            return mod.causal_conv1d_update(x, cache, self.conv.weight[:, 0])

    monkeypatch.setattr(mod, "causal_conv1d_update", update, raising=False)
    layer = Layer().eval()
    layer.conv = torch.nn.Conv1d(
        2048, 2048, 7, groups=2048, bias=False, device="cuda", dtype=torch.bfloat16
    )
    targets = fast_decode.backends(layer)
    assert len(targets) == 1
    x = torch.randn(1, 2048, 1, device="cuda", dtype=torch.bfloat16)
    cache = torch.randn_like(x.expand(-1, -1, 7)).contiguous()
    ref = cache.clone()
    with fast_decode.accelerated(targets):
        for _ in range(3):
            expected = update(x, ref, layer.conv.weight[:, 0])
            assert torch.equal(layer(x, cache), expected)
            assert torch.equal(cache, ref)
    assert mod.causal_conv1d_update is update
    assert targets[0][1]._convolution_checks


@torch.no_grad()
def test_consolidated_decode_operations(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import (
        fast_decode,
        hybrid_decoder as native,
    )

    model = native.Decoder.__new__(native.Decoder)
    torch.nn.Module.__init__(model)
    model.weight = torch.nn.Parameter(torch.ones(64, device="cuda"))
    model.eval()
    monkeypatch.setenv("LUCID2_TRITON_DECODE", "0")
    assert not fast_decode.backends(model)
    monkeypatch.setenv("LUCID2_TRITON_DECODE", "1")
    targets = fast_decode.backends(model)
    assert {"norm", "causal_conv1d_update", "selection_mask", "combine_routes"} <= {
        name for (_, name), _ in targets
    }
    x = torch.randn(2, 3072, device="cuda", dtype=torch.bfloat16)
    w = torch.randn_like(x[0])
    cache = torch.randn(2, 3072, 4, device="cuda", dtype=x.dtype)
    kernel = torch.randn_like(cache[0])
    ref = cache.clone()
    update = native.causal_conv1d_update
    norm = native.norm
    top = torch.tensor([[[1, 3, 5]], [[0, 2, 2]]], device="cuda")
    weights = torch.randn(16, 10, device="cuda")
    values = torch.randn(160, 768, device="cuda", dtype=x.dtype)
    expected = native.combine_routes(values, weights)
    with fast_decode.accelerated(targets):
        assert native.norm is not norm
        torch.testing.assert_close(native.norm(x, w, 1e-5), norm(x, w, 1e-5))
        assert torch.equal(
            native.selection_mask(top, 7),
            torch.zeros(2, 1, 7, device="cuda", dtype=torch.bool).scatter_(
                -1, top, True
            ),
        )
        torch.testing.assert_close(native.combine_routes(values, weights), expected)
        for _ in range(3):
            result = native.causal_conv1d_update(
                x[..., None], cache, kernel, None, "silu"
            )
            assert torch.equal(result, update(x[..., None], ref, kernel, None, "silu"))
            assert torch.equal(cache, ref)
    assert native.norm is norm and native.causal_conv1d_update is update


@torch.no_grad()
def test_ptq_functional_rms(monkeypatch):
    pytest.importorskip("bonsai_trainer")
    from lucid2.modifiers.shared_subspace_steering import ptq_decode, row_norm
    from bonsai_trainer.graph import rms

    x = torch.randn(2, 3, 128, device="cuda")
    w = torch.randn_like(x[0, 0])
    calls = []
    original = row_norm.normalize

    def track(*args):
        result = original(*args)
        calls.append(result is not None)
        return result

    monkeypatch.setattr(row_norm, "normalize", track)
    torch.testing.assert_close(ptq_decode.rms(x, w, 1e-5), rms(x, w, 1e-5))
    assert calls == [True]
    assert torch.equal(
        ptq_decode.rms(x.cpu(), w.cpu(), 1e-5), rms(x.cpu(), w.cpu(), 1e-5)
    )


@pytest.mark.parametrize("routes", [5, 8, 10, 16])
@torch.no_grad()
def test_route_order_matches_fp32_sum(routes):
    from lucid2.modifiers.shared_subspace_steering import bank_kernel, hybrid_decoder

    rng = torch.Generator("cuda").manual_seed(42)
    x = torch.randn(128 * routes, 768, device="cuda", generator=rng).bfloat16()
    w = torch.randn(128, routes, device="cuda", generator=rng)
    assert torch.equal(bank_kernel.combine(x, w), hybrid_decoder.combine_routes(x, w))


@torch.no_grad()
def test_channel_last_short_history():
    from lucid2.modifiers.shared_subspace_steering import conv_step

    rng = torch.Generator("cuda").manual_seed(824)
    for width in (2, 3, 4):
        w = torch.randn(258, width, device="cuda", generator=rng)
        history = torch.randn(3, width - 1, 258, device="cuda", generator=rng)
        original = history.clone()
        assert conv_step.history_step(history[:, :1], history, w[:, :1]) is None
        assert torch.equal(original, history)
        for _ in range(4):
            x = torch.randn(3, 1, 258, device="cuda", generator=rng)
            window = torch.cat((original, x), 1)
            expected = (window.unfold(1, width, 1) * w).sum(-1)
            original = window[:, 1:]
            assert torch.equal(conv_step.history_step(x, history, w), expected)
            assert torch.equal(original, history)


@torch.no_grad()
def test_flash_resource_limit_uses_native_delta():
    from triton.runtime.errors import OutOfResources
    from lucid2.modifiers.shared_subspace_steering import fast_decode, gated_delta

    calls = []

    def unavailable(*args, **kwargs):
        calls.append(True)
        raise OutOfResources(2, 1, "shared memory")

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected reference fallback")

    q, k, v = torch.randn(3, 1, 8, 2, 64, device="cuda", dtype=torch.float16)
    g = -torch.rand(1, 8, 2, device=q.device)
    args = q, k, v, g, g.sigmoid()
    opts = dict(use_qk_l2norm_in_kernel=True, output_final_state=True)
    run = fast_decode.dispatch_prefill(unexpected, gated_delta.prefill, unavailable)
    expected = gated_delta.prefill(*args, **opts)
    actual = run(*args, **opts)
    assert calls == [True]
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("index", range(6))
@torch.no_grad()
def test_delta_reads_logical_values_of_negative_views(index):
    from lucid2.modifiers.shared_subspace_steering import gated_delta, delta_kernel

    q, k, v = torch.randn(3, 1, 1, 2, 128, device="cuda", dtype=torch.bfloat16)
    g = torch.rand(1, 1, 2, device=q.device)
    state = torch.randn(1, 2, 128, 128, device=q.device)
    args = [q, k, v, g, g.sigmoid(), state]
    args[index] = torch._neg_view(args[index])
    materialized = [t.resolve_neg() for t in args]
    for decode in (gated_delta.decode, delta_kernel.decode):
        expected = decode(*materialized)
        actual = decode(*args)
        for result, ref in zip(actual, expected, strict=True):
            assert torch.equal(result, ref)


@torch.no_grad()
def test_negative_convolution_cache_falls_back_without_mutation():
    from lucid2.modifiers.shared_subspace_steering.conv_step import float_step, history_step

    x = torch.randn(1, 32, 1, device="cuda")
    w = torch.randn(32, 3, device=x.device)
    for step, inputs, shape in (
        (float_step, x, (1, 32, 3)), (history_step, x.transpose(1, 2), (1, 2, 32))
    ):
        state = torch._neg_view(torch.randn(*shape, device=x.device))
        old = state.clone()
        assert step(inputs, state, w) is None
        assert torch.equal(state, old)


@pytest.mark.parametrize("operation", [
    "group", "gated", "clip", "softcap", "combine", "mask", "selection", "routes", "stream",
])
@torch.no_grad()
def test_kernel_negative_views_match_materialized_inputs(operation):
    from types import SimpleNamespace as NS
    from lucid2.modifiers.shared_subspace_steering import (
        bank_kernel, capped_gate, gated_norm, group_norm, head_clip, packed_experts,
        sparse_mask, sparse_selection, stream_mix,
    )

    x = torch.randn(2, 256, device="cuda", dtype=torch.bfloat16)
    layer = NS(weight=torch.ones_like(x[0]), eps=1e-6, group_size=256, threshold=1.,
               variance_epsilon=1e-6, activation="sigmoid")
    cap = NS(softcap=2., _forward_hooks={})
    layer.gate_softcap = layer.up_softcap = cap
    ids = torch.tensor([[[0, 1, 2]]], device=x.device)
    mask = torch.arange(5, device=x.device)[None]
    scores = torch.ones(1, 1, 2, device=x.device)
    weights = torch.ones(1, 2, device=x.device)
    layer.hc_count, layer.hidden_size = 2, 256
    layer.hc_norm = layer.input_mix_weight_down = layer.input_mix_weight_up = lambda z: z
    layer.block_inject_weight = None
    cases = {
        "group": (x, lambda z: group_norm.group_rms(layer, z)),
        "gated": (x, lambda z: gated_norm.gated_norm(layer, x, z)),
        "clip": (x, lambda z: head_clip.clip(layer, z)),
        "softcap": (x, lambda z: capped_gate.capped_gate(layer, z, x)),
        "combine": (weights, lambda z: bank_kernel.combine(x, z)),
        "mask": (ids, lambda z: sparse_mask.selection_mask(z, 4)),
        "selection": (mask, lambda z: sparse_selection.select(scores, z, 4, 2)),
        "routes": (weights.bfloat16(), lambda z: packed_experts.combine(x, z, ids[0, :, :2], 2)),
        "stream": (x.view(1, 512), lambda z: stream_mix.mix_streams(layer, z)),
    }
    data, run = cases[operation]
    negative = torch._neg_view(-data)
    assert negative.is_neg()
    expected = run(data)
    assert expected is not None
    assert torch.equal(run(negative), expected)


@pytest.mark.parametrize("changed", ["selection", "mask", None])
@torch.no_grad()
def test_sparse_dispatch_probes_helper_semantics(monkeypatch, changed):
    import sys
    from types import SimpleNamespace
    from lucid2.modifiers.shared_subspace_steering import fast_decode

    hf = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

    class RenamedIndexer(torch.nn.Module):
        token_budget = 4
        compress_ratio = 2

        def forward(self, scores, counts):
            return module.select_compression_indices(scores, counts, 4, 2)

    def selection(scores, attention_mask, budget, group_size, include_tail=True, **kwargs):
        indices = hf.select_compression_indices(
            scores, attention_mask, budget, group_size, include_tail, **kwargs
        )
        return indices.flip(-1) if changed == "selection" else indices

    def mask(config, topk_indices, query_states, kv_length):
        result = hf.build_attention_mask_from_topk(config, topk_indices, query_states, kv_length)
        return ~result if changed == "mask" else result

    module = sys.modules[__name__]
    monkeypatch.setattr(module, "select_compression_indices", selection, raising=False)
    monkeypatch.setattr(module, "build_attention_mask_from_topk", mask, raising=False)
    layer = RenamedIndexer().eval()
    layer.anchor = torch.nn.Parameter(torch.zeros(1, device="cuda"))
    targets = fast_decode.backends(layer)
    cfg = SimpleNamespace(_attn_implementation="sdpa")
    scores = torch.tensor([[[2., 1.]]], device="cuda")
    counts = torch.arange(6, device="cuda")[None]
    indices = selection(scores, counts, 4, 2)
    expected = mask(cfg, indices, scores, 5)
    with fast_decode.accelerated(targets):
        assert torch.equal(layer(scores, counts), indices)
        assert torch.equal(module.build_attention_mask_from_topk(cfg, indices, scores, 5), expected)
    assert ((module, "select_compression_indices") in dict(targets)) == (changed != "selection")
    assert ((module, "build_attention_mask_from_topk") in dict(targets)) == (changed != "mask")
    assert module.select_compression_indices is selection
    assert module.build_attention_mask_from_topk is mask
