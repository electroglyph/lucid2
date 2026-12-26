# SPDX-License-Identifier: Apache-2.0
"""Synthetic decoder arithmetic and dispatch. No checkpoint download required."""

from functools import wraps
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from lucid2.modifiers.shared_subspace_steering import decoder_fusion, fast_decode


def decorated(fn):
    @wraps(fn)
    def call(*a, **kw):
        return fn(*a, **kw) + 1

    return call


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = torch.nn.Identity()
        self.up_proj = torch.nn.Identity()
        self.act_fn = torch.nn.SiLU()
        self.mult = 0.19611613513818404
        self.cap = 20.0

    @decorated
    def forward(self, x):
        z = self.act_fn(self.gate_proj(x)) * self.up_proj(x)
        z = z * torch.sigmoid(self.gate_proj(x))
        z = z * self.mult
        z = z / self.cap
        z = torch.tanh(z)
        z = z * self.cap
        return z


def test_dispatch_and_restoration(monkeypatch):
    from lucid2.modifiers import shared_subspace_steering as backend

    calls = []

    def gate(x, y, activation=None):
        calls.append("silu" if activation else "sigmoid")
        return (activation(x) if activation else torch.sigmoid(x)) * y

    def softcap(x, mult, cap):
        calls.append("cap")
        return torch.tanh(x * mult / cap) * cap

    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(
        backend,
        "decoder_ops",
        SimpleNamespace(gate=gate, softcap=softcap),
        raising=False,
    )
    model = Block().eval()
    targets = {}
    decoder_fusion.install(model, targets, torch.device("cpu"))
    assert len(targets) == 1
    x = torch.arange(16).float()
    expected = model(x)
    with (
        torch.no_grad(),
        pytest.raises(ValueError, match="restore"),
        fast_decode.accelerated(tuple(targets.items())),
    ):
        assert torch.equal(model(x), expected)
        raise ValueError("restore")
    assert calls == ["silu", "sigmoid", "cap"]
    assert "forward" not in vars(model)
    model.act_fn = torch.nn.ReLU()
    targets.clear()
    decoder_fusion.install(model, targets, torch.device("cpu"))
    assert "swiglu" not in next(iter(targets.values())).__name__


def test_unavailable_kernels_and_mismatched_source(monkeypatch):
    import sys

    from lucid2.modifiers import shared_subspace_steering as backend

    model = Block().eval()
    targets = {}
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.delattr(backend, "decoder_ops", raising=False)
    monkeypatch.setitem(sys.modules, backend.__name__ + ".decoder_ops", None)
    decoder_fusion.install(model, targets, torch.device("cpu"))
    assert not targets
    monkeypatch.setattr(backend, "decoder_ops", SimpleNamespace(), raising=False)
    monkeypatch.setattr(
        decoder_fusion.inspect,
        "getsource",
        lambda fn: "def forward(self, x): return torch.tanh(x)",
    )
    decoder_fusion.install(model, targets, torch.device("cpu"))
    assert not targets


@pytest.fixture
def ops():
    if not torch.cuda.is_available():
        pytest.skip("GPU required")
    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering import decoder_ops

    return decoder_ops


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.no_grad()
def test_gates_and_cap(ops, dtype):
    x = torch.linspace(-128, 128, 4099, device="cuda").to(dtype)
    y = x.cos()
    silu = torch.nn.SiLU().eval()
    torch.testing.assert_close(ops.gate(x, y, silu), silu(x) * y)
    torch.testing.assert_close(ops.gate(x, y), x.sigmoid() * y)
    torch.testing.assert_close(
        ops.softcap(x, 0.196, 20.0), torch.tanh(x * 0.196 / 20.0) * 20.0
    )
    assert torch.equal(ops.gate(x[::2], y[::2]), x[::2].sigmoid() * y[::2])
    with silu.register_forward_hook(lambda m, args, out: out + 1):
        assert torch.equal(ops.gate(x, y, silu), silu(x) * y)


class Norm(torch.nn.Module):
    variance_epsilon = 1e-5

    def forward(self, hidden_states):
        x = hidden_states.float()
        return (x * torch.rsqrt(x.square().mean(-1, True) + self.variance_epsilon)).to(
            hidden_states
        )


def rotary(q, k, c, s):
    def run(x):
        a, b = x.chunk(2, -1)
        return x * c[:, None] + torch.cat((-b, a), -1) * s[:, None]

    return run(q), run(k)


@pytest.mark.parametrize("tokens,table", [(1, 1), (7, 2), (7, 0)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.no_grad()
def test_qk(ops, tokens, table, dtype):
    torch.manual_seed(2026)
    norm = Norm().eval()

    def tensor(*shape):
        return torch.randn(*shape, 128, device="cuda", dtype=dtype)

    q = tensor(2, tokens, 8).transpose(1, 2)
    k = tensor(2, tokens, 2).transpose(1, 2)
    pos = (tensor(table, tokens), tensor(table, tokens)) if table else None

    def check():
        a, b = norm(q) * 3.87, norm(k)
        expected = rotary(a, b, *pos) if pos else (a, b)
        actual = ops.qk(norm, q, k, 3.87, pos, rotary)
        torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.012)

    check()
    with norm.register_forward_hook(lambda m, args, out: out + 2):
        check()


@torch.no_grad()
def test_decoder_layer(ops):
    m = pytest.importorskip("transformers.models.muse_glimmer.modeling_muse_glimmer")
    cfg = m.MuseGlimmerTextConfig(
        hidden_size=256,
        intermediate_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        head_dim=64,
        layer_types=["sliding_attention", "full_attention"],
        layer_rope_theta=[500000.0, 0.0],
    )
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(4)
    block = m.MuseGlimmerTextDecoderLayer(cfg, 0).cuda().bfloat16().eval()
    targets = fast_decode.backends(block)
    names = {fn.__name__ for _, fn in targets}
    assert {"qk_rope_sigmoid_gate", "residual_rms", "swiglu"} <= names
    x = torch.randn(2, 3, 256, device="cuda", dtype=torch.bfloat16)
    angle = torch.randn(2, 3, 64, device="cuda", dtype=x.dtype)
    for pos in (None, (angle.cos(), angle.sin())):
        expected = block(x, position_embeddings=pos)
        with fast_decode.accelerated(targets):
            actual = block(x, position_embeddings=pos)
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)

    class Cache:
        def __init__(self):
            self.states = []

        def update(self, k, v, layer_idx, **kwargs):
            assert layer_idx == 0
            self.states.append((k, v))
            return tuple(torch.cat(group, dim=2) for group in zip(*self.states))

    def steps():
        cache = Cache()
        outputs = []
        for part in (slice(0, 2), slice(2, 3)):
            a = angle[:, part].contiguous()
            outputs.append(
                block(
                    x[:, part].contiguous(),
                    position_embeddings=(a.cos(), a.sin()),
                    cache=cache,
                )
            )
        assert len(cache.states) == 2
        return outputs, cache.states

    expected = steps()
    with fast_decode.accelerated(targets):
        actual = steps()
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@torch.no_grad()
def test_bf16_rotary_rounding_and_negative_views():
    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering import decoder_ops, row_norm

    # Isolate product rounding from the normalization reduction.
    torch.manual_seed(2026)
    norm = Norm().eval()
    q = torch.randn(2, 32, 1, 128, device="cuda", dtype=torch.bfloat16)
    k = q[:, :2].contiguous()
    angle = torch.randn(2, 1, 128, device="cuda").bfloat16()
    pos = angle.cos(), angle.sin()
    a, b = decoder_ops.qk(norm, q, k, 3.87, None, rotary)
    result = decoder_ops.qk(norm, q, k, 3.87, pos, rotary)
    torch.testing.assert_close(result, rotary(a, b, *pos), atol=0, rtol=0)

    neg = torch._neg_view(q)
    assert torch.equal(decoder_ops.gate(neg, q), neg.sigmoid() * q)
    assert torch.equal(decoder_ops.gate(q, neg), q.sigmoid() * neg)
    assert row_norm.rms(norm, neg) is None
