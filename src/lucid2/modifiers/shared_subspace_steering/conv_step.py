# SPDX-License-Identifier: Apache-2.0
"""Depthwise causal convolution for prefill and cached decoding."""

import torch
import triton
import triton.language as tl


@triton.jit
def _step(
    X,
    State,
    W,
    Bias,
    Y,
    C,
    N,
    T: tl.constexpr,
    K: tl.constexpr,
    SILU: tl.constexpr,
    FUSED: tl.constexpr,
    ROUND_BIAS: tl.constexpr,
    SHORT_HISTORY: tl.constexpr = False,
):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    ch = i % C
    valid = i < N
    x = tl.load(X + i, valid, 0.0).to(tl.float32)
    if SHORT_HISTORY:
        # [batch, taps - 1, channels] stores only the live samples.
        state = State + (i // C) * (T - 1) * C + ch
    else:
        state = State + i * T
    acc = tl.full((256,), 0.0, tl.float32)
    for j in tl.static_range(1, T + 1):
        sample = x
        if j < T:
            offset = (j - 1) * C if SHORT_HISTORY else j
            sample = tl.load(state + offset, valid, 0.0).to(tl.float32)
        if SHORT_HISTORY:
            if j > 1:
                tl.store(state + (j - 2) * C, sample, valid)
        else:
            tl.store(state + j - 1, sample, valid)
        if j > T - K:
            acc += sample * tl.load(W + ch * K + (j - T + K - 1), valid, 0.0).to(
                tl.float32
            )
    if Bias is not None:
        # Grouped ROCm convolution rounds the convolution before adding bias.
        if ROUND_BIAS:
            acc = acc.to(X.dtype.element_ty).to(tl.float32)
        acc += tl.load(Bias + ch, valid, 0.0).to(tl.float32)
    if SILU and not FUSED:
        acc = acc.to(X.dtype.element_ty).to(tl.float32)
    if SILU:
        acc = acc * tl.sigmoid(acc)
    tl.store(Y + i, acc, valid)


def step(hidden_states, conv_state, weight, bias=None, activation=None):
    # ROCm FP16 convolution can differ even after matching a shape probe.
    if torch.version.hip and hidden_states.dtype == torch.float16:
        return None
    if hidden_states.dtype not in (torch.bfloat16, torch.float16):
        return None
    return _launch(hidden_states, conv_state, weight, bias, activation)


def fused_step(hidden_states, conv_state, weight, bias=None, activation=None):
    if activation not in ("silu", "swish") or hidden_states.dtype != torch.bfloat16:
        return None
    return _launch(hidden_states, conv_state, weight, bias, activation, fused=True)


step.fused_variant = fused_step


def _launch(hidden_states, conv_state, weight, bias, activation, fused=False):
    x, s, w = hidden_states, conv_state, weight
    if (
        torch.is_grad_enabled()
        or not x.is_cuda
        or x.ndim != 3
        or x.size(-1) != 1
        or not x.numel()
        or s.ndim != 3
        or s.shape[:2] != x.shape[:2]
        or w.ndim != 2
        or w.size(0) != x.size(1)
        or not 2 <= w.size(1) <= 8
        or s.size(2) != w.size(1)
        or activation not in (None, "silu", "swish")
        or (bias is not None and bias.shape != (w.size(0),))
        or any(
            t.device != x.device or t.dtype != x.dtype or t.is_neg() or not t.is_contiguous()
            for t in (x, s, w, bias)
            if t is not None
        )
    ):
        return None
    with torch.cuda.device(x.device):
        out = torch.empty_like(x)
        _step[(triton.cdiv(x.numel(), 256),)](
            x,
            s,
            w,
            bias,
            out,
            x.size(1),
            x.numel(),
            s.size(2),
            w.size(1),
            activation is not None,
            fused,
            bool(torch.version.hip),
        )
        return out


def history_step(x, history, weight):
    """FP32 multiply then sum, with a short channel-last cache."""
    if (
        torch.is_grad_enabled()
        or not x.is_cuda
        or x.ndim != 3
        or x.size(1) != 1
        or not 0 < x.numel() < 2**29
        or weight.ndim != 2
        or weight.size(0) != x.size(2)
        or not 2 <= weight.size(1) <= 4
        or history.shape != (x.size(0), weight.size(1) - 1, x.size(2))
        or any(
            t.device != x.device or t.dtype != torch.float32 or t.is_neg() or not t.is_contiguous()
            for t in (x, history, weight)
        )
    ):
        return None
    with torch.cuda.device(x.device):
        out = torch.empty_like(x)
        k = weight.size(1)
        _step[(triton.cdiv(x.numel(), 256),)](
            x,
            history,
            weight,
            None,
            out,
            x.size(2),
            x.numel(),
            k,
            k,
            False,
            False,
            False,
            SHORT_HISTORY=True,
            enable_fp_fusion=False,
        )
        return out


def float_step(hidden_states, conv_state, weight, bias=None, activation=None):
    if (
        hidden_states.dtype != torch.float32
        or activation is not None
        or bias is not None
    ):
        return None
    return _launch(hidden_states, conv_state, weight, bias, activation)


@torch.no_grad()
def matches_update(original, conv):
    """Compare both the output and the private cache before replacing a helper."""
    c, k = conv.in_channels, conv.kernel_size[0]
    if (
        conv.groups != c
        or conv.out_channels != c
        or conv.bias is not None
        or conv.stride != (1,)
        or conv.dilation != (1,)
        or not 2 <= k <= 8
        or not conv.weight.is_cuda
        or conv.weight.dtype != torch.float32
    ):
        return False
    with torch.cuda.device(conv.weight.device):
        w = torch.arange(32 * k, device=conv.weight.device).float().cos().view(32, k)
        s = w[None].sin()
        x = w[:, :1].contiguous()[None]
        ref = s.clone()
        try:
            expected = original(x, ref, w)
            actual = float_step(x, s, w)
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
            return torch.equal(ref, s)
        except torch.OutOfMemoryError:
            raise
        except (AssertionError, TypeError, ValueError, RuntimeError):
            return False


@triton.jit
def _prefill(X, W, Y, C: tl.constexpr, T, K: tl.constexpr):
    # Reuse each input across consecutive outputs in a tile.
    channel = tl.program_id(0) * 128 + tl.arange(0, 128)
    start = tl.program_id(1) * 8
    base = tl.program_id(2) * C * T + channel
    weights = ()
    window = ()
    for j in tl.static_range(K):
        weights += (tl.load(W + channel * K + j, channel < C, 0.0),)
    for j in tl.static_range(K - 1):
        t = start + j - (K - 1)
        window += (tl.load(X + base + t * C, (channel < C) & (t >= 0), 0.0),)
    for n in tl.static_range(8):
        t = start + n
        valid = (channel < C) & (t < T)
        window += (tl.load(X + base + t * C, valid, 0.0),)
        acc = tl.full((128,), 0.0, tl.float32)
        for j in tl.static_range(K):
            acc += window[n + j] * weights[j]
        tl.store(Y + base + t * C, acc, valid)


def float_prefill(
    hidden_states, weight, bias=None, activation=None, dilation=1, **kwargs
):
    x, w = hidden_states, weight
    if (
        torch.is_grad_enabled()
        or bias is not None
        or activation is not None
        or dilation != 1
        or kwargs.keys() - {"position_ids"}
        or not x.is_cuda
        or x.device != w.device
        or x.dtype != torch.float32
        or w.dtype != x.dtype
        or x.ndim != 3
        or w.ndim != 2
        or w.size(0) != x.size(1)
        or not 2 <= w.size(1) <= 8
        or x.is_neg() or w.is_neg()
        or not w.is_contiguous()
        or not 0 < x.numel() < 2**31
        or x.size(0) > 65535
        or x.size(2) > 8 * 65535
        or not x.transpose(1, 2).is_contiguous()
    ):
        return None
    b, c, t = x.shape
    with torch.cuda.device(x.device):
        out = torch.empty_like(x)
        _prefill[(triton.cdiv(c, 128), triton.cdiv(t, 8), b)](
            x, w, out, c, t, w.size(1)
        )
        return out


@torch.no_grad()
def matches_prefill(original, conv):
    c, k = conv.in_channels, conv.kernel_size[0]
    if (
        conv.groups != c
        or conv.out_channels != c
        or conv.bias is not None
        or conv.stride != (1,)
        or conv.dilation != (1,)
        or not 2 <= k <= 8
        or not conv.weight.is_cuda
        or conv.weight.dtype != torch.float32
    ):
        return False
    device = conv.weight.device
    w = torch.arange(32 * k, device=device).float().cos().view(32, k)
    x = (
        torch.arange(2 * 11 * 32, device=device)
        .float()
        .sin()
        .view(2, 11, 32)
        .transpose(1, 2)
    )
    try:
        # Test both a continuous sequence and a position reset. This kernel
        # cannot implement an independent convolution at segment boundaries.
        positions = torch.arange(11, device=device).expand(2, -1).clone()
        positions[1, 5:] -= 5
        expected = original(x, w, position_ids=positions)
        torch.testing.assert_close(float_prefill(x, w), expected, atol=1e-5, rtol=1e-5)
        return True
    except torch.OutOfMemoryError:
        raise
    except (AssertionError, TypeError, ValueError, RuntimeError):
        return False
