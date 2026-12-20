# SPDX-License-Identifier: Apache-2.0
"""One depthwise causal convolution step, including a private cache update."""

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
    ROUND_BIAS: tl.constexpr,
):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    ch = i % C
    valid = i < N
    x = tl.load(X + i, valid, 0.0).to(tl.float32)
    state = State + i * T
    acc = tl.full((256,), 0.0, tl.float32)
    for j in tl.static_range(1, T + 1):
        sample = x
        if j < T:
            sample = tl.load(state + j, valid, 0.0).to(tl.float32)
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
    if SILU:
        acc = acc.to(X.dtype.element_ty).to(tl.float32)
        acc = acc * tl.sigmoid(acc)
    tl.store(Y + i, acc, valid)


def step(hidden_states, conv_state, weight, bias=None, activation=None):
    x, s, w = hidden_states, conv_state, weight
    if (
        torch.is_grad_enabled()
        or not x.is_cuda
        or x.ndim != 3
        or x.size(-1) != 1
        or not x.numel()
        or x.dtype not in (torch.bfloat16, torch.float16)
        or s.ndim != 3
        or s.shape[:2] != x.shape[:2]
        or w.ndim != 2
        or w.size(0) != x.size(1)
        or not 2 <= w.size(1) <= 8
        or s.size(2) != w.size(1)
        or activation not in (None, "silu", "swish")
        or (bias is not None and bias.shape != (w.size(0),))
        or any(
            t.device != x.device or t.dtype != x.dtype or not t.is_contiguous()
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
            bool(torch.version.hip),
        )
        return out
