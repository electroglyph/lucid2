# SPDX-License-Identifier: Apache-2.0
"""Grouped gated delta updates with FP32 key-by-value state."""

import torch
import triton
import triton.language as tl


@triton.jit
def _advance(
    Q, K, V, G, B, Y, state, i, cols, D: tl.constexpr, F: tl.constexpr, R: tl.constexpr
):
    pos = (i // R) * D + tl.arange(0, D)
    q = tl.load(Q + pos).to(tl.float32)
    k = tl.load(K + pos).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q, 0) + 1.0e-6) * (D**-0.5)
    k = k * tl.rsqrt(tl.sum(k * k, 0) + 1.0e-6)
    value = tl.load(V + i * F + cols).to(tl.float32)
    state = state * tl.exp(tl.load(G + i).to(tl.float32))
    delta = (value - tl.sum(state * k[:, None], 0)) * tl.load(B + i).to(tl.float32)
    state = state + k[:, None] * delta[None, :]
    tl.store(Y + i * F + cols, tl.sum(state * q[:, None], 0))
    return state


@triton.jit
def _step(Q, K, V, G, B, S, Y, Next, D: tl.constexpr, F: tl.constexpr, R: tl.constexpr):
    i = tl.program_id(0)
    cols = tl.program_id(1) * 16 + tl.arange(0, 16)
    offset = (i * D + tl.arange(0, D)[:, None]) * F + cols[None, :]
    state = _advance(Q, K, V, G, B, Y, tl.load(S + offset), i, cols, D, F, R)
    tl.store(Next + offset, state)


def supported(q, k, v, g, b, s):
    if (
        torch.is_grad_enabled()
        or not isinstance(q, torch.Tensor)
        or not q.is_cuda
        or q.ndim != 4
        or k.shape != q.shape
        or v.ndim != 4
        or not q.numel()
        or q.shape[:2] != v.shape[:2]
        or b.shape != g.shape
        or g.shape != v.shape[:3]
        or q.dtype not in (torch.bfloat16, torch.float16)
        or k.dtype != q.dtype
        or v.dtype != q.dtype
        or any(
            t.device != q.device
            or t.dtype not in (torch.bfloat16, torch.float16, torch.float32)
            or t.numel() >= 2**31
            for t in (k, v, g, b)
        )
    ):
        return False
    batch, _, h, d = q.shape
    heads, f = v.shape[2:]
    return (
        d in (32, 64, 128)
        and heads > 0
        and heads % h == 0
        and f > 0
        and f % 16 == 0
        and batch * heads * d * f < 2**31
        and (
            s is None
            or (
                s.shape == (batch, heads, d, f)
                and s.device == q.device
                and s.dtype == torch.float32
                and s.is_contiguous()
            )
        )
    )


def decode(q, k, v, g, b, s):
    if s is None or not supported(q, k, v, g, b, s) or q.size(1) != 1:
        return None
    with torch.cuda.device(q.device):
        y = torch.empty_like(v, memory_format=torch.contiguous_format)
        new = torch.empty_like(s)
        _step[(v.size(0) * v.size(2), v.size(3) // 16)](
            *(t.resolve_neg().contiguous() for t in (q, k, v, g, b)),
            s.resolve_neg(),
            y,
            new,
            q.size(3),
            v.size(3),
            v.size(2) // q.size(2),
        )
        return y, new


@triton.jit
def _prefill(
    Q,
    K,
    V,
    G,
    B,
    S,
    Y,
    Next,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    F: tl.constexpr,
    R: tl.constexpr,
    CHUNK: tl.constexpr,
):
    # One program owns independent value columns across all token chunks.
    bh = tl.program_id(0)
    cols = tl.program_id(1) * 16 + tl.arange(0, 16)
    offset = (bh * D + tl.arange(0, D)[:, None]) * F + cols[None, :]
    state = tl.full((D, 16), 0.0, tl.float32)
    if S is not None:
        state = tl.load(S + offset)
    for start in range(0, T, CHUNK):
        for t in range(start, tl.minimum(start + CHUNK, T)):
            i = (bh // H * T + t) * H + bh % H
            state = _advance(Q, K, V, G, B, Y, state, i, cols, D, F, R)
    if Next is not None:
        tl.store(Next + offset, state)


def prefill(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    **kwargs,
):
    if (
        not use_qk_l2norm_in_kernel
        or chunk_size != 64
        or any(v is not None and k != "output_router_logits" for k, v in kwargs.items())
        or not supported(query, key, value, g, beta, initial_state)
    ):
        return None
    batch, t, h, f = value.shape
    d = query.size(-1)
    with torch.cuda.device(query.device):
        y = torch.empty_like(value, memory_format=torch.contiguous_format)
        new = (
            g.new_empty((batch, h, d, f), dtype=torch.float32)
            if output_final_state
            else None
        )
        _prefill[(batch * h, f // 16)](
            *(x.resolve_neg().contiguous() for x in (query, key, value, g, beta)),
            None if initial_state is None else initial_state.resolve_neg(),
            y,
            new,
            t,
            h,
            d,
            f,
            h // query.size(2),
            chunk_size,
        )
        return y, new
