# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Grouped inference directly from sharded base-3 expert weights."""

import torch
import triton
import triton.language as tl

from .packed_decode import _groups


@triton.jit
def _project(
    data,
    scale,
    ratio,
    steps,
    signs,
    x,
    out,
    ids,
    order,
    bounds,
    base,
    end,
    N: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    routes: tl.constexpr,
    sparse: tl.constexpr,
):
    # Launch the smaller grid. Only the first sorted slot for an expert does work.
    slot = tl.program_id(1)
    if sparse:
        e = tl.load(ids + slot).to(tl.int32)
        if (e < base) | (e >= end):
            return
    else:
        e = base + slot
    lo = tl.load(bounds + e)
    hi = tl.load(bounds + e + 1)
    if sparse:  # noqa: SIM102 - constexpr branch in Triton
        if slot != lo:
            return
    if lo == hi:
        return
    row = tl.program_id(0)
    col = tl.arange(0, K)
    offset = ((e - base) * N + row) * K + 4 * tl.arange(0, K // 4)
    a, b, c, d, f = _groups(data, scale, ratio, steps, offset)
    v = tl.reshape(
        tl.join(tl.join(a * f, c * f), tl.join(b * f, d * f)), (K,)
    ) * tl.load(signs + col)
    # Independent normalized Hadamard blocks within the decoded row.
    for i in tl.static_range(0, tl.constexpr(B.bit_length() - 1)):
        pairs = tl.reshape(v, (K // (2 << i), 2, 1 << i))
        left, right = tl.split(tl.permute(pairs, (0, 2, 1)))
        v = tl.reshape(tl.permute(tl.join(left + right, left - right), (0, 2, 1)), (K,))
    w = (v * (B**-0.5)).to(tl.bfloat16).to(tl.float32)
    for i in range(lo, hi):
        r = tl.load(order + i)
        value = tl.load(x + (r // routes) * K + col).to(tl.float32)
        tl.store(out + r * N + row, tl.sum(value * w, 0))


@triton.jit
def _combine(
    values, weights, ids, slots, out, E: tl.constexpr, N: tl.constexpr, T: tl.constexpr
):
    token = tl.program_id(1)
    col = tl.program_id(0) * 256 + tl.arange(0, 256)
    total = tl.full((256,), 0.0, tl.float32)
    for j in tl.static_range(T):
        r = token * T + tl.load(slots + token * T + j)
        expert = tl.load(ids + r)
        valid = (expert >= 0) & (expert < E)
        v = tl.load(values + r * N + col, mask=valid, other=0.0).to(tl.float32)
        part = (v * tl.load(weights + r)).to(tl.bfloat16)
        total = (total + part.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    tl.store(out + token * N + col, total)


def _linear(w, x, ids, order, bounds, routes):
    _, n, k = w.shape
    out = x.new_zeros((ids.numel(), n))
    base = 0
    for end, data, scale, ratio in w.parts:
        sparse = ids.numel() < end - base
        _project[(n, min(ids.numel(), end - base))](
            data,
            scale,
            ratio,
            w.steps,
            w.sign,
            x,
            out,
            ids,
            order,
            bounds,
            base,
            end,
            n,
            k,
            w.rotation.size(0),
            routes,
            sparse,
            num_warps=max(1, k // 512),
        )
        base = end
    return out


def routed(m, x, index, weights):
    with torch.cuda.device(x.device):
        ids, order = index.flatten().sort(stable=True)
        bounds = torch.searchsorted(
            ids,
            torch.arange(m.num_experts + 1, device=x.device, dtype=ids.dtype),
            out_int32=True,
        )
        gate, up = _linear(
            m.gate_up_proj, x.resolve_neg().contiguous(), ids, order, bounds, index.size(1)
        ).chunk(2, -1)
        values = _linear(
            m.down_proj, (m.act_fn(gate) * up).contiguous(), ids, order, bounds, 1
        )
        return combine(values, weights, index, m.num_experts)


def combine(values, weights, ids, count):
    """The kernel addresses every routing tensor in row-major slot order."""
    width = values.size(1)
    out = values.new_empty((ids.size(0), width))
    ids = ids.resolve_neg().contiguous()
    _combine[(width // 256, ids.size(0))](
        values.resolve_neg(),
        weights.resolve_neg().contiguous(),
        ids,
        ids.argsort(dim=1, stable=True).contiguous(),
        out,
        count,
        width,
        ids.size(1),
    )
    return out
