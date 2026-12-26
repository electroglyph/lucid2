# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Grouped linear projection from native MXFP4 expert buffers."""

import torch
import triton
import triton.language as tl


@triton.jit
def _linear(
    X,
    W,
    S,
    Y,
    ORDER,
    ENDS,
    TILES,
    EXPERT,
    BLOCK_K: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    DUP: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
    E: tl.constexpr,
):
    tile = tl.program_id(1)
    if tile >= tl.load(TILES + E):
        return
    e = tl.load(EXPERT + tile).to(tl.int64)
    start = tl.load(ENDS + e)
    stop = tl.load(ENDS + e + 1)
    first = tl.load(TILES + e)
    rows = start + (tile - first) * M + tl.arange(0, M)
    dest = tl.load(ORDER + rows, rows < stop, 0)
    cols = tl.program_id(0) * B + tl.arange(0, B)
    wrow = e * N + cols
    acc = tl.full((M, B), 0.0, tl.float32)
    for step in range(K // BLOCK_K):
        k = step * BLOCK_K + tl.arange(0, BLOCK_K)
        x = tl.load(
            X + (dest // DUP)[:, None] * K + k[None, :], rows[:, None] < stop, 0.0
        )
        # Load each byte once, preserving low-nibble-first E2M1 order.
        byte = step * (BLOCK_K // 2) + tl.arange(0, BLOCK_K // 2)
        raw = tl.load(W + wrow[:, None] * (K // 2) + byte[None, :]).to(tl.uint8)
        nibble = tl.reshape(tl.join(raw & 15, raw >> 4), (B, BLOCK_K))
        # Normal magnitudes have a two-bit exponent (bias 1) and one
        # mantissa bit. Move both into FP32 and rebias the exponent to 127.
        mag = nibble & 7
        bits = (mag.to(tl.int32) + ((127 - 1) << 1)) << 22
        code = tl.where(
            mag < 2, mag.to(tl.float32) * 0.5, bits.to(tl.float32, bitcast=True)
        )
        code = tl.where(nibble >= 8, -code, code)
        group = step * (BLOCK_K // 32) + tl.arange(0, BLOCK_K // 32)
        exp = tl.load(S + wrow[:, None] * (K // 32) + group[None, :])
        scale = tl.exp2(exp.to(tl.float32) - 127.0)
        groups = tl.reshape(code, (B, BLOCK_K // 32, 32))
        w = tl.reshape(groups * scale[:, :, None], (B, BLOCK_K)).to(tl.bfloat16)
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(Y + dest[:, None] * N + cols[None, :], acc, rows[:, None] < stop)


def routing(ids, experts):
    ids, order = ids.flatten().sort()
    ends = torch.searchsorted(ids, torch.arange(experts + 1, device=ids.device))
    m = 16
    tiles = torch.nn.functional.pad(((ends.diff() + m - 1) // m).cumsum(0), (1, 0))
    count = min(ids.numel(), experts + ids.numel() // m)
    owners = torch.searchsorted(
        tiles[1:], torch.arange(count, device=ids.device), right=True
    )
    return order, ends, tiles, owners, m


def project(x, weight, scales, route, repeat):
    order, ends, tiles, owners, m = route
    n, k = weight.size(1), x.size(-1)
    if n % 64 or k % 64 or x.dtype != torch.bfloat16:
        raise ValueError("Unsupported grouped MXFP4 projection")
    output = x.new_empty(len(order), n)
    _linear[(n // 64, len(owners))](
        x.resolve_neg().contiguous(),
        weight,
        scales,
        output,
        order,
        ends,
        tiles,
        owners,
        128 if k % 128 == 0 else 64,
        n,
        k,
        repeat,
        m,
        64,
        len(tiles) - 1,
        num_warps=4,
    )
    return output
