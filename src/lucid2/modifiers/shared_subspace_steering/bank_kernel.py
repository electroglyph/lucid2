# SPDX-License-Identifier: Apache-2.0
"""Grouped projections and input gradients on frozen NVFP4 and MXFP8 banks."""

import torch
import triton
import triton.language as tl


@triton.jit
def _project(
    X,
    W,
    S,
    A,
    Lut,
    Y,
    Order,
    Ends,
    Tiles,
    Owners,
    E: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    Interleaved: tl.constexpr,
    Transpose: tl.constexpr,
):
    tile = tl.program_id(1)
    if tile >= tl.load(Tiles + E):
        return
    e = tl.load(Owners + tile).to(tl.int64)
    slots = tl.load(Ends + e) + (tile - tl.load(Tiles + e)) * 16 + tl.arange(0, 16)
    active = slots < tl.load(Ends + e + 1)
    routes = tl.load(Order + slots, active, 0)
    cols = tl.program_id(0) * 64 + tl.arange(0, 64)
    acc = tl.full((16, 64), 0.0, tl.float32)
    for step in range(K // 64):
        k = step * 64 + tl.arange(0, 64)
        x = tl.load(X + routes[:, None] * K + k[None, :], active[:, None], 0.0)
        if Transpose:
            row = k[None, :]
            column = cols[:, None]
        else:
            row = cols[:, None]
            column = k[None, :]
        if Interleaved:
            half = tl.constexpr((K if Transpose else N) // 2)
            row = row % half * 2 + row // half
        offset = e * N * K + row * (N if Transpose else K) + column
        if A is not None:
            raw = tl.load(W + offset // 2)
            digit = (raw >> ((column % 2) * 4)) & 15
            mag = digit & 7
            bits = (mag.to(tl.int32) + 252) << 22
            code = tl.where(
                mag < 2, mag.to(tl.float32) * 0.5, bits.to(tl.float32, bitcast=True)
            )
            code = tl.where(digit >= 8, -code, code)
            scale = tl.load(Lut + tl.load(S + offset // 16).to(tl.int32))
            w = code * scale * tl.load(A + e)
        else:
            code = tl.load(Lut + tl.load(W + offset).to(tl.int32))
            w = code * tl.exp2(tl.load(S + offset // 32).to(tl.float32) - 127.0)
        acc = tl.dot(x, tl.trans(w.to(tl.bfloat16)), acc)
    tl.store(Y + routes[:, None] * N + cols[None, :], acc, active[:, None])


def project(x, bank, route, transpose):
    order, ends, tiles, owners, m = route
    e, n, k = bank.shape
    if transpose:
        n, k = k, n
    if x.shape != (len(order), k) or x.dtype != torch.bfloat16 or m != 16:
        raise ValueError("Invalid grouped projection")
    with torch.cuda.device(x.device):
        y = x.new_zeros((len(order), n))
        _project[(n // 64, len(owners))](
            x.contiguous(),
            bank.codes,
            bank.scale,
            bank.factor,
            bank.lut,
            y,
            order,
            ends,
            tiles,
            owners,
            e,
            n,
            k,
            bank.interleaved,
            transpose,
        )
        return y
