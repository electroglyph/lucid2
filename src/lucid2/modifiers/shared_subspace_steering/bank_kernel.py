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
            if Transpose:
                raw = tl.load(W + offset // 2)
                digit = (raw >> ((column % 2) * 4)) & 15
            else:
                base = (e * N + row) * K + step * 64
                # Join the low and high nibbles in their original feature order.
                raw = tl.load(W + base // 2 + tl.arange(0, 32)[None, :])
                digit = tl.reshape(tl.join(raw & 15, raw >> 4), (64, 64))
            mag = digit & 7
            bits = (mag.to(tl.int32) + 252) << 22
            code = tl.where(
                mag < 2, mag.to(tl.float32) * 0.5, bits.to(tl.float32, bitcast=True)
            )
            code = tl.where(digit >= 8, -code, code)
            if Transpose:
                scale = tl.load(Lut + tl.load(S + offset // 16).to(tl.int32))
                scaled = code * scale
            else:
                indices = tl.load(S + base // 16 + tl.arange(0, 4)[None, :])
                scale = tl.load(Lut + indices.to(tl.int32))
                scaled = tl.reshape(
                    tl.reshape(code, (64, 4, 16)) * scale[:, :, None], (64, 64)
                )
            w = scaled * tl.load(A + e)
        else:
            if Transpose:
                code = tl.load(Lut + tl.load(W + offset).to(tl.int32))
                w = code * tl.exp2(tl.load(S + offset // 32).to(tl.float32) - 127.0)
            else:
                base = (e * N + row) * K + step * 64
                # Align E4M3 with FP16 and correct the exponent bias by 2**8.
                # This preserves subnormals and needs no hardware FP8 support.
                raw = tl.load(W + offset).to(tl.uint16)
                mag = raw & 127
                bits = ((raw & 128) << 8) | (mag << 7)
                code = (
                    bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                    * 256.0
                )
                code = tl.where(mag == 127, float("nan"), code)
                exp = tl.load(S + base // 32 + tl.arange(0, 2)[None, :])
                scale = tl.exp2(exp.to(tl.float32) - 127.0)
                w = tl.reshape(
                    tl.reshape(code, (64, 2, 32)) * scale[:, :, None], (64, 64)
                )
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
            x.resolve_neg().contiguous(),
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


@triton.jit
def _combine(X, W, Order, Y, D, K: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * 256 + tl.arange(0, 256)
    total = tl.full((256,), 0.0, tl.float32)
    # PyTorch sums contiguous [tokens, routes, width] over the middle
    # axis with four independent accumulators. Sorted banks use one.
    LANES: tl.constexpr = 4 if Order is None else 1
    for lane in tl.static_range(LANES):
        subtotal = tl.full((256,), 0.0, tl.float32)
        for j in tl.static_range(lane, K, LANES):
            if Order is None:
                i = row * K + j
            else:
                i = row * K + tl.load(Order + row * K + j).to(tl.int32)
            value = tl.load(X + i * D + col, col < D, 0.0).to(tl.float32)
            subtotal += value * tl.load(W + i)
        total += subtotal
    tl.store(Y + row * D + col, total, col < D)


def combine(values, weights, ids=None):
    """Use route order by default, or stable expert order when IDs are supplied."""
    if (
        torch.is_grad_enabled()
        or not values.is_cuda
        or values.ndim != 2
        or weights.ndim != 2
        or (ids is not None and weights.shape != ids.shape)
        or not 1 <= weights.size(1) <= 16
        or weights.numel() != len(values)
        or not 0 < values.numel() < 2**31
        or len(weights) >= 2**31
        or values.dtype != torch.bfloat16
        or weights.dtype != torch.float32
        or (ids is not None and ids.dtype not in (torch.int32, torch.int64))
        or (ids is not None and ids.device != values.device)
        or weights.device != values.device
        or not values.is_contiguous()
        or not weights.is_contiguous()
    ):
        return None
    with torch.cuda.device(values.device):
        order = None if ids is None else ids.argsort(dim=1, stable=True).contiguous()
        out = values.new_empty((len(weights), values.size(1)))
        _combine[(len(weights), triton.cdiv(values.size(1), 256))](
            values.resolve_neg(),
            weights.resolve_neg(),
            order,
            out,
            values.size(1),
            weights.size(1),
            enable_fp_fusion=False,
        )
        return out
