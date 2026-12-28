# SPDX-License-Identifier: Apache-2.0
"""Packed ternary edit and generation kernels and bounded per-generation tile storage."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .projection import tensor_stamp

_MM_OUT_DTYPE = hasattr(torch.ops.aten.mm, "dtype")


@triton.jit
def _trits(src, row, count, group: tl.constexpr):
    # Two five-trit sections and a four-trit tail, followed by a binary16 scale.
    lanes: tl.constexpr = group // 8
    payload: tl.constexpr = 13 * lanes // 8
    col = tl.arange(0, group)
    block = src + row.to(tl.int64) * (payload + 2)
    lane = tl.where(
        col < 5 * lanes, col % lanes,
        tl.where(col < 15 * lanes // 2, lanes + col % (lanes // 2),
                 3 * lanes // 2 + col % (lanes // 8)),
    )
    plane = tl.where(
        col < 5 * lanes, col // lanes,
        tl.where(col < 15 * lanes // 2, (col - 5 * lanes) // (lanes // 2),
                 (col - 15 * lanes // 2) // (lanes // 8)),
    )
    factor = tl.where(
        plane == 0,
        1,
        tl.where(plane == 1, 3, tl.where(plane == 2, 9, tl.where(plane == 3, 27, 81))),
    )
    byte = tl.load(block[:, None] + lane[None, :], row[:, None] < count, 0).to(tl.int32)
    trit = (((byte * factor[None, :]) & 255) * 3 >> 8) - 1
    return trit


@triton.jit
def _values(src, row, count, group: tl.constexpr):
    payload: tl.constexpr = 13 * group // 64
    block = src + row.to(tl.int64) * (payload + 2)
    scale = tl.load((block + payload).to(tl.pointer_type(tl.float16)), row < count, 0.0)
    trit = _trits(src, row, count, group)
    values = trit.to(tl.float32) * scale[:, None].to(tl.float32)
    return values.to(tl.bfloat16)


@triton.jit
def _unpack(src, dst, count, groups: tl.constexpr, group: tl.constexpr, raw: tl.constexpr = False):
    row = tl.program_id(0) * groups + tl.arange(0, groups)
    col = tl.arange(0, group)
    if raw:
        values = _trits(src, row, count, group)
    else:
        values = _values(src, row, count, group)
    tl.store(
        dst + row[:, None].to(tl.int64) * group + col[None, :],
        values,
        row[:, None] < count,
    )


_GROUP = {28: 128, 54: 256}


def _packed(blocks):
    if (
        not blocks.is_cuda
        or blocks.dtype != torch.uint8
        or blocks.ndim != 3
        or blocks.shape[-1] not in _GROUP
        or not blocks.numel()
    ):
        raise ValueError("Expected nonempty PTQ1_0 or TQ1_0 GPU blocks")
    blocks = blocks.resolve_neg().contiguous()
    # Each block ends with a two-byte FP16 load.
    return blocks.clone() if blocks.data_ptr() % 2 else blocks


def unpack(blocks):
    blocks = _packed(blocks)
    rows, columns, size = blocks.shape
    group = _GROUP[size]
    out = torch.empty((rows, columns * group), device=blocks.device, dtype=torch.bfloat16)
    count = rows * columns
    with torch.cuda.device(blocks.device):
        _unpack[(triton.cdiv(count, 16),)](blocks, out, count, 16, group, num_warps=2)
    return out


def edit_unpack(blocks):
    """Keep raw trits and binary16 scales separate, even for zero-scale groups."""
    blocks = _packed(blocks)
    rows, columns, size = blocks.shape
    group = _GROUP[size]
    codes = torch.empty((rows, columns, group), device=blocks.device, dtype=torch.float32)
    count = rows * columns
    with torch.cuda.device(blocks.device):
        _unpack[(triton.cdiv(count, 16),)](blocks, codes, count, 16, group, True, num_warps=2)
    return codes, blocks.view(torch.float16)[..., -1].float().contiguous()


@triton.jit
def _pack_edit(codes, stock, same, dst, count, group: tl.constexpr, tile: tl.constexpr):
    # One thread per payload byte. The last section has four trits and a
    # trailing base-three zero. Unmodified groups retain their original bits.
    lanes: tl.constexpr = group // 8
    payload: tl.constexpr = 13 * lanes // 8
    idx = tl.program_id(0).to(tl.int64) * tile + tl.arange(0, tile)
    row = idx // payload
    lane = (idx % payload).to(tl.int32)
    tail = lane >= 3 * lanes // 2
    stride = tl.where(lane < lanes, lanes, tl.where(tail, lanes // 8, lanes // 2))
    start = tl.where(lane < lanes, lane,
                     tl.where(tail, 6 * lanes + lane, 4 * lanes + lane))
    value = tl.full((tile,), 0, tl.int32)
    for k in tl.static_range(5):
        valid = (row < count) & ((k < 4) | ~tail)
        digit = tl.load(codes + row * group + start + k * stride, valid, -1).to(tl.int32) + 1
        value = value * 3 + digit
    byte = (value * 256 + 242) // 243
    offset = idx + 2 * row
    keep = tl.load(same + row, row < count, False)
    original = tl.load(stock + offset, row < count, 0)
    tl.store(dst + offset, tl.where(keep, original, byte), row < count)


def edit_pack(stock, codes, scales, same):
    """Encode projected trits, preserving the exact scale bits."""
    stock = _packed(stock)
    shape = stock.shape[:2]
    group = _GROUP[stock.shape[-1]]
    if (codes.shape != (*shape, group) or scales.shape != shape or same.shape != shape
            or scales.dtype != torch.float16 or same.dtype != torch.bool
            or any(t.device != stock.device for t in (codes, scales, same))):
        raise ValueError("Incompatible ternary edit buffers")
    if not ((codes == -1) | (codes == 0) | (codes == 1)).all():
        raise ValueError("Invalid ternary codes")
    codes = codes.to(torch.int8).contiguous()
    dst = torch.empty_like(stock)
    count = scales.numel()
    with torch.cuda.device(stock.device):
        grid = (triton.cdiv(count * (stock.size(-1) - 2), 256),)
        _pack_edit[grid](codes, stock, same.contiguous(), dst, count, group, 256)
        dst.view(torch.int16)[..., -1].copy_(scales.contiguous().view(torch.int16))
    return dst


def _product_tile(batch, rows, processors):
    """Widen the output tile when full batch tiles still fill a device wave."""
    m = min(64, triton.next_power_of_2(max(16, batch)))
    full = (rows // 64) * triton.cdiv(batch, m)
    # A wider tile saves redundant input reads only if it avoids another wave.
    wide = triton.cdiv(rows, 64) * triton.cdiv(batch, m)
    return m, 64 if m == 64 and wide <= processors < full * 2 else 32


def linear(matrix, x, *, rotated=False, cache=None):
    # Read the current packed buffer every time. A new trial replaces it,
    # and rollback reattaches the original storage.
    blocks = getattr(matrix, "packed", None)
    if (
        blocks is None
        and getattr(matrix, "resident", False)
        and x.is_cuda
        and matrix.shadows is None
        and matrix.scales is None
    ):
        # A cold matrix must take the same numerical path as a resident one.
        blocks = matrix._packed_slice(0, matrix.rows, x.device)
    if (
        blocks is None
        or x.device.type != "cuda"
        or blocks.device != x.device
        or blocks.dtype != torch.uint8
        or not blocks.is_contiguous()
        or blocks.data_ptr() % 2
        or blocks.ndim != 3
        or blocks.size(0) != matrix.rows
        or blocks.size(2) not in _GROUP
        or matrix.width != blocks.size(1) * _GROUP[blocks.size(2)]
        or matrix.compute_dtype != torch.bfloat16
        or matrix.shadows is not None
        or matrix.scales is not None
    ):
        return matrix(x, rotated=rotated)
    blocks = blocks.resolve_neg()
    hidden = x if rotated else rotate(matrix, x)
    inputs = hidden.reshape(-1, matrix.width).to(torch.bfloat16)
    if (
        # This boundary is part of the decoder's numerical contract. Switching
        # reduction order can change sampled tokens even with identical weights.
        0 < len(inputs) <= 64
        and matrix.rows >= 2048
        and max(blocks.numel(), inputs.numel(), len(inputs) * matrix.rows) < 2**31
        and torch.cuda.get_device_capability(x.device)[0] >= 8
    ):
        return packed_mm(blocks, inputs).view(*x.shape[:-1], matrix.rows)
    result = torch.empty(
        (len(inputs), matrix.rows), device=x.device, dtype=torch.float32
    )
    with torch.autocast("cuda", enabled=False):
        for start, end in matrix.tiles():
            tile = blocks[start:end]
            w = cache.get(tile) if cache is not None else None
            if w is None:
                w = unpack(tile)
            if _MM_OUT_DTYPE:
                # Keep tensor-core inputs while rounding only the final product.
                product = torch.mm(inputs, w.T, out_dtype=torch.float32)
            else:
                # Old torch releases can reduce BF16 partial sums in BF16.
                product = inputs.float() @ w.float().T
            result[:, start:end] = product.bfloat16()
            del product
    return result.view(*x.shape[:-1], matrix.rows)


@triton.jit
def _silu(x):
    return tl.div_rn(x, 1.0 + libdevice.exp(-x))


@triton.jit
def _rotate(src, signs, dst, width: tl.constexpr, size: tl.constexpr, post: tl.constexpr, up):
    col = tl.program_id(0).to(tl.int64) * size + tl.arange(0, size)
    values = tl.load(src + col).to(tl.float32)
    if up is not None:
        values = _silu(values) * tl.load(up + col)
    sign = tl.load(signs + col % width)
    if not post:
        values *= sign
    # Preserve the trainer's FP32 butterfly order, including the final scale.
    for i in tl.static_range(0, tl.constexpr(size.bit_length() - 1)):
        pairs = tl.reshape(values, (size // (2 << i), 2, 1 << i))
        a, b = tl.split(tl.permute(pairs, (0, 2, 1)))
        values = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (size,))
    if post:
        values *= sign
    tl.store(dst + col, values * (size**-0.5))


def rotate(matrix, x, *, up=None):
    if up is not None and (
        torch.is_grad_enabled() or x.dtype != torch.float32 or up.dtype != x.dtype
        or up.device != x.device or not up.is_contiguous() or up.shape != x.shape
        or not hasattr(tl, "div_rn")
    ):
        return None
    size = getattr(matrix, "block_size", 0)
    width = x.shape[-1]
    if (
        x.device.type != "cuda"
        or not x.is_contiguous()
        or not x.numel()
        or not 32 <= size <= 1024
        or size & (size - 1)
        or width % size
        or matrix.signs.device != x.device
        or not matrix.signs.is_contiguous()
        or matrix.signs.numel() != width
        or matrix.signs.dtype != torch.float32
    ):
        return matrix.rotate(x) if up is None else None
    out = torch.empty_like(x, dtype=torch.float32)
    with torch.cuda.device(x.device):
        _rotate[(x.numel() // size,)](
            x.resolve_neg(), matrix.signs.resolve_neg(), out, width, size,
            getattr(matrix, "post_signs", False),
            None if up is None else up.resolve_neg(),
            num_warps=1,
            # Preserve the FP32 rounding between SiLU, multiplication and FWHT.
            enable_fp_fusion=up is None,
        )
    return out


@triton.jit
def _product(
    P, X, Y, rows, batch, width: tl.constexpr, group: tl.constexpr, M: tl.constexpr, N: tl.constexpr
):
    m = tl.program_id(1) * M + tl.arange(0, M)
    n = tl.program_id(0) * N + tl.arange(0, N)
    acc = tl.full((M, N), 0, tl.float32)
    for j in range(width // group):
        w = _values(P, n * (width // group) + j, rows * (width // group), group)
        x = tl.load(
            X + m[:, None] * width + j * group + tl.arange(0, group)[None, :],
            m[:, None] < batch,
            0.0,
        )
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(
        Y + m[:, None] * rows + n[None, :],
        acc.to(tl.bfloat16).to(tl.float32),
        (m[:, None] < batch) & (n[None, :] < rows),
    )


def packed_mm(blocks, inputs):
    blocks = _packed(blocks)
    batch, width = inputs.shape
    if (
        max(blocks.numel(), inputs.numel(), batch * blocks.size(0)) >= 2**31
        or inputs.device != blocks.device
        or inputs.dtype != torch.bfloat16
        or width != blocks.size(1) * _GROUP[blocks.size(2)]
        or not batch
    ):
        raise ValueError("Incompatible PTQ1_0 product inputs")
    rows = len(blocks)
    result = torch.empty((batch, rows), device=inputs.device, dtype=torch.float32)
    m, n = _product_tile(batch, rows, torch.cuda.get_device_properties(inputs.device).multi_processor_count)
    with torch.cuda.device(inputs.device):
        _product[(triton.cdiv(rows, n), triton.cdiv(batch, m))](
            blocks,
            inputs.resolve_neg().contiguous(),
            result,
            rows,
            batch,
            width,
            _GROUP[blocks.size(2)],
            m,
            n,
            num_warps=4,
        )
    return result


class TileCache:
    """Bound decoded storage to a single generation and track source mutations."""

    def __init__(self, limit):
        self.remaining = limit
        self.entries = {}

    def get(self, blocks):
        if blocks.ndim != 3 or blocks.size(2) not in _GROUP:
            raise ValueError("Expected PTQ1_0 or TQ1_0 blocks")
        size = blocks.size(0) * blocks.size(1) * _GROUP[blocks.size(2)] * 2
        if not self.entries and size > self.remaining:
            return None
        key = blocks.data_ptr()
        previous = self.entries.get(key)
        if previous is not None:
            source, stamp, weights = previous
            if stamp == tensor_stamp(blocks):
                return weights
            self.remaining += weights.numel() * 2
            del self.entries[key], previous, source, weights
        if size > self.remaining or blocks.is_inference():
            return None
        try:
            weights = unpack(blocks)
        except torch.OutOfMemoryError:
            self.entries.clear()
            self.remaining = 0
            return None
        self.entries[key] = blocks, tensor_stamp(blocks), weights
        self.remaining -= size
        return weights


@triton.jit
def _scan(
    S, Q, K, V, B, D, L, O, F, steps, H: tl.constexpr, W: tl.constexpr, R: tl.constexpr, DKEY: tl.constexpr, TILE: tl.constexpr
):
    bh = tl.program_id(0)
    row = tl.program_id(1) * R + tl.arange(0, R)
    col = tl.arange(0, TILE)
    offset = (bh * W + row[:, None]) * DKEY + col[None, :]
    valid = (row[:, None] < W) & (col[None, :] < DKEY)
    state = tl.load(S + offset, valid, 0.0)
    length = tl.load(L + bh // H)
    for j in range(steps):
        idx = (bh // H * steps + j) * H + bh % H
        k = tl.load(K + idx * DKEY + col, col < DKEY, 0.0)
        q = tl.load(Q + idx * DKEY + col, col < DKEY, 0.0)
        v = tl.load(V + idx * W + row, row < W, 0.0)
        a = state * tl.load(D + idx)
        delta = (v - tl.sum(a * k[None, :], 1)) * tl.load(B + idx)
        state = tl.where(j < length, a + delta[:, None] * k[None, :], state)
        tl.store(O + idx * W + row, tl.sum(state * q[None, :], 1), row < W)
    tl.store(F + offset, state, valid)


def scan(memory, q, k, v, beta, decay, lengths):
    batch, steps, heads, width = v.shape
    key = q.size(-1)
    if (
        max(memory.numel(), q.numel(), v.numel()) >= 2**31
        or not v.is_cuda
        or not v.numel()
        or not 0 < key <= 256
        or memory.shape != (batch, heads, width, key)
        or q.shape != (batch, steps, heads, key)
        or k.shape != q.shape
        or beta.shape != v.shape[:3]
        or decay.shape != beta.shape
        or lengths.shape != (batch,)
        or lengths.device != v.device
        or lengths.dtype not in (torch.int32, torch.int64)
        or any(
            a.device != v.device or a.dtype != torch.float32
            for a in (memory, q, k, v, beta, decay)
        )
    ):
        raise ValueError("Incompatible PTQ1_0 recurrent state")
    out = torch.empty(v.shape, device=v.device, dtype=v.dtype)
    final = torch.empty_like(memory, memory_format=torch.contiguous_format)
    with torch.cuda.device(v.device):
        _scan[(batch * heads, triton.cdiv(width, 8))](
            *(
                x.resolve_neg().contiguous()
                for x in (memory, q, k, v, beta, decay, lengths)
            ),
            out,
            final,
            steps,
            heads,
            width,
            8,
            key,
            triton.next_power_of_2(key),
            num_warps=2,
            enable_fp_fusion=False,
        )
    return out, final


@triton.jit
def _q2_decode(P, Y):
    # GGML Q2_K has sixteen scale/min nibbles, two 128-value sections
    # interleaved by bit plane, then two binary16 multipliers.
    block = tl.program_id(0).to(tl.int64)
    p = P + block * 84
    i = tl.arange(0, 256)
    scales = tl.load(p + i // 16).to(tl.int32)
    byte = tl.load(p + 16 + (i // 128) * 32 + i % 32).to(tl.int32)
    q = (byte >> (2 * ((i // 32) % 4))) & 3
    d = tl.load((p + 80).to(tl.pointer_type(tl.float16))).to(tl.float32)
    lo = tl.load((p + 82).to(tl.pointer_type(tl.float16))).to(tl.float32)
    tl.store(Y + block * 256 + i, d * (scales & 15) * q - lo * (scales >> 4))


def q2_lookup(blocks, ids):
    if (
        not blocks.is_cuda or blocks.dtype != torch.uint8 or blocks.ndim != 3
        or blocks.size(-1) != 84 or not blocks.numel() or not ids.numel()
        or ids.device != blocks.device or ids.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Invalid Q2_K embedding lookup")
    # Gather compressed rows with PyTorch's bounds checks before decoding.
    with torch.cuda.device(ids.device):
        packed = blocks[ids.reshape(-1)].contiguous()
        out = torch.empty((*ids.shape, blocks.size(1) * 256), device=ids.device, dtype=torch.float32)
        _q2_decode[(packed.numel() // 84,)](packed, out, num_warps=2, enable_fp_fusion=False)
    return out


@triton.jit
def _gated_response(X, G, W, Y, scale, eps, width: tl.constexpr, tile: tl.constexpr):
    col = tl.arange(0, tile)
    idx = tl.program_id(0) * width + col
    x = tl.load(X + idx, col < width, 0.0) * scale
    g = tl.load(G + idx, col < width, 0.0)
    w = tl.load(W + col, col < width, 0.0)
    y = x * tl.rsqrt(tl.sum(x * x, 0) / width + eps)
    tl.store(Y + idx, y * w * _silu(g), col < width)


def gated_response(x, gate, weight, scale, eps):
    if (
        torch.is_grad_enabled() or not x.is_cuda or not hasattr(tl, "div_rn")
        or not 0 < x.numel() < 2**31 or not 16 <= x.size(-1) <= 8192
        or gate.shape != x.shape or weight.shape != x.shape[-1:]
        or any(t.device != x.device or t.dtype != torch.float32 or not t.is_contiguous()
               or t.is_neg() for t in (x, gate, weight))
    ):
        return None
    width = x.size(-1)
    with torch.cuda.device(x.device):
        out = torch.empty_like(x)
        _gated_response[(x.numel() // width,)](
            x, gate, weight, out, scale, eps, width, triton.next_power_of_2(width),
            num_warps=1 if width <= 256 else 4,
        )
    return out


@triton.jit
def _exchange_extrema(C, G, UP, A, DOWN, B, width: tl.constexpr):
    row = tl.program_id(0)
    i = row.to(tl.int64) * width + tl.arange(0, width)
    code = tl.load(C + i)
    grad = tl.load(G + i)
    hi = tl.where(code >= 1, -float("inf"), grad)
    lo = tl.where(code <= -1, float("inf"), grad)
    # NaNs invalidate this pair in the reference even if a finite lane wins.
    invalid = tl.max(((hi != hi) | (lo != lo)).to(tl.int32), 0)
    # PyTorch selects the first equal extremum, including masked-out blocks.
    a = tl.argmax(hi, axis=0, tie_break_left=True)
    b = tl.argmin(lo, axis=0, tie_break_left=True)
    tl.store(A + row, a)
    tl.store(B + row, b)
    tl.store(UP + row, tl.where(invalid != 0, float("nan"), tl.max(hi, 0)))
    tl.store(DOWN + row, tl.min(lo, 0))


def exchange_extrema(codes, gradient):
    if gradient.shape != codes.shape:
        raise ValueError("Incompatible trit gradient")
    shape = codes.shape[:-1]
    with torch.cuda.device(codes.device):
        up = codes.new_empty(shape)
        down = torch.empty_like(up)
        a = codes.new_empty(shape, dtype=torch.long)
        b = torch.empty_like(a)
        _exchange_extrema[(up.numel(),)](
            codes, gradient, up, a, down, b, codes.size(-1), num_warps=1,
        )
    return up, a, down, b


@triton.jit
def _scale_terms(C, S, W, OFFSET, MASS, width: tl.constexpr):
    row = tl.program_id(0)
    idx = row.to(tl.int64) * width + tl.arange(0, width)
    code = tl.load(C + idx)
    scale = tl.load(S + row)
    base = tl.load(W + idx)
    tl.store(OFFSET + idx, code * scale - base)
    # For trits this is an exact integer count in FP32.
    tl.store(MASS + row, tl.sum(code * code, 0))


def scale_terms(codes, scales, base):
    if scales.shape != codes.shape[:-1] or base.shape != codes.shape:
        raise ValueError("Incompatible trit scales")
    with torch.cuda.device(codes.device):
        offset = torch.empty_like(codes)
        mass = torch.empty_like(scales)
        _scale_terms[(scales.numel(),)](
            codes, scales, base, offset, mass, codes.size(-1),
            num_warps=1, enable_fp_fusion=False,
        )
    return offset, mass
