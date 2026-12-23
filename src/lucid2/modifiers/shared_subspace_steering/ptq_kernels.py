# SPDX-License-Identifier: Apache-2.0
"""Packed PTQ1_0 generation kernels and bounded per-generation tile storage."""

import torch
import triton
import triton.language as tl

_MM_OUT_DTYPE = hasattr(torch.ops.aten.mm, "dtype")


@triton.jit
def _values(src, row, count):
    # Each row is a complete 28-byte block. Load its binary16 scale once,
    # broadcasting it across all 128 columns rather than gathering two bytes
    # for every output element.
    col = tl.arange(0, 128)
    block = src + row.to(tl.int64) * 28
    scale = tl.load((block + 26).to(tl.pointer_type(tl.float16)), row < count, 0.0)
    # The three sections store 5x16, 5x8 and 4x2 parallel ternary digits.
    lane = tl.where(col < 80, col % 16, tl.where(col < 120, 16 + col % 8, 24 + col % 2))
    plane = tl.where(
        col < 80, col // 16, tl.where(col < 120, (col - 80) // 8, (col - 120) // 2)
    )
    factor = tl.where(
        plane == 0,
        1,
        tl.where(plane == 1, 3, tl.where(plane == 2, 9, tl.where(plane == 3, 27, 81))),
    )
    byte = tl.load(block[:, None] + lane[None, :], row[:, None] < count, 0).to(tl.int32)
    trit = (((byte * factor[None, :]) & 255) * 3 >> 8) - 1
    values = trit.to(tl.float32) * scale[:, None].to(tl.float32)
    return values.to(tl.bfloat16)


@triton.jit
def _unpack(src, dst, count, groups: tl.constexpr):
    row = tl.program_id(0) * groups + tl.arange(0, groups)
    col = tl.arange(0, 128)
    values = _values(src, row, count)
    tl.store(
        dst + row[:, None].to(tl.int64) * 128 + col[None, :],
        values,
        row[:, None] < count,
    )


def _packed(blocks):
    if (
        not blocks.is_cuda
        or blocks.dtype != torch.uint8
        or blocks.ndim != 3
        or blocks.shape[-1] != 28
        or not blocks.numel()
    ):
        raise ValueError("Expected nonempty PTQ1_0 GPU blocks")
    blocks = blocks.resolve_neg().contiguous()
    # Each block ends with a two-byte FP16 load.
    return blocks.clone() if blocks.data_ptr() % 2 else blocks


def unpack(blocks):
    blocks = _packed(blocks)
    rows, columns, _ = blocks.shape
    out = torch.empty((rows, columns * 128), device=blocks.device, dtype=torch.bfloat16)
    count = rows * columns
    with torch.cuda.device(blocks.device):
        _unpack[(triton.cdiv(count, 16),)](blocks, out, count, 16, num_warps=2)
    return out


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
        or matrix.width % 128
        or blocks.shape != (matrix.rows, matrix.width // 128, 28)
        or matrix.compute_dtype != torch.bfloat16
        or matrix.shadows is not None
        or matrix.scales is not None
    ):
        return matrix(x, rotated=rotated)
    blocks = blocks.resolve_neg()
    hidden = x if rotated else rotate(matrix, x)
    inputs = hidden.reshape(-1, matrix.width).to(torch.bfloat16)
    if (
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
def _rotate(src, signs, dst, width: tl.constexpr, size: tl.constexpr):
    col = tl.program_id(0).to(tl.int64) * size + tl.arange(0, size)
    values = tl.load(src + col).to(tl.float32) * tl.load(signs + col % width)
    # Preserve the trainer's FP32 butterfly order, including the final scale.
    for i in tl.static_range(0, tl.constexpr(size.bit_length() - 1)):
        pairs = tl.reshape(values, (size // (2 << i), 2, 1 << i))
        a, b = tl.split(tl.permute(pairs, (0, 2, 1)))
        values = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (size,))
    tl.store(dst + col, values * (size**-0.5))


def rotate(matrix, x):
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
        return matrix.rotate(x)
    out = torch.empty_like(x, dtype=torch.float32)
    with torch.cuda.device(x.device):
        _rotate[(x.numel() // size,)](
            x.resolve_neg(), matrix.signs.resolve_neg(), out, width, size, num_warps=1
        )
    return out


@triton.jit
def _product(
    P, X, Y, rows, batch, width: tl.constexpr, M: tl.constexpr, N: tl.constexpr
):
    m = tl.program_id(1) * M + tl.arange(0, M)
    n = tl.program_id(0) * N + tl.arange(0, N)
    acc = tl.full((M, N), 0, tl.float32)
    for j in range(width // 128):
        w = _values(P, n * (width // 128) + j, rows * (width // 128))
        x = tl.load(
            X + m[:, None] * width + j * 128 + tl.arange(0, 128)[None, :],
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
        or width != blocks.size(1) * 128
        or not batch
    ):
        raise ValueError("Incompatible PTQ1_0 product inputs")
    rows = len(blocks)
    result = torch.empty((batch, rows), device=inputs.device, dtype=torch.float32)
    m, n = min(64, triton.next_power_of_2(max(16, batch))), 32
    with torch.cuda.device(inputs.device):
        _product[(triton.cdiv(rows, n), triton.cdiv(batch, m))](
            blocks,
            inputs.resolve_neg().contiguous(),
            result,
            rows,
            batch,
            width,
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
        size = blocks.numel() // 28 * 256
        if not self.entries and size > self.remaining:
            return None
        key = blocks.data_ptr()
        previous = self.entries.get(key)
        if previous is not None:
            source, version, weights = previous
            if (
                source.untyped_storage() is blocks.untyped_storage()
                and source.shape == blocks.shape
                and not blocks.is_inference()
                and blocks._version == version
            ):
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
        self.entries[key] = blocks, blocks._version, weights
        self.remaining -= size
        return weights


@triton.jit
def _scan(
    S, Q, K, V, B, D, L, O, F, steps, H: tl.constexpr, W: tl.constexpr, R: tl.constexpr
):
    bh = tl.program_id(0)
    row = tl.program_id(1) * R + tl.arange(0, R)
    col = tl.arange(0, 128)
    offset = (bh * W + row[:, None]) * 128 + col[None, :]
    state = tl.load(S + offset, row[:, None] < W, 0.0)
    length = tl.load(L + bh // H)
    for j in range(steps):
        idx = (bh // H * steps + j) * H + bh % H
        k = tl.load(K + idx * 128 + col)
        q = tl.load(Q + idx * 128 + col)
        v = tl.load(V + idx * W + row, row < W, 0.0)
        a = state * tl.load(D + idx)
        delta = (v - tl.sum(a * k[None, :], 1)) * tl.load(B + idx)
        state = tl.where(j < length, a + delta[:, None] * k[None, :], state)
        tl.store(O + idx * W + row, tl.sum(state * q[None, :], 1), row < W)
    tl.store(F + offset, state, row[:, None] < W)


def scan(memory, q, k, v, beta, decay, lengths):
    batch, steps, heads, width = v.shape
    if (
        max(memory.numel(), q.numel(), v.numel()) >= 2**31
        or not v.is_cuda
        or not v.numel()
        or memory.shape != (batch, heads, width, 128)
        or q.shape != (batch, steps, heads, 128)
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
            num_warps=2,
            enable_fp_fusion=False,
        )
    return out, final
