# SPDX-License-Identifier: Apache-2.0
"""Decode frozen PTQ1_0 tiles without changing BF16 GEMM accumulation."""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F


@triton.jit
def _unpack(src, dst, count, groups: tl.constexpr):
    # Each row is a complete 28-byte block. Load its binary16 scale once,
    # broadcasting it across all 128 columns rather than gathering two bytes
    # for every output element.
    row = tl.program_id(0) * groups + tl.arange(0, groups)
    col = tl.arange(0, 128)
    block = src + row * 28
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
    tl.store(dst + row[:, None] * 128 + col[None, :], values, row[:, None] < count)


def unpack(blocks):
    rows, columns, _ = blocks.shape
    out = torch.empty((rows, columns * 128), device=blocks.device, dtype=torch.bfloat16)
    count = rows * columns
    with torch.cuda.device(blocks.device):
        _unpack[(triton.cdiv(count, 16),)](blocks, out, count, 16, num_warps=2)
    return out


def linear(matrix, x, *, rotated=False):
    # Read the current packed buffer every time. A new trial replaces it,
    # and rollback reattaches the original storage.
    blocks = getattr(matrix, "packed", None)
    if (
        blocks is None
        or x.device.type != "cuda"
        or blocks.device != x.device
        or blocks.dtype != torch.uint8
        or not blocks.is_contiguous()
        or blocks.data_ptr() % 2
        or blocks.shape != (matrix.rows, matrix.width // 128, 28)
        or matrix.compute_dtype != torch.bfloat16
        or matrix.shadows is not None
        or matrix.scales is not None
    ):
        return matrix(x, rotated=rotated)
    hidden = x if rotated else rotate(matrix, x)
    inputs = hidden.reshape(-1, matrix.width).to(torch.bfloat16)
    result = torch.empty(
        (len(inputs), matrix.rows), device=x.device, dtype=torch.float32
    )
    with torch.autocast("cuda", enabled=False):
        for start, end in matrix.tiles():
            result[:, start:end] = F.linear(inputs, unpack(blocks[start:end]))
    return result.view(*x.shape[:-1], matrix.rows)


@triton.jit
def _rotate(src, signs, dst, width: tl.constexpr, size: tl.constexpr):
    col = tl.program_id(0) * size + tl.arange(0, size)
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
        _rotate[(x.numel() // size,)](x, matrix.signs, out, width, size, num_warps=1)
    return out
