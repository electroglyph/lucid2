# SPDX-License-Identifier: Apache-2.0
"""Build boolean SDPA masks directly from sparse attention indices."""

import torch
import triton
import triton.language as tl


@triton.jit
def _mark(Indices, Words, N, Width, Length, Stride):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    pos = tl.load(Indices + i, i < N, -1)
    valid = (pos >= 0) & (pos < Length)
    # Four independent boolean bytes per word. Atomic OR preserves duplicate
    # selections and concurrent writes to adjacent positions.
    offset = i // Width * Stride + pos // 4
    bit = 1 << ((pos % 4).to(tl.int32) * 8)
    tl.atomic_or(Words + offset, bit, mask=valid, sem="relaxed")


def mask(config, topk_indices, query_states, kv_length):
    if getattr(config, "_attn_implementation", None) != "sdpa":
        return None
    result = selection_mask(topk_indices, kv_length)
    return None if result is None else result[:, None]


def selection_mask(ids, kv_length):
    if (
        torch.is_grad_enabled()
        or not isinstance(ids, torch.Tensor)
        or ids.ndim != 3
        or not ids.is_cuda
        or ids.dtype not in (torch.int32, torch.int64)
        or not 0 < ids.numel() < 2**31
        or not isinstance(kv_length, int)
        or not 0 < kv_length < 2**31
    ):
        return None
    b, t, width = ids.shape
    stride = triton.cdiv(kv_length, 4)
    if b * t * stride >= 2**31:
        return None
    with torch.cuda.device(ids.device):
        words = ids.new_zeros((b, t, stride), dtype=torch.int32)
        _mark[(triton.cdiv(ids.numel(), 256),)](
            ids.resolve_neg().contiguous(), words, ids.numel(), width, kv_length, stride
        )
        return words.view(torch.bool)[..., :kv_length]
