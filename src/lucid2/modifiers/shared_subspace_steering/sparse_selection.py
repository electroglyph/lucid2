# SPDX-License-Identifier: Apache-2.0
"""Expand selected compressed keys directly into physical attention indices."""

import torch
import triton
import triton.language as tl


@triton.jit
def _expand(
    Groups, Counts, Mask, Out, T, L, K, Budget, Width, Steps, Group: tl.constexpr
):
    row = tl.program_id(1)
    pos = tl.program_id(0) * 256 + tl.arange(0, 256)
    slot = pos // Group
    group = tl.load(Groups + row * K + slot, slot < K, -1)
    count = tl.load(Counts + row)
    rank = tl.maximum(group * Group + pos % Group, -1)
    # A partial group is appended outside the token budget.
    tail = count // Group * Group + pos - Budget
    rank = tl.where(pos < Budget, rank, tl.where(tail < count, tail, -1))
    # Upper bound search skips repeated prefix counts caused by padding.
    lo = tl.full((256,), 0, tl.int32)
    hi = tl.full((256,), L, tl.int32)
    for _ in range(Steps):
        mid = lo + (hi - lo) // 2
        value = tl.load(Mask + (row // T) * L + mid, mid < L, 0)
        right = value <= rank
        lo = tl.where((lo < hi) & right, mid + 1, lo)
        hi = tl.where((lo < hi) & (~right), mid, hi)
    tl.store(Out + row * Width + pos, lo - 1 + tl.load(Mask), pos < Width)


def select(scores, attention_mask, budget, group_size, include_tail=True, **kwargs):
    mask = attention_mask
    if (
        torch.is_grad_enabled()
        or any(v is not None and k != "output_router_logits" for k, v in kwargs.items())
        or not scores.is_cuda
        or scores.ndim != 3
        or not scores.numel()
        or not isinstance(mask, torch.Tensor)
        or mask.ndim != 2
        or mask.device != scores.device
        or mask.dtype not in (torch.int32, torch.int64)
        or mask.size(0) != scores.size(0)
        or mask.size(1) <= scores.size(1)
        or scores.size(0) * scores.size(1) > 65535
        or mask.numel() >= 2**31
        or not isinstance(group_size, int)
        or group_size < 1
        or budget < group_size
    ):
        return None
    batch, t, n = scores.shape
    width = budget + (group_size - 1 if include_tail else 0)
    if batch * t * width >= 2**31:
        return None
    with torch.cuda.device(scores.device):
        counts = mask[:, -t - 1 :]
        diff = counts.diff(dim=1)
        live = counts[:, 1:].masked_fill(diff == 0, 0)
        first = torch.where(diff > 1, live - 1, 0).cummax(1).values // group_size
        cand = torch.arange(n, device=scores.device)
        invalid = (cand < first[..., None]) | (cand >= (live // group_size)[..., None])
        k = min(budget // group_size, n)
        # Keep the backend's top-k order, including ties.
        top, groups = scores.masked_fill(invalid, -torch.inf).topk(k, dim=-1)
        groups = groups.masked_fill(top == -torch.inf, -1)
        out = mask.new_empty((batch, t, width), dtype=torch.int32)
        _expand[(triton.cdiv(width, 256), batch * t)](
            groups,
            live.contiguous(),
            mask.resolve_neg().contiguous(),
            out,
            t,
            mask.size(1),
            k,
            budget,
            width,
            mask.size(1).bit_length(),
            group_size,
        )
        return out
