# SPDX-License-Identifier: Apache-2.0
"""One cached decode step. Keys and values have contiguous 128-wide heads."""

import torch
import triton
import triton.language as tl


@triton.jit
def _decay_product(State, Decay, Key, Next, Product, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    decayed = tl.load(State + offset) * tl.load(Decay + offset // (128 * 128))
    tl.store(Next + offset, decayed)
    tl.store(Product + offset, decayed * tl.load(Key + offset // 128))


@triton.jit
def _write_product(State, Key, Delta, Query, Product, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = offset // 128
    column = offset // (128 * 128) * 128 + offset % 128
    update = tl.load(Key + row) * tl.load(Delta + column)
    updated = tl.load(State + offset) + update
    tl.store(State + offset, updated)
    tl.store(Product + offset, updated * tl.load(Query + row))


def _normalize(x):
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + 1e-6)


def decode(q, k, v, g, b, s):
    if torch.is_grad_enabled() or s is None or not q.is_cuda or q.ndim != 4:
        return None
    batch, length, heads, width = q.shape
    if (
        length != 1
        or width != 128
        or not heads
        or not batch
        or k.shape != q.shape
        or v.ndim != 4
    ):
        return None
    values = v.shape[2]
    if (
        not s.is_contiguous()
        or s.numel() >= 2**31
        or not values
        or values % heads
        or v.shape != (batch, 1, values, 128)
        or g.shape != (batch, 1, values)
        or b.shape != g.shape
        or s.shape != (batch, values, 128, 128)
        or s.dtype != torch.float32
        or q.dtype != k.dtype
        or q.dtype != v.dtype
        or any(
            x.device != q.device
            or x.dtype not in (torch.float32, torch.bfloat16, torch.float16)
            for x in (q, k, v, g, b, s)
        )
    ):
        return None
    # Preserve the reference FP32 operation order and PyTorch reduction trees.
    # In particular, scale the query before multiplication, never after summing.
    dtype = q.dtype
    if heads != values:
        q = q.repeat_interleave(values // heads, dim=2)
        k = k.repeat_interleave(values // heads, dim=2)
    q, k, v, b, g = (
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (q, k, v, b, g)
    )
    q = (_normalize(q) / (width**0.5)).contiguous()
    k = _normalize(k).contiguous()
    decay = g[:, :, 0].exp().contiguous()
    with torch.cuda.device(q.device):
        state = torch.empty_like(s)
        product = torch.empty_like(s)
        # Both stages write every element. Do not contract the rounded outer
        # product and state addition into a single multiply-add.
        grid = (s.numel() // 256,)
        _decay_product[grid](s.resolve_neg(), decay, k, state, product, 256, enable_fp_fusion=False)
        memory = product.sum(dim=-2)
        delta = ((v[:, :, 0] - memory) * b[:, :, 0].unsqueeze(-1)).contiguous()
        _write_product[grid](state, k, delta, q, product, 256, enable_fp_fusion=False)
        out = product.sum(dim=-2).unsqueeze(1).to(dtype)
    return out, state
