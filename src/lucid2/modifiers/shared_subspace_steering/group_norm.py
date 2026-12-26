# SPDX-License-Identifier: Apache-2.0
"""Grouped RMS normalization with a learned offset from unit scale."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rms(X, W, Y, eps, N: tl.constexpr, D: tl.constexpr):
    start = tl.program_id(0) * D
    col = tl.arange(0, D)
    x = tl.load(X + start + col).to(tl.float32)
    scale = 1.0 + tl.load(W + start % N + col).to(tl.float32)
    y = x * tl.rsqrt(tl.sum(x * x, 0) / D + eps)
    tl.store(Y + start + col, y * scale)


def group_rms(layer, x):
    w = layer.weight
    d = layer.group_size
    if (
        torch.is_grad_enabled()
        or x.device != w.device
        or not x.is_cuda
        or x.dtype != w.dtype
        or not x.is_contiguous()
        or x.shape[-1] != w.numel()
        or not 0 < x.numel() < 2**31
    ):
        return None
    with torch.cuda.device(x.device):
        y = torch.empty_like(x)
        _rms[(x.numel() // d,)](x.resolve_neg(), w.resolve_neg(), y, layer.eps, w.numel(), d)
        return y


def probe(layer):
    d = getattr(layer, "group_size", None)
    if (
        not isinstance(d, int)
        or d not in (256, 512, 1024, 2048, 4096, 8192)
        or not isinstance(getattr(layer, "eps", None), float)
    ):
        return None
    w = getattr(layer, "weight", None)
    if (
        not isinstance(w, torch.nn.Parameter)
        or w.ndim != 1
        or not w.is_cuda
        or not w.is_contiguous()
        or w.dtype not in (torch.bfloat16, torch.float16)
        or not w.numel()
        or w.numel() % d
    ):
        return None
    return (
        torch.arange(2 * w.numel(), device=w.device)
        .float()
        .cos()
        .to(w.dtype)
        .view(1, 2, -1),
    )
