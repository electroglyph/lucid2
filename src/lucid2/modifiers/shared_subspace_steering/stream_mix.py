# SPDX-License-Identifier: Apache-2.0
"""Fuse sigmoid, stream gating and averaging for parallel residual streams."""

import torch
import triton
import triton.language as tl


@triton.jit
def _mix(X, G, Y, H: tl.constexpr, D: tl.constexpr):
    col = tl.program_id(0) * 256 + tl.arange(0, 256)
    row = tl.program_id(1)
    i = (row * H + tl.arange(0, H)[:, None]) * D + col[None, :]
    x = tl.load(X + i)
    gate = tl.sigmoid(tl.load(G + i).to(tl.float32)).to(X.dtype.element_ty)
    product = (x.to(tl.float32) * gate.to(tl.float32)).to(X.dtype.element_ty)
    y = tl.sum(product.to(tl.float32), 0) / H
    tl.store(Y + row * D + col, y)


def mix_streams(layer, hyper_input):
    x = hyper_input
    h, d = layer.hc_count, layer.hidden_size
    if (
        torch.is_grad_enabled()
        or not x.is_cuda
        or x.dtype not in (torch.bfloat16, torch.float16)
        or x.shape[-1] != h * d
        or not x.numel()
        or x.numel() >= 2**31
        or x.numel() // (h * d) > 65535
    ):
        return None
    norm = layer.hc_norm(x)
    gate = layer.input_mix_weight_up(
        torch.nn.functional.silu(layer.input_mix_weight_down(norm) / h)
    )
    if any(
        t.shape != x.shape or t.dtype != x.dtype or t.device != x.device
        for t in (norm, gate)
    ):
        return None
    with torch.cuda.device(x.device):
        y = x.new_empty(*x.shape[:-1], d)
        _mix[(d // 256, y.numel() // d)](
            norm.resolve_neg().contiguous(), gate.resolve_neg().contiguous(), y, h, d
        )
    if layer.block_inject_weight is None:
        return y
    return y, x, 2 * torch.sigmoid(layer.block_inject_weight(norm) / h)


def probe(layer):
    h = getattr(layer, "hc_count", None)
    d = getattr(layer, "hidden_size", None)
    if (
        h not in (2, 4, 8)
        or not isinstance(d, int)
        or d <= 0
        or d % 256
        or not hasattr(layer, "block_inject_weight")
        or not callable(getattr(layer, "hc_norm", None))
        or not all(
            isinstance(getattr(layer, name, None), torch.nn.Linear)
            for name in ("input_mix_weight_down", "input_mix_weight_up")
        )
    ):
        return None
    w = layer.input_mix_weight_down.weight
    if not w.is_cuda or w.dtype not in (torch.float16, torch.bfloat16):
        return None
    x = (
        torch.arange(2 * h * d, device=w.device)
        .float()
        .sin()
        .to(w.dtype)
        .view(1, 2, h * d)
    )
    return (x,)
