# SPDX-License-Identifier: Apache-2.0
"""RMS normalization followed by a learned scale and an FP32 sigmoid or SiLU gate."""

import torch
import triton
import triton.language as tl


@triton.jit
def _norm(X, G, W, Y, eps, D: tl.constexpr, SILU: tl.constexpr):
    col = tl.arange(0, D)
    i = tl.program_id(0) * D + col
    x = tl.load(X + i).to(tl.float32)
    gate = tl.load(G + i).to(tl.float32)
    normalized = x * tl.rsqrt(tl.sum(x * x, 0) / D + eps)
    # Round twice to preserve low-precision normalization and weight scaling.
    rounded = normalized.to(X.dtype.element_ty).to(tl.float32)
    scaled = (
        (rounded * tl.load(W + col).to(tl.float32))
        .to(X.dtype.element_ty)
        .to(tl.float32)
    )
    factor = tl.sigmoid(gate)
    if SILU:
        factor *= gate
    tl.store(Y + i, scaled * factor)


def gated_norm(layer, hidden_states, gate):
    x = hidden_states
    w = layer.weight
    if (
        torch.is_grad_enabled()
        or not x.is_cuda
        or not x.numel()
        or x.numel() >= 2**31
        or x.dtype not in (torch.bfloat16, torch.float16)
        or x.shape != gate.shape
        or x.shape[-1:] != w.shape
        or w.numel() not in (32, 64, 128, 256, 512)
        or any(
            t.device != x.device or t.dtype != x.dtype or not t.is_contiguous()
            for t in (x, gate, w)
        )
    ):
        return None
    with torch.cuda.device(x.device):
        y = torch.empty_like(x)
        _norm[(x.numel() // w.numel(),)](
            x.resolve_neg(),
            gate.resolve_neg(),
            w.resolve_neg(),
            y,
            layer.variance_epsilon,
            w.numel(),
            layer.activation != "sigmoid",
            num_warps=1 if w.numel() <= 128 else 4,
        )
        return y


def probe(layer):
    if (
        getattr(layer, "activation", None) not in ("silu", "swish", "sigmoid")
        or not isinstance(getattr(layer, "variance_epsilon", None), float)
        or not isinstance(getattr(layer, "weight", None), torch.nn.Parameter)
        or layer.weight.ndim != 1
        or not layer.weight.is_cuda
    ):
        return None
    w = layer.weight
    x = torch.linspace(-2, 2, 2 * w.numel(), device=w.device, dtype=w.dtype).reshape(
        2, -1
    )
    return x, x.flip(1)
