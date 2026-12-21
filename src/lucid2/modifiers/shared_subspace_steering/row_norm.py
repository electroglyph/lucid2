# SPDX-License-Identifier: Apache-2.0
"""Last-axis RMS normalization with optional learned scale."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _rms(X, W, Y, eps, D: tl.constexpr, B: tl.constexpr):
    col = tl.arange(0, B)
    i = tl.program_id(0) * D + col
    x = tl.load(X + i, col < D, 0.0).to(tl.float32)
    y = x * tl.rsqrt(tl.sum(x * x, 0) / D + eps)
    if W is not None:
        y *= tl.load(W + col, col < D, 0.0).to(tl.float32)
    tl.store(Y + i, y, col < D)


def rms(layer, hidden_states):
    x = hidden_states
    w = getattr(layer, "weight", None)
    if (
        torch.is_grad_enabled()
        or not x.is_cuda
        or not x.is_contiguous()
        or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or not 0 < x.numel() < 2**31
        or not x.ndim
        or not 16 <= x.shape[-1] <= 8192
        or (
            w is not None
            and (
                w.device != x.device
                or w.shape != x.shape[-1:]
                or not w.is_contiguous()
                or w.dtype not in (torch.float32, torch.float16, torch.bfloat16)
            )
        )
    ):
        return None
    d = x.size(-1)
    with torch.cuda.device(x.device):
        y = torch.empty_like(x)
        _rms[(x.numel() // d,)](
            x,
            w,
            y,
            layer.variance_epsilon,
            d,
            triton.next_power_of_2(d),
            num_warps=1 if d <= 256 else 4,
        )
        return y


def probe(layer, device):
    eps = getattr(layer, "variance_epsilon", None)
    if (
        not isinstance(eps, float)
        or not 0 < eps < 1
        or layer._modules
        or layer._buffers
    ):
        return None
    w = getattr(layer, "weight", None)
    if set(layer._parameters) - {"weight"}:
        return None
    if w is not None:
        if (
            not isinstance(w, torch.Tensor)
            or w.ndim != 1
            or not w.is_cuda
            or not 16 <= w.numel() <= 8192
        ):
            return None
        device = w.device
    if device is None:
        return None
    d = w.numel() if w is not None else 128
    x = torch.arange(d, device=device).float().cos()
    states = torch.stack([x, x * math.sqrt(eps)]).unsqueeze(0)
    return (states,)


def matches_rounding(layer, states):
    """FP32 probes cannot distinguish rounding before and after scaling."""
    weight = getattr(layer, "weight", None)
    for dtype in (torch.bfloat16, torch.float16):
        inputs = states.to(dtype)
        x = inputs.float()
        normalized = x * torch.rsqrt(x.square().mean(-1, True) + layer.variance_epsilon)
        if weight is not None:
            normalized = normalized * weight.float()
        expected = normalized.to(dtype)
        try:
            actual = layer.forward(inputs)
        except torch.OutOfMemoryError:
            raise
        except RuntimeError:
            # A synthetic precision may be unsupported by this implementation.
            return False
        if (
            not isinstance(actual, torch.Tensor)
            or actual.dtype != dtype
            or not torch.equal(actual, expected)
        ):
            return False
    return True
