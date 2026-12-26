# SPDX-License-Identifier: Apache-2.0
"""Last-axis RMS normalization with optional learned scale."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _rms(
    X,
    W,
    Y,
    eps,
    D: tl.constexpr,
    B: tl.constexpr,
    ROUND: tl.constexpr,
    OFFSET: tl.constexpr,
):
    col = tl.arange(0, B)
    i = tl.program_id(0) * D + col
    x = tl.load(X + i, col < D, 0.0).to(tl.float32)
    y = x * tl.rsqrt(tl.sum(x * x, 0) / D + eps)
    if W is not None:
        if ROUND:
            y = y.to(X.dtype.element_ty).to(tl.float32)
        scale = tl.load(W + col, col < D, 0.0).to(tl.float32)
        if OFFSET:
            scale += 1.0
        y *= scale
    tl.store(Y + i, y, col < D)


def rms(layer, hidden_states):
    return normalize(
        hidden_states, getattr(layer, "weight", None), layer.variance_epsilon
    )


def native_rms(x, weight, eps):
    if weight is not None and x.dtype != weight.dtype:
        return None
    return normalize(x, weight, eps)


def rounded_rms(layer, hidden_states):
    return normalize(hidden_states, layer.weight, layer.variance_epsilon, rounded=True)


def centered_rms(layer, x):
    return normalize(x, layer.weight, layer.eps, offset=True)


def normalize(x, w, eps, *, rounded=False, offset=False):
    if (
        torch.is_grad_enabled()
        or not x.is_cuda
        or x.is_neg() or not x.is_contiguous()
        or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or not 0 < x.numel() < 2**31
        or not x.ndim
        or not 16 <= x.shape[-1] <= 8192
        or (
            w is not None
            and (
                w.device != x.device
                or w.shape != x.shape[-1:]
                or w.is_neg() or not w.is_contiguous()
                or w.dtype not in (torch.float32, torch.float16, torch.bfloat16)
            )
        )
    ):
        return None
    d = x.size(-1)
    with torch.cuda.device(x.device):
        dtype = torch.promote_types(x.dtype, w.dtype) if rounded else x.dtype
        y = torch.empty_like(x, dtype=dtype)
        _rms[(x.numel() // d,)](
            x,
            w,
            y,
            eps,
            d,
            triton.next_power_of_2(d),
            rounded,
            offset,
            num_warps=1 if d <= 256 else 4,
        )
        return y


def probe(layer, device):
    eps = getattr(layer, "variance_epsilon", None)
    if eps is None and getattr(layer, "group_size", None) is None:
        eps = getattr(layer, "eps", None)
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


def matches_rounding(layer, states, *, rounded=False, offset=False):
    """FP32 probes cannot distinguish rounding before and after scaling."""
    weight = getattr(layer, "weight", None)
    eps = layer.eps if offset else layer.variance_epsilon
    for dtype in (torch.bfloat16, torch.float16):
        inputs = states.to(dtype)
        x = inputs.float()
        normalized = x * torch.rsqrt(x.square().mean(-1, True) + eps)
        if rounded:
            expected = normalized.to(dtype) * weight
        elif offset:
            expected = (normalized * (1 + weight.float())).to(dtype)
        elif weight is not None:
            expected = (normalized * weight.float()).to(dtype)
        else:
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
            or actual.dtype != expected.dtype
            or not torch.equal(actual, expected)
        ):
            return False
    return True
