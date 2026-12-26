# SPDX-License-Identifier: Apache-2.0
"""Last-axis RMS normalization with optional learned scale."""

import math

import torch
import triton
import triton.language as tl


def rms_lanes(x):
    """Match the ROCm vectorized FP32 mean for complete groups of four per lane."""
    if not (
        torch.version.hip is not None
        and x.dtype == torch.bfloat16
        and x.size(-1) % 128 == 0
        and hasattr(tl, "gather")
        and torch.cuda.get_device_properties(x.device).warp_size == 32
    ):
        return 0
    # ROCm assigns up to 512 threads per block. With fewer output
    # rows, multiple waves cooperate on each row (ATen Reduce.cuh).
    d = x.size(-1)
    rows = x.numel() // d
    height = min(16, 1 << (rows.bit_length() - 1))
    return min(512 // height, 1 << ((d // 4).bit_length() - 1))


@triton.jit
def _inverse_rms(X, start, x, eps, D: tl.constexpr, LANES: tl.constexpr):
    if LANES:
        # At 256 values per lane, ATen also reduces across block rows.
        N: tl.constexpr = 512 if D >= 8192 else LANES
        lane = tl.arange(0, N)
        col = tl.arange(0, 4 * N)
        sums = tl.full((4 * N,), 0.0, tl.float32)
        for j in tl.static_range((D + 4 * N - 1) // (4 * N)):
            idx = col + j * (4 * N)
            v = tl.load(X + start + idx, idx < D, 0.0).to(tl.float32)
            sums += v * v
        even, odd = tl.split(tl.reshape(sums, (N, 2, 2)))
        a, c = tl.split(even)
        b, d = tl.split(odd)
        total = a + b + c + d
        # Combine waves first, then adjacent lanes within each wave.
        for i in tl.static_range(1, 5):
            if LANES >> i >= 32:
                total += tl.gather(total, lane ^ (LANES >> i), axis=0)
        for i in tl.static_range(5):
            total += tl.gather(total, lane ^ (1 << i), axis=0)
        for i in tl.static_range(1, 5):
            if N >> i >= LANES:
                total += tl.gather(total, lane ^ (N >> i), axis=0)
        mean = tl.max(total, 0) * (1.0 / D)
        # Native reciprocal sqrt can be one FP32 step off. Round once
        # before the FP32 normalization and learned scale.
        return tl.rsqrt((mean + eps).to(tl.float64)).to(tl.float32)
    else:
        return tl.rsqrt(tl.sum(x * x, 0) / D + eps)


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
    LANES: tl.constexpr,
):
    col = tl.arange(0, B)
    i = tl.program_id(0) * D + col
    x = tl.load(X + i, col < D, 0.0).to(tl.float32)
    y = x * _inverse_rms(X, tl.program_id(0) * D, x, eps, D, LANES)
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
        lanes = rms_lanes(x)
        _rms[(x.numel() // d,)](
            x,
            w,
            y,
            eps,
            d,
            triton.next_power_of_2(d),
            rounded,
            offset,
            lanes,
            num_warps=1 if lanes or d <= 256 else 4,
            enable_fp_fusion=not lanes,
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
