# SPDX-License-Identifier: Apache-2.0
"""Bound each last-axis vector after an optional per-head scale."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _clip(X, W, Y, threshold, H: tl.constexpr, D: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, D)
    idx = row * D + col
    x = tl.load(X + idx).to(tl.float32)
    if W is not None:
        x *= tl.load(W + (row % H) * D + col).to(tl.float32)
    norm = tl.sqrt(tl.sum(x * x, 0))
    tl.store(Y + idx, x * tl.minimum(threshold / (norm + 1e-6), 1.0))


def clip(layer, hidden_states):
    x = hidden_states
    w = getattr(layer, "scale", None)
    if (
        torch.is_grad_enabled()
        or not x.is_cuda
        or not x.is_contiguous()
        or x.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or not 0 < x.numel() < 2**31
        or x.ndim < 2
        or x.size(-1) not in (16, 32, 64, 128, 256, 512)
        or (
            w is not None
            and (
                x.shape[-2:] != w.shape
                or w.device != x.device
                or not w.is_contiguous()
                or w.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            )
        )
    ):
        return None
    d = x.size(-1)
    with torch.cuda.device(x.device):
        y = torch.empty_like(x)
        _clip[(x.numel() // d,)](
            x,
            w,
            y,
            layer.threshold,
            1 if w is None else w.size(0),
            d,
            num_warps=1 if d <= 128 else 4,
        )
        return y


def scaled_clip(layer, hidden_states, position_ids=None):
    return clip(layer, hidden_states)


def probe(layer, device):
    threshold = getattr(layer, "threshold", None)
    if (
        not isinstance(threshold, float)
        or not 0 < threshold < 1e6
        or layer._modules
        or layer._buffers
        or set(layer._parameters) - {"scale"}
    ):
        return None
    w = getattr(layer, "scale", None)
    h, d = 2, 128
    if w is not None:
        if (
            not isinstance(w, torch.Tensor)
            or not w.is_cuda
            or w.ndim != 2
            or not 0 < w.size(0) <= 512
            or w.size(1) not in (16, 32, 64, 128, 256, 512)
        ):
            return None
        device = w.device
        h, d = w.shape
    if device is None:
        return None
    x = torch.arange(h * d, device=device).float().cos().view(h, d) * (
        threshold / math.sqrt(d)
    )
    states = torch.stack((x * 0.2, x * 5)).unsqueeze(0)
    if w is None:
        return (states,)
    return states, torch.tensor([[1, 65536]], device=device)


def matches_precision(layer, states, *args):
    """Check whether learned scaling promotes low-precision activations."""
    for dtype in (torch.bfloat16, torch.float16):
        try:
            output = layer.forward(states.to(dtype), *args)
        except torch.OutOfMemoryError:
            raise
        except RuntimeError:
            return False
        if not isinstance(output, torch.Tensor) or output.dtype != dtype:
            return False
    return True
