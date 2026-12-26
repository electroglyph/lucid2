# SPDX-License-Identifier: Apache-2.0
"""Short-lived generation fusions. Keep the original low precision rounding points."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .row_norm import _inverse_rms, rms_lanes


def eligible(x):
    return (
        isinstance(x, torch.Tensor)
        and not torch.is_grad_enabled()
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.is_contiguous()
        and not x.is_neg()
        and 0 < x.numel() < 2**31
    )


def pair(x, y):
    return (
        eligible(x)
        and isinstance(y, torch.Tensor)
        and y.is_contiguous()
        and not y.is_neg()
        and x.shape == y.shape
        and x.dtype == y.dtype
        and x.device == y.device
    )


@triton.jit
def _gate(X, Y, OUT, count, SILU: tl.constexpr):
    i = tl.program_id(0) * 512 + tl.arange(0, 512)
    x = tl.load(X + i, i < count, 0.0).to(tl.float32)
    y = tl.load(Y + i, i < count, 0.0)
    if SILU:
        gate = x / (1.0 + tl.exp(-x))
    else:
        gate = tl.sigmoid(x)
    rounded = gate.to(Y.dtype.element_ty).to(tl.float32)
    tl.store(OUT + i, rounded * y.to(tl.float32), i < count)


def gate(x, y, activation=None):
    if not pair(x, y) or (activation is not None and hooked(activation)):
        return y * torch.sigmoid(x) if activation is None else activation(x) * y
    with torch.cuda.device(x.device):
        out = torch.empty_like(x)
        _gate[(triton.cdiv(x.numel(), 512),)](
            x, y, out, x.numel(), activation is not None
        )
        return out


@triton.jit
def _softcap(X, Y, count, multiplier, cap):
    i = tl.program_id(0) * 512 + tl.arange(0, 512)
    x = tl.load(X + i, i < count, 0.0).to(tl.float32)
    z = (x * multiplier).to(X.dtype.element_ty).to(tl.float32)
    z = (z / cap).to(X.dtype.element_ty).to(tl.float32)
    z = libdevice.tanh(z).to(X.dtype.element_ty).to(tl.float32)
    tl.store(Y + i, z * cap, i < count)


def softcap(x, multiplier, cap):
    if not (
        eligible(x)
        and isinstance(multiplier, float)
        and isinstance(cap, float)
        and cap > 0
    ):
        return torch.tanh(x * multiplier / cap) * cap
    with torch.cuda.device(x.device):
        out = torch.empty_like(x)
        _softcap[(triton.cdiv(x.numel(), 512),)](x, out, x.numel(), multiplier, cap)
        return out


@triton.jit
def _residual(
    X, W, R, Y, eps, D: tl.constexpr, BLOCK: tl.constexpr, OFFSET: tl.constexpr, LANES: tl.constexpr
):
    c = tl.arange(0, BLOCK)
    i = tl.program_id(0) * D + c
    x = tl.load(X + i, c < D, 0.0).to(tl.float32)
    r = tl.load(R + i, c < D, 0.0)
    w = tl.load(W + c, c < D, 0.0).to(tl.float32)
    if OFFSET:
        w += 1.0
    norm = x * _inverse_rms(X, tl.program_id(0) * D, x, eps, D, LANES)
    rounded = (norm * w).to(X.dtype.element_ty).to(tl.float32)
    tl.store(Y + i, r.to(tl.float32) + rounded, c < D)


def hooked(module):
    return (
        module.training
        or module._forward_hooks
        or module._forward_pre_hooks
        or torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks
    )


def residual(norm, x, skip, offset):
    w = norm.weight
    if not (
        pair(x, skip)
        and not hooked(norm)
        and x.ndim
        and 16 <= x.size(-1) <= 8192
        and w.shape == x.shape[-1:]
        and w.device == x.device
        and w.is_contiguous()
        and not w.is_neg()
    ):
        return skip + norm(x)
    d = x.size(-1)
    with torch.cuda.device(x.device):
        y = torch.empty_like(x)
        lanes = rms_lanes(x)
        _residual[(x.numel() // d,)](
            x,
            w,
            skip,
            y,
            norm.eps if offset else norm.variance_epsilon,
            d,
            triton.next_power_of_2(d),
            offset,
            lanes,
            num_warps=1 if lanes else 4,
            enable_fp_fusion=not lanes,
        )
        return y


@triton.jit
def _qk(
    Q,
    K,
    COS,
    SIN,
    YQ,
    YK,
    eps,
    scale,
    tokens,
    table_batch,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    Q_LANES: tl.constexpr,
    K_LANES: tl.constexpr,
):
    row = tl.program_id(0)
    head = row % (H + G)
    token = row // (H + G)
    col = tl.arange(0, D)
    qi = (token * H + head) * D + col
    ki = (token * G + head - H) * D + col
    if head < H:
        x = tl.load(Q + qi).to(tl.float32)
        inv = _inverse_rms(Q, (token * H + head) * D, x, eps, D, Q_LANES)
    else:
        x = tl.load(K + ki).to(tl.float32)
        inv = _inverse_rms(K, (token * G + head - H) * D, x, eps, D, K_LANES)
    y = (x * inv).to(Q.dtype.element_ty)
    if head < H:
        y = (y.to(tl.float32) * scale).to(Q.dtype.element_ty)
    if COS is not None:
        pos = (token % tokens + token // tokens * table_batch) * D + col
        cos = tl.load(COS + pos)
        sin = tl.load(SIN + pos)
        opposite = tl.gather(y, col ^ (D // 2), axis=0)
        rotated = tl.where(col < D // 2, -opposite, opposite)
        # Round both products before adding, including on backends that
        # truncate native BF16 arithmetic instead of rounding to nearest.
        left = (y.to(tl.float32) * cos.to(tl.float32)).to(Q.dtype.element_ty)
        right = (rotated.to(tl.float32) * sin.to(tl.float32)).to(Q.dtype.element_ty)
        y = (left.to(tl.float32) + right.to(tl.float32)).to(Q.dtype.element_ty)
    if head < H:
        tl.store(YQ + qi, y)
    else:
        tl.store(YK + ki, y)


def qk(norm, q, k, scale, embeddings, rotate):
    c, s = embeddings if embeddings is not None else (None, None)
    if (
        hasattr(tl, "gather")
        and q.ndim == k.ndim == 4
        and q.size(-1) in (64, 128, 256)
        and q.shape[2:] == k.shape[2:]
        and q.size(0) == k.size(0)
        and eligible(q.transpose(1, 2))
        and eligible(k.transpose(1, 2))
        and q.numel() + k.numel() < 2**31
        and q.device == k.device
        and q.dtype == k.dtype
        and isinstance(scale, float)
        and not hooked(norm)
        and (
            embeddings is None
            or (
                pair(c, s)
                and c.device == q.device
                and c.dtype == q.dtype
                and c.ndim == 3
                and c.shape[1:] == q.shape[2:]
                and c.size(0) in (1, q.size(0))
            )
        )
    ):
        b, h, t, d = q.shape
        g = k.size(1)
        with torch.cuda.device(q.device):
            yq, yk = torch.empty_like(q), torch.empty_like(k)
            _qk[(b * t * (h + g),)](
                q,
                k,
                c,
                s,
                yq,
                yk,
                norm.variance_epsilon,
                scale,
                t,
                0 if c is None or c.size(0) == 1 else t,
                h,
                g,
                d,
                rms_lanes(q),
                rms_lanes(k),
                num_warps=1,
                enable_fp_fusion=False,
            )
            return yq, yk
    q, k = norm(q) * scale, norm(k)
    return (q, k) if embeddings is None else rotate(q, k, c, s)
