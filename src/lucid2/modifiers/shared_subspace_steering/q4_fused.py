# SPDX-License-Identifier: Apache-2.0
"""GPU inference kernels for fractional Q4 projections and per-token activation grids."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _activate(X, Y, K: tl.constexpr, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    idx = tl.program_id(0).to(tl.int64) * K + col
    x = tl.load(X + idx, col < K, 0.).to(tl.float32)
    peak = tl.max(tl.abs(x), 0)
    # Preserve the declared FP16 scale and round ties to even.
    scale = tl.maximum(tl.div_rn(peak, 127.), 5.960464477539063e-8)
    scale = scale.to(tl.float16).to(tl.float32)
    code = libdevice.nearbyint(tl.div_rn(x, scale))
    value = tl.minimum(127., tl.maximum(-127., code)) * scale
    invalid = (tl.max((x != x).to(tl.int32), 0) != 0) | (scale == float("inf"))
    tl.store(Y + idx, tl.where(invalid, float("nan"), value), col < K)


def activate(x):
    k = x.size(-1)
    y = torch.empty_like(x)
    with torch.cuda.device(x.device):
        _activate[(x.numel() // k,)](x, y, k, triton.next_power_of_2(k), num_warps=8)
    return y


@triton.jit
def _linear(X, Q, S, O, Y, rows, K: tl.constexpr, N: tl.constexpr):
    n = tl.program_id(0) * 64 + tl.arange(0, 64)
    m = tl.arange(0, 32)
    acc = tl.full((32, 64), 0., tl.float32)
    # Two consecutive K tiles share a scale and offset. Decode each packed
    # byte once and round weights to BF16 before the tensor core product.
    for t in range(K // 128):
        k = t * 128 + tl.arange(0, 128)
        x = tl.load(X + m[:, None] * K + k[None, :], m[:, None] < rows, 0.)
        group = n * (K // 256) + t // 2
        scale = tl.load(S + group).to(tl.float32)
        offset = tl.load(O + group).to(tl.float32)
        byte = t * 64 + tl.arange(0, 64)
        q = tl.load(Q + n[:, None] * (K // 2) + byte[None, :])
        lo = ((q & 15).to(tl.float32) + offset[:, None]) * scale[:, None]
        hi = ((q >> 4).to(tl.float32) + offset[:, None]) * scale[:, None]
        w = tl.reshape(tl.join(lo.to(tl.bfloat16), hi.to(tl.bfloat16)), (64, 128))
        # Keep the running sum out of the matrix instruction. Triton can
        # fold a plain add back into dot and lose small contributions.
        partial = tl.dot(x, tl.trans(w))
        acc = tl.fma(partial, tl.full((32, 64), 1., tl.float32), acc)
    tl.store(Y + m[:, None] * N + n[None, :], acc, m[:, None] < rows)


def linear(x, codes, scale, offset):
    n, k = codes.size(0), x.size(-1)
    y = x.new_empty((*x.shape[:-1], n))
    with torch.cuda.device(x.device):
        _linear[(n // 64,)](
            x, codes, scale, offset, y, x.numel() // k, k, n,
            num_warps=4, num_stages=2 if torch.version.hip else 3,
        )
    return y
