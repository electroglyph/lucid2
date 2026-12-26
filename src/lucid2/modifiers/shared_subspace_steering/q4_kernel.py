# SPDX-License-Identifier: Apache-2.0
"""Fractional Q4 unpack with a single BF16 rounding."""

import torch
import triton
import triton.language as tl


@triton.jit
def _unpack(codes, scale, offset, out):
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    q = tl.load(codes + i)
    s = tl.load(scale + tl.program_id(0)).to(tl.float32)
    o = tl.load(offset + tl.program_id(0)).to(tl.float32)
    lo = ((q & 15).to(tl.float32) + o) * s
    hi = ((q >> 4).to(tl.float32) + o) * s
    tl.store(
        out + tl.program_id(0) * 256 + tl.arange(0, 256),
        tl.reshape(tl.join(lo, hi), (256,)),
    )


def unpack(codes, scale, offset):
    out = torch.empty(
        (codes.size(0), codes.size(1) * 2), device=codes.device, dtype=torch.bfloat16
    )
    with torch.cuda.device(codes.device):
        _unpack[(scale.numel(),)](
            codes.resolve_neg().contiguous(), scale.resolve_neg().contiguous(),
            offset.resolve_neg().contiguous(), out, num_warps=1
        )
    return out
