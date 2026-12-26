# SPDX-License-Identifier: Apache-2.0
"""Append one token to two independent, time-major per-head buffers."""

import torch
import triton
import triton.language as tl


@triton.jit
def _append(K, V, A, B, position, capacity, D: tl.constexpr):
    head = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, D)
    src = head * D + col
    dst = (head * capacity + position) * D + col
    tl.store(A + dst, tl.load(K + src))
    tl.store(B + dst, tl.load(V + src))


def append(k, v, a, b, position):
    with torch.cuda.device(k.device):
        _append[(k.size(0) * k.size(1),)](
            k, v, a, b, position, a.size(2), k.size(3), num_warps=1
        )
