# SPDX-License-Identifier: Apache-2.0
"""On-device grouped execution for routed, bias-free gated expert banks."""

import torch
import triton
import triton.language as tl

from .mxfp4 import routing
from .packed_experts import _combine


@triton.jit
def _project(
    X,
    W,
    Y,
    Order,
    Ends,
    Tiles,
    Owners,
    E: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    Repeat: tl.constexpr,
    M: tl.constexpr,
):
    tile = tl.program_id(1)
    if tile >= tl.load(Tiles + E):
        return
    expert = tl.load(Owners + tile).to(tl.int64)
    start = tl.load(Ends + expert)
    stop = tl.load(Ends + expert + 1)
    rows = start + (tile - tl.load(Tiles + expert)) * M + tl.arange(0, M)
    dest = tl.load(Order + rows, rows < stop, 0)
    cols = tl.program_id(0) * 64 + tl.arange(0, 64)
    acc = tl.full((M, 64), 0.0, tl.float32)
    for step in range(K // 64):
        k = step * 64 + tl.arange(0, 64)
        x = tl.load(
            X + (dest // Repeat)[:, None] * K + k[None, :], rows[:, None] < stop, 0.0
        )
        w = tl.load(W + (expert * N + cols[:, None]) * K + k[None, :])
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(Y + dest[:, None] * N + cols[None, :], acc, rows[:, None] < stop)


def linear(x, w, route, repeat):
    order, ends, tiles, owners, m = route
    e, n, k = w.shape
    y = x.new_zeros((order.numel(), n))
    _project[(n // 64, owners.numel())](
        x.contiguous(), w, y, order, ends, tiles, owners, e, n, k, repeat, m
    )
    return y


def experts(layer, hidden_states, top_k_index, top_k_weights):
    x, ids, weights = hidden_states, top_k_index, top_k_weights
    w = layer.gate_up_proj
    if (
        torch.is_grad_enabled()
        or x.ndim != 2
        or x.size(1) != w.size(2)
        or not 0 < x.size(0) <= 65535
        or x.dtype != w.dtype
        or weights.dtype != x.dtype
        or ids.ndim != 2
        or ids.size(0) != x.size(0)
        or ids.shape != weights.shape
        or ids.dtype not in (torch.int32, torch.int64)
        or not 0 < ids.size(1) <= 16
        or any(t.device != w.device for t in (x, ids, weights))
    ):
        return None
    count = layer.num_experts
    if count + ids.numel() // 16 > 65535:
        return None
    with torch.cuda.device(x.device):
        route = routing(ids, count)
        gate, up = linear(x, w, route, ids.size(1)).chunk(2, -1)
        hidden = layer.act_fn(gate) * up
        if (
            hidden.shape != gate.shape
            or hidden.dtype != x.dtype
            or hidden.device != x.device
        ):
            return None
        values = linear(hidden, layer.down_proj, route, 1)
        out = x.new_empty(x.shape)
        _combine[(x.size(1) // 256, x.size(0))](
            values,
            weights.contiguous(),
            ids.contiguous(),
            ids.argsort(dim=1, stable=True),
            out,
            count,
            x.size(1),
            ids.size(1),
        )
        return out


def probe(layer):
    e = getattr(layer, "num_experts", None)
    if (
        not isinstance(e, int)
        or e < 2
        or not callable(getattr(layer, "act_fn", None))
        or "forward" in vars(layer)
    ):
        return None
    gate = getattr(layer, "gate_up_proj", None)
    down = getattr(layer, "down_proj", None)
    if not all(
        type(t) is torch.nn.Parameter
        and t.is_cuda
        and t.ndim == 3
        and t.is_contiguous()
        and t.dtype == torch.bfloat16
        for t in (gate, down)
    ):
        return None
    _, width, inner = down.shape
    if (
        gate.device != down.device
        or gate.shape != (e, 2 * inner, width)
        or down.size(0) != e
        or not width
        or not inner
        or width % 256
        or inner % 64
    ):
        return None
    x = (
        torch.arange(3 * width, device=gate.device)
        .float()
        .sin()
        .bfloat16()
        .view(3, width)
    )
    ids = torch.tensor([[0, e - 1], [e - 1, 0], [0, e - 1]], device=x.device)
    weights = x.new_tensor([[0.2, 0.8], [0.5, 0.5], [0.7, 0.3]])
    return x, ids, weights
