# SPDX-License-Identifier: Apache-2.0
"""Softcapped SwiGLU on separate or split gate and up projections."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _gate(G, U, Y, N, D, SG, SU, cg, cu):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    row = i // D
    col = i % D
    g = tl.load(G + row * SG + col, i < N, 0.0).to(tl.float32)
    u = tl.load(U + row * SU + col, i < N, 0.0).to(tl.float32)
    a = libdevice.tanh(g / cg) * cg
    b = libdevice.tanh(u / cu) * cu
    tl.store(Y + i, a * tl.sigmoid(g) * b, i < N)


def capped_gate(layer, gate, up):
    if (
        torch.is_grad_enabled()
        or not gate.is_cuda
        or gate.ndim != 2
        or gate.shape != up.shape
        or gate.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or gate.device != up.device
        or gate.dtype != up.dtype
        or not gate.numel()
        or any(
            t.stride(1) != 1
            or not t.size(1) <= t.stride(0)
            or t.stride(0) * len(t) >= 2**31
            for t in (gate, up)
        )
        or layer.gate_softcap._forward_hooks
        or layer.up_softcap._forward_hooks
    ):
        return None
    with torch.cuda.device(gate.device):
        y = torch.empty_like(gate, memory_format=torch.contiguous_format)
        _gate[(triton.cdiv(gate.numel(), 256),)](
            gate.resolve_neg(),
            up.resolve_neg(),
            y,
            gate.numel(),
            gate.size(1),
            gate.stride(0),
            up.stride(0),
            layer.gate_softcap.softcap,
            layer.up_softcap.softcap,
        )
        return y


def probe(layer, device):
    if (
        device is None
        or set(layer._modules) != {"gate_softcap", "up_softcap"}
        or layer._parameters
        or layer._buffers
    ):
        return None
    for module in layer._modules.values():
        cap = getattr(module, "softcap", None)
        if (
            not isinstance(cap, float)
            or not 0 < cap < 1e6
            or module._parameters
            or module._buffers
            or module._modules
            or module._forward_pre_hooks
        ):
            return None
    x = torch.arange(512, device=device).float().view(2, -1)
    return (
        x.cos() * layer.gate_softcap.softcap * 3,
        x.sin() * layer.up_softcap.softcap * 2,
    )
