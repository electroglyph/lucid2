# SPDX-License-Identifier: Apache-2.0
"""Execution choices for NVFP4 linear layers."""

import os
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import nn

from .nvfp4_codec import pack, unpack


def blocked(scales):
    """cuBLAS 128-row by four-scale tiles, interleaving four 32-row groups."""
    m, k = scales.shape
    x = F.pad(scales.view(torch.uint8), (0, -k % 4, 0, -m % 128))
    return (
        x.reshape(x.size(0) // 128, 4, 32, x.size(1) // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .flatten()
        .view(torch.float8_e4m3fn)
    )


def quantize(x, unit):
    groups = x.float().reshape(len(x), -1, 16)
    scale = (groups.abs().amax(-1) / (6 * unit)).clamp(max=448).to(torch.float8_e4m3fn)
    divisor = scale.float() * unit
    values = groups / divisor.clamp_min(1e-30)[..., None]
    return pack(values.flatten(1)), scale


def matmul(a, b, sa, sb):
    dtype = torch.float4_e2m1fn_x2
    return torch._scaled_mm(
        a.view(dtype), b.view(dtype).T, sa, sb, out_dtype=torch.bfloat16
    )


@lru_cache(None)
def kernel_available(device):
    if (
        device.type != "cuda"
        or torch.version.hip
        or not hasattr(torch, "float4_e2m1fn_x2")
    ):
        return False
    try:
        with torch.no_grad():
            # Check lane order, swizzle and accumulation before enabling dispatch.
            x = torch.arange(128 * 64, device=device).view(128, 64)
            a = ((x * 13 + 3) % 256).byte()
            b = ((x * 7 + 1) % 256).byte()
            s = (torch.arange(128 * 8, device=device).view(128, 8) % 11 + 1).to(
                torch.float8_e4m3fn
            )
            z = blocked(s)
            actual = matmul(a, b, z, z)
            d = s.float().repeat_interleave(16, 1)
            ref = (unpack(a) * d) @ (unpack(b) * d).T
            return torch.allclose(
                actual.float(), ref.bfloat16().float(), rtol=0.01, atol=0.5
            )
    except (RuntimeError, TypeError, AttributeError, NotImplementedError):
        return False


class PackedLinear(nn.Linear):
    """Only editable projections retain a BF16 working parameter."""

    def __init__(
        self, linear, key, edits, codes, scales, unit, activation, editable, native
    ):
        nn.Module.__init__(self)
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.bias = linear.bias
        self.key, self.edits = key, edits
        self.native = native
        self.register_buffer("codes", codes)
        self.register_buffer("scales", scales)
        self.register_buffer("unit", unit.reshape(()).float())
        self.register_buffer("activation", activation.reshape(()).float())
        if native:
            self.register_buffer("swizzled", blocked(scales))
        if editable:
            self.weight = linear.weight

    def dense(self):
        if "weight" in self._parameters:
            return self.weight
        return (
            (
                unpack(self.codes).view(*self.scales.shape, 16)
                * (self.scales.float() * self.unit)[:, :, None]
            )
            .flatten(1)
            .bfloat16()
        )

    def forward(self, input):
        if not self.native or input.dtype != torch.bfloat16 or not input.numel():
            return F.linear(input, self.dense(), self.bias)
        x = input.reshape(-1, self.in_features)
        padded = F.pad(x, (0, 0, 0, -len(x) % 16))
        a, sa = quantize(padded, self.activation)
        codes = self.edits.get(self.key, self.codes)
        result = matmul(a, codes, blocked(sa), self.swizzled)[: len(x)]
        output = (result.float() * (self.activation * self.unit)).to(input.dtype)
        if input.requires_grad and torch.is_grad_enabled():
            # Straight-through input derivative for the gradient calibration pass.
            output = output + F.linear(x - x.detach(), self.dense())
        if self.bias is not None:
            output = output + self.bias
        return output.view(*input.shape[:-1], self.out_features)


def install(model, codec, device):
    from .engine import inventory
    from .layout import resolve_stack

    mode = os.environ.get("LUCID2_NVFP4", "auto").lower()
    if mode not in ("auto", "native", "packed", "bf16"):
        raise ValueError("LUCID2_NVFP4 must be auto, native, packed or bf16")
    native = mode in ("auto", "native") and kernel_available(device)
    if mode == "native" and not native:
        raise ValueError("Native NVFP4 matrix multiplication failed its hardware probe")
    writers = {
        m for group in inventory(resolve_stack(model)[1]).values() for m in group
    }
    # A supported recurrent value projection is an edit target too.
    from .properties import delta_writer, fused_delta_writer

    for module in model.modules():
        if fused_delta_writer(module):
            writers.add(module.in_proj_qkv)
        elif delta_writer(module):
            writers.add(module.v_proj)
    counts = {"native": 0, "packed": 0, "bf16": 0}
    codec.backends = {}
    keep = mode == "packed" or native
    if mode == "auto" and device.type == "cuda":
        size = sum(p.numel() * p.element_size() for p in model.parameters())
        keep = keep or size >= torch.cuda.mem_get_info(device)[0]
    for name, m in list(model.named_modules()):
        kind = codec.formats.get(name)
        if kind not in ("compressed", "modelopt"):
            continue
        use_native = (
            native
            and isinstance(m, nn.Linear)
            and m.in_features % 128 == 0
            and m.out_features % 16 == 0
        )
        backend = "bf16"
        if keep and type(m) is nn.Linear:
            key, codes, scales, g = codec.components(name, codec.get)
            unit = 1 / g if kind == "compressed" else g
            act_key = name + (
                ".input_global_scale" if kind == "compressed" else ".input_scale"
            )
            if act_key in codec.index:
                factor = codec.get(act_key)
                activation = 1 / factor if kind == "compressed" else factor
                if (
                    activation.numel() != 1
                    or not activation.isfinite().all()
                    or activation.item() <= 0
                ):
                    raise ValueError(f"Invalid NVFP4 input scale for {name}")
            else:
                use_native = False
                activation = torch.ones(1)
            new = PackedLinear(
                m,
                key,
                codec.edited,
                codes,
                scales,
                unit,
                activation,
                m in writers,
                use_native,
            )
            owner, _, leaf = name.rpartition(".")
            setattr(model.get_submodule(owner), leaf, new)
            backend = "native" if use_native else "packed"
        counts[backend] += 1
        codec.backends[name] = backend
    if mode == "native" and not counts["native"]:
        raise ValueError("No native NVFP4 linear layers qualify")
    print(
        "[lucid2] NVFP4 layers | " + " | ".join(f"{k} {v}" for k, v in counts.items()),
        flush=True,
    )
