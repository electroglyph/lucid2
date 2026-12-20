# SPDX-License-Identifier: Apache-2.0
"""Frozen block-scaled expert banks paired with ordinary floating-point writers."""

from functools import partial

import torch
from torch import nn

from .nvfp4_codec import unpack


class Bank(nn.Module):
    def __init__(self, codes, scale, amax=None, denominator=None, *, interleaved=False):
        super().__init__()
        if codes.ndim != 3 or scale.ndim != 3 or not all(codes.shape):
            raise ValueError("Expected a stacked expert matrix")
        e, n, k = codes.shape
        self.fp4 = amax is not None
        self.interleaved = interleaved
        if self.fp4:
            if (
                codes.dtype != torch.uint8
                or scale.dtype != torch.float8_e4m3fn
                or k % 8
                or scale.shape != (e, n, k // 8)
                or amax.shape != (e,)
                or denominator is None
                or denominator.numel() not in (1, e)
                or not (denominator > 0).all()
            ):
                raise ValueError("Unsupported NVFP4 expert scales")
            factor = amax.float() / denominator.reshape(-1).float()
            if not factor.isfinite().all() or (factor < 0).any():
                raise ValueError("Invalid NVFP4 expert factor")
            k *= 2
        else:
            if (
                codes.dtype != torch.float8_e4m3fn
                or scale.dtype != torch.uint8
                or k % 32
                or scale.shape != (e, n, k // 32)
                or denominator is not None
            ):
                raise ValueError("Unsupported MXFP8 expert scales")
            factor = None
        if interleaved and n % 2:
            raise ValueError("Unpaired expert lanes")
        self.shape = (e, n, k)
        self.register_buffer("codes", codes.view(torch.uint8).contiguous())
        self.register_buffer("scale", scale.view(torch.uint8).contiguous())
        self.register_buffer("factor", factor)
        # The byte table works on devices without native E4M3 instructions.
        self.register_buffer(
            "lut",
            torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float(),
        )

    def __getitem__(self, index):
        q, s = self.codes[index], self.scale[index]
        if self.fp4:
            v = unpack(q).view(*s.shape, 16) * self.lut[s.long()][..., None]
            v = v * self.factor[index]
        else:
            v = self.lut[q.long()].view(*s.shape, 32) * torch.exp2(
                s.float()[..., None] - 127
            )
        dense = v.flatten(-2).bfloat16()
        if self.interleaved:
            dense = dense.unflatten(0, (-1, 2)).transpose(0, 1).reshape_as(dense)
        return dense


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bank, route):
        from .bank_kernel import project

        ctx.bank = bank
        ctx.route = route
        return project(x, bank, route, False)

    @staticmethod
    def backward(ctx, grad):
        from .bank_kernel import project

        return project(grad, ctx.bank, ctx.route, True), None, None


class FrozenExperts(nn.Module):
    """Use the original activation, preserving any independent gate and up softcaps."""

    def __init__(self, module, gate, down):
        super().__init__()
        if (
            gate.shape != (down.shape[0], 2 * down.shape[2], down.shape[1])
            or module.num_experts != gate.shape[0]
        ):
            raise ValueError("Incompatible expert banks")
        self.gate = gate
        self.down = down
        self.num_experts = module.num_experts
        self.act_fn = module.act_fn
        self.apply_gate = module._apply_gate
        self.fast = False
        if gate.shape[2] % 64 == down.shape[2] % 64 == 0:
            try:
                from torch.utils._triton import has_triton

                self.fast = has_triton()
            except (ImportError, OSError):
                pass

    def forward(self, hidden_states, top_k_index, top_k_weights):
        x, ids, weights = hidden_states, top_k_index, top_k_weights
        if (
            x.ndim != 2
            or ids.ndim != 2
            or ids.shape != weights.shape
            or len(x) != len(ids)
            or x.shape[1] != self.gate.shape[-1]
            or ids.dtype not in (torch.long, torch.int32)
        ):
            raise ValueError("Invalid expert routing layout")
        if not (
            self.fast
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and ids.numel()
            and self.num_experts + ids.numel() // 16 <= 65535
        ):
            return self.eager(x, ids, weights)
        from .mxfp4 import routing

        route = routing(ids, self.num_experts)
        repeated = x.repeat_interleave(ids.size(1), dim=0)
        pair = _Projection.apply(repeated, self.gate, route)
        values = _Projection.apply(self.apply_gate(pair), self.down, route)
        if not torch.is_grad_enabled():
            from .bank_kernel import combine

            result = combine(values, weights, ids)
            if result is not None:
                return result
        parts = values.view(*ids.shape, -1) * weights[..., None]
        # Eager execution accumulates in increasing expert order.
        order = ids.argsort(dim=1, stable=True)
        parts = parts.gather(1, order[..., None].expand_as(parts))
        out = torch.zeros_like(x, dtype=torch.float32)
        for part in parts.unbind(1):
            out.add_(part)
        return out.to(x.dtype)

    def eager(self, x, ids, weights):
        result = torch.zeros_like(x, dtype=torch.float32)
        for e in ids.unique(sorted=True).tolist():
            if e == self.num_experts:
                continue
            slots, tokens = torch.where(ids.T == e)
            pair = nn.functional.linear(x[tokens], self.gate[e].to(x))
            value = nn.functional.linear(self.apply_gate(pair), self.down[e].to(x))
            result.index_add_(0, tokens, (value * weights[tokens, slots, None]).float())
        return result.to(x.dtype)


def verify_conversion(op, parts, interleaved):
    """Check lane order and block scaling against the installed native converter."""
    codes, scale, amax, denominator = parts
    sample = [
        codes[:1, :4, :32],
        scale[:1, :4, : 4 if amax is not None else 1],
        amax[:1] if amax is not None else None,
        denominator.reshape(-1)[:1] if denominator is not None else None,
    ]
    bank = Bank(*sample, interleaved=interleaved)
    keys = op.source_patterns
    if len(keys) != 4 or not op.operations:
        raise ValueError("Unknown block scaling conversion")
    data = {k: v for k, v in zip(keys, sample) if v is not None}
    converted = op.operations[0].convert(data, keys, ["out"])
    for transformation in op.operations[1:]:
        converted = transformation.convert(converted, ["out"], ["out"])
    if not torch.equal(converted["out"][0], bank[0]):
        raise ValueError("Expert layout disagrees with the installed converter")


def load_banks(codec, cls, cfg, options):
    """Let the installed Transformers conversion map resolve modules and lane order."""
    from transformers.conversion_mapping import get_model_conversion_mapping
    from transformers.core_model_loading import (
        Interleave,
        WeightConverter,
        WeightRenaming,
        rename_source_key,
    )

    with torch.device("meta"):
        skeleton = cls(cfg)
    mapping = get_model_conversion_mapping(skeleton)
    converters = [op for op in mapping if isinstance(op, WeightConverter)]
    renames = [
        op
        for op in mapping
        if isinstance(op, WeightRenaming) and not isinstance(op, WeightConverter)
    ]

    def resolve(key):
        return rename_source_key(key, renames, converters)

    state, banks, sources = {}, {}, {}
    frozen = set()
    for key in codec.index:
        if not key.endswith("_weight") or key + "_scale" not in codec.index:
            continue
        target, pattern = resolve(key)
        path, _, projection = target.rpartition(".")
        if projection not in ("gate_up_proj", "down_proj"):
            raise ValueError(f"Unsupported expert projection {key}")
        ops = [v for v in converters if pattern in v.source_patterns]
        if len(ops) != 1:
            raise ValueError(f"Ambiguous expert conversion for {key}")
        extra = ops[0].operations[1:]
        if extra and not (
            len(extra) == 1
            and isinstance(extra[0], Interleave)
            and extra[0].dim == 1
            and not extra[0].inverse
        ):
            raise ValueError(f"Unknown expert lane order for {key}")
        parts = []
        for suffix in ("", "_scale", "_amax", "_outer_scale_denominator"):
            name = key + suffix
            if name in codec.index:
                frozen.add(name)
                parts.append(codec.get(name))
            else:
                parts.append(None)
        bank = Bank(*parts, interleaved=bool(extra))
        verify_conversion(ops[0], parts, bool(extra))
        if bank.shape != skeleton.get_parameter(target).shape or target in state:
            raise ValueError(f"Mismatched expert shape or duplicate bank for {key}")
        banks.setdefault(path, {})[projection] = bank
        # Zero-stride placeholders prevent allocation and initialization of
        # dense experts. They are removed before the model can be used.
        state[target] = torch.zeros((), dtype=torch.bfloat16).expand(bank.shape)
    for key in codec.index:
        if key in frozen:
            continue
        state[key] = codec.get(key)
        target, pattern = resolve(key)
        if pattern is None and target.endswith(".weight"):
            if target in sources:
                raise ValueError(f"Ambiguous source for {target}")
            sources[target] = key
    if not banks:
        raise ValueError("No compatible block-scaled expert banks")
    model, info = cls.from_pretrained(
        None,
        config=cfg,
        state_dict=state,
        output_loading_info=True,
        **{**options, "device_map": "cpu", "dtype": torch.bfloat16},
    )
    if any(
        info.get(k)
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError(f"Incomplete packed model load: {str(info)[:500]}")
    for path, pair in banks.items():
        module = model.get_submodule(path)
        if set(pair) != {"gate_up_proj", "down_proj"} or not hasattr(
            module, "_apply_gate"
        ):
            raise ValueError(f"Unsupported gated expert structure at {path}")
        replacement = FrozenExperts(module, pair["gate_up_proj"], pair["down_proj"])
        model.set_submodule(path, replacement)
    from .engine import inventory
    from .layout import resolve_stack

    names = {module: name for name, module in model.named_modules()}
    for writers in inventory(resolve_stack(model)[1]).values():
        for writer in writers:
            name = names[writer]
            key = sources.get(name + ".weight")
            if key is None or not torch.equal(codec.get(key), writer.weight):
                raise ValueError(f"Source mapping mismatch for writer {name}")
            codec.storage[name] = key
            codec.formats[name] = "dense"
            writer.s3_project = partial(codec.project, name)
    codec.storage_version = "frozen-banks-v1"
    model.s3_codec = codec
    return model.to(options["device_map"])
