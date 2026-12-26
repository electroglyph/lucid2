# SPDX-License-Identifier: Apache-2.0
"""Emulate declared activation and KV grids using floating-point compute."""

import re
from collections import Counter
from functools import partial

import torch

from .q4_linear import FractionalLinear


def _rounded(x, values):
    # Preserve the gradient of the frozen linear approximation during fitting.
    y = values.to(x.dtype)
    return y + (x - x.detach()) if x.requires_grad else y


def _activation(module, args, kwargs):
    # Register before calibration hooks so they see the inputs used by matmul.
    x = args[0] if args else kwargs["input"]
    if (
        module.fused_q4 and x.is_cuda and x.dtype == torch.bfloat16
        and x.is_contiguous() and not x.is_neg() and x.numel() and 0 < x.size(-1) <= 32768
    ):
        from .q4_fused import activate

        y = _rounded(x, activate(x.detach()))
        return ((y,), kwargs) if args else (args, dict(kwargs, input=y))
    # Large prefill batches can have very wide FFN activations.
    tokens = x.detach().reshape(-1, x.size(-1))
    output = torch.empty_like(tokens)
    step = max(1, (4 << 20) // x.size(-1))
    for start in range(0, len(tokens), step):
        data = tokens[start : start + step].float()
        scale = (data.abs().amax(-1, keepdim=True) / 127).clamp_min_(2**-24).half().float()
        values = (data / scale).round_().clamp_(-127, 127).mul_(scale)
        output[start : start + step].copy_(values)
    y = _rounded(x, output.view_as(x))
    return ((y,), kwargs) if args else (args, dict(kwargs, input=y))


def _kv(x, group):
    data = x.detach().float().unflatten(-1, (-1, group))
    low, high = torch.aminmax(data, dim=-1, keepdim=True)
    span = torch.where(high > low, high - low, high.abs())
    scale = (span / 15).clamp_min_(2**-24).half().float()
    offset = (low / scale).half().float()
    codes = (data / scale - offset).round_().clamp_(0, 15)
    return _rounded(x, ((codes + offset) * scale).flatten(-2))


def _kv_hook(module, args, out, *, group, heads=None):
    if heads is not None:
        # A shared Q/K norm is called separately on [batch, heads, tokens, dim].
        query, key, dim = heads
        if out.ndim != 4 or out.size(-1) != dim or out.size(1) not in (query, key):
            raise ValueError("Cannot distinguish query and key normalization")
        if out.size(1) == query:
            return out
    return _kv(out, group)


def _inputs(model, spec):
    required = {
        "format": "int8",
        "granularity": "dynamic_per_token",
        "symmetry": "symmetric",
        "scale_dtype": "float16",
        "rounding": "rtne",
        "clamp_range": [-127, 127],
    }
    if any(spec.get(k) != v for k, v in required.items()):
        raise ValueError("Unsupported dynamic activation quantization")
    entries = spec.get("quantized_modules")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Invalid activation module list")
    names = set()
    for entry in entries:
        # The recipe can append placement notes after the input selector.
        match = re.fullmatch(
            r"([\w.]+)(?:\{([\w, ]+)\})?(?:\s+inputs?(?:\s+\(.*\))?)?",
            entry.strip() if isinstance(entry, str) else "",
        )
        if not match:
            raise ValueError("Invalid activation module list")
        prefix, children = match.groups()
        if children:
            names.update(prefix + child.strip() for child in children.split(","))
        else:
            names.add(prefix)
    targets, found = [], set()
    for name, module in model.named_modules(remove_duplicate=False):
        matches = {n for n in names if name == n or name.endswith("." + n)}
        if matches:
            if not isinstance(module, FractionalLinear):
                raise ValueError(f"Unsupported quantized activation module {name}")
            targets.append(module)
            found.update(matches)
    if not names or names != found:
        raise ValueError("Unresolved quantized activation modules")
    return targets


def _cache(model, spec):
    group = spec.get("group_size")
    indices = spec.get("layer_indices")
    placement = re.fullmatch(r"post (\w+) for K;\s*post (\w+) for V", str(spec.get("placement")))
    if (
        spec.get("format") != "fractional_q4"
        or spec.get("bits") != 4
        or not re.fullmatch(r"head_dim(?: \(per token, per KV head\))?", str(spec.get("axis")))
        or not placement
        or type(group) is not int
        or group <= 0
        or not isinstance(indices, list)
        or not all(type(i) is int and i >= 0 for i in indices)
        or len(set(indices)) != len(indices)
    ):
        raise ValueError("Unsupported fractional KV grid or placement")
    key_site, value_site = placement.groups()
    sites = {}
    for attn in model.modules():
        i = getattr(attn, "layer_idx", None)
        value = getattr(attn, value_site, None)
        if i not in indices or not isinstance(value, FractionalLinear):
            continue
        dim = getattr(attn, "head_dim", 0)
        norm = getattr(attn, key_site, None)
        q = getattr(attn, "q_proj", None)
        k = getattr(attn, "k_proj", None)
        if (
            i in sites
            or getattr(attn, "is_local_attention", False)
            or not isinstance(norm, torch.nn.Module)
            or type(dim) is not int
            or dim <= 0
            or dim % group
            or not isinstance(q, FractionalLinear)
            or not isinstance(k, FractionalLinear)
            or q.out_features % dim
            or k.out_features % dim
            or not k.out_features
            or q.out_features % k.out_features
            or k.out_features != value.out_features
            or value is not getattr(attn, "v_proj", None)
            or key_site not in ("k_norm", "qk_norm", "k_proj")
        ):
            raise ValueError("Unsupported fractional KV attention layout")
        heads = None
        if key_site == "qk_norm":
            if q.out_features == k.out_features:
                raise ValueError("Cannot distinguish queries from keys on a shared norm")
            heads = q.out_features // dim, k.out_features // dim, dim
        sites[i] = [
            (norm, partial(_kv_hook, group=group, heads=heads)),
            (value, partial(_kv_hook, group=group)),
        ]
    if set(sites) != set(indices):
        raise ValueError("Missing fractional KV attention layers")
    hooks = [site for pair in sites.values() for site in pair]
    return hooks


def install(model, spec):
    """Validate the entire recipe before changing any forward behavior."""
    if not isinstance(spec, dict) or any(
        key in spec and not isinstance(spec[key], dict) for key in ("activations", "kv_cache")
    ):
        raise ValueError("Invalid activation or KV quantization specification")
    targets = _inputs(model, spec["activations"]) if "activations" in spec else []
    sites = _cache(model, spec["kv_cache"]) if "kv_cache" in spec else []
    # A hook on an aliased submodule would also round calls in unselected
    # layers. Include aliases outside the declared layer set in this check.
    uses = Counter(m for _, m in model.named_modules(remove_duplicate=False))
    if any(uses[m] != 1 for m in targets) or any(uses[m] != 1 for m, _ in sites):
        raise ValueError("Ambiguous shared activation or KV quantization site")
    for module in targets:
        module.register_forward_pre_hook(_activation, with_kwargs=True)
    for module, hook in sites:
        module.register_forward_hook(hook)
