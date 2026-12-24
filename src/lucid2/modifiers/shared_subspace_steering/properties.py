# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor, nn


def text_config(config):
    getter = getattr(config, "get_text_config", None)
    if callable(getter):
        return getter()
    return getattr(config, "text_config", None) or config


def stream_count(config):
    text = text_config(config)
    return max(
        getattr(text, key, 1) or 1
        for key in ("hc_count", "hc_mult", "raon_mhc_streams")
    )


def hybrid_convolution(config):
    kinds = getattr(text_config(config), "layer_types", None) or ()
    return "conv" in kinds and any("attention" in kind for kind in kinds)


def connection(layer, branch, index):
    # Long connections return (mixed, residual, injection). Short connections
    # put the injection first and may also expose a mixing matrix.
    found = None
    # Routed mHC returns (pre, post, residual). Only post injects the write.
    routed = "self_attn" if branch == "attn" else branch
    for name, slot in (
        (f"{branch}_hyper_connection", 2),
        (f"{branch}_hc", 0),
        (f"{routed}_raon_mhc", 1),
    ):
        module = getattr(layer, name, None)
        if module is None:
            continue
        if found or not isinstance(module, nn.Module):
            raise ValueError(f"Ambiguous S³ {branch} connection at layer {index}")
        found = module, slot
    return found


def attention_streams(model, modules):
    layers = model.get_layers()
    declared = stream_count(getattr(model.model, "config", None))
    connections = {
        i: spec for i in modules if (spec := connection(layers[i], "attn", i))
    }
    if declared > 1 and not connections:
        raise ValueError(
            f"Decoder advertises {declared} streams without supported attention injection"
        )
    if connections and len(connections) != len(modules):
        raise ValueError("Mixed attention stream layouts across S³ writers")
    return connections


def parallel(model):
    if hasattr(model, "get_layers"):
        return bool(attention_streams(model, model.writers))
    # Offline archives have no live decoder.
    return getattr(model, "parallel_streams", False)


def writer_input(args, kwargs):
    """Read a projection input without mistaking auxiliary tensors for activations."""
    value = args[0] if args else kwargs.get("input")
    if not isinstance(value, Tensor):
        raise ValueError("Expected a positional or named input tensor for the output writer")
    return value


def plain_linear(module):
    """Include subclasses that retain the standard dense linear operation."""
    return (
        isinstance(module, nn.Linear)
        and getattr(module.forward, "__func__", None) is nn.Linear.forward
        and type(module).__call__ is nn.Linear.__call__
        and module._parameters.get("weight") is module.weight
        and type(module.weight) is nn.Parameter
    )


def linear_output(module, width):
    # Checking a packed writer must not materialize its entire dense matrix.
    storage = getattr(module, "s3_storage", None)
    dtype = getattr(module, "s3_decoded_dtype", None)
    if isinstance(module, nn.Linear) and (storage is None or dtype is None):
        storage = module.weight
        dtype = storage.dtype
    if not isinstance(module, nn.Linear) or storage.is_meta or not dtype.is_floating_point:
        raise ValueError("S³ requires a resident floating-point output projection")
    if module.out_features != width:
        raise ValueError("FFN and attention output widths differ")
    return module


@dataclass(frozen=True)
class FeedForward:
    output: nn.Module
    gate: nn.Module | None = None
    routed: nn.Module | None = None


def feed_forward(layer, attention):
    if getattr(layer, "s3_no_ffn", False):
        return None
    mlp = getattr(layer, "mlp", None)
    for owner, name, shared in (
        (mlp, "down_proj", False),
        (getattr(mlp, "shared_expert", None), "down_proj", True),
        (getattr(mlp, "shared_experts", None), "down_proj", True),
        (getattr(layer, "feed_forward", None), "w2", False),
        (getattr(layer, "shared_mlp", None), "output_linear", True),
    ):
        writer = getattr(owner, name, None)
        if writer is None:
            continue
        output = linear_output(writer, attention.out_features)
        gate = getattr(mlp, "shared_expert_gate", None) if shared else None
        routed = getattr(mlp, "routed_output", None)
        if routed is not None:
            routed = linear_output(routed, attention.out_features)
            if routed.weight is output.weight:
                raise ValueError("Routed and shared writers must be independent")
        return FeedForward(output, gate, routed)
    return None


def delta_writer(module):
    """Value-first recurrence with separate write and erase gates."""
    if not callable(getattr(module, "_core", None)):
        return False
    if not all(
        isinstance(getattr(module, key, None), nn.Linear)
        for key in ("v_proj", "o_proj", "b_proj", "rda_w_proj")
    ):
        return False
    conv = getattr(getattr(module, "v_conv1d", None), "weight", None)
    return (
        isinstance(conv, nn.Parameter)
        and conv.ndim == 2
        and conv.shape[0] == module.v_proj.out_features
        and getattr(module.v_conv1d, "bias", None) is None
        and module.b_proj.out_features > 0
        and module.b_proj.in_features
        == module.rda_w_proj.in_features
        == module.v_proj.in_features
        and module.b_proj.out_features == module.rda_w_proj.out_features
        and module.v_proj.out_features == module.o_proj.in_features
        and module.v_proj.out_features % module.b_proj.out_features == 0
    )


def fused_delta_writer(module):
    """Grouped gated delta rule with contiguous Q, K, V and depthwise SiLU."""
    if not all(
        isinstance(getattr(module, name, None), nn.Linear)
        for name in ("in_proj_qkv", "in_proj_a", "in_proj_b", "out_proj")
    ):
        return False
    conv = getattr(module, "conv1d", None)
    dims = ("num_k_heads", "num_v_heads", "head_k_dim", "head_v_dim")
    sizes = [getattr(module, d, None) for d in dims]
    if not all(isinstance(n, int) and n > 0 for n in sizes):
        return False
    k, v, key_dim, value_dim = sizes
    keys, values = k * key_dim, v * value_dim
    width = keys * 2 + values
    return (
        v % k == 0
        and getattr(module, "activation", None) in ("silu", "swish")
        and isinstance(conv, nn.Conv1d)
        and conv.in_channels == conv.out_channels == conv.groups == width
        and conv.bias is None
        and conv.stride == conv.dilation == (1,)
        and module.in_proj_qkv.out_features == width
        and module.out_proj.in_features == values
        and module.in_proj_a.out_features == module.in_proj_b.out_features == v
        and module.in_proj_a.in_features
        == module.in_proj_b.in_features
        == module.in_proj_qkv.in_features
        and all(
            getattr(getattr(module, name, None), "shape", None) == (v,)
            for name in ("A_log", "dt_bias")
        )
    )


def _memory_layout_supported(module):
    # Match the branches used for capture and deployment. A partial fused
    # layout must never qualify on the strength of a separate value path.
    value = getattr(module, "recurrent_value", None)
    if hasattr(module, "in_proj_qkv"):
        return value is None and fused_delta_writer(module)
    if value is None:
        return delta_writer(module)
    conv = getattr(module, "convolution", None)
    return (
        isinstance(value, nn.Linear)
        and value is getattr(module, "wv", None)
        and isinstance(getattr(module, "o_proj", None), nn.Linear)
        and isinstance(conv, Tensor)
        and conv.ndim == 2
        and conv.size(0) >= value.out_features
        and conv.size(1) > 0
    )


def recurrent_output(layer, writer):
    """Classify an active attention output independently of memory-edit eligibility."""
    return any(
        writer in owner.children() and _memory_layout_supported(owner)
        for owner in layer.modules()
    )


def delta_writers(model):
    found = {}
    if not callable(getattr(model, "batch", None)):
        return found
    for i, layer in enumerate(model.get_layers()):
        for name in ("self_attn", "linear_attn"):
            module = getattr(layer, name, None)
            if _memory_layout_supported(module):
                found[i] = module
                break
    return found
