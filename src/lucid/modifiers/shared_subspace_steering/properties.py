# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
from __future__ import annotations

from dataclasses import dataclass

from torch import nn

WRITER_PATHS = (
    ("self_attn", "o_proj"),
    ("self_attn", "o_b_proj"),
    ("linear_attn", "out_proj"),
    ("self_attn", "out_proj"),
    ("conv", "out_proj"),
)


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


def linear_output(module, width):
    if (
        not isinstance(module, nn.Linear)
        or module.weight.is_meta
        or not module.weight.is_floating_point()
    ):
        raise ValueError("ARA requires a resident floating-point output projection")
    if module.out_features != width:
        raise ValueError("FFN and attention output widths differ")
    return module


@dataclass(frozen=True)
class FeedForward:
    output: nn.Module
    gate: nn.Module | None = None
    routed: nn.Module | None = None


def feed_forward(layer, attention):
    if getattr(layer, "raven_no_ffn", False):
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
