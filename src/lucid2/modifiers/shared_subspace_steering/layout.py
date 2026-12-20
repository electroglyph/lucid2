# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
# Copyright (C) 2025-2026 Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
"""Shared paths for live and offline decoder inspection without importing Torch."""

from pathlib import Path

STACKS = (
    "model.language_model.layers",
    "model.language_model.model.layers",
    "language_model.model.layers",
    "language_model.layers",
    "model.layers",
    "model.llm.layers",
    "backbone.layers",
    "gpt_neox.layers",
    "transformer.encoder.layers",
    "transformer.h",
    "layers",
)

WRITER_PATHS = (
    ("self_attn", "o_proj"),
    ("attn", "wo_ud"),
    ("self_attn", "o_b_proj"),
    ("linear_attn", "out_proj"),
    ("self_attn", "out_proj"),
    ("conv", "out_proj"),
)


def resolve_stack(model):
    for path in STACKS:
        owner = model
        parts = path.split(".")
        try:
            for name in parts[:-1]:
                owner = getattr(owner, name)
            layers = getattr(owner, parts[-1])
        except AttributeError:
            continue
        if layers is not None:
            return owner, layers
    raise RuntimeError(
        "Could not locate decoder layers module list on Hugging Face model"
    )


def checkpoint_writers(config, keys):
    """Identify actual weight names, retaining gaps in non-attention blocks."""
    text = config.get("text_config") or config
    depth = text.get("num_hidden_layers")
    kinds = text.get("layer_types")
    if type(depth) is not int or depth < 1 or (kinds and len(kinds) != depth):
        raise ValueError("Invalid decoder depth or layer types")
    layouts = []
    for stack in STACKS:
        records = {}
        for i in range(depth):
            candidates = [
                f"{stack}.{i}.{parent}.{child}.weight" for parent, child in WRITER_PATHS
            ]
            hits = [name for name in candidates if name in keys]
            if len(hits) > 1:
                raise ValueError(f"Ambiguous writer at {stack}.{i}")
            if hits:
                records[i] = hits[0]
        if records:
            layouts.append(records)
    if len(layouts) != 1:
        raise ValueError(
            "Expected one compatible text decoder with independent output writers"
        )
    result = layouts[0]
    for i in range(depth):
        if i not in result and (not kinds or "attention" in kinds[i]):
            raise ValueError(f"Missing attention output at layer {i}")
    return result


def shard_paths(root, mapping):
    """Reject broken indexes before allocating weights. Hub snapshots may use symlinks."""
    for name in sorted(set(mapping.values())):
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"Invalid weight shard path {name}")
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(path)
        yield path
