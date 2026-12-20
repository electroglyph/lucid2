# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
import json
from types import SimpleNamespace as NS

import pytest

from lucid2.capture.hf_loader import find_decoder_layers
from lucid2.modifiers.shared_subspace_steering.layout import (
    STACKS,
    checkpoint_writers,
    resolve_stack,
)
from lucid2.search.runner import checkpoint_id


@pytest.mark.parametrize("path", STACKS)
def test_live_and_offline_inventory_agree_for_renamed_mixed_stack(path):
    model = NS()
    root = model
    for name in path.split(".")[:-1]:
        setattr(root, name, NS())
        root = getattr(root, name)
    layers = [NS(), NS(), NS()]
    setattr(root, path.split(".")[-1], layers)
    assert find_decoder_layers(model) is layers
    assert resolve_stack(model)[0] is root
    names = ["self_attn.o_proj", "conv.out_proj", "linear_attn.out_proj"]
    keys = {i: f"{path}.{i}.{k}.weight" for i, k in enumerate(names)}
    cfg = {"text_config": {"num_hidden_layers": 3, "model_type": "new-name"}}
    assert checkpoint_writers(cfg, set(keys.values())) == keys
    keys[1] = f"{path}.1.self_attn.o_b_proj.weight"
    cfg["text_config"]["model_type"] = "unknown"
    assert checkpoint_writers(cfg, set(keys.values())) == keys


def test_offline_layout_rejects_ambiguous_and_missing_outputs():
    cfg = {"num_hidden_layers": 2, "layer_types": ["conv", "full_attention"]}
    keys = {"model.layers.1.self_attn.o_proj.weight"}
    assert set(checkpoint_writers(cfg, keys)) == {1}
    with pytest.raises(ValueError, match="Ambiguous"):
        checkpoint_writers(cfg, keys | {"model.layers.1.conv.out_proj.weight"})
    with pytest.raises(ValueError, match="one compatible"):
        checkpoint_writers(
            cfg, keys | {"language_model.layers.1.self_attn.o_proj.weight"}
        )
    with pytest.raises(ValueError, match="Missing"):
        checkpoint_writers(cfg, {"model.layers.0.conv.out_proj.weight"})


def test_nested_shards_and_templates_invalidate_resume(tmp_path):
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"w": "nested/a.safetensors"}}))
    with pytest.raises(FileNotFoundError):
        checkpoint_id(tmp_path)
    shard = tmp_path / "nested/a.safetensors"
    shard.parent.mkdir()
    shard.write_bytes(b"before")
    first = checkpoint_id(tmp_path)
    shard.write_bytes(b"after")
    second = checkpoint_id(tmp_path)
    assert first != second
    (tmp_path / "chat_templates").mkdir()
    (tmp_path / "chat_templates/default.jinja").write_text("changed")
    assert checkpoint_id(tmp_path) != second
    index.write_text(json.dumps({"weight_map": {"w": "../elsewhere"}}))
    with pytest.raises(ValueError, match="shard"):
        checkpoint_id(tmp_path)
