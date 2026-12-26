# SPDX-License-Identifier: Apache-2.0
"""Preserve the source safetensors layout for directly mapped dense writers."""

import shutil
from pathlib import Path

import torch

from lucid2.edit.safetensors_io import discover_weight_map, read_safetensors_header
from lucid2.infra.hub import _model_file, tokenizer_assets

from .layout import shard_paths


def save_dense(local, originals, stage):
    root = getattr(local, "model_path", None)
    if not root or not originals:
        return False
    root = Path(root)
    if (root / "pack.json").exists() or not (
        (root / "model.safetensors.index.json").is_file()
        or (root / "model.safetensors").is_file()
    ):
        return False

    from safetensors import safe_open

    _, mapping = discover_weight_map(root)
    shards = set(shard_paths(root, mapping))
    edits = {}
    for key, weight in local.model.named_parameters(remove_duplicate=False):
        if weight in originals:
            if key not in mapping:
                # Transformers may rename or fuse tensors on load.
                return False
            edits[key] = weight
    if len(edits) != len(originals) or set(edits.values()) != set(originals):
        return False

    patches = {}
    for key, weight in edits.items():
        if not torch.isfinite(weight).all():
            raise ValueError(f"Nonfinite dense writer {key}")
        path = root / mapping[key]
        with safe_open(path, framework="pt", device="cpu") as f:
            stock = f.get_tensor(key)
            if not stock.is_floating_point() or not torch.equal(
                stock.to(originals[weight].dtype), originals[weight].cpu()
            ):
                return False
            patches.setdefault(path, []).append((key, weight))

    stage.mkdir()
    files = shards | set(tokenizer_assets(root))
    files.update(
        path
        for path in root.iterdir()
        if path.is_file() and _model_file(Path(path.name))
    )
    for path in files:
        dest = stage / path.relative_to(root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        if path not in patches:
            continue
        header, offset = read_safetensors_header(dest)
        with (
            safe_open(path, framework="pt", device="cpu") as source,
            dest.open("r+b") as stream,
        ):
            for key, weight in patches[path]:
                stock = source.get_tensor(key)
                deployed = weight.detach().resolve_neg().cpu()
                data = deployed.to(stock.dtype).contiguous()
                if deployed.dtype != stock.dtype:
                    # A fused writer may only edit value rows. Preserve all
                    # unchanged source entries at their original precision.
                    data = torch.where(deployed == originals[weight].cpu(), stock, data)
                start, end = header[key]["data_offsets"]
                if data.nbytes != end - start or not torch.equal(
                    data.to(weight.dtype), deployed
                ):
                    raise ValueError(
                        f"Cannot represent scored writer in source dtype: {key}"
                    )
                stream.seek(offset + start)
                stream.write(memoryview(data.view(torch.uint8).numpy()))
    return True
