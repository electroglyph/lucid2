# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Compare source and staged checkpoint layouts without hashing edited values."""

import hashlib
import json
from pathlib import Path

WEIGHTS = (".safetensors", ".gguf", ".bin")
INDEXES = (".safetensors.index.json", ".bin.index.json")
PACKING = (
    "params.json",
    "pack.json",
    "hf_quant_config.json",
    "quantization_config.json",
    "packed_quant_config.json",
    "qat_quantization_spec.json",
)


def _layout(path):
    if path.suffix == ".gguf":
        from lucid2.edit.gguf_io import read_gguf_header

        header = read_gguf_header(path, require_sizes=True)
        return {
            "version": header.version,
            "alignment": header.alignment,
            "file_type": header.kv.get("general.file_type"),
            "quantization": header.kv.get("general.quantization_version"),
            "size": path.stat().st_size,
            "tensors": {
                k: (v.qtype, v.ne, v.offset) for k, v in header.tensors.items()
            },
        }
    if path.suffix == ".bin":
        import torch

        state = torch.load(path, map_location="meta", weights_only=True)
        return {k: (str(v.dtype), tuple(v.shape)) for k, v in state.items()}
    from lucid2.edit.safetensors_io import read_safetensors_header

    header, _ = read_safetensors_header(path)
    result = {}
    for k, v in header.items():
        if k != "__metadata__":
            a, b = v["data_offsets"]
            result[k] = (v["dtype"], v["shape"], b - a)
    if not result:
        raise ValueError(f"Empty safetensors shard: {path.name}")
    return result


def fingerprint(source):
    """Include shard assignments, tensor names, shapes, types and packing metadata."""
    source = Path(source).expanduser()
    metadata = {}
    if source.is_file():
        root = source.parent
        files = {source.name}
    else:
        root = source
        files = {p.name for p in root.iterdir() if p.name.endswith(WEIGHTS)}
        for p in root.iterdir():
            if p.name.endswith(INDEXES):
                from lucid2.edit.safetensors_io import read_weight_index

                mapping = read_weight_index(p)
                metadata[p.name] = mapping
                files.update(mapping.values())
            elif p.name in PACKING:
                metadata[p.name] = json.loads(p.read_text())
            elif p.name == "config.json":
                config = json.loads(p.read_text())
                for key in ("quantization_config", "compression_config"):
                    if config.get(key) is not None:
                        metadata[key] = config[key]
        if "pack.json" in metadata:
            files.update(metadata["pack.json"]["files"])
    if not files or len({Path(f).suffix for f in files}) != 1:
        raise ValueError("Missing or mixed checkpoint weight formats")
    layouts = {}
    for name in sorted(files):
        if (
            Path(name).is_absolute()
            or ".." in Path(name).parts
            or not name.endswith(WEIGHTS)
        ):
            raise ValueError(f"Invalid weight shard: {name}")
        # A standalone GGUF is conventionally renamed model.gguf on export.
        key = "model.gguf" if len(files) == 1 and name.endswith(".gguf") else name
        layouts[key] = _layout(root / name)
    for index, mapping in metadata.items():
        if index.endswith(INDEXES):
            for tensor, shard in mapping.items():
                if tensor not in layouts.get(shard, {}):
                    raise ValueError(
                        f"Weight index {index} assigns {tensor} to the wrong shard: {shard}"
                    )
    payload = json.dumps([metadata, layouts], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def verify_staged(source, stage, original):
    root = source.parent if source.is_file() else source
    manifest = root / "s3.json"
    expected = None
    if (
        manifest.is_file()
        and not manifest.is_symlink()
        and (root == source or source.name == "model.gguf")
    ):
        expected = json.loads(manifest.read_text()).get("source_weight_format")
    if original is not None:
        fmt = fingerprint(original)
        if expected and fmt != expected:
            raise ValueError(
                "Supplied source weight format differs from the recorded original"
            )
        expected = fmt
    if not expected:
        raise ValueError(
            "No recorded source weight format. Supply the original checkpoint with --source or source_model=."
        )
    if fingerprint(stage) != expected:
        raise ValueError(
            "Staged weight format differs from the original checkpoint. Upload cancelled."
        )
