# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Compare source and staged checkpoint layouts without hashing edited values."""

import hashlib
import json
from pathlib import Path

from lucid2.edit.safetensors_io import _unique_keys

from . import ternary

WEIGHTS = (".safetensors", ".gguf", ".bin", ".st")
INDEXES = (".safetensors.index.json", ".bin.index.json")
PACKING = (
    "params.json",
    "pack.json",
    "hf_quant_config.json",
    "quantization_config.json",
    "packed_quant_config.json",
    "qat_quantization_spec.json",
)


def _quantization(data):
    """Retain the location of packing settings in nested model configs."""
    if isinstance(data, list):
        items = [_quantization(v) for v in data]
        return items if any(items) else {}
    result = {}
    if isinstance(data, dict):
        for key, value in data.items():
            if key in (
                "quantization_config",
                "compression_config",
                "quantization",
                "quant_method",
            ):
                if value is not None:
                    result[key] = value
            elif isinstance(value, (dict, list)) and (child := _quantization(value)):
                result.setdefault("nested", {})[key] = child
    return result


def packed_lookup_bytes(rows, width):
    """Five trits per byte, followed by one FP16 scale per row."""
    if not all(type(n) is int and n > 0 for n in (rows, width)):
        raise ValueError("Invalid lookup shape")
    return (rows * width + 4) // 5 + 2 * rows


def checkpoint_path(source):
    """Select a standalone GGUF without resolving its name to a Hub blob ID."""
    path = Path(source).expanduser()
    if path.suffix.lower() == ".gguf" and path.is_file():
        return path.parent.resolve() / path.name
    path = path.resolve()
    if not path.is_dir():
        return path
    candidates = []
    for entry in path.iterdir():
        if entry.name == "pack.json" or entry.name.endswith(INDEXES) or (
            entry.suffix in WEIGHTS and entry.suffix != ".gguf"
        ):
            return path
        if entry.suffix.lower() == ".gguf" and entry.is_file():
            candidates.append(entry)
    if len(candidates) > 1:
        raise ValueError("Multiple GGUF files found. Specify a single supported local .gguf file.")
    return candidates[0] if candidates else path


def _layout(path):
    if path.suffix.lower() == ".gguf":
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
    if packing := _quantization(header.get("__metadata__")):
        result["__metadata__"] = packing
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
                from lucid2.edit.safetensors_io import read_weight_manifest

                index = read_weight_manifest(p)
                mapping = index["weight_map"]
                if packing := _quantization(index.get("metadata")):
                    metadata[p.name + ".metadata"] = packing
                metadata[p.name] = mapping
                files.update(mapping.values())
            elif p.name in PACKING:
                metadata[p.name] = json.loads(p.read_text(), object_pairs_hook=_unique_keys)
            elif p.name == "config.json":
                config = json.loads(p.read_text(), object_pairs_hook=_unique_keys)
                metadata.update(_quantization(config))
        if "pack.json" in metadata:
            pack = metadata["pack.json"]
            declared = ternary.packed_files(pack)
            if ternary.layer_archive(pack) and files != declared:
                raise ValueError("Invalid ternary shard set")
            files.update(declared)
            if "lookup_shape" in pack:
                size = packed_lookup_bytes(*pack["lookup_shape"])
                for name in pack.get("lookup", {}).values():
                    if Path(name).is_absolute() or ".." in Path(name).parts:
                        raise ValueError(f"Invalid lookup path: {name}")
                    if (root / name).stat().st_size != size:
                        raise ValueError(f"Invalid lookup shard size: {name}")
    if any(name.endswith(".st") for name in files) and not ternary.supports(root):
        raise ValueError("Unrecognized .st checkpoint format")
    if not files or len({Path(f).suffix for f in files}) != 1:
        raise ValueError("Missing or mixed checkpoint weight formats")
    layouts = {}
    for name in sorted(files):
        if (
            Path(name).is_absolute()
            or ".." in Path(name).parts
            or not (name.endswith(WEIGHTS) or name.lower().endswith(".gguf"))
        ):
            raise ValueError(f"Invalid weight shard: {name}")
        # A standalone GGUF is conventionally renamed model.gguf on export.
        key = "model.gguf" if len(files) == 1 and name.lower().endswith(".gguf") else name
        layouts[key] = _layout(root / name)
    for index, mapping in metadata.items():
        if index.endswith(INDEXES):
            for tensor, shard in mapping.items():
                if tensor == "__metadata__" or tensor not in layouts.get(shard, {}):
                    raise ValueError(
                        f"Weight index {index} assigns {tensor} to the wrong shard: {shard}"
                    )
            for shard in set(mapping.values()):
                for tensor in layouts[shard]:
                    if tensor != "__metadata__" and mapping.get(tensor) != shard:
                        raise ValueError(
                            f"Weight index {index} does not account for {tensor} in {shard}"
                        )
    if (
        "pack.json" not in metadata and not any(k.endswith(INDEXES) for k in metadata)
        and all(name.endswith(".safetensors") for name in layouts)
    ):
        seen = set()
        for layout in layouts.values():
            names = layout.keys() - {"__metadata__"}
            if duplicate := seen.intersection(names):
                raise ValueError(f"Duplicate unindexed weight: {min(duplicate)}")
            seen.update(names)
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
        fmt = fingerprint(checkpoint_path(original))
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


def packed_identity(path):
    """Verify all checksummed files before loading or publishing a packed archive."""
    if ternary.layer_archive(json.loads((path / "pack.json").read_bytes())):
        digest = ternary.verify(path)
        if not ternary.supports(path):
            raise ValueError("Unsupported rotated archive layout")
        return digest

    checks = (path / "SHA256SUMS").read_bytes()
    names = set()
    for entry in checks.decode().splitlines():
        expected, name = entry.split("  ", 1)
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Invalid archive path")
        if name in names:
            raise ValueError(f"Duplicate packed checksum for {name}")
        names.add(name)
        if ternary.checksum(path / name) != expected:
            raise ValueError(f"Invalid packed checksum for {name}")
    meta = json.loads((path / "pack.json").read_bytes())
    required = {"pack.json", *ternary.packed_files(meta), *meta.get("lookup", {}).values()}
    if missing := required - names:
        raise ValueError(f"Missing packed checksums for {sorted(missing)}")
    return hashlib.sha256(checks).hexdigest()
