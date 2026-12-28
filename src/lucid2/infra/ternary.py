# SPDX-License-Identifier: Apache-2.0
"""Manifest and shard rules for rotated ternary text archives."""

import hashlib
import json
import re
from pathlib import Path

# Never copy arbitrary files from a checksum list into a public export.
ASSETS = {
    "pack.json",
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "LICENSE",
    "LICENSE-NAL.txt",
    "LICENSE-NCL.txt",
    "USAGE_POLICY.md",
    "codec.py",
    "unpack.py",
    "chat.py",
    "fa.py",
    "packed_ops.py",
    "streaming.py",
}


def assets(root):
    """Include named MLX entry points only when declared in the archive checksums."""
    sums = root / "SHA256SUMS"
    if not sums.is_file():
        return ASSETS
    return ASSETS | {
        name
        for line in sums.read_text().splitlines()
        if re.fullmatch(
            r"[a-zA-Z][a-zA-Z0-9_]*_mlx\.py", name := line.partition("  ")[2]
        )
    }


def layer_archive(meta):
    """Identify a candidate layer manifest separately from expert/lookup packs."""
    return "layers" in meta and "experts" not in meta and "lookup" not in meta


def component_name(shard, key, prefix):
    if prefix is None:
        return key
    if shard == "scales.st":
        return f"{prefix}.{key}"
    if shard.startswith("layer-"):
        return f"{prefix}.{int(shard[6:-3])}.{key}"
    return key


def projection_layout(rows, width):
    """Five trits per byte, two-bit gains per 16 columns and scales per 128."""
    return {
        "q": (((rows * width + 4) // 5,), "U8"),
        "g": ((rows, width // 64), "U8"),
        "s": ((rows, width // 128), "U8"),
        "r": ((rows, 1), "F16"),
        "d": ((width,), "F16"),
    }


def supports(root):
    """Require an actual rotated projection, independent of the archive label."""
    from lucid2.edit.safetensors_io import read_safetensors_header

    root = Path(root)
    path = root / "pack.json"
    if not path.is_file():
        return False
    meta = json.loads(path.read_bytes())
    if not layer_archive(meta) or meta.get("modality", "text") != "text":
        return False
    prefix = None if "files" in meta else "layers"
    parts = {}
    for shard in packed_files(meta):
        header, _ = read_safetensors_header(root / shard)
        for key, spec in header.items():
            if key == "__metadata__":
                continue
            full = component_name(shard, key, prefix)
            name, _, part = full.rpartition(".")
            if name.endswith(".weight") and part in ("q", "g", "s", "r", "d"):
                group = parts.setdefault(name, {})
                if part in group:
                    raise ValueError(f"Duplicate rotated weight component {full}")
                group[part] = tuple(spec["shape"]), spec["dtype"]
    found = False
    for group in parts.values():
        if not ("g" in group or "r" in group):
            continue  # Unsigned and signed tables are validated by the decoder.
        shape = group.get("s", ((), None))[0]
        if len(shape) != 2:
            return False
        rows, blocks = shape
        width = blocks * 128
        if not rows or not width or width % 512 or group != projection_layout(rows, width):
            return False
        found = True
    return found


def packed_files(meta):
    if not layer_archive(meta):
        if "files" not in meta:
            raise ValueError("Unsupported packed archive manifest")
        return set(meta["files"])
    count = meta.get("layers")
    if type(count) is not int or count < 1:
        raise ValueError("Invalid ternary layer count")
    if "files" in meta:
        files = meta["files"]
        if (
            not isinstance(files, list)
            or not files
            or any(
                not isinstance(name, str)
                or not re.fullmatch(
                    r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.(st|safetensors)", name
                )
                for name in files
            )
            or len(set(files)) != len(files)
            or len({Path(name).suffix for name in files}) != 1
        ):
            raise ValueError("Invalid ternary shard list")
        return set(files)
    return {"embedding.st", "head.st", "scales.st"} | {
        f"layer-{i:02}.st" for i in range(count)
    }


def verify(root):
    """Verify inference inputs. The model card is replaced on every export."""
    meta = json.loads((root / "pack.json").read_bytes())
    shards = packed_files(meta)
    required = shards | {
        "pack.json",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    }
    allowed = assets(root)
    required.update(
        name
        for name in allowed
        if (root / name).is_file() and not name.startswith("LICENSE")
    )
    checks = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        value, name = line.split("  ", 1)
        if name == "README.md":
            continue
        if name in checks or (name not in required and name not in allowed):
            raise ValueError(f"Unexpected ternary checksum entry: {name}")
        checks[name] = value
    if missing := required - checks.keys():
        raise ValueError(f"Missing packed checksums for {sorted(missing)}")
    for name, expected in checks.items():
        if checksum(root / name) != expected:
            raise ValueError(f"Invalid packed checksum for {name}")
    return hashlib.sha256(json.dumps(checks, sort_keys=True).encode()).hexdigest()


def checksum(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_checksums(root, *, source=None):
    files = packed_files(json.loads((root / "pack.json").read_bytes()))
    files.update(name for name in assets(source or root) if (root / name).is_file())
    (root / "SHA256SUMS").write_text(
        "".join(f"{checksum(root / name)}  {name}\n" for name in sorted(files))
    )
