"""Zero-dependency safetensors header parser, shard discoverer, and byte-slice I/O.

Supports:
- Standard Hugging Face sharded checkpoints (`model.safetensors.index.json`)
- Mistral consolidated checkpoints (`consolidated.safetensors.index.json`)
- Single-file checkpoints (`model.safetensors` or any `*.safetensors`)
- Writing fresh safetensors shards from raw byte buffers (for tests & checkpoint export)
- Exact in-place byte-slice updates without loading untouched tensors into RAM.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, BinaryIO, Dict, Mapping, Optional, Tuple


def read_safetensors_header(path: str | Path) -> Tuple[Dict[str, Any], int]:
    """Parse a safetensors header. Returns `(header_dict, data_start_offset)`."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n).decode("utf-8"))
        return hdr, 8 + n


def read_tensor_bytes(f: BinaryIO, data_start: int, info: Mapping[str, Any]) -> bytes:
    a, b = info["data_offsets"]
    f.seek(data_start + a)
    return f.read(b - a)


def write_tensor_bytes(f: BinaryIO, data_start: int, info: Mapping[str, Any], data: bytes) -> None:
    a, b = info["data_offsets"]
    if len(data) != b - a:
        raise ValueError(f"Tensor byte-length mismatch: got {len(data)}, expected {b - a}")
    f.seek(data_start + a)
    f.write(data)


def discover_weight_map(
    model_dir: str | Path,
    index_filename: Optional[str] = None,
) -> Tuple[Optional[str], Dict[str, str]]:
    """Discover `{tensor_name: shard_filename}` for sharded or single-file safetensors checkpoints."""
    d = Path(model_dir)
    candidates = (
        [index_filename]
        if index_filename
        else ["model.safetensors.index.json", "consolidated.safetensors.index.json"]
    )
    for cname in candidates:
        idx_path = d / cname
        if idx_path.exists():
            data = json.loads(idx_path.read_text(encoding="utf-8"))
            return cname, dict(data["weight_map"])

    # Fallback: scan all .safetensors files in the directory
    st_files = sorted(f.name for f in d.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No safetensors index or .safetensors files found in {d}")
    weight_map: Dict[str, str] = {}
    for fn in st_files:
        hdr, _ = read_safetensors_header(d / fn)
        for k in hdr:
            if k != "__metadata__":
                weight_map[k] = fn
    return None, weight_map


def write_safetensors_file(
    path: str | Path,
    tensors: Mapping[str, Tuple[str, Tuple[int, ...], bytes]],
    *,
    metadata: Optional[Dict[str, str]] = None,
) -> Path:
    """Write a valid safetensors file from `{name: (dtype_str, shape, raw_bytes)}`."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)

    offset = 0
    ordered_chunks = []
    for name in sorted(tensors):
        dtype_str, shape, raw = tensors[name]
        end = offset + len(raw)
        header[name] = {
            "dtype": dtype_str,
            "shape": [int(s) for s in shape],
            "data_offsets": [offset, end],
        }
        ordered_chunks.append(raw)
        offset = end

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header with spaces to 8-byte alignment per safetensors spec convention
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad

    with p.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for chunk in ordered_chunks:
            f.write(chunk)
    return p
