"""Zero-dependency safetensors header parser, shard discoverer, and byte-slice I/O.

Supports:
- Standard Hugging Face sharded models (`model.safetensors.index.json`)
- Mistral consolidated models (`consolidated.safetensors.index.json`)
- Single-file models (`model.safetensors` or any `*.safetensors`)
- Writing fresh safetensors shards from raw byte buffers (for tests & model export)
- Exact in-place byte-slice updates without loading untouched tensors into RAM.
"""

from __future__ import annotations

import json
import math
import operator
import struct
from pathlib import Path
from typing import Any, BinaryIO, Dict, Mapping, Optional, Tuple


# Match safetensors' Dtype::bitsize, including sub-byte types. The format
# permits scalar and empty tensors but every tensor must occupy whole bytes.
_BITS = {
    name: width
    for width, names in (
        (4, "F4"),
        (6, "F6_E2M3 F6_E3M2"),
        (8, "BOOL I8 U8 F8_E4M3 F8_E5M2 F8_E8M0 F8_E4M3FNUZ F8_E5M2FNUZ"),
        (16, "I16 U16 F16 BF16"),
        (32, "I32 U32 F32"),
        (64, "I64 U64 F64 C64"),
    )
    for name in names.split()
}
_MAX_HEADER = 100_000_000


def _unique_keys(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Duplicate key in weight metadata: {name}")
        result[name] = value
    return result


def _validate_layout(header, size):
    if not isinstance(header, dict):
        raise ValueError("Invalid safetensors header")
    spans = []
    for key, info in header.items():
        if not isinstance(key, str) or not isinstance(info, dict):
            raise ValueError("Invalid safetensors entry")
        if key == "__metadata__":
            if not all(
                isinstance(k, str) and isinstance(v, str) for k, v in info.items()
            ):
                raise ValueError("Invalid safetensors metadata")
            continue
        dtype = info.get("dtype")
        if not isinstance(dtype, str) or dtype not in _BITS:
            raise ValueError(f"Unsupported tensor dtype for {key}: {dtype}")
        shape = info.get("shape")
        if not isinstance(shape, list) or any(
            type(n) is not int or n < 0 for n in shape
        ):
            raise ValueError(f"Invalid tensor shape for {key}")
        offsets = info.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(n) is not int for n in offsets)
        ):
            raise ValueError(f"Invalid tensor extent for {key}")
        a, b = offsets
        if a < 0 or (b - a) * 8 != math.prod(shape) * _BITS[dtype]:
            raise ValueError(f"Tensor extent disagrees with shape and dtype for {key}")
        spans.append((a, b))

    cursor = 0
    for start, end in sorted(spans):
        if start != cursor:
            raise ValueError(
                "Overlapping or missing tensor extent in safetensors layout"
            )
        cursor = end
    if size is not None and cursor != size:
        raise ValueError("Incomplete safetensors layout")


def read_safetensors_header(
    path: str | Path, *, check_payload: bool = True
) -> Tuple[Dict[str, Any], int]:
    """Parse the header and validate its byte layout. Compact rebuilds initially have only a header."""
    with open(path, "rb") as f:
        length = f.read(8)
        if len(length) != 8:
            raise ValueError("Truncated safetensors header")
        n = struct.unpack("<Q", length)[0]
        size = f.seek(0, 2) - 8 - n
        if n > _MAX_HEADER or size < 0:
            raise ValueError("Invalid safetensors header length")
        f.seek(8)
        hdr = json.loads(f.read(n).decode("utf-8"), object_pairs_hook=_unique_keys)
        _validate_layout(hdr, size if check_payload else None)
        return hdr, 8 + n


def read_weight_manifest(path: Path) -> Dict[str, Any]:
    """Validate the index without requiring all shards to be locally available."""
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
    mapping = data.get("weight_map") if isinstance(data, dict) else None
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"Invalid weight index: {path.name}")
    for name in mapping.values():
        if (
            not isinstance(name, str)
            or not name
            or Path(name).is_absolute()
            or ".." in Path(name).parts
        ):
            raise ValueError(f"Invalid weight shard: {name}")
    return data


def read_weight_index(path: Path) -> Dict[str, str]:
    return read_weight_manifest(path)["weight_map"]


def read_tensor_bytes(f: BinaryIO, data_start: int, info: Mapping[str, Any]) -> bytes:
    a, b = info["data_offsets"]
    f.seek(data_start + a)
    data = f.read(b - a)
    if len(data) != b - a:
        raise ValueError("Truncated safetensors tensor data")
    return data


def write_tensor_bytes(
    f: BinaryIO, data_start: int, info: Mapping[str, Any], data: bytes
) -> None:
    a, b = info["data_offsets"]
    if len(data) != b - a:
        raise ValueError(
            f"Tensor byte-length mismatch: got {len(data)}, expected {b - a}"
        )
    f.seek(data_start + a)
    f.write(data)


def discover_weight_map(
    model_dir: str | Path,
    index_filename: Optional[str] = None,
) -> Tuple[Optional[str], Dict[str, str]]:
    """Discover `{tensor_name: shard_filename}` for sharded or single-file safetensors models."""
    d = Path(model_dir)
    candidates = (
        [index_filename]
        if index_filename
        else ["model.safetensors.index.json", "consolidated.safetensors.index.json"]
    )
    for cname in candidates:
        idx_path = d / cname
        if idx_path.exists():
            return cname, read_weight_index(idx_path)

    # Fallback: scan all .safetensors files in the directory
    st_files = sorted(f.name for f in d.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(
            f"No safetensors index or .safetensors files found in {d}"
        )
    weight_map: Dict[str, str] = {}
    for fn in st_files:
        hdr, _ = read_safetensors_header(d / fn)
        for k in hdr:
            if k != "__metadata__":
                if k in weight_map:
                    raise ValueError(f"Duplicate unindexed weight: {k}")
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
        if name == "__metadata__":
            raise ValueError("Reserved safetensors key: __metadata__")
        try:
            dims = [operator.index(n) for n in shape]
        except TypeError as exc:
            raise ValueError(f"Invalid tensor shape for {name}") from exc
        end = offset + len(raw)
        header[name] = {
            "dtype": dtype_str,
            "shape": dims,
            "data_offsets": [offset, end],
        }
        ordered_chunks.append(raw)
        offset = end

    _validate_layout(header, offset)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header with spaces to 8-byte alignment per safetensors spec convention
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad

    if len(hdr_bytes) > _MAX_HEADER:
        raise ValueError("Safetensors header too large")

    with p.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for chunk in ordered_chunks:
            f.write(chunk)
    return p
