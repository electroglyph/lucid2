"""Lightweight, zero-dependency GGUF v3 binary header reader, LoRA writer, and dequantizer.

Seamlessly interoperates with `gguf-py` when installed for exotic ggml quant types, while
supporting F32, F16, BF16, Q8_0, Q4_0, Q4_K, IQ4_NL, IQ4_XS, Q1_0, Q2_0, MXFP4, and NVFP4 natively
in pure NumPy so adapters, LoRAs, inspection, and codebook patching work everywhere.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .dtypes import bf16_bytes_to_f32
from .gguf_blocks import CODEBOOKS, QUANT_SIZES, GGMLType

try:
    import gguf as _gguf
except ImportError:  # pragma: no cover
    _gguf = None


def quant_type_name(qtype: int) -> str:
    try:
        return GGMLType(qtype).name
    except ValueError:
        pass
    if _gguf is not None:
        try:
            return _gguf.GGMLQuantizationType(qtype).name
        except ValueError:
            pass
    return f"TYPE_{qtype}"


def quant_block_size(qtype: int) -> Tuple[int, int]:
    """Return `(block_elements, block_bytes)` for a ggml quantization type ID."""
    if qtype in QUANT_SIZES:
        return QUANT_SIZES[qtype]
    if _gguf is not None:
        try:
            qt = _gguf.GGMLQuantizationType(qtype)
            if qt in _gguf.GGML_QUANT_SIZES:
                return tuple(_gguf.GGML_QUANT_SIZES[qt])  # type: ignore[return-value]
        except ValueError:
            pass
    raise KeyError(f"Unknown block size for ggml type {qtype} ({quant_type_name(qtype)})")


def tensor_nbytes(ne: Sequence[int], qtype: int) -> int:
    blk, bsz = quant_block_size(qtype)
    n_per_row = int(ne[0]) if len(ne) else 1
    if n_per_row % blk != 0:
        raise ValueError(f"Inner dim {n_per_row} not divisible by block size {blk} for {quant_type_name(qtype)}")
    n_rows = 1
    for d in ne[1:]:
        n_rows *= int(d)
    return n_rows * (n_per_row // blk) * bsz


@dataclass
class GGUFTensorInfo:
    name: str
    qtype: int
    ne: List[int]        # ggml order: [d_in, n_embd, (n_exp)]
    offset: int          # relative to data_start

    @property
    def qtype_name(self) -> str:
        return quant_type_name(self.qtype)

    @property
    def np_shape(self) -> Tuple[int, ...]:
        """NumPy row-major shape (reversed from ggml column-major `ne`)."""
        return tuple(reversed(self.ne))

    @property
    def n_bytes(self) -> int:
        return tensor_nbytes(self.ne, self.qtype)


@dataclass
class GGUFHeader:
    version: int
    alignment: int
    kv: Dict[str, Any]
    tensors: Dict[str, GGUFTensorInfo]
    data_start: int


_SCALAR_FMT: Dict[int, str] = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h",
    4: "<I", 5: "<i", 6: "<f", 7: "<?",
    10: "<Q", 11: "<q", 12: "<d",
}


def _read_exact(f: BinaryIO, size: int) -> bytes:
    data = f.read(size)
    if len(data) != size:
        raise ValueError("Truncated GGUF data")
    return data


def _read_u32(f: BinaryIO) -> int:
    return struct.unpack("<I", _read_exact(f, 4))[0]


def _read_u64(f: BinaryIO) -> int:
    return struct.unpack("<Q", _read_exact(f, 8))[0]


def _read_str(f: BinaryIO) -> str:
    n = _read_u64(f)
    return _read_exact(f, n).decode("utf-8", errors="replace")


def _read_kv_value(f: BinaryIO, vtype: int, *, max_array_items: int = 256) -> Any:
    if vtype == 8:
        return _read_str(f)
    if vtype == 9:
        etype = _read_u32(f)
        count = _read_u64(f)
        if count <= max_array_items:
            return [_read_kv_value(f, etype, max_array_items=max_array_items) for _ in range(count)]
        # Skip huge arrays (e.g. vocab token tables) quickly without allocating millions of Python strings
        if etype in _SCALAR_FMT:
            f.seek(struct.calcsize(_SCALAR_FMT[etype]) * count, 1)
        elif etype == 8:
            for _ in range(count):
                n = _read_u64(f)
                f.seek(n, 1)
        else:
            for _ in range(count):
                _read_kv_value(f, etype, max_array_items=0)
        return f"<array[{count}]>"
    if vtype not in _SCALAR_FMT:
        raise ValueError(f"Unsupported GGUF metadata type {vtype}")
    fmt = _SCALAR_FMT[vtype]
    return struct.unpack(fmt, _read_exact(f, struct.calcsize(fmt)))[0]


def _check_alignment(alignment: int) -> None:
    if type(alignment) is not int or not 0 < alignment < 2**32 or alignment % 8:
        raise ValueError("Invalid GGUF alignment")


def read_gguf_header(path: str | Path, *, require_sizes: bool = False) -> GGUFHeader:
    """Parse a GGUF v2/v3 header without reading tensor weight payloads."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path}: invalid GGUF magic {magic!r}")
        version = _read_u32(f)
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version}")
        n_tensors = _read_u64(f)
        n_kv = _read_u64(f)
        kv: Dict[str, Any] = {}
        for _ in range(n_kv):
            key = _read_str(f)
            vtype = _read_u32(f)
            if key in kv:
                raise ValueError(f"Duplicate GGUF metadata key {key}")
            if key == "general.alignment" and vtype != 4:
                raise ValueError("GGUF alignment must be uint32")
            kv[key] = _read_kv_value(f, vtype)
        alignment = kv.get("general.alignment", 32)
        _check_alignment(alignment)
        tensors: Dict[str, GGUFTensorInfo] = {}
        for _ in range(n_tensors):
            name = _read_str(f)
            if name in tensors:
                raise ValueError(f"Duplicate GGUF tensor {name}")
            n_dims = _read_u32(f)
            if n_dims > 4:
                raise ValueError(f"Invalid GGUF tensor dimensions for {name}")
            ne = [int(_read_u64(f)) for _ in range(n_dims)]
            qtype = int(_read_u32(f))
            offset = int(_read_u64(f))
            tensors[name] = GGUFTensorInfo(name=name, qtype=qtype, ne=ne, offset=offset)
        pos = f.tell()
        data_start = pos + (-pos % alignment)
        file_end = f.seek(0, 2)
        if pos > file_end:
            raise ValueError("Truncated GGUF metadata")
        size = file_end - data_start
        end = 0
        for tensor in sorted(tensors.values(), key=lambda t: t.offset):
            if tensor.offset % alignment or tensor.offset < end:
                raise ValueError(f"Invalid GGUF tensor offset for {tensor.name}")
            try:
                length = tensor.n_bytes
            except KeyError as exc:
                # Header inspection can still identify unsupported encodings.
                if require_sizes:
                    raise ValueError(f"Cannot verify GGUF type {tensor.qtype}") from exc
                length = 0
            end = tensor.offset + length
            if end > size:
                raise ValueError(f"Truncated GGUF tensor {tensor.name}")
    return GGUFHeader(version=version, alignment=alignment, kv=kv, tensors=tensors, data_start=data_start)


def iter_gguf_files(path: str | Path) -> List[Path]:
    p = Path(path)
    if p.is_file():
        return [p]
    files = sorted(p.glob("*.gguf"))
    if not files:
        raise FileNotFoundError(f"No .gguf files found in {p}")
    return files


def read_gguf_tensor_raw(path: str | Path, hdr: GGUFHeader, name: str) -> bytes:
    info = hdr.tensors[name]
    with open(path, "rb") as f:
        f.seek(hdr.data_start + info.offset)
        return _read_exact(f, info.n_bytes)


# ---- Native Pure-NumPy Dequantizers ----

def dequantize_gguf_tensor(raw: bytes, qtype: int, ne: Sequence[int]) -> np.ndarray:
    """Dequantize a GGUF tensor into float32 with NumPy row-major shape `tuple(reversed(ne))`."""
    np_shape = tuple(int(d) for d in reversed(ne))
    if qtype == int(GGMLType.F32):
        return np.frombuffer(raw, dtype=np.float32).reshape(np_shape).copy()
    if qtype == int(GGMLType.F16):
        return np.frombuffer(raw, dtype=np.float16).reshape(np_shape).astype(np.float32)
    if qtype == int(GGMLType.BF16):
        return bf16_bytes_to_f32(raw, np_shape)
    if qtype in CODEBOOKS:
        elements, size = quant_block_size(qtype)
        if len(raw) != tensor_nbytes(ne, qtype):
            raise ValueError("GGUF tensor length does not match its shape")
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, size)
        out = np.empty((len(blocks), elements), dtype=np.float32)
        # Bound temporary code and scale arrays even for a large expert bank.
        step = max(1, (1 << 20) // elements)
        spec = CODEBOOKS[qtype]
        for start in range(0, len(blocks), step):
            part = slice(start, start + step)
            out[part] = spec.decode(blocks[part])[0]
        return out.reshape(np_shape)

    if _gguf is not None:
        qt = _gguf.GGMLQuantizationType(qtype)
        W = _gguf.quants.dequantize(np.frombuffer(raw, dtype=np.uint8), qt)
        return W.reshape(np_shape).astype(np.float32)

    raise NotImplementedError(
        f"Dequantization of {quant_type_name(qtype)} requires optional package 'gguf' (pip install 'lucid2-toolkit[gguf]')"
    )


# ---- Native Pure-Python GGUF v3 Writer ----

def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_gguf(
    path: str | Path,
    kv: Mapping[str, Tuple[int, Any]],
    tensors: Mapping[str, Tuple[int, Sequence[int], bytes]],
    *,
    alignment: int | None = None,
) -> Path:
    """Write a valid GGUF v3 file from typed KV metadata and raw tensor buffers.

    Args:
        kv: `{key: (gguf_value_type_id, value)}` (e.g. `8` for string, `6` for f32, `4` for u32).
        tensors: `{name: (ggml_type_id, ggml_ne_list, raw_bytes)}`.
    """
    declared = kv.get("general.alignment")
    if alignment is None:
        alignment = declared[1] if declared else 32
    _check_alignment(alignment)
    if declared is not None and declared != (4, alignment):
        raise ValueError("Conflicting GGUF alignment metadata")
    if declared is None and alignment != 32:
        kv = {**kv, "general.alignment": (4, alignment)}
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), len(kv))

    for key, (vtype, val) in kv.items():
        buf += _pack_str(key)
        buf += struct.pack("<I", vtype)
        if vtype == 8:
            buf += _pack_str(str(val))
        else:
            buf += struct.pack(_SCALAR_FMT[vtype], val)

    ordered = list(tensors.items())
    rel_offset = 0
    offsets: List[int] = []
    for name, (qtype, ne, raw) in ordered:
        if len(ne) > 4:
            raise ValueError(f"Invalid GGUF tensor dimensions for {name}")
        try:
            expected = tensor_nbytes(ne, qtype)
        except KeyError:
            # Preserve support for writing opaque blocks of custom types.
            expected = len(raw)
        if len(raw) != expected:
            raise ValueError(f"GGUF tensor length does not match shape for {name}")
        pad = (-rel_offset) % alignment
        rel_offset += pad
        offsets.append(rel_offset)
        buf += _pack_str(name)
        buf += struct.pack("<I", len(ne))
        for d in ne:
            buf += struct.pack("<Q", int(d))
        buf += struct.pack("<IQ", int(qtype), rel_offset)
        rel_offset += len(raw)

    # Align header end to `alignment`
    hdr_pad = (-len(buf)) % alignment
    if hdr_pad:
        buf += b"\x00" * hdr_pad

    with p.open("wb") as f:
        f.write(buf)
        cur = 0
        for (_, (_, _, raw)), off in zip(ordered, offsets):
            if off > cur:
                f.write(b"\x00" * (off - cur))
                cur = off
            f.write(raw)
            cur += len(raw)
    return p


def write_lora_gguf(
    path: str | Path,
    *,
    arch: str,
    tensors: Mapping[str, np.ndarray],
    alpha: float = 0.0,
) -> Path:
    """Write a llama.cpp-compatible LoRA adapter GGUF (F32 tensors, `alpha = 0.0` for raw scale)."""
    kv: Dict[str, Tuple[int, Any]] = {
        "general.architecture": (8, arch),
        "general.type": (8, "adapter"),
        "adapter.type": (8, "lora"),
        "adapter.lora.alpha": (6, float(alpha)),
    }
    raw_tensors: Dict[str, Tuple[int, Sequence[int], bytes]] = {}
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype=np.float32)
        ne = list(reversed(a.shape))  # ggml innermost-first order
        raw_tensors[name] = (int(GGMLType.F32), ne, a.tobytes())
    return write_gguf(path, kv, raw_tensors)
