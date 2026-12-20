"""Lightweight, zero-dependency GGUF v3 binary header reader, LoRA writer, and dequantizer.

Seamlessly interoperates with `gguf-py` when installed for exotic ggml quant types, while
supporting F32, F16, BF16, Q8_0, Q4_0, Q4_K, IQ4_NL, IQ4_XS, Q2_0, MXFP4, and NVFP4 natively
in pure NumPy so adapters, LoRAs, inspection, and codebook patching work everywhere.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from lucid2.edit.dtypes import E4M3_LUT, bf16_bytes_to_f32, e8m0_u8_to_f32

try:
    import gguf as _gguf
except ImportError:  # pragma: no cover
    _gguf = None


# Canonical ggml_type IDs (matching llama.cpp / ggml.h)
class GGMLType(IntEnum):
    F32 = 0
    F16 = 1
    Q4_0 = 2
    Q4_1 = 3
    Q5_0 = 6
    Q5_1 = 7
    Q8_0 = 8
    Q8_1 = 9
    Q2_K = 10
    Q3_K = 11
    Q4_K = 12
    Q5_K = 13
    Q6_K = 14
    Q8_K = 15
    IQ2_XXS = 16
    IQ2_XS = 17
    IQ3_XXS = 18
    IQ1_S = 19
    IQ4_NL = 20
    IQ3_S = 21
    IQ2_S = 22
    IQ4_XS = 23
    I8 = 24
    I16 = 25
    I32 = 26
    I64 = 27
    F64 = 28
    IQ1_M = 29
    BF16 = 30
    MXFP4 = 39
    NVFP4 = 40
    Q2_0 = 41


# (block_elements, block_bytes) for standard types; dynamically enriched from gguf-py when installed
QUANT_SIZES: Dict[int, Tuple[int, int]] = {
    int(GGMLType.F32): (1, 4),
    int(GGMLType.F16): (1, 2),
    int(GGMLType.BF16): (1, 2),
    int(GGMLType.Q4_0): (32, 18),
    int(GGMLType.Q8_0): (32, 34),
    int(GGMLType.Q4_K): (256, 144),
    int(GGMLType.IQ4_NL): (32, 18),
    int(GGMLType.IQ4_XS): (256, 136),
    int(GGMLType.MXFP4): (32, 17),
    int(GGMLType.NVFP4): (64, 36),
    int(GGMLType.Q2_0): (64, 18),
}


def quant_type_name(qtype: int) -> str:
    if _gguf is not None:
        try:
            return _gguf.GGMLQuantizationType(qtype).name
        except ValueError:
            pass
    try:
        return GGMLType(qtype).name
    except ValueError:
        return f"TYPE_{qtype}"


def quant_block_size(qtype: int) -> Tuple[int, int]:
    """Return `(block_elements, block_bytes)` for a ggml quantization type ID."""
    if _gguf is not None:
        try:
            qt = _gguf.GGMLQuantizationType(qtype)
            if qt in _gguf.GGML_QUANT_SIZES:
                return tuple(_gguf.GGML_QUANT_SIZES[qt])  # type: ignore[return-value]
        except ValueError:
            pass
    if qtype in QUANT_SIZES:
        return QUANT_SIZES[qtype]
    raise KeyError(f"Unknown block size for ggml type {qtype} ({quant_type_name(qtype)})")


def tensor_nbytes(ne: Sequence[int], qtype: int) -> int:
    blk, bsz = quant_block_size(qtype)
    n_per_row = int(ne[0])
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


def _read_u32(f: BinaryIO) -> int:
    return struct.unpack("<I", f.read(4))[0]


def _read_u64(f: BinaryIO) -> int:
    return struct.unpack("<Q", f.read(8))[0]


def _read_str(f: BinaryIO) -> str:
    n = _read_u64(f)
    return f.read(n).decode("utf-8", errors="replace")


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
    fmt = _SCALAR_FMT[vtype]
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def read_gguf_header(path: str | Path) -> GGUFHeader:
    """Parse a GGUF v2/v3 header without reading tensor weight payloads."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path}: invalid GGUF magic {magic!r}")
        version = _read_u32(f)
        n_tensors = _read_u64(f)
        n_kv = _read_u64(f)
        kv: Dict[str, Any] = {}
        for _ in range(n_kv):
            key = _read_str(f)
            vtype = _read_u32(f)
            kv[key] = _read_kv_value(f, vtype)
        alignment = int(kv.get("general.alignment", 32))
        tensors: Dict[str, GGUFTensorInfo] = {}
        for _ in range(n_tensors):
            name = _read_str(f)
            n_dims = _read_u32(f)
            ne = [int(_read_u64(f)) for _ in range(n_dims)]
            qtype = int(_read_u32(f))
            offset = int(_read_u64(f))
            tensors[name] = GGUFTensorInfo(name=name, qtype=qtype, ne=ne, offset=offset)
        pos = f.tell()
        data_start = pos + (-pos % alignment)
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
        return f.read(info.n_bytes)


# ---- Native Pure-NumPy Dequantizers ----

_IQ4_NL_VALUES = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)
_FP4_GGML_VALUES = np.array(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
    dtype=np.float32,
)


def dequantize_gguf_tensor(raw: bytes, qtype: int, ne: Sequence[int]) -> np.ndarray:
    """Dequantize a GGUF tensor into float32 with NumPy row-major shape `tuple(reversed(ne))`."""
    np_shape = tuple(int(d) for d in reversed(ne))
    if qtype == int(GGMLType.F32):
        return np.frombuffer(raw, dtype=np.float32).reshape(np_shape).copy()
    if qtype == int(GGMLType.F16):
        return np.frombuffer(raw, dtype=np.float16).reshape(np_shape).astype(np.float32)
    if qtype == int(GGMLType.BF16):
        return bf16_bytes_to_f32(raw, np_shape)
    if qtype == int(GGMLType.Q8_0):
        B = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
        d = B[:, :2].copy().view(np.float16).astype(np.float32)
        qs = B[:, 2:].view(np.int8).astype(np.float32)
        return (d * qs).reshape(np_shape)
    if qtype == int(GGMLType.Q4_0):
        B = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
        d = B[:, :2].copy().view(np.float16).astype(np.float32)
        qs = B[:, 2:]
        vals = np.concatenate([(qs & 0x0F).astype(np.int8) - 8, (qs >> 4).astype(np.int8) - 8], axis=1).astype(np.float32)
        return (d * vals).reshape(np_shape)
    if qtype == int(GGMLType.IQ4_NL):
        B = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
        d = B[:, :2].copy().view(np.float16).astype(np.float32)
        qs = B[:, 2:]
        codes = np.concatenate([qs & 0x0F, qs >> 4], axis=1)
        return (d * _IQ4_NL_VALUES[codes]).reshape(np_shape)
    if qtype == int(GGMLType.Q4_K):
        return _dequant_q4_k(raw, np_shape)
    if qtype == int(GGMLType.MXFP4):
        B = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 17)
        d = (e8m0_u8_to_f32(B[:, 0]) * 0.5).reshape(-1, 1)
        qs = B[:, 1:]
        codes = np.concatenate([qs & 0x0F, qs >> 4], axis=1)
        return (d * _FP4_GGML_VALUES[codes]).reshape(np_shape)
    if qtype == int(GGMLType.NVFP4):
        B = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 36)
        # 4 UE4M3 block scales (codes 0..126 -> E4M3_LUT[code & 0x7F]) * 0.5 (ggml convention)
        sc = (E4M3_LUT[B[:, :4] & 0x7F] * 0.5).reshape(-1, 4, 1)
        q = B[:, 4:].reshape(-1, 4, 8)
        codes = np.concatenate([q & 0x0F, q >> 4], axis=2)
        return (sc * _FP4_GGML_VALUES[codes]).reshape(np_shape)
    if qtype == int(GGMLType.Q2_0):
        B = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
        d = B[:, :2].copy().view(np.float16).astype(np.float32)
        qs = B[:, 2:]
        codes = ((qs[:, :, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3).reshape(len(B), 64)
        table = np.array([-1.0, 0.0, 1.0, 2.0], dtype=np.float32)
        return (d * table[codes]).reshape(np_shape)

    if _gguf is not None:
        qt = _gguf.GGMLQuantizationType(qtype)
        W = _gguf.quants.dequantize(np.frombuffer(raw, dtype=np.uint8), qt)
        return W.reshape(np_shape).astype(np.float32)

    raise NotImplementedError(
        f"Dequantization of {quant_type_name(qtype)} requires optional package 'gguf' (pip install 'lucid2-toolkit[gguf]')"
    )


def _dequant_q4_k(raw: bytes, np_shape: Tuple[int, ...]) -> np.ndarray:
    """Pure-NumPy Q4_K dequantizer matching ggml's exact `dequantize_row_q4_K` layout."""
    B = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 144)
    d = B[:, 0:2].copy().view(np.float16).astype(np.float32)      # (N, 1)
    dmin = B[:, 2:4].copy().view(np.float16).astype(np.float32)   # (N, 1)
    sc_bytes = B[:, 4:16]                                          # (N, 12)
    qs = B[:, 16:144]                                              # (N, 128)

    # Unpack 8 6-bit scales and 8 6-bit mins per super-block
    scales = np.empty((len(B), 8), dtype=np.uint8)
    mins = np.empty((len(B), 8), dtype=np.uint8)
    scales[:, 0:4] = sc_bytes[:, 0:4] & 0x3F
    mins[:, 0:4] = sc_bytes[:, 4:8] & 0x3F
    scales[:, 4:8] = (sc_bytes[:, 8:12] & 0x0F) | ((sc_bytes[:, 0:4] >> 6) << 4)
    mins[:, 4:8] = (sc_bytes[:, 8:12] >> 4) | ((sc_bytes[:, 4:8] >> 6) << 4)

    sc_f = d * scales.astype(np.float32)       # (N, 8)
    mn_f = dmin * mins.astype(np.float32)      # (N, 8)

    # 4 chunks of 32 bytes -> 8 sub-blocks of 32 values (low nibbles = even sub-block, high = odd)
    q = qs.reshape(-1, 4, 32)
    codes = np.concatenate([q & 0x0F, q >> 4], axis=2).reshape(-1, 8, 32).astype(np.float32)
    vals = sc_f[:, :, None] * codes - mn_f[:, :, None]
    return vals.reshape(np_shape)


# ---- Native Pure-Python GGUF v3 Writer ----

def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_gguf(
    path: str | Path,
    kv: Mapping[str, Tuple[int, Any]],
    tensors: Mapping[str, Tuple[int, Sequence[int], bytes]],
    *,
    alignment: int = 32,
) -> Path:
    """Write a valid GGUF v3 file from typed KV metadata and raw tensor buffers.

    Args:
        kv: `{key: (gguf_value_type_id, value)}` (e.g. `8` for string, `6` for f32, `4` for u32).
        tensors: `{name: (ggml_type_id, ggml_ne_list, raw_bytes)}`.
    """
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
