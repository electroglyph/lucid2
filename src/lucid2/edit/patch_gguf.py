"""In-place / atomic GGUF shard patcher with codebook error diffusion & libggml feedback loop.

Patches stock quantized GGUF shards directly into realigned GGUFs of identical tensor types and
byte sizes, leaving every untouched weight bit-identical.

Two complementary requantization paths:
1. **Pure-NumPy Codebook Row-Wise Subspace Error Diffusion** (no libggml build needed!):
   Supports `Q8_0`, `Q4_0`, `Q4_K`, `IQ4_XS`, `IQ4_NL`, `Q2_0`, `MXFP4`, and `NVFP4`.
   Keeps every block scale/header untouched and chooses floor/ceil codes row-by-row so rounding
   error cancels along the subspace Q.
2. **libggml ctypes Error-Feedback Loop** (universal fallback for `Q6_K`, `Q5_K`, `Q3_K`, `IQ2_*`, etc.):
   Iteratively quantizes with `ggml_quantize_chunk`, measures surviving subspace residual `D`,
   and pushes `-Q D` back into the next attempt, selecting the lowest-subspace-error iterate
   whose weight error remains within `tol * err_0`.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from lucid2.config import BakeConfig, ModelConfig
from lucid2.edit.dtypes import E4M3_LUT, e8m0_u8_to_f32
from lucid2.edit.gguf_io import (
    GGMLType,
    GGUFHeader,
    dequantize_gguf_tensor,
    quant_block_size,
    quant_type_name,
    read_gguf_header,
)
from lucid2.edit.rounding import diffuse_grid
from lucid2.edit.spec import EditSpec, project_weight_matrix

DEFAULT_GGUF_KIND: Dict[str, str] = {
    "attn_output": "attn",
    "ssm_out": "attn",
    "shortconv.out_proj": "attn",
    "ffn_down_shexp": "mlp",
    "ffn_down": "mlp",
    "ffn_down_exps": "exp",
    "ffn_routed_up": "rup",
}


@dataclass
class PatchTensorReport:
    name: str
    qtype_name: str
    scale: float
    subspace_err_init: float
    subspace_err_final: float
    weight_err_init: float
    weight_err_final: float
    method: str
    picked_iter: int

    def format_line(self) -> str:
        return (
            f"  {self.name:38s} {self.qtype_name:7s} [{self.method:8s}] s={self.scale:.3f} "
            f"subspace-err {self.subspace_err_init:.4f} -> {self.subspace_err_final:.4f} (iter {self.picked_iter})  "
            f"weight-err {self.weight_err_init:.4f} -> {self.weight_err_final:.4f}"
        )


@dataclass
class PatchShardReport:
    path: str
    n_total_tensors: int
    n_edited_tensors: int
    worst_subspace_err: float
    tensors: List[PatchTensorReport]


# ---- Codebook definitions (header_bytes, unit_fn, unpack_fn, pack_fn, table, [offset_fn]) ----

def _nib_lohi(qs: np.ndarray) -> np.ndarray:
    return np.concatenate([qs & 0x0F, qs >> 4], axis=1)


def _pack_lohi(c: np.ndarray) -> np.ndarray:
    h = c.shape[1] // 2
    return (c[:, :h] | (c[:, h:] << 4)).astype(np.uint8)


def _q2_unpack(qs: np.ndarray) -> np.ndarray:
    return ((qs[:, :, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3).reshape(len(qs), -1)


def _q2_pack(c: np.ndarray) -> np.ndarray:
    c = c.reshape(len(c), -1, 4).astype(np.uint8) << np.array([0, 2, 4, 6], dtype=np.uint8)
    return (c[..., 0] | c[..., 1] | c[..., 2] | c[..., 3]).astype(np.uint8)


def _nv_unpack(qs: np.ndarray) -> np.ndarray:
    q = qs.reshape(len(qs), 4, 8)
    return np.concatenate([q & 0x0F, q >> 4], axis=2).reshape(len(qs), 64)


def _nv_pack(c: np.ndarray) -> np.ndarray:
    c = c.reshape(len(c), 4, 16).astype(np.uint8)
    return (c[..., :8] | (c[..., 8:] << 4)).reshape(len(c), 32).astype(np.uint8)


def _q4k_unpack(qs: np.ndarray) -> np.ndarray:
    q = qs.reshape(-1, 4, 32)
    return np.concatenate([q & 0x0F, q >> 4], axis=2).reshape(-1, 256)


def _q4k_pack(c: np.ndarray) -> np.ndarray:
    c = c.reshape(-1, 4, 64)
    return (c[:, :, :32] | (c[:, :, 32:] << 4)).astype(np.uint8).reshape(-1, 128)


def _q4k_unit_and_offset(hdr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    d = hdr[:, 0:2].copy().view(np.float16).astype(np.float32)
    dmin = hdr[:, 2:4].copy().view(np.float16).astype(np.float32)
    sc_bytes = hdr[:, 4:16]
    scales = np.empty((len(hdr), 8), dtype=np.uint8)
    mins = np.empty((len(hdr), 8), dtype=np.uint8)
    scales[:, 0:4] = sc_bytes[:, 0:4] & 0x3F
    mins[:, 0:4] = sc_bytes[:, 4:8] & 0x3F
    scales[:, 4:8] = (sc_bytes[:, 8:12] & 0x0F) | ((sc_bytes[:, 0:4] >> 6) << 4)
    mins[:, 4:8] = (sc_bytes[:, 8:12] >> 4) | ((sc_bytes[:, 4:8] >> 6) << 4)
    unit = np.repeat(d * scales.astype(np.float32), 32, axis=1)
    off = np.repeat(-(dmin * mins.astype(np.float32)), 32, axis=1)
    return unit, off


def _iq4xs_unpack(qs: np.ndarray) -> np.ndarray:
    return _nib_lohi(qs.reshape(-1, 16)).reshape(-1, 256)


def _iq4xs_pack(c: np.ndarray) -> np.ndarray:
    return _pack_lohi(c.reshape(-1, 32)).reshape(-1, 128)


def _iq4xs_unit(hdr: np.ndarray) -> np.ndarray:
    d = hdr[:, 0:2].copy().view(np.float16).astype(np.float32)      # (N, 1)
    scales_h = hdr[:, 2:4].copy().view(np.uint16).reshape(-1, 1)    # (N, 1)
    scales_l = hdr[:, 4:8]                                          # (N, 4)
    ls = np.empty((len(hdr), 8), dtype=np.int32)
    for ib in range(8):
        lo4 = (scales_l[:, ib // 2] >> (4 * (ib % 2))) & 0x0F
        hi2 = (scales_h[:, 0] >> (2 * ib)) & 0x03
        ls[:, ib] = (lo4 | (hi2 << 4)).astype(np.int32) - 32
    return np.repeat(d * ls.astype(np.float32), 32, axis=1)


def _f16(h: np.ndarray) -> np.ndarray:
    return h.copy().view(np.float16).astype(np.float32)


def _q8_0_unpack(qs: np.ndarray) -> np.ndarray:
    # Map signed int8 (-128..127) to unsigned index (0..255) matching table arange(-128, 128)
    return (qs.view(np.int8).astype(np.int16) + 128).astype(np.uint8)


def _q8_0_pack(c: np.ndarray) -> np.ndarray:
    return (c.astype(np.int16) - 128).astype(np.int8).view(np.uint8)


_IQ4_TABLE = tuple([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113])
_FP4_TABLE = tuple([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12])


@dataclass(frozen=True)
class CodebookSpec:
    header_bytes: int
    unit_and_off: Callable[[np.ndarray], Tuple[np.ndarray, Optional[np.ndarray]]]
    unpack: Callable[[np.ndarray], np.ndarray]
    pack: Callable[[np.ndarray], np.ndarray]
    table: Tuple[float, ...]


CODEBOOKS: Dict[int, CodebookSpec] = {
    int(GGMLType.Q8_0): CodebookSpec(
        header_bytes=2,
        unit_and_off=lambda h: (np.repeat(_f16(h), 32, axis=1), None),
        unpack=_q8_0_unpack,
        pack=_q8_0_pack,
        table=tuple(range(-128, 128)),
    ),
    int(GGMLType.Q4_0): CodebookSpec(
        header_bytes=2,
        unit_and_off=lambda h: (np.repeat(_f16(h), 32, axis=1), None),
        unpack=_nib_lohi,
        pack=_pack_lohi,
        table=tuple(range(-8, 8)),
    ),
    int(GGMLType.Q4_K): CodebookSpec(
        header_bytes=16,
        unit_and_off=_q4k_unit_and_offset,
        unpack=_q4k_unpack,
        pack=_q4k_pack,
        table=tuple(range(16)),
    ),
    int(GGMLType.IQ4_NL): CodebookSpec(
        header_bytes=2,
        unit_and_off=lambda h: (np.repeat(_f16(h), 32, axis=1), None),
        unpack=_nib_lohi,
        pack=_pack_lohi,
        table=_IQ4_TABLE,
    ),
    int(GGMLType.IQ4_XS): CodebookSpec(
        header_bytes=8,
        unit_and_off=lambda h: (_iq4xs_unit(h), None),
        unpack=_iq4xs_unpack,
        pack=_iq4xs_pack,
        table=_IQ4_TABLE,
    ),
    int(GGMLType.Q2_0): CodebookSpec(
        header_bytes=2,
        unit_and_off=lambda h: (np.repeat(_f16(h), 64, axis=1), None),
        unpack=_q2_unpack,
        pack=_q2_pack,
        table=(-1, 0, 1, 2),
    ),
    int(GGMLType.MXFP4): CodebookSpec(
        header_bytes=1,
        unit_and_off=lambda h: (np.repeat((e8m0_u8_to_f32(h[:, 0]) * 0.5).reshape(-1, 1), 32, axis=1), None),
        unpack=_nib_lohi,
        pack=_pack_lohi,
        table=_FP4_TABLE,
    ),
    int(GGMLType.NVFP4): CodebookSpec(
        header_bytes=4,
        unit_and_off=lambda h: (np.repeat((E4M3_LUT[h & 0x7F] * 0.5).reshape(-1, 4), 16, axis=1), None),
        unpack=_nv_unpack,
        pack=_nv_pack,
        table=_FP4_TABLE,
    ),
}


def codebook_requant(
    raw: bytes,
    qtype: int,
    n_mat: int,
    rows: int,
    n_per_row: int,
    Q: np.ndarray,
    s: float,
    *,
    lam: float = 100.0,
    norm_preserving: bool = False,
) -> Tuple[bytes, Tuple[float, float], Tuple[float, float]]:
    """Patch `n_mat` matrices of a codebook quant tensor via row-wise subspace error diffusion."""
    spec = CODEBOOKS[qtype]
    blk, bsz = quant_block_size(qtype)
    B = np.frombuffer(raw, dtype=np.uint8).reshape(-1, bsz)
    hdr, qs = B[:, : spec.header_bytes], B[:, spec.header_bytes :]
    table = np.array(spec.table, dtype=np.float32)

    unit_blk, off_blk = spec.unit_and_off(hdr)
    unit = unit_blk.astype(np.float32).reshape(n_mat, rows, n_per_row)
    off = off_blk.astype(np.float32).reshape(n_mat, rows, n_per_row) if off_blk is not None else np.zeros_like(unit)
    W = (unit.reshape(-1, blk) * table[spec.unpack(qs)]).reshape(n_mat, rows, n_per_row) + off

    grid = np.unique(table).astype(np.float32)
    code_of = np.array([int(np.flatnonzero(table == g)[0]) for g in grid], dtype=np.uint8)

    Qf = np.asarray(Q, dtype=np.float32)
    target = project_weight_matrix(W, Qf, s, norm_preserving=norm_preserving)
    safe = np.where(unit != 0, unit, 1.0).astype(np.float32)

    def _stats(Wq: np.ndarray) -> Tuple[float, float]:
        b = np.linalg.norm(np.einsum("dk,edc->ekc", Qf, W), axis=(1, 2))
        sub = np.linalg.norm(np.einsum("dk,edc->ekc", Qf, Wq - target), axis=(1, 2)) / np.maximum(b, 1e-30)
        err = np.linalg.norm((Wq - target).reshape(n_mat, -1), axis=1) / np.maximum(
            np.linalg.norm(W.reshape(n_mat, -1), axis=1), 1e-30
        )
        return float(sub.mean()), float(err.mean())

    # Baseline round-to-nearest comparison
    x0 = (target - off) / safe
    j0 = np.clip(np.searchsorted(grid, x0), 1, len(grid) - 1)
    near = np.where(np.abs(x0 - grid[j0 - 1]) <= np.abs(grid[j0] - x0), grid[j0 - 1], grid[j0]) * unit + off
    st_rtn = _stats(near)
    del near, x0, j0

    Wq = diffuse_grid(target, unit, grid, Qf, lam=lam, offset=off if off_blk is not None else None)
    st_diff = _stats(Wq)

    xf = ((Wq - off) / safe).reshape(-1, blk)
    jf = np.clip(np.searchsorted(grid, xf), 1, len(grid) - 1)
    gi = np.where(np.abs(xf - grid[jf - 1]) <= np.abs(grid[jf] - xf), jf - 1, jf)
    codes = code_of[gi]
    out = np.concatenate([hdr, spec.pack(codes)], axis=1)

    chk = (unit.reshape(-1, blk) * table[spec.unpack(out[:, spec.header_bytes :])]).reshape(Wq.shape) + off
    max_abs = max(float(np.abs(W).max()), 1.0)
    if not np.allclose(chk, Wq, rtol=1e-4, atol=1e-6 * max_abs):
        raise RuntimeError(f"Codebook repack verification failed for {quant_type_name(qtype)}")
    return out.tobytes(), st_rtn, st_diff


# ---- libggml ctypes fallback for non-codebook ggml types ----

class _GGMLQuantizer:
    def __init__(self, lib_dir: str | Path) -> None:
        ext = ".dylib" if sys.platform == "darwin" else ".so"
        libs: Dict[str, ctypes.CDLL] = {}
        for root, _, _ in os.walk(lib_dir):
            for so in ("libggml-base", "libggml-cpu", "libggml"):
                p = os.path.join(root, so + ext)
                if so not in libs and os.path.exists(p):
                    libs[so] = ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
        if not libs:
            raise FileNotFoundError(f"No libggml{ext} found under {lib_dir}")
        self._lib = next(l for l in libs.values() if hasattr(l, "ggml_quantize_chunk"))
        self._lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        self._lib.ggml_quantize_chunk.argtypes = [
            ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_float),
        ]

    def quantize(self, W: np.ndarray, qtype: int, nbytes: int) -> bytes:
        src = np.ascontiguousarray(W, dtype=np.float32)
        dst = ctypes.create_string_buffer(nbytes)
        imat = None
        if qtype in (int(GGMLType.IQ2_XXS), int(GGMLType.IQ2_XS), int(GGMLType.IQ1_S), int(GGMLType.IQ1_M)):
            ones = np.ones(src.shape[1], dtype=np.float32)
            imat = ones.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        n = self._lib.ggml_quantize_chunk(
            int(qtype),
            src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(dst, ctypes.c_void_p),
            0,
            src.shape[0],
            src.shape[1],
            imat,
        )
        if n != nbytes:
            raise RuntimeError(f"ggml_quantize_chunk returned {n} bytes, expected {nbytes}")
        return dst.raw


def feedback_requant(
    W: np.ndarray,
    qtype: int,
    nbytes: int,
    Q: np.ndarray,
    s: float,
    quantizer: _GGMLQuantizer,
    *,
    iters: int = 8,
    tol: float = 1.6,
    norm_preserving: bool = False,
) -> Tuple[bytes, Tuple[float, float], Tuple[float, float], int]:
    """Iterative subspace error-feedback requantization using libggml."""
    rows, n_per_row = W.shape
    Qf = np.asarray(Q, dtype=np.float32)
    target = project_weight_matrix(W, Qf, s, norm_preserving=norm_preserving)
    base = max(float(np.linalg.norm(Qf.T @ W)), 1e-30)
    scale = max(float(np.linalg.norm(W)), 1e-30)
    cur = target.copy()
    picked = 0
    raw_best = b""
    stats: List[Tuple[float, float]] = []
    for i in range(max(1, iters)):
        raw = quantizer.quantize(cur, qtype, nbytes)
        Wq = dequantize_gguf_tensor(raw, qtype, [n_per_row, rows])
        D = Qf.T @ (Wq - target)
        sub = float(np.linalg.norm(D) / base)
        err = float(np.linalg.norm(Wq - target) / scale)
        stats.append((sub, err))
        if i == 0 or (err <= tol * stats[0][1] and sub < stats[picked][0]):
            picked, raw_best = i, raw
        cur = cur - Qf @ D
    return raw_best, stats[0], stats[picked], picked


def _build_kind_map(edit: EditSpec, model_cfg: Optional[ModelConfig]) -> Dict[str, int]:
    mapping: Dict[str, int] = {}
    if model_cfg is not None:
        for comp in model_cfg.components:
            if comp.name in edit.comps:
                ci = edit.comps.index(comp.name)
                for suf in comp.gguf_suffixes:
                    key = suf.lstrip(".")
                    if key.endswith(".weight"):
                        key = key[: -len(".weight")]
                    mapping[key] = ci
    for k, cname in DEFAULT_GGUF_KIND.items():
        if cname in edit.comps and k not in mapping:
            mapping[k] = edit.comps.index(cname)
    return mapping


def patch_gguf_shard(
    gguf_path: str | Path,
    edit: EditSpec,
    *,
    libggml_dir: Optional[str | Path] = None,
    output_path: Optional[str | Path] = None,
    model_cfg: Optional[ModelConfig] = None,
    bake_cfg: Optional[BakeConfig] = None,
    on_tensor: Optional[Callable[[PatchTensorReport], None]] = None,
) -> PatchShardReport:
    """Patch one GGUF shard in place (or to `output_path`) with `edit`."""
    bcfg = bake_cfg or BakeConfig()
    src = Path(gguf_path)
    dst = Path(output_path) if output_path is not None else src
    if dst != src:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    hdr: GGUFHeader = read_gguf_header(dst)
    kind_map = _build_kind_map(edit, model_cfg)

    todo: List[Tuple[str, int, List[int], int, float, int, int]] = []
    for name, info in hdr.tensors.items():
        parts = name.split(".")
        if len(parts) < 4 or parts[0] != "blk" or not parts[1].isdigit() or parts[-1] != "weight":
            continue
        kind_key = ".".join(parts[2:-1])
        if kind_key not in kind_map:
            continue
        il, ci = int(parts[1]), kind_map[kind_key]
        if il < edit.n_layer and edit.scales[il, ci] != 0:
            todo.append((name, info.qtype, info.ne, info.offset, float(edit.scales[il, ci]), il, ci))
    todo.sort()

    quantizer: Optional[_GGMLQuantizer] = None

    def _get_quantizer() -> _GGMLQuantizer:
        nonlocal quantizer
        if quantizer is None:
            if libggml_dir is None:
                raise RuntimeError(
                    "Tensor quant type is not in the built-in pure-NumPy codebook set; "
                    "pass `libggml_dir` pointing to a llama.cpp build directory containing libggml."
                )
            quantizer = _GGMLQuantizer(libggml_dir)
        return quantizer

    def _patch_one(job: Tuple[str, int, List[int], int, float, int, int]) -> Tuple[int, bytes, PatchTensorReport]:
        name, qtype, ne, off, s, il, ci = job
        rows, n_per_row = int(ne[1]), int(ne[0])
        n_mat = int(ne[2]) if len(ne) > 2 else 1
        blk, bsz = quant_block_size(qtype)
        nbytes = rows * (n_per_row // blk) * bsz
        Q_mat = edit.basis_for(il, ci).astype(np.float32)
        if rows != Q_mat.shape[0]:
            raise ValueError(f"{name}: rows {rows} != basis dim {Q_mat.shape[0]}")

        # Unquantized F32 / F16 / BF16 direct projection
        if qtype in (int(GGMLType.F32), int(GGMLType.F16), int(GGMLType.BF16)):
            with open(dst, "rb") as f:
                f.seek(hdr.data_start + off)
                raw = f.read(nbytes * n_mat)
            W = dequantize_gguf_tensor(raw, qtype, ne).astype(np.float64)
            Qg = Q_mat.astype(np.float64)
            W2 = project_weight_matrix(W, Qg, s, norm_preserving=edit.norm_preserving)
            if qtype == int(GGMLType.F32):
                out_raw = np.ascontiguousarray(W2, dtype=np.float32).tobytes()
            elif qtype == int(GGMLType.F16):
                out_raw = np.ascontiguousarray(W2, dtype=np.float16).tobytes()
            else:
                from lucid2.edit.dtypes import f32_to_bf16_bytes
                from lucid2.edit.rounding import bf16_diffuse
                W3_f32 = bf16_diffuse(W2.astype(np.float32), Q_mat, lam=bcfg.diffuse_lambda) if bcfg.bf16_diffuse else W2.astype(np.float32)
                out_raw = f32_to_bf16_bytes(W3_f32)
            W3 = dequantize_gguf_tensor(out_raw, qtype, ne).astype(np.float64)
            base_norm = max(float(np.linalg.norm(np.einsum("dk,...dc->...kc", Qg, W))), 1e-30)
            sub = float(np.linalg.norm(np.einsum("dk,...dc->...kc", Qg, W3 - W2)) / base_norm)
            werr = float(np.linalg.norm(W3 - W2) / max(float(np.linalg.norm(W)), 1e-30))
            return off, out_raw, PatchTensorReport(name, quant_type_name(qtype), s, sub, sub, werr, werr, "direct", 0)

        # Pure-NumPy Codebook Error Diffusion path
        if bcfg.gguf_codebook_diffuse and qtype in CODEBOOKS:
            parts: List[bytes] = []
            chunk_stats: List[Tuple[int, Tuple[float, float], Tuple[float, float]]] = []
            ch = max(1, bcfg.gguf_expert_chunk)
            with open(dst, "rb") as f:
                f.seek(hdr.data_start + off)
                for e0 in range(0, n_mat, ch):
                    m = min(ch, n_mat - e0)
                    raw_chunk, st_rtn, st_diff = codebook_requant(
                        f.read(nbytes * m), qtype, m, rows, n_per_row, Q_mat, s,
                        lam=bcfg.diffuse_lambda, norm_preserving=edit.norm_preserving,
                    )
                    parts.append(raw_chunk)
                    chunk_stats.append((m, st_rtn, st_diff))
            tot = sum(m for m, _, _ in chunk_stats)
            s0 = sum(m * a[0] for m, a, _ in chunk_stats) / tot
            e0_val = sum(m * a[1] for m, a, _ in chunk_stats) / tot
            s1 = sum(m * b[0] for m, _, b in chunk_stats) / tot
            e1_val = sum(m * b[1] for m, _, b in chunk_stats) / tot
            return off, b"".join(parts), PatchTensorReport(
                name, quant_type_name(qtype), s, s0, s1, e0_val, e1_val, "codebook", 1
            )

        # Fallback: libggml ctypes iterative error-feedback loop
        qzr = _get_quantizer()
        parts_fb: List[bytes] = []
        st0_list, stp_list, picks = [], [], []
        with open(dst, "rb") as f:
            for e in range(n_mat):
                f.seek(hdr.data_start + off + e * nbytes)
                W = dequantize_gguf_tensor(f.read(nbytes), qtype, [n_per_row, rows])
                raw_best, st0, stp, pk = feedback_requant(
                    W, qtype, nbytes, Q_mat, s, qzr,
                    iters=bcfg.gguf_feedback_iters, tol=bcfg.gguf_weight_err_tol,
                    norm_preserving=edit.norm_preserving,
                )
                parts_fb.append(raw_best)
                st0_list.append(st0)
                stp_list.append(stp)
                picks.append(pk)
        rep = PatchTensorReport(
            name=name,
            qtype_name=quant_type_name(qtype),
            scale=s,
            subspace_err_init=float(np.mean([x[0] for x in st0_list])),
            subspace_err_final=float(np.mean([x[0] for x in stp_list])),
            weight_err_init=float(np.mean([x[1] for x in st0_list])),
            weight_err_final=float(np.mean([x[1] for x in stp_list])),
            method="feedback",
            picked_iter=int(round(float(np.mean(picks)))),
        )
        return off, b"".join(parts_fb), rep

    reports: List[PatchTensorReport] = []
    worst = 0.0
    with ThreadPoolExecutor(max_workers=max(1, bcfg.workers)) as pool, open(dst, "r+b") as out_f:
        futs = [pool.submit(_patch_one, j) for j in todo]
        for fut in futs:
            off, raw_bytes, rep = fut.result()
            out_f.seek(hdr.data_start + off)
            out_f.write(raw_bytes)
            worst = max(worst, rep.subspace_err_final)
            reports.append(rep)
            if on_tensor:
                on_tensor(rep)

    return PatchShardReport(
        path=str(dst),
        n_total_tensors=len(hdr.tensors),
        n_edited_tensors=len(reports),
        worst_subspace_err=worst,
        tensors=reports,
    )
