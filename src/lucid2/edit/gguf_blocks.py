# SPDX-License-Identifier: Apache-2.0
"""Native GGUF block layouts shared by the reader and codebook patcher."""

from dataclasses import dataclass
from enum import IntEnum
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from .dtypes import E4M3_LUT, e8m0_u8_to_f32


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
    TQ1_0 = 34
    TQ2_0 = 35
    MXFP4 = 39
    NVFP4 = 40
    Q1_0 = 41
    Q2_0 = 42
    F8_E4M3 = 43
    PTQ1_0 = 143


# Storage sizes from ggml-common.h are also needed for untouched tensors on
# mixed-type shards. Knowing a layout does not imply a decoder or an encoder.
QUANT_SIZES: Dict[int, Tuple[int, int]] = {
    GGMLType.F32: (1, 4),
    GGMLType.F16: (1, 2),
    GGMLType.Q4_0: (32, 18),
    GGMLType.Q4_1: (32, 20),
    GGMLType.Q5_0: (32, 22),
    GGMLType.Q5_1: (32, 24),
    GGMLType.Q8_0: (32, 34),
    GGMLType.Q8_1: (32, 36),  # two fp16 header fields
    GGMLType.Q2_K: (256, 84),
    GGMLType.Q3_K: (256, 110),
    GGMLType.Q4_K: (256, 144),
    GGMLType.Q5_K: (256, 176),
    GGMLType.Q6_K: (256, 210),
    GGMLType.Q8_K: (256, 292),
    GGMLType.IQ2_XXS: (256, 66),
    GGMLType.IQ2_XS: (256, 74),
    GGMLType.IQ3_XXS: (256, 98),
    GGMLType.IQ1_S: (256, 50),
    GGMLType.IQ4_NL: (32, 18),
    GGMLType.IQ3_S: (256, 110),
    GGMLType.IQ2_S: (256, 82),
    GGMLType.IQ4_XS: (256, 136),
    GGMLType.I8: (1, 1),
    GGMLType.I16: (1, 2),
    GGMLType.I32: (1, 4),
    GGMLType.I64: (1, 8),
    GGMLType.F64: (1, 8),
    GGMLType.IQ1_M: (256, 56),
    GGMLType.BF16: (1, 2),
    GGMLType.TQ1_0: (256, 54),
    GGMLType.TQ2_0: (256, 66),
    GGMLType.MXFP4: (32, 17),
    GGMLType.NVFP4: (64, 36),
    GGMLType.Q1_0: (128, 18),
    GGMLType.Q2_0: (64, 18),
    GGMLType.F8_E4M3: (1, 1),
    GGMLType.PTQ1_0: (128, 28),
}


# ---- Codebook definitions (header_bytes, unit_fn, unpack_fn, pack_fn, table, [offset_fn]) ----


def _nib_lohi(qs: np.ndarray) -> np.ndarray:
    return np.concatenate([qs & 0x0F, qs >> 4], axis=1)


def _pack_lohi(c: np.ndarray) -> np.ndarray:
    h = c.shape[1] // 2
    return (c[:, :h] | (c[:, h:] << 4)).astype(np.uint8)


def _q2_unpack(qs: np.ndarray) -> np.ndarray:
    return ((qs[:, :, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3).reshape(
        len(qs), -1
    )


def _q2_pack(c: np.ndarray) -> np.ndarray:
    c = c.reshape(len(c), -1, 4).astype(np.uint8) << np.array(
        [0, 2, 4, 6], dtype=np.uint8
    )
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
    d = hdr[:, 0:2].copy().view(np.float16).astype(np.float32)  # (N, 1)
    scales_h = hdr[:, 2:4].copy().view(np.uint16).reshape(-1, 1)  # (N, 1)
    scales_l = hdr[:, 4:8]  # (N, 4)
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


_IQ4_TABLE = tuple(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
)
_FP4_TABLE = tuple([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12])


@dataclass(frozen=True)
class CodebookSpec:
    header_bytes: int
    unit_and_off: Callable[[np.ndarray], Tuple[np.ndarray, Optional[np.ndarray]]]
    unpack: Callable[[np.ndarray], np.ndarray]
    pack: Callable[[np.ndarray], np.ndarray]
    table: Tuple[float, ...]

    def decode(self, blocks):
        """Use exactly the same scales, offsets and code order for reads and edits."""
        unit, offset = self.unit_and_off(blocks[:, : self.header_bytes])
        codes = self.unpack(blocks[:, self.header_bytes :])
        weights = np.asarray(self.table, dtype=np.float32)[codes] * unit
        if offset is not None:
            weights += offset
        return weights, unit, offset, codes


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
    int(GGMLType.Q1_0): CodebookSpec(
        header_bytes=2,
        unit_and_off=lambda h: (np.repeat(_f16(h), 128, axis=1), None),
        unpack=lambda b: np.unpackbits(b, axis=1, bitorder="little"),
        pack=lambda c: np.packbits(c, axis=1, bitorder="little"),
        table=(-1, 1),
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
        unit_and_off=lambda h: (
            np.repeat((e8m0_u8_to_f32(h[:, 0]) * 0.5).reshape(-1, 1), 32, axis=1),
            None,
        ),
        unpack=_nib_lohi,
        pack=_pack_lohi,
        table=_FP4_TABLE,
    ),
    int(GGMLType.NVFP4): CodebookSpec(
        header_bytes=4,
        unit_and_off=lambda h: (
            np.repeat((E4M3_LUT[h & 0x7F] * 0.5).reshape(-1, 4), 16, axis=1),
            None,
        ),
        unpack=_nv_unpack,
        pack=_nv_pack,
        table=_FP4_TABLE,
    ),
}
