"""Exact bit-level pure-NumPy floating-point & low-bit quantization codecs.

Supports BF16, FP16, FP32, OCP FP8 E4M3 (`float8_e4m3fn`), UE8M0 (`float8_e8m0fnu`),
NVFP4 (E2M1 nibbles + E4M3 per-16 block scales + global scale), and MXFP8 (E4M3 + UE8M0
per-32 block scales) with ZERO required C/PyTorch dependencies (uses `ml_dtypes` when
installed, pure NumPy bit arithmetic otherwise).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

try:
    import ml_dtypes as _ml_dtypes
except ImportError:  # pragma: no cover
    _ml_dtypes = None


def bf16_u16_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    """Convert uint16 BF16 bit patterns to float32."""
    u32 = np.asarray(raw_u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Convert float32 array to uint16 BF16 using round-to-nearest-even."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # Handle NaNs cleanly: quiet them rather than overflowing
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    return np.where(is_nan, np.uint16(0x7FC0), rounded)


def bf16_bytes_to_f32(buf: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(buf, dtype=np.uint16).reshape(shape)
    return bf16_u16_to_f32(u16)


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    return f32_to_bf16_u16(arr).tobytes()


def _build_e4m3_lut() -> np.ndarray:
    codes = np.arange(256, dtype=np.uint8)
    sign = (codes & 0x80) != 0
    exp = ((codes & 0x7F) >> 3).astype(np.int32)
    man = (codes & 0x07).astype(np.float32)
    val = np.where(exp == 0, np.ldexp(man, -9), np.ldexp(1.0 + man / 8.0, exp - 7)).astype(np.float32)
    val = np.where(sign, -val, val)
    val[(codes & 0x7F) == 0x7F] = np.nan
    return val


E4M3_LUT: np.ndarray = _build_e4m3_lut()                         # 256 float32 values (with NaNs at 0x7F, 0xFF)
E4M3_POS_LUT: np.ndarray = E4M3_LUT[:0x7F].copy()                # 127 monotonic non-negative values 0..448
E4M3_GRID: np.ndarray = np.unique(E4M3_LUT[np.isfinite(E4M3_LUT)]).astype(np.float32)  # 253 sorted finite values
E4M3_MAX: float = 448.0

# Map each value in E4M3_GRID to its canonical uint8 code (0.0 -> 0x00)
_E4M3_GRID_CODES: np.ndarray = np.array(
    [0 if g == 0.0 else int(np.flatnonzero(E4M3_LUT == g)[0]) for g in E4M3_GRID],
    dtype=np.uint8,
)


def e4m3_u8_to_f32(raw_u8: np.ndarray) -> np.ndarray:
    """Decode raw uint8 OCP FP8 E4M3FN bytes into float32."""
    return E4M3_LUT[np.asarray(raw_u8, dtype=np.uint8)]


def f32_to_e4m3_u8(arr: np.ndarray) -> np.ndarray:
    """Encode float32 array to nearest finite OCP FP8 E4M3FN uint8 codes."""
    if _ml_dtypes is not None:
        clipped = np.clip(np.asarray(arr, dtype=np.float32), -E4M3_MAX, E4M3_MAX)
        return clipped.astype(_ml_dtypes.float8_e4m3fn).view(np.uint8)
    x = np.clip(np.asarray(arr, dtype=np.float32), -E4M3_MAX, E4M3_MAX)
    j = np.clip(np.searchsorted(E4M3_GRID, x), 1, len(E4M3_GRID) - 1)
    lo, hi = E4M3_GRID[j - 1], E4M3_GRID[j]
    pick = np.where((x - lo) <= (hi - x), j - 1, j)
    return _E4M3_GRID_CODES[pick]


def e4m3_grid_values_to_u8(grid_vals: np.ndarray) -> np.ndarray:
    """Exact uint8 encoding for values already snapped onto `E4M3_GRID`."""
    return f32_to_e4m3_u8(grid_vals)


def e8m0_u8_to_f32(raw_u8: np.ndarray) -> np.ndarray:
    """Decode uint8 UE8M0 power-of-two scales to float32: 2^(code - 127)."""
    u = np.asarray(raw_u8, dtype=np.uint8)
    out = np.ldexp(np.ones(u.shape, dtype=np.float32), u.astype(np.int32) - 127)
    return np.where(u == 255, np.nan, out).astype(np.float32)


def f32_to_e8m0_u8(scales: np.ndarray) -> np.ndarray:
    """Encode positive scales to UE8M0 power-of-two ceiling codes."""
    s = np.maximum(np.asarray(scales, dtype=np.float64), 2.0 ** -127)
    exp = np.ceil(np.log2(s)).astype(np.int32) + 127
    return np.clip(exp, 0, 254).astype(np.uint8)


def pow2_ceil(scales: np.ndarray) -> np.ndarray:
    """Round positive scales up to the next exact power of two representable in UE8M0."""
    return e8m0_u8_to_f32(f32_to_e8m0_u8(scales))


E2M1_LUT: np.ndarray = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
E2M1_POS: np.ndarray = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
E2M1_GRID: np.ndarray = np.array(
    [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
    dtype=np.float32,
)


def dequant_nvfp4(packed_u8: np.ndarray, block_scale_u8: np.ndarray, global_scale: np.ndarray) -> np.ndarray:
    """Dequantize ModelOpt NVFP4 tensor: packed (..., R, C/2), sc (..., R, C/16), g (...,) -> (..., R, C)."""
    packed = np.asarray(packed_u8, dtype=np.uint8)
    sc = np.asarray(block_scale_u8, dtype=np.uint8)
    g = np.asarray(global_scale, dtype=np.float32)

    out_shape = packed.shape[:-1] + (packed.shape[-1] * 2,)
    v = np.empty(out_shape, dtype=np.float32)
    v[..., 0::2] = E2M1_LUT[packed & 0x0F]
    v[..., 1::2] = E2M1_LUT[packed >> 4]

    unit = nvfp4_unit(sc, g, out_shape)
    return v * unit


def nvfp4_unit(block_scale_u8: np.ndarray, global_scale: np.ndarray, target_shape: Tuple[int, ...]) -> np.ndarray:
    """Compute per-element quantization unit `e4m3[sc] * global_scale` broadcast to `target_shape`."""
    sc = np.asarray(block_scale_u8, dtype=np.uint8)
    g = np.asarray(global_scale, dtype=np.float32)
    while g.ndim < sc.ndim:
        g = g[..., None]
    per_block = E4M3_LUT[sc] * g
    return np.repeat(per_block, 16, axis=-1).reshape(target_shape).astype(np.float32)


def pack_nvfp4_from_grid(Wq: np.ndarray, unit: np.ndarray) -> np.ndarray:
    """Pack grid-snapped NVFP4 float values back into uint8 nibble pairs (even=low, odd=high)."""
    safe = np.where(unit > 0, unit, 1.0).astype(np.float32)
    q = Wq / safe
    mag_val = np.abs(q)
    j = np.clip(np.searchsorted(E2M1_POS, mag_val), 1, len(E2M1_POS) - 1)
    mag = np.where((mag_val - E2M1_POS[j - 1]) <= (E2M1_POS[j] - mag_val), j - 1, j).astype(np.uint8)
    neg = ((q < 0) & (mag > 0)).astype(np.uint8)
    nib = (mag + (neg << 3)).astype(np.uint8)
    return np.ascontiguousarray(nib[..., 0::2] | (nib[..., 1::2] << 4), dtype=np.uint8)


def mxfp8_unit(block_scale_u8: np.ndarray, target_shape: Tuple[int, ...]) -> np.ndarray:
    """Compute per-element UE8M0 unit `2^(sc - 127)` expanded over 32-element blocks."""
    sc_f32 = e8m0_u8_to_f32(block_scale_u8)
    return np.repeat(sc_f32, 32, axis=-1).reshape(target_shape).astype(np.float32)


def dequant_mxfp8(e4m3_u8: np.ndarray, block_scale_u8: np.ndarray) -> np.ndarray:
    w = e4m3_u8_to_f32(e4m3_u8)
    return w * mxfp8_unit(block_scale_u8, w.shape)
