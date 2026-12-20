"""Tests for pure-NumPy floating-point/low-bit codecs and row-wise subspace error diffusion."""

import unittest
import numpy as np

from lucid2.edit.dtypes import (
    E2M1_GRID,
    E4M3_GRID,
    E4M3_LUT,
    E4M3_MAX,
    bf16_bytes_to_f32,
    dequant_mxfp8,
    dequant_nvfp4,
    e4m3_u8_to_f32,
    e8m0_u8_to_f32,
    f32_to_bf16_bytes,
    f32_to_e4m3_u8,
    f32_to_e8m0_u8,
    mxfp8_unit,
    nvfp4_unit,
    pack_nvfp4_from_grid,
    pow2_ceil,
)
from lucid2.edit.rounding import bf16_diffuse, diffuse_grid, nearest_grid, stochastic_grid


class TestDtypesAndRounding(unittest.TestCase):
    def test_bf16_roundtrip_and_rne(self):
        vals = np.array([0.0, -0.0, 1.0, -1.5, 3.1415926, 1e-10, 12345.0, -0.00390625], dtype=np.float32)
        raw = f32_to_bf16_bytes(vals)
        back = bf16_bytes_to_f32(raw, vals.shape)
        self.assertTrue(np.allclose(back, vals, rtol=1e-2, atol=1e-12))
        # Exact BF16 values must round-trip bit-identically
        raw2 = f32_to_bf16_bytes(back)
        self.assertEqual(raw, raw2)

    def test_e4m3_lut_and_roundtrip(self):
        self.assertEqual(len(E4M3_LUT), 256)
        self.assertTrue(np.isnan(E4M3_LUT[0x7F]))
        self.assertTrue(np.isnan(E4M3_LUT[0xFF]))
        self.assertAlmostEqual(float(np.nanmax(E4M3_LUT)), E4M3_MAX, places=5)
        self.assertAlmostEqual(float(np.nanmin(E4M3_LUT)), -E4M3_MAX, places=5)
        # All finite grid values must round-trip exactly through u8 encoding
        u8 = f32_to_e4m3_u8(E4M3_GRID)
        back = e4m3_u8_to_f32(u8)
        self.assertTrue(np.array_equal(back, E4M3_GRID))

    def test_ue8m0_and_pow2_ceil(self):
        s = np.array([0.5, 0.75, 1.0, 1.01, 2.0, 3.5, 16.0], dtype=np.float32)
        c = pow2_ceil(s)
        expected = np.array([0.5, 1.0, 1.0, 2.0, 2.0, 4.0, 16.0], dtype=np.float32)
        self.assertTrue(np.allclose(c, expected))
        u8 = f32_to_e8m0_u8(expected)
        self.assertTrue(np.allclose(e8m0_u8_to_f32(u8), expected))

    def test_fp8_error_diffusion_beats_rtn(self):
        rng = np.random.default_rng(7)
        R, C = 128, 64
        W = rng.normal(0.0, 0.5, size=(R, C)).astype(np.float32)
        Q, _ = np.linalg.qr(rng.normal(size=(R, 2)))
        Q = Q.astype(np.float32)
        target = W - 1.0 * (Q @ (Q.T @ W))

        unit = np.full_like(W, float(np.abs(target).max()) / E4M3_MAX * 2.0)  # intentionally coarse scale
        W_rtn = nearest_grid(target, unit, E4M3_GRID)
        W_sto = stochastic_grid(target, unit, E4M3_GRID, seed=42)
        W_dif = diffuse_grid(target, unit, E4M3_GRID, Q, lam=100.0)

        base = float(np.linalg.norm(Q.T @ W))
        err_rtn = float(np.linalg.norm(Q.T @ (W_rtn - target)) / base)
        err_sto = float(np.linalg.norm(Q.T @ (W_sto - target)) / base)
        err_dif = float(np.linalg.norm(Q.T @ (W_dif - target)) / base)

        self.assertLess(err_dif, 0.01)
        self.assertLess(err_dif, err_rtn * 0.2)
        self.assertLess(err_dif, err_sto)

    def test_nvfp4_error_diffusion_and_pack_roundtrip(self):
        rng = np.random.default_rng(11)
        E, R, C = 2, 256, 64
        # Build a valid NVFP4 tensor
        nibs = rng.integers(0, 16, size=(E, R, C), dtype=np.uint8)
        packed = (nibs[..., 0::2] | (nibs[..., 1::2] << 4)).astype(np.uint8)
        sc = rng.integers(40, 80, size=(E, R, C // 16), dtype=np.uint8)
        g = np.array([0.05, 0.08], dtype=np.float32)

        W = dequant_nvfp4(packed, sc, g)
        Q, _ = np.linalg.qr(rng.normal(size=(R, 1)))
        Q = Q.astype(np.float32)
        T = W - 1.0 * np.einsum("dk,ekc->edc", Q, np.einsum("dk,edc->ekc", Q, W))
        unit = nvfp4_unit(sc, g, W.shape)

        W_rtn = nearest_grid(T, unit, E2M1_GRID)
        W_dif = diffuse_grid(T, unit, E2M1_GRID, Q, lam=100.0)

        new_packed = pack_nvfp4_from_grid(W_dif, unit)
        W_back = dequant_nvfp4(new_packed, sc, g)
        self.assertTrue(np.allclose(W_back, W_dif, rtol=1e-5, atol=1e-6))

        base = float(np.linalg.norm(np.einsum("dk,edc->ekc", Q, W)))
        err_rtn = float(np.linalg.norm(np.einsum("dk,edc->ekc", Q, W_rtn - T)) / base)
        err_dif = float(np.linalg.norm(np.einsum("dk,edc->ekc", Q, W_back - T)) / base)
        self.assertGreater(err_rtn, 0.20)  # coarse 4-bit RTN loses a huge fraction!
        self.assertLess(err_dif, 0.03)     # error diffusion keeps leftover tiny!
        self.assertLess(err_dif, err_rtn * 0.15)

    def test_bf16_error_diffusion(self):
        rng = np.random.default_rng(3)
        R, C = 128, 64
        W = rng.normal(0.0, 1.0, size=(R, C)).astype(np.float32)
        Q, _ = np.linalg.qr(rng.normal(size=(R, 2)))
        Q = Q.astype(np.float32)
        target = W - 1.0 * (Q @ (Q.T @ W))

        W_dif = bf16_diffuse(target, Q, lam=100.0)
        W_stored = bf16_bytes_to_f32(f32_to_bf16_bytes(W_dif), W.shape)
        self.assertTrue(np.array_equal(W_dif, W_stored))
        sub_err = float(np.linalg.norm(Q.T @ (W_stored - target)) / np.linalg.norm(Q.T @ W))
        self.assertLess(sub_err, 0.005)


if __name__ == "__main__":
    unittest.main()
