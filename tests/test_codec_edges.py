# SPDX-License-Identifier: Apache-2.0
"""Numerical boundary cases for the optional and NumPy-only weight codecs."""

import numpy as np
import pytest

from lucid2.edit import dtypes as dt
from lucid2.edit.rounding import bf16_diffuse, diffuse_grid


@pytest.mark.parametrize("fallback", [False, True])
def test_fp8_saturates_and_rounds_every_midpoint_to_even(monkeypatch, fallback):
    if fallback:
        monkeypatch.setattr(dt, "_ml_dtypes", None)
    # Positive codes are sorted by magnitude. The even code wins a tie.
    p = dt.E4M3_POS_LUT
    mid = (p[:-1] + p[1:]) / 2
    x = np.concatenate(
        (mid, np.nextafter(mid, 0), np.nextafter(mid, np.float32(np.inf)), p)
    )
    down = np.arange(len(mid), dtype=np.uint8)
    expected = np.concatenate(
        (down + down % 2, down, down + 1, np.arange(len(p), dtype=np.uint8))
    )
    for sign in (0, 128):
        actual = dt.f32_to_e4m3_u8(-x if sign else x)
        np.testing.assert_array_equal(actual, expected | sign)


@pytest.mark.parametrize("fallback", [False, True])
def test_fp8_handles_special_values_and_signed_zero(monkeypatch, fallback):
    if fallback:
        monkeypatch.setattr(dt, "_ml_dtypes", None)
    x = np.array(
        [-0.0, -1e-10, 1e-10, np.nan, -np.nan, np.inf, -np.inf], dtype=np.float32
    )
    np.testing.assert_array_equal(
        dt.f32_to_e4m3_u8(x), [128, 128, 0, 127, 255, 126, 254]
    )


def test_e8m0_uses_exact_ceiling_at_every_exponent():
    codes = np.arange(255)
    powers = np.ldexp(np.ones(len(codes)), codes - 127)
    np.testing.assert_array_equal(dt.f32_to_e8m0_u8(powers), codes)
    np.testing.assert_array_equal(
        dt.f32_to_e8m0_u8(np.nextafter(powers, np.inf)), np.minimum(codes + 1, 254)
    )
    np.testing.assert_array_equal(dt.f32_to_e8m0_u8(np.nextafter(powers, 0)), codes)


def test_e8m0_handles_special_codes_without_arithmetic_warnings():
    with np.errstate(all="raise"):
        codes = np.arange(256, dtype=np.uint8)
        vals = dt.e8m0_u8_to_f32(codes)
        assert np.isnan(vals[-1])
        np.testing.assert_array_equal(dt.f32_to_e8m0_u8(vals), codes)
        np.testing.assert_array_equal(
            dt.f32_to_e8m0_u8([0.0, np.inf, np.nan]), [0, 254, 255]
        )


@pytest.mark.parametrize("exponent", [-100, 100])
def test_diffusion_selects_nearest_first_row_at_extreme_finite_scales(exponent):
    unit = np.full((1, 2), 2.0**exponent, dtype=np.float32)
    target = unit * np.array([[0.875, -0.125]], dtype=np.float32)
    with np.errstate(over="raise", invalid="raise"):
        actual = diffuse_grid(target, unit, np.array([-1.0, 0.0, 1.0]), np.ones((1, 1)))
    np.testing.assert_array_equal(actual, unit * [[1, 0]])


@pytest.mark.parametrize("exponent", [-100, 100])
def test_bfloat_diffusion_first_row_matches_nearest_at_extreme_magnitudes(exponent):
    target = np.ldexp(np.array([[1.006, -1.001]], dtype=np.float32), exponent)
    with np.errstate(over="raise", invalid="raise"):
        actual = bf16_diffuse(target, np.ones((1, 1)))
    expected = dt.bf16_u16_to_f32(dt.f32_to_bf16_u16(target))
    np.testing.assert_array_equal(actual, expected)


def test_bfloat_diffusion_never_selects_an_infinite_neighbor_for_finite_targets():
    x = np.finfo(np.float32).max
    target = np.array([[x, -x]], dtype=np.float32)
    with np.errstate(over="raise", invalid="raise"):
        actual = bf16_diffuse(target, np.ones((1, 1)))
    np.testing.assert_array_equal(
        actual, dt.bf16_u16_to_f32(np.array([[0x7F7F, 0xFF7F]], dtype=np.uint16))
    )


def test_nvfp4_grid_preserves_signed_zero_codes():
    raw = np.array([[0x08, 0x80, 0x88, 0, 0x1A, 0x42, 0x35, 0xAF]], dtype=np.uint8)
    unit = np.ones((1, 16), dtype=np.float32)
    decoded = dt.dequant_nvfp4(raw, np.array([[56]], dtype=np.uint8), np.array(1.0))
    np.testing.assert_array_equal(dt.pack_nvfp4_from_grid(decoded, unit), raw)


def test_nvfp4_packer_rejects_odd_column_count():
    values = np.array([[0.0, 1.0, 2.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="even"):
        dt.pack_nvfp4_from_grid(values, np.ones_like(values))


@pytest.mark.parametrize("kind", ["bf16", "grid", "projection"])
def test_weight_axis_must_match_basis_rows_even_if_broadcastable(kind):
    from lucid2.edit.spec import project_weight_matrix

    w = np.ones((1, 2), dtype=np.float32)
    q = np.eye(2, 1)
    with pytest.raises(ValueError, match="basis"):
        if kind == "grid":
            diffuse_grid(w, w, np.array([0.0, 1.0]), q)
        elif kind == "projection":
            project_weight_matrix(w, q, 1.0)
        else:
            bf16_diffuse(w, q)


def test_bfloat_preserves_scalar_shape():
    x = np.array(1.25, dtype=np.float32)
    assert dt.f32_to_bf16_u16(x).shape == x.shape


@pytest.mark.parametrize("fallback", [True, False])
def test_e4m3_preserves_all_256_codes_including_nan_signs(monkeypatch, fallback):
    if fallback:
        monkeypatch.setattr(dt, "_ml_dtypes", None)
    codes = np.arange(256, dtype=np.uint8)
    np.testing.assert_array_equal(dt.f32_to_e4m3_u8(dt.e4m3_u8_to_f32(codes)), codes)
