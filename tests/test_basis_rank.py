# SPDX-License-Identifier: Apache-2.0
"""Degenerate and partially observed subspaces, using synthetic directions only."""

import numpy as np
import pytest

from lucid2.analysis.basis import auto_basis_spec, build_basis, gain_corrected_basis
from lucid2.analysis.directions import DirectionSet
from lucid2.edit.spec import project_weight_matrix


def directions(**families):
    arrays = {
        name: np.asarray(rows, dtype=np.float32) for name, rows in families.items()
    }
    sep = {name: np.linalg.norm(x, axis=1) for name, x in arrays.items()}
    n = len(next(iter(sep.values())))
    return DirectionSet(arrays, {}, {}, sep, [str(i) for i in range(n)])


X, Y, Z = np.eye(3)
MISSING = np.full(3, np.nan)


@pytest.mark.parametrize("with_scores", [True, False])
def test_auto_uses_even_points_when_only_even_points_have_signal(with_scores):
    dirs = directions(chat=[MISSING, MISSING, Y, MISSING, Z, MISSING, MISSING])
    if not with_scores:
        dirs.separation.clear()
    result = build_basis(dirs, "auto")
    assert result.rank == 2
    np.testing.assert_allclose(
        result.basis @ result.basis.T, np.diag([0, 1, 1]), atol=1e-12
    )


def test_auto_disregards_unusable_direction_even_with_large_score():
    dirs = directions(chat=[MISSING, X, MISSING, MISSING, MISSING])
    dirs.separation["chat"][3] = 100
    result = build_basis(dirs, "auto")
    np.testing.assert_allclose(
        result.basis @ result.basis.T, np.diag([1, 0, 0]), atol=1e-12
    )


@pytest.mark.parametrize(
    "spec", ["auto", "svd:auto(1):1-3:chat", "svd:1:1-3:chat", "local", "points:1c"]
)
def test_no_basis_from_zero_measurements(spec):
    with pytest.raises(ValueError, match="direction|signal|rank"):
        build_basis(directions(chat=np.zeros((5, 3))), spec)


def test_auto_does_not_invent_a_second_axis_for_opposite_directions():
    dirs = directions(chat=[MISSING, Y, MISSING], think=[MISSING, -Y, MISSING])
    assert auto_basis_spec(dirs).startswith("svd:1:")
    basis = build_basis(dirs, "auto").basis
    np.testing.assert_allclose(basis @ basis.T, np.diag([0, 1, 0]), atol=1e-12)


def test_explicit_svd_rejects_null_vectors():
    dirs = directions(chat=[MISSING, Y, MISSING, Y, MISSING])
    with pytest.raises(ValueError, match="rank"):
        build_basis(dirs, "svd:2:1-3:chat")


@pytest.mark.parametrize("spec", ["points:0c", "points:-1c", "points:1t"])
def test_explicit_points_reject_missing_and_nonfinite_selections(spec):
    dirs = directions(chat=[MISSING, Y, X])
    with pytest.raises(ValueError, match="point|family|direction"):
        build_basis(dirs, spec)


def test_local_rank_deficiency_uses_measured_global_axes_to_fill_gaps():
    dirs = directions(
        chat=[MISSING, Z, MISSING, Y, MISSING], think=[MISSING, Z, MISSING, Y, MISSING]
    )
    b = build_basis(dirs, "local:2:0")
    for q in b.per_layer_basis:
        np.testing.assert_allclose(q @ q.T, np.diag([0, 1, 1]), atol=1e-12)
        np.testing.assert_allclose(q.T @ q, np.eye(2), atol=1e-12)


def test_local_caps_default_rank_at_number_of_independent_directions():
    dirs = directions(chat=[MISSING, Y, MISSING], think=[MISSING, Y, MISSING])
    b = build_basis(dirs, "local")
    assert b.rank == 1
    np.testing.assert_allclose(b.basis @ b.basis.T, np.diag([0, 1, 0]), atol=1e-12)


def test_local_keeps_last_layer_without_trailing_unused_point():
    dirs = directions(chat=[MISSING, Z, MISSING, Y])
    b = build_basis(dirs, "local:1:0")
    assert b.per_layer_basis.shape == (2, 3, 1)
    np.testing.assert_allclose(abs(b.basis_for_layer(1)[:, 0]), Y)


@pytest.mark.parametrize("gain", [np.zeros(3), [0, 2, 3], [1, 0, 0]])
def test_gain_correction_preserves_measured_span_for_every_candidate_prefix(gain):
    q = np.column_stack((X, (Y + Z) / np.sqrt(2), (Y - Z) / np.sqrt(2)))
    p = gain_corrected_basis(q, np.array(gain))
    assert p.shape == q.shape
    for k in range(1, 4):
        weighted = np.array(gain)[:, None] * q[:, :k]
        expected = weighted @ np.linalg.pinv(weighted)
        projected = project_weight_matrix(np.eye(3), p[:, :k], 1.0)
        np.testing.assert_allclose(projected, np.eye(3) - expected, atol=1e-12)
        np.testing.assert_allclose(
            p[:, :k], gain_corrected_basis(q[:, :k], np.array(gain)), atol=1e-12
        )


def test_zero_centered_gain_can_make_two_directions_dependent():
    q = np.column_stack(((X + Z) / np.sqrt(2), (X - Z) / np.sqrt(2), Y))
    p = gain_corrected_basis(q, np.array([1, 1, 0]))
    np.testing.assert_allclose(p @ p.T, np.diag([1, 1, 0]), atol=1e-12)
    np.testing.assert_array_equal(p[:, 1], np.zeros(3))


def test_gain_correction_refuses_nonfinite_values():
    with pytest.raises(ValueError, match="finite"):
        gain_corrected_basis(np.eye(3), np.array([1, np.nan, 1]))


@pytest.mark.parametrize("scores", [False, True])
def test_basis_diagnostics_only_list_available_directions(scores):
    from lucid2.analysis.basis import direction_stats_summary

    dirs = directions(chat=[MISSING, X, MISSING, MISSING, MISSING])
    if scores:
        dirs.separation["chat"][3] = 100.0
    else:
        dirs.separation.clear()
    stats = direction_stats_summary(dirs, "auto")
    assert stats["best"]["chat"] == ([["1", 1.0]] if scores else [])


def test_measured_gain_prefixes_cover_multiple_ranks():
    rng = np.random.default_rng(911)
    for dim in (3, 8, 31):
        q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
        for rank in (0, 1, dim // 2, dim):
            gains = rng.uniform(0.1, 1.0, size=dim)
            gains[rank:] = 0.0
            p = gain_corrected_basis(q, gains)
            for k in range(1, dim + 1):
                cols = gains[:, None] * q[:, :k]
                np.testing.assert_allclose(
                    p[:, :k] @ p[:, :k].T, cols @ np.linalg.pinv(cols), atol=1.0e-10
                )


def test_point_candidates_keep_their_order_and_repeated_columns():
    dirs = directions(chat=[MISSING, Y, X], think=[MISSING, Z, X])
    result = build_basis(dirs, "points:1t,1c,1t,2")
    np.testing.assert_array_equal(result.basis, np.column_stack((Z, Y, Z, X)))
    assert result.candidate_names == ["1t", "1c", "1t", "2"]
