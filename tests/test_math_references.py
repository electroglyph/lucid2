# SPDX-License-Identifier: Apache-2.0
"""Independent primal and explicit matrix checks for production low-rank math."""

import pytest

torch = pytest.importorskip("torch")
from lucid2.modifiers.shared_subspace_steering.geometry import (
    fit_coefficients,
    writer_geometry,
    transport_targets,
    window_amounts,
)
from lucid2.modifiers.shared_subspace_steering.streams import allocation


@pytest.mark.parametrize("rows,features,split", [(7, 15, 2), (15, 7, 11), (8, 8, 4)])
@pytest.mark.parametrize("ridge", [0.001, 1.0, 100.0])
def test_dual_ridge_matches_augmented_least_squares(rows, features, split, ridge):
    rng = torch.Generator().manual_seed(119)
    x = torch.randn(rows, features, dtype=torch.float64, generator=rng)
    x[:, 0] = x[:, 1]
    y = torch.randn(rows, 3, dtype=torch.float64, generator=rng)
    scale = torch.tensor(
        [(0.5 / split) ** 0.5] * split
        + [(0.5 / (rows - split)) ** 0.5] * (rows - split),
        dtype=x.dtype,
    )[:, None]
    design = scale * x
    penalty = ridge * design.square().sum() / features
    augmented = torch.cat([design, penalty.sqrt() * torch.eye(features, dtype=x.dtype)])
    target = torch.cat([scale * y, y.new_zeros(features, 3)])
    expected = torch.linalg.lstsq(augmented, target).solution.T
    torch.testing.assert_close(
        fit_coefficients(x, y, split, ridge), expected, rtol=1e-9, atol=1e-10
    )


@pytest.mark.parametrize("writers,streams", [(2, 5), (5, 2), (3, 3)])
def test_damped_allocation_matches_primal_system(writers, streams):
    rng = torch.Generator().manual_seed(9)
    mix = torch.randn(writers, streams, generator=rng, dtype=torch.double)
    steps = torch.arange(writers, dtype=mix.dtype)
    weights = steps.square() / steps.square().mean() + 0.1
    primal = mix @ mix.T + torch.diag(0.1 / weights)
    expected = torch.linalg.solve(primal, mix)
    torch.testing.assert_close(allocation(mix, steps), expected)
    torch.testing.assert_close(allocation(mix, 100 * steps), expected)


def test_covariance_transport_matches_nondiagonal_moments():
    rng = torch.Generator().manual_seed(7)
    x = torch.randn(25, 5, dtype=torch.double, generator=rng)
    y = torch.randn(19, 5, dtype=torch.double, generator=rng) + 2
    y[:, 3] = y[:, 1] * 0.9 + y[:, 2]
    moved = x + transport_targets(y, x, "covariance")
    torch.testing.assert_close(moved.mean(0), y.mean(0))
    torch.testing.assert_close(
        torch.cov(moved.T, correction=0), torch.cov(y.T, correction=0)
    )


def test_low_rank_geometry_matches_materialized_operator():
    rng = torch.Generator().manual_seed(9)

    def rand(*shape):
        return torch.randn(*shape, generator=rng)

    basis, coeff, w, x, residual = (
        rand(13, 4),
        rand(4, 7),
        rand(13, 7),
        rand(5, 7),
        rand(5, 13),
    )
    stats = writer_geometry(basis, coeff, w, x, residual)
    delta = basis @ coeff
    assert stats["stable_rank"] == pytest.approx(
        float((delta.norm() / torch.linalg.matrix_norm(delta, 2)) ** 2), rel=2e-5
    )
    assert stats["relative_update"] == pytest.approx(
        float(delta.norm() / w.norm()), rel=2e-5
    )
    p = dict(
        writers=[[i, 0] for i in [0, 2, 5, 9]],
        center=2,
        decay=0.25,
        edge=0.8,
        strength=3.0,
    )
    amounts = window_amounts(p)
    assert sum(a * a for a in amounts.values()) == pytest.approx(9)
    assert amounts[0] / amounts[2] == pytest.approx(0.25)
    assert amounts[9] / amounts[2] == pytest.approx(0.2)


def test_extra_preservation_rows_keep_their_zero_targets():
    from lucid2.modifiers.shared_subspace_steering.projection import (
        InputProjection,
        projected_fit,
    )

    # One original reference, one extra zero-target guard, one target row.
    good, guard, bad = torch.eye(4)[:3].split(1)
    project = InputProjection(torch.eye(4)[3:])
    targets = torch.tensor([[2.0], [3.0]])
    actual = projected_fit(project, good, bad, targets, 1.0, extra=guard)
    expected = fit_coefficients(
        torch.cat([good, guard, bad]), torch.tensor([[2.0], [0.0], [3.0]]), 2, 1.0
    )
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "kernel", ["triangular", "trapezoid", "gaussian", "cosine", "constant"]
)
@pytest.mark.parametrize("width", [0.0, 2.0])
def test_depth_kernel_adapter_and_matrix_agree(kernel, width):
    from lucid2.search.kernels import (
        build_lora_scales_for_params,
        compute_scales_matrix,
    )

    params = dict(k=1, q_max=1.25, q_peak=7.0, q_width=width, q_min=0.25)
    options = dict(kernel_name=kernel, layer_lo=1, layer_hi=14)
    values = compute_scales_matrix(params, ["q"], 15, **options)[:, 0]
    assert values[7] == 1.25
    assert list(values) == list(reversed(values))
    adapters = [dict(layer=i, comp="q", cand=0) for i in range(15)]
    adapters.append(dict(layer=7, comp="q", cand=1))
    payload = build_lora_scales_for_params(adapters, params, **options)
    assert [p["id"] for p in payload] == [i for i, v in enumerate(values) if v]
    for item in payload:
        assert item["scale"] == pytest.approx(values[item["id"]], abs=5.1e-5)


@pytest.mark.parametrize("copies", [3, 5, 7])
def test_covariance_constant_rows_have_no_supported_variation(copies):
    x = torch.full((copies, 2), 0.1, dtype=torch.float64)
    reference = torch.tensor([[1.0, 1.0], [0.0, 1.0]], dtype=x.dtype)
    moved = x + transport_targets(reference, x, "covariance")
    torch.testing.assert_close(moved, reference.mean(0).expand_as(x))


@pytest.mark.parametrize(
    "magnitude,expected",
    [(1.0, 2.0), (1e-12, 2.0), (1e-25, 2.0), (1e20, 2.0), (0.0, 0.0)],
)
@pytest.mark.parametrize(
    "device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
)
def test_stable_rank_is_independent_of_nonzero_update_scale(
    magnitude, expected, device
):
    eye = torch.eye(2, device=device)
    stats = writer_geometry(eye, magnitude * eye, eye, eye, eye)
    assert stats["stable_rank"] == pytest.approx(expected)
    for metric in ("relative_update", "relative_displacement"):
        assert stats[metric] == pytest.approx(magnitude, abs=0, rel=1e-6)
