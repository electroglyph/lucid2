# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
import pytest

torch = pytest.importorskip("torch")
from lucid2.modifiers.shared_subspace_steering import geometry, ridge


def test_balanced_regression_and_shared_basis():
    gen = torch.Generator().manual_seed(8)

    def rand(n, d):
        return torch.randn(n, d, generator=gen, dtype=torch.float64)

    good = {i: rand(6, 5) for i in range(3)}
    bad = {i: rand(4, 5) for i in range(3)}
    source, basis, target = geometry.shared_targets(good, bad, 3)
    torch.testing.assert_close(basis.T @ basis, torch.eye(3, dtype=torch.float64))
    assert not target[:6].any()
    torch.testing.assert_close(target[6:], (good[source].mean(0) - bad[source]) @ basis)
    for width in [4, 12]:
        x = rand(10, width)
        coef = geometry.fit_coefficients(x, target, 6, 0.05)
        weights = torch.tensor([0.5 / 6] * 6 + [0.5 / 4] * 4, dtype=x.dtype)
        xt = x.T * weights
        gram = xt @ x
        gram.diagonal().add_(0.05 * gram.trace() / width)
        torch.testing.assert_close(coef.T, torch.linalg.solve(gram, xt @ target))


def test_suppression_without_gradients_and_redirection():
    w = torch.tensor([[1.0, 2.0, 3.0], [2.0, 1.0, 1.0]])
    direction = torch.tensor([1.0, 0.0])
    span = ridge.build_leak_span(direction, [])
    x = torch.ones(4, 3)
    clean = ridge.prepare_s_ridge(w, span, x, 2 * x)
    full = ridge.prepare_s_ridge(
        w, span, x, 2 * x, torch.tensor([0.0, 1.0]), orientation="contrast"
    )
    a, info = ridge.apply_prepared_ridge(w, clean, 0.0, 0.5, 1.0)
    b, _ = ridge.apply_prepared_ridge(w, full, 0.0, 0.5, 1.0)
    assert torch.equal(a, b) and info["redirect_atoms"] == 0 and clean.order is None
    torch.testing.assert_close(a.norm(dim=0), w.norm(dim=0))
    with pytest.raises(ValueError, match="gradient"):
        ridge.apply_prepared_ridge(w, clean, 0.6, 0.5, 1.0)
    edited, info = ridge.apply_prepared_ridge(w, full, 0.6, 0.3, 1.0)
    assert info["redirect_atoms"] == 1 and not torch.equal(edited, a)
    torch.testing.assert_close(edited.norm(dim=0), w.norm(dim=0))


@pytest.mark.parametrize("fraction", [0.1, 0.5, 1.0])
def test_local_fit_preserves_energy(fraction):
    from lucid2.modifiers.shared_subspace_steering.geometry import (
        local_displacement,
        mix_local,
    )

    good = torch.zeros(4, 3)
    bad = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 1.0], [-1.0, -2.0, 1.0]])
    axis, target = local_displacement(good, bad)
    assert torch.allclose(axis[:, 0], torch.tensor([1.0, 2.0, 0.0]) / 5**0.5)
    assert not target[:4].any()
    torch.testing.assert_close(target[4:], -bad @ axis)
    basis = torch.eye(3)[:, :1]
    coeff = torch.tensor([[3.0, 4.0]])
    local = torch.tensor([[0.0, 2.0]])
    u, v = mix_local(basis, coeff, axis, local, fraction)
    torch.testing.assert_close(u.T @ u, torch.eye(2))
    delta = u @ v
    torch.testing.assert_close(delta.norm(), coeff.norm())
    assert float(delta[1].square().sum()) == pytest.approx(25 * fraction)
    assert torch.equal(coeff, torch.tensor([[3.0, 4.0]]))
    with pytest.raises(ValueError, match="independent"):
        mix_local(basis, coeff, basis, local, fraction)


def test_shared_geometry_and_independent_coefficients():
    good = {i: torch.zeros(4, 5) for i in range(4)}
    bad = {i: -torch.eye(5)[i].repeat(4, 1) for i in good}
    bad[0] -= torch.eye(5)[:4]
    source, basis, targets = geometry.shared_targets(good, bad, 4, source=0)
    assert source == 0
    torch.testing.assert_close(basis.T @ basis, torch.eye(4))
    assert targets[:4].count_nonzero() == 0
    torch.testing.assert_close(targets[4:] @ basis.T, -bad[0])
    for width in (4, 7):
        x = torch.zeros(8, width)
        x[4:, :4] = torch.eye(4)
        delta = basis @ geometry.fit_coefficients(x, targets, 4, 1e-6)
        assert torch.linalg.matrix_rank(delta) == 4
        torch.testing.assert_close(x @ delta.T, targets @ basis.T)
    assert geometry.shared_targets(good, bad, 2)[1].shape == (5, 2)


def test_source_selection_and_rank_collapse():
    good = {i: torch.zeros(4, 2) for i in (0, 1)}
    bad = {
        0: torch.tensor([[1.0, 0.0], [-2.0, 0.0]] * 2),
        1: torch.tensor([[1.0, 0.0]] * 4),
    }
    source, basis, _ = geometry.shared_targets(good, bad, 4)
    assert source == 1 and basis.shape == (2, 1)
    with pytest.raises(ValueError, match="source layer"):
        geometry.shared_targets(good, bad, 4, 42)
