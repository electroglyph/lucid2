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
