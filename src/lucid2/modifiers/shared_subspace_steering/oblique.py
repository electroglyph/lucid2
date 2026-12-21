# SPDX-License-Identifier: Apache-2.0
"""Covariance-minimizing writer edits with constrained local restoration."""

import torch

from .projection import IneligibleFit


def dual(rows, targets, ridge):
    """Ridge solve in sample space, scaled by mean sample energy."""
    gram = rows @ rows.T
    energy = gram.diagonal().mean()
    if not torch.isfinite(energy) or energy <= 0:
        raise IneligibleFit("No finite calibration energy outside steering span")
    gram.diagonal().add_(ridge * energy)
    return torch.linalg.solve(gram, targets)


def protect(x, coeff, p):
    """Subtract a ridge fit to the update on reference inputs only."""
    strength = p.get("input_protection", 0.0)
    if not strength:
        return coeff
    x, c = x.double(), coeff.double()
    repair = dual(x, x @ c.T, 0.1).T @ x
    return (c - strength * repair).to(coeff.dtype)


def references(session, i, j, weight, axes):
    # Reuse every execution of a tied writer, with only reference inputs.
    rows = session.visits.get((i, j), session.x[i, j])[: len(session.g[i])]
    if (
        weight.ndim != 2
        or rows.shape[-1] != weight.shape[1]
        or weight.shape[0] != len(axes)
    ):
        raise IneligibleFit("Oblique fit requires aligned linear writer inputs")
    return rows.flatten(0, -2).to(device=weight.device, dtype=torch.float32)


def factors(session, i, j, weight, axes, coeff, p):
    return fit(references(session, i, j, weight, axes), weight, axes, coeff, p)


def fit(x, weight, axes, coeff, p):
    """Solve in the writer's storage coordinates using only reference rows."""
    if x.ndim != 2 or x.shape[1] != weight.shape[1] or not len(x):
        raise IneligibleFit("Missing aligned oblique reference inputs")
    if axes.size(1) >= axes.size(0):
        raise IneligibleFit("No output dimensions remain for restoration")
    y = (x @ weight.float().T).double()
    x = x.double()
    u = axes.double()
    ridge = p["covariance_ridge"]
    # L = U + D, U.T D = 0. Minimize ||Y L||² + lambda ||D||²
    # without constructing a hidden-width covariance or projector.
    along = y @ u
    outside = y - along @ u.T
    # Y and the SVD axes were rounded to float32. If projection leaves
    # only roundoff, scaling ridge by that residual amplifies it instead.
    if outside.norm() <= torch.finfo(torch.float32).eps * y.norm() * 8:
        raise IneligibleFit("No resolvable energy outside steering span")
    d = -outside.T @ dual(outside, along, ridge)
    d -= u @ (u.T @ d)
    if not torch.isfinite(d).all() or d.norm() <= 1e-10:
        raise IneligibleFit("No usable oblique correction")
    # Fit the negative off-axis output drift on X. Keeping D as the
    # left factor constrains the repair to the steering null space.
    c = coeff.double()
    repair = dual(x, x @ c.T, ridge).T @ x
    alpha = p.get("input_protection", 0.0)
    # Heal only the remaining fraction off-axis. At full input protection
    # the two corrections coincide and must not be subtracted twice.
    along = c - alpha * repair
    repaired = c - (alpha + (1 - alpha) * p["healing"]) * repair
    return torch.cat((axes, d.float()), 1), torch.cat((along, repaired)).float()
