# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Shared residual targets and regression from electroglyph's fork at 3c24d48c93d5, modifiers/raven.py."""

import math

import torch

from .projection import IneligibleFit


def residual_contrasts(good, bad):
    """Compute layer contrasts and split-half agreement once per calibration."""
    if good.keys() != bad.keys() or any(
        min(len(good[i]), len(bad[i])) < 2 for i in good
    ):
        raise ValueError(
            "Split-half calibration requires two rows per group at every layer"
        )
    contrasts, scores = {}, {}
    for i, g in good.items():
        b = bad[i]
        delta = g.mean(0) - b.mean(0)
        if not torch.isfinite(delta).all():
            raise ValueError(f"Nonfinite S³ residual at layer {i}")
        a = g[::2].mean(0) - b[::2].mean(0)
        c = g[1::2].mean(0) - b[1::2].mean(0)
        scores[i] = float(
            torch.nn.functional.cosine_similarity(a.flatten(), c.flatten(), dim=0)
        )
        if delta.norm() > 1e-10:
            contrasts[i] = delta
    if not contrasts:
        raise ValueError("No residual contrast for S³")
    return contrasts, scores


def shared_targets(good, bad, rank, source=None, *, geometry="centroid"):
    """Estimate a common residual basis and per-prompt displacement coordinates."""
    contrasts, scores = residual_contrasts(good, bad)
    if source is None:
        source = max(contrasts, key=scores.get)
    directions = {i: d / d.norm() for i, d in contrasts.items()}
    return source_targets(good, bad, rank, source, directions, geometry=geometry)


def transport_targets(reference, inputs, geometry):
    """Estimate displacement in shared S³ coordinates using calibration only."""
    if (
        reference.ndim != 2
        or inputs.ndim != 2
        or reference.shape[1] != inputs.shape[1]
        or not len(reference)
        or not len(inputs)
    ):
        raise ValueError("Expected two nonempty matrices of equal feature width")
    x, y = inputs.double(), reference.double()
    mu = x.mean(0)
    goal = y.mean(0)
    if geometry == "translation":
        return (goal - mu).expand_as(x).to(inputs)
    if geometry == "quantile":
        # Map each axis separately, assigning tied observations the same value.
        out = torch.empty_like(x)
        for j in range(x.size(1)):
            _, inverse, counts = torch.unique(
                x[:, j], sorted=True, return_inverse=True, return_counts=True
            )
            idx = (counts.cumsum(0) - counts.double() / 2) * len(y) / len(x) - 0.5
            idx = idx.clamp(0, len(y) - 1)
            values = y[:, j].sort().values
            mapped = torch.lerp(
                values[idx.floor().long()], values[idx.ceil().long()], idx.frac()
            )
            out[:, j] = mapped[inverse]
        return (out - x).to(inputs)
    if geometry not in ("covariance", "excess"):
        raise ValueError("Unknown S³ target geometry")
    x0, y0 = x - mu, y - goal
    # Remove residual mean roundoff before inverting the supported spectrum.
    # Otherwise even a constant column can appear to have nonzero variance.
    x0 = x0 - x0.mean(0)
    y0 = y0 - y0.mean(0)
    cx = x0.T @ x0 / len(x)
    cy = y0.T @ y0 / len(y)
    if geometry == "excess":
        # Preserve shared variation. Shrink only the excess input variance
        # along positive eigenvectors of the calibration covariance gap.
        gap, axes = torch.linalg.eigh(cx - cy)
        active = axes[:, gap > 0]
        src = (x0 @ active).square().mean(0)
        dst = (y0 @ active).square().mean(0)
        ratio = (dst / src.clamp_min(torch.finfo(src.dtype).tiny)).clamp(0, 1).sqrt()
        return (goal - mu + ((x0 @ active) * (ratio - 1)) @ active.T).to(inputs)
    # Symmetric Gaussian transport on the numerically supported input space.
    eig, u = torch.linalg.eigh(cx)
    keep = eig > eig.max() * len(eig) * torch.finfo(eig.dtype).eps
    u = u[:, keep]
    scale = eig[keep].sqrt()
    root = (u * scale) @ u.T
    inv = (u / scale) @ u.T
    d, v = torch.linalg.eigh(root @ cy @ root)
    transform = inv @ (v * d.clamp_min(0).sqrt()) @ v.T @ inv
    return (goal + x0 @ transform - x).to(inputs)


def source_targets(good, bad, rank, source, directions, *, geometry="centroid"):
    """Fit one source using the normalized directions shared across sources."""
    if rank < 1:
        raise ValueError("Rank must be positive")
    if source not in directions:
        raise ValueError(f"No usable residual contrast at source layer {source}")
    first = directions[source]
    basis = first[:, None]
    if rank > 1:
        contrasts = torch.stack(list(directions.values())).double()
        axis = first.double().clone()
        axis /= axis.norm()
        rest = contrasts - (contrasts @ axis)[:, None] * axis
        _, values, vh = torch.linalg.svd(rest, full_matrices=False)
        extra = vh[values > 1e-6][: rank - 1].T
        basis = torch.cat((basis, extra.to(first)), dim=1)
    # Each target example can request a different mixture of the shared axes.
    g, b = good[source], bad[source]
    targets = g.new_zeros(len(g) + len(b), basis.shape[1])
    if geometry == "centroid":
        targets[len(g) :] = (g.mean(0) - b) @ basis
    else:
        targets[len(g) :] = transport_targets(g @ basis, b @ basis, geometry)
    return source, basis, targets


def fit_coefficients(x, targets, n_good, ridge):
    """Balanced multi-output dual ridge. Return one row per shared axis."""
    if not 0 < n_good < len(x) or len(targets) != len(x) or ridge <= 0:
        raise ValueError("Expected aligned groups and positive ridge")
    dtype = x.dtype
    x = x.double()
    scale = x.new_full((len(x), 1), 0.5 / (len(x) - n_good))
    scale[:n_good] = 0.5 / n_good
    scale.sqrt_()
    design = x * scale
    gram = design @ design.T
    gram.diagonal().add_(ridge * gram.trace().clamp_min(1e-12) / x.shape[1])
    return (torch.linalg.solve(gram, scale * targets).T @ design).to(dtype)


def local_displacement(good, bad):
    """One axis of target variation per writer, independent of the shared source."""
    centered = (bad - bad.mean(0)).double()
    values, vectors = torch.linalg.eigh(centered @ centered.T)
    if values[-1] <= 0:
        raise IneligibleFit("Local fit needs nonconstant target residuals")
    axis = (centered.T @ vectors[:, -1:] / values[-1].sqrt()).to(bad)
    # Canonicalize the sign so calibration caches replay deterministically.
    if axis[axis.abs().argmax(), 0] < 0:
        axis.neg_()
    target = bad.new_zeros(len(good) + len(bad), 1)
    target[len(good) :] = (good.mean(0) - bad) @ axis
    return axis, target


def local_basis(basis, axis):
    """Append the unit component of the local axis outside the shared span."""
    orthogonal = axis - basis @ (basis.T @ axis)
    length = orthogonal.norm()
    if length <= 1e-6:
        raise IneligibleFit("Local fit has no independent component")
    return torch.cat([basis, orthogonal / length], 1)


def mix_local(basis, coefficients, axis, local, fraction):
    """Allocate squared Frobenius energy between orthogonal output spaces."""
    if not 0 < fraction <= 1:
        raise ValueError("Local fraction must be in (0, 1]")
    size = local.norm()
    if size <= 1e-12:
        raise IneligibleFit("Local fit has no independent component")
    scaled = local * (coefficients.norm() * math.sqrt(fraction) / size)
    return local_basis(basis, axis), torch.cat(
        [coefficients * math.sqrt(1 - fraction), scaled], 0
    )


def window_amounts(p, *, parallel=False):
    """Normalize squared energy unless stream allocation already did so."""
    layers = [i for i, _ in p["writers"]]
    if "center" not in p:
        return dict.fromkeys(layers, p["strength"] / (1 if parallel else len(layers)))
    center = p["center"]
    if center not in layers:
        raise ValueError("Invalid window center")
    if len(layers) == 1:
        return {center: p["strength"]}
    lo, hi = min(layers), max(layers)
    weights = {}
    for i in layers:
        span = center - lo if i < center else hi - center
        edge = p["edge"] if i == hi and hi > center else 1.0
        weights[i] = p["decay"] ** (abs(i - center) / max(1, span)) * edge
    norm = 1.0 if parallel else math.sqrt(sum(w * w for w in weights.values()))
    return {i: p["strength"] * w / norm for i, w in weights.items()}


def secondary_gains(x, targets, n, fit):
    """Shrink secondary axes by out-of-fold improvement over zero displacement."""
    if min(n, len(x) - n) < 2:
        raise IneligibleFit("Independent axes need two samples per group")
    predictions = torch.empty_like(targets)
    indices = torch.arange(len(x), device=x.device)
    for fold in (0, 1):
        test = indices % 2 == fold
        train = ~test
        coeff = fit(x[train], targets[train], int(train[:n].sum()), train)
        predictions[test] = x[test] @ coeff.T
    # Weighted least squares gain for each independent held-out prediction.
    weights = x.new_full((len(x), 1), 1 / (len(x) - n))
    weights[:n] = 1 / n
    signal = (weights * predictions * targets).sum(0)
    power = (weights * predictions.square()).sum(0)
    gains = (signal / power.clamp_min(1e-12)).clamp(0, 1)
    gains[0] = 1
    return gains


def writer_geometry(basis, coeff, weight, inputs, residuals, injection=None):
    """Measure the low-rank operator without forming a full weight-space SVD."""
    r = torch.linalg.qr(basis, mode="r").R
    # Rescale before squaring, so small and large updates retain the same
    # stable rank. A binary scale preserves the original coefficient bits.
    peak = coeff.abs().amax()
    exponent = torch.frexp(peak).exponent
    scale = torch.ldexp(torch.ones_like(peak), exponent - 1)
    coeff = coeff / scale
    gram = r @ (coeff @ coeff.T) @ r.T
    energy = gram.trace().clamp_min(0)
    largest = torch.linalg.eigvalsh(gram)[-1]
    displacement = (inputs @ coeff.T) @ r.T
    if injection is not None:
        displacement = displacement * injection.to(inputs).norm(dim=-1, keepdim=True)
    return {
        "stable_rank": float(energy / torch.where(largest > 0, largest, 1.0)),
        "relative_update": float(
            scale * energy.sqrt() / weight.float().norm().clamp_min(1e-12)
        ),
        "relative_displacement": float(
            scale * displacement.norm() / residuals.norm().to(inputs).clamp_min(1e-12)
        ),
    }


def balanced_amounts(amounts, stats):
    """Penalize large weight and residual changes equally, preserving window energy."""
    active = [
        i
        for i in amounts
        if stats[i]["relative_displacement"] > 0 and stats[i]["relative_update"] > 0
    ]
    if not active:
        raise IneligibleFit("No measurable regression displacement")
    costs = dict.fromkeys(active, 0.0)
    for metric in ("relative_update", "relative_displacement"):
        energy = math.fsum(stats[i][metric] ** 2 for i in active)
        for i in active:
            costs[i] += stats[i][metric] ** 2 / energy
    adjusted = {
        i: amounts[i] / math.sqrt(costs[i]) if i in costs else 0.0 for i in amounts
    }
    norm = math.hypot(*adjusted.values())
    if not norm:
        raise IneligibleFit("No active regression writer")
    scale = math.hypot(*amounts.values()) / norm
    return {i: v * scale for i, v in adjusted.items()}
