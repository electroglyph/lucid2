# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Experimental input-space preservation for S³ fits."""

import weakref

import torch


def tensor_layout(t):
    """Identify a logical view independently of the storage mutation counter."""
    return (
        weakref.ref(t.untyped_storage()), t.storage_offset(), t.shape,
        t.stride(), t.dtype, t.device, t.is_neg(),
    )


def tensor_stamp(t):
    """Identify a tensor view without retaining its storage or copying its contents."""
    if t.is_inference():
        return object()  # No mutation counter. Always refit.
    return tensor_layout(t), t._version


class IneligibleFit(ValueError):
    """A mathematically valid proposal is unavailable for this calibration."""


class InputProjection:
    """Remove the numerical row span of an independent calibration panel."""

    def __init__(self, references, columns=None, *, dtype=torch.float64, rtol=None):
        self.columns = columns
        x = references if columns is None else references[:, columns]
        if x.ndim != 2 or not x.numel() or not x.isfinite().all():
            raise ValueError("Expected a nonempty finite calibration matrix")
        _, values, axes = torch.linalg.svd(x.to(dtype), full_matrices=False)
        cutoff = (
            values[0] * max(x.shape) * torch.finfo(x.dtype).eps
            if rtol is None
            else values[0] * rtol
        )
        self.axes = axes[values > cutoff]
        if len(self.axes) == x.shape[1]:
            raise IneligibleFit("No unprotected input dimension remains")

    def __call__(self, rows):
        """Apply the same factored projector to design rows and coefficient rows."""
        x = rows if self.columns is None else rows[:, self.columns]
        y = x.to(self.axes.dtype)
        result = (y - (y @ self.axes.T) @ self.axes).to(rows.dtype)
        if self.columns is None:
            return result
        sparse = torch.zeros_like(rows)
        sparse[:, self.columns] = result
        return sparse


def projected_fit(project, good, bad, targets, ridge, extra=None):
    """Solve S³'s balanced ridge in the complement of the protected span."""
    from .geometry import fit_coefficients

    if extra is not None:
        good = torch.cat((extra, good))
        targets = torch.cat((targets.new_zeros(len(extra), targets.size(1)), targets))
    design = project(torch.cat((good, bad)))
    return project(fit_coefficients(design, targets, len(good), ridge))


def adaptive_protect(rows, coeff, basis):
    """Find the benign input directions most affected by this particular edit.

    Use calibration only. Weight the sample covariance by squared output
    displacement, then protect its effective rank inside the active columns.
    """
    columns = coeff.ne(0).any(0).nonzero().flatten()
    if len(columns) < 2 or not len(rows):
        return coeff, None
    x = rows.to(coeff)[:, columns].float()
    c = coeff[:, columns].float()
    response = x @ c.T
    energy = (
        ((response @ (basis.float().T @ basis.float()).to(x)) * response)
        .sum(1)
        .clamp_min(0)
    )
    if not torch.isfinite(energy).all():
        raise ValueError("Nonfinite preservation response")
    if not energy.max():
        return coeff, None
    weighted = (
        torch.nn.functional.normalize(x, dim=1)
        * (energy / energy.max()).sqrt()[:, None]
    )
    # The panel is much narrower than the FFN. Work in sample space.
    values, vectors = torch.linalg.eigh((weighted @ weighted.T).double())
    keep = values > values[-1] * max(weighted.shape) * torch.finfo(x.dtype).eps
    values = values[keep]
    if not len(values):
        return coeff, None
    rank = min(
        len(columns) - 1,
        len(values),
        max(1, round(float(values.sum().square() / values.square().sum()))),
    )
    axes = (vectors[:, -rank:].T @ weighted.double()) / values[-rank:].sqrt()[:, None]
    axes = torch.linalg.qr(axes.T, mode="reduced").Q.T.float()
    protected = c - (c @ axes.T) @ axes
    result = coeff.clone()
    result[:, columns] = protected.to(coeff)
    guard = x.new_zeros(rank, coeff.shape[1])
    guard[:, columns] = axes * (x @ axes.T).norm(dim=0)[:, None]
    return result, guard
