# SPDX-License-Identifier: Apache-2.0
"""Separate row rescaling from the dominant change of each independent writer."""

import math

import torch

from .projection import IneligibleFit
from .properties import plain_linear


class UnavailableSource(IneligibleFit):
    """Changing strength or protection cannot recover this source."""


def _leading(delta, legacy):
    # Deterministic start and fixed reduction order, including on replay.
    def unit(x):
        return x / x.norm().clamp_min(1e-13)

    def iterate(c):
        c = unit(c)
        for _ in range(9):
            u = unit(delta @ c)
            c = unit(u @ delta)
        return u, u @ delta

    rows = delta.square().sum(1)
    u, c = iterate(delta[rows.argmax()])
    if not legacy:
        # An orthogonal component can dominate across many small rows.
        # Its squared singular value is bounded by the remaining energy.
        fitted = c.square().sum()
        if rows.sum() > 2 * fitted:
            axis = unit(c)
            projection = delta @ axis
            i = (rows - projection.square()).argmax()
            v, b = iterate(delta[i] - projection[i] * axis)
            if b.norm() > c.norm():
                return v, b
    return u, c


@torch.no_grad()
def extract(weight, delta, *, legacy=False):
    """Fit D = diag(r) W + u c^T by alternating least squares. Keep only u c^T."""
    if weight.ndim != 2 or weight.shape != delta.shape or not weight.numel():
        raise ValueError("Principal update requires matching matrix shapes")
    if not weight.is_floating_point() or not delta.is_floating_point():
        raise ValueError("Principal update requires floating point matrices")
    w = weight.float()
    d = delta.to(w)
    if not (w.isfinite().all() and d.isfinite().all()):
        raise ValueError("Expected finite weights and principal update")
    energy = w.square().sum(1).clamp_min(1e-13)
    radial = (d * w).sum(1) / energy
    threshold = 8 * torch.finfo(d.dtype).eps * d.norm()
    independent = d - radial[:, None] * w
    initial_error = independent.norm()
    if initial_error <= threshold:
        raise IneligibleFit("No independent principal direction after row scaling")

    def fit(initial):
        u, c = _leading(initial, legacy)
        for _ in range(5):
            scale = ((d - u[:, None] * c[None]) * w).sum(1) / energy
            residual = d - scale[:, None] * w
            u, c = _leading(residual, legacy)
        return u, c, (residual - u[:, None] * c[None]).norm()

    u, c, error = fit(d)
    if error >= initial_error * (1 - 8 * torch.finfo(d.dtype).eps):
        other_u, other_c, other_error = fit(independent)
        if other_error < error:
            u, c = other_u, other_c
    if not (u.isfinite().all() and c.isfinite().all()) or c.norm() <= threshold:
        raise IneligibleFit("No finite principal direction")
    return u[:, None].contiguous(), c[None].contiguous()


def sites(session):
    """Only independently stored, active, unencoded linear outputs qualify."""
    result = set()
    codec = getattr(session, "codec", None)
    # Frozen expert banks and mixed checkpoints can keep individual writers dense.
    names = {}
    if codec is not None:
        formats = getattr(codec, "formats", {})
        names = {m: name for name, m in session.local.model.named_modules()
                 if formats.get(name) == "dense"}
    for i, j in getattr(session, "oblique_sites", ()):
        module = session.writers[i][j]
        project = getattr(module, "s3_project", None)
        if codec is not None:
            if (module not in names or getattr(project, "func", None) != getattr(codec, "project", None)
                    or getattr(project, "args", ()) != (names[module],)):
                continue
        elif hasattr(module, "s3_project"):
            continue
        x = session.x[i, j]
        if (
            plain_linear(module)
            and module.weight.is_floating_point()
            and module.weight.ndim == 2
            and min(module.weight.shape) > 1
            and x.ndim == 2
            and x.size(1) == module.weight.size(1)
            and not any(
                hasattr(module, attr)
                for attr in ("s3_grid", "s3_deploy", "s3_storage")
            )
        ):
            result.add((i, j))
    return result


def prepare(session, params, writers):
    """Recover a recorded trial from stock or use a verified adapter decomposition."""
    if (
        not set(writers) <= session.principal_sites
        or not 0 < params["strength"] < math.inf
        or ("parent" in params and not getattr(session, "memory", None))
    ):
        raise ValueError("Invalid principal writer selection")
    if params["basis"] == "adapter":
        factors = session.principal_factors
        if not set(writers) <= factors.keys() or "template" in params:
            raise ValueError("Missing principal adapter writer")
        return factors
    template = params.get("template", {})
    if (
        params["basis"] != "trial"
        or template.get("fit")
        not in {
            "regression",
            "joint",
            "oblique",
            "suppression",
            "redirection",
            "convolution",
        }
        or not set(writers) <= set(map(tuple, template.get("writers", ())))
        or params.get("refit_version", 1) not in (1, 2)
        or "parent" in template
        or "companion" in template
    ):
        raise ValueError("Invalid principal source trial")

    # Fit the actual stored delta, including the source fit's rounding. Reapply
    # from stock, so the source edit and its radial part never leak into the result.
    result = {}
    try:
        digest = session.apply(template)
        if not digest or digest != params["template_digest"]:
            raise ValueError("Principal source trial digest mismatch")
        for i, j in writers:
            w = session.writers[i][j].weight
            if w not in session.original:
                continue
            original = session.original[w].to(w.device).float()
            try:
                u, c = extract(original, w.float() - original, legacy=params.get("refit_version", 1) == 1)
            except IneligibleFit:
                continue
            result[i, j] = u.cpu(), c.cpu()
    finally:
        session.restore()
        session.writer_stats = {}
    if not result:
        raise UnavailableSource("No independent principal direction in source trial")
    return result


def projection(session, i, j, weight, params, factors):
    from .oblique import protect, references

    u, c = factors[i, j]
    basis = u.to(weight.device) * params["strength"]
    coeff = c.to(weight.device)
    if params.get("input_protection"):
        x = references(session, i, j, weight, basis)
        coeff = protect(x, coeff, params)
    return basis, coeff
