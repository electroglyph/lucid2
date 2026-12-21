# SPDX-License-Identifier: Apache-2.0
"""Separate row rescaling from the dominant change of each independent writer."""

import math

import torch

from .projection import IneligibleFit


def _leading(delta):
    # Deterministic start and fixed reduction order, including on replay.
    def unit(x):
        return x / x.norm().clamp_min(1e-13)

    c = unit(delta[delta.square().sum(1).argmax()])
    for _ in range(9):
        u = unit(delta @ c)
        c = unit(u @ delta)
    return u, u @ delta


@torch.no_grad()
def extract(weight, delta):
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
        u, c = _leading(initial)
        for _ in range(5):
            scale = ((d - u[:, None] * c[None]) * w).sum(1) / energy
            residual = d - scale[:, None] * w
            u, c = _leading(residual)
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
    if getattr(session, "codec", None) is not None:
        return result
    for i, j in getattr(session, "oblique_sites", ()):
        module = session.writers[i][j]
        x = session.x[i, j]
        if (
            type(module) is torch.nn.Linear
            and module.weight.is_floating_point()
            and module.weight.ndim == 2
            and min(module.weight.shape) > 1
            and x.ndim == 2
            and x.size(1) == module.weight.size(1)
            and not any(
                hasattr(module, attr)
                for attr in ("s3_grid", "s3_project", "s3_deploy", "s3_storage")
            )
        ):
            result.add((i, j))
    return result


def prepare(session, params, writers):
    """Recover a recorded trial from stock or use a verified adapter decomposition."""
    if (
        not set(writers) <= session.principal_sites
        or not 0 < params["strength"] < math.inf
        or "parent" in params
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
        or template.get("writers") != params["writers"]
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
                u, c = extract(original, w.float() - original)
            except IneligibleFit:
                continue
            result[i, j] = u.cpu(), c.cpu()
    finally:
        session.restore()
        session.writer_stats = {}
    if not result:
        raise IneligibleFit("No independent principal direction in source trial")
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
