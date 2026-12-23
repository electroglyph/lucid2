# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
"""S³ suppression and redirection adapted from electroglyph's fork at 3c24d48c93d5, modifiers/liber_conv.py."""

from dataclasses import dataclass

import torch
from torch import Tensor


def build_leak_span(r_unit: Tensor, op_specs: list[dict]) -> Tensor:
    """Orthonormal S = span{Q, D_k Q} over all diag post-ops.

    r_unit: (D,) refusal direction. Always includes Q itself (covers
    identity/residual blends). Returns (D, k) with k <= 1 + total taps.
    """
    vecs = [r_unit.detach().float().reshape(-1)]
    for spec in op_specs:
        for tap in spec.get("taps", []):
            d = torch.as_tensor(tap, dtype=torch.float32, device=r_unit.device)
            if d.numel() == vecs[0].numel():
                vecs.append(d * vecs[0])
    M = torch.stack(vecs, dim=1)  # (D, m)
    # A dependent early tap makes the corresponding QR column arbitrary.
    # SVD retains the actual span even when later taps add new directions.
    U, values, _ = torch.linalg.svd(M, full_matrices=False)
    return U[:, values > 1e-6 * values.max()].contiguous()


@dataclass(frozen=True)
class RidgeStats:
    span: Tensor
    projection: Tensor
    strengths: Tensor | None
    good_power: Tensor
    bad_power: Tensor
    order: Tensor | None
    norms: Tensor
    target: Tensor | None
    orientation: Tensor | None


@torch.no_grad()
def prepare_s_ridge(
    W_base: Tensor,
    S: Tensor,
    Xg: Tensor,
    Xb: Tensor,
    a: Tensor | None = None,
    *,
    direction: Tensor | None = None,
    orientation: str = "unsigned",
    ranking: str = "power",
) -> RidgeStats:
    """Keep only trial-independent statistics of the original writer."""
    W = W_base.float()
    if a is None:
        return RidgeStats(
            S,
            S.T @ W,
            None,
            Xg.float().square().mean(0),
            Xb.float().square().mean(0),
            None,
            W.norm(dim=0, keepdim=True),
            None,
            None,
        )
    target = a.reshape(-1)
    target = target - S @ (S.T @ target)
    # Avoid amplifying roundoff when the target is entirely in the span.
    length = target.norm()
    target = torch.where(
        length > 1e-6 * a.norm(), target / length.clamp_min(1e-12), 0.0
    )
    proj = S.T @ W
    strength = proj.norm(dim=0)
    mg = Xg.float().square().mean(dim=0)
    mb = Xb.float().square().mean(dim=0)
    # S is an arbitrary orthonormal basis. Its first vector has no stable
    # sign. Use the original direction for signed attribution.
    contrast = Xb.float().mean(0) - Xg.float().mean(0)
    alpha = direction.to(W) @ W if direction is not None else None
    if orientation == "contrast":
        signs = contrast.sign()
    elif orientation == "projection" and alpha is not None:
        signs = alpha.sign()
    elif orientation == "unsigned":
        signs = torch.ones_like(strength)
    else:
        raise ValueError("Invalid ridge orientation or missing direction")
    if ranking == "efficiency" and alpha is not None:
        score = contrast * alpha / (alpha.abs() * mg.sqrt()).clamp_min(1e-10)
    elif ranking == "power":
        score = mb.sqrt() * strength
    else:
        raise ValueError("Invalid ridge ranking or missing direction")
    order = score.argsort(descending=True, stable=True)
    return RidgeStats(
        S, proj, strength, mg, mb, order, W.norm(dim=0, keepdim=True), target, signs
    )


@torch.no_grad()
def apply_prepared_ridge(
    W_base: Tensor,
    stats: RidgeStats,
    gamma: float,
    top_fraction: float,
    lambda_preserve: float,
    preserve_col_norms: bool = True,
) -> tuple[Tensor, dict]:
    """Apply a trial to the same unmodified weight used to prepare stats."""
    mb = stats.bad_power
    rho = mb / (mb + lambda_preserve * stats.good_power + 1e-8)
    base = W_base.float()
    W = base - stats.span @ (rho.unsqueeze(0) * stats.projection)
    k = 0
    if gamma:
        if (
            stats.target is None
            or stats.orientation is None
            or stats.order is None
            or stats.strengths is None
        ):
            raise ValueError("Redirection requires gradient calibration")
        width = W_base.shape[1]
        k = max(1, min(width, round(top_fraction * width)))
        beta = rho * stats.strengths * stats.orientation
        beta[stats.order[k:]] = 0
        W.add_(gamma * torch.outer(stats.target, beta))
    if preserve_col_norms:
        length = W.norm(dim=0, keepdim=True)
        # A fully removed nonzero column has no direction to normalize.
        W.mul_(stats.norms / length.clamp_min(1e-30))
        W = torch.where(length > 0, W, base)
    return W, {"redirect_atoms": k, "span_rank": stats.span.shape[1]}


def dominant_projection(weight, direction, spec, strength):
    """Suppress or reflect the dominant direction after depthwise mixing."""
    w = weight.float()
    u = build_leak_span(direction.to(w.device), [spec])[:, :1]
    if not u.numel():
        raise ValueError("Empty convolution span")
    candidate = torch.addmm(w, u, u.T @ w, alpha=-strength)
    norm = candidate.norm(dim=1, keepdim=True)
    return torch.where(
        norm > 1e-12,
        candidate * (w.norm(dim=1, keepdim=True) / norm.clamp_min(1e-12)),
        w,
    )
