# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
import torch

from .geometry import fit_coefficients, transport_targets


def stream_retention(layers, injection):
    """Opt in only for decoders exposing fixed diagonal carry on every block."""
    if not injection:
        return None
    readers = [getattr(layer, "s3_stream_retention", None) for layer in layers]
    if all(reader is None for reader in readers):
        return None
    if not all(callable(reader) for reader in readers):
        raise ValueError("Incomplete stream retention coverage")
    width = next(iter(injection.values())).shape[-1]
    values = []
    for i, reader in enumerate(readers):
        keep = reader()
        if (
            not torch.is_tensor(keep)
            or not keep.is_floating_point()
            or keep.shape != (width,)
        ):
            raise ValueError(f"Invalid stream retention at block {i}")
        keep = keep.detach().float().cpu()
        if not ((keep >= 0) & (keep <= 1)).all():
            raise ValueError(f"Invalid stream retention at block {i}")
        values.append(keep)
    return torch.stack(values)


def window_injection(injection, window, retention):
    """Transport block-exit writes to the last writer's exit, including gaps."""
    if retention is None or len(window) == 1:
        return injection
    end = max(window)
    # The captured injection already includes the writer block's FFN carry.
    tail = retention[min(window) + 1 : end + 1].flip(0).cumprod(0)
    return {
        i: injection[i] if i == end else injection[i] * tail[end - i - 1]
        for i in window
    }


def stream_basis(contrast, rank):
    """Keep opposing stream directions even when their average vanishes."""
    _, values, vh = torch.linalg.svd(contrast.double(), full_matrices=False)
    axes = vh[values > values[0] * 1e-6][:rank]
    if not len(axes):
        raise ValueError("Empty S³ stream contrast")
    signs = axes.gather(1, axes.abs().argmax(1, keepdim=True)).sign()
    return (axes * signs).T.float().contiguous()


def allocation(mix, steps):
    """Damped right inverse of the writers' mean stream injection map.

    Penalize large writes at sites with little stock contrast change. Normalize
    inside each window so uniform rescaling of the residuals has no effect.
    """
    power = steps.square()
    power = power / power.mean(-1, keepdim=True).clamp_min(1e-20)
    weighted = mix * (power + 0.1).unsqueeze(-1)
    gram = mix.mT @ weighted
    gram.diagonal(dim1=-2, dim2=-1).add_(0.1)
    return torch.linalg.solve(gram, weighted.mT).mT


def stream_targets(good, bad, injection, source, window, rank, *, geometry="centroid"):
    """Allocate the target stream displacements across the active writers."""
    basis, _, targets = stream_plan(
        good, bad, injection, source, window, rank, geometry=geometry
    )
    return basis, targets


def stream_plan(good, bad, injection, source, window, rank, *, geometry):
    n = len(good[source])
    alloc = stream_allocation(good, bad, injection, window, n)
    basis, goal = stream_goal(good, bad, source, rank, geometry)
    return basis, goal, distribute(alloc, goal, n, window)


def stream_allocation(good, bad, injection, window, n):
    contrast = torch.stack([good[i].mean(0) - bad[i].mean(0) for i in window])
    changes = contrast.diff(dim=0).norm(dim=(1, 2))
    first = changes.median() if len(changes) else contrast.new_tensor(1.0)
    mix = torch.stack([injection[i][n:].double().mean(0) for i in window])
    return allocation(mix, torch.cat([first[None], changes]).double()).float()


def stream_goal(good, bad, source, rank, geometry):
    basis = stream_basis(good[source].mean(0) - bad[source].mean(0), rank)
    if geometry == "centroid":
        goal = (good[source].mean(0) - bad[source]) @ basis
    else:
        # Transport each stream separately before allocating across writers.
        ref, inputs = good[source] @ basis, bad[source] @ basis
        goal = torch.stack(
            [
                transport_targets(g, b, geometry)
                for g, b in zip(ref.unbind(1), inputs.unbind(1), strict=True)
            ],
            1,
        )
    return basis, goal


def distribute(alloc, goal, n, window):
    targets = torch.zeros(len(window), n + len(goal), goal.shape[-1])
    targets[:, n:] = torch.einsum("ws,bsr->wbr", alloc, goal)
    return dict(zip(window, targets))


class StreamFit:
    """One writer's scaled gate and reduced-rank displacement in a window."""

    def __init__(self, target):
        self.displacements = target[:, None].double()
        self.scaled = {}

    def fit_scaled_inputs(self, i, x, n_good, ridge, *, project=None):
        """One balanced solve for the binary gate and all peak displacements."""
        sites = x.size(1) if x.ndim == 3 else 1
        x = x.reshape(-1, x.shape[-1]).double()
        rms = x.square().mean(0).sqrt()
        rms.clamp_min_(0.1 * rms.square().mean().sqrt().clamp_min(1e-12))
        normalized = x / rms
        n = n_good * sites
        # Opening targets only. All guard sites and reference rows stay zero.
        y = x.new_zeros(len(x), 1 + self.displacements[0].numel())
        y[n::sites, 0] = 1
        y[n::sites, 1:] = self.displacements.flatten(1)
        coef = fit_coefficients(normalized, y, n, ridge * x.shape[1] / len(x)) / rms
        # Undoing channel scaling can reintroduce protected components.
        if project is not None:
            coef = project(coef)
        # Cache the small regularized cross-product for reduced-rank regression.
        z = y[n::sites, 1:]
        gram = z.T @ (x[n::sites] @ coef[1:].T)
        if not torch.isfinite(coef).all() or not torch.isfinite(gram).all():
            raise ValueError(f"Nonfinite scaled S³ fit at layer {i}")
        self.scaled[i, ridge] = coef, (gram + gram.T) / 2

    def displaced(self, i, p, mix):
        coef, gram = self.scaled[i, p.ridge]
        axes = self.displacements.shape[-1]
        # Collapse streams with the same window allocation used by the gate.
        combine = torch.kron(
            mix.contiguous()[None],
            torch.eye(axes, dtype=mix.dtype, device=mix.device)[: p.rank].contiguous(),
        )
        fit = combine @ coef[1:]
        if p.rank > 1:
            direction = torch.linalg.eigh(combine @ gram @ combine.T).eigenvectors[
                :, -1:
            ]
            fit = direction @ (direction.T @ fit)
        return fit.float()


def stream_coefficients(x, target, n, p, guard=None):
    """Fit allocated stream requests with a binary gate or a displacement."""
    from types import SimpleNamespace

    from .projection import InputProjection, adaptive_protect

    mode = p["input_fit"]
    design = torch.stack([x, guard], dim=1) if guard is not None else x
    project = InputProjection(x[:n]) if p["preservation"] == "projected" else None
    if project is not None:
        design = project(design)
    if mode == "displacement":
        if guard is not None:
            design = design.flatten(0, 1)
            target = torch.stack([target, torch.zeros_like(target)], dim=1).flatten(
                0, 1
            )
        fit_rows = n * (2 if guard is not None else 1)
        coeff = fit_coefficients(design, target, fit_rows, p["ridge"])
    elif mode == "gate":
        sites = 2 if guard is not None else 1
        flat = design.flatten(0, 1) if sites == 2 else design
        labels = flat.new_zeros(len(flat), 1)
        labels[n * sites :: sites] = 1.0
        gate = fit_coefficients(
            flat, labels, n * sites, p["ridge"] * flat.shape[1] / len(flat)
        )
        coeff = target[n:].mean(0)[:, None] * gate
    else:
        fit = StreamFit(target[n:])
        fit.fit_scaled_inputs(0, design, n, p["ridge"], project=project)
        if mode == "scaled_gate":
            coeff = (
                target[n:].mean(0)[:, None] * fit.scaled[0, p["ridge"]][0][:1].float()
            )
        elif mode == "scaled_displacement":
            params = SimpleNamespace(rank=target.shape[1], ridge=p["ridge"])
            coeff = fit.displaced(0, params, fit.displacements.new_ones(1))
        else:
            raise ValueError("Invalid stream input fit")
    if project is not None:
        coeff = project(coeff)
    if p["preservation"] == "adaptive":
        coeff, _ = adaptive_protect(
            x[:n], coeff, torch.eye(len(coeff), device=x.device)
        )
    return coeff
