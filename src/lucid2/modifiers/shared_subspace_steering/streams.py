# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
import torch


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


def stream_targets(good, bad, injection, source, window, rank):
    """Allocate the target stream displacements across the active writers."""
    n = len(good[source])
    contrast = torch.stack([good[i].mean(0) - bad[i].mean(0) for i in window])
    changes = contrast.diff(dim=0).norm(dim=(1, 2))
    first = changes.median() if len(changes) else contrast.new_tensor(1.0)
    mix = torch.stack([injection[i][n:].double().mean(0) for i in window])
    alloc = allocation(mix, torch.cat([first[None], changes]).double()).float()
    basis = stream_basis(good[source].mean(0) - bad[source].mean(0), rank)
    goal = (good[source].mean(0) - bad[source]) @ basis
    targets = torch.zeros(len(window), n + len(goal), basis.shape[1])
    targets[:, n:] = torch.einsum("ws,bsr->wbr", alloc, goal)
    return basis, dict(zip(window, targets))
