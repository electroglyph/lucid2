# SPDX-License-Identifier: Apache-2.0
"""Screen stock principal windows using calibration-only writer measurements."""

from math import isfinite, isqrt
from statistics import median

import torch

from lucid2.modifiers.shared_subspace_steering.principal import fit_stock, stock_inputs
from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit

GATE = {
    "output_mix": 0.0,
    "column_fraction": 0.075,
    "gate_ridge": 0.035,
    "reference_weight": 64.0,
}


def writer_shape(module):
    """Read logical dimensions without decoding a packed weight property."""
    if hasattr(module, "out_features") and hasattr(module, "in_features"):
        return module.out_features, module.in_features
    return tuple(module.weight.shape)


def cycle_length(session):
    """Find the shortest repeated layout, allowing an incomplete final cycle."""
    memory = getattr(session, "memory", None) or {}
    get_layers = getattr(getattr(session, "local", None), "get_layers", None)
    layers = get_layers() if callable(get_layers) else None
    layout = []
    for i in range(max(session.writers) + 1):
        if i not in session.writers:
            layout.append(None)
            continue
        writer = session.writers[i][0]
        parent = None
        if layers is not None:
            for module in layers[i].modules():
                if any(child is writer for child in module.children()):
                    parent = (type(module), getattr(module, "sliding_window", None))
                    break
        storage = getattr(writer, "s3_storage", None)
        shape = tuple(storage.shape) if storage is not None else writer_shape(writer)
        eligible = tuple(
            (j, writer_shape(module))
            for j, module in enumerate(session.writers[i])
            if (i, j) in getattr(session, "stock_sites", session.principal_sites)
        )
        layout.append((i in memory, parent, shape, eligible))
    for length in range(1, len(layout) // 2 + 1):
        if layout[length:] == layout[:-length]:
            return length
    return 1


def folds(n, m):
    # Use local generators so planning cannot change model generation seeds.
    for seed in range(4):
        gen = torch.Generator().manual_seed(seed)
        a, b = torch.randperm(n, generator=gen), torch.randperm(m, generator=gen)
        for side in (0, 1):
            g, h = a[side::2], b[side::2]
            yield g, h, a[1 - side :: 2], b[1 - side :: 2]


@torch.no_grad()
def measure(session, sites):
    """Compare native output separation with held-out background gate response."""
    measurements = {}
    for i, j in sites:
        g, b = session.g[i], session.b[i]
        n = len(g)
        if min(n, len(b)) < 4:
            continue
        w = session.writers[i][j].weight.float()
        try:
            x = stock_inputs(session, i, j).to(w)
        except IneligibleFit:
            continue
        if len(x) != n + len(b) or g.shape[-1] != w.size(0):
            continue
        y = (x @ w.T).reshape(len(x), -1, w.size(0))
        gap = (y[:n].flatten(0, 1).mean(0) - y[n:].flatten(0, 1).mean(0)).norm()
        relative = float(gap / y[n:].norm(dim=-1).mean().clamp_min(1e-12))
        guards = getattr(session, "guards", {}).get((i, j))
        drift = []
        for a, z, ref, target in folds(n, len(b)):
            train = torch.cat((a, z + n))
            guard = (
                guards[train] if guards is not None and len(guards) == len(x) else None
            )
            try:
                _, c = fit_stock(w, x[train], g[a], b[z], guard, GATE)
            except IneligibleFit:
                break
            response = x @ c.flatten()
            signal = response[target + n].mean()
            if signal <= 0:
                break
            drift.append(float(response[ref].square().mean().sqrt() / signal))
        else:
            leakage = median(drift)
            if isfinite(relative) and isfinite(leakage):
                measurements[i, j] = relative, leakage
    return measurements


def quality(sites, measurements):
    rows = [measurements[k] for k in sites if k in measurements]
    if not rows:
        return 0.0
    return (
        len(rows)
        / len(sites)
        * median(r[0] for r in rows)
        / max(1e-8, median(r[1] for r in rows))
    )


def ranked(windows, measurements, cycle):
    """Compare like widths first and retain every window for exploration."""
    if not measurements or len(windows) < 2:
        return windows
    groups = {}
    for sites in windows:
        layers = sorted({i for i, _ in sites})
        aligned = cycle > 1 and layers[0] % cycle == 0 and (layers[-1] + 1) % cycle == 0
        groups.setdefault((aligned, len(layers)), []).append(sites)
    for group in groups.values():
        group.sort(key=lambda sites: -quality(sites, measurements))
    depth = len({i for i, _ in measurements})
    # Start between a single cycle and the whole decoder, then diversify widths.
    width = cycle * max(1, isqrt(depth // cycle))
    order = sorted(groups, key=lambda key: (not key[0], abs(key[1] - width)))
    return [
        groups[key][index]
        for index in range(max(map(len, groups.values())))
        for key in order
        if index < len(groups[key])
    ]


def measured_period(branch, measurements):
    """Prefer a repeated phase when it predicts unseen layers better than a constant."""
    layers = {}
    for site in branch:
        if site in measurements:
            layers.setdefault(site[0], []).append(site)
    values = {i: quality(group, measurements) for i, group in layers.items()}
    if len(values) < 4:
        return 1
    total = sum(values.values())
    best = sum((v - (total - v) / (len(values) - 1)) ** 2 for v in values.values())
    period = 1
    for length in range(2, len(values) // 2 + 1):
        counts, sums = [0] * length, [0.0] * length
        for i, v in values.items():
            counts[i % length] += 1
            sums[i % length] += v
        if min(counts) < 2:
            continue
        error = sum(
            (v - (sums[i % length] - v) / (counts[i % length] - 1)) ** 2
            for i, v in values.items()
        )
        if error < best:
            period, best = length, error
    return period


def patterns(sites, measurements, cycle):
    for feed_forward in (False, True):
        branch = [site for site in sites if bool(site[1]) == feed_forward]
        found = False
        for pattern in branch_patterns(branch, measurements, cycle):
            if feed_forward:
                pattern["periodic_branch"] = "feed_forward"
            yield pattern
            found = True
        if found:
            return


def branch_patterns(branch, measurements, cycle):
    if len({i for i, _ in branch}) < 4:
        return
    periods = {2, cycle} if cycle > 1 else {measured_period(branch, measurements)}
    for period in sorted(periods):
        if period < 2:
            continue
        phases = {}
        for site in branch:
            phases.setdefault(site[0] % period, []).append(site)
        if len(phases) < 2 or any(
            len({i for i, _ in group}) < 2 for group in phases.values()
        ):
            continue
        scores = {k: quality(group, measurements) for k, group in phases.items()}
        if cycle == 1 and max(scores.values()) == min(scores.values()):
            continue
        for phase in sorted(scores, key=lambda k: (-scores[k], k)):
            yield {"period": period, "phase": phase, "modulation": 4 / 3}
