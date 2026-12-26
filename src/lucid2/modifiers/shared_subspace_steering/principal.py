# SPDX-License-Identifier: Apache-2.0
"""Separate row rescaling from the dominant change of each independent writer."""

import math

import torch

from .projection import IneligibleFit
from .properties import plain_linear


class UnavailableSource(IneligibleFit):
    """Changing strength or protection cannot recover this source."""


def _leading(delta):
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
    """Refit active independent writers with recoverable stock and deployed weights."""
    result = set()
    codec = getattr(session, "codec", None)
    # Frozen expert banks and mixed checkpoints can keep individual writers dense.
    names = {}
    refit = getattr(codec, "refit_writer", None)
    if codec is not None:
        formats = getattr(codec, "formats", {})
        names = {m: name for name, m in session.local.model.named_modules()
                 if (callable(refit) and hasattr(m, "s3_storage")) or formats.get(name) == "dense"}
    for i, j in getattr(session, "oblique_sites", ()):
        module = session.writers[i][j]
        project = getattr(module, "s3_project", None)
        if callable(refit) and module in names and hasattr(module, "s3_storage"):
            x = session.x[i, j]
            if (x.ndim == 2 and x.size(1) == module.in_features
                    and min(module.in_features, module.out_features) > 1
                    and refit(names[module], module)):
                result.add((i, j))
            continue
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


def stock_sites(session):
    """Include measured writers with a verified storage projection for stock fits."""
    result = session.principal_sites.copy()
    codec = getattr(session, "codec", None)
    names = (
        {m: n for n, m in session.local.model.named_modules()}
        if codec is not None
        else {}
    )
    for i, j in sorted(set(session.oblique_sites) - result):
        m = session.writers[i][j]
        x = session.x[i, j]
        if (
            not isinstance(m, torch.nn.Linear)
            or x.ndim != 2
            or min(m.in_features, m.out_features) < 2
            or x.size(1) != m.in_features
        ):
            continue
        project = getattr(m, "s3_project", None)
        if codec is not None:
            verify = getattr(codec, "stock_writer", None)
            if project is not None and verify and m in names and verify(names[m], m):
                result.add((i, j))
        elif plain_linear(m) and m.weight.is_floating_point():
            grid = getattr(m, "s3_grid", None)
            if grid is not None and project is None:
                from .grid import supported

                if supported(m.weight, grid):
                    result.add((i, j))
                else:
                    print(
                        f"[lucid2] Skipping stock principal writer {i}.{j} with incompatible block scales"
                    )
            elif getattr(m, "s3_combined", False):
                owner = getattr(getattr(project, "func", None), "__self__", None)
                verify = getattr(owner, "stock_writer", None)
                if verify and verify(m):
                    result.add((i, j))
    return result


def stock_inputs(session, i, j):
    """Keep all invocations of a prompt together for both planning and fitting."""
    x = session.x[i, j]
    visits = getattr(session, "visits", {}).get((i, j))
    if visits is None:
        return x
    if (
        visits.ndim != 3 or not visits.size(1)
        or (visits.size(0), visits.size(2)) != x.shape
    ):
        raise IneligibleFit("Misaligned stock writer visits")
    return visits


def sparse_stock(session, i, j, params):
    """Regress a sparse input gate for the writer's own mean output contrast."""
    w = session.writers[i][j].weight.float()
    rows = stock_inputs(session, i, j)
    guards = getattr(session, "guards", {}).get((i, j))
    return fit_stock(w, rows, session.g[i], session.b[i], guards, params)


def contrast_columns(w, targets, direction, fraction):
    """Rank columns by residual alignment and target activation."""
    scores = (direction @ w).abs() * targets.square().mean(0).sqrt()
    if not scores.isfinite().all() or scores.max() <= 0:
        raise IneligibleFit("No active contrast columns")
    count = max(1, round(fraction * targets.size(1)))
    return scores.argsort(descending=True, stable=True)[:count]


def fit_stock(w, rows, g, b, guards, params):
    """Use the same gate solver for training folds and the deployed fit."""
    if len(rows) != len(g) + len(b) or not len(g) or not len(b) or g.shape[-1] != w.size(0):
        raise IneligibleFit("Sparse principal fit requires aligned calibration groups")
    x = rows.flatten(0, -2).to(w)
    n = len(g) * (rows.size(1) if rows.ndim == 3 else 1)
    contrast = g.mean(0) - b.mean(0)
    direction = contrast.reshape(-1, w.size(0)).mean(0).to(w)
    cols = contrast_columns(w, x[n:], direction, params["column_fraction"])
    active = x[:, cols]
    if guards is not None and len(guards):
        extra = guards.to(x)[:, cols] * math.sqrt(0.4 * n / len(guards))
        active = torch.cat((extra, active))
    # Weight the zero-response rows more heavily to suppress background writes.
    split = len(active) - (len(x) - n)
    design = active.double()
    design[:split] *= math.sqrt(params["reference_weight"])
    labels = design.new_zeros(len(design))
    labels[split:] = 1
    gram = design @ design.T
    gram.diagonal().add_(params["gate_ridge"] * gram.diagonal().mean())
    gate = (torch.linalg.solve(gram, labels) @ design).float()
    y = x @ w.T
    shift = y[:n].mean(0) - y[n:].mean(0)
    if not gate.isfinite().all() or gate.norm() <= 1e-9 or shift.norm() <= 1e-9:
        raise IneligibleFit("No usable sparse writer contrast")
    c = x.new_zeros(x.size(1))
    c[cols] = gate / gate.norm()
    if (x[n:] @ c).mean() <= 1e-10:
        raise IneligibleFit("No positive target activation")
    axis = shift / shift.norm()
    mix = params.get("output_mix", 0.0)
    if mix:
        axis = (1 - mix) * axis + mix * (direction / direction.norm())
        if axis.norm() < 1e-9:
            raise IneligibleFit("Principal output directions cancel")
        axis = axis / axis.norm()
    return axis[:, None].contiguous(), (c * w.norm() * 0.15)[None]


def apply_moves(factors, moves):
    """Accumulate block offsets before rounding each factor once."""
    changed = {}
    for i, j, side, start, stop, amount in moves:
        if (i, j) not in factors or side not in ("output", "input"):
            raise ValueError("Unknown principal move target")
        key = i, j, side
        if key not in changed:
            changed[key] = factors[i, j][int(side == "input")].double().flatten()
        vector = changed[key]
        if not (type(start) is int and type(stop) is int
                and 0 <= start < stop <= vector.numel() and math.isfinite(amount)):
            raise ValueError("Invalid principal block move")
        vector[start:stop] += amount
    for (i, j, side), vector in changed.items():
        values = vector.float()
        if not values.isfinite().all():
            raise ValueError("Nonfinite principal move")
        u, c = factors[i, j]
        if side == "output":
            factors[i, j] = values[:, None], c
        else:
            factors[i, j] = u, values[None]


def prepare(session, params, writers):
    """Fit from calibration, a recorded deployment or a verified adapter."""
    if (
        not set(writers) <= (getattr(session, "stock_sites", session.principal_sites)
                              if params["basis"] == "stock" else session.principal_sites)
        or not 0 < params["strength"] < math.inf
        or ("parent" in params and not getattr(session, "memory", None))
    ):
        raise ValueError("Invalid principal writer selection")
    if params["basis"] == "stock":
        if any(k in params for k in ("period", "phase", "modulation", "periodic_branch")) and not (
            params.get("periodic_branch", "attention") in ("attention", "feed_forward")
            and type(params.get("period")) is int and params["period"] >= 2
            and type(params.get("phase")) is int and 0 <= params["phase"] < params["period"]
            and 0 < params.get("modulation", 0) < math.inf
        ):
            raise ValueError("Invalid principal period or phase")
        if "template" in params or "template_digest" in params:
            raise ValueError("Unexpected template for stock principal fit")
        if not (
            0 < params.get("branch_gain", 1.0) < math.inf
            and 0 <= params.get("output_mix", 0.0) <= 1
            and 0 < params["column_fraction"] <= 1
            and 0 < params["gate_ridge"] < math.inf
            and 0 < params["reference_weight"] < math.inf
        ):
            raise ValueError("Invalid stock principal fit parameters")
        result = {}
        for i, j in writers:
            try:
                u, c = sparse_stock(session, i, j, params)
            except IneligibleFit:
                continue
            result[i, j] = u.cpu(), c.cpu()
        if not result:
            raise IneligibleFit("No eligible stock principal directions")
        moves = params.get("moves", ())
        skipped = set(writers) - result.keys()
        if any(tuple(move[:2]) in skipped for move in moves):
            raise IneligibleFit("Principal move needs an inactive writer")
        apply_moves(result, moves)
        return result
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
        or type(params.get("refit_version")) is not int
        or params["refit_version"] != 2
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
            module = session.writers[i][j]
            storage = getattr(module, "s3_storage", None)
            key = module.weight if storage is None else storage
            if key not in session.original:
                continue
            original = session.original[key].to(key.device)
            if storage is not None:
                original = module.decode_storage(original)
            original = original.float()
            w = module.weight
            try:
                u, c = extract(original, w.float() - original)
            except IneligibleFit:
                continue
            result[i, j] = u.cpu(), c.cpu()
    finally:
        session.restore()
        session.writer_stats = {}
    if not result:
        raise UnavailableSource("No independent principal direction in source trial")
    return result


def periodic_writer(params, j):
    return bool(j) == (params.get("periodic_branch") == "feed_forward")


def writer_strength(params, i, j):
    strength = params["strength"]
    if params["basis"] != "stock":
        return strength
    if j:
        strength *= params.get("branch_gain", 1.0)
    if "period" in params and periodic_writer(params, j):
        gain = params["modulation"]
        return strength * gain if i % params["period"] == params["phase"] else strength / gain
    return strength


def projection(session, i, j, weight, params, factors):
    from .oblique import protect, references

    u, c = factors[i, j]
    basis = u.to(weight.device) * writer_strength(params, i, j)
    coeff = c.to(weight.device)
    if params.get("input_protection"):
        x = references(session, i, j, weight, basis)
        coeff = protect(x, coeff, params)
    return basis, coeff
