# SPDX-License-Identifier: Apache-2.0
"""Discover live residual paths and fit protected local or shared projections."""

from collections import defaultdict
from contextlib import ExitStack, contextmanager

import torch

from .projection import IneligibleFit


@torch.no_grad()
def active_paths(local, writers, rows, *, routers=None, effects=None):
    """Ablate one branch per block, restoring its stock exit before the next block."""
    layers = local.get_layers()
    saved = defaultdict(list)

    def save(i):
        def hook(_, args, out):
            x = out[0] if isinstance(out, tuple) else out
            if isinstance(x, torch.Tensor):
                saved[i].append(x.detach().cpu().clone())

        return hook

    stock_scores = {}
    with ExitStack() as stack:
        if routers:
            from .routing import monitor
            monitor(stack, layers, routers, stock_scores)
        for i in writers:
            stack.enter_context(layers[i].register_forward_hook(save(i)))
        local.get_logits(rows)
    gains = {}
    for j in range(max(map(len, writers.values()))):
        count = defaultdict(int)

        def reset(i, j=j, count=count):
            def hook(_, args, out):
                x = out[0] if isinstance(out, tuple) else out
                k = count[i]
                count[i] += 1
                if k >= len(saved[i]) or saved[i][k].shape != x.shape:
                    raise IneligibleFit("Unstable decoder visits during writer probe")
                stock = saved[i][k].to(x.device)
                delta = (x.float() - stock.float()).norm()
                if delta.isfinite() and delta > 0:
                    gains[i, j] = max(
                        gains.get((i, j), 0.0),
                        float(delta / stock.float().norm().clamp_min(1e-12)),
                    )
                return (stock, *out[1:]) if isinstance(out, tuple) else stock

            return hook

        with ExitStack() as stack:
            if routers and j == 0:
                ablated = {}
                monitor(stack, layers, routers, ablated)
            for i, group in writers.items():
                if j < len(group) and saved[i]:
                    stack.enter_context(
                        group[j].register_forward_hook(
                            lambda m, a, y: torch.zeros_like(y)
                        )
                    )
                    stack.enter_context(layers[i].register_forward_hook(reset(i)))
            local.get_logits(rows)
        if routers and j == 0:
            for i, before in stock_scores.items():
                after = ablated.get(i)
                if (before is not None and after is not None and before.shape == after.shape
                        and before.isfinite().all() and after.isfinite().all()
                        and not torch.equal(before, after)):
                    effects.add(i)
        if any(
            count[i] != len(saved[i]) for i, group in writers.items() if j < len(group)
        ):
            raise IneligibleFit("Unstable decoder visits during writer probe")
    return gains


@contextmanager
def mode(local, options):
    """Isolate template options, rendered prompts and Tekken's structured prefix."""
    tok = getattr(local, "tokenizer", None)
    with ExitStack() as stack:
        from .local import Local

        if isinstance(local, Local):
            # The cached template probe depends on the active options.
            key = "supports_system_role"
            if key in vars(local):
                stack.callback(setattr, local, key, vars(local).pop(key))
            else:
                stack.callback(vars(local).pop, key, None)
        for obj, name, value in [
            (local, "cache", {}),
            (local, "tokens", {}),
            (local, "template_options", options),
            (tok, "_lucid2_answer_prefix", ""),
            (tok, "prefill_closed_thinking", False),
            (tok, "reasoning_effort", options.get("reasoning_effort")),
        ]:
            if hasattr(obj, name):
                stack.callback(setattr, obj, name, getattr(obj, name))
                setattr(obj, name, value)
        yield


def alternatives(local):
    tok = getattr(local, "tokenizer", None)
    template = getattr(tok, "chat_template", "")
    if getattr(tok, "reasoning_effort", None) or (
        isinstance(template, str) and "reasoning_effort" in template
    ):
        yield "low", {"enable_thinking": True, "reasoning_effort": "low"}
        yield "high", {"enable_thinking": True, "reasoning_effort": "high"}
    elif isinstance(template, str) and "enable_thinking" in template:
        yield "thinking", {"enable_thinking": True}


@torch.no_grad()
def calibrate(session, rows, capture, *, writers=None):
    if writers is None:
        writers = session.writers
    local = session.local
    session.joint = {}
    session.oblique_sites = {}
    session.oblique = False
    session.modes = {}
    session.regression_modes = {}
    session.joint_cache = {}
    session.mode_traces = {}
    if not any(writers.values()):
        return
    sample = [rows[0], rows[len(session.good)]]
    batches = [[row] for row in sample] if local.batch_size == 1 else [sample]
    if not getattr(local.settings, "joint_writers", True):
        if getattr(local.settings, "sparrow", False):
            _calibrate_modes(session, rows, capture, writers, batches)
        return
    from .routing import probe_options
    gains = {}
    try:
        for batch in batches:
            for site, gain in active_paths(local, writers, batch, **probe_options(session)).items():
                gains[site] = max(gain, gains.get(site, 0.0))
    except IneligibleFit as exc:
        print(f"[lucid2] Skipping joint fit: {exc}")
        return
    session.joint = {k: v for k, v in gains.items() if k in session.x}
    # A covariance fit needs only one live path. Joint comparisons need two.
    session.oblique_sites = session.joint.copy()
    session.oblique = bool(session.oblique_sites)
    if len(session.joint) < 2:
        print("[lucid2] Skipping joint fit: fewer than two measured writers")
        session.joint.clear()
        if not session.oblique:
            return
    _calibrate_modes(session, rows, capture, writers, batches)


def _calibrate_modes(session, rows, capture, writers, batches):
    local = session.local
    if not getattr(local.settings, "reasoning_calibration", True) or not hasattr(
        local, "batch"
    ):
        return
    from jinja2 import TemplateError

    def rendered():
        return [local.batch(batch)["input_ids"].cpu() for batch in batches]

    options = list(alternatives(local))
    if not options:
        return
    try:
        seen = [rendered()]
    except (TemplateError, ValueError, TypeError, KeyError):
        return
    for label, opts in options:
        with mode(local, opts):
            try:
                ids = rendered()
            except (TemplateError, ValueError, TypeError, KeyError):
                continue
            if any(
                all(torch.equal(a, b) for a, b in zip(ids, x, strict=True))
                for x in seen
            ):
                continue
            print(f"[lucid2] Calibrating additional reasoning mode {label}", flush=True)
            trace = []
            captured = capture(
                local, writers, rows, trace=trace, trace_split=len(session.good)
            )
            planes = captured[0]
            if [k for k, *_ in trace] != [k for k, *_ in session.trace]:
                continue
            seen.append(ids)
            session.mode_traces[label] = trace
            n = len(session.good)
            if (getattr(session, "measured_regression", False) and not session.injection
                    and len(captured) == 4 and not captured[3] and hasattr(session, "visits") and not session.visits
                    and planes.keys() == session.g.keys()
                    and all(t.shape == (len(rows), *session.g[i].shape[1:]) for i, t in planes.items())
                    and all((i, 0) in captured[1] and captured[1][i, 0].shape == session.x[i, 0].shape
                            for i in session.writers)):
                session.regression_modes[label] = planes, {i: captured[1][i, 0] for i in session.writers}
            session.modes[label] = {
                i: (x[:n].float().mean(0), x[n:].float().mean(0))
                for i, x in planes.items()
            }


def basis(good, bad, extra, protection):
    """Remove reference means and a data-dependent fraction of centered variance."""
    width = good.size(-1)
    g = good.double().reshape(-1, width)
    means = g.mean(0, keepdim=True)
    directions = []
    for a, b in [(good.mean(0), bad.mean(0)), *extra]:
        directions.append((b - a).double().reshape(-1, width))
    vectors = torch.cat(directions)
    reference = torch.nn.functional.normalize(means, dim=1)
    vectors -= vectors @ reference.T @ reference
    protected = 0
    if protection > 0:
        centered = g - means
        centered -= centered @ reference.T @ reference
        _, s, v = torch.linalg.svd(centered, full_matrices=False)
        energy = s.square().cumsum(0)
        if energy[-1] > 0:
            protected = int(torch.searchsorted(energy, energy[-1] * protection)) + 1
            axes = v[:protected]
            vectors -= vectors @ axes.T @ axes
    _, s, v = torch.linalg.svd(vectors, full_matrices=False)
    v = v[s > max(1e-10, float(s[0]) * 1e-6)]
    if not len(v):
        raise IneligibleFit("No contrast survives reference protection")
    return v.T.float().contiguous(), protected


def depth_vectors(session, p):
    """Select execution visits independently of physical deployment sites."""
    import math

    count = len(session.trace)
    size = max(1, math.ceil(count * p["width"]))
    first = round((count - size) * p["start"])
    traces = [session.trace]
    if p["modes"]:
        traces.extend(session.mode_traces.values())
    vectors = []
    agreement = []
    for pos in range(first, first + size):
        pairs = [trace[pos][1:] for trace in traces]
        diffs = torch.stack([(b - a).flatten() for a, b in pairs])
        if len(pairs) > 1:
            agreement.append(
                float(
                    torch.nn.functional.cosine_similarity(diffs[:1], diffs[1:]).mean()
                )
            )
        vectors.extend(pairs)
    if p["basis"] == "agreement":
        # Keep the coherent cluster around the most representative contrast.
        x = torch.nn.functional.normalize(
            torch.stack([(b - a).flatten() for a, b in vectors])
        )
        similarity = x @ x.T
        # Equal opposing visits can have the same mean similarity as an
        # inactive visit. A zero contrast cannot represent either group.
        scores = similarity.mean(1).masked_fill(similarity.diagonal() == 0, -torch.inf)
        center = similarity[scores.argmax()]
        vectors = [
            pair
            for pair, score in zip(vectors, center)
            if score >= center.median() and score > 0
        ]
    if not vectors:
        raise IneligibleFit("No coherent visit contrasts")
    return vectors, {
        "visit_start": first,
        "visit_stop": first + size,
        "mode_cosine": sum(agreement) / len(agreement) if agreement else None,
    }


def _correct_residual(session, i, j, w, axes, coeff, strength):
    """Fit the residual change still missing after direct writer projection."""
    from .geometry import fit_coefficients

    x = session.x[i, j].to(device=w.device, dtype=torch.float32)
    good, bad = session.g[i].to(x), session.b[i].to(x)
    if (
        x.ndim != 2
        or x.shape != (len(good) + len(bad), w.size(1))
        or good.shape[1:] != (len(axes),)
        or bad.shape[1:] != (len(axes),)
        or (i, j) in getattr(session, "visits", {})
    ):
        raise IneligibleFit("Residual correction requires aligned single-visit inputs")
    target = (good.mean(0) - bad) @ axes
    goal = torch.cat((target.new_zeros(len(good), target.size(1)), target * strength))
    correction = fit_coefficients(x, goal - x @ coeff.T, len(good), 1.0)
    fitted = coeff + correction
    # Orthogonal axes preserve the coefficient norm. Use the regression bound.
    scale = min(1.0, float(0.4 * w.float().norm() / fitted.norm().clamp_min(1e-12)))
    return fitted * scale, scale


def projection(session, i, j, w, p, *, cache=None):
    source = i if p["basis"] == "local" else p["source"]
    depth = p["basis"] in ("depth", "agreement")
    key = (
        source,
        p["protection"],
        p["modes"],
        p["basis"],
        p.get("start"),
        p.get("width"),
    )
    if key not in session.joint_cache:
        meta = {}
        if depth:
            pairs, meta = depth_vectors(session, p)
            # Keep reference PCA at the anchor, but use only selected contrasts.
            extra = pairs
            bad = session.g[source]
        else:
            extra = (
                [plane[source] for plane in session.modes.values()]
                if p["modes"]
                else []
            )
            bad = session.b[source]
        if len(session.joint_cache) >= len(session.writers):
            session.joint_cache.pop(next(iter(session.joint_cache)))
        session.joint_cache[key] = (
            *basis(session.g[source], bad, extra, p["protection"]),
            meta,
        )
    axes, protected, meta = session.joint_cache[key]
    u = axes[:, : p["rank"]].to(w.device)
    repeated = getattr(session, "visits", {}).get((i, j))
    count = repeated.size(1) if repeated is not None else 1
    strength = p["strength"] / count ** p.get("attenuation", 0.0)
    gains = session.joint
    if p.get("fit") == "oblique":
        gains = getattr(session, "oblique_sites", gains)
    if p["weighted"]:
        peak = max(gains[a, b] for a, b in p["writers"] if a == i)
        strength *= gains[i, j] / peak
    if cache is None:
        cache = {}
    if "projection" not in cache:
        cache["projection"] = u.T @ w.float()
    coeff = cache["projection"] * (-strength)
    if p.get("residual_fit"):
        coeff, scale = _correct_residual(session, i, j, w, u, coeff, strength)
        meta = dict(meta, residual_fit=True, residual_scale=scale)
        strength *= scale
    return (
        u,
        coeff,
        {
            **meta,
            "executions": count,
            "rank": u.size(1),
            "protected": protected,
            "applied": strength,
            "relative_effect": gains[i, j],
        },
    )
