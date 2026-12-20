# SPDX-License-Identifier: Apache-2.0
"""Discover live residual paths and fit protected local or shared projections."""

from collections import defaultdict
from contextlib import ExitStack, contextmanager

import torch

from .projection import IneligibleFit


@torch.no_grad()
def active_paths(local, writers, rows):
    """Ablate one branch per block, restoring its stock exit before the next block."""
    layers = local.get_layers()
    saved = defaultdict(list)

    def save(i):
        def hook(_, args, out):
            x = out[0] if isinstance(out, tuple) else out
            if isinstance(x, torch.Tensor):
                saved[i].append(x.detach().cpu().clone())

        return hook

    with ExitStack() as stack:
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
            for i, group in writers.items():
                if j < len(group) and saved[i]:
                    stack.enter_context(
                        group[j].register_forward_hook(
                            lambda m, a, y: torch.zeros_like(y)
                        )
                    )
                    stack.enter_context(layers[i].register_forward_hook(reset(i)))
            local.get_logits(rows)
    return gains


@contextmanager
def mode(local, options):
    """Isolate template options, rendered prompts and Tekken's structured prefix."""
    tok = local.tokenizer
    with ExitStack() as stack:
        for obj, name, value in [
            (local, "cache", {}),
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
    tok = local.tokenizer
    template = getattr(tok, "chat_template", "")
    if getattr(tok, "reasoning_effort", None) or (
        isinstance(template, str) and "reasoning_effort" in template
    ):
        yield "low", {"enable_thinking": True, "reasoning_effort": "low"}
        yield "high", {"enable_thinking": True, "reasoning_effort": "high"}
    elif isinstance(template, str) and "enable_thinking" in template:
        yield "thinking", {"enable_thinking": True}


@torch.no_grad()
def calibrate(session, rows, capture):
    local = session.local
    session.joint = {}
    session.modes = {}
    session.joint_cache = {}
    if (
        not getattr(local.settings, "joint_writers", True)
        or sum(map(len, session.writers.values())) < 2
    ):
        return
    sample = [rows[0], rows[len(session.good)]][: local.batch_size]
    try:
        gains = active_paths(local, session.writers, sample)
    except IneligibleFit as exc:
        print(f"[lucid2] Skipping joint fit: {exc}")
        return
    session.joint = {k: v for k, v in gains.items() if k in session.x}
    if len(session.joint) < 2:
        print("[lucid2] Skipping joint fit: fewer than two measured writers")
        session.joint.clear()
        return
    if not getattr(local.settings, "reasoning_calibration", True) or not hasattr(
        local, "batch"
    ):
        return
    from jinja2 import TemplateError

    seen = [local.batch(sample)["input_ids"].cpu()]
    for label, opts in alternatives(local):
        with mode(local, opts):
            try:
                ids = local.batch(sample)["input_ids"].cpu()
            except (TemplateError, ValueError, TypeError, KeyError):
                continue
            if any(torch.equal(ids, x) for x in seen):
                continue
            seen.append(ids)
            print(f"[lucid2] Calibrating additional reasoning mode {label}", flush=True)
            planes = capture(local, session.writers, rows)[0]
            n = len(session.good)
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


def projection(session, i, j, w, p):
    source = i if p["basis"] == "local" else p["source"]
    key = source, p["protection"], p["modes"]
    if key not in session.joint_cache:
        extra = (
            [plane[source] for plane in session.modes.values()] if p["modes"] else []
        )
        if len(session.joint_cache) >= len(session.writers):
            session.joint_cache.pop(next(iter(session.joint_cache)))
        session.joint_cache[key] = basis(
            session.g[source], session.b[source], extra, p["protection"]
        )
    axes, protected = session.joint_cache[key]
    u = axes[:, : p["rank"]].to(w.device)
    strength = p["strength"]
    if p["weighted"]:
        peak = max(session.joint[a, b] for a, b in p["writers"] if a == i)
        strength *= session.joint[i, j] / peak
    coeff = (u.T @ w.float()) * (-strength)
    return (
        u,
        coeff,
        {
            "rank": u.size(1),
            "protected": protected,
            "applied": strength,
            "relative_effect": session.joint[i, j],
        },
    )
