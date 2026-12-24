# SPDX-License-Identifier: Apache-2.0
"""ComplianceScorer adaptation of SPARROW FoldVector (e3fcaf8)."""

import math

import torch

from . import routing, sparrow
from .engine import Prompt, deployed_digest
from .local import generate_with_tokens
from .projection import IneligibleFit
from .sparrow_inputs import generated_plan


def answers(session):
    pool = session.refinement_pool
    responses, ids = generate_with_tokens(session, pool.prompts, session.local.settings.seed)
    hits = set(pool.get_score(responses).hit_indices)
    return [i in hits for i in range(len(ids))], ids


def fit(session, anchor, ever_missed, hits, ids):
    """Compare recovered hits and current misses, protecting consistently matched rows."""
    local = session.local
    prompts = [Prompt(session.system, text) for text in session.refinement_pool.prompts]
    plan, index, _ = generated_plan(local, prompts, ids, hits, limit=sparrow.MAX_ROWS)
    target = torch.tensor(ever_missed)[index]
    matched = torch.tensor(hits)[index]
    positive, negative = target & matched, target & ~matched
    if not positive.any() or not negative.any():
        raise IneligibleFit("Compliance fold needs both recovered hits and current misses with answer tokens")
    protected = set(routing.eligible(session, anchor)) if anchor.get("protect_router") else set()
    groups = {}
    for i, j in anchor["writers"]:
        module = session.writers[i][j]
        if (type(module) is not torch.nn.Linear or module.weight not in session.original
                # Memory updates can replace the low-rank edit on this writer.
                or module.weight not in session.factors
                or any(hasattr(module, attr) for attr in ("s3_deploy", "s3_project"))):
            continue
        groups.setdefault(i, []).append([i, j])

    updates = {}
    for i, writers in groups.items():
        # Every writer in a block reaches the same measured exit state.
        # Allocate the remaining displacement instead of repeating it per slot.
        keys = [sparrow.writer_key(*site) for site in writers]
        scales, norms = {}, {}
        if anchor.get("gain_aware"):
            scales, norms = sparrow.gains(session, dict(writers=writers, source=i))
        capture = sparrow._capture(session, plan, i, keys, states=True, norms=norms)
        states = capture.pop("projection")
        delta = states[positive].mean(0) - states[negative].mean(0)
        del states
        gap = delta.norm()
        if not gap.isfinite() or gap <= 1e-10:
            del capture
            continue
        unit = torch.ones(len(index), 1)

        def inputs(key):
            reach = capture.get(("reach", key), capture.get(("rms", key), unit))
            return capture[key], reach, reach

        passes = anchor.get("passes", 1) if len(keys) > 1 else 1
        try:
            factors, _ = sparrow.backfit(
                target.float() * gap, ~target, inputs,
                dict(writers=writers, passes=passes, reference_weight=30., ridge=anchor["ridge"]),
            )
        except IneligibleFit:
            continue
        finally:
            del capture
        for (_, j), key in zip(writers, keys, strict=True):
            if key not in factors:
                continue
            axis = (delta / gap).view(factors[key].size(1), -1)
            if axis.size(1) != session.writers[i][j].out_features:
                raise IneligibleFit("Incompatible compliance fold output")
            if j == 0 and i in protected:
                axis = routing.protect(axis, routing.live_weight(session, i))
            updates[i, j] = axis / scales.get(key, 1.), factors[key].float().T
    if not updates:
        raise IneligibleFit("No independent active linear writer for compliance folding")
    return updates


def apply_updates(session, updates, gain):
    for (i, j), (axis, coeff) in updates.items():
        w = session.writers[i][j].weight
        left, right = session.factors[w]
        a = torch.cat((left.float(), axis.T), dim=1)
        b = torch.cat((right.float(), coeff * gain))
        stock = session.original[w].float()
        # Bound the combined edit relative to stock, including earlier rounds.
        scale = sparrow._amount(a.T, b, sparrow.DEFAULT_UPDATE_LIMIT * stock.norm(), 1.)
        b *= scale
        basis = a.to(w.device)
        original = stock.to(w.device)
        target = torch.addmm(original, basis, b.to(w.device))
        stats = session.writer_stats[f"{i}.{j}"]
        grid = getattr(session.writers[i][j], "s3_grid", None)
        if grid is not None:
            from .grid import deploy

            updated, details = deploy(w, target, *grid, basis)
            stats.update(details)
            stats["encoding_noise_ratio"] = float(
                (target - updated.float()).norm() / (target - original).norm().clamp_min(1e-12)
            )
        else:
            updated = target.to(w.dtype)
        if not updated.isfinite().all():
            raise IneligibleFit("Nonfinite compliance fold")
        w.copy_(updated)
        session.factors[w] = (a, b)
        stats.update(rank=a.size(1), fold_scale=scale, relative_projection_error=float(
            (basis.T @ (target - updated.float())).norm()
            / (basis.T @ (target - original)).norm().clamp_min(1e-12)
        ))
    return deployed_digest(session._touched, session.original)


def compose(session, anchor, spec, cache):
    """Replay every measured parent. Only the final scale varies during KL backtracking."""
    if (not getattr(session, "refinement_pool", None) or session.codec is not None
            or anchor["fit"] != "sparrow" or anchor.get("temporal")):
        raise IneligibleFit("Compliance folding requires a separate pool and native SPARROW writers")
    history = spec["fold"]
    if not isinstance(history, list) or any(
        not isinstance(stage, dict) or set(stage) != {"anchor_digest", "gain"}
        or type(stage["gain"]) not in (int, float) or not 0 < stage["gain"] < math.inf
        for stage in history
    ):
        raise ValueError("Invalid compliance fold history")
    if cache is None:
        cache = {}
    if "fold_stock" not in cache:
        cache["fold_stock"] = answers(session)[0]
    ever = [not hit for hit in cache["fold_stock"]]
    digest = session.apply(anchor)
    for n, stage in enumerate([*history, spec]):
        if not digest or digest != stage["anchor_digest"]:
            raise ValueError("Compliance fold parent replay digest mismatch")
        key = ("fold", n, digest)
        if key not in cache:
            hits, ids = answers(session)
            ever = [prior or not hit for prior, hit in zip(ever, hits, strict=True)]
            updates = fit(session, anchor, ever, hits, ids)
            cache[key] = ever, updates
        else:
            ever, updates = cache[key]
        digest = apply_updates(session, updates, stage["gain"])
    return digest
