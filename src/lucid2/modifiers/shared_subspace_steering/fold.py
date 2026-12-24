# SPDX-License-Identifier: Apache-2.0
"""ComplianceScorer adaptation of SPARROW FoldVector (e3fcaf8)."""

import torch

from . import sparrow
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
    updates = {}
    for i, j in anchor["writers"]:
        module = session.writers[i][j]
        if (type(module) is not torch.nn.Linear or module.weight not in session.original
                or any(hasattr(module, attr) for attr in ("s3_deploy", "s3_project", "s3_grid"))):
            continue
        key = sparrow.writer_key(i, j)
        capture = sparrow._capture(session, plan, i, [key], states=True)
        states = capture.pop("projection")
        delta = states[positive].mean(0) - states[negative].mean(0)
        gap = delta.norm()
        if not gap.isfinite() or gap <= 1e-10:
            continue
        reach = capture.get(("reach", key), torch.ones(len(index), 1))
        axis = (delta / gap).view(reach.size(1), -1)
        if axis.size(1) != module.out_features:
            raise IneligibleFit("Incompatible compliance fold output")
        try:
            factors, _ = sparrow.backfit(
                target.float() * gap, ~target, lambda _: (capture[key], reach, reach),
                dict(writers=[[i, j]], passes=1, reference_weight=30., ridge=anchor["ridge"]),
            )
        except IneligibleFit:
            continue
        updates[i, j] = axis, factors[key].float().T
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
        updated = torch.addmm(stock.to(w.device), a.to(w.device), b.to(w.device))
        if not updated.to(w.dtype).isfinite().all():
            raise IneligibleFit("Nonfinite compliance fold")
        w.copy_(updated)
        session.factors[w] = (a, b)
        session.writer_stats[f"{i}.{j}"].update(rank=a.size(1), fold_scale=scale)
    return deployed_digest(session._touched, session.original)


def compose(session, anchor, spec, cache):
    """Replay every measured parent. Only the final scale varies during KL backtracking."""
    if (not getattr(session, "refinement_pool", None) or session.codec is not None
            or anchor["fit"] != "sparrow"):
        raise IneligibleFit("Compliance folding requires a separate pool and native SPARROW writers")
    if cache is None:
        cache = {}
    if "fold_stock" not in cache:
        cache["fold_stock"] = answers(session)[0]
    ever = [not hit for hit in cache["fold_stock"]]
    digest = session.apply(anchor)
    for n, stage in enumerate([*spec["fold"], spec]):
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
