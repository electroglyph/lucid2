# SPDX-License-Identifier: Apache-2.0
"""SPARROW answer-conditioned refinement using separate labeled calibration rows."""

import torch

from . import sparrow
from .composition import _native_digest
from .engine import Prompt
from .local import generate_with_tokens
from .projection import IneligibleFit
from .properties import plain_linear


def examples(session, p, seed):
    """Keep full answers for scoring and sample aligned positions for fitting."""
    local, panel = session.local, session.sparrow_feedback
    plan, labels, counts = [], [], {}
    cap = sparrow.MAX_ROWS // (len(panel.prompts) * (1 + len(p.get("axis_modes", ()))))
    if cap < 1:
        raise IneligibleFit("Too many SPARROW feedback rows")
    for label, context in sparrow.modes(session, p):
        with context:
            replies, rows = generate_with_tokens(session, panel.prompts, seed)
            score = panel.get_score(replies)
            hits = set(score.hit_indices)
            counts[label] = dict(matches=score.matches, draws=score.total)
            for j, (text, tokens) in enumerate(zip(panel.prompts, rows, strict=True)):
                n = len(tokens)
                if not n:
                    continue
                inputs = local.batch([Prompt(session.system, text)])
                if inputs.keys() - {"input_ids", "attention_mask"}:
                    raise IneligibleFit("Unsupported SPARROW feedback inputs")
                prefix = inputs["input_ids"].cpu()
                seq = torch.cat([prefix, prefix.new_tensor([tokens])], 1)
                positions = torch.linspace(0, n - 1, min(cap, n)).round().long()
                plan.append(
                    (
                        dict(input_ids=seq, attention_mask=torch.ones_like(seq)),
                        seq.shape,
                        positions + prefix.size(1),
                        0,
                    )
                )
                labels.extend([(label, j in hits)] * len(positions))
    masks = []
    for label in counts:
        hit = torch.tensor([x == (label, True) for x in labels], dtype=torch.bool)
        miss = torch.tensor([x == (label, False) for x in labels], dtype=torch.bool)
        if hit.any() and miss.any():
            masks.append((hit, miss))
    if not masks:
        raise IneligibleFit(
            "SPARROW feedback needs nonempty matches and misses in one mode"
        )
    return plan, masks, counts


def solve(data, i, masks, p):
    residual = data["answers"]
    reach = data.get(("reach", i), torch.ones(len(residual), 1))
    axes, targets = [], []
    for hit, miss in masks:
        delta = residual[hit].mean(0) - residual[miss].mean(0)
        axes.append(delta.reshape(reach.size(1), -1))
        targets.append(miss)
    active = torch.stack(targets, 1)
    power = reach.square().sum(1).clamp_min(1e-6)
    y = active[:, :, None] * (reach / power[:, None])[:, None, :]
    weights = power * torch.where(active.any(1), 1.0, p["reference_weight"])
    factor, _ = sparrow.ridge(data[i], y.flatten(1), weights, p["ridge"])
    return torch.cat(axes), {i: factor}, {}


def fit(session, p, seed):
    plan, masks, counts = examples(session, p, seed)
    # Capture each layer on the same parent. Keep only small factors between layers.
    prepared = {}
    for i, _ in p["writers"]:
        data = sparrow._capture(session, plan, i, [i], answers=True)
        prepared[i] = solve(data, i, masks, p)
        del data
    return prepared, counts


def supported(session, anchor):
    if (
        getattr(session, "codec", None) is not None
        or not callable(getattr(session.local, "draw", None))
        or hasattr(session.local, "teacher_logits")
        or not hasattr(session.local.model, "device")
    ):
        return False
    for i, _ in anchor["writers"]:
        writer = session.writers[i][0]
        if not plain_linear(writer) or any(
            hasattr(writer, key)
            for key in ("s3_grid", "s3_deploy", "s3_project", "s3_storage")
        ):
            return False
    return True


def fold(session, anchor, spec):
    history = spec["feedback"]
    if (
        anchor["fit"] != "sparrow"
        or len(history) > 1
        or not getattr(session, "sparrow_feedback", None)
    ):
        raise ValueError("SPARROW feedback requires the recorded calibration panel")
    if not supported(session, anchor):
        raise IneligibleFit("SPARROW feedback requires dense attention outputs")
    digest = session.apply(anchor)
    if getattr(session, "_feedback_fit", None) is None:
        session._feedback_fit = {}
    stats = []
    expected = spec["anchor_digest"]
    for index, step in enumerate([*history, spec]):
        if digest != expected:
            raise ValueError("SPARROW feedback parent digest mismatch")
        gain = step["gain"]
        if not 0 < gain <= 1:
            raise ValueError("Invalid SPARROW feedback gain")
        seed = session.local.settings.seed + 100_000 + index
        key = (digest, seed, id(session.sparrow_feedback), anchor)
        # Retain at most one parent per round for KL gain backtracking.
        cached = session._feedback_fit.get(index)
        if cached is None or cached[0] != key:
            cached = session._feedback_fit[index] = key, fit(session, anchor, seed)
        prepared, counts = cached[1]
        stats.append(counts)
        for i, factors in prepared.items():
            w = session.writers[i][0].weight
            a, b, _ = sparrow.projection(factors, i, w, gain)
            updated = (w.float() + a @ b).to(w)
            if not updated.isfinite().all():
                raise IneligibleFit("Nonfinite SPARROW feedback update")
            if w not in session.original:
                session.original[w] = w.detach().cpu().clone()
            w.copy_(updated)
            session.factors.pop(w, None)
            session._touched[w] = f"{i}.0"
        digest = _native_digest(session, session._touched, len(prepared), gain)
        if digest == expected:
            raise IneligibleFit("Unchanged SPARROW feedback edit")
        expected = step.get("digest")
    session.sparrow_stats = dict(session.sparrow_stats, feedback=stats)
    return digest
