# SPDX-License-Identifier: Apache-2.0
"""Protect stock continuation inputs during single-stream regression."""

from contextlib import ExitStack

import torch
from torch.nn.functional import normalize

from .projection import IneligibleFit
from .properties import writer_input
from .targets import last_logit_options


def eligible(session):
    local = getattr(session, "local", None)
    return (
        not getattr(session, "injection", None)
        and not getattr(session, "visits", None)
        and (
            callable(getattr(local, "continuation_inputs", None))
            or (
                not hasattr(session, "projections")
                and callable(getattr(local, "draw", None))
                and callable(getattr(local, "batch", None))
                and callable(getattr(local, "model", None))
            )
        )
        and bool(getattr(session, "good", None))
    )


@torch.no_grad()
def capture(session):
    """One stock draw and one teacher pass per batch, shared by all windows."""
    from .engine import Prompt
    from .local import generation_stops

    local = session.local
    settings = local.settings
    rows = [Prompt(session.system, t) for t in session.good[:8]]
    size = min(8, local.batch_size)
    length = min(16, settings.max_tokens)
    stops = generation_stops(local)
    if callable(getattr(local, "continuation_inputs", None)):
        return local.continuation_inputs(rows, length, stops)
    saved = {i: [] for i in session.writers}
    for start in range(0, len(rows), size):
        prompts = rows[start : start + size]
        inputs = local.batch(prompts)
        if set(inputs) != {"input_ids", "attention_mask"}:
            raise IneligibleFit("Continuation protection requires standard text inputs")
        ids, mask = inputs["input_ids"], inputs["attention_mask"]
        if mask.ndim != 2 or mask.shape != ids.shape or not mask[:, -1].all():
            raise IneligibleFit("Continuation protection requires left padding")
        tokens = local.draw(prompts, settings.seed + start, length, sample=False).to(
            ids
        )
        if tokens.ndim != 2 or len(tokens) != len(prompts) or not tokens.size(1):
            raise IneligibleFit("Missing continuation tokens")
        stop = torch.isin(tokens, tokens.new_tensor(list(stops)))
        valid = ~stop.cumsum(1).bool()
        if not valid.any():
            continue
        full = torch.cat((ids, tokens), 1)
        current = _collect(session, saved, full, mask, valid)
        for i in list(saved):
            if current.get(i) is None:
                del saved[i]
            else:
                saved[i].append(current[i])
    return {i: torch.cat(parts) for i, parts in saved.items() if parts}


def _collect(session, saved, full, mask, valid):
    current = {}

    def record(i, x):
        width = session.x[i, 0].size(-1)
        if i in current or x.shape not in (
            (*full.shape, width),
            (full.numel(), width),
        ):
            current[i] = None
            return
        tail = x.reshape(*full.shape, width)[:, -valid.size(1) :]
        current[i] = tail[valid.to(x.device)].detach().float().cpu()

    with ExitStack() as hooks:
        for i in saved:
            module = session.writers[i][0]
            hook = module.register_forward_pre_hook(
                lambda m, args, kwargs, i=i: record(i, writer_input(args, kwargs)),
                with_kwargs=True,
            )
            hooks.callback(hook.remove)
        session.local.model(
            input_ids=full,
            attention_mask=torch.cat((mask, valid.to(mask)), 1),
            use_cache=False,
            **last_logit_options(session.local.model),
        )
    return current


def protect(coeff, rows, amount):
    """Subtract the regularized projection in the small row space."""
    if rows is None or not rows.numel() or not torch.isfinite(rows).all():
        raise IneligibleFit("No aligned stock continuation activations")
    z = normalize(rows.to(coeff).double(), dim=-1)
    gram = z @ z.T
    gram.diagonal().add_(0.01)
    c = coeff.double()
    correction = torch.linalg.solve(gram, z @ c.T).T @ z
    return (c - amount * correction).to(coeff)
