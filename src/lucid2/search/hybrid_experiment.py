# SPDX-License-Identifier: Apache-2.0
"""Opt-in wide-residual, recurrent and routing measurements for writer studies."""

from contextlib import ExitStack
from unittest.mock import patch

import torch

from lucid2.modifiers.shared_subspace_steering.local import generation_stops

METHODS = ("branch_exchange", "stream_prior", "memory_write")


def matched(p):
    sites = set(map(tuple, p["writers"]))
    return any(j == 2 and (i, 1) in sites for i, j in sites) and any(
        j == 0 for _, j in sites
    )


def exchange(fit, strength, solve):
    """Transfer gain between shared/routed outputs holding their sum fixed."""
    sites = list(map(tuple, fit.params["writers"]))
    pairs = [
        (sites.index((i, 1)), k)
        for k, (i, j) in enumerate(sites)
        if j == 2 and (i, 1) in sites
    ]
    # Use the scalar control for attention and the common-mode gain.
    base = fit.weights("scalar", strength)
    bound = min(
        fit.design.ceiling - abs(float(base[0])),
        abs(float(base[0])) if not fit.design.signed else fit.design.ceiling,
    )
    if bound <= 0:
        return base
    q = base.new_zeros((len(base), len(pairs)))
    for k, (shared, routed) in enumerate(pairs):
        q[shared, k], q[routed, k] = 1.0, -1.0
    gram = fit.gram + fit.design.preservation * fit.guard
    rhs = q.T @ (fit.rhs * strength - gram @ base)
    adjust = solve(q.T @ gram @ q, rhs, torch.zeros_like(rhs), 2 * fit.penalty, bound)
    return base + q @ adjust


def readout_gains(local, sites):
    """Direct carry to the final readout, holding subsequent branch writes fixed."""
    model = local.model.model
    tail = model.readout.detach().cpu().double()
    carry = {}
    for i in reversed(range(len(model.layers))):
        layer = model.layers[i]
        for name, slots in (("mlp_hc", (1, 2)), ("attn_hc", (0,))):
            link = getattr(layer, name, None)
            if link is not None:
                gain = tail @ link.mix.detach().cpu().double()
                for slot in slots:
                    carry[i, slot] = gain
                tail = tail * link.keep.detach().cpu().double()
    gains = torch.stack([carry[tuple(site)] for site in sites])
    if not gains.isfinite().all() or gains.min() <= 0:
        raise ValueError("Invalid stream carry")
    return gains


@torch.no_grad()
def value_updates(session, rows):
    """Fit stock recurrent value writes on the coefficient training split only."""
    from lucid2.modifiers.shared_subspace_steering.memory import (
        _capture_writes,
        _forward,
        _state,
        _write,
    )

    local = session.local
    n = len(rows) // 2
    size = min(local.batch_size, (n + 1) // 2)

    def collect(group):
        data = {}
        with ExitStack() as stack:
            for i, m in session.memory.items():
                stack.enter_context(_capture_writes(m, data, i))
            cache = _forward(local.model.model, local.batch(group[::2][:size]))
        means = {i: _state(cache, i).float().mean(0) for i in session.memory}
        return data, means

    good, refs = collect(rows[:n])
    bad, targets = collect(rows[n:])
    return {
        (i, "wv"): _write(i, m, good, bad, refs[i] - targets[i]).cpu()
        for i, m in session.memory.items()
    }


class Hybrid:
    """Replay identical stock continuations. Never persist tokens or expert IDs."""

    @torch.no_grad()
    def __init__(self, session, rows, steps):
        self.local = local = session.local
        if not session.memory or any(
            getattr(m, "recurrent_value", None) is None for m in session.memory.values()
        ):
            raise ValueError("Hybrid study requires separate recurrent value writers")
        self.routers = [
            layer.mlp
            for layer in local.get_layers()
            if getattr(getattr(layer, "mlp", None), "routed", False)
        ]
        if not self.routers or not hasattr(local.model.model, "readout"):
            raise ValueError("Hybrid study requires routed outputs and stream readout")
        self.updates = value_updates(session, rows)
        n = len(rows) // 2
        self.panels = []
        stops = generation_stops(local)
        for group in (rows[:n], rows[n:]):
            held = group[1::2]
            for start in range(0, len(held), local.batch_size):
                batch = held[start : start + local.batch_size]
                ids = local.draw(
                    batch, local.settings.seed, steps, eos=stops, sample=False
                )
                valid = torch.ones_like(ids, dtype=torch.bool)
                for token in stops:
                    valid &= ids.ne(token)
                valid = valid.cumprod(1).bool()
                inputs = local.batch(batch)
                mask = inputs["attention_mask"]
                data = {
                    "input_ids": torch.cat([inputs["input_ids"], ids], 1),
                    "attention_mask": torch.cat([mask, valid.to(mask)], 1),
                }
                keep = torch.cat([torch.ones_like(valid[:, :1]), valid], 1).cpu()
                self.panels.append((data, keep, self.trace(data, keep.size(1)), start))
        self.cache = {}

    def trace(self, data, width):
        routes = [[] for _ in self.routers]
        with ExitStack() as stack:
            for layer, chunks in zip(self.routers, routes, strict=True):
                stack.enter_context(
                    patch.object(layer, "observe_routes", chunks.append, create=True)
                )
            hidden = self.local.model.model(**data).last_hidden_state[:, -width:]
        ids = torch.stack(
            [
                torch.cat(parts).reshape(len(hidden), -1, parts[0].size(-1))[:, -width:]
                for parts in routes
            ]
        )
        return hidden.float().cpu().clone(), ids.cpu()

    @torch.no_grad()
    def metrics(self, digest, shift):
        if digest in self.cache:
            return self.cache[digest]
        out = []
        for data, keep, (stock, base), start in self.panels:
            now, ids = self.trace(data, keep.size(1))
            # Count set replacements, ignoring rank swaps within top-k.
            replaced = (
                (~(base[..., None] == ids[..., None, :]).any(-1)).float().mean((0, 3))
            )
            delta = (now - stock).double()
            progress = delta @ shift / shift.square().sum()
            norm = delta.norm(dim=-1) / shift.norm()
            if start == 0:
                out.append([])
            for k, p, d, r in zip(keep, progress, norm, replaced, strict=True):
                out[-1].append(
                    {
                        "progress": p[k].tolist(),
                        "drift": d[k].tolist(),
                        "router_turnover": r[k].tolist(),
                    }
                )
        result = {"reference": out[0], "target": out[1]}
        self.cache[digest] = result
        return result
