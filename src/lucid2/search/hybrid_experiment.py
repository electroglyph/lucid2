# SPDX-License-Identifier: Apache-2.0
"""Opt-in wide-residual, recurrent and routing measurements for writer studies."""

from contextlib import ExitStack
from unittest.mock import patch

import torch

from lucid2.modifiers.shared_subspace_steering.local import generation_stops
from lucid2.modifiers.shared_subspace_steering.properties import fused_delta_writer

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
def dynamic_gains(local, rows):
    """Combine each prompt's branch injection with its final mixer gates."""
    gates = {}

    def save(key):
        def hook(module, args, out):
            gates[key] = out[2][:, -1].float().cpu().clone()

        return hook

    decoder = local.model.model
    mixer = getattr(decoder, "language_model", decoder).hyper_connection_mixer

    def read(module, args, out):
        gains = out[:, -1].float().sigmoid().unflatten(-1, (mixer.hc_count, -1))
        gates["read"] = gains.mean(-1).cpu()

    with ExitStack() as stack:
        for i, layer in enumerate(local.get_layers()):
            for slot, link in enumerate(
                (layer.attn_hyper_connection, layer.mlp_hyper_connection)
            ):
                stack.enter_context(link.register_forward_hook(save((i, slot))))
        stack.enter_context(mixer.input_mix_weight_up.register_forward_hook(read))
        local.get_logits(rows)
    final = gates.pop("read")
    return {k: (value * final).mean(-1).double() for k, value in gates.items()}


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
                if not fused_delta_writer(m):
                    stack.enter_context(_capture_writes(m, data, i))
                    continue
                for name in ("in_proj_qkv", "in_proj_a", "in_proj_b"):

                    def capture(module, args, out, i=i, name=name):
                        data[i, name] = out
                        if name == "in_proj_qkv":
                            data[i, "input"] = args[0]

                    stack.enter_context(getattr(m, name).register_forward_hook(capture))
            cache = _forward(local.model.model, local.batch(group[::2][:size]))
        means = {i: _state(cache, i).float().mean(0) for i in session.memory}
        return data, means

    good, refs = collect(rows[:n])
    bad, targets = collect(rows[n:])
    return {
        (i, "in_proj_qkv" if fused_delta_writer(m) else "wv"): _write(
            i, m, good, bad, refs[i] - targets[i]
        ).cpu()
        for i, m in session.memory.items()
    }


class Hybrid:
    """Replay identical stock continuations. Never persist tokens or expert IDs."""

    @torch.no_grad()
    def __init__(self, session, rows, steps):
        self.local = local = session.local
        if not session.memory:
            raise ValueError("Hybrid study requires measured recurrent value writers")
        self.dynamic = None
        if all(fused_delta_writer(m) for m in session.memory.values()):
            layers = local.get_layers()
            self.routers = [
                layer.mlp
                for layer in layers
                if hasattr(layer.mlp, "shared_expert_gate")
                and hasattr(layer.mlp, "gate")
            ]
            if not self.routers or not all(
                hasattr(layer, "attn_hyper_connection")
                and hasattr(layer, "mlp_hyper_connection")
                for layer in layers
            ):
                raise ValueError("Missing gated stream connections or expert routers")
            training = rows[len(rows) // 2 :: 2]
            parts = [
                dynamic_gains(local, training[i : i + local.batch_size])
                for i in range(0, len(training), local.batch_size)
            ]
            self.dynamic = {
                key: torch.cat([part[key] for part in parts]) for key in parts[0]
            }
        else:
            if any(
                getattr(m, "recurrent_value", None) is None
                for m in session.memory.values()
            ):
                raise ValueError("Unsupported recurrent value layout")
            self.routers = [
                layer.mlp
                for layer in local.get_layers()
                if getattr(getattr(layer, "mlp", None), "routed", False)
            ]
            if not self.routers or not hasattr(local.model.model, "readout"):
                raise ValueError(
                    "Hybrid study requires routed outputs and stream readout"
                )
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

    def metadata(self):
        return {
            "router_layers": [
                i
                for i, layer in enumerate(self.local.get_layers())
                if getattr(layer, "mlp", None) in self.routers
            ],
            "value_update_norms": {
                f"{i}.{name}": float(delta.float().norm())
                for (i, name), delta in self.updates.items()
            },
            "dynamic_gains": {
                f"{i}.{slot}": v.tolist()
                for (i, slot), v in (self.dynamic or {}).items()
            },
        }

    def gains(self, sites):
        if self.dynamic is None:
            return readout_gains(self.local, sites)
        values = torch.stack([self.dynamic[i, int(j != 0)] for i, j in sites])
        gains = values.square().mean(1).sqrt()
        if not gains.isfinite().all() or gains.min() <= 0:
            raise ValueError("Invalid dynamic stream gain")
        return gains

    def trace(self, data, width):
        routes = [[] for _ in self.routers]
        shared = []

        def save_gate(module, args, out):
            shared.append(
                out.reshape(len(data["input_ids"]), -1)[:, -width:].float().sigmoid()
            )

        with ExitStack() as stack:
            for layer, chunks in zip(self.routers, routes, strict=True):
                if self.dynamic is None:
                    stack.enter_context(
                        patch.object(
                            layer, "observe_routes", chunks.append, create=True
                        )
                    )
                else:

                    def save_route(module, args, out, chunks=chunks):
                        chunks.append(out[2])

                    stack.enter_context(layer.gate.register_forward_hook(save_route))
                    stack.enter_context(
                        layer.shared_expert_gate.register_forward_hook(save_gate)
                    )
            options = {"use_cache": False} if self.dynamic is not None else {}
            hidden = self.local.model.model(**data, **options).last_hidden_state[
                :, -width:
            ]
        if any(not part for part in routes) or (
            self.dynamic is not None and len(shared) != len(routes)
        ):
            raise ValueError("Incomplete router observations")
        ids = torch.stack(
            [
                torch.cat(parts).reshape(len(hidden), -1, parts[0].size(-1))[:, -width:]
                for parts in routes
            ]
        )
        return (
            hidden.float().cpu().clone(),
            ids.cpu(),
            torch.stack(shared).cpu() if shared else None,
        )

    @torch.no_grad()
    def metrics(self, digest, shift):
        if digest in self.cache:
            return self.cache[digest]
        out = []
        layers = []
        for data, keep, (stock, base, old_gate), start in self.panels:
            now, ids, gate = self.trace(data, keep.size(1))
            # Count set replacements, ignoring rank swaps within top-k.
            turnover = (
                (~(base[..., None] == ids[..., None, :]).any(-1)).float().mean(-1)
            )
            replaced = turnover.mean(0)
            if start == 0:
                layers.append([])
            layer = {"turnover": turnover[:, keep].sum(1), "tokens": int(keep.sum())}
            if gate is not None:
                layer["gate_change"] = (gate - old_gate).abs()[:, keep].sum(1)
            layers[-1].append(layer)
            delta = (now - stock).double()
            progress = delta @ shift / shift.square().sum()
            norm = delta.norm(dim=-1) / shift.norm()
            if start == 0:
                out.append([])
            for i, (k, p, d, r) in enumerate(
                zip(keep, progress, norm, replaced, strict=True)
            ):
                out[-1].append(
                    {
                        "progress": p[k].tolist(),
                        "drift": d[k].tolist(),
                        "router_turnover": r[k].tolist(),
                    }
                )
                if gate is not None:
                    out[-1][-1].update(
                        shared_gate=gate[:, i, k].mean(0).tolist(),
                        shared_gate_change=(gate[:, i, k] - old_gate[:, i, k])
                        .abs()
                        .mean(0)
                        .tolist(),
                    )
        result = {"reference": out[0], "target": out[1]}
        for name, batches in zip(("reference", "target"), layers, strict=True):
            count = sum(batch["tokens"] for batch in batches)
            result[name + "_by_layer"] = {
                key: (sum(batch[key] for batch in batches) / count).tolist()
                for key in batches[0]
                if key != "tokens"
            }
        self.cache[digest] = result
        return result
