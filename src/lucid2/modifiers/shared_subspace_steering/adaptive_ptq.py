# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Fit static PTQ edits against decoded calibration responses."""

import math

import torch

from . import PACKED_LIMITS

METHODS = (
    "iterative",
    "attention_redirect",
    "conditional",
    "transport_carry",
    "adaptive_budget",
)


def allocate(amounts, gains):
    weights = {i: a * max(0.0, gains[i]) for i, a in amounts.items()}
    norm = math.hypot(*weights.values())
    factor = math.hypot(*amounts.values()) / norm if norm else 0.0
    return {i: w * factor for i, w in weights.items()}


def remaining(request, live, stock):
    return request - (live - stock)


def redirect(writes, n, axis, count=None):
    """Cancel excess local contrast load and route it toward the source axis."""
    centered = writes - writes[:n].mean(0)
    contrast = centered[n : n + (count or len(writes))].mean(0)
    if contrast.norm() <= 1e-10:
        return None
    unit = contrast / contrast.norm()
    load = (centered @ unit).clamp_min(0)
    load[:n] = 0
    return load[:, None] * (axis - unit)


def refine_attention(inputs, request, n, ridge):
    """Rank native columns by one-column ridge gain and refit in sample space.

    Effective support (participation ratio) shrinks for concentrated gain.
    The same map predicts reference and target responses.
    """
    from .geometry import fit_coefficients

    target = request[n:]
    power = inputs[:n].square().mean(0) + inputs[n:].square().mean(0)
    # The signed redirection is rank one. Factor out its output direction
    # so this ranking never materializes a dense input by output matrix.
    axis = target.mean(0)
    length = axis.norm()
    if length <= 1e-10:
        return None
    axis = axis / length
    load = target @ axis
    cross = load @ inputs[n:] / len(target)
    gain = cross.square() / (power + ridge * inputs.square().mean()).clamp_min(1e-20)
    if gain.max() <= 0:
        return None
    gain = gain / gain.max()
    width = max(1, round(float(gain.sum().square() / gain.square().sum())))
    columns = gain.argsort(descending=True, stable=True)[:width]
    design = inputs[:, columns]
    desired = torch.cat([load.new_zeros(n), load])[:, None]
    coeff = fit_coefficients(design, desired, n, ridge)
    return (design @ coeff.T) * axis


def conditional(good, bad, basis):
    """Two calibration clusters along the leading unexplained residual axis."""
    residual = good.mean(0) - bad
    residual -= (residual @ basis) @ basis.T
    centered = residual - residual.mean(0)
    if centered.norm() <= 1e-6:
        return None
    _, vectors = torch.linalg.eigh(centered.double() @ centered.double().T)
    positive = vectors[:, -1] > 0
    if positive.all() or not positive.any():
        return None
    return torch.where(
        positive[:, None], residual[positive].mean(0), residual[~positive].mean(0)
    )


def fit_scales(codes, scales, x, goal, probe, expected, replay=None, *, share=1.0, cap=PACKED_LIMITS[0]):
    """Steepest descent in decoded weight coordinates with FP16 feedback.

    Each block contributes its signed input sum times one scale. Freeze
    invisible blocks. Stop at the first failed validation step or exhaustion
    of the calibration response dimension. Replay the recorded step count.
    """
    mass = codes.square().sum(-1)
    inv = torch.where((scales > 0) & (mass > 0), mass.clamp_min(1).rsqrt(), 0.0)

    def design(rows):
        return torch.einsum(
            "obk,nbk->obn", codes, rows.reshape(len(rows), *codes.shape[1:])
        )

    train, valid = design(x), design(probe)

    def predict(d, features):
        return torch.bmm((d.float() - scales).unsqueeze(1), features).squeeze(1)

    best = scales.half()
    initial = error = expected.square().sum()
    if not 0 <= share <= 1:
        raise ValueError("Invalid packed distortion share")
    radius = cap * share * (mass * scales.square()).sum().sqrt()
    steps = 0
    if replay is not None and not 0 <= replay <= len(x):
        raise ValueError("Invalid packed step count")
    for _ in range(len(x) if replay is None else replay):
        residual = goal.T - predict(best, train)
        direction = torch.bmm(train, residual.unsqueeze(-1)).squeeze(-1) * inv.square()
        response = torch.bmm(direction.unsqueeze(1), train).squeeze(1)
        rate = (response * residual).sum(1) / response.square().sum(1).clamp_min(1e-20)
        delta = (best.float() + rate[:, None] * direction).clamp(0, 65504) - scales
        norm = (mass * delta.square()).sum().sqrt()
        delta *= (radius / norm.clamp_min(1e-20)).clamp_max(1.0)
        candidate = (scales + delta).half()
        # FP16 rounding can cross the decoded norm bound.
        if (mass * (candidate.float() - scales).square()).sum().sqrt() > radius:
            candidate = torch.nextafter(candidate, scales.half())
        loss = (predict(candidate, valid) - expected.T).square().sum()
        if replay is None and not loss < error:
            break
        best, error, steps = candidate, loss, steps + 1
    return best, steps, float((initial - error) / initial.clamp_min(1e-20))


class Transport:
    """Advance calibration activations through the actual edited prefix once."""

    def __init__(self, local, rows):
        self.model = local.model
        self.rows = local.sequences(rows)
        self.hidden = [None] * len(rows)
        self.start = 0

    def measure(self, i, matrix):
        # Leave the current block pending. On the next call it runs again
        # with its newly installed packed weights.
        model = self.model
        inputs, exits = [], []

        def capture(module, args):
            inputs.append(args[0][-1].float().cpu())

        for j, ids in enumerate(self.rows):
            angles = (
                torch.arange(len(ids), device=ids.device).float()[:, None]
                * model.rope_freq
            )
            x = (
                model.embed_tokens(ids)
                if self.hidden[j] is None
                else self.hidden[j].to(ids.device)
            )
            for layer in range(self.start, i):
                x = model.layers[layer](x, angles, 1)
            self.hidden[j] = x.cpu()
            with matrix.register_forward_pre_hook(capture):
                exits.append(model.layers[i](x, angles, 1)[-1].float().cpu())
        self.start = i
        return torch.stack(inputs), torch.stack(exits)


class AdaptiveWindow:
    def __init__(self, session, p):
        from copy import copy

        from .engine import Prompt
        from .geometry import shared_targets
        from .projection import IneligibleFit

        self.method = p["projection"]
        if self.method == "attention_redirect" and not any(
            i in session.writes for i, _ in p["writers"]
        ):
            raise IneligibleFit("No full attention writer in this window")
        self.params = p
        self.variants = {}
        self.shares = {}
        self.recorded = p.get("_encoded_projections", {})
        self.fit = fit = copy(session)
        count = min(len(session.good), len(session.bad))
        k = min(8, count // 3)
        if not k:
            raise IneligibleFit("Insufficient packed calibration")
        self.n = n = count - k
        self.train = list(range(n)) + list(
            range(len(session.good), len(session.good) + n)
        )
        self.probe = list(range(n, count)) + list(
            range(len(session.good) + n, len(session.good) + count)
        )
        fit.good, fit.bad = session.good[:n], session.bad[:n]
        fit.g = {i: v[:n] for i, v in session.g.items()}
        fit.b = {i: v[:n] for i, v in session.b.items()}
        source = p["source"]
        if (fit.g[source].mean(0) - fit.b[source].mean(0)).norm() <= 1e-10:
            raise IneligibleFit("No contrast on packed fit rows")
        _, self.basis, self.t = shared_targets(
            fit.g, fit.b, p["rank"], source, geometry=p.get("geometry", "centroid")
        )
        self.extra = None
        self.transport = None
        self.cumulative = 0
        self.cumulative_probe = 0
        if self.method == "conditional":
            self.extra = conditional(fit.g[source], fit.b[source], self.basis)
            if self.extra is None:
                raise IneligibleFit("No independent cluster direction")
        if self.method == "transport_carry":
            self.transport = Transport(
                session.local,
                [Prompt(session.system, t) for t in session.good + session.bad],
            )

    def project(self, session, i, name, codes, scales, amount):
        writer = session.writers[i]
        device = codes.device
        raw = session.x[i, 0]
        if self.transport:
            raw, live = self.transport.measure(i, writer.matrix)
        train, probe = raw[self.train], raw[self.probe]
        x = writer.matrix.rotate(train.to(device))
        z = writer.matrix.rotate(probe.to(device))
        record = self.recorded.get(name)
        if record is not None:
            if record["method"] != self.method:
                raise ValueError("Mismatched packed method")
            amount = record["amount"]
            self.shares[i] = record["share"]
        self.variants[name] = "base"
        if self.method == "attention_redirect":
            if not session.local.model.layers[i].full:
                return scales.half(), 0, 0.0
            writes = session.writes[i]
            # Estimate the load axis and its center on fit rows alone.
            target = redirect(
                torch.cat([writes[self.train], writes[self.probe]]),
                self.n,
                self.basis[:, 0],
                self.n,
            )
            if target is None:
                return scales.half(), 0, 0.0
            goal, expected = target[: len(train)], target[len(train) :]
        else:
            basis, coeff, _ = self.fit.regression(
                i, train, self.t, self.basis, self.params
            )
            goal = (train @ coeff.T) @ basis.T
            expected = (probe @ coeff.T) @ basis.T
        expected[: len(probe) // 2] = 0
        goal, expected = goal * amount, expected * amount
        if self.transport:
            stock = torch.cat([session.g[i], session.b[i]])
            self.cumulative = goal + self.cumulative
            self.cumulative_probe = expected + self.cumulative_probe
            goal = remaining(self.cumulative, live[self.train], stock[self.train])
            expected = remaining(
                self.cumulative_probe, live[self.probe], stock[self.probe]
            )

        if protection := self.params.get("continuation_protection"):
            guards = session._continuations[i].to(x) * protection**0.5
            x = torch.cat((x, writer.matrix.rotate(guards)))

        def solve(target, replay=None):
            if protection:
                target = torch.nn.functional.pad(target, (0, 0, 0, len(guards)))
            return fit_scales(
                codes,
                scales,
                x,
                target.to(device),
                z,
                expected.to(device),
                replay,
                share=self.shares.get(i, 1.0),
                cap=self.params.get("packed_limit", PACKED_LIMITS[0]),
            )

        candidates = {"base": goal}
        if self.method == "attention_redirect":
            refined = refine_attention(train, goal, self.n, self.params["ridge"])
            if refined is not None:
                candidates["columns"] = refined
        if self.extra is not None:
            source = self.params["source"]
            full = (
                self.fit.g[source].mean(0)
                - session.b[source][self.n : self.n + len(probe) // 2]
            )
            expected[len(probe) // 2 :] = full * amount
            augmented = goal.clone()
            augmented[self.n :] += self.extra * amount
            candidates["cluster"] = augmented
        if record:
            key = record["variant"]
            self.variants[name] = key
            return solve(candidates[key], record["steps"])
        best = solve(goal)
        for key, target in candidates.items():
            if key == "base":
                continue
            result = solve(target)
            if result[2] > best[2]:
                best = result
                self.variants[name] = key
        return best
