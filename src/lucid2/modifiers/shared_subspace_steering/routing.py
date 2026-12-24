# SPDX-License-Identifier: Apache-2.0
"""Discover linear top-k routers and preserve the steering contrast under projection."""

from contextlib import ExitStack, contextmanager

import torch

from .projection import IneligibleFit
from .properties import plain_linear


def _matches(weight, inputs, out):
    """Require actual linear logits and selected expert indices on the same tokens."""
    if not isinstance(out, (tuple, list)) or not torch.is_tensor(inputs):
        return False
    n, width = weight.shape
    if inputs.ndim < 2 or inputs.size(-1) != width or not inputs.is_floating_point():
        return False
    x = inputs.reshape(-1, width)
    if not len(x):
        return False
    values = [v for v in out if torch.is_tensor(v) and v.ndim >= 2
              and v.shape[-1] and v.numel() == len(x) * v.shape[-1]]
    indices = [v.reshape(len(x), -1) for v in values if v.dtype in (torch.int32, torch.int64)
               and v.shape[-1] < n]
    if len(indices) != 1:
        return False
    ids = indices[0].long()
    for value in values:
        if not value.is_floating_point() or value.size(-1) != n:
            continue
        scores = value.reshape(-1, n)
        if not scores.isfinite().all() or not weight.any():
            continue
        # Bound temporary logits on long calibration sequences.
        for features, observed, chosen in zip(x.split(256), scores.split(256), ids.split(256)):
            predicted = torch.nn.functional.linear(features.to(weight), weight)
            if not torch.allclose(observed, predicted.to(observed), atol=1e-6, rtol=1e-5):
                break
            expected = observed.float().softmax(-1).topk(chosen.size(1)).indices
            if not torch.equal(expected.sort(1).values, chosen.sort(1).values):
                break
        else:
            return True
    return False


@contextmanager
def observe(layers, writers, result):
    """Observe the first stock calibration batch, without saving any token data."""
    seen, found = set(), {}
    with ExitStack() as stack:
        for i, group in writers.items():
            writer = group[0]
            if not plain_linear(writer):
                continue
            stack.enter_context(writer.register_forward_hook(lambda m, a, out, i=i: seen.add(i)))
            for module in layers[i].modules():
                if plain_linear(module):
                    continue
                for weight in module.parameters(recurse=False):
                    if (weight.ndim != 2 or weight.shape[1] != writer.out_features
                            or not 1 < weight.size(0) < weight.size(1)
                            or weight.is_meta or not weight.is_floating_point()):
                        continue

                    def check(m, args, kwargs, out, i=i, w=weight):
                        inputs = args[0] if args else next(iter(kwargs.values()), None)
                        if i in seen and _matches(w, inputs, out):
                            found.setdefault(i, []).append(w)

                    stack.enter_context(module.register_forward_hook(check, with_kwargs=True))
        yield
    result.update({i: weights[0] for i, weights in found.items() if len(weights) == 1})


def eligible(session, p):
    if (getattr(session, "sparrow_protocol", 5) < 8 or p.get("temporal")
            or p.get("gain_aware") or p.get("branches") == "feed_forward"):
        return []
    routers = getattr(session, "sparrow_routers", {})
    return [i for i, j in p["writers"] if not j and i in routers]


def live_weight(session, i):
    weight = session.sparrow_routers[i]
    if not any(t is weight for t in session.local.get_layers()[i].parameters()):
        raise IneligibleFit("SPARROW router changed since calibration")
    return weight


def protect(axis, weight):
    """Keep all inner products with the original axes, including dependent streams."""
    r = weight.detach().to(device="cpu", dtype=torch.float64)
    a = axis.double()
    if not torch.isfinite(r).all() or not torch.isfinite(a).all():
        raise IneligibleFit("Nonfinite router protection inputs")
    _, singular, vh = torch.linalg.svd(a, full_matrices=False)
    basis = vh[singular > singular[0] * torch.finfo(axis.dtype).eps]
    if not len(basis):
        raise IneligibleFit("Empty SPARROW steering space")
    # The small system is expert by expert. Never form a hidden-width projector.
    gram = r @ r.T
    projected = basis - ((basis @ r.T) @ torch.linalg.pinv(gram, hermitian=True)) @ r
    overlap = projected @ basis.T
    if torch.linalg.svdvals(overlap).min() <= torch.finfo(axis.dtype).eps:
        raise IneligibleFit("Router spans the requested steering direction")
    result = (a @ basis.T) @ torch.linalg.solve(overlap, projected)
    if not torch.isfinite(result).all() or (result @ r.T).norm() > 1e-6 * result.norm() * r.norm():
        raise IneligibleFit("Unstable router protection")
    return result.float()


def residual_energy(residual, axis, axes, contributions):
    """Include motion outside the target span without a token × hidden allocation."""
    basis = [axis.double()]
    coefficients = [residual.flatten(0, 1)]
    for i, (reach, prediction) in contributions.items():
        if i in axes:
            basis.append(axis.double() - axes[i].double())
            coefficients.append((reach[:, :, None] * prediction[:, None, :]).flatten(0, 1))
    x, directions = torch.cat(coefficients, 1), torch.cat(basis)
    return ((x.T @ x) * (directions @ directions.T)).sum()


def monitor(stack, layers, routers, scores):
    """Observe router scores during stock and attention-ablated calibration."""
    for i, weight in routers.items():
        def record(module, args, kwargs, output, i=i, weight=weight):
            inputs = args[0] if args else next(iter(kwargs.values()), None)
            if i in scores or not torch.is_tensor(inputs) or inputs.shape[-1:] != (weight.size(1),):
                scores[i] = None
                return
            scores[i] = torch.nn.functional.linear(inputs.to(weight), weight).detach().to("cpu", copy=True)

        for module in layers[i].modules():
            if any(t is weight for t in module.parameters(recurse=False)):
                stack.enter_context(module.register_forward_hook(record, with_kwargs=True))


def probe_options(session):
    if not getattr(session, "sparrow_routers", None):
        return {}
    return dict(routers=session.sparrow_routers, effects=session.router_effects)
