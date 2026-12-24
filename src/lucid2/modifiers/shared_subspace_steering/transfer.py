# SPDX-License-Identifier: Apache-2.0
"""Measured token gates and residual stream transport for SPARROW."""

from contextlib import ExitStack

import torch

from .properties import plain_linear


def _projections(root):
    # Individual routed banks cannot provide one token-aligned dense write.
    if isinstance(root, (torch.nn.ModuleList, torch.nn.ModuleDict)):
        return
    if isinstance(root, torch.nn.Linear):
        yield root
    else:
        for child in root.children():
            yield from _projections(child)


@torch.no_grad()
def gated_sites(session, rows, shared):
    """Identify token gates by intervention. No branch or projection name is required."""
    from .engine import _writer_storage

    session.gate_connections = {}
    session.unverified_gates = set()
    if session.codec is not None:
        return {}
    local = session.local
    layers = local.get_layers()
    candidates = {}
    for i, group in session.writers.items():
        attention = group[0]
        choices = []
        for branch in layers[i].children():
            if attention in branch.modules():
                continue
            projections = list(_projections(branch))
            gates = [m for m in projections if m.out_features == 1]
            if not gates:
                continue
            for writer in projections:
                if (writer.out_features == attention.out_features and plain_linear(writer)
                        and _writer_storage(writer, shared) is not None):
                    choices.extend((writer, gate) for gate in gates if writer is not gate)
        if choices:
            candidates[i] = choices
    result = {}
    for step in range(max(map(len, candidates.values()), default=0)):
        group = {i: options[step] for i, options in candidates.items() if step < len(options)}
        for i, connection in _verify(local, rows[:local.batch_size], group).items():
            writer, gate = group[i]
            result.setdefault((i, writer), []).append((gate, connection))
    bindings = {}
    for (i, writer), matches in result.items():
        if len(matches) != 1:
            continue
        writers = session.writers[i]
        if writer not in writers:
            writers.append(writer)
        site = i, writers.index(writer)
        bindings[site], connection = matches[0]
        if connection is not None:
            session.gate_connections[site] = connection
    # A scalar sibling may be an independent additive path. Keep an existing
    # writer only if a separate writer-only intervention verifies direct carry.
    for j in range(1, max(map(len, session.writers.values()), default=0)):
        pending = {
            i: (writer, None) for i, choices in candidates.items() for writer, _ in choices
            if (i, j) not in bindings and len(session.writers[i]) > j
            and session.writers[i][j] is writer
        }
        if not pending:
            continue
        direct = _verify(local, rows[:local.batch_size], pending)
        for i in pending.keys() - direct.keys():
            session.unverified_gates.add((i, j))
            print(f"[lucid2] Skipping SPARROW writer {i}.{j}: cannot verify scalar gate")
    return bindings


def _verify(local, rows, candidates):
    """Match the actual block delta to a unique gate and optional stream injection."""
    layers = local.get_layers()
    stock, gates, changes, verified = {}, {}, {}, {}
    generator = torch.Generator().manual_seed(5731)
    connections = {i: {} for i in candidates}
    invalid = set()

    def save(site, out, bucket):
        if site in bucket or not torch.is_tensor(out) or not out.is_floating_point():
            invalid.add(site)
        else:
            bucket[site] = out.detach().cpu().clone()

    def perturb(site, output):
        if site not in stock or not torch.is_tensor(output) or not output.is_floating_point():
            invalid.add(site)
            return
        # Match the probe to the residual scale so BF16 addition retains the change.
        step = stock[site].float().square().mean().sqrt().clamp_min(1e-5).to(output.device)
        # A channel-only pattern cannot detect a permutation of token positions.
        sign = torch.randint(2, output.shape, generator=generator, dtype=torch.int8)
        changed = (output.float() + step * sign.mul_(2).sub_(1).to(output.device)).to(output)
        save(site, output, changes)
        if site not in invalid:
            changes[site] = changes[site], changed.cpu()
        return changed

    def perturb_gate(site, output):
        save(site, output, gates)
        if site in invalid:
            return
        # Force a change even when the stock gate saturates or is constant.
        changed = torch.where(output >= 0, -2., 2.).to(output)
        gates[site] = gates[site], changed.cpu()
        return changed

    def observe(site, module, out):
        if site not in stock or not isinstance(out, (tuple, list)):
            return
        size = stock[site].numel() // candidates[site][0].out_features
        for slot, tensor in enumerate(out):
            if torch.is_tensor(tensor) and tensor.is_floating_point() and tensor.numel() == size:
                key = module, slot
                bucket = connections[site]
                bucket[key] = tensor.detach().cpu().clone() if key not in bucket else None

    def check(site, output):
        out = output[0] if isinstance(output, tuple) else output
        if site in invalid or site not in stock or not torch.is_tensor(out) or stock[site].shape != out.shape:
            invalid.add(site)
            return
        original = stock[site].to(out)
        direct = candidates[site][1] is None
        if (direct or site in gates) and site in changes:
            before, after = changes.pop(site)
            width = candidates[site][0].out_features
            if before.shape[-1:] == (width,) and before.numel() and out.numel() % before.numel() == 0:
                streams = out.numel() // before.numel()
                before = before.float().reshape(-1, 1, width)
                after = after.float().reshape_as(before)
                if not direct:
                    gate, alternate = gates.pop(site)
                    if gate.shape[-1:] != (1,) or gate.numel() != len(before):
                        return (original, *output[1:]) if isinstance(output, tuple) else original
                    after = after * alternate.sigmoid().float().reshape(-1, 1, 1)
                    before = before * gate.sigmoid().float().reshape(-1, 1, 1)
                expected = after - before
                actual = (out.float() - original.float()).cpu().reshape(-1, streams, width)
                options = connections[site] if streams > 1 else {None: torch.ones(len(actual), 1)}
                matches = []
                for key, value in options.items():
                    if value is None or value.shape[-1:] != (streams,):
                        continue
                    prediction = expected * value.float().reshape(-1, streams, 1)
                    error = (actual - prediction).norm()
                    if not torch.isfinite(error):
                        continue
                    matches.append((float(error), key, prediction))
                if matches:
                    matches.sort(key=lambda item: item[0])
                    error, key, best = matches[0]
                    # Separate near-identical injection tuples even in BF16. A
                    # prediction within the observed noise radius is ambiguous.
                    if (error < 8 * torch.finfo(out.dtype).eps * best.norm()
                            and all((best - other).norm() > 2 * error for _, _, other in matches[1:])):
                        verified[site] = key
        return (original, *output[1:]) if isinstance(output, tuple) else original

    for probe in (False, True):
        with ExitStack() as stack:
            for site, (writer, gate) in candidates.items():
                layer = layers[site]
                if probe:
                    if gate is not None:
                        stack.enter_context(gate.register_forward_hook(
                            lambda m, a, out, k=site: perturb_gate(k, out)))
                    stack.enter_context(writer.register_forward_hook(
                        lambda m, a, out, k=site: perturb(k, out)))
                    for module in layer.children():
                        stack.enter_context(module.register_forward_hook(
                            lambda m, a, out, k=site: observe(k, m, out)))
                    stack.enter_context(layer.register_forward_hook(
                        lambda m, a, out, k=site: check(k, out)))
                else:
                    stack.enter_context(layer.register_forward_hook(
                        lambda m, a, out, k=site: save(k, out[0] if isinstance(out, tuple) else out, stock)))
            local.get_logits(rows)
    return {i: spec for i, spec in verified.items() if i not in invalid}


@torch.no_grad()
def stream_maps(session, p, plan, axis):
    """Estimate block-exit to target transport on the strongest contrast direction."""
    from .projection import IneligibleFit

    source = p["source"]
    origins = sorted({i for i, _ in p["writers"] if i < source})
    batch, (b, length), positions, _ = max(plan, key=lambda part: len(part[2]))
    streams, width = axis.shape
    if not origins or len(positions) < streams * len(origins):
        return {}
    local = session.local
    layers = local.get_layers()
    direction = axis[axis.norm(dim=1).argmax()]
    direction = direction / direction.norm()
    generator = torch.Generator().manual_seed(1931)
    forward = getattr(local, "forward_all_tokens", None) or local.get_logits

    def probe():
        signs = torch.randint(2, (len(origins), len(positions), streams), generator=generator)
        signs = signs.float().mul_(2).sub_(1)
        results, designs = [], []

        def hook(i, out):
            value = out[0] if isinstance(out, tuple) else out
            if (i in seen or not torch.is_tensor(value) or value.shape not in (
                (b, length, streams, width), (b, length, streams * width), (b * length, streams * width)
            )):
                raise IneligibleFit("Unstable SPARROW stream layout")
            seen.add(i)
            flat = value.reshape(b * length, streams, width)
            index = positions.to(value.device)
            selected = flat.index_select(0, index).float()
            unit = direction.to(selected)
            if i == source:
                results.append((selected @ unit).cpu())
                return
            amplitude = selected.norm(dim=-1) * torch.finfo(value.dtype).eps ** .5
            amplitude *= signs[origins.index(i)].to(selected) * polarity
            updated = (selected + amplitude[..., None] * unit).to(value)
            actual[i] = ((updated.float() - selected) @ unit).cpu()
            changed = flat.index_copy(0, index, updated).view_as(value)
            return (changed, *out[1:]) if isinstance(out, tuple) else changed

        with ExitStack() as stack:
            for i in [*origins, source]:
                stack.enter_context(layers[i].register_forward_hook(
                    lambda m, a, out, i=i: hook(i, out)))
            for polarity in (1, -1):
                seen, actual = set(), {}
                forward(batch)
                if len(seen) != len(origins) + 1:
                    raise IneligibleFit("Missing SPARROW stream visit")
                designs.append(torch.cat([actual[i] for i in origins], dim=1))
        return (designs[0] - designs[1]).double(), (results[0] - results[1]).double()

    x, y = probe()
    if not x.isfinite().all() or not y.isfinite().all() or torch.linalg.matrix_rank(x) < x.size(1):
        return {}
    fit = torch.linalg.lstsq(x, y, driver="gels").solution
    baseline = torch.eye(streams, dtype=torch.double).repeat(len(origins), 1)
    if session.retention is not None:
        for i, block in zip(origins, baseline.split(streams)):
            block *= session.retention[i + 1:source + 1].prod(0)
    check, target = probe()
    # Retain the stock transport rule unless fresh signs favor the joint estimate.
    error = (check @ fit - target).norm()
    if not (error < (check @ baseline - target).norm() and error < target.norm()):
        return {}
    return dict(zip(origins, fit.float().split(streams)))
