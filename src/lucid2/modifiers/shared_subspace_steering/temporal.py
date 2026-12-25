# SPDX-License-Identifier: Apache-2.0
"""SPARROW for verified causal filters and repeated physical writers."""

import hashlib
import math

import torch

from .projection import IneligibleFit


@torch.no_grad()
def response(module):
    """Identify the complete wrapper, including skips, scale and tap order."""
    conv = getattr(module, "conv1d", module)
    if (not isinstance(conv, torch.nn.Conv1d) or conv.groups != conv.in_channels
            or conv.out_channels != conv.in_channels or conv.stride != (1,)):
        raise IneligibleFit("Expected a depthwise causal filter")
    k = (conv.kernel_size[0] - 1) * conv.dilation[0] + 1
    if k > conv.in_channels:
        raise IneligibleFit("Filter exceeds the SPARROW response width")
    x = conv.weight.new_zeros(2, 2 * k + 1, conv.in_channels)
    x[0, 0] = 1
    x[1] = torch.randn(x[1].shape, generator=torch.Generator().manual_seed(71)).to(x)

    def run(value):
        try:
            out = module(value)
        except (TypeError, ValueError, RuntimeError) as exc:
            if isinstance(exc, torch.OutOfMemoryError):
                raise
            raise IneligibleFit("Cannot isolate the post-writer filter") from exc
        if not torch.is_tensor(out) or out.shape != value.shape:
            raise IneligibleFit("Post-writer filter changed token layout")
        return out.float()

    observed = run(x) - run(torch.zeros_like(x))
    h = observed[0, :k].clone()
    expected = torch.zeros_like(observed)
    for lag, tap in enumerate(h):
        expected[:, lag:] += x[:, :x.size(1)-lag].float() * tap
    error = (observed - expected).norm()
    if (not h[0].any() or not torch.isfinite(observed).all()
            or error > 8 * torch.finfo(x.dtype).eps * observed.norm()):
        raise IneligibleFit("Post-writer response is not stationary causal depthwise filtering")
    return h.cpu()


def _native(session, writer):
    from .properties import plain_linear
    if (not plain_linear(writer) or not writer.weight.is_floating_point()
            or hasattr(writer, "s3_deploy") or getattr(writer, "s3_grid", None) is not None):
        return False
    if session.codec is None:
        return not hasattr(writer, "s3_project")
    verify = getattr(session.codec, "temporal_writer", None)
    return callable(verify) and verify(writer)


def discover(session, measured, consumers):
    """Only independently editable native matrices with stable observed visits."""
    paths = {}
    # A temporal window may include ordinary writers as well as filtered ones.
    session.temporal_sites = set()
    if session.injection or not (session.visits or consumers):
        return paths
    for site in sorted(measured):
        i, j = site
        kind = session.specs.get(i, {}).get(j, {}).get("kind")
        writer = session.writers[i][j]
        if site not in session.x or not _native(session, writer):
            continue
        session.temporal_sites.add(site)
        if kind == "depthwise_conv" and site in consumers:
            try:
                h = response(consumers[site])
                if h.size(1) != writer.out_features:
                    raise IneligibleFit("Incompatible filter width")
            except IneligibleFit as exc:
                print(f"[lucid2] Skipping SPARROW writer {i}.{j}: {exc}")
                continue
            paths[site] = consumers[site]
        elif kind == "clean" and site in session.visits:
            paths[site] = None
    return paths


def visits(session, site):
    repeated = session.visits.get(site)
    return 1 if repeated is None else repeated.size(1)


def history_indices(positions, mask, taps):
    """Gather actual predecessors, even when target positions were subsampled."""
    width = mask.size(1)
    index = positions[:, None] - torch.arange(taps)
    valid = index >= (positions // width * width)[:, None]
    index.clamp_min_(0)
    valid &= mask.flatten()[index].bool()
    return index, valid


@torch.no_grad()
def _reach(session, source, site, plan, axis, direction, taps):
    """Regress the last target visit's directional response on signed visit probes."""
    from .sparrow import _capture

    i, j = site
    n = visits(session, site)
    module = session.writers[i][j]
    batch, (b, length), positions, last = max(plan, key=lambda part: len(part[2]))
    if len(positions) < n:
        raise IneligibleFit("Too few positions to distinguish SPARROW visits")
    mask = session.local.batch(batch)["attention_mask"].cpu()
    index, valid = history_indices(positions, mask, len(taps))
    effect = (taps * direction * axis).sum(1)
    generator = torch.Generator().manual_seed(1729)
    # Independent sign patterns for identification and out-of-sample validation.
    def probe():
        signs = torch.randint(2, (n, b * length), generator=generator).float().mul_(2).sub_(1)
        amplitudes = []
        def inject(_, args, output):
            if (not torch.is_tensor(output) or output.shape not in (
                    (b, length, axis.numel()), (b * length, axis.numel()))
                    or len(amplitudes) >= n):
                raise IneligibleFit("Unstable SPARROW probe layout")
            flat = output.reshape(b * length, -1).float()
            amplitude = signs[len(amplitudes)].to(flat) * (
                flat.norm(dim=1) * math.sqrt(torch.finfo(output.dtype).eps)
                / direction.norm().to(flat)
            )
            amplitude.masked_fill_(~mask.flatten().bool().to(flat.device), 0)
            amplitudes.append(amplitude.cpu())
            return (flat + polarity * amplitude[:, None] * direction.to(flat)).to(output.dtype).view_as(output)

        results, designs = [], []
        for polarity in (1, -1):
            amplitudes.clear()
            with module.register_forward_hook(inject):
                results.append(_capture(session, [(batch, (b, length), positions, last)],
                                        source, [], axis, final_visit=True)["projection"])
            if len(amplitudes) != n:
                raise IneligibleFit("Inconsistent SPARROW visit count")
            designs.append(((torch.stack(amplitudes)[:, index] * valid) @ effect).T)
        return torch.stack(designs).double().mean(0), (results[0] - results[1]).double() / 2

    x, y = probe()
    if not x.isfinite().all() or not y.isfinite().all() or torch.linalg.matrix_rank(x) < n:
        raise IneligibleFit("Unidentifiable SPARROW visit gains")
    gains = torch.linalg.lstsq(x, y, driver="gels").solution
    check, target = probe()
    if not (check @ gains - target).norm() < target.norm():
        raise IneligibleFit("SPARROW visit response failed independent validation")
    return gains.float()


def paths(session, p, plan, axis):
    from .sparrow import writer_key

    result = {}
    for i, j in p["writers"]:
        site = i, j
        post = session.sparrow_paths.get(site)
        h = response(post) if post is not None else torch.ones_like(axis)
        power = h.square().sum(0)
        direction = axis * h[0] / (power + p["ridge"] * power.mean())
        if not direction.norm().isfinite() or not direction.any():
            raise IneligibleFit("Unreachable causal SPARROW direction")
        direction /= direction.norm()
        gain = _reach(session, p["source"], site, plan, axis, direction, h)
        result[writer_key(i, j)] = (direction, h, gain)
    return result


def backfit(session, shift, reference, inputs, p, paths, axis, turns):
    """Compress each filter's hidden-space least squares into tap coordinates."""
    from .sparrow import InactiveWriter, _site, projection, ridge, remove_reference

    weights = torch.ones(len(reference), dtype=torch.double)
    weights[reference] = p["reference_weight"]
    if turns is not None:
        weights[turns & reference] *= p.get("turn_weight", 1.)
    residual = shift[:, None] * axis
    factors = {}
    clipped = set()
    axes = {key: path[0] for key, path in paths.items()}

    def feedback(key, z, sign):
        i, j = _site(key)
        w = session.writers[i][j].weight
        a, b, stats = projection((axes, factors, {}), key, w, p["strength"])
        if stats["clipped"]:
            clipped.add(key)
        # Use the exact storage cast performed by the native deployment path.
        delta = torch.addmm(w.float(), a, b).to(w.dtype).float() - w.float()
        for lag, tap in enumerate(paths[key][1]):
            for start in range(0, len(z), 1024):
                rows = slice(start, start + 1024)
                change = z[rows, lag].to(delta) @ delta.T
                residual[rows].addcmul_(change.cpu(), tap, value=sign / p["strength"])

    for _ in range(p["passes"]):
        for key, (direction, h, _) in paths.items():
            z = inputs(key)
            if key in factors:
                feedback(key, z, 1)
            q, r = torch.linalg.qr((h * direction).T, mode="reduced")
            design = (r @ z).flatten(0, 1)
            target = (residual @ q).reshape(-1, 1)
            try:
                if p.get("benign_null"):
                    design = remove_reference(design, reference.repeat_interleave(len(h)), p["benign_null"])
                factors[key], _ = ridge(design, target, weights.repeat_interleave(len(h)), p["ridge"])
                feedback(key, z, -1)
            except InactiveWriter:
                factors.pop(key, None)
    if not factors:
        raise IneligibleFit("No active temporal SPARROW writer")
    return axes, factors, residual, clipped


def capacity(session, p, limit, budget):
    """Bound lagged inputs and the compressed ridge design per writer."""
    for i, j in p["writers"]:
        post = session.sparrow_paths.get((i, j))
        writer = session.writers[i][j]
        if not _native(session, writer) or session.specs.get(i, {}).get(j, {}).get("kind") == "norm":
            raise IneligibleFit("Temporal SPARROW requires native unnormalized writers")
        taps = 1
        if post is not None:
            conv = getattr(post, "conv1d", post)
            taps += (conv.kernel_size[0] - 1) * conv.dilation[0]
        limit = min(limit, budget // (4 * taps * writer.in_features))
    return limit


def fingerprint(digest, paths):
    h = hashlib.sha256(digest.encode())
    for key, tensors in paths.items():
        h.update(repr(key).encode())
        for value in tensors:
            h.update(repr(value.shape).encode())
            h.update(value.contiguous().numpy().tobytes())
    return h.hexdigest()
