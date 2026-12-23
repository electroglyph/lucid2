# SPDX-License-Identifier: Apache-2.0
"""Token-level weighted backfitting, following SPARROW stage 1 (e3fcaf8)."""

import hashlib
import math
from contextlib import ExitStack, nullcontext
from itertools import zip_longest

import torch

from . import DEFAULT_UPDATE_LIMIT
from .geometry import residual_contrasts
from .layout import WRITER_PATHS
from .projection import IneligibleFit
from .properties import attention_streams, connection, feed_forward, writer_input

MAX_ROWS = 40_000
CACHE_BYTES = 1 << 30


def _attention_branch(layer, writer):
    for branch, attr in WRITER_PATHS:
        if branch == "conv":
            continue
        output = getattr(getattr(layer, branch, None), attr, None)
        if output is writer or getattr(output, "linear", None) is writer:
            return branch
    return None


def _aligned(session, measured, i, j):
    site = i, j
    if site not in measured or site not in session.x or site in session.visits:
        return False
    spec = session.specs.get(i, {}).get(j, {})
    if spec.get("kind") == "norm":
        return spec.get("pointwise") and math.isfinite(spec.get("probed_ratio", math.nan))
    return spec.get("kind") != "depthwise_conv"


def sites(session, measured=None):
    """Only measured attention outputs with one aligned invocation."""
    if not getattr(session.local.settings, "sparrow", False):
        return ()
    if not callable(getattr(session.local, "batch", None)):
        return ()
    layers = session.local.get_layers()
    if measured is None:
        measured = measured_sites(session, session.writers)
    result = []
    for i, group in sorted(session.writers.items()):
        if not _aligned(session, measured, i, 0):
            continue
        if _attention_branch(layers[i], group[0]) is not None:
            result.append(i)
    return tuple(result)


def measured_sites(session, writers):
    measured = session.oblique_sites
    if not getattr(session.local.settings, "joint_writers", True):
        from .engine import Prompt
        from .joint import active_paths

        measured = {}
        for text in (session.good[0], session.bad[0]):
            try:
                measured.update(
                    active_paths(session.local, writers, [Prompt(session.system, text)])
                )
            except IneligibleFit:
                return {}
    return measured


def feed_forward_sites(session, measured):
    """Use only active, token-aligned output modules in the verified inventory."""
    if not callable(getattr(session.local, "batch", None)):
        return ()
    layers = session.local.get_layers()
    result = []
    for i, group in sorted(session.writers.items()):
        if len(group) < 2:
            continue
        if session.injection and connection(layers[i], "mlp", i) is None:
            continue
        ff = feed_forward(layers[i], group[0])
        for j in range(1, len(group)):
            # A separate shared-expert gate changes reach at each position.
            if ff is None or (j == 1 and ff.gate is not None):
                continue
            if _aligned(session, measured, i, j):
                result.append((i, j))
    return tuple(sorted(result, key=lambda site: -site[0]))


def writer_key(i, j):
    # Attention-only packed backends use layer indices.
    return (i, j) if j else i


def _site(key):
    return key if isinstance(key, tuple) else (key, 0)


def _writer(session, key):
    if hasattr(session, "sparrow_matrices"):
        return session.sparrow_matrices[key]
    i, j = _site(key)
    return session.writers[i][j]


def _ff_window(session, source, span):
    return [
        [i, j] for i, j in getattr(session, "sparrow_ff_sites", ())
        if source - span < i <= source
    ]


def window(sites, source, span):
    return [[i, 0] for i in reversed(sites) if source - span < i <= source]


def locations(session):
    valid, scores = residual_contrasts(session.g, session.b)
    targets = sorted(valid, key=scores.get, reverse=True)
    # Interleave depth bands before revisiting a target with a different span.
    bands = [[] for _ in range(3)]
    for t in targets:
        bands[min(2, 3 * t // len(session.g))].append(t)
    order = [
        t
        for row in zip_longest(*sorted(bands, key=lambda b: -scores[b[0]] if b else 2))
        for t in row
        if t is not None
    ]
    labels = list(getattr(session, "modes", {}))
    seen = set()
    # Rotate the starting span across depths, retaining every target/span pair.
    spans = (2, 4, 8, 1, 12, 3, 5, 6, 7, 9, 10, 11)
    for offset in range(len(spans)):
        for index, t in enumerate(order):
            span = spans[(offset + index) % len(spans)]
            for writers in (
                window(getattr(session, "sparrow_sites", ()), t, span), _ff_window(session, t, span)
            ):
                key = t, tuple(map(tuple, writers))
                if not writers or key in seen:
                    continue
                seen.add(key)
                feedback = len(writers) > 1 and not hasattr(session, "sparrow_matrices")
                yield {
                    "fit": "sparrow",
                    **({"branches": "feed_forward"} if writers[0][1] else {}),
                    **({"clip_feedback": True} if feedback else {}),
                    **({"axis_modes": labels.copy()} if labels else {}),
                    **({"aligned_modes": True} if len(labels) > 1 else {}),
                    "source": t,
                    "span": span,
                    "writers": writers,
                    "strength": 1.5,
                    "gate": 0.3,
                    "reference_weight": 10.0,
                    "ridge": 0.01,
                    "passes": 1 if len(writers) == 1 else 2,
                }


def _normalized(session, i):
    return getattr(session, "specs", {}).get(i, {}).get(0, {}).get("kind") == "norm"


def _linear_attention(session, i):
    if hasattr(session, "sparrow_matrices"):
        return False
    return _attention_branch(session.local.get_layers()[i], session.writers[i][0]) == "linear_attn"


def _valid_window(session, p):
    if "branches" in p:
        return p["branches"] == "feed_forward" and p["writers"] == _ff_window(
            session, p["source"], p["span"]
        )
    sites = getattr(session, "sparrow_sites", ())
    if p["writers"] == window(sites, p["source"], p["span"]):
        return True
    # Reconstruct each historical selection rule exactly for replay.
    full = tuple(i for i in sites if not _linear_attention(session, i))
    if p["writers"] == window(full, p["source"], p["span"]):
        return True
    legacy = tuple(i for i in full if not _normalized(session, i))
    return p["writers"] == window(legacy, p["source"], p["span"])


def validate(session, p):
    required = {
        "fit",
        "source",
        "span",
        "writers",
        "strength",
        "gate",
        "reference_weight",
        "ridge",
        "passes",
    }
    allowed = required | {"location", "storage_policy", "axis_modes", "aligned_modes"}
    if hasattr(session, "sparrow_matrices"):
        allowed.update(("projection", "_encoded_projections"))
    else:
        allowed.update(("branches", "clip_feedback"))
        if "parent" in p and getattr(session, "memory", None):
            allowed.update(("parent", "read", "write", "balance", "protect_read"))
            if (
                type(p["parent"]) is not int or p["parent"] < 0
                or any(
                    type(p.get(k)) not in (int, float) or not math.isfinite(p[k]) or p[k] < 0
                    for k in ("read", "write", "balance")
                )
                or not (p["read"] or p["write"])
                or type(p.get("protect_read", False)) is not bool
            ):
                raise ValueError("Invalid SPARROW memory gains")
    if (
        not required <= p.keys()
        or type(p["source"]) is not int
        or p["source"] not in session.g
        or type(p["span"]) is not int
        or not 1 <= p["span"] <= 12
        or not p["writers"]
        or ("clip_feedback" in p and (p["clip_feedback"] is not True or len(p["writers"]) < 2))
        or not _valid_window(session, p)
        or type(p["passes"]) is not int
        or p["passes"] not in (1, 2)
        or any(
            not math.isfinite(p[k]) or p[k] <= 0
            for k in ("strength", "ridge", "reference_weight")
        )
        or not 0 <= p["gate"] <= 1
        or ("axis_modes" in p and p["axis_modes"] != list(session.modes))
        or ("aligned_modes" in p and (
            p["aligned_modes"] is not True or len(p.get("axis_modes", ())) < 2
        ))
        or p.keys() - allowed
    ):
        raise ValueError("Invalid SPARROW parameters")


def _plan(session, limit=None):
    limit = MAX_ROWS if limit is None else limit
    from .engine import Prompt

    local = session.local
    rows = [Prompt(session.system, t) for t in session.good + session.bad]
    batches = []
    lengths = []
    digest = hashlib.sha256(len(session.good).to_bytes(8, "little"))
    # Replay identifies logical positions. Cached activations also depend
    # on where those tokens appeared in each padded forward pass.
    layout = hashlib.sha256()
    for start in range(0, len(rows), local.batch_size):
        batch = rows[start : start + local.batch_size]
        inputs = local.batch(batch)
        ids = inputs.get("input_ids")
        if not torch.is_tensor(ids):
            raise IneligibleFit("SPARROW requires aligned token masks")
        mask = inputs.get("attention_mask")
        if mask is None and hasattr(session, "sparrow_matrices") and len(batch) == 1:
            # The PTQ trainer processes a single unpadded sequence.
            mask = torch.ones_like(ids, dtype=torch.bool)
        if (
            not torch.is_tensor(mask)
            or mask.ndim != 2
            or len(mask) != len(batch)
            or ids.shape != mask.shape
        ):
            raise IneligibleFit("SPARROW requires aligned token masks")
        mask = mask.cpu()
        if mask.dtype != torch.bool and not ((mask == 0) | (mask == 1)).all():
            raise IneligibleFit("SPARROW requires a binary attention mask")
        mask = mask.bool()
        ids = ids.cpu().long()
        layout.update(torch.tensor(mask.shape, dtype=torch.int64).numpy().tobytes())
        layout.update(mask.contiguous().numpy().tobytes())
        layout.update(ids.contiguous().numpy().tobytes())
        sizes = mask.sum(1)
        if not sizes.all():
            raise IneligibleFit("Empty SPARROW calibration row")
        lengths.extend(sizes.tolist())
        digest.update(ids[mask].contiguous().numpy().tobytes())
        batches.append((batch, mask))

    total = sum(lengths)
    keep = torch.ones(total, dtype=torch.bool)
    if total > limit:
        rng = torch.Generator().manual_seed(session.local.settings.seed)
        keep[torch.randperm(total, generator=rng)[limit:]] = False
    digest.update(torch.tensor(lengths).numpy().tobytes())
    digest.update(keep.numpy().tobytes())
    reference = torch.arange(total)[keep] < sum(lengths[: len(session.good)])
    if not reference.any() or reference.all():
        raise IneligibleFit("SPARROW needs calibration positions from both groups")
    plan = []
    start = 0
    for batch, mask in batches:
        stop = start + int(mask.sum())
        positions = mask.flatten().nonzero().flatten()[keep[start:stop]]
        last = mask.shape[1] - 1 - mask.flip(1).long().argmax(1)
        plan.append((batch, mask.shape, positions, last))
        start = stop
    return plan, reference, digest.hexdigest(), layout.digest()


class _TrimmedCapture(Exception):
    """A decoder may apply its final-logit shortcut inside earlier blocks."""


def _capture(session, plan, source, writers, axis=None):
    """Gather only selected positions. Hooks never retain full model outputs."""
    local = session.local
    layers = local.get_layers()
    connections = attention_streams(local, session.writers)
    if connections:
        connections = connections.copy()
        for key in writers:
            i, j = _site(key)
            if j:
                spec = connection(layers[i], "mlp", i)
                if spec is None:
                    raise IneligibleFit("Missing feed-forward stream connection")
                connections[key] = spec
    saved = {}
    count = sum(len(positions) for _, _, positions, _ in plan)
    start = 0
    streams = session.g[source].size(1) if connections else 1
    width = session.g[source].size(-1)

    full_forward = getattr(local, "forward_all_tokens", None)
    retry = callable(full_forward)

    def record(key, value, features):
        if (
            retry and length > 1 and key not in current
            and (
                value.shape in ((b, features), (b, 1, features))
                or (features == streams * width and value.shape == (b, 1, streams, width))
            )
        ):
            raise _TrimmedCapture
        if (
            key in current
            or value.shape
            not in (
                (b * length, features),
                (b, length, features),
                (b, length, streams, width),
            )
            or value.numel() != b * length * features
        ):
            raise IneligibleFit("Repeated or misaligned SPARROW token capture")
        flat = value.reshape(b * length, features)
        index = ends if key == "ends" else positions
        data = flat.index_select(0, index.to(flat.device)).float()
        if key == "projection":
            data = data @ axis.flatten().to(data)
        current.add(key)
        if key not in saved:
            total = len(session.good) + len(session.bad) if key == "ends" else count
            saved[key] = torch.empty(
                (total, *data.shape[1:]), dtype=data.dtype, device="cpu"
            )
        saved[key][start : start + len(index)].copy_(data)

    with ExitStack() as stack:

        def target(_, args, out):
            record(
                "ends" if axis is None else "projection",
                out[0] if isinstance(out, tuple) else out,
                streams * width,
            )

        stack.enter_context(layers[source].register_forward_hook(target))
        for i in writers:
            writer = _writer(session, i)

            def capture_input(module, args, kwargs, i=i):
                record(i, writer_input(args, kwargs), session.x[_site(i)].size(-1))

            stack.enter_context(writer.register_forward_pre_hook(capture_input, with_kwargs=True))
            if i in connections:
                module, slot = connections[i]

                def capture_reach(_, args, out, i=i, slot=slot):
                    if not isinstance(out, (tuple, list)) or len(out) <= slot or not torch.is_tensor(out[slot]):
                        raise IneligibleFit("Unsupported SPARROW stream connection")
                    record(("reach", i), out[slot], streams)

                stack.enter_context(module.register_forward_hook(capture_reach))

        for batch, (b, length), positions, last in plan:
            current = set()
            ends = torch.arange(b) * length + last
            try:
                if retry or not callable(full_forward):
                    local.get_logits(batch)
                else:
                    full_forward(batch)
            except _TrimmedCapture:
                # Overwrite any earlier hooks from the interrupted batch.
                # A second mismatch must fail the ordinary alignment checks.
                retry = False
                current.clear()
                full_forward(batch)
            if len(current) != 1 + len(writers) * (2 if connections else 1):
                raise IneligibleFit("Missing SPARROW capture")
            start += b if axis is None else len(positions)
    return saved


def axis_and_target(good, bad):
    g, b = good.float().mean(0), bad.float().mean(0)
    diff = b - g
    gap = diff.norm()
    if not torch.isfinite(gap) or gap <= 1e-10:
        raise IneligibleFit("Indistinguishable SPARROW group means")
    axis = diff / gap
    return axis.reshape(-1, axis.size(-1)), (g * axis).sum(), gap


def request(projections, center, gap, gate):
    shift = center - projections
    if gate > 0:
        shift = shift * (-shift / gap > gate)
    if not torch.isfinite(shift).all():
        raise IneligibleFit("Nonfinite SPARROW projection")
    if not shift.any():
        raise IneligibleFit("No active SPARROW target positions")
    return shift


class InactiveWriter(IneligibleFit):
    """An exact zero contribution leaves the residual available to other writers."""


def ridge(z, y, weights, penalty, factor=None):
    """Solve the smaller weighted system with a common primal trace penalty."""
    n, width = z.shape
    root = weights.double().sqrt()[:, None]
    y = y.double() * root
    if n < width:
        design = z.double() * root
        if factor is None:
            gram = design @ design.T
        rhs = y
    else:
        if factor is None:
            gram = z.new_zeros(width, width, dtype=torch.float64)
        rhs = y.new_zeros(width, y.size(1))
        for start in range(0, n, 2048):
            chunk = slice(start, start + 2048)
            x = z[chunk].double() * root[chunk]
            if factor is None:
                gram.addmm_(x.T, x)
            rhs.addmm_(x.T, y[chunk])
    if factor is None:
        reg = penalty * gram.trace() / width
        if reg == 0 and penalty > 0 and torch.isfinite(y).all():
            raise InactiveWriter("Zero SPARROW writer energy")
        if not torch.isfinite(reg) or reg <= 0:
            raise IneligibleFit("Invalid SPARROW writer energy")
        gram.diagonal().add_(reg)
        factor, info = torch.linalg.cholesky_ex(gram)
        if info:
            raise IneligibleFit("SPARROW factorization failed")
    solution = torch.cholesky_solve(rhs, factor)
    result = design.T @ solution if n < width else solution
    if not result.isfinite().all():
        raise IneligibleFit("SPARROW solve failed")
    return result, factor


def backfit(shift, reference, inputs, p, *, scale=None):
    """Express every stream's residual in the span of the target stream axes."""
    weights = torch.ones(len(reference), dtype=torch.float64)
    weights[reference] = p["reference_weight"]
    factors = {}
    predictions = {}
    residual = None
    # Each pass changes only the RHS. Retain small Cholesky factors within
    # this solve and recompute larger ones as needed.
    systems = {}
    remaining = CACHE_BYTES
    for step in range(p["passes"]):
        for layer, slot in p["writers"]:
            i = writer_key(layer, slot)
            z, raw, reach = inputs(i)
            a = reach.double()
            if residual is None:
                residual = shift.double()[:, None, None] * torch.eye(
                    a.size(1), dtype=torch.double
                )
            if i in predictions:
                residual += a[:, :, None] * predictions.pop(i)[:, None, :]
            power = a.square().sum(1).clamp_min(1e-6)
            y = (residual * a[:, :, None]).sum(1) / power[:, None]
            w = weights * raw.double().square().sum(1).clamp_min(1e-6)
            try:
                factor, chol = ridge(z, y, w, p["ridge"], systems.pop(i, None))
                if step + 1 < p["passes"] and chol.nbytes <= remaining:
                    systems[i] = chol
                    remaining -= chol.nbytes
                del chol
                fraction = scale(i, factor) if scale is not None else 1.0
            except InactiveWriter:
                # This pass contributes nothing. Another writer can change
                # the residual enough for this site to help on the next pass.
                factors.pop(i, None)
                continue
            factors[i] = factor
            predictions[i] = z @ factor.to(z)
            if scale is not None:
                predictions[i] *= fraction
            residual -= a[:, :, None] * predictions[i][:, None, :]
            del z
    if not factors:
        raise IneligibleFit("No active SPARROW writer")
    return factors, residual


def modes(session, p):
    from .joint import alternatives, mode

    yield "primary", nullcontext()
    if p.get("axis_modes"):
        options = dict(alternatives(session.local))
        for label in p["axis_modes"]:
            yield label, mode(session.local, options[label])


def shared_axis(pairs, *, require_alignment=True):
    if len(pairs) == 1:
        return axis_and_target(*pairs[0])
    axes = torch.stack([axis_and_target(g, b)[0] for g, b in pairs])
    direction = axes.mean(0)
    norm = direction.norm()
    if norm <= 1e-6:
        raise IneligibleFit("Opposing SPARROW mode directions")
    axis = direction / norm
    centers = torch.stack([x.float().mean(0).reshape_as(axis) for x, _ in pairs])
    targets = torch.stack([x.float().mean(0).reshape_as(axis) for _, x in pairs])
    # With three modes the majority can reverse the minority direction.
    # A positive pooled gap alone would then steer that mode backwards.
    if require_alignment and ((axes * axis).sum((1, 2)) <= 0).any():
        raise IneligibleFit("No positive SPARROW separation in every mode")
    gap = ((targets - centers).mean(0) * axis).sum()
    if not torch.isfinite(gap) or gap <= 1e-10:
        raise IneligibleFit("No shared SPARROW mode separation")
    return axis, (centers.mean(0) * axis).sum(), gap


def prepare(session, p, cache):
    source = p["source"]
    plans, pairs = [], []
    limit = MAX_ROWS // (1 + len(p.get("axis_modes", ())))
    for label, context in modes(session, p):
        with context:
            plans.append(_plan(session, limit))
    digest, layout = plans[0][2:]
    if len(plans) > 1:
        digest = hashlib.sha256(repr((p["axis_modes"], [x[2] for x in plans])).encode()).hexdigest()
        layout = tuple(x[3] for x in plans)
    feedback = p.get("clip_feedback", False)
    capture_key = digest, layout
    if cache.get("sparrow_capture") != capture_key:
        cache.pop("token_inputs", None)
    elif not feedback or cache.get("fit_strength") == p["strength"]:
        session.sparrow_stats = cache["sparrow"][2]
        return cache["sparrow"]
    reference = torch.cat([x[1] for x in plans])
    for (label, context), (plan, *_) in zip(modes(session, p), plans, strict=True):
        good, bad = session.g[source], session.b[source]
        if any((last != shape[1] - 1).any() for _, shape, _, last in plan):
            with context:
                ends = _capture(session, plan, source, [])["ends"].view(-1, *good.shape[1:])
            good, bad = ends[: len(good)], ends[len(good) :]
        elif label != "primary":
            good, bad = (x.unsqueeze(0) for x in session.modes[label][source])
        pairs.append((good, bad))
    # Historical recipes used only the pooled separation check.
    axis, center, gap = shared_axis(pairs, require_alignment=p.get("aligned_modes", False))

    def collect(group):
        parts = []
        for (_, context), (plan, *_) in zip(modes(session, p), plans, strict=True):
            with context:
                parts.append(_capture(session, plan, source, group, axis))
        if len(parts) == 1:
            return parts[0]
        return {k: torch.cat([part[k] for part in parts]) for k in parts[0]}

    groups, size = [[]], 0
    for layer, slot in p["writers"]:
        i = writer_key(layer, slot)
        cost = 4 * len(reference) * session.x[_site(i)].size(-1)
        if size and size + cost > CACHE_BYTES:
            groups.append([])
            size = 0
        groups[-1].append(i)
        size += cost
    data = cache.get("token_inputs")
    if data is None:
        data = collect(groups[0])
        if feedback and len(groups) == 1 and sum(v.nbytes for v in data.values()) <= CACHE_BYTES:
            cache["token_inputs"] = data
    shift = request(data["projection"], center, gap, p["gate"])

    def inputs(i):
        if i not in data:
            data.clear()
            group = next(group for group in groups if i in group)
            data.update(collect(group))
            data.pop("projection")
        if not session.injection:
            reach = torch.ones(len(reference), 1)
            return data[i], reach, reach
        raw = data["reach", i]
        reach = raw
        if session.retention is not None:
            reach = raw * session.retention[_site(i)[0] + 1 : source + 1].prod(0)
        return data[i], raw, reach

    caps = {}
    clipped = set()

    def scale(key, factor):
        # The solve is in unit-strength coordinates. Subtract only the
        # fraction of this prediction that the writer can actually carry.
        if key not in caps:
            weight = _writer(session, key).weight
            caps[key] = DEFAULT_UPDATE_LIMIT * weight.float().norm()
        amount = _amount(axis, factor.T.float(), caps[key], p["strength"])
        if amount < p["strength"]:
            clipped.add(key)
        return amount / p["strength"]

    factors, residual = backfit(shift, reference, inputs, p, scale=scale if feedback else None)
    # Avoid materializing the full token × stream × hidden residual.
    small = residual.flatten(0, 1)
    energy = ((small.T @ small) * (axis.double() @ axis.double().T)).sum()
    stats = {
        "positions": len(shift),
        "active": int(shift.count_nonzero()),
        "residual_ratio": float(energy.clamp_min(0).sqrt() / shift.norm()),
        "capture_digest": digest,
    }
    if feedback:
        stats["feedback_clipped"] = len(clipped)
        cache["fit_strength"] = p["strength"]
    linear = [i for i, j in p["writers"] if not j and _linear_attention(session, i)]
    if linear:
        stats["linear_attention_writers"] = linear
    normalized = [i for i, j in p["writers"] if not j and _normalized(session, i)]
    if normalized:
        stats["normalized_writers"] = normalized
    if not math.isfinite(stats["residual_ratio"]):
        raise IneligibleFit("Nonfinite SPARROW residual")
    session.sparrow_stats = stats
    cache["sparrow_capture"] = digest, layout
    cache["sparrow"] = axis, factors, stats
    return cache["sparrow"]


def _amount(axis, coeff, cap, strength):
    if len(axis) == 1:
        norm = ((axis @ axis.T) * (coeff @ coeff.T)).sum().clamp_min(0).sqrt()
    else:
        # Opposing streams can cancel in the Gram sum. In that case
        # measure the product directly in bounded blocks, including exact zero.
        a, c = axis.double(), coeff.double()
        terms = (a @ a.T) * (c @ c.T)
        energy = terms.sum()
        if energy <= 1e-7 * terms.abs().sum():
            energy = sum((block @ c).square().sum() for block in a.T.split(128))
        norm = energy.sqrt()
    if norm == 0:
        raise InactiveWriter("Unreachable SPARROW target")
    if not torch.isfinite(norm):
        raise IneligibleFit("Unreachable SPARROW target")
    return min(strength, float(cap / norm.to(cap.device)))


def projection(prepared, i, weight, strength):
    axis, factors, _ = prepared
    if i not in factors:
        raise InactiveWriter("No SPARROW contribution on final pass")
    coeff = factors[i].T.float()
    amount = _amount(axis, coeff, DEFAULT_UPDATE_LIMIT * weight.float().norm(), strength)
    return (
        axis.T.to(weight.device),
        (coeff * amount).to(weight.device),
        {
            "rank": len(axis),
            "requested": strength,
            "applied": amount,
            "clipped": amount < strength,
        },
    )
