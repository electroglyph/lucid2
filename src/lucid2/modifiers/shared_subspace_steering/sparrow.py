# SPDX-License-Identifier: Apache-2.0
"""Token-level weighted backfitting, following SPARROW stage 1 (e3fcaf8)."""

import hashlib
import math
from contextlib import ExitStack, nullcontext
from contextvars import ContextVar
from itertools import zip_longest
from time import perf_counter

import torch

from . import DEFAULT_UPDATE_LIMIT, MAX_UPDATE_LIMIT
from .geometry import residual_contrasts
from .layout import WRITER_PATHS
from .projection import IneligibleFit
from .properties import attention_streams, connection, feed_forward, writer_input

MAX_ROWS = 40_000
CACHE_BYTES = 1 << 30
# Diagnostics are scoped to the trial, including failed proposals and KL retries.
trial_timing = ContextVar("sparrow_trial_timing", default=None)


def _hit(field):
    timing = trial_timing.get()
    if timing is not None:
        timing[field] = timing.get(field, 0) + 1


def _capture_cached(session, key, group, axis, collect):
    """Reuse the last verified decoder capture for equal or smaller writer sets."""
    stock = getattr(session, "_capture_stock", None)
    if not stock or None in stock.values():
        return collect()
    previous = getattr(session, "_token_group", None)
    if previous is not None:
        old_key, writers, old_axis, data = previous
        if key == old_key and writers.issuperset(group) and torch.equal(old_axis, axis):
            _hit("capture_hits")
            return data.copy()
    session._token_group = None
    data = collect()
    if sum(v.nbytes for v in data.values()) <= CACHE_BYTES:
        session._token_group = key, frozenset(group), axis.clone(), data.copy()
    return data


def _timed(field, fn, *args, **kwargs):
    timing = trial_timing.get()
    if timing is None:
        return fn(*args, **kwargs)
    before = timing.get("capture_seconds", 0.)
    start = perf_counter()
    try:
        return fn(*args, **kwargs)
    finally:
        elapsed = perf_counter() - start
        if field == "fit_seconds":
            # Backfitting can load additional groups lazily.
            elapsed -= timing.get("capture_seconds", 0.) - before
        timing[field] = timing.get(field, 0.) + elapsed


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
    if site not in measured or site not in session.x:
        return False
    if site in getattr(session, "sparrow_paths", {}):
        return True
    if site in session.visits:
        return False
    spec = session.specs.get(i, {}).get(j, {})
    if spec.get("kind") == "norm":
        return spec.get("pointwise") and math.isfinite(spec.get("probed_ratio", math.nan))
    return spec.get("kind") != "depthwise_conv"


def sites(session, measured=None):
    """Measured attention outputs with aligned token captures."""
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
        from .routing import probe_options

        measured = {}
        for text in (session.good[0], session.bad[0]):
            try:
                measured.update(
                    active_paths(session.local, writers, [Prompt(session.system, text)], **probe_options(session))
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
        ff = feed_forward(layers[i], group[0])
        for j in range(1, len(group)):
            if (i, j) in getattr(session, "unverified_gates", ()):
                continue
            if (i, j) in getattr(session, "sparrow_gates", {}):
                if session.injection and (i, j) not in session.gate_connections:
                    continue
            else:
                if session.injection and connection(layers[i], "mlp", i) is None:
                    continue
                if ff is None or (j == 1 and ff.gate is not None) or group[j] not in (ff.output, ff.routed):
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


def _mixed_window(session, source, span):
    attention = window(getattr(session, "sparrow_sites", ()), source, span)
    ff = _ff_window(session, source, span)
    if not attention or not ff:
        return []
    return sorted(attention + ff, key=lambda w: (-w[0], w[1]))


def _temporal(session, source, writers):
    paths = getattr(session, "sparrow_paths", {})
    return bool(paths) and (
        any(tuple(site) in paths for site in writers)
        or (source, 0) in session.visits
    )


def _temporal_supported(session, writers):
    gates = getattr(session, "sparrow_gates", {})
    if getattr(session, "codec", None) is not None and not all(
        (i, j) in session.temporal_sites for i, j in writers
    ):
        return False
    return all((i, j) not in gates and session.specs.get(i, {}).get(j, {}).get("kind") != "norm"
               for i, j in writers)


def _probe_streams(session, source, writers):
    return (getattr(session, "sparrow_protocol", 5) >= 7
            and bool(session.injection) and any(i < source for i, _ in writers))


def _subset(session, source, span, group):
    recurrent = getattr(session, "sparrow_recurrent", set())
    if (getattr(session, "sparrow_protocol", 5) < 8 or group not in ("recurrent", "other")
            or not 0 < len(recurrent) < len(session.sparrow_sites)):
        return []
    return [[i, j] for i, j in window(session.sparrow_sites, source, span)
            if (i in recurrent) == (group == "recurrent")]


def _answer_prefix(session):
    tokenizer = getattr(getattr(session, "local", None), "tokenizer", None)
    return bool(getattr(tokenizer, "_lucid2_answer_prefix", "")) and not hasattr(session, "sparrow_matrices")


def bind_boundary(session):
    """Bind the existing final-position captures to their stock decoder and layout."""
    if (not _answer_prefix(session) or session.injection or session.visits
            or not callable(getattr(session.local, "batch", None))):
        return
    from .projection import tensor_stamp

    try:
        plan, _, digest, layout = _plan(session, answer_boundary=True)
    except IneligibleFit:
        return
    if any((last != shape[1] - 1).any() for _, shape, _, last in plan):
        return
    model = session.local.model
    stamps = {id(t): tensor_stamp(t) for t in (*model.parameters(), *model.buffers())}
    session._capture_stock = stamps
    session._boundary_key = digest, layout


def locations(session):
    """Offer a one-pass answer-position solve alongside ordinary token fitting."""
    boundary_enabled = _answer_prefix(session)
    for proposal in _windows(session):
        if boundary_enabled and not proposal.get("temporal"):
            boundary = dict(proposal, answer_boundary=True, passes=1)
            boundary.pop("clip_feedback", None)
            # Alternate reasoning templates clear the configured answer prefix.
            boundary.pop("axis_modes", None)
            boundary.pop("aligned_modes", None)
            if not session.injection and len(proposal["writers"]) > 1:
                boundary.update(window_limit=MAX_UPDATE_LIMIT, column_fraction=.075,
                                reference_weight=64., slide=1., ridge=1.)
            yield boundary
        yield proposal


def _windows(session):
    """Interleave homogeneous subsets with the existing windows at the same budget."""
    recurrent = getattr(session, "sparrow_recurrent", set())
    if (getattr(session, "sparrow_protocol", 5) < 8
            or not 0 < len(recurrent) < len(session.sparrow_sites)):
        yield from _locations(session)
        return
    ordinary = list(_locations(session))

    def identity(p):
        return p["source"], tuple(map(tuple, p["writers"]))

    seen = {identity(p) for p in ordinary}
    groups = {"other": [], "recurrent": []}
    for p in ordinary:
        if "branches" in p or p.get("temporal"):
            continue
        for name, options in groups.items():
            writers = _subset(session, p["source"], p["span"], name)
            if len(writers) < 2:
                continue
            candidate = dict(p, writers=writers, attention_group=name)
            key = identity(candidate)
            if key not in seen:
                options.append(candidate)
                seen.add(key)
    # Keep the original attention, feed-forward and mixed sequence intact.
    cursor = iter(ordinary)
    for row in zip_longest(cursor, cursor, cursor, *groups.values()):
        yield from (p for p in row if p is not None)


def _locations(session):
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
            windows = [
                window(getattr(session, "sparrow_sites", ()), t, span), _ff_window(session, t, span)
            ]
            if getattr(session, "sparrow_protocol", 5) >= 5:
                windows.append(_mixed_window(session, t, span))
            for branch, writers in zip(("attention", "feed_forward", "mixed"), windows):
                key = t, tuple(map(tuple, writers))
                if not writers or key in seen:
                    continue
                seen.add(key)
                temporal = _temporal(session, t, writers)
                if temporal and not _temporal_supported(session, writers):
                    continue
                feedback = len(writers) > 1 and not hasattr(session, "sparrow_matrices")
                yield {
                    "fit": "sparrow",
                    **({"stream_probe": True} if _probe_streams(session, t, writers) else {}),
                    **({"temporal": 1} if temporal else {}),
                    **({"branches": branch} if branch != "attention" else {}),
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


def can_replay_norm(session, p):
    return bool(p.get("clip_feedback") and not p.get("temporal") and any(
        tuple(site) in getattr(session, "sparrow_norms", {}) for site in p["writers"]
    ))


def subset_options(session, p):
    """Drop dependencies that no longer exist after a writer omission."""
    if p.get("post_norm") and not can_replay_norm(session, p):
        del p["post_norm"]
    if p.get("stream_probe") and not _probe_streams(session, p["source"], p["writers"]):
        del p["stream_probe"]
    if p.get("temporal") and not _temporal(session, p["source"], p["writers"]):
        del p["temporal"]


def _valid_window(session, p):
    if "subset" in p:
        full = p.copy()
        writers = full["writers"] = full.pop("subset")
        if not isinstance(writers, list) or not _valid_window(session, full):
            return False
        # Backfit order is part of the edit. Reject repeats and permutations.
        retained = p["writers"]
        return len(retained) < len(writers) and retained == [w for w in writers if w in retained]
    if "attention_group" in p:
        return ("branches" not in p and len(p["writers"]) >= 2 and
                p["writers"] == _subset(session, p["source"], p["span"], p["attention_group"]))
    if p.get("branches") == "mixed":
        return p["writers"] == _mixed_window(session, p["source"], p["span"])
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
    from . import routing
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
    allowed.update(("benign_null", "slide", "subset"))
    if hasattr(session, "sparrow_matrices"):
        allowed.update(("projection", "_encoded_projections"))
    else:
        allowed.update(("answer_boundary", "window_limit", "column_fraction", "layer_axes"))
        allowed.update(("temporal", "stream_probe", "attention_group", "protect_router"))
        allowed.update(("branches", "clip_feedback", "post_norm", "gain_aware", "rendering", "turn_weight"))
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
        or ("layer_axes" in p and (p["layer_axes"] is not True or "window_limit" not in p))
        or (("window_limit" in p or "column_fraction" in p) and (
            not p.get("answer_boundary") or session.injection
            or p.get("clip_feedback") or p.get("gain_aware") or p.get("protect_router")
            or p["passes"] != 1 or not 0 < p.get("window_limit", 0) <= MAX_UPDATE_LIMIT
            or not 0 < p.get("column_fraction", 0) <= 1
        ))
        or ("answer_boundary" in p and (
            p["answer_boundary"] is not True or not _answer_prefix(session)
            or p.get("temporal") or p.get("rendering") or p.get("axis_modes")
        ))
        or not 0 <= p.get("benign_null", 0) < 1
        or ("slide" in p and (not math.isfinite(p["slide"]) or not p["slide"]))
        or ("gain_aware" in p and p["gain_aware"] is not True)
        or ("rendering" in p and p["rendering"] not in ("think", "multiturn"))
        or ("turn_weight" in p and (p.get("rendering") != "multiturn" or not 0 < p["turn_weight"] < math.inf))
        or type(p["source"]) is not int
        or p["source"] not in session.g
        or type(p["span"]) is not int
        or not 1 <= p["span"] <= 12
        or not p["writers"]
        or ("clip_feedback" in p and (p["clip_feedback"] is not True or len(p["writers"]) < 2))
        or not _valid_window(session, p)
        or ("post_norm" in p and (p["post_norm"] is not True or not can_replay_norm(session, p)))
        or ("protect_router" in p and (p["protect_router"] is not True or not routing.eligible(session, p)))
        or ("stream_probe" in p and (p["stream_probe"] is not True
                                     or not _probe_streams(session, p["source"], p["writers"])))
        or p.get("temporal") != (1 if _temporal(session, p["source"], p["writers"]) else None)
        or ("temporal" in p and (type(p["temporal"]) is not int or "gain_aware" in p
                                 or not _temporal_supported(session, p["writers"])))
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


def _plan(session, limit=None, *, answer_boundary=False):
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
        # Physical captures also depend on position IDs and other decoder inputs.
        for name, value in sorted(inputs.items()):
            if value is None:
                continue
            if not torch.is_tensor(value):
                raise IneligibleFit("Unsupported SPARROW decoder input")
            layout.update(repr((name, tuple(value.shape), value.dtype)).encode())
            layout.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        sizes = mask.sum(1)
        if not sizes.all():
            raise IneligibleFit("Empty SPARROW calibration row")
        lengths.extend(sizes.tolist())
        digest.update(ids[mask].contiguous().numpy().tobytes())
        batches.append((batch, mask))

    total = sum(lengths)
    keep = torch.ones(total, dtype=torch.bool)
    if answer_boundary:
        if len(lengths) > limit:
            raise IneligibleFit("SPARROW answer positions exceed the capture budget")
        # Logical positions exclude padding. Convert back to physical indices
        # through the same mask as ordinary token capture below.
        keep.zero_()
        keep[torch.tensor(lengths).cumsum(0) - 1] = True
        digest.update(b"answer_boundary")
    elif total > limit:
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


def _capture(session, plan, source, writers, axis=None, *, norms=None, states=False, paths=None, final_visit=False, boundary_layers=()):
    """Gather only selected positions. Hooks never retain full model outputs."""
    local = session.local
    layers = local.get_layers()
    connections = attention_streams(local, session.writers)
    if connections:
        connections = connections.copy()
        for key in writers:
            i, j = _site(key)
            if j:
                spec = getattr(session, "gate_connections", {}).get((i, j))
                if spec is None:
                    spec = connection(layers[i], "mlp", i)
                if spec is None:
                    raise IneligibleFit("Missing feed-forward stream connection")
                connections[key] = spec
    gates = {key: session.sparrow_gates[_site(key)] for key in writers
             if _site(key) in getattr(session, "sparrow_gates", {})}
    saved = {}
    count = sum(len(positions) for _, _, positions, _ in plan)
    start = 0
    streams = session.g[source].size(1) if connections else 1
    width = session.g[source].size(-1)

    full_forward = getattr(local, "forward_all_tokens", None)
    final_visit = final_visit or paths is not None
    retry = callable(full_forward) and not final_visit
    order = [i for i, *_ in session.trace] if final_visit else []
    target_count = 1
    if final_visit:
        from .temporal import history_indices, visits
        target_count = order.count(source) if order else visits(session, (source, 0))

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
            (key in current and not (paths and key in paths))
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
        if paths and key in paths:
            _, h, gain = paths[key]
            visit = counts.get(key, 0)
            if visit >= len(gain):
                raise IneligibleFit("Extra SPARROW writer visit")
            index, valid = history_indices(positions, mask, len(h))
            if key not in saved:
                saved[key] = torch.zeros(count, len(h), features)
            dest = saved[key][start:start + len(positions)]
            for lag in range(len(h)):
                rows = flat.index_select(0, index[:, lag].to(flat.device)).float().cpu()
                rows[~valid[:, lag]] = 0
                dest[:, lag].add_(rows, alpha=float(gain[visit]))
            counts[key] = visit + 1
            current.add(key)
            return
        index = ends if key == "ends" else positions
        data = flat.index_select(0, index.to(flat.device)).float()
        if key == "projection" and not states:
            data = data @ axis.flatten().to(data)
        current.add(key)
        if key not in saved:
            total = len(session.good) + len(session.bad) if key == "ends" else count
            saved[key] = torch.empty(
                (total, *data.shape[1:]), dtype=data.dtype, device="cpu"
            )
        saved[key][start : start + len(index)].copy_(data)

    with ExitStack() as stack:

        for layer in sorted(set(order)):
            stack.enter_context(layers[layer].register_forward_hook(
                lambda _, args, out, i=layer: observed.append(i)
            ))

        def target(_, args, out):
            if final_visit:
                counts["target"] = counts.get("target", 0) + 1
                if counts["target"] != target_count:
                    return
            record(
                "ends" if axis is None and not states else "projection",
                out[0] if isinstance(out, tuple) else out,
                streams * width,
            )

        stack.enter_context(layers[source].register_forward_hook(target))
        for layer in boundary_layers:
            def boundary_output(_, args, out, layer=layer):
                record(("residual", layer), out[0] if isinstance(out, tuple) else out, width)

            stack.enter_context(layers[layer].register_forward_hook(boundary_output))
        for i in writers:
            writer = _writer(session, i)

            def capture_input(module, args, kwargs, i=i):
                record(i, writer_input(args, kwargs), session.x[_site(i)].size(-1))

            stack.enter_context(writer.register_forward_pre_hook(capture_input, with_kwargs=True))
            if i in gates:
                def gate_hook(module, args, out, i=i):
                    if not torch.is_tensor(out) or out.shape[-1:] != (1,) or not out.isfinite().all():
                        raise IneligibleFit("Invalid shared expert gate")
                    record(("gate", i), out.sigmoid(), 1)
                stack.enter_context(gates[i].register_forward_hook(gate_hook))
            if norms and i in norms:
                def rms(module, args, out, i=i):
                    if not torch.is_tensor(out) or out.size(-1) != width:
                        raise IneligibleFit("Unsupported normalization input")
                    value = (out.float().square().mean(-1, keepdim=True) + norms[i]).rsqrt()
                    record(("rms", i), value, 1)
                stack.enter_context(writer.register_forward_hook(rms))
            if i in connections:
                module, slot = connections[i]

                def capture_reach(_, args, out, i=i, slot=slot):
                    if not isinstance(out, (tuple, list)) or len(out) <= slot or not torch.is_tensor(out[slot]):
                        raise IneligibleFit("Unsupported SPARROW stream connection")
                    record(("reach", i), out[slot], streams)

                stack.enter_context(module.register_forward_hook(capture_reach))

        for batch, (b, length), positions, last in plan:
            current = set()
            counts = {}
            observed = []
            if paths:
                tokens = batch if isinstance(batch, dict) else local.batch(batch)
                mask = tokens["attention_mask"].cpu()
                if mask.shape != (b, length) or not mask.flatten()[positions].all():
                    raise IneligibleFit("Changed SPARROW token layout")
            ends = torch.arange(b) * length + last
            try:
                if isinstance(batch, dict):
                    from .targets import last_logit_options
                    inputs = {k: v.to(local.model.device) for k, v in batch.items()}
                    if hasattr(local, "capture_tokens"):
                        local.capture_tokens(inputs)
                    else:
                        options = last_logit_options(local.model) if retry else {}
                        local.model(**inputs, use_cache=False, **options)
                elif retry or not callable(full_forward):
                    local.get_logits(batch)
                else:
                    full_forward(batch)
            except _TrimmedCapture:
                # Overwrite any earlier hooks from the interrupted batch.
                # A second mismatch must fail the ordinary alignment checks.
                retry = False
                current.clear()
                if isinstance(batch, dict):
                    if hasattr(local, "capture_tokens"):
                        raise IneligibleFit("Native capture trimmed intermediate states")
                    local.model(**inputs, use_cache=False)
                else:
                    full_forward(batch)
            if observed != order:
                raise IneligibleFit("Changed SPARROW decoder visit order")
            if final_visit and (counts.get("target") != target_count or any(
                counts.get(key) != len(paths[key][2]) for key in writers
            )):
                raise IneligibleFit("Inconsistent SPARROW visit count")
            expected = 1 + len(boundary_layers) + len(gates) + len(writers) * (2 if connections else 1)
            if len(current) != expected + sum(i in (norms or {}) for i in writers):
                raise IneligibleFit("Missing SPARROW capture")
            start += b if axis is None and not states else len(positions)
    for key in gates:
        weight = saved.pop(("gate", key))
        if weight.shape[0] != count:
            raise IneligibleFit("Misaligned shared expert gate")
        saved[key].mul_(weight)
    return saved


def axis_and_target(good, bad):
    g, b = good.float().mean(0), bad.float().mean(0)
    diff = b - g
    gap = diff.norm()
    if not torch.isfinite(gap) or gap <= 1e-10:
        raise IneligibleFit("Indistinguishable SPARROW group means")
    axis = diff / gap
    return axis.reshape(-1, axis.size(-1)), (g * axis).sum(), gap


def request(projections, center, gap, gate, slide=None):
    if not torch.isfinite(projections).all():
        raise IneligibleFit("Nonfinite SPARROW projection")
    shift = center - projections
    active = -shift / gap > gate if gate > 0 else None
    if slide is not None:
        shift = torch.full_like(shift, -slide * gap)
    if active is not None:
        shift = shift * active
    if not torch.isfinite(shift).all():
        raise IneligibleFit("Nonfinite SPARROW projection")
    if not shift.any():
        raise IneligibleFit("No active SPARROW target positions")
    return shift


class InactiveWriter(IneligibleFit):
    """An exact zero contribution leaves the residual available to other writers."""


def remove_reference(z, reference, share):
    """Remove the smallest principal subspace covering the requested input energy."""
    x = z[reference].double()
    dual = x.size(0) < x.size(1)
    try:
        energy, vectors = torch.linalg.eigh(x @ x.T if dual else x.T @ x)
    except torch.linalg.LinAlgError as exc:
        raise IneligibleFit("SPARROW reference decomposition failed") from exc
    energy = energy.flip(0).clamp_min(0)
    total = energy.sum()
    if not torch.isfinite(total) or total <= 0:
        raise InactiveWriter("No reference energy")
    rank = int(torch.searchsorted(energy.cumsum(0), share * total)) + 1
    u = vectors[:, -rank:]
    if dual:
        u = (x.T @ u) / energy[:rank].flip(0).sqrt()
    design = z.double()
    result = torch.addmm(design, design @ u, u.T, alpha=-1)
    if result.norm() <= design.norm() * 1e-10:
        raise InactiveWriter("Reference protection removed all writer energy")
    return result.to(z)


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


def backfit(
    shift, reference, inputs, p, *, scale=None, deployed=None, turns=None,
    contributions=None, directions=None, reusable=None,
):
    """Express every stream's residual in the span of the target stream axes."""
    weights = torch.ones(len(reference), dtype=torch.float64)
    weights[reference] = p["reference_weight"]
    if turns is not None:
        weights[turns & reference] *= p.get("turn_weight", 1.)
    factors = {}
    predictions = {}
    residual = None
    # Each pass changes only the RHS. Retain small Cholesky factors within
    # this solve and recompute larger ones as needed.
    systems = {} if reusable is None else reusable
    remaining = CACHE_BYTES - sum(t.nbytes for t in systems.values())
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
                previous_reach, previous = predictions.pop(i)
                residual += previous_reach[:, :, None] * previous[:, None, :]
            if directions is None:
                power = a.square().sum(1).clamp_min(1e-6)
                y = (residual * a[:, :, None]).sum(1) / power[:, None]
            else:
                # Single-stream, one-pass fit. Project the remaining vector
                # onto this writer's direction using only small inner products.
                source, axes = directions
                local = axes[i].double().flatten()
                y = shift.double()[:, None] * (source.double().flatten() @ local)
                for key, (_, prediction) in contributions.items():
                    y -= prediction.double() * (axes[key].double().flatten() @ local)
            w = weights * raw.double().square().sum(1).clamp_min(1e-6)
            original = z if deployed is not None else None
            try:
                if p.get("benign_null"):
                    z = remove_reference(z, reference, p["benign_null"])
                cached = systems.get(i)
                if cached is not None:
                    _hit("factor_hits")
                factor, chol = ridge(z, y, w, p["ridge"], cached)
                if cached is None and (reusable is not None or step + 1 < p["passes"]) and chol.nbytes <= remaining:
                    systems[i] = chol
                    remaining -= chol.nbytes
                del chol
                if deployed is not None:
                    a, coeff = deployed(i, factor, original, a)
                else:
                    fraction = scale(i, factor) if scale is not None else 1.0
            except InactiveWriter:
                # This pass contributes nothing. Another writer can change
                # the residual enough for this site to help on the next pass.
                factors.pop(i, None)
                continue
            factors[i] = factor
            if deployed is None:
                coeff = z @ factor.to(z)
                if scale is not None:
                    coeff *= fraction
            if contributions is not None and step + 1 == p["passes"]:
                contributions[i] = a, coeff
            if step + 1 < p["passes"]:
                predictions[i] = a, coeff
            residual -= a[:, :, None] * coeff[:, None, :]
            del z, original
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


def _layer_gain(layers, start, source, gain=1.):
    for layer in layers[start:source + 1]:
        scalar = getattr(layer, "layer_scalar", None)
        if scalar is not None:
            if not isinstance(scalar, (int, float, torch.Tensor)) or torch.as_tensor(scalar).numel() != 1:
                raise IneligibleFit("Unsupported residual gain")
            gain *= float(scalar)
    return gain


def gains(session, p):
    """First-order diagonal gain of a measured RMS consumer and scalar residual chain."""
    if session.injection or hasattr(session, "sparrow_matrices"):
        return {}, {}
    layers = session.local.get_layers()
    scales, norms = {}, {}
    for i, j in p["writers"]:
        key = writer_key(i, j)
        spec = session.specs.get(i, {}).get(j, {})
        if spec.get("kind") == "norm" and "rms_scale" not in spec:
            continue
        scale = torch.tensor(spec.get("rms_scale", 1.), dtype=torch.float32)
        scale = _layer_gain(layers, i, p["source"], scale)
        if not scale.isfinite().all() or (scale.abs() < 1e-6).any():
            raise IneligibleFit("Singular SPARROW output gain")
        if "rms_scale" in spec:
            norms[key] = spec["rms_eps"]
        if key in norms or (scale != 1).any():
            scales[key] = scale
    return scales, norms


def _norm_response(writer, post, inputs, stock, axis, gain, *, direction=None, spec=None, edited=None):
    """Projected RMS derivative for the solve, or finite deployed response for feedback."""
    # Inputs were captured after activation quantization. Replay the linear
    # operation directly so the activation hooks do not round them again.
    a = axis.flatten().to(stock.device)
    if edited is None:
        d = direction.flatten().to(a)
        scale = a.new_tensor(spec["rms_scale"])
        diagonal = (a * scale) @ d
    step = max(1, (4 << 20) // max(stock.shape))
    results = []
    for block in inputs.split(step):
        x = block.to(stock)
        y = torch.nn.functional.linear(x, stock, writer.bias)
        base = post(y).float()
        if edited is None:
            # For N(y)=D y/r, a' J_N(y) d = a' D d/r - (a' N(y)) (y' d)/(n r²).
            y = y.float()
            inv = (y.square().mean(-1) + spec["rms_eps"]).rsqrt()
            value = diagonal * inv - (base @ a) * (y @ d) * inv.square() / y.size(-1)
        else:
            changed = torch.nn.functional.linear(x, edited, writer.bias)
            value = (post(changed).float() - base) @ a
        results.append(value.cpu())
    result = torch.cat(results)[:, None] * gain
    if not result.isfinite().all():
        raise IneligibleFit("Nonfinite normalized SPARROW response")
    return result


def plain_linear(writer):
    return (type(writer) is torch.nn.Linear
            and not any(hasattr(writer, k) for k in ("s3_project", "s3_grid", "s3_deploy")))


def boundary_measurement(session, p, cache, axis):
    """Measure a shared-axis edit on fixed inputs without changing the solve."""
    norms = getattr(session, "boundary_norms", {})
    if ("window_limit" not in p or p.get("layer_axes") or "token_inputs" not in cache
            or not all(tuple(site) in norms for site in p["writers"])):
        return None
    inputs = cache["token_inputs"]
    request = cache["boundary_request"].double() * p["strength"]
    residual = request.clone()
    layers = session.local.get_layers()
    try:
        gains = {i: _layer_gain(layers, i, p["source"]) for i, _ in p["writers"]}
    except IneligibleFit:
        return None

    def measure(i, j, stock, updated):
        nonlocal residual
        if residual is None:
            return
        # Use the actual rounded weights before the writer is overwritten.
        # The unselected columns still affect the RMS denominator.
        try:
            change = _norm_response(
                session.writers[i][j], norms[i, j], inputs[writer_key(i, j)],
                stock, axis, gains[i], edited=updated,
            )
        except IneligibleFit:
            # A partial diagnostic must neither reject an edit nor enter the journal.
            residual = None
            session.sparrow_stats.pop("normalized_residual_ratio", None)
            return
        residual.sub_(change.flatten().double())
        session.sparrow_stats["normalized_residual_ratio"] = float(residual.norm() / request.norm())

    return measure


def prepare(session, p, cache):
    from .sparrow_inputs import calibration_plan, capture_group, draw_key

    source = p["source"]
    plans, pairs = [], []
    rendering = p.get("rendering")
    labels = p.get("axis_modes", ())
    if rendering == "think" and not labels:
        raise IneligibleFit("No reasoning calibration mode")
    if rendering and not callable(getattr(session.local, "draw", None)):
        raise IneligibleFit("No generation backend for SPARROW calibration")
    extra = len(labels) if rendering == "think" else int(bool(rendering))
    temporal_fit = p.get("temporal")
    limit = MAX_ROWS
    if temporal_fit:
        from . import temporal
        limit = temporal.capacity(session, p, limit, CACHE_BYTES)
    limit //= 1 + len(labels) + extra
    if not limit:
        raise IneligibleFit("SPARROW capture exceeds the memory budget")
    for label, context in modes(session, p):
        with context:
            plans.append(_plan(session, limit, answer_boundary=p.get("answer_boundary", False)))
    standard = len(plans)
    if rendering:
        # The session invalidates this cache on any decoder weight change.
        # Strength retries can reuse stock draws with the same prompt layout.
        prompt_key = draw_key(session.local, rendering, limit), tuple(part[2:] for part in plans)
        if cache.get("generated_key") != prompt_key:
            generated = []
            for label, context in modes(session, p):
                if (label == "primary") == (rendering == "multiturn"):
                    with context:
                        generated.append(calibration_plan(session, rendering, limit))
            cache.update(generated_key=prompt_key, generated=generated)
        plans.extend(cache["generated"])
    digest, layout = plans[0][2:]
    if len(plans) > 1:
        digest = hashlib.sha256(repr((labels, [x[2] for x in plans])).encode()).hexdigest()
        layout = tuple(x[3] for x in plans)
    limited = "window_limit" in p
    feedback = temporal_fit or p.get("clip_feedback", False) or limited
    capture_key = digest, layout
    refresh_boundary = p.get("answer_boundary") and capture_key != getattr(
        session, "_boundary_key", None
    )
    if cache.get("sparrow_capture") != capture_key:
        cache.pop("sparrow_capture", None)
        cache.pop("systems", None)
        cache.pop("token_inputs", None)
        cache.pop("temporal_paths", None)
        cache.pop("stream_maps", None)
    elif not feedback or cache.get("fit_strength") == p["strength"]:
        session.sparrow_stats = cache["sparrow"][2]
        return cache["sparrow"]
    reference = torch.cat([x[1] for x in plans])
    for (label, context), (plan, *_) in zip(modes(session, p), plans[:standard], strict=True):
        good, bad = session.g[source], session.b[source]
        if refresh_boundary or any((last != shape[1] - 1).any() for _, shape, _, last in plan):
            with context:
                ends = _capture(session, plan, source, [], final_visit=bool(temporal_fit))["ends"].view(-1, *good.shape[1:])
            good, bad = ends[: len(good)], ends[len(good) :]
        elif label != "primary":
            good, bad = (x.unsqueeze(0) for x in session.modes[label][source])
        pairs.append((good, bad))
    # Historical recipes used only the pooled separation check.
    axis, center, gap = shared_axis(pairs, require_alignment=p.get("aligned_modes", False))

    paths = None
    if temporal_fit:
        if "temporal_paths" not in cache:
            cache["temporal_paths"] = temporal.paths(session, p, plans[0][0], axis)
        paths = cache["temporal_paths"]
        digest = temporal.fingerprint(digest, paths)
    maps = {}
    if p.get("stream_probe"):
        from . import transfer, temporal
        if "stream_maps" not in cache:
            cache["stream_maps"] = transfer.stream_maps(session, p, plans[0][0], axis)
        maps = cache["stream_maps"]
        digest = temporal.fingerprint(digest, {k: (v,) for k, v in maps.items()})
    scales, norms = gains(session, p) if p.get("gain_aware") else ({}, {})
    if p.get("gain_aware") and not scales:
        raise IneligibleFit("No measured SPARROW output gain")
    axes = {i: axis / scale for i, scale in scales.items()}
    if p.get("protect_router"):
        from . import routing, temporal
        axes = {i: routing.protect(axis, routing.live_weight(session, i))
                for i in routing.eligible(session, p)}
        digest = temporal.fingerprint(digest, {i: (v,) for i, v in axes.items()})
    turns = None
    if rendering == "multiturn":
        turns = torch.zeros_like(reference)
        turns[-len(plans[-1][1]):] = True

    # The calibration inventory is valid only for the same decoder and
    # token layout. Refresh local contrasts together with writer inputs.
    capture_layers = limited and refresh_boundary

    def collect(group):
        return _timed("capture_seconds", load_group, group)

    def load_group(group):
        key = (capture_key, source, norms, digest) if paths else (capture_key, source, norms)
        gated = tuple(i for i in group if _site(i) in getattr(session, "sparrow_gates", {}))
        if p.get("answer_boundary") and not refresh_boundary and not gated and not norms:
            states = torch.cat((session.g[source], session.b[source]))
            return {
                "projection": states @ axis.flatten(),
                **{i: session.x[_site(i)].float() for i in group},
            }
        if capture_layers:
            key = key, "boundary_layers"
        if gated:
            key = key, "sigmoid", gated
        def collect_group():
            return capture_group(session, key, group, axis, lambda: capture(group))

        if paths:
            return collect_group()
        return _capture_cached(session, key, group, axis, collect_group)

    def capture(group):
        parts = []
        contexts = [ctx for _, ctx in modes(session, p)] + [nullcontext() for _ in range(extra)]
        for context, (plan, *_) in zip(contexts, plans, strict=True):
            with context:
                options = {"norms": norms} if norms else {}
                if paths:
                    options["paths"] = paths
                if capture_layers:
                    options["boundary_layers"] = sorted({_site(k)[0] for k in group})
                if p.get("answer_boundary"):
                    # Use the same reduction as the calibrated-state fast path.
                    values = _capture(session, plan, source, group, axis, states=True, **options)
                    values["projection"] = values["projection"] @ axis.flatten()
                    parts.append(values)
                else:
                    parts.append(_capture(session, plan, source, group, axis, **options))
        if len(parts) == 1:
            return parts[0]
        return {k: torch.cat([part[k] for part in parts]) for k in parts[0]}

    groups, size = [[]], 0
    for layer, slot in p["writers"]:
        i = writer_key(layer, slot)
        cost = 4 * len(reference) * session.x[_site(i)].size(-1)
        if paths:
            cost *= len(paths[i][1])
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
    shift = request(data["projection"], center, gap, p["gate"], p.get("slide"))

    if limited:
        cache["boundary_request"] = shift
    project_fit = getattr(getattr(session, "codec", None), "project_fit", None)
    encoded_feedback = feedback and not limited and callable(project_fit) and not paths
    posts = {}
    if p.get("post_norm") and encoded_feedback and not session.injection:
        for i, j in p["writers"]:
            post = getattr(session, "sparrow_norms", {}).get((i, j))
            if post is not None:
                gain = _layer_gain(session.local.get_layers(), i, source)
                posts[writer_key(i, j)] = post, gain
    slopes = {}

    def inputs(i):
        if i not in data:
            data.clear()
            group = next(group for group in groups if i in group)
            data.update(collect(group))
            data.pop("projection")
        if limited:
            from .principal import contrast_columns

            layer, _ = _site(i)
            good, bad = session.g[layer], session.b[layer]
            if capture_layers:
                good, bad = data["residual", layer].split((len(good), len(bad)))
            if p.get("layer_axes"):
                axes[i] = axis_and_target(good, bad)[0]
            weight = _writer(session, i).weight.float()
            x = data[i]
            direction = (good.mean(0) - bad.mean(0)).to(weight)
            cols = contrast_columns(weight, x[~reference].to(weight), direction, p["column_fraction"]).cpu()
            # Keep the original width for the trace-scaled ridge penalty.
            active = torch.zeros_like(x)
            active[:, cols] = x[:, cols]
            caps[i] = min(DEFAULT_UPDATE_LIMIT, p["window_limit"] / len(p["writers"])) * weight.norm()
            reach = torch.ones(len(reference), 1)
            return active, reach, reach
        if paths:
            return data[i]
        if i in posts:
            if i not in slopes:
                writer = _writer(session, i)
                post, gain = posts[i]
                layer, slot = _site(i)
                slopes[i] = _norm_response(
                    writer, post, data[i], writer.weight, axis, gain,
                    direction=axes.get(i, axis), spec=session.specs[layer][slot],
                )
            return data[i], slopes[i], slopes[i]
        if not session.injection:
            reach = data["rms", i] if i in norms else torch.ones(len(reference), 1)
            return data[i], reach, reach
        raw = data["reach", i]
        reach = raw
        if _site(i)[0] in maps:
            reach = raw @ maps[_site(i)[0]]
            # In the transported least-squares system the effective gain sets
            # both the target projection and the observation weight.
            return data[i], reach, reach
        elif session.retention is not None:
            reach = raw * session.retention[_site(i)[0] + 1 : source + 1].prod(0)
        return data[i], raw, reach

    caps = {}
    clipped = set()
    fractions = {}

    def scale(key, factor):
        # The solve is in unit-strength coordinates. Subtract only the
        # fraction of this prediction that the writer can actually carry.
        if limited:
            fraction = min(1., float(caps[key] / factor.norm()) / p["strength"])
            fractions[key] = fraction
            if fraction < 1.:
                clipped.add(key)
            return fraction
        if key not in caps:
            weight = _writer(session, key).weight
            caps[key] = DEFAULT_UPDATE_LIMIT * weight.float().norm()
        amount = _amount(axes.get(key, axis), factor.T.float(), caps[key], p["strength"])
        if amount < p["strength"]:
            clipped.add(key)
        return amount / p["strength"]

    if encoded_feedback:
        inverse = torch.linalg.pinv(axis.double().T).float()

    def deployed(key, factor, original, reach):
        # Reproduce the final projection without writing to the export buffers.
        writer = _writer(session, key)
        weight = writer.weight
        prepared = axes.get(key, axis), {key: factor}, {}
        left, right, info = projection(prepared, key, weight, p["strength"])
        target = torch.addmm(weight.float(), left, right)
        actual, details = project_fit(
            writer, weight, target, left, DEFAULT_UPDATE_LIMIT, preview=True
        )
        if info["clipped"] or details["cap_adjusted"]:
            clipped.add(key)
        # Even when the solve removed a reference span, rounding can
        # reintroduce a component along the original inputs.
        if key in posts:
            post, gain = posts[key]
            response = _norm_response(writer, post, original, weight, axis, gain, edited=actual)
            # This already includes the full nonlinear response. The stock
            # derivative belongs only in the solve, never in this subtraction.
            return torch.ones_like(reach), response.double() / p["strength"]
        # Map the decoded change back to the original stream coordinates.
        # A scalar or per-output gain is applied after the writer.
        readout = inverse * scales.get(key, 1.)
        coeff = readout.to(weight.device) @ (actual.float() - weight.float())
        values = original @ (coeff.T.cpu() / p["strength"]).to(original)
        return reach, values

    if paths:
        axes, factors, residual, clipped = _timed(
            "fit_seconds", temporal.backfit, session, shift, reference, inputs, p, paths, axis, turns
        )
        energy = residual.double().square().sum()
    else:
        directions = (axis, axes) if p.get("layer_axes") else None
        contributions = {} if directions or p.get("protect_router") else None
        factors, residual = _timed(
            "fit_seconds", backfit, shift, reference, inputs, p,
            scale=scale if feedback and not encoded_feedback else None,
            deployed=deployed if encoded_feedback else None,
            turns=turns, contributions=contributions, directions=directions,
            reusable=cache.setdefault("systems", {}) if feedback and "token_inputs" in cache else None,
        )
        if limited:
            # Deploy exactly the scaled factors
            # subtracted from the remaining request during this pass.
            factors = {k: v * fractions[k] for k, v in factors.items()}
        if contributions is not None:
            from . import routing

            energy = routing.residual_energy(residual, axis, axes, contributions)
        else:
            small = residual.flatten(0, 1)
            energy = ((small.T @ small) * (axis.double() @ axis.double().T)).sum()
    stats = {
        "positions": len(shift),
        "active": int(shift.count_nonzero()),
        "residual_ratio": float(energy.clamp_min(0).sqrt() / shift.norm()),
        "capture_digest": digest,
    }
    if limited and clipped:
        stats["fit_fractions"] = {
            f"{i}.{j}": fractions[writer_key(i, j)] for i, j in p["writers"]
            if writer_key(i, j) in clipped
        }
    if paths:
        stats["temporal_writers"] = [
            dict(site=list(_site(key)), taps=len(h), visits=len(gain))
            for key, (_, h, gain) in paths.items() if key in factors
        ]
    if p.get("protect_router"):
        stats["router_layers"] = sorted(set(factors) & axes.keys())
        if not stats["router_layers"]:
            raise IneligibleFit("No active router-protected writer")
    if p.get("stream_probe"):
        stats["stream_layers"] = sorted({_site(k)[0] for k in factors if _site(k)[0] in maps})
    gated = [list(_site(k)) for k in factors if _site(k) in getattr(session, "sparrow_gates", {})]
    if gated:
        stats["gated_writers"] = gated
    if scales:
        stats["gain_writers"] = [list(_site(i)) for i in factors if i in scales]
    if rendering:
        stats["generated_positions"] = sum(len(part[1]) for part in plans[standard:])
    if encoded_feedback:
        stats["encoded_feedback"] = True
        normalized_sites = [list(_site(k)) for k in factors if k in posts]
        if normalized_sites:
            stats["post_norm_writers"] = normalized_sites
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
    cache["sparrow_capture"] = capture_key
    basis = {i: axes.get(i, axis) for i in factors} if axes else axis
    cache["sparrow"] = basis, factors, stats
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
    axis, factors, stats = prepared
    if i not in factors:
        raise InactiveWriter("No SPARROW contribution on final pass")
    if isinstance(axis, dict):
        axis = axis[i]
    layer, slot = _site(i)
    fraction = stats.get("fit_fractions", {}).get(f"{layer}.{slot}", 1.)
    coeff = factors[i].T.float()
    amount = _amount(axis, coeff, DEFAULT_UPDATE_LIMIT * weight.float().norm(), strength)
    return (
        axis.T.to(weight.device),
        (coeff * amount).to(weight.device),
        {
            "rank": len(axis),
            "requested": strength,
            "applied": amount * fraction,
            "clipped": fraction < 1. or amount < strength,
        },
    )
