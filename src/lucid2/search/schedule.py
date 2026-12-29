# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Evidence-driven selection across fits, source layers and writer windows."""

import hashlib
import json
from collections import Counter, defaultdict
from itertools import chain, islice, zip_longest
from math import exp, isfinite, isqrt, sqrt

from ..modifiers.shared_subspace_steering import (
    DEFAULT_UPDATE_LIMIT, MAX_UPDATE_LIMIT, MIN_UPDATE_LIMIT,
)
from .balance import (
    Observation, confidence, deployed_sites, fit_parameters, full_token, limited_writer, observations, relaxed_gate,
    regression_incumbent, screening_rank, uncertainty,
)
from .kld import MIN_GAIN, deployment_history, retry_scale, same_deployment

ROTATED_START_LIMIT = 0.45
SPARROW_REFINEMENT = 6
BASE_EXHAUSTED = "No distinct base edit available"
SPARROW_EXHAUSTED = "No distinct SPARROW edit available"


def principal_locations(session):
    """Keep the full adapter first and alternate with calibrated stock windows."""
    adapter = sorted(getattr(session, "principal_factors", {}))
    stock = sorted(
        getattr(session, "stock_sites", getattr(session, "principal_sites", ()))
    )
    streams = (
        _principal_windows(session, "adapter", adapter),
        _stock_comparison(session, stock),
    )
    for pair in zip_longest(*streams):
        yield from (p for p in pair if p is not None)


def _stock_comparison(session, sites):
    """Compare both output directions on the first measured post-RMS window."""
    specs = getattr(session, "specs", {})
    pending = True
    for proposal in _principal_windows(session, "stock", sites):
        # A pre-normalization writer contrast and the residual contrast can
        # differ substantially. Neither endpoint has to win to try the other.
        if pending and any(
            "rms_scale" in specs.get(i, {}).get(j, {})
            for i, j in proposal["writers"]
        ):
            pending = False
            residual = dict(proposal, output_mix=1.0)
            yield proposal
            yield residual
        else:
            yield proposal


def _principal_windows(session, basis, sites):
    if not sites:
        return
    windows = (w for _, w in session.windows)
    if basis == "adapter":
        windows = chain(([i for i, _ in sites],), windows)
    spans = {}
    for window in windows:
        layers = set(window)
        available = tuple(site for site in sites if site[0] in layers)
        if available:
            spans[available] = None
    if basis == "stock":
        from .stock_windows import GATE, cycle_length, measure, patterns, ranked

        visits = getattr(session, "visits", {})
        cycle = cycle_length(session)
        measurements = measure(session, sites)
        spans = ranked(list(spans), measurements, cycle)
    for available in spans:
        base = dict(
            fit="principal", basis=basis, writers=list(map(list, available)),
            strength=1.0, input_protection=0.0,
        )
        if basis == "stock":
            base.update(GATE)
            reused = [list(site) for site in available if site in visits]
            if reused:
                base["reused_writers"] = reused
            if any(j == 0 for _, j in available) and any(j != 0 for _, j in available):
                base["branch_gain"] = 1.0
            variants = iter(patterns(available, measurements, cycle))
            first = next(variants, None)
            if first is not None:
                base["strength"] = 1.2
                yield dict(base, **first)
                yield base
                for pattern in variants:
                    yield dict(base, **pattern)
                continue
        yield base


def stock_leader(done, max_kld, *, minimum=1):
    """Find a feasible stock parent using the recorded measurements."""
    source = None
    best = (0, -float("inf"))
    for trial in done:
        p = trial.user_attrs.get("parameters", {})
        if p.get("basis") != "stock" or p["fit"] != "principal" or "parent" in p:
            continue
        kl = trial.user_attrs.get("mean_kl", 0)
        if len(p["writers"]) < minimum or (max_kld is not None and kl >= max_kld):
            continue
        score = trial.score if isinstance(trial, Observation) else trial.value
        if score > 0 and (score, -kl) > best:
            best = score, -kl
            source = p
    return source


def stock_subsets(done, max_kld):
    """Let the optimizer remove individual writers within a promising span."""
    source = stock_leader(done, max_kld, minimum=2)
    if source is None:
        return
    writers = source["writers"]
    for i, site in enumerate(writers):
        candidate = dict(source, writers=writers[:i] + writers[i + 1:], subset=True)
        if "reused_writers" in source:
            candidate["reused_writers"] = [
                w for w in source["reused_writers"] if w != list(site)
            ]
        if "moves" in source:
            candidate["moves"] = [m for m in source["moves"] if m[:2] != list(site)]
        yield candidate


def block_moves(i, j, shape, level):
    """Partition either factor into signed blocks, including an odd tail."""
    for side, size in zip(("output", "input"), shape):
        if 2 ** (level - 1) >= size:
            continue
        width = (size + 2**level - 1) // 2**level
        for start in range(0, size, width):
            stop = min(start + width, size)
            step = 0.5 / sqrt(max(1, (stop - start) / 2))
            for amount in (step, -step):
                yield [i, j, side, start, stop, amount]


def stock_directions(session, source):
    """Probe residual alignment, then refine both factors from coarse blocks to coordinates."""
    if source is None:
        return
    from .sampler import gain_coordinates
    from .stock_windows import writer_shape

    # Test residual direction and protection on the same writer set before
    # the potentially long sweep of relative gains and factor coordinates.
    for mix in (0.25, 1.0):
        if source.get("output_mix", 0.) != mix:
            yield dict(source, output_mix=mix)
    protection = source.get("input_protection", 0.)
    yield dict(source, input_protection=0. if protection else .5)
    for scale in (0.75, 4 / 3):
        for name in gain_coordinates(source):
            value = source[name] * scale
            if (1.0 if name == "modulation" else 0.25) <= value <= 4.0:
                yield dict(source, **{name: value})
    sites = [
        (i, j, writer_shape(session.writers[i][j]))
        for i, j in source["writers"]
    ]
    previous = source.get("moves", [])
    if previous:
        # Continue a successful move and bracket its amplitude on either side.
        *prefix, last = previous
        for gain in (2.0, 0.5, 1.5):
            yield dict(source, moves=[*prefix, [*last[:-1], gain * last[-1]]])
    # All widths eventually reach individual coordinates, including odd tails.
    depth = max((max(shape) - 1).bit_length() for _, _, shape in sites)
    for level in range(1, depth + 1):
        for i, j, shape in sites:
            for move in block_moves(i, j, shape, level):
                yield dict(source, moves=[*previous, move])
    # Refine each coordinate on successively finer float32 grids. Generation
    # stays lazy: the scheduler requests only the next untried moves.
    for exponent in range(2, 150):
        step = 2.0 ** -exponent
        for i, j, shape in sites:
            for side, size in zip(("output", "input"), shape):
                for index in range(size):
                    for amount in (step, -step):
                        move = [i, j, side, index, index + 1, amount]
                        yield dict(source, moves=[*previous, move])


def principal_trials(session, done, offset, *, max_kld=None, attempts=None):
    """Start with each family's leader and expand to measured alternatives."""
    sites = getattr(session, "principal_sites", None)
    if not sites:
        return
    attempts = done if attempts is None else attempts
    unavailable = {
        digest for t in attempts for digest in t.user_attrs.get("unavailable_principal", ())
    }
    # A successful refit remains useful even if a newer unrefitted source
    # takes the lead. Reconstruct its original unit proposal from the journal.
    retained = {
        p["template_digest"]
        for t in done
        if (p := t.user_attrs["parameters"]).get("basis") == "trial"
        and p["fit"] == "principal"
        and "parent" not in p
        and (t.score if isinstance(t, Observation) else t.value) > 0
    }
    attempted = {
        p["template_digest"]
        for t in attempts
        for p in (t.user_attrs.get("parameters", {}), *t.user_attrs.get("rejected", ()))
        if "template_digest" in p
    }
    best, previous, windows = {}, [], {}
    for trial in done:
        a = trial.user_attrs
        p = a["parameters"]
        fit = p["fit"]
        if (
            fit not in ("joint", "oblique", "regression", "suppression", "redirection", "convolution")
            or "parent" in p or "companion" in p
            or a.get("digest") in unavailable
        ):
            continue
        writers = [w for w in p["writers"] if tuple(w) in sites]
        if not writers:
            continue
        if fit in ("joint", "regression") and not any(
            a.get("writer_stats", {}).get(f"{i}.{j}", {}).get("rank", 0) > 1 for i, j in writers
        ):
            continue
        score = trial.score if isinstance(trial, Observation) else trial.value
        kl = a.get("mean_kl", 0)
        quality = (max_kld is None or kl < max_kld, score, -kl)
        if score <= 0:
            continue
        if fit not in best or quality > best[fit][0]:
            best[fit] = quality, trial, writers
        window = fit, tuple(map(tuple, writers))
        if window not in windows or quality > windows[window][0]:
            windows[window] = quality, trial, writers
        if a.get("digest") in retained:
            previous.append((quality, trial, writers))
    leaders = sorted(best.values(), key=lambda pair: pair[0], reverse=True)
    seen = set()
    # Once the leading source has been tried, compare distinct writer sets
    # within that family without multiplying variants for the same window.
    alternatives = (
        row for (fit, _), row in windows.items()
        if best[fit][1].user_attrs["digest"] in attempted
    )
    for _, trial, writers in chain(leaders, previous, alternatives):
        if trial.number in seen:
            continue
        seen.add(trial.number)
        a = trial.user_attrs
        p = a["parameters"]
        yield dict(
            fit="principal", basis="trial", writers=writers, strength=1.0, refit_version=2,
            input_protection=0.0, template=p, template_digest=a["digest"],
            location=offset + trial.number,
            **storage_policy(session),
        )


def storage_policy(session):
    codec = getattr(session, "codec", None)
    if callable(getattr(codec, "project_refinement", None)):
        return {"storage_policy": "exact"}
    return {}


def locations(session, *, legacy=False):
    """Enumerate planned fits under the study’s recorded policy."""
    from ..modifiers.shared_subspace_steering.continuation import eligible

    continuation = eligible(session)
    policy = storage_policy(session)
    counters = {}
    parallel = bool(getattr(session, "injection", None))
    existing = stream_locations(session) if parallel else _locations(session)
    oblique = (
        (
            dict(p, fit="oblique", covariance_ridge=0.1, healing=1.0)
            for p in joint_locations(session, oblique=True)
        )
        if getattr(session, "oblique", False)
        else ()
    )
    groups = (existing, joint_locations(session), oblique)
    if getattr(session, "sparrow_sites", ()) or getattr(session, "sparrow_ff_sites", ()):
        from ..modifiers.shared_subspace_steering import sparrow

        groups = (existing, sparrow.locations(session), *groups[1:])
    principal = principal_locations(session)
    if getattr(session, "principal_factors", None):
        groups = (principal, *groups)
    else:
        groups = (*groups, principal)
    for p in chain.from_iterable(zip_longest(*groups)):
        if p is None:
            continue
        fit = p["fit"]
        if not legacy:
            if fit == "redirection":
                continue
            if fit in ("joint", "oblique"):
                p["basis"] = "local"
        p.update(policy)
        if policy and not parallel and fit == "regression" and "center" in p:
            p.setdefault("update_limit", DEFAULT_UPDATE_LIMIT)
        if continuation and fit == "regression":
            p["continuation_protection"] = float(p.get("update_limit") == ROTATED_START_LIMIT)
        p["location"] = counters.get(fit, 0)
        counters[fit] = p["location"] + 1
        yield p


def joint_locations(session, *, oblique=False):
    """Compare screened spans with broad coverage and branch-only alternatives."""
    measured = getattr(session, "joint", {})
    if oblique:
        measured = getattr(session, "oblique_sites", measured)
    sites = sorted(measured)
    if not sites:
        return
    anchor = session.windows[0][0]
    windows = [
        session.windows[0],
        (anchor, sorted({i for i, j in sites})),
        *session.windows[1:],
    ]
    modes = bool(session.modes)
    streams = session.g[anchor].shape[1] if session.injection else 1
    capacity = streams * (len(session.modes) + 1)
    depth = len(getattr(session, "trace", ())) > 1
    # Compare a broader calibrated interval before enumerating branch variants.
    correction = (
        getattr(getattr(session, "codec", None), "residual_fit", False)
        and not session.injection and not getattr(session, "visits", {})
    )
    if correction:
        # Keep the same contrast source and retain the leading writers.
        first = session.windows[0]
        leading = set(first[1])
        broader = next(
            (pair for pair in session.windows if pair[0] == anchor and leading < set(pair[1])),
            first,
        )
        windows.insert(0, broader)
    seen = set()
    groups = {
        "all": {0, 1, 2},
        "attention": {0},
        "feed_forward": {1, 2},
        "routed": {2},
        "shared": {1},
    }
    for position, (source, window) in enumerate(windows):
        corrected = correction and position == 0
        index = max(0, position - int(correction))
        available = [(i, j) for i, j in sites if i in window]
        if not available:
            continue
        for name, slots in groups.items():
            if name == "all" and len({j for i, j in available}) < 2:
                continue
            writers = tuple(k for k in available if k[1] in slots)
            # The first full-span comparison also advertises the available
            # rank to the sampler, even if its writer set matches the anchor.
            comparison = index if (depth or capacity > 1) and index < 2 else None
            key = source, writers, comparison, corrected
            if not writers or key in seen:
                continue
            seen.add(key)
            variant = (
                ("local", "depth", "shared", "agreement")[index % 4]
                if depth
                else ("local", "shared")[index % 2]
            )
            yield dict(
                **({"start": 1.0, "width": 0.5} if depth else {}),
                **({"attenuation": 0.5} if getattr(session, "visits", {}) else {}),
                source=source,
                writers=list(map(list, writers)),
                fit="joint",
                **({"residual_fit": corrected} if correction else {}),
                branches=name,
                basis=variant,
                rank=max(2, capacity)
                if variant in ("depth", "agreement")
                else capacity
                if variant == "shared"
                else 1,
                strength=1.0,
                protection=0.0 if index % 2 else 0.5,
                weighted=False,
                modes=modes,
            )


def stream_locations(session):
    """Round-robin screened sources before expanding any one source's windows."""
    from lucid2.modifiers.shared_subspace_steering.streams import stream_basis

    groups = defaultdict(list)
    for p in _locations(session):
        groups[p["source"]].append(p)
    for index, (source, choices) in enumerate(groups.items()):
        contrast = session.g[source].mean(0) - session.b[source].mean(0)
        rank = stream_basis(contrast, 8).shape[1]
        # Alternate the screened leader with a narrow, local intervention.
        if index % 2 == 0:
            choices.sort(key=lambda p: p["writers"] != [[source, 0]])
        for p in choices:
            p.update(rank=rank, strength=1.0, input_fit="displacement")
            if session.guards:
                p["guard"] = True
    for group in zip_longest(*groups.values()):
        yield from (p for p in group if p is not None)


def regression_window(source, window):
    center = min(window, key=lambda i: abs(2 * i - window[0] - window[-1]))
    return {
        "source": source,
        "fit": "regression",
        "writers": [[i, 0] for i in window],
        "rank": 4,
        "preservation": "balanced",
        "ridge": 1.0,
        "strength": 4.0,
        "center": center,
        **({"decay": 1.0} if len(window) > 1 else {}),
        **({"edge": 1.0} if center != window[-1] else {}),
    }


def centered_regression(session):
    """Expand the leading four-writer span symmetrically on rotated ternary storage."""
    writers = getattr(session, "writers", {})
    if not storage_policy(session) or not writers or getattr(session, "visits", None):
        return None
    # Use the existing screened width, retaining its lower middle writer.
    seed = next((w for _, w in session.windows if len(w) == 4), None)
    if not seed or not all(i in writers for i in seed):
        return None
    layers = sorted(writers)
    radius = len(seed) - 1
    center = layers.index(seed[(len(seed) - 1) // 2])
    if center < radius or center + radius >= len(layers):
        return None
    window = layers[center - radius:center + radius + 1]
    if not all(callable(getattr(writers[i][0], "decode_ternary", None)) for i in window):
        return None
    # The endpoint must have survived contrast screening as a source.
    if not any(source == window[-1] for source, _ in session.windows):
        return None
    return dict(regression_window(window[-1], window), ridge=0.1, update_limit=ROTATED_START_LIMIT)


def _locations(session):
    conv_sites = set()
    ridge_sites = set()
    preferred = centered_regression(session)
    promoted = None
    if preferred:
        promoted = preferred["source"], [i for i, _ in preferred["writers"]]
        yield preferred
    for source, window in session.windows:
        if (source, window) != promoted:
            yield regression_window(source, window)
        sites = [list(k) for k in sorted(session.eligible) if k[0] in window]
        conv = [
            site
            for site in sites
            if tuple(site) in getattr(session, "convolutions", ())
        ]
        conv_key = source, tuple(map(tuple, conv))
        if conv and conv_key not in conv_sites:
            conv_sites.add(conv_key)
            yield {
                "source": source,
                "fit": "convolution",
                "writers": conv,
                "strength": 1.0,
            }
        # Ridge uses the local direction, independent of the regression source.
        key = tuple(map(tuple, sites))
        if sites and key not in ridge_sites:
            ridge_sites.add(key)
            yield {
                "source": source,
                "fit": "suppression",
                "writers": sites,
                "gamma": 0.0,
                "fraction": 0.0,
                "preserve": 1.0,
            }
            yield {
                "source": source,
                "fit": "redirection",
                "writers": sites,
                "gamma": 1.0,
                "orientation": "contrast",
                "ranking": "power",
                "fraction": 0.25,
                "preserve": 1.0,
            }


def memory_refinement(done, n, tried, limit, protect_read):
    """Refine one deployed gain at a time around an improved memory edit."""
    if limit is None or not isinstance(done[0], Observation):
        return None
    family = [
        t
        for t in done
        if t.number == n or t.user_attrs["parameters"].get("parent") == n
    ]
    eligible = [t for t in family if t.user_attrs["mean_kl"] < limit]
    leader = max(eligible, key=lambda t: t.value)
    if leader.number == n or family[-1] is not leader:
        return None
    p = leader.user_attrs["parameters"]
    protected = p.get("protect_read", False)
    if protected and not protect_read:
        return None
    # Backtracking may have deployed a smaller step than was proposed.
    seen = set(tried)
    for t in family[1:]:
        q = t.user_attrs["parameters"]
        seen.add((q["read"], q["write"], q.get("protect_read", False), q["balance"]))
    axes = ["read", "write", "balance"]
    # Prefer less explored coordinates when a gain has been refined.
    axes.sort(
        key=lambda name: len({t.user_attrs["parameters"][name] for t in family[1:]})
    )
    for name in axes:
        x = p[name]
        if not x and name != "balance":
            continue
        # Use the nearest measured interval, bisecting when a trial lost.
        values = {
            t.user_attrs["parameters"][name]
            for t in family[1:]
            if t.user_attrs["parameters"].get("protect_read", False) == protected
        }
        for sign in (1, -1):
            neighbor = min(
                (abs(v - x) for v in values if (v - x) * sign > 0), default=None
            )
            step = neighbor / 2 if neighbor else (x or 1.0) / sqrt(len(family))
            value = x + sign * step
            if not isfinite(value) or value < 0 or value == x:
                continue
            q = dict(p, **{name: value})
            if (q["read"], q["write"], protected, q["balance"]) not in seen:
                return q
    return None


def memory_candidate(done, *, protect_read=False, max_kld=None, attempts=None):
    """Share uncertainty across parents that edit the same span."""
    parents = {}
    tried = {}
    scores = {}
    gains = {}
    # The initial gains are reduced on the deployed weights when needed.
    protected_start = (2.15, 0.35, True)

    def direction(p):
        return p["read"], p["write"], p.get("protect_read", False)

    for trial in done:
        p = trial.user_attrs["parameters"]
        if p["fit"] not in ("regression", "joint", "oblique", "principal", "sparrow"):
            continue
        if "parent" not in p:
            # Backtracking needs a feasible endpoint at zero memory gain.
            if max_kld is not None and trial.user_attrs.get("mean_kl", float("inf")) >= max_kld:
                continue
            parents[trial.number] = p
            scores[trial.number] = [trial.value]
            continue
        number = p["parent"]
        if number not in parents:
            continue
        # A scaled edit consumes its original proposal. Replaying the final
        # gains must not start the same line search again after resume.
        probes = (
            trial.user_attrs.get("readout_probes") if p.get("protect_read") else None
        )
        gain = (probes[0]["read"], probes[0]["write"], True) if probes else direction(p)
        tried.setdefault(number, set()).add((*gain, p["balance"]))
        if max_kld is not None and trial.user_attrs.get("mean_kl", float("inf")) >= max_kld:
            scores[number].append(0.0)
            continue
        scores[number].append(trial.value)
        gains[number, gain] = max(gains.get((number, gain), trial.value), trial.value)

    def span(number):
        p = parents[number]
        return tuple(sorted({i for i, _ in p["writers"]}))

    visits = Counter()
    for n, directions in tried.items():
        visits[span(n)] += len(directions)
    # A pruned attempt rules out directions without supplying a score.
    for t in done if attempts is None else attempts:
        for p in t.user_attrs.get("rejected", ()):
            if p.get("parent") in parents:
                n = p["parent"]
                visits[span(n)] += 1
                tried.setdefault(n, set()).add((*direction(p), p["balance"]))

    def priority(n):
        score = sum(scores[n]) / len(scores[n])
        bonus = uncertainty(1 + visits[span(n)], len(done))
        return -(score + bonus), n

    for n in sorted(parents, key=priority):
        if n in tried:
            refinement = memory_refinement(done, n, tried[n], max_kld, protect_read)
            if refinement is not None:
                return refinement
        choices = [
            (1.0, 0.0, False),
            (0.0, 1.0, False),
            (1.0, 1.0, False),
            (0.5, 0.5, False),
        ]
        if protect_read:
            choices.insert(0, protected_start)
            choices.append((protected_start[0], 0.0, True))
        choices.sort(key=lambda pair: -gains.get((n, pair), -1.0))
        for balance in (0.0, 1.0):
            for read, write, projected in choices:
                if (read, write, projected, balance) not in tried.get(n, ()):
                    candidate = dict(
                        parents[n], parent=n, read=read, write=write, balance=balance
                    )
                    if projected:
                        candidate["protect_read"] = True
                    return candidate
    return None


def _retry_scale(root, measured, limit):
    # Interpolate in sqrt(KL) and blend with bisection for strict progress,
    # including when the two square roots round to the same number.
    span = sqrt(measured) - root
    fraction = (sqrt(limit) - root) / span if span else 0.5
    return (fraction + 0.5) / 2


def strength_retries(parent, p, limit, probes, check=None):
    """Backtrack only between identical fits with a measured feasible anchor."""
    if parent is None:
        # A stock transport at zero strength is exactly the original model.
        low = root = 0.0
    else:
        base = parent.user_attrs["parameters"]
        kl = parent.user_attrs["mean_kl"]
        low = base["strength"]
        if kl >= limit or p["strength"] <= low or dict(p, strength=low) != base:
            return
        root = sqrt(max(0.0, kl))

    def same_at(ratio, digest):
        strength = max(MIN_GAIN, low + (high - low) * ratio)
        return (
            check
            and low < strength < high
            and check(dict(p, strength=strength), digest)
        )

    yield p
    while probes:
        high = probes[-1]["strength"]
        measured = probes[-1]["mean_kl"]
        if measured < limit:
            return
        scale = _retry_scale(root, measured, limit)
        strength = low + (high - low) * retry_scale(probes, scale, same_at)
        if not low < strength < high or strength < MIN_GAIN:
            return
        yield dict(p, strength=strength)


def _readout_retries(p, base, limit, probes, check):
    """Backtrack toward a feasible parent along its read/write direction."""

    def reduced(ratio):
        return dict(p, read=p["read"] * ratio, write=p["write"] * ratio)

    def same_at(ratio, digest):
        ratio = max(ratio, MIN_GAIN / max(p["read"], p["write"]))
        return check(reduced(ratio), digest)

    while max(p["read"], p["write"]) >= MIN_GAIN:
        yield p
        kl = probes[-1]["mean_kl"]
        scale = _retry_scale(sqrt(base), kl, limit)
        if (
            len(probes) > 1
            and probes[-1]["digest"] != probes[-2]["digest"]
            and kl >= probes[-2]["mean_kl"]
        ):
            # Routing and rounding can make KL nonmonotonic. Skip one
            # intermediate scale instead of abandoning a feasible parent.
            scale *= scale
        p = reduced(retry_scale(probes, scale, same_at))


def clear_leader(done, limit):
    """Give each competing fit one vote, even when sampled very unevenly."""
    eligible = [t for t in done if t.user_attrs["mean_kl"] < limit]
    leader = max(eligible, key=screening_rank, default=None)
    if leader is None or not .5 < leader.score < 1:
        return None
    attrs = leader.user_attrs
    p = attrs["parameters"]
    if not attrs.get("matches") or "parent" in p or "companion" in p:
        return None
    rivals = {}
    for t in eligible:
        if t is leader:
            continue
        fit = t.user_attrs["parameters"]["fit"]
        rivals[fit] = max(rivals.get(fit, 0), t.score)
    # Include the runner-up from the same fit. One optimistic perfect
    # observation keeps a weak or isolated result from claiming the turn.
    if not rivals or leader.score <= max(rivals.values()):
        return None
    if leader.score <= (1 + sum(rivals.values())) / (1 + len(rivals)):
        return None
    if any(t.user_attrs.get(field) == leader.number for t in done
           for field in ("strength_parent", "rejected_strength_parent", "regression_parent")):
        return None
    return leader


def leader_step(done, limit, *, probe=False, attempts=None):
    """Take a local gain step or bracket a new feedback solve with a KL probe."""
    leader = clear_leader(done, limit)
    if leader is None:
        return None
    attrs = leader.user_attrs
    p = attrs["parameters"]
    if "strength" not in p:
        return None
    if limited_writer(attrs):
        if p["fit"] != "sparrow":
            return None
        active = [w for w in attrs["writer_stats"].values() if not w.get("skipped")]
        if all(w.get("clipped") or w.get("cap_adjusted") for w in active):
            return None
    gain = 2 - leader.score
    kl = attrs["mean_kl"]
    if kl > 0:
        gain = min(gain, sqrt(limit / kl))
    strength = p["strength"] * gain
    if p["fit"] == "sparrow":
        from .sparrow_refine import stronger

        # A new feedback solve can probe twice the displacement, subject
        # to the same measured upper bound as an ordinary increase.
        double = (probe and attrs.get("phase_reason") in ("boundary_transfer", "boundary_feedback")
                  and attrs["mean_kl"] * 2 < limit)
        bound = stronger(leader, done, limit, attempts=attempts, double=double)
        if bound is None:
            return None
        if double:
            return dict(p, strength=bound), leader.number
        strength = min(strength, bound)
    if isfinite(strength) and strength > p["strength"]:
        return dict(p, strength=strength), leader.number


def screening_seconds(t):
    """Optuna timestamps survive resume independently of opt-in diagnostics."""
    if t.state.name not in ("COMPLETE", "PRUNED") or t.user_attrs.get("phase") == "composition":
        return None
    duration = getattr(t, "duration", None)
    if duration is not None and (seconds := duration.total_seconds()) > 0:
        return seconds
    return None


def _relative_cost(rows, group):
    """Estimate the cost ratio, discounting one cold start or pilot per group."""
    samples = {True: [], False: []}
    for t in rows:
        if (seconds := screening_seconds(t)) is not None:
            samples[group(t)].append(seconds)
    if min(map(len, samples.values())) < 2:
        return 1.
    for times in samples.values():
        times.remove(max(times))
    yes, no = samples[True], samples[False]
    return (sum(yes) / len(yes)) / (sum(no) / len(no))


def _space_captures(history, limit):
    """Space stalled full-token attempts with cheaper answer-boundary trials."""
    rows = [t for t in history if t.state.name == "COMPLETE"
            and "parent" not in (p := t.user_attrs["parameters"])
            and (p.get("answer_boundary") or full_token(p))]

    def full(t):
        return full_token(t.user_attrs["parameters"])

    ratio = _relative_cost(rows, full)
    if ratio < 2:
        return False
    best = (0., 0.)
    misses = gap = 0
    for t in rows:
        if not full(t):
            gap += 1
            continue
        gap = 0
        score = (t.values[0], -t.values[1])
        if t.values[1] < limit and score > best:
            best, misses = score, 0
        else:
            misses += 1
    return gap < min(misses, int(sqrt(ratio)), isqrt(len(rows)))


def shared_turn(history, limit):
    """Compare productive attempts with a growing exploration floor for both searches."""
    rows = [t for t in history if t.state.name in ("COMPLETE", "FAIL", "PRUNED")
            and t.user_attrs.get("phase") != "composition"]
    rewards = {True: [], False: []}
    completed = [t for t in rows if t.state.name == "COMPLETE"]
    values = {t.number: t.value for t in observations(completed)} if limit is not None else {}
    for t in rows:
        reward = 0.
        if t.state.name == "COMPLETE":
            if limit is None:
                reward = t.values[0]
            elif t.values[1] < limit:
                reward = values[t.number]
        rewards[sparrow_attempt(t)].append(reward)
    floor = isqrt(len(rows) + 1)
    if min(map(len, rewards.values())) < floor:
        return len(rewards[True]) <= len(rewards[False])
    ratio = _relative_cost(completed, sparrow_attempt)
    if ratio >= 2 or ratio <= .5:
        # Keep the uncertainty bonus intact so a slower search can recover.
        slow = ratio > 1
        penalty = sqrt(ratio if slow else 1 / ratio)
        rewards[slow] = [reward / penalty for reward in rewards[slow]]
    return max(rewards, key=lambda k: (confidence(rewards[k], len(rows)), -len(rewards[k])))


def regression_probe(done, plan, limit, tried, *, modes=(), evidence=()):
    """Refine near-perfect windows and compare limits for clear clipped leaders."""
    from .sampler import proposal_key

    eligible = [t for t in done if t.user_attrs["mean_kl"] < limit]
    leader = max(eligible, key=screening_rank, default=None)
    if leader is None:
        return None
    if any(r["trial"] == leader.number for r in evidence):
        incumbent = regression_incumbent(evidence, {t.number: t.user_attrs["mean_kl"] for t in eligible})
        if incumbent is not None:
            leader = next(t for t in eligible if t.number == incumbent)
    attrs = leader.user_attrs
    p = attrs["parameters"]
    matches = attrs.get("matches", 0)
    if (p["fit"] != "regression" or ("center" not in p and "update_limit" not in p)
            or "parent" in p or "companion" in p or not matches or leader.score <= 0
            or not deployed_sites(attrs)):
        return None

    extended = round(matches / leader.score) - matches <= 1
    if not extended and clear_leader(done, limit) is not leader:
        return None

    clipped = "update_limit" in p and limited_writer(attrs)
    if not extended and not clipped:
        return None

    def limits():
        cap = p["update_limit"]
        # Prefer measured matching caps over the outer search bounds.
        bounds = [MIN_UPDATE_LIMIT, MAX_UPDATE_LIMIT]
        for t in done:
            q = t.user_attrs["parameters"]
            if "update_limit" in q and dict(q, update_limit=cap) == p:
                bounds.append(q["update_limit"])
        lower = max((v for v in bounds if v < cap), default=cap)
        upper = min((v for v in bounds if v > cap), default=cap)
        kl = attrs["mean_kl"]
        increase = (upper + cap) / 2
        if kl > 0:
            ceiling = cap * sqrt(limit / kl)
            if ceiling < upper:
                # A clear leader may get just one increase. Halve the search
                # range until the step fits the predicted KL headroom.
                step = (MAX_UPDATE_LIMIT - MIN_UPDATE_LIMIT) / 2
                while cap + step > ceiling:
                    step /= 2
                increase = cap + step
        decrease = (lower + cap) / 2
        if not extended:
            if increase > cap:
                yield dict(p, update_limit=increase), "regression_limit"
            return
        for target in ((decrease, increase) if leader.score == 1 else (increase, decrease)):
            if target != cap:
                yield dict(p, update_limit=target), "regression_limit"

    def moves():
        if clipped:
            yield from limits()
        if not extended:
            return
        if modes and not p.get("regression_modes"):
            yield dict(p, regression_modes=list(modes)), "regression_modes"
        sites = set(map(tuple, p["writers"]))
        nearby = []
        for window in plan:
            if window["fit"] != "regression" or "center" not in window:
                continue
            other = set(map(tuple, window["writers"]))
            if sites & other and sites != other and (not borrowed or len(sites ^ other) == 1):
                nearby.append((len(sites ^ other), window["location"], window))
        # A closer window may already have been screened or rejected.
        for _, _, window in sorted(nearby):
            # Keep the discovered source, center and supported edge coordinates.
            q = dict(window)
            for name, value in p.items():
                if name in ("location", "writers", "center", "source"):
                    continue
                if name in ("decay", "edge") and name not in window:
                    continue
                q[name] = value
            yield q, "regression_neighbor"
        for mode in ("projected", "adaptive", "balanced"):
            if mode != p["preservation"]:
                yield dict(p, preservation=mode), "regression_preservation"

        for rank in sorted((1, 2, 4, 8), key=lambda r: abs(r - p["rank"])):
            if rank != p["rank"]:
                yield dict(p, rank=rank), "regression_rank"
        for ridge in (p["ridge"] / 10, p["ridge"] * 10):
            if .001 <= ridge <= 100:
                yield dict(p, ridge=ridge), "regression_ridge"
        for removed in p["writers"] if len(sites) > 1 else ():
            kept = [w for w in p["writers"] if w != removed]
            center = min((i for i, _ in kept), key=lambda i: abs(i - p["center"]))
            q = dict(p, writers=kept, center=center)
            if len(kept) == 1:
                q.pop("decay", None)
            if center == max(i for i, _ in kept):
                q.pop("edge", None)
            else:
                q.setdefault("edge", 1.)
            yield q, "regression_remove"

    # A rejected or losing midpoint must not generate an endless bisection.
    explored = set()
    borrowed = False
    for t in done:
        if t.user_attrs.get("regression_parent") == leader.number:
            q = t.user_attrs["parameters"]
            if t.user_attrs.get("phase_reason") == "regression_neighbor":
                borrowed = True
            if t.user_attrs.get("phase_reason") == "regression_limit":
                explored.add(q["update_limit"] > p["update_limit"])
    for q, reason in moves():
        if reason == "regression_limit" and (q["update_limit"] > p["update_limit"]) in explored:
            continue
        if proposal_key(q) not in tried:
            return q, leader.number, reason


def update_limit_probe(done, history, max_kld):
    """Compare the two bounds on a clipped window within the trial budget."""
    tried = {
        p.get("update_limit")
        for t in history
        for p in (t.user_attrs.get("parameters", {}), *t.user_attrs.get("rejected", ()))
    }
    for limit in (MIN_UPDATE_LIMIT, MAX_UPDATE_LIMIT):
        if limit in tried:
            continue
        candidates = [
            t for t in done
            if t.score > 0 and t.user_attrs["mean_kl"] < max_kld
            and t.user_attrs["parameters"].get("update_limit") in (DEFAULT_UPDATE_LIMIT, ROTATED_START_LIMIT)
            and "parent" not in t.user_attrs["parameters"]
            and "companion" not in t.user_attrs["parameters"]
            and limited_writer(t.user_attrs)
        ]
        if candidates:
            leader = max(candidates, key=lambda t: t.value)
            return dict(leader.user_attrs["parameters"], update_limit=limit)


def saturated_fit(p, completed):
    """A strength change is redundant only if every writer stays capped."""
    # With feedback, a different strength changes every subsequent ridge target.
    if ("parent" in p or not p["writers"] or p.get("clip_feedback")
            or p.get("temporal") or "window_limit" in p):
        return False
    if p["fit"] != "sparrow" and not (p["fit"] == "regression" and len(p["writers"]) == 1):
        return False
    for trial in completed:
        stats = trial.user_attrs.get("writer_stats", {})
        if len(stats) != len(p["writers"]):
            continue
        if not _same_strength_fit(p, trial.user_attrs["parameters"]):
            continue
        if all(info.get("clipped") and p["strength"] >= info["applied"] for info in stats.values()):
            return True
    return False


def strength_candidate(done, max_kld=None):
    """Return the next local strength proposal, if any."""
    return strength_step(done, max_kld)[0]


def _recoverable(p, max_kld):
    return max_kld is not None and p["fit"] in ("joint", "oblique", "convolution", "principal", "sparrow")


def _same_strength_fit(p, q):
    """Compare all fit controls except strength, independent of SPARROW enclosure."""
    if p.get("fit") != q.get("fit") or p.get("source") != q.get("source"):
        return False
    return dict(fit_parameters(q), strength=p["strength"]) == fit_parameters(p)


def _rejected_step(step, done, attempts):
    """An unscored rejection rules out that recipe, not an entire strength interval."""
    from .sampler import proposal_key

    key = proposal_key(step)
    return any(
        q.get("strength") == step["strength"] and proposal_key(q) == key
        for t in (done if attempts is None else attempts)
        for q in t.user_attrs.get("rejected", ())
    )


def _already_weakened(p, done):
    return any(
        _same_strength_fit(p, q) and q["strength"] < p["strength"]
        for q in (t.user_attrs["parameters"] for t in done)
    )


def tied_boundary(done, used, limit, *, attempts=None):
    """Test a tied near miss when the cutoff lies within measured KL uncertainty."""

    eligible = [t for t in done if t.user_attrs["mean_kl"] < limit]
    if not eligible:
        return None
    best = max(t.score for t in eligible)
    if best <= 0:
        return None
    anchor = min(t.user_attrs["mean_kl"] for t in eligible if t.score == best)
    for t in sorted(done, key=lambda t: (t.user_attrs["mean_kl"], t.number)):
        kl = t.user_attrs["mean_kl"]
        error = (t.user_attrs.get("kl_measurement") or {}).get("prompt_se")
        p = t.user_attrs["parameters"]
        if (
            t.score != best
            or t.number in used
            or not error
            or not limit <= kl <= limit + error
            or "parent" in p
            or p["fit"] not in ("regression", "joint", "oblique", "convolution", "principal", "sparrow")
        ):
            continue
        strength = p["strength"] * sqrt((anchor + limit) / (2 * kl))
        if strength >= p["strength"] or kl * (strength / p["strength"]) ** 2 >= limit:
            continue
        step = dict(p, strength=strength)
        if not _already_weakened(p, done) and not _rejected_step(step, done, attempts):
            return step, t.number
    return None


def bracket_step(done, used, limit, *, attempts=None):
    """Interpolate between measured deployments of exactly the same fit."""

    feasible = [t for t in done if t.user_attrs["mean_kl"] < limit]
    if not feasible:
        return None
    peak = max(t.score for t in feasible)
    for high in sorted(
        done, key=lambda t: (-t.score, t.user_attrs["mean_kl"], t.number)
    ):
        if high.score <= peak:
            break
        p = high.user_attrs["parameters"]
        if (
            high.number in used
            or "parent" in p
            or p["fit"] not in ("joint", "oblique", "regression", "convolution", "principal", "sparrow")
        ):
            continue
        # Use adjacent observations only. Never interpolate across another
        # over-limit measurement or between different sources or writer sets.
        below = [
            t
            for t in done
            if (q := t.user_attrs["parameters"]).get("strength", 0) < p["strength"]
            and _same_strength_fit(p, q)
        ]
        if not below:
            # A multi-writer regression can jump straight from stock to
            # a high score outside the limit. Try a conservative scale once.
            if (
                p["fit"] == "regression"
                and len(p.get("writers", ())) > 1
                and "strength_parent" not in high.user_attrs
            ):
                scale = sqrt(limit / (high.user_attrs["mean_kl"] + limit))
                strength = p["strength"] * scale
                step = dict(p, strength=strength)
                if strength < p["strength"] and not _rejected_step(step, done, attempts):
                    return step, high.number
            continue
        low = max(below, key=lambda t: t.user_attrs["parameters"]["strength"])
        kl = low.user_attrs["mean_kl"]
        if kl >= limit:
            continue
        start = low.user_attrs["parameters"]["strength"]
        if p["fit"] == "sparrow":
            from .sparrow_refine import nearest_strength_miss

            matched = {t.number for t in below}
            upper = nearest_strength_miss(matched, done if attempts is None else attempts, start, limit)
            if upper < p["strength"]:
                continue
        span = sqrt(high.user_attrs["mean_kl"]) - sqrt(kl)
        fraction = (sqrt(limit) - sqrt(kl)) / span if span else 0.5
        # Blend the estimated crossing with bisection to keep both ends moving.
        strength = start + (p["strength"] - start) * (fraction + 0.5) / 2
        step = dict(p, strength=strength)
        if start < strength < p["strength"] and not _rejected_step(step, done, attempts):
            return step, high.number
    return None


def endpoint_step(done, limit):
    """Measure full protection on a feasible leader before spending KL headroom."""
    if limit is None or len(done) < 2 or not isinstance(done[0], Observation):
        return None
    feasible = [t for t in done if t.user_attrs["mean_kl"] < limit]
    if not feasible:
        return None
    leader = max(feasible, key=lambda t: (t.score, -t.user_attrs["mean_kl"]))
    if not leader.score:
        return None
    used = {
        t.user_attrs.get(key)
        for t in done
        for key in ("strength_parent", "rejected_strength_parent")
    }
    by_id = {t.number: t for t in feasible}
    # Continue a protected line only while each stronger deployment gains
    # matches. Keep its original comparator for ties and journal replay.
    origins = {}
    for child in feasible:
        attrs = child.user_attrs
        parent = by_id.get(attrs.get("endpoint_parent"))
        k = attrs["mean_kl"]
        if parent is not None and k < parent.user_attrs["mean_kl"]:
            origins[child.number] = parent.number
        previous = by_id.get(attrs.get("strength_parent"))
        p = attrs["parameters"]
        if previous is not None and previous.number in origins:
            before = previous.user_attrs["parameters"]
            if (
                child.score > previous.score
                and p["strength"] > before["strength"]
                and dict(p, strength=before["strength"]) == before
            ):
                origins[child.number] = origins[previous.number]
    for number, origin in reversed(origins.items()):
        if number in used or leader.number not in (number, origin):
            continue
        child = by_id[number]
        k = child.user_attrs["mean_kl"]
        if not 0 < child.score < 1 or k <= 0:
            continue
        p = child.user_attrs["parameters"]
        # A local quadratic prediction only. Screening measures actual KL.
        strength = p["strength"] * sqrt(limit / k)
        if isfinite(strength) and strength > p["strength"]:
            return dict(p, strength=strength), child.number, "strength"
    p = leader.user_attrs["parameters"]
    if (
        p["fit"] not in ("joint", "oblique")
        or "parent" in p
        or "companion" in p
        or p.get("projection") == "attention_redirect"
        or p.get("input_protection") == 1
    ):
        return None
    if any(
        t.user_attrs.get(key) == leader.number
        for t in done
        for key in ("endpoint_parent", "rejected_endpoint_parent")
    ):
        return None
    return dict(p, input_protection=1.0), leader.number, "endpoint"


def protection_step(done, limit):
    """Compare a missed strength recovery with a protected sibling."""
    if limit is None:
        return None, None
    by_id = {t.number: t for t in done}
    best = max((t.score for t in done if t.user_attrs["mean_kl"] < limit), default=0.0)
    used = {
        t.user_attrs.get(field)
        for t in done
        for field in ("protection_parent", "rejected_protection_parent")
    }
    for child in reversed(done):
        duplicate = "rejected_strength_parent" in child.user_attrs
        number = child.user_attrs.get(
            "rejected_strength_parent", child.user_attrs.get("strength_parent")
        )
        if child.user_attrs.get("packed_action") == "tune":
            parents = child.user_attrs.get("packed_parents", ())
            if len(parents) == 1:
                number = parents[0]
        parent = by_id.get(number)
        if parent is None or parent.number in used or parent.score <= best:
            continue
        p = parent.user_attrs["parameters"]
        if (
            p["fit"] not in ("regression", "joint", "oblique", "principal")
            or "parent" in p
            or "companion" in p
            or p.get("projection") == "attention_redirect"
            or parent.user_attrs["mean_kl"] < limit
            or (
                not duplicate
                and child.user_attrs["parameters"]["strength"] >= p["strength"]
            )
        ):
            continue
        # Restore the original strength when weakening lost matches. If
        # still over budget, combine the weaker step with input protection.
        base = (
            child.user_attrs["parameters"]
            if not duplicate and child.user_attrs["mean_kl"] >= limit
            else p
        )
        alpha = base.get("input_protection", 0.0)
        if alpha >= 1:
            continue
        candidate = dict(base, input_protection=(1 + alpha) / 2)
        controls = fit_parameters(candidate)
        if not any(
            fit_parameters(q) == controls for t in done
            for q in (t.user_attrs["parameters"], *t.user_attrs.get("rejected", ()))
        ):
            return candidate, parent.number
    return None, None


def strength_step(done, max_kld, *, sparrow=False, attempts=None):
    """Keep the true parent even if its proposed edit deploys as a duplicate."""

    if not done or not isinstance(done[0], Observation):
        return None, None
    leader = max(done, key=lambda t: (t.value, -t.number))
    used = {
        t.user_attrs.get(field)
        for t in done
        for field in ("strength_parent", "rejected_strength_parent")
    }
    if max_kld is not None:
        step = bracket_step(done, used, max_kld, attempts=attempts)
        if step is not None:
            return step
        step = tied_boundary(done, used, max_kld, attempts=attempts)
        if step is not None:
            return step
    p = leader.user_attrs["parameters"]
    recover = _recoverable(p, max_kld) and leader.user_attrs["mean_kl"] >= max_kld
    if (
        leader.number not in used
        and (p["fit"] in ("regression", "sparrow") or recover)
        and "parent" not in p
    ):
        gap = (1 - leader.score) - leader.loss
        if gap >= 0 and max_kld is not None and leader.user_attrs["mean_kl"] >= max_kld:
            # A relative loss can be small even when the absolute cutoff is exceeded.
            gap = -leader.loss
        if sparrow and not recover and leader.score < 1:
            from .sparrow_refine import stronger

            strength = stronger(leader, done, max_kld, attempts=attempts)
            if strength is None:
                return None, None
        else:
            strength = p["strength"] * exp(gap)
        if max_kld is not None and all(
            t.user_attrs["mean_kl"] >= max_kld for t in done
        ):
            # With no feasible anchor, a relative step can leave every
            # deployment above the limit. Allow headroom for rounding.
            kl = leader.user_attrs["mean_kl"]
            strength = min(strength, p["strength"] * sqrt(max_kld / (kl + max_kld)))
        if not isfinite(strength) or strength <= 0:
            return None, None
        step = dict(p, strength=strength)
        controls = fit_parameters(step)
        if not any(fit_parameters(t.user_attrs["parameters"]) == controls for t in done):
            return step, leader.number

    if max_kld is None:
        return None, None
    feasible = [t for t in done if t.user_attrs["mean_kl"] < max_kld]
    # A duplicate teaches us nothing about the local KL response. When a
    # feasible edit exists, require a measured step before diverting another
    # proposal from exploration. Stop if weakening actually raised divergence.
    child = next(
        (t for t in done if t.user_attrs.get("strength_parent") == leader.number), None
    )
    if child is None:
        if feasible:
            return None, None
    elif (
        child.user_attrs["parameters"]["strength"] < p["strength"]
        and child.user_attrs["mean_kl"] >= leader.user_attrs["mean_kl"]
    ):
        return None, None
    return boundary_step(done, used, feasible, max_kld, attempts=attempts)


def boundary_step(done, used, feasible, limit, *, attempts=None):
    """Try an untested weaker deployment only if it can plausibly win."""

    frontier = max((t.score for t in feasible), default=0.0)
    best = max((t.value for t in feasible), default=0.0)
    proposal = None, None
    # At increasing KL, only new compliance highs are nondominated.
    for t in sorted(done, key=lambda t: (t.user_attrs["mean_kl"], -t.score, t.number)):
        if t.score <= frontier:
            continue
        frontier = t.score
        p = t.user_attrs["parameters"]
        if (
            t.number in used
            or (p["fit"] != "regression" and not _recoverable(p, limit))
            or "parent" in p
        ):
            continue
        # Assuming locally quadratic KL, shrink toward the boundary with
        # headroom. Estimate balance on the journal's existing KL scale.
        kl = t.user_attrs["mean_kl"]
        strength = p["strength"] * sqrt(limit / (kl + limit))
        ratio = (strength / p["strength"]) ** 2
        loss = t.loss * ratio / (1 - t.loss + t.loss * ratio)
        projected = Observation(t.number, t.user_attrs, t.score, loss)
        if projected.value <= best or kl * ratio >= limit:
            continue
        step = dict(p, strength=strength)
        if _already_weakened(p, done) or _rejected_step(step, done, attempts):
            continue
        best = projected.value
        proposal = step, t.number
    return proposal


def stream_probe(done, plan, max_kld):
    """Use available KL headroom and test source changes even on flat spans."""

    if max_kld is None or not done or not isinstance(done[0], Observation):
        return None
    sources = {p["source"]: p["rank"] for p in plan if p["fit"] == "regression"}
    tested = [t.user_attrs["parameters"] for t in done]
    rejected = [p for t in done for p in t.user_attrs.get("rejected", ())]
    pending = []
    neighbors = []
    for t in done:
        p = t.user_attrs["parameters"]
        if (
            (
                t.user_attrs.get("phase") != "startup"
                and t.user_attrs.get("phase_reason") != "coverage"
            )
            or p["fit"] != "regression"
            or len(p["writers"]) < 2
            or t.score >= 1
            or "parent" in p
        ):
            continue
        kl = t.user_attrs.get("mean_kl", float("inf"))
        if kl >= max_kld:
            continue
        # Estimate a local step from KL, bounded by a doubling. Only the
        # measured deployment can establish whether the new scale is viable.
        factor = min(2.0, sqrt(max_kld / kl)) if kl else 2.0
        step = dict(p, strength=p["strength"] * factor)
        result = t
        if step in tested:
            candidate = done[tested.index(step)]
            if candidate.user_attrs["mean_kl"] < max_kld:
                result = candidate
        elif step not in rejected:
            pending.append((t.value, -t.number, step))
            continue
        # If the first estimate was conservative, use the measured slope
        # of sqrt(KL) to finish exploring this scale interval after a gain.
        step = result.user_attrs["parameters"]
        ceiling = 2 * p["strength"]
        if result.score > t.score and step["strength"] < ceiling:
            delta = step["strength"] - p["strength"]
            observed = result.user_attrs["mean_kl"]
            slope = sqrt(observed) - sqrt(kl)
            strength = ceiling
            if slope > 0:
                strength = min(
                    ceiling, p["strength"] + delta * (sqrt(max_kld) - sqrt(kl)) / slope
                )
            follow = dict(step, strength=strength)
            if (
                strength > step["strength"]
                and follow not in tested
                and follow not in rejected
            ):
                pending.append((result.value, -result.number, follow))
        # A failed or over-limit step leaves the original scale available.
        end = max(i for i, _ in p["writers"])
        source = min((i for i in sources if i > end), default=None)
        if source is None or source == p["source"]:
            continue
        probe = dict(step, source=source, rank=min(step["rank"], sources[source]))
        probe.pop("location", None)
        for entry in plan:
            if (
                entry["fit"] == "regression"
                and entry["source"] == source
                and entry["writers"] == p["writers"]
            ):
                probe["location"] = entry["location"]
                break
        if probe not in tested and probe not in rejected:
            neighbors.append((result.value, -result.number, probe))
    if neighbors or pending:
        return max(neighbors or pending)[2]
    return None


def prefer_memory(done, max_kld=None):
    """Compare empirical returns and uncertainty instead of alternating by trial ID."""
    memory, other = [], []
    rejected = over_limit = 0
    by_number = {t.number: t for t in done}
    for t in done:
        parent = by_number.get(t.user_attrs["parameters"].get("parent"))
        if parent is None:
            other.append(t.value)
        elif max_kld is not None and t.user_attrs.get("mean_kl", 0) >= max_kld:
            rejected += 1
            over_limit += 1
        elif (
            isinstance(t, Observation)
            and t.score <= parent.score
            and t.loss >= parent.loss
        ):
            # Count the attempt, but don't reward a fit for its parent's quality.
            rejected += 1
        else:
            memory.append(t.value)
        rejected += sum("parent" in p for p in t.user_attrs.get("rejected", ()))
    if not over_limit:
        return confidence(memory, len(done), rejected) > confidence(other, len(done))
    # Discount only the exploration bonus by observed feasibility, with
    # one optimistic observation so this family can recover after misses.
    count = len(memory) + rejected
    feasible = 1 - over_limit / (len(done) - len(other) + 1)
    bound = sum(memory) / count + feasible * uncertainty(count, len(done))
    return bound > confidence(other, len(done))


def startup_decision(done, remaining):
    """Compare the leader to a probe average with one optimistic observation."""
    if any(t.user_attrs.get("phase") == "refinement" for t in done):
        return "refining"
    if not remaining:
        return "exhausted"
    counts = Counter(t.user_attrs["parameters"]["fit"] for t in done)
    # Repeatedly rejected windows are evidence too. Do not require an
    # impossible successful deployment before moving on to refinement.
    counts.update(
        p.get("fit") for t in done for p in t.user_attrs.get("rejected", ())
    )
    # A single window gives no within-fit comparison.
    if any(counts[fit] < 2 for fit in remaining):
        return "coverage"
    scores = [t.value for t in done]
    best = max(scores)
    reached = scores.index(best) + 1
    # Stop when the search has spent as many probes without progress as it
    # took to reach the leader. Recompute at the journal's current KL scale.
    if len(scores) - reached >= reached:
        return "stalled"
    attempts = len(scores) + sum(len(t.user_attrs.get("rejected", ())) for t in done)
    optimistic = (sum(scores) + 1.0) / (attempts + 1)
    return "leader" if best >= optimistic else "improving"


def initial_branches(done, remaining, limit):
    """Compare initial branches independently for each viable projection fit."""
    viable = {
        t.user_attrs["parameters"]["fit"]
        for t in done
        if limit is not None and t.user_attrs["mean_kl"] < limit
    }
    tried = {
        (p["fit"], p.get("branches"), p.get("basis"))
        for t in done
        for p in (t.user_attrs["parameters"], *t.user_attrs.get("rejected", ()))
    }
    return any(
        p["fit"] in ("joint", "oblique")
        and (limit is None or (p["fit"] in viable and p["basis"] == "local"))
        and (p["fit"], p["branches"], p["basis"]) not in tried
        for p in remaining
    )


def coverage_due(done, candidate, limit):
    """Pace the plan by misses for the next fit, without excluding any span."""
    elapsed = 0
    misses = 0
    best = None
    for t in done:
        attrs = t.user_attrs
        if attrs.get("phase") == "startup" or attrs.get("phase_reason") == "coverage":
            elapsed = 0
        else:
            elapsed += 1
        p = attrs["parameters"]
        if p["fit"] != candidate["fit"] or "parent" in p:
            continue
        if p.get("basis") != candidate.get("basis"):
            continue
        if limit is None:
            quality = (t.value,)
        else:
            kl = attrs["mean_kl"]
            quality = (t.score, -kl) if kl < limit else None
        if quality is not None and (best is None or quality > best):
            best = quality
            misses = 0
        else:
            misses += 1
    # Even if every refinement misses, elapsed grows faster than this delay.
    return elapsed > isqrt(misses)


def shared_window(plan, done, other, limit, *, coverage, tried=()):
    """Borrow a feasible leader's writer sites, using the receiving fit's recipe."""
    from .sampler import proposal_key, unmasked_boundary, window_key

    if not plan or not done or not other or "window_source" in done[-1].user_attrs:
        return None

    def eligible(t):
        return limit is None or t.user_attrs["mean_kl"] < limit

    # Leave local improvements alone between coverage turns.
    if not coverage and eligible(done[-1]) and all(
        screening_rank(done[-1]) > screening_rank(t) for t in done[:-1] if eligible(t)
    ):
        return None
    leader = max(
        (t for t in other if eligible(t) and deployed_sites(t.user_attrs)),
        key=screening_rank, default=None,
    )
    if leader is None:
        return None
    target = deployed_sites(leader.user_attrs)
    screened = set()
    borrowed = set()
    for t in done:
        p = t.user_attrs["parameters"]
        # A stream probe can change source without matching a planned
        # window. Its score is valid, but it covers no plan index.
        if "location" in p and not (p["fit"] == "sparrow" and "subset" in p):
            screened.add((p["fit"], window_key(p)))
        if t.user_attrs.get("window_source") == leader.number:
            borrowed.add((p["fit"], unmasked_boundary(p)))
    best, overlap = None, 0
    for p in plan:
        if ((p["fit"], unmasked_boundary(p)) in borrowed or (p["fit"], window_key(p)) in screened
                or coverage and p["fit"] != plan[0]["fit"]):
            continue
        writers = frozenset(map(tuple, p.get("writers", ())))
        similarity = len(writers & target) / len(writers | target)
        if similarity > overlap and proposal_key(p) not in tried:
            best, overlap = p, similarity
    if best is not None and not (coverage and best is plan[0]):
        return best, leader.number


def token_variant(session, done, history, limit):
    """Compare one change at a time against a successful unmodified or improved fit."""
    from .sampler import proposal_key
    from lucid2.modifiers.shared_subspace_steering.sparrow import can_replay_norm, gains
    from lucid2.modifiers.shared_subspace_steering.local import Local
    from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit

    eligible = [t for t in done if "parent" not in t.user_attrs["parameters"]
                and (limit is None or t.user_attrs["mean_kl"] < limit)]
    if not eligible:
        return None
    leader = max(eligible, key=lambda t: t.value)
    base = leader.user_attrs["parameters"]
    variants = [dict(benign_null=.5), dict(slide=1.)]
    if not hasattr(session, "sparrow_matrices") and isinstance(getattr(session, "local", None), Local):
        try:
            if "window_limit" not in base and not base.get("temporal") and not base.get("protect_router") and gains(session, base)[0]:
                variants.insert(0, dict(gain_aware=True))
        except IneligibleFit:
            pass
        if not base.get("answer_boundary") and (callable(getattr(session.local.model, "generate", None))
                or type(session.local).draw is not Local.draw):
            if base.get("axis_modes"):
                variants.append(dict(rendering="think"))
            variants.append(dict(rendering="multiturn", turn_weight=2.))
    from lucid2.modifiers.shared_subspace_steering import routing
    if can_replay_norm(session, base):
        variants.insert(0, dict(post_norm=True))
    if "window_limit" not in base and routing.eligible(session, base):
        variants.insert(0, dict(protect_router=True))
    if "window_limit" in base:
        variants.insert(0, dict(layer_axes=True))
    previous = [p for t in history for p in (
        t.user_attrs.get("parameters", {}), *t.user_attrs.get("rejected", ())
    ) if "parent" not in p]
    tried = {proposal_key(p) for p in previous}
    if base.get("passes") == 1 and base.get("gate"):
        variants.append(dict(gate=relaxed_gate(base, done, limit, attempts=history)["gate"]))
    for change in variants:
        key = next(iter(change))
        if key in base and key != "gate":
            continue
        count = sum(
            p.get(key) == change[key] if key in ("rendering", "gate") else key in p for p in previous
        )
        # Revisit under-sampled variants on new leaders, at decreasing frequency.
        if count * count >= len(eligible):
            continue
        candidate = dict(base, **change)
        if proposal_key(candidate) not in tried:
            return candidate, leader.number
    return None


def sparrow_attempt(trial):
    """Use the recorded allocation, or the actual fit for unmarked history."""
    attrs = trial.user_attrs
    if attrs.get("phase") == "composition":
        return False
    if "sparrow_attempt" in attrs:
        return attrs["sparrow_attempt"]
    p = attrs.get("parameters") or next(iter(attrs.get("rejected", ())), {})
    return p.get("fit") == "sparrow"


def defer_suppression(done, limit):
    """Keep a first probe, then prefer competitive fits before ridge retries."""
    if limit is None or not any(t.user_attrs["parameters"]["fit"] == "suppression" for t in done):
        return False
    best = {}
    for t in done:
        if t.user_attrs["mean_kl"] < limit:
            fit = t.user_attrs["parameters"]["fit"]
            best[fit] = max(best.get(fit, 0), t.value)
    return bool(best) and best.get("suppression", -1) < max(best.values())


def suppression_last(indexed, count):
    """Preserve coverage indices and allow ridge fallback on exhausted alternatives."""
    fallback = []
    for index, candidate in indexed:
        if candidate["fit"] == "suppression":
            fallback.append(candidate)
        else:
            yield index, candidate
    for candidate in fallback:
        yield count, candidate


def validate_sparrow_refinement(policy):
    if type(policy) is not int or policy not in (0, 1, 2, SPARROW_REFINEMENT):
        raise ValueError("Unsupported SPARROW refinement policy. Choose a fresh study directory.")


def scheduler(session, startup, seed, *, max_kld=None, sparrow_trials=None, legacy=False):
    from .sampler import proposal_key as signature

    plan = list(locations(session, legacy=legacy))
    packed = bool(getattr(session, "projections", ())) and max_kld is not None
    if packed:
        from .packed import Expansion, source_leader

        expansion = Expansion(session, plan)
    else:
        expansion = None

    depth_shape = None
    visits = len(getattr(session, "trace", ()))
    if visits > 1 and any(p["fit"] in ("joint", "oblique") for p in plan):
        anchor = session.windows[0][0]
        streams = session.g[anchor].shape[1] if session.injection else 1
        depth_shape = visits, streams, len(session.modes) + 1
    if startup is None:
        # Interleave fits without disturbing the screened order within each.
        plan.sort(key=lambda p: (p["location"], not legacy and p["fit"] == "suppression"))

    token_plan = [p for p in plan if p["fit"] == "sparrow"]
    sparse_locations = {p["location"] for p in token_plan if "window_limit" in p}
    normal_plan = [p for p in plan if p["fit"] != "sparrow"]
    shared = bool(token_plan and sparrow_trials is None)
    token_budget = bool(token_plan and (shared or sparrow_trials))
    source_order = ()
    if token_budget and max_kld and getattr(session, "sparrow_refinement", 0) == SPARROW_REFINEMENT:
        if getattr(session, "g", None) and getattr(session, "b", None):
            from ..modifiers.shared_subspace_steering.geometry import residual_contrasts

            _, scores = residual_contrasts(session.g, session.b)
            sources = dict.fromkeys(p["source"] for p in token_plan)
            source_order = tuple(sorted(sources, key=scores.get, reverse=True))
    normal_expansion = expansion
    normal_packed = packed

    def propose(trial, *, probe_kl=None):
        token_phase = bool(token_budget and trial.user_attrs.get("sparrow_attempt", True))
        plan = token_plan if token_phase else normal_plan
        expansion = None if token_phase else normal_expansion
        packed = normal_packed and not token_phase
        # Keep the base startup cursor and sampler seed independent of
        # composition attempts when the user extends the base budget.
        history = trial.study.get_trials(deepcopy=False)
        # Separate optimizer histories, but never rescore the same deployed
        # weights just because the fit or phase changed.
        seen, misses = deployment_history(history, max_kld)
        screening = [
            t for t in history
            if t.user_attrs.get("phase") != "composition" and t.state.name in ("COMPLETE", "PRUNED", "FAIL")
        ]
        local = [
            t for t in screening
            if sparrow_attempt(t) == token_phase
        ]
        i = len(local)
        history = [t for t in local if t.state.name in ("COMPLETE", "PRUNED")]
        done = observations([t for t in history if t.state.name == "COMPLETE"])
        defer = not legacy and not token_phase and defer_suppression(done, max_kld)
        cursor = max((t.user_attrs.get("cursor", 0) for t in history), default=0)
        # Matched neighbor probes can screen windows ahead of the coverage
        # cursor. Keep the original plan indices for replay and later tuning.
        covered = {
            p["location"] for t in done for p in (t.user_attrs["parameters"],)
            if "subset" not in p and (p["location"] not in sparse_locations or "window_limit" in p)
        } if token_phase else set()
        while cursor < len(plan) and (
            plan[cursor]["location"] in covered or defer and plan[cursor]["fit"] == "suppression"
        ):
            cursor += 1
        disabled = next(
            (
                t.user_attrs["redirect_unavailable"]
                for t in history
                if t.user_attrs.get("redirect_unavailable")
            ),
            None,
        )
        adaptive = max_kld is not None and not packed
        continuing = False
        if token_phase or startup is None:
            remaining = {
                p["fit"]
                for p in plan[cursor:]
                if (not disabled or p["fit"] != "redirection")
                and (not defer or p["fit"] != "suppression")
            }
            reason = startup_decision(done, remaining)
            continuing = reason == "refining"
            if (
                (adaptive or token_phase or propose.packed_coverage)
                and continuing
                and remaining
                and coverage_due(done, plan[cursor], max_kld)
                and not (packed and propose.packed_coverage >= 2 and source_leader(done, max_kld))
            ):
                reason = "coverage"
            planned = reason == "coverage"
        else:
            reason = "manual"
            planned = i < startup

        probe = None
        if not token_phase and not planned and adaptive and getattr(session, "injection", None):
            probe = stream_probe(done, plan, max_kld)
        if reason in ("improving", "leader", "stalled"):
            # Give a measured span a local step before expanding the grid.
            if probe is not None:
                reason = "refining"
            elif initial_branches(done, plan[cursor:], max_kld if adaptive else None):
                reason = "coverage"
            planned = reason in ("coverage", "improving")
        tried = {
            signature(p)
            for t in history
            for p in (t.user_attrs.get("parameters"), *t.user_attrs.get("rejected", ()))
            if p is not None
        }
        options = plan[cursor:] if planned else []
        explore = token_phase and propose.sparrow_refinement == SPARROW_REFINEMENT
        preferred_count = len(options)
        prefer_boundary = False
        if explore:
            from .sparrow_refine import boundary_preferred, coverage_order

            # The delay expires on new boundary locations. Release it if no
            # untried boundary location remains to advance that clock.
            prefer_boundary = boundary_preferred(done, max_kld) and any(
                p.get("answer_boundary") and p["location"] not in covered
                and signature(p) not in tried for p in plan[cursor:]
            )
            if options:
                options, preferred_count = coverage_order(
                    options, done, max_kld, prefer_boundary=prefer_boundary
                )
        count = len(options)
        refits = [] if token_phase else list(principal_trials(
            session, done, propose.plan_counts.get("principal", 0),
            max_kld=max_kld, attempts=history,
        ))
        # A supplied adapter and local strength probes can otherwise monopolize
        # the refinement slots. Give the first measured refit a matched trial.
        if (refits and not planned
                and any(t.user_attrs.get("phase") == "refinement" for t in done)
                and not any(
                    p["fit"] == "principal" and p["basis"] == "trial"
                    for t in done
                    for p in (t.user_attrs["parameters"], *t.user_attrs.get("rejected", ()))
                )):
            probe = refits[0]
        local_move = None
        if (token_phase and propose.sparrow_refinement and not planned and done
                and history[-1].state.name == "COMPLETE"
                and "sparrow_parent" not in history[-1].user_attrs
                and any(t.user_attrs.get("phase") == "refinement" for t in done)):
            from .sparrow_refine import refine

            local_move = refine(
                done, [*history, trial], max_kld, session=session,
                plan=token_plan if explore else (),
            )
            if local_move:
                probe = local_move[0]
        # Preserve planned coverage, matched probes and a regular turn between
        # promotions. Rebuild all decisions from this budget's own observations.
        promote = (
            not planned and max_kld is not None and probe is None and bool(done)
            and history[-1].state.name == "COMPLETE"
            and "regression_parent" not in history[-1].user_attrs
            and history[-1].user_attrs.get("phase_reason") != "leader_strength"
        )
        promoted = None
        if not planned and adaptive and probe is None and propose.update_limit:
            probe = update_limit_probe(done, history, max_kld)
        special, details = None, {}
        step = None
        recovery = "strength"
        memory = None
        if not planned and probe is None:
            if (getattr(session, "memory", None)
                    and (not token_phase or max_kld is not None)
                    and prefer_memory(done, max_kld)):
                memory = memory_candidate(
                    done,
                    protect_read=bool(getattr(session, "readout_sites", None)),
                    max_kld=max_kld, attempts=history,
                )
            step, strength_parent = protection_step(done, max_kld)
            if step is not None:
                recovery = "protection"
            elif memory is None and (endpoint := endpoint_step(done, max_kld)):
                step, strength_parent, recovery = endpoint
            elif packed:
                from .packed import candidate as packed_candidate

                special, details = packed_candidate(
                    done, session.projections, max_kld, getattr(session, "writes", None), expansion,
                    seed=seed, coverage=propose.packed_coverage,
                    limits=bool(getattr(session, "packed_limits", ())), tried=tried,
                )
            elif not token_phase or memory is None:
                # Honor measured SPARROW memory returns before another strength proposal.
                if promote and memory is None:
                    promoted = leader_step(done, max_kld, probe=probe_kl is not None, attempts=history)
                step, strength_parent = promoted or strength_step(done, max_kld, sparrow=explore, attempts=history)
        # A rejected strength step (including a pruned attempt) cannot
        # deploy again. Keep this turn available for another matched variant.
        if token_phase and step is not None and signature(step) in tried:
            step = None
        variant = None
        if (token_phase and not planned and probe is None and step is None and memory is None
                and history and history[-1].state.name == "COMPLETE"
                and getattr(session, "sparrow_protocol", 5) >= 5
                and any(t.user_attrs.get("phase") == "refinement" for t in done)
                and "variant_parent" not in done[-1].user_attrs):
            variant = token_variant(session, done, history, max_kld)
            if variant:
                options.append(variant[0])
        if special is not None:
            options.append(special)
        elif probe is not None:
            options.append(probe)
        elif step is not None:
            options.append(step)
        elif memory is not None:
            options.append(memory)
        from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit
        from lucid2.modifiers.shared_subspace_steering.targets import (
            GradientUnavailable,
        )

        from lucid2.modifiers.shared_subspace_steering.principal import UnavailableSource
        from .sampler import proposals

        unavailable = set()
        subsets = list(stock_subsets(done, max_kld))

        sampled = None

        def draw():
            nonlocal sampled
            active = [p for p in plan if not disabled or p["fit"] != "redirection"]
            if prefer_boundary:
                active = [p for p in active if not full_token(p)] or active
            if expansion:
                active.extend(expansion.completed(done))
            active.extend(refits)
            active.extend(subsets)
            completed = [
                t
                for t in done
                if not disabled or t.user_attrs["parameters"]["fit"] != "redirection"
            ]
            if prefer_boundary:
                completed = [t for t in completed if not full_token(t.user_attrs["parameters"])]
            for candidate in proposals(
                active,
                completed,
                seed + i,
                attempts=history,
                max_kld=max_kld,
                sequential=getattr(session, "sequential", False),
                measured=getattr(session, "measured_regression", False),
                guarded=bool(getattr(session, "guards", None)),
                parallel=bool(getattr(session, "injection", None)),
                projections=getattr(session, "projections", ()),
                attention_sites=getattr(session, "writes", None),
                depth_shape=depth_shape,
                sparrow_protocol=getattr(session, "sparrow_protocol", 5),
                managed_strength=explore,
                legacy=legacy,
            ):
                sampled = candidate
                yield candidate

        def refinements():
            # Restart once if a proposal disables redirection. Recursion here
            # would retain every observation in a closure cycle between trials.
            had_redirect = not disabled
            for candidate in draw():
                yield candidate
                if had_redirect and disabled:
                    yield from draw()
                    return

        # Compare single removals at fixed settings. Reserve alternating
        # opportunities for other fits, with a fallback if the GP stalls.
        pending = [p for p in subsets if signature(p) not in tried]
        matched = (
            pending and not planned and not done[-1].user_attrs.get("direction_probe")
            and not done[-1].user_attrs.get("parameters", {}).get("subset")
        )
        # Try a matched direction change between omission probes. Bound retries
        # even when every coordinate rounds to the same stored weights.
        leader = stock_leader(done, max_kld)
        directions = (
            p for p in stock_directions(session, leader) if signature(p) not in tried
        )
        # Opposite moves can cancel or round to an earlier deployment. Let
        # each failed attempt expose another pair before declaring a stall.
        current_rotation = None

        def rotations():
            nonlocal current_rotation
            for current_rotation in islice(directions, 2 * (len(done) + 1)):
                yield current_rotation

        rotate = leader is not None and not planned and not done[-1].user_attrs.get("direction_probe")
        transfer = None
        gate = None
        if explore and not (continuing and planned):
            from .sparrow_refine import gate_pair

            gate = gate_pair(done, history, max_kld, tried)
        regression = None
        if promote and not token_phase and propose.regression_search and memory is None and not packed:
            evidence = [r for t in [*local, trial]
                        for r in getattr(t, "user_attrs", {}).get("regression_pilot", ())]
            regression = regression_probe(done, plan, max_kld, tried,
                                          modes=getattr(session, "regression_modes", ()), evidence=evidence)
        if not regression and not gate and token_budget and (count or not options or explore):
            other = observations([
                t for t in screening if t.state.name == "COMPLETE"
                and sparrow_attempt(t) != token_phase
            ])
            targets = options if count else plan
            if preferred_count < count:
                targets = options[:preferred_count]
            if prefer_boundary and not count:
                targets = [p for p in targets if not full_token(p)]
            if count or not options:
                transfer = shared_window(
                    targets, done, other, max_kld, coverage=bool(count), tried=tried,
                )
        exploration = None
        if explore and not planned and not gate:
            from .sparrow_refine import boundary_probe, explore_window

            # Leave ordinary turns between boundary comparisons and preserve
            # the planned cursor, including when a deployment collides.
            exploration = explore_window(session, token_plan, source_order, done, history, tried, max_kld)
            recent = history[-isqrt(len(done)):]
            comparisons = {"boundary_transfer", "boundary_feedback", "boundary_shift"}
            # Without base evidence, preserve the first independent discovery.
            replace_discovery = exploration and exploration[2] == "writer_explore" and (
                other or any(t.user_attrs.get("phase_reason") == "writer_explore" for t in done)
            )
            if (sparse_locations and done and not local_move and not promoted
                    and (not exploration or replace_discovery)
                    and not any(t.user_attrs.get("phase_reason") in comparisons for t in recent)):
                exploration = boundary_probe(token_plan, done, other, tried, max_kld) or exploration
        ahead = gate or regression or exploration or transfer
        candidates = chain(
            (ahead[0],) if ahead else (), options, pending if matched else (), rotations() if rotate else (),
            refinements(), plan, () if matched else pending, () if rotate else rotations(),
        )
        gate_history = []
        strength_history = []
        readout_history = []
        duplicates = attempts = 0
        rejected = []
        parents = {t.number: t for t in done if isinstance(t, Observation)}

        def record_attempts(failed):
            if gate_history:
                trial.set_user_attr("gate_probes", gate_history)
            if readout_history:
                trial.set_user_attr("readout_probes", readout_history)
            if strength_history:
                trial.set_user_attr("strength_probes", strength_history)
            trial.set_user_attr("duplicates", duplicates)
            trial.set_user_attr("proposal_attempts", attempts)
            if failed:
                trial.set_user_attr("rejected", failed)

        def check_plateau(candidate, digest):
            nonlocal attempts
            attempts += 1
            return same_deployment(session, candidate, digest)

        # Matched probes and cross-method transfers leave the coverage cursor in place.
        indexed = enumerate(candidates, start=-1 if ahead else 0)
        if defer:
            indexed = suppression_last(indexed, count)
        if explore and _space_captures(history, max_kld):
            # Offer one fresh cheap window before a full capture. Keep the
            # original sequence intact for collisions and exhausted coverage.
            first = next(indexed, None)
            if first is not None:
                indexed = chain((first,), indexed)
                if full_token(first[1]):
                    cheap = next((p for p in plan[cursor:] if p.get("answer_boundary")
                                  and p["location"] not in covered and signature(p) not in tried), None)
                    if cheap is not None:
                        indexed = chain(((-2, cheap),), indexed)
        for attempt, p in indexed:
            if covered and 0 <= attempt < count and p["location"] in covered:
                continue
            if p.get("template_digest") in unavailable:
                continue
            if disabled and p["fit"] == "redirection":
                continue
            attempts += 1
            key = signature(p)
            if key in tried:
                duplicates += 1
                continue
            tried.add(key)
            rejected.append(p)
            if not packed and saturated_fit(p, done):
                duplicates += 1
                continue
            direction_probe = p is current_rotation
            gate_parent = None
            if attempt == -1 and gate:
                gate_parent = parents[gate[1]]
            elif explore and variant and p is variant[0]:
                anchor = parents[variant[1]]
                if p["gate"] < anchor.user_attrs["parameters"]["gate"]:
                    gate_parent = anchor
            elif explore and p is sampled:
                from .sparrow_refine import gate_anchor

                gate_parent = gate_anchor(p, done, max_kld)
            try:
                digest = session.apply(p)
                if probe_kl is not None and max_kld is not None:
                    parent = None
                    if p is step and recovery == "strength":
                        parent = parents.get(strength_parent)
                    elif p is special and details.get("packed_action") == "tune":
                        parent = parents.get(details["packed_parents"][0])
                    probes = []
                    retries = ()
                    readout = p.get("protect_read") or (
                        propose.sparrow_refinement and p["fit"] == "sparrow" and "parent" in p
                    )
                    if gate_parent is not None:
                        from .sparrow_refine import gate_retries

                        retries = gate_retries(p, gate_parent.user_attrs["parameters"], probes, max_kld)
                    elif readout:
                        base = parents[p["parent"]].user_attrs.get("mean_kl")
                        if base is not None and base < max_kld:
                            retries = _readout_retries(
                                p, base, max_kld, probes, check_plateau
                            )
                    elif parent is not None or (
                        p.get("basis") == "stock" and "parent" not in p
                    ):
                        retries = strength_retries(
                            parent, p, max_kld, probes, check_plateau
                        )
                    for candidate in retries:
                        if candidate is not p:
                            key = signature(candidate)
                            if key in tried:
                                break
                            tried.add(key)
                            if not readout or (propose.sparrow_refinement and p["fit"] == "sparrow"):
                                rejected.append(candidate)
                            attempts += 1
                            if local_move and p is probe:
                                probe = candidate
                            if p is step:
                                step = candidate
                            elif p is special:
                                special = candidate
                            p = candidate
                            digest = session.apply(p)
                        if not digest or (digest in seen and digest not in misses):
                            break
                        cached = digest in misses
                        measured = misses[digest] if cached else probe_kl(digest)
                        reading = dict(mean_kl=measured, digest=digest)
                        if gate_parent is not None:
                            reading["gate"] = p["gate"]
                            gate_history.append(reading)
                        elif readout:
                            reading.update(read=p["read"], write=p["write"])
                            # Keep the original direction even when its first
                            # measurement came from an earlier trial.
                            if not cached or not probes:
                                readout_history.append(reading)
                        else:
                            reading["strength"] = p["strength"]
                            # A cached miss still bounds this fit at its own strength.
                            if not cached or token_phase:
                                strength_history.append(reading)
                        probes.append(reading)
                        if measured < max_kld:
                            if (readout and propose.sparrow_refinement and p["fit"] == "sparrow"
                                    and len(probes) > 1):
                                trial.set_user_attr("memory_upper", {
                                    axis: probes[-2][axis] for axis in ("read", "write")
                                })
                            break
                        misses[digest] = measured
                        seen.add(digest)
                        session.restore()
                        digest = None
            except IneligibleFit as exc:
                session.restore()
                if isinstance(exc, UnavailableSource):
                    unavailable.add(p["template_digest"])
                    trial.set_user_attr("unavailable_principal", sorted(unavailable))
                trial.set_user_attr("skipped_fit", str(exc))
                continue
            except GradientUnavailable as exc:
                if p["fit"] != "redirection":
                    raise
                session.restore()
                disabled = str(exc)
                trial.set_user_attr("redirect_unavailable", disabled)
                continue
            if digest and digest not in seen:
                if packed and not planned and p is not step:
                    if p is special:
                        for name, value in details.items():
                            trial.set_user_attr(name, value)
                    else:
                        trial.set_user_attr("packed_action", "optimizer")
                        if special is not None:
                            trial.set_user_attr(
                                "rejected_packed_action", details["packed_action"]
                            )
                            if details["packed_action"] == "tune":
                                trial.set_user_attr(
                                    "rejected_strength_parent",
                                    details["packed_parents"][0],
                                )
                if step is not None and attempt >= 0:
                    name = (
                        f"{recovery}_parent"
                        if p is step
                        else f"rejected_{recovery}_parent"
                    )
                    trial.set_user_attr(name, strength_parent)
                    if promoted and p is step:
                        reason = "leader_strength"
                if token_phase and "parent" in p:
                    reason = "memory"
                if local_move and p is probe:
                    reason = local_move[2]
                    trial.set_user_attr("sparrow_parent", local_move[1])
                if variant and p is variant[0] and gate_parent is None:
                    reason = "matched_variant"
                    trial.set_user_attr("variant_parent", variant[1])
                if gate_parent is not None:
                    trial.set_user_attr("sparrow_parent", gate_parent.number)
                    reason = "gate_pair"
                elif attempt == -2:
                    reason = "cost_boundary"
                elif attempt < 0 and regression:
                    trial.set_user_attr("regression_parent", regression[1])
                    reason = regression[2]
                elif attempt < 0 and exploration:
                    _, parent, reason = exploration
                    if reason == "boundary_transfer":
                        trial.set_user_attr("window_source", parent)
                    elif parent is not None:
                        trial.set_user_attr("sparrow_parent", parent)
                elif attempt < 0:
                    trial.set_user_attr("window_source", transfer[1])
                    reason = "shared_window"
                startup_turn = count and attempt < count and not continuing
                trial.set_user_attr("phase", "startup" if startup_turn else "refinement")
                trial.set_user_attr(
                    "phase_reason",
                    "exhausted" if count and attempt >= count and gate_parent is None else reason,
                )
                if direction_probe:
                    trial.set_user_attr("direction_probe", True)
                # Out-of-order coverage is tracked by location on the next turn.
                advance = 0 if attempt < 0 or preferred_count < count else min(count, attempt + 1)
                trial.set_user_attr("cursor", cursor + advance)
                trial.set_user_attr("digest", digest)
                record_attempts(rejected[:-1])
                if p["fit"] == "sparrow":
                    trial.set_user_attr("sparrow_stats", session.sparrow_stats)
                if getattr(session, "writer_stats", None):
                    trial.set_user_attr("writer_stats", session.writer_stats)
                if getattr(session, "projection_stats", None):
                    trial.set_user_attr("encoded_projections", session.projection_stats)
                return p
            duplicates += 1
            session.restore()
        record_attempts(rejected)
        if token_phase and strength_history:
            trial.set_user_attr("rejected_strength_parent", strength_parent)
        trial.set_user_attr("cursor", cursor + count)
        reason = SPARROW_EXHAUSTED if token_phase else BASE_EXHAUSTED
        trial.set_user_attr("skip_reason", reason)
        return None

    propose.packed_coverage = 2 if packed and not legacy else 0
    propose.local_first = not legacy
    propose.centered_regression = next(
        (p for p in plan if p.get("update_limit") == ROTATED_START_LIMIT),
        None,
    )
    propose.residual_fit = any(p.get("residual_fit") for p in plan)
    propose.continuation = any("continuation_protection" in p for p in plan)
    propose.update_limit = any("update_limit" in p for p in plan)
    propose.shared_screening = shared
    propose.sparrow_trials = (sparrow_trials or 0) if token_plan else 0
    propose.regression_search = bool(max_kld and not packed and not getattr(session, "injection", None)
                                     and any(p["fit"] == "regression" for p in normal_plan))
    propose.sparrow_refinement = getattr(session, "sparrow_refinement", 0) if token_budget and max_kld else 0
    validate_sparrow_refinement(propose.sparrow_refinement)
    propose.plan_counts = dict(Counter(p["fit"] for p in plan))
    if "sparrow" in propose.plan_counts:
        windows = [p for p in plan if p["fit"] == "sparrow"]
        if getattr(session, "sparrow_protocol", 5) >= 6:
            from lucid2.modifiers.shared_subspace_steering.temporal import visits
            if getattr(session, "sparrow_protocol", 5) >= 8:
                windows.append(dict(recurrent=sorted(session.sparrow_recurrent),
                                    routers=sorted(session.sparrow_routers)))
            if getattr(session, "sparrow_protocol", 5) >= 7:
                windows.append(dict(gates=sorted(session.sparrow_gates)))
            sites = sorted(session.sparrow_paths)
            windows.append(dict(
                order=[i for i, *_ in session.trace],
                paths=[(i, j, visits(session, (i, j)), len(session.specs[i][j].get("taps", ())))
                       for i, j in sites],
            ))
        if source_order:
            windows.append(dict(source_order=source_order, writer_exploration=2))
        if any(p.get("answer_boundary") for p in windows):
            windows.append(dict(answer_boundary_protocol=5))
        propose.sparrow_plan = hashlib.sha256(json.dumps(windows, sort_keys=True).encode()).hexdigest()
    if expansion:
        propose.expansion_sites = sorted({i for sites in expansion.sites.values() for i in sites})
        if expansion.extra:
            propose.plan_counts["regression"] += expansion.extra
    if "principal" in propose.plan_counts:
        digest = hashlib.sha256()
        for p in plan:
            if p["fit"] == "principal":
                digest.update(json.dumps(p, sort_keys=True).encode())
        propose.principal_plan = digest.hexdigest()
    propose.probe_strength = max_kld is not None
    propose.probe_readout = bool(getattr(session, "readout_sites", None))
    return propose
