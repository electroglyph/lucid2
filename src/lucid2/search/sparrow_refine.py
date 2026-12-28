# SPDX-License-Identifier: Apache-2.0
"""Matched SPARROW refinements derived from completed journal observations."""

from collections import Counter
from dataclasses import replace
from math import exp, isfinite, isqrt, sqrt

from .balance import (
    deployed_sites, fit_parameters, full_token, limited_writer, observations, omission_evidence, prune_pairs,
    relaxed_gate, screening_rank, writer_branches,
)
from .finalists import Finalists, select
from .sampler import proposal_key


def _capped(t):
    p = t.user_attrs["parameters"]
    if "window_limit" not in p and not (p.get("answer_boundary") and p.get("clip_feedback")):
        return False
    stats = t.user_attrs.get("writer_stats", {})
    if stats:
        active = deployed_sites(t.user_attrs)
        return bool(active) and all(
            w.get("clipped") or w.get("cap_adjusted")
            for i, j in active for w in (stats.get(f"{i}.{j}", {}),)
        )
    return (bool(p["writers"])
            and (t.user_attrs.get("sparrow_stats") or {}).get("feedback_clipped") == len(p["writers"]))


def flat_gain(t, rows, limit):
    """A matched capped gain comparison failed to improve either objective."""
    if not _capped(t) or t.user_attrs["mean_kl"] >= limit:
        return False
    p = fit_parameters(t.user_attrs["parameters"])
    for other in rows:
        if other is t or not _capped(other) or other.user_attrs["mean_kl"] >= limit:
            continue
        q = other.user_attrs["parameters"]
        if q.get("source") != p.get("source") or other.score != t.score:
            continue
        q = fit_parameters(q)
        for k in ("strength", "slide"):
            if k in q and k in p and q[k] != p[k] and dict(q, **{k: p[k]}) == p:
                if deployed_sites(t.user_attrs) != deployed_sites(other.user_attrs):
                    continue
                higher, lower = (t, other) if p[k] > q[k] else (other, t)
                if higher.user_attrs["mean_kl"] >= lower.user_attrs["mean_kl"]:
                    return True
    return False


def _bind_window(p, window, writers):
    """Keep the fit controls and record the destination catalog for replay."""
    q = dict(p, source=window["source"], location=window["location"],
             span=window["span"], writers=writers)
    for key in ("branches", "attention_group", "subset"):
        q.pop(key, None)
    for key in ("branches", "attention_group"):
        if key in window:
            q[key] = window[key]
    if writers != window["writers"]:
        q["subset"] = window["writers"]
    return q


def _window_index(windows):
    """Find overlapping windows without rescanning the catalog for each fit."""
    by_site = {}
    for index, w in enumerate(windows):
        for site in w["writers"]:
            by_site.setdefault(tuple(site), []).append(index)
    return by_site


def explore_window(session, plan, order, done, history, tried, limit):
    """Alternate independent writer discovery with matched contrast comparisons."""
    if not order or len(done) < 2:
        return None
    probes = [i for i, t in enumerate(history)
              if t.user_attrs.get("phase_reason") in ("writer_explore", "writer_neighbor", "source_compare")]
    eligible = [t for t in done if t.score > 0 and t.user_attrs["mean_kl"] < limit
                and "parent" not in t.user_attrs["parameters"]]
    leaders = sorted(eligible, key=screening_rank, reverse=True)
    # Retain ordinary refinement turns. Increase exploration when the best
    # deployed window is fully capped or progress has stalled.
    gap = len(history) - 1 - probes[-1] if probes else len(history)
    if gap < 1 or (leaders and not _capped(leaders[0]) and gap < isqrt(len(done))
                   and leaders[0] in done[-isqrt(len(done)):]):
        return None

    ranks = {source: i for i, source in enumerate(order)}
    seen = set()
    exposure = Counter()
    for t in done:
        p = t.user_attrs["parameters"]
        sites = frozenset(deployed_sites(t.user_attrs))
        if not sites or "parent" in p:
            continue
        key = sites, p["source"]
        if key not in seen:
            exposure[max(i for i, _ in sites)] += 1
            seen.add(key)

    def compare():
        from ..modifiers.shared_subspace_steering import sparrow

        # Borrow a validated enclosing window, keeping the deployed subset
        # in backfit order. Never move temporal dependencies to another path.
        # A rejection rules out one fit at a destination. Only a scored
        # comparison covers that source for every fit on the same sites.
        sources = sorted(plan, key=lambda w: (ranks[w["source"]], w["span"], len(w["writers"])))
        by_site = _window_index(sources)
        for t in leaders:
            p = t.user_attrs["parameters"]
            sites = frozenset(deployed_sites(t.user_attrs))
            if not sites or p.get("temporal") or len(sites) != len(p["writers"]):
                continue
            # Every enclosing window must contain the first retained writer.
            for index in by_site.get(tuple(p["writers"][0]), ()):
                w = sources[index]
                if (sites, w["source"]) in seen or w.get("temporal"):
                    continue
                if any(w.get(k) != p.get(k) for k in ("answer_boundary", "storage_policy")):
                    continue
                if [s for s in w["writers"] if tuple(s) in sites] != p["writers"]:
                    continue
                q = _bind_window(p, w, p["writers"])
                if proposal_key(q) in tried:
                    continue
                try:
                    sparrow.validate(session, q)
                except ValueError:
                    continue
                return q, t.number, "source_compare"

    def discover():
        # Alternate calibration rank with distance from tested endpoints.
        # Prefer compact multi-layer probes covering the available branches.
        distinct = {sites for sites, _ in seen}
        spread = sum(t.user_attrs.get("phase_reason") == "writer_explore" for t in history) % 2

        # Follow an improving discovery once, without using up a distance turn.
        previous = next((t for t in reversed(done) if t.user_attrs.get("phase_reason")
                         in ("writer_explore", "writer_neighbor")), None)
        neighbor = (previous is not None and previous.user_attrs["phase_reason"] == "writer_explore"
                    and leaders and deployed_sites(previous.user_attrs) == deployed_sites(leaders[0].user_attrs))
        center = deployed_sites(previous.user_attrs) if neighbor else set()
        boundary = bool(center and previous.user_attrs["parameters"].get("answer_boundary"))

        def shape(sites):
            end = max(i for i, _ in sites)
            return {(end - i, j) for i, j in sites}

        def shifted(sites, w):
            # Boundary and full-token windows share sites. Plan order alone
            # would always switch an ordinary leader to the boundary solve.
            return (bool(center & sites) and shape(center) == shape(sites)
                    and bool(w.get("answer_boundary")) == boundary)

        # On distance turns balance actual writer slots, token mode and
        # width. Repeated tuning at a single site earns no extra coverage.
        def family(sites, p):
            return frozenset(j for _, j in sites), bool(p.get("answer_boundary")), p.get("attention_group")

        families = Counter()
        widths = Counter()
        if spread:
            covered = set()
            for t in done:
                p = t.user_attrs["parameters"]
                sites = frozenset(deployed_sites(t.user_attrs))
                group = family(sites, p)
                if sites and "parent" not in p and (sites, group) not in covered:
                    covered.add((sites, group))
                    families[group] += 1
                    widths[len({i for i, _ in sites})] += 1

        def priority(w):
            layers = {i for i, _ in w["writers"]}
            end = max(layers)
            distance = min((abs(end - i) for i in exposure), default=0) if spread else 0
            sites = set(map(tuple, w["writers"]))
            overlap = len(center & sites) if shifted(sites, w) else 0
            if spread and not overlap:
                return (exposure[end], 0, -distance, families[family(sites, w)],
                        widths[len(layers)], ranks[w["source"]], w["location"])
            return (exposure[end], -overlap, -distance, ranks[w["source"]], len(layers) == 1,
                    len(layers), -len(w["writers"]), w["location"])

        for w in sorted(plan, key=priority):
            sites = frozenset(map(tuple, w["writers"]))
            if sites not in distinct and proposal_key(w) not in tried:
                if shifted(sites, w):
                    return w, previous.number, "writer_neighbor"
                return w, None, "writer_explore"

    if probes and history[probes[-1]].user_attrs["phase_reason"] != "source_compare":
        return compare() or discover()
    return discover() or compare()


def nearest_strength_miss(matched, attempts, low, limit):
    """Include probes from pruned attempts and fallbacks under their original parent."""
    upper = float("inf")
    for t in attempts:
        attrs = t.user_attrs
        parent = attrs.get("strength_parent", attrs.get("rejected_strength_parent"))
        if parent in matched:
            for probe in attrs.get("strength_probes", ()):
                if probe["mean_kl"] >= limit and probe["strength"] > low:
                    upper = min(upper, probe["strength"])
    return upper


def stronger(leader, done, limit, *, attempts=None, double=False):
    """Try a stronger edit only while matched measurements support it."""
    if leader.score <= 0 or flat_gain(leader, done, limit):
        return None
    p = leader.user_attrs["parameters"]
    low = p["strength"]
    key = proposal_key(p)
    matched = set()
    for t in done:
        attrs = t.user_attrs
        q = attrs["parameters"]
        if proposal_key(dict(q, strength=low)) == key:
            matched.add(t.number)
            if t.number != leader.number and (
                q["strength"] >= low or attrs["mean_kl"] < limit and t.score >= leader.score
            ):
                return None
    upper = nearest_strength_miss(matched, done if attempts is None else attempts, low, limit)
    # With quadratic KL, the fourth root targets the geometric midpoint
    # between observed KL and the ceiling. The ordinary KL probe still checks
    # the deployment and backtracks on overshoot.
    kl = leader.user_attrs["mean_kl"]
    factor = 2 if double else exp(1 - leader.score)
    if not double and kl > 0:
        factor = min(factor, sqrt(sqrt(limit / kl)))
    step = min(low * factor, low + (upper - low) / 2)
    return step if low < step < upper else None


def boundary_preferred(done, limit):
    """One vote per source and deployed writer set, independent of tuning frequency."""
    best = {}
    visited = set()
    since_full = 0
    for t in done:
        attrs = t.user_attrs
        p = attrs["parameters"]
        if "parent" in p or p.get("temporal") or p.get("rendering"):
            continue
        boundary = bool(p.get("answer_boundary"))
        loc = p["location"]
        if loc not in visited:
            visited.add(loc)
            since_full = since_full + 1 if boundary else 0
        sites = frozenset(deployed_sites(attrs))
        if not sites:
            continue
        pair = best.setdefault((p["source"], sites), {})
        quality = screening_rank(t) if attrs["mean_kl"] < limit else (-1., 0.)
        pair[boundary] = max(quality, pair.get(boundary, quality))
    losses = sum((pair[True] > pair[False]) - (pair[True] < pair[False])
                 for pair in best.values() if len(pair) == 2)
    return losses >= 2 and since_full < losses


def coverage_order(options, done, limit, *, prefer_boundary=None):
    """Return the stable coverage order and size of its non-deferred prefix."""
    best, misses, last = {}, {}, {}
    visited = set()
    for t in done:
        p = t.user_attrs["parameters"]
        if "parent" in p:
            continue
        source, loc = p["source"], p["location"]
        fresh = loc not in visited
        visited.add(loc)
        kl = t.user_attrs["mean_kl"]
        quality = t.score, -kl
        if kl < limit and t.score > 0 and quality > best.get(source, (0, 0)):
            best[source] = quality
            misses[source] = 0
        elif fresh:
            misses[source] = misses.get(source, 0) + 1
            last[source] = len(visited)
    delayed = {source for source, count in misses.items()
               if count > 1 and len(visited) - last[source] < count}
    if prefer_boundary is None:
        prefer_boundary = boundary_preferred(done, limit)
    if not delayed and not prefer_boundary:
        return options, len(options)
    # A failed deployment can expose any later window. Apply the delay to
    # the entire fallback order and to cross-method coverage probes.
    def defer(p):
        return p["source"] in delayed or (prefer_boundary and full_token(p))

    preferred = [p for p in options if not defer(p)]
    ordered = preferred + [p for p in options if defer(p)]
    return ordered, len(preferred)


def gate_pair(done, history, limit, tried):
    """Relax the gate once per source and branch on a matched feasible edit."""
    if not done or history[-1].user_attrs.get("phase_reason") == "gate_pair":
        return None

    def group(p):
        # A pruned mixed window can retain only one branch.
        return p["source"], writer_branches(p["writers"])

    tested = set()
    opened = set()
    windows = set()
    candidates = []
    for t in done:
        p = t.user_attrs["parameters"]
        if "parent" in p:
            continue
        windows.add(p["location"])
        if t.user_attrs.get("phase_reason") == "gate_pair":
            tested.add(group(p))
        if not p["gate"]:
            opened.add(proposal_key(p))
        elif t.user_attrs["mean_kl"] < limit:
            candidates.append(t)
    # Ungated optimizer samples only count if the corresponding gated
    # recipe also completed, with every other effective setting unchanged.
    if opened:
        for t in candidates:
            p = t.user_attrs["parameters"]
            if proposal_key(dict(p, gate=0.)) in opened:
                tested.add(group(p))
    # Reserve ordinary turns for coverage, other variants and local tuning.
    if len(windows) < 2 or len(tested) >= isqrt(len(windows)):
        return None
    for t in sorted(candidates, key=lambda t: (t.score == 0, -t.value, t.number)):
        p = t.user_attrs["parameters"]
        if group(p) in tested:
            continue
        candidate = relaxed_gate(p, done, limit, attempts=history)
        if proposal_key(candidate) not in tried:
            return candidate, t.number
    return None


def gate_anchor(p, done, limit):
    """Find the closest eligible gate for an otherwise identical sampled recipe."""
    key = proposal_key(p)
    closest = None
    for t in done:
        q = t.user_attrs["parameters"]
        if (q.get("source") != p.get("source") or q["gate"] <= p["gate"]
                or t.user_attrs["mean_kl"] >= limit or "parent" in q):
            continue
        if proposal_key(dict(q, gate=p["gate"])) != key:
            continue
        if closest is None or q["gate"] < closest.user_attrs["parameters"]["gate"]:
            closest = t
    return closest


def gate_retries(p, parent, probes, limit):
    """Bisect toward the eligible threshold. Stop at a repeated gate mask."""
    yield p
    while probes and probes[-1]["mean_kl"] >= limit:
        if len(probes) > 1 and probes[-1]["digest"] == probes[-2]["digest"]:
            return
        low = probes[-1]["gate"]
        gate = (low + parent["gate"]) / 2
        if not low < gate < parent["gate"]:
            return
        yield dict(p, gate=gate)


def pilot(study, rows, session, scorer, seed, limit, config):
    """Compare two families at doubling intervals using the first finalist round."""
    if not config or config.count < 2:
        return []
    rounds, remainder = divmod(len(rows), 2 * config.passes)
    if remainder or not rounds or rounds & (rounds - 1):
        return []
    valid = [t for t in rows if t.values[1] < limit and t.values[0] > 0]
    if len(valid) < 2:
        return []
    first = min(valid, key=lambda t: (-t.values[0], t.values[1], t.number))
    others = [t for t in valid if t.user_attrs["digest"] != first.user_attrs["digest"]]
    if not others:
        return []
    scores = {t.number: t.value for t in observations(valid)}
    sites = deployed_sites(first.user_attrs)
    second = max(others, key=lambda t: (deployed_sites(t.user_attrs) != sites, scores[t.number]))
    result = select(study, [first, second], session, scorer, seed, limit,
                    Finalists(2, config.passes, config.passes), pilot=True, preselected=True)
    return [{key: r[key] for key in ("trial", "matches", "draws")}
            for r in result["rounds"][0]["results"]]


def _memory(t, parent, limit):
    """Interpolate toward feasibility or vary one gain around a successful edit."""
    p = t.user_attrs["parameters"]
    kl = t.user_attrs["mean_kl"]
    if kl >= limit:
        scale = min(.9, sqrt(limit / kl))
        yield dict(p, read=p["read"] * scale, write=p["write"] * scale)
        return
    if t.value <= parent.value and t.score <= parent.score:
        return
    if upper := t.user_attrs.get("memory_upper"):
        # Narrow the bracket left by the last deployment backtrack.
        yield dict(p, read=(p["read"] + upper["read"]) / 2,
                   write=(p["write"] + upper["write"]) / 2)
    for ratio in (.5, 1.5):
        for axis in ("read", "write"):
            if p[axis] and isfinite(p[axis] * ratio):
                yield dict(p, **{axis: p[axis] * ratio})


def _subsets(t, session=None):
    p = t.user_attrs["parameters"]
    active = deployed_sites(t.user_attrs)
    if len(active) < 2:
        return
    # Preserve the original backfit order and calibration axis.
    writers = [w for w in p["writers"] if tuple(w) in active]

    def subset(kept):
        q = dict(p, writers=kept, subset=p.get("subset", p["writers"]))
        if len(kept) == 1:
            q.pop("clip_feedback", None)
        if session is not None and getattr(session, "sparrow_refinement", 0) >= 2:
            from lucid2.modifiers.shared_subspace_steering.sparrow import subset_options

            subset_options(session, q)
        return q

    layers = list(dict.fromkeys(i for i, _ in writers))
    width = len(layers) // 2
    while width:
        for start in range(0, len(layers), width):
            omit = layers[start:start + width]
            yield subset([w for w in writers if w[0] not in omit])
        if width == len(layers) // 2:
            # Keep original order for backfitting, including on noncontiguous blocks.
            if len(writers) > 2 and all(slot == 0 for _, slot in writers):
                if len(writers) >= 4:
                    yield subset(writers[::2])
                    yield subset(writers[1::2])
                for site in writers:
                    yield subset([site])
        width //= 2
    for site in writers:
        yield subset([w for w in writers if w != site])


def _matched_panels(rows, screening, measured, limit):
    """Choose a common score panel independently for each matched coordinate."""
    slides, strengths = {}, {}
    for t in rows:
        p = t.user_attrs["parameters"]
        if p["fit"] != "sparrow" or "parent" in p:
            continue
        key = proposal_key({k: v for k, v in p.items() if k not in ("slide", "strength")})
        slides.setdefault((key, p["strength"]), []).append(t)
        if t.user_attrs["mean_kl"] < limit and _capped(t):
            sites = frozenset(deployed_sites(t.user_attrs))
            strengths.setdefault((key, p.get("slide"), sites), []).append(t)

    def panels(groups):
        result = {}
        for group in groups.values():
            if len(group) < 2:
                continue
            # A KL miss informs backtracking but cannot win or receive a pilot.
            if any(r.number not in measured and r.user_attrs["mean_kl"] < limit for r in group):
                group = [screening[r.number] for r in group]
            for r in group:
                result[r.number] = r, group
        return result

    return panels(slides), panels(strengths)


def _slide(t, rows, limit):
    p = t.user_attrs["parameters"]
    if flat_gain(t, rows, limit):
        return

    def fixed(q):
        return {k: v for k, v in fit_parameters(q).items() if k != "slide"}

    controls = fixed(p)
    peers = [r for r in rows if r.number != t.number and
             r.user_attrs["parameters"].get("source") == p.get("source") and
             fixed(r.user_attrs["parameters"]) == controls]
    # A weaker third point must not make a losing slide look like a leader.
    if not peers or any(r.user_attrs["mean_kl"] < limit and screening_rank(r) > screening_rank(t)
                        for r in peers):
        return
    if "slide" not in p:
        # Recover a failed first slide without assuming the gated baseline
        # is equivalent to a constant displacement of zero.
        failed = [r.user_attrs["parameters"]["slide"] for r in peers
                  if r.user_attrs["mean_kl"] >= limit and "slide" in r.user_attrs["parameters"]]
        if failed and min(failed) > .1:
            yield dict(p, slide=max(.1, min(failed) / 2))
        return
    x = p["slide"]
    for r in sorted(peers, key=lambda r: abs(x - r.user_attrs["parameters"].get("slide", 0.))):
        y = r.user_attrs["parameters"].get("slide", 0.)
        if r.user_attrs["mean_kl"] < limit and screening_rank(r) == screening_rank(t):
            continue
        # A gated request and a constant slide are different targets. Only
        # interpolate between two measured constant displacements.
        if y:
            advance = x * sqrt(x / y)
            if .1 <= advance <= 2:
                yield dict(p, slide=advance)
            yield dict(p, slide=sqrt(x * y))
        for ratio in (sqrt(2), 1 / sqrt(2)):
            value = x * ratio
            if .1 <= value <= 2:
                yield dict(p, slide=value)


def _boundary_moves(parent, plan):
    """Compare discovered branches and individual controls on the retained layers."""
    from ..modifiers.shared_subspace_steering import DEFAULT_UPDATE_LIMIT, MAX_UPDATE_LIMIT

    p = parent.user_attrs["parameters"]
    # A pruned window can have a downstream source. Keep that contrast
    # and the same layer omissions when adding the complementary branch.
    branches = writer_branches(p["writers"])
    if len(branches) == 1:
        layers = {i for i, _ in p["writers"]}
        for window in plan:
            if (window.get("branches") != "mixed" or "window_limit" not in window
                    or not window.get("answer_boundary")
                    or any(window.get(k) != p.get(k) for k in ("source", "span", "storage_policy"))):
                continue
            # Slot zero is attention. Keep omitted feed-forward sites out
            # even if another output on their layer survived pruning.
            add_attention = "feed_forward" in branches
            writers = [w for w in window["writers"] if w[0] in layers
                       and (w in p["writers"] or (w[1] == 0) == add_attention)]
            if len(writers) <= len(p["writers"]) or [w for w in writers if w in p["writers"]] != p["writers"]:
                continue
            yield "boundary_mixed", _bind_window(p, window, writers)
            break

    newest = max(i for i, _ in p["writers"])
    if newest != p["source"]:
        # Omitting a writer can leave the contrast measured downstream.
        # Only re-anchor to a window independently discovered for these sites.
        for window in plan:
            if (window.get("source") == newest and window.get("writers") == p["writers"]
                    and "window_limit" in window and window.get("answer_boundary")
                    and window.get("storage_policy") == p.get("storage_policy")):
                yield "boundary_source", _bind_window(p, window, p["writers"])
                break

    # In a capped solve, strength can leave the first deployed update
    # unchanged. Probe the cap itself and the active columns independently.
    cap = min(MAX_UPDATE_LIMIT, len(p["writers"]) * DEFAULT_UPDATE_LIMIT)
    budget = min(p["window_limit"], cap)
    for field, base, maximum, ratios in (
        ("window_limit", budget, cap, (1 / sqrt(2), sqrt(2))),
        ("column_fraction", p["column_fraction"], 1., (sqrt(2), 1 / sqrt(2))),
    ):
        for ratio in ratios:
            value = min(maximum, max(.01, base * ratio))
            if value != base:
                yield field, dict(p, **{field: value})


def _boundary_parent(rows, measured, limit):
    eligible = [t for t in rows if t.score > 0 and t.user_attrs["mean_kl"] < limit
                and "parent" not in t.user_attrs["parameters"]]
    paired = [t for t in eligible if t.number in measured]
    if not eligible:
        return None
    # Give the strongest repeatable edit a matched comparison, independently
    # of the balance ranking used for ordinary optimizer turns.
    best = min(paired or eligible, key=lambda t: (-t.score, t.user_attrs["mean_kl"], t.number))
    attrs = best.user_attrs
    if "window_limit" not in attrs["parameters"]:
        return None
    if attrs.get("writer_stats"):
        return best if limited_writer(attrs) else None
    if (attrs.get("sparrow_stats") or {}).get("feedback_clipped"):
        return best
    return None


def _recover_pruning(done, limit, tried):
    """Probe each axis separately, retaining the pruned recipe and contrast."""
    from ..modifiers.shared_subspace_steering import DEFAULT_UPDATE_LIMIT

    for parent, child, _ in sorted(prune_pairs(done, limit),
                                   key=lambda pair: (-pair[1].score, pair[1].user_attrs["mean_kl"])):
        old, new = parent.user_attrs["mean_kl"], child.user_attrs["mean_kl"]
        if child.score <= parent.score or not old < new < limit:
            continue
        p = child.user_attrs["parameters"]
        # Halfway in log gain to the parent's KL under quadratic scaling.
        ratio = (old / new) ** .25 if old else 1 / sqrt(2)
        for axis in ("window_limit", "strength"):
            if axis not in p:
                continue
            start = p[axis]
            if axis == "window_limit":
                start = min(start, len(p["writers"]) * DEFAULT_UPDATE_LIMIT)
            q = dict(p, **{axis: start * ratio})
            if proposal_key(q) not in tried:
                return q, child.number, "prune_" + axis


def _ordered_subsets(t, session, votes, *, require_evidence=False):
    active = deployed_sites(t.user_attrs)
    options = []
    has_loss = False
    for q in _subsets(t, session):
        removed = frozenset(active.difference(map(tuple, q["writers"])))
        has_loss |= votes[removed] < 0
        if votes[removed] > -2:
            options.append((votes[removed], q))
    for score, q in sorted(options, key=lambda pair: -pair[0]):
        # A spent or invalid winning omission cannot promote the next
        # arbitrary subset. A neutral move can still avoid a measured loss.
        if not require_evidence or score > 0 or (score == 0 and has_loss):
            yield q


def refine(done, history, limit, *, session=None, plan=()):
    """Alternate matched moves with ordinary sampling, skipping attempted recipes."""
    if not done or limit is None:
        return None
    measured = {r["trial"]: r["matches"] / r["draws"] for t in history
                for r in t.user_attrs.get("sparrow_pilot", ())}
    rows = [replace(t, score=measured.get(t.number, t.score)) for t in done]
    by_id = {t.number: t for t in rows}
    screening = {t.number: t for t in done}
    tried = {proposal_key(p) for t in history for p in (
        t.user_attrs.get("parameters"), *t.user_attrs.get("rejected", ())) if p}
    if recovery := _recover_pruning(done, limit, tried):
        return recovery
    votes = omission_evidence(done, limit)
    visits = Counter(t.user_attrs.get("sparrow_parent") for t in history)
    counts = Counter(t.user_attrs.get("phase_reason") for t in history)
    # On equal counts, try the matched boundary probes first. Each
    # successful comparison then leaves room for other move types.
    groups = {}
    if plan and (parent := _boundary_parent(rows, measured, limit)):
        for kind, candidate in _boundary_moves(parent, plan):
            groups.setdefault(kind, []).append((parent, (candidate,)))

    groups.update(memory_gain=[], slide_step=[], writer_prune=[], pass_compare=[])

    def priority(t):
        # Discount repeatedly visited parents without forcing a sweep of weak fits.
        return -t.value / sqrt(1 + visits[t.number] / sqrt(len(rows))), t.number

    slides, strengths = _matched_panels(rows, screening, measured, limit)

    for t in sorted(rows, key=priority):
        p = t.user_attrs["parameters"]
        if p["fit"] != "sparrow":
            continue
        if "parent" in p:
            panel = by_id if t.number in measured and p["parent"] in measured else screening
            child, parent = panel[t.number], panel.get(p["parent"])
            if (parent and parent.user_attrs["mean_kl"] < limit and child.score > 0
                    and child.score >= parent.score and (session is None or getattr(session, "memory", None))):
                groups["memory_gain"].append((child, _memory(child, parent, limit)))
        elif t.user_attrs["mean_kl"] < limit:
            if t.number in slides:
                anchor, peers = slides[t.number]
                plateau = strengths.get(t.number)
                if anchor.score > 0 and not (plateau and flat_gain(*plateau, limit)):
                    groups["slide_step"].append((anchor, _slide(anchor, peers, limit)))
            if t.score > 0:
                groups["writer_prune"].append((t, _ordered_subsets(t, session, votes)))
                if full_token(p) and p.get("passes") in (1, 2) and len(deployed_sites(t.user_attrs)) > 1:
                    groups["pass_compare"].append((t, (dict(p, passes=3 - p["passes"]),)))

    # Only a fresh leader with relevant omission evidence gets an early
    # pruning turn. If it has no viable subset, keep the normal rotation.
    order = [(kind, groups[kind]) for kind in sorted(groups, key=counts.__getitem__)]
    if (votes and groups["writer_prune"] and groups["pass_compare"]
            and counts["writer_prune"] > counts["pass_compare"]):
        leader = groups["writer_prune"][0][0]
        if not visits[leader.number]:
            moves = _ordered_subsets(leader, session, votes, require_evidence=True)
            index = next(i for i, (kind, _) in enumerate(order) if kind == "pass_compare")
            order.insert(index, ("writer_prune", [(leader, moves)]))
    for kind, parents in order:
        for t, moves in parents:
            for q in moves:
                if proposal_key(q) in tried:
                    continue
                if session is not None and kind in ("writer_prune", "pass_compare"):
                    from lucid2.modifiers.shared_subspace_steering import sparrow

                    try:
                        sparrow.validate(session, q)
                    except ValueError:
                        # A subset can lose a required router, filter or stream.
                        continue
                return q, t.number, kind
    return None


def boundary_probe(plan, done, other, tried, limit):
    """Compare adjacent windows or seed an unmasked solve on measured sites."""
    windows = [w for w in plan if w.get("answer_boundary") and "window_limit" in w
               and len(w["writers"]) > 1 and not w.get("temporal")]
    if not windows:
        return None

    by_site = _window_index(windows)
    available = by_site.keys()

    def eligible(rows):
        return (t for t in rows if t.score > 0 and t.user_attrs["mean_kl"] < limit
                and "parent" not in t.user_attrs["parameters"]
                and not available.isdisjoint(deployed_sites(t.user_attrs)))

    local = max(eligible(done), key=screening_rank, default=None)
    donors = sorted(eligible(other), key=screening_rank, reverse=True)
    donor = donors[0] if donors else None

    # Use the receiving catalog for geometry. Never transplant another
    # fit's directions, clipping policy or unsupported writer combinations.
    def seeds(anchor):
        sites = deployed_sites(anchor.user_attrs)

        # Keep catalog order for ties even when site iteration order changes.
        overlaps = Counter(i for site in sites for i in by_site.get(site, ()))
        representatives = {}
        for i in sorted(overlaps):
            w = windows[i]
            score = overlaps[i] / (len(sites) + len(w["writers"]) - overlaps[i])
            family = w.get("branches"), w.get("attention_group")
            if score > representatives.get(family, (0,))[0]:
                representatives[family] = score, i
        ranked = sorted(representatives.values(), key=lambda pair: (-pair[0], pair[1]))
        for _, index in ranked:
            q = dict(windows[index], reference_weight=1., ridge=.01, clip_feedback=True, strength=1.)
            for key in ("window_limit", "column_fraction", "layer_axes"):
                q.pop(key, None)
            yield q

    completed = {proposal_key(t.user_attrs["parameters"]) for t in done}

    def seed(anchor, reason):
        for q in seeds(anchor):
            key = proposal_key(q)
            if key not in tried:
                return q, anchor.number, reason
            if key in completed or reason == "boundary_transfer":
                break

    if donor and (not local or screening_rank(donor) > screening_rank(local)):
        transfer = seed(donor, "boundary_transfer")
        if transfer:
            return transfer
    if local and (len(done) == 1 or any(t.score < local.score for t in done)):
        p = local.user_attrs["parameters"]
        # Only move intact windows. Router and normalization support can
        # differ even across adjacent blocks.
        if p.get("answer_boundary") and not any(
            k in p for k in ("subset", "protect_router", "post_norm", "companion")
        ):
            for w in windows:
                delta = w["source"] - p["source"]
                if abs(delta) != 1 or any(w.get(k) != p.get(k) for k in (
                    "span", "branches", "attention_group", "storage_policy", "stream_probe"
                )):
                    continue
                if w["writers"] != [[i + delta, j] for i, j in p["writers"]]:
                    continue
                q = dict(p, source=w["source"], writers=w["writers"], location=w["location"])
                if proposal_key(q) not in tried:
                    return q, local.number, "boundary_shift"

        feedback = seed(local, "boundary_feedback")
        if feedback:
            return feedback
    if donor:
        # Rejections provide no screening evidence. Try another competitive
        # donor only if every representative of the previous one failed.
        seen = set()
        for anchor in donors:
            if anchor is not donor and local and screening_rank(anchor) <= screening_rank(local):
                break
            sites = frozenset(deployed_sites(anchor.user_attrs))
            if sites in seen:
                continue
            seen.add(sites)
            measured = False
            for q in seeds(anchor):
                key = proposal_key(q)
                if key not in tried:
                    return q, anchor.number, "boundary_transfer"
                measured |= key in completed
            if measured:
                break
        return None
    # A SPARROW-only run can have no signal until the first unmasked solve.
    # Give flat histories one comparison on a measured, feasible sparse window.
    if not any(p.get("answer_boundary") and p.get("clip_feedback")
               for t in done for p in (t.user_attrs["parameters"],)):
        for t in done:
            p = t.user_attrs["parameters"]
            if ("window_limit" in p and "parent" not in p and t.user_attrs["mean_kl"] < limit
                    and not available.isdisjoint(deployed_sites(t.user_attrs))):
                return seed(t, "boundary_feedback")
    return None
