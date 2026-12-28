# SPDX-License-Identifier: Apache-2.0
"""Journal-driven comparisons for the packed regression backend."""

from collections import Counter, defaultdict
from itertools import combinations, zip_longest
from math import exp, isqrt, isclose, isfinite, sqrt
from random import Random
from statistics import median

from ..modifiers.shared_subspace_steering import PACKED_LIMITS
from .balance import confidence, deployed_sites, screening_rank
from .sampler import proposal_key, window_projections


def _params(t):
    return t.user_attrs["parameters"]


def _kl(t):
    return t.user_attrs["mean_kl"]


def _value(t, limit):
    """Proposal priority only. Near misses still carry evidence."""
    return t.score * limit / max(limit, _kl(t))


def _seen(done):
    return {
        proposal_key(p)
        for t in done
        for p in (_params(t), *t.user_attrs.get("rejected", ()))
    }


def combine(done, limit):
    """Seek extra matched rows from two nonoverlapping single edits."""
    singles = []
    used = set()
    for t in done:
        if len(t.user_attrs.get("packed_parents", ())) == 2:
            used.add(tuple(t.user_attrs["packed_parents"]))
        p = _params(t)
        hits = set(t.user_attrs.get("hit_indices", ()))
        if p.get("fit", "regression") == "regression" and "companion" not in p and hits:
            layers = [i for i, _ in p["writers"]]
            singles.append((t, hits, min(layers), max(layers)))
    seen = _seen(done)
    best = result = None
    for (a, x, lo, hi), (b, y, start, end) in combinations(singles, 2):
        if not (hi < start or end < lo) or (a.number, b.number) in used:
            continue
        extra = min(len(x - y), len(y - x))
        if not extra:
            continue
        # Combined KL is measured on the deployed edit, never assumed additive.
        priority = (
            len(x | y),
            extra,
            _value(a, limit) + _value(b, limit),
            -max(_kl(a), _kl(b)),
        )
        if best is None or priority > best:
            p = dict(_params(a), companion=_params(b))
            if proposal_key(p) not in seen:
                best, result = priority, (p, [a.number, b.number])
    return result


def _strengths(p):
    return (p["strength"],) + (
        (p["companion"]["strength"],) if "companion" in p else ()
    )


def _family(p):
    base = dict(p)
    base.pop("strength")
    if "companion" in base:
        base["companion"] = dict(base["companion"])
        base["companion"].pop("strength")
    return proposal_key(base)


def _extrapolate(family, leader, limit):
    start = _strengths(_params(leader))
    kl = _kl(leader)
    visits = Counter()
    parents = {t.number: t for t in family}
    for t in family:
        ids = t.user_attrs.get("packed_parents", ())
        if len(ids) != 1 or ids[0] not in parents:
            continue
        before = _strengths(_params(parents[ids[0]]))
        after = _strengths(_params(t))
        visits.update(
            i for i, pair in enumerate(zip(before, after)) if pair[0] != pair[1]
        )
    axes = sorted(range(len(start)), key=lambda i: visits[i])
    # Try both windows together on a KL miss. If the packed result doesn't
    # improve, the seen set advances us to independent component probes.
    shrink = exp(-leader.loss)
    if kl >= limit:
        factors = [sqrt(limit / kl), shrink]
    else:
        grow = exp(1 - leader.score)
        factors = [min(grow, sqrt(limit / kl)) if kl else grow, shrink]
    for factor in factors:
        joint = tuple(v * factor for v in start)
        if kl >= limit:
            yield joint
        for i in axes:
            yield tuple(v if j != i else joint[j] for j, v in enumerate(start))
        if kl < limit:
            yield joint


def tune(done, limit, *, coverage=True):
    families = defaultdict(list)
    for t in done:
        families[_family(_params(t))].append(t)
    seen = _seen(done)
    deltas = [
        abs(_value(b, limit) - _value(a, limit))
        for f in families.values()
        for a, b in zip(f, f[1:])
    ]
    uncertainty = median(deltas) if deltas else 0.0

    def priority(family):
        scores = [_value(t, limit) for t in family]
        gain = scores[-1] - scores[0]
        priority = (sum(scores) + gain) / len(scores) + uncertainty / sqrt(len(scores))
        if coverage:
            # A flat family can retain the highest mean indefinitely. Discount
            # retries after its best result, including ties at identical KL.
            best = max(range(len(scores)), key=lambda i: (scores[i], -_kl(family[i])))
            stale = len(scores) - best - 1
            if stale > isqrt(len(scores)):
                priority /= sqrt(1 + stale - isqrt(len(scores)))
        return priority

    for family in sorted(families.values(), key=priority, reverse=True):
        leader = max(family, key=lambda t: (t.score, -_kl(t)))
        if not leader.score:
            continue
        for values, parent in _probes(family, leader, limit):
            if not all(isfinite(v) and v > 0 for v in values):
                continue
            p = dict(_params(parent), strength=values[0])
            if len(values) == 2:
                p["companion"] = dict(p["companion"], strength=values[1])
            if proposal_key(p) not in seen:
                return p, [parent.number]


def _steps(family, leader, limit):
    yield from (values for values, _ in _probes(family, leader, limit))


def _probes(family, leader, limit):
    if _kl(leader) >= limit:
        measured = {_strengths(_params(t)): t for t in family}
        safe = [t for t in family if _kl(t) < limit]
        for t in sorted(safe, key=lambda r: (-r.score, -_kl(r))):
            low = _strengths(_params(t))
            high = _strengths(_params(leader))
            if low == high or not all(a <= b for a, b in zip(low, high)):
                continue
            # Keep both window strengths on the same line. A measurement
            # that changed only one axis cannot bound a joint rescaling.
            axis = next(i for i, (a, b) in enumerate(zip(low, high)) if a < b)
            for point in measured:
                if not low[axis] < point[axis] < high[axis]:
                    continue
                fraction = (point[axis] - low[axis]) / (high[axis] - low[axis])
                if all(
                    isclose(v, a + fraction * (b - a))
                    for v, a, b in zip(point, low, high)
                ):
                    if _kl(measured[point]) < limit:
                        low = point
                    else:
                        high = point
            yield tuple((a + b) / 2 for a, b in zip(low, high)), measured[high]
    for values in _extrapolate(family, leader, limit):
        yield values, leader


def _projection_window(p):
    # Strength retries and changes in the winning projection should not
    # reset coverage for the same fit, source and deployed writer set.
    return p["fit"], p.get("source"), tuple(sorted(map(tuple, p.get("writers", ()))))


def compare_projection(done, methods, limit, *, attention_sites=None, seed=0):
    """Compare methods at fixed settings across promising writer windows."""
    singles = [t for t in done if "companion" not in _params(t)]
    seen = _seen(done)
    coverage = defaultdict(set)
    rewards = defaultdict(dict)
    counts = Counter()
    for t in done:
        for p in (_params(t), *t.user_attrs.get("rejected", ())):
            if "companion" not in p:
                coverage[_projection_window(p)].add(p.get("projection", "stochastic"))
    for t in singles:
        p = _params(t)
        fit = p["fit"]
        counts[fit] += 1
        method = p.get("projection", "stochastic")
        scores = rewards[fit, method]
        scores[t.number] = t.score if _kl(t) < limit else 0.0
        for parent in t.user_attrs.get("packed_parents", ()):
            if parent in scores:
                scores[parent] = max(scores[parent], scores[t.number])

    # Keep measured method priorities, breaking ties reproducibly without
    # favoring whichever method happened to be registered first.
    order = sorted(methods)
    Random(seed).shuffle(order)

    def priority(t):
        tried = coverage[_projection_window(_params(t))]
        return _value(t, limit) / sqrt(len(tried))

    for t in sorted(singles, key=priority, reverse=True):
        if not t.score:
            continue
        base = _params(t)
        fit = base["fit"]
        tried = coverage[_projection_window(base)]
        choices = window_projections(order, base, attention_sites)

        def method_priority(method, fit=fit, tried=tried):
            scores = rewards[fit, method].values()
            return method not in tried, confidence(list(scores), counts[fit])

        for method in sorted(choices, key=method_priority, reverse=True):
            if method == "attention_redirect" and (base.get("input_protection") or base.get("continuation_protection")):
                continue
            if method == base.get("projection", "stochastic"):
                continue
            p = dict(base, projection=method)
            if proposal_key(p) not in seen:
                return p, [t.number]


class Expansion:
    """Index calibrated suffixes without adding them to planned startup."""

    def __init__(self, session, plan):
        inputs = getattr(session, "x", {})
        layers = sorted(i for i in getattr(session, "writers", {}) if (i, 0) in inputs)
        self.sites = {}
        self.locations = {}
        regression = [p for p in plan if p["fit"] == "regression"]
        self.offset = len(regression)
        for p in regression:
            source = p["source"]
            if source not in layers or p["writers"][-1] != [source, 0]:
                continue
            if source not in self.sites:
                self.sites[source] = layers[: layers.index(source) + 1]
            size = len(p["writers"])
            if self.matches(p):
                self.locations[source, size] = p["location"]
        self.extra = 0
        for source, sites in sorted(self.sites.items()):
            for size in range(2, len(sites) + 1):
                if (source, size) not in self.locations:
                    self.locations[source, size] = self.offset + self.extra
                    self.extra += 1

    def matches(self, p):
        if p["fit"] != "regression" or "parent" in p or "companion" in p:
            return False
        sites = self.sites.get(p["source"], ())
        return bool(sites) and p["writers"] == [
            [i, 0] for i in sites[-len(p["writers"]) :]
        ]

    @staticmethod
    def settings(p):
        # Ignore width-dependent coordinates and normalize single-site defaults.
        settings = {"decay": 1.0, "edge": 1.0}
        settings.update(
            {k: v for k, v in p.items() if k not in ("writers", "location", "center")}
        )
        return proposal_key(settings)

    def propose(self, done, limit):
        measured = defaultdict(set)
        eligible = []
        for t in done:
            for p in (_params(t), *t.user_attrs.get("rejected", ())):
                if self.matches(p):
                    measured[self.settings(p)].add(len(p["writers"]))
            if t.score and _kl(t) < limit and self.matches(_params(t)):
                eligible.append(t)
        for t in sorted(eligible, key=lambda t: t.value, reverse=True):
            p = _params(t)
            source = p["source"]
            sites = self.sites[source]
            size = len(p["writers"])
            # Double the span until a wider attempt bounds the next step.
            # A failed or duplicate deployment also closes that boundary.
            higher = [n for n in measured[self.settings(p)] if n > size]
            width = (size + min(higher)) // 2 if higher else min(2 * size, len(sites))
            if width <= size:
                continue
            layers = sites[-width:]
            center = min(layers, key=lambda i: abs(2 * i - layers[0] - layers[-1]))
            return dict(
                p,
                writers=[[i, 0] for i in layers],
                center=center,
                decay=p.get("decay", 1.0),
                edge=p.get("edge", 1.0),
                location=self.locations[source, width],
            ), [t.number]

    def shift(self, done, methods, limit, attention_sites, *, coverage=2):
        """Compare a stalled leader across nearby calibrated sources."""
        leaders = [(i, t) for i, t in enumerate(done)
                   if t.score and _kl(t) < limit and self.matches(_params(t))]
        if not leaders or len(self.sites) < 2:
            return
        leaders.sort(key=lambda item: (-item[1].score, _kl(item[1])))
        # Space out probes as evidence grows. A new best or a failed transfer
        # gives the other actions another opportunity before probing again.
        delay = 1 + isqrt(len(done) - 1)
        if leaders[0][0] + delay >= len(done) or any(
            "source" in (t.user_attrs.get("packed_action"), t.user_attrs.get("rejected_packed_action"))
            for t in done[-delay:]
        ):
            return
        measured = set()
        for t in done:
            for p in (_params(t), *t.user_attrs.get("rejected", ())):
                if self.matches(p):
                    measured.add((p["source"], len(p["writers"]), p.get("projection", "stochastic")))
        checked = set()
        for _, parent in leaders:
            p = _params(parent)
            width = len(p["writers"])
            method = p.get("projection", "stochastic")
            if (width, method) in checked:
                continue
            checked.add((width, method))
            # An endpoint that already spans the whole prefix can never
            # move earlier at fixed width. Prefer an exact match at equal
            # distance, then use the largest available calibrated suffix.
            def distance(s):
                return abs(s - p["source"]), len(self.sites[s]) < width, s

            for source in sorted(self.sites, key=distance):
                sites = self.sites[source]
                size = min(width, len(sites)) if coverage >= 2 else width
                location = self.locations.get((source, size))
                if location is None or (source, size, method) in measured:
                    continue
                layers = sites[-size:]
                center = min(layers, key=lambda i: abs(2 * i - layers[0] - layers[-1]))
                shifted = dict(p, source=source, location=location, center=center,
                               writers=[[i, 0] for i in layers])
                if method in window_projections(methods, shifted, attention_sites):
                    return shifted, [parent.number]

    def completed(self, done):
        """Make measured extensions available for ordinary optimizer revisits."""
        seen = set()
        for t in done:
            p = _params(t)
            if not self.matches(p):
                continue
            location = p["location"]
            if location >= self.offset and location not in seen:
                seen.add(location)
                yield {
                    k: p[k]
                    for k in (
                        "fit",
                        "source",
                        "writers",
                        "location",
                        "center",
                        "edge",
                        "decay",
                    )
                }


def source_leader(done, limit):
    """Give a new compliance high under the KL ceiling one matched local test."""
    return bool(done and done[-1].user_attrs.get("packed_action") == "source"
                and _kl(done[-1]) < limit and done[-1].score > 0
                and all(t.score < done[-1].score for t in done[:-1] if _kl(t) < limit))


def compare_limit(done, limit):
    """Bracket the ceiling on a saturated single, holding the entire fit fixed."""
    seen = _seen(done)
    families = defaultdict(list)
    for t in done:
        p = _params(t)
        if "companion" in p or p["fit"] not in ("regression", "joint", "oblique"):
            continue
        family = proposal_key(dict(p, packed_limit=PACKED_LIMITS[0]))
        if t.score and _kl(t) < limit:
            families[family].append(t)

    leaders = (max(group, key=screening_rank) for group in families.values())
    for parent in sorted(leaders, key=screening_rank, reverse=True):
        p = _params(parent)
        cap = p.get("packed_limit", PACKED_LIMITS[0])
        if not any(
            not w.get("skipped") and w.get("deployed_relative_norm", 0) >= .9 * cap
            for w in parent.user_attrs.get("writer_stats", {}).values()
        ):
            continue
        # Start halfway to the maximum. A worse, duplicate or over-KL
        # probe leaves its parent in charge of the smaller interval.
        index = PACKED_LIMITS.index(cap)
        for high in range(index + 1, len(PACKED_LIMITS) + 1):
            if high == len(PACKED_LIMITS) or proposal_key(
                dict(p, packed_limit=PACKED_LIMITS[high])
            ) in seen:
                break
        if high > index + 1:
            return dict(p, packed_limit=PACKED_LIMITS[(index + high) // 2]), [parent.number]


def _writer_groups(active):
    """Partition contiguous runs at successively finer scales, starting at the exit."""
    layers = sorted({i for i, _ in active}, reverse=True)
    width = isqrt(len(layers))
    while width >= 2:
        group = []
        for i in layers:
            if group and (group[-1] != i + 1 or len(group) == width):
                if len(group) > 1:
                    yield group
                group = []
            group.append(i)
        if len(group) > 1:
            yield group
        width //= 2


def compare_writers(done, limit, attention_sites=None, *, tried=()):
    """Refine eligible singles in screening order, preserving the journal's site order."""
    seen = _seen(done).union(tried)
    windows = {}
    parents = []
    for t in done:
        p = _params(t)
        if (p["fit"] not in ("joint", "oblique", "regression")
                or "companion" in p or "parent" in p):
            continue
        # A location is fit-local. Its original window precedes any omissions,
        # including when a later strength or projection comparison inherits them.
        key = p["fit"], p["location"], p.get("source")
        original = windows.setdefault(key, list(map(tuple, p["writers"])))
        if t.score and _kl(t) < limit:
            parents.append((t, original))

    for t, original in sorted(parents, key=lambda pair: screening_rank(pair[0]), reverse=True):
        p = _params(t)
        retained = set(map(tuple, p["writers"]))
        active = deployed_sites(t.user_attrs)
        if not active or not retained.issubset(original):
            continue
        omitted = [site for site in original if site not in retained]
        # Reopen gaps from the boundary and also probe the adjacent retained sites.
        def distance(site):
            return min((abs(site[0] - i) for i, _ in omitted), default=0)

        singles = sorted(active, key=lambda s: (distance(s), -s[0], -s[1]))
        groups = (retained - {s for s in active if s[0] in layers}
                  for layers in _writer_groups(active))
        removals = (retained - {s} for s in singles)
        restores = (retained | {s} for s in omitted)
        moves = (restores, removals, groups) if omitted else (groups, removals)
        for batch in zip_longest(*moves):
            for sites in batch:
                if not sites or not sites.intersection(active):
                    continue
                if "center" in p and not any(i == p["center"] for i, _ in sites):
                    continue
                if (p.get("projection") == "attention_redirect" and attention_sites is not None
                        and not any(i in attention_sites for i, _ in sites)):
                    continue
                q = dict(p, writers=[list(s) for s in original if s in sites])
                if proposal_key(q) not in seen:
                    return q, [t.number]


def candidate(done, methods, limit, attention_sites=None, expansion=None, *, seed=0, coverage=2, limits=False, tried=()):
    """Compete with independent GP proposals using observed returns."""
    # Test whether a new leader transfers to a wider span before global
    # action history can bury it. Expansion itself cannot chain this bonus.
    if expansion and len(done) > 1:
        latest = done[-1]
        if coverage >= 2 and source_leader(done, limit) and expansion.matches(_params(latest)):
            # Median-normalized KL can bury a new compliance high even
            # when it is far below the limit. Keep final ranking unchanged.
            result = tune([latest], limit)
            if result and proposal_key(result[0]) not in _seen(done):
                return result[0], dict(packed_action="tune", packed_parents=result[1])
        if (
            latest.user_attrs.get("packed_action") in ("projection", "tune")
            and latest.score > 0
            and _kl(latest) < limit
            and expansion.matches(_params(latest))
            and all(t.value < latest.value for t in done[:-1] if _kl(t) < limit)
        ):
            result = expansion.propose(done, limit)
            if result and result[1] == [latest.number]:
                return result[0], dict(packed_action="expand", packed_parents=result[1])

    if expansion and coverage:
        shifted = expansion.shift(done, methods, limit, attention_sites, coverage=coverage)
        if shifted:
            return shifted[0], dict(packed_action="source", packed_parents=shifted[1])

    rewards = defaultdict(list)
    for t in done:
        rejected = t.user_attrs.get("rejected_packed_action")
        if rejected:
            rewards[rejected].append(0.0)
        action = t.user_attrs.get("packed_action")
        if action:
            rewards[action].append(_value(t, limit))
    actions = ("optimizer", "expand", "tune", "combine", "projection")
    if limits:
        actions = ("optimizer", "limit", "writers", *actions[1:])
    ordered = sorted(
        actions, key=lambda a: confidence(rewards[a], len(done)), reverse=True
    )
    # The regular optimizer wins ties and handles all lower priorities.
    for action in ordered[: ordered.index("optimizer")]:
        if action == "limit":
            result = compare_limit(done, limit)
        elif action == "writers":
            result = compare_writers(done, limit, attention_sites, tried=tried)
        elif action == "expand":
            result = expansion.propose(done, limit) if expansion else None
        elif action == "projection":
            result = compare_projection(
                done, methods, limit, attention_sites=attention_sites, seed=seed
            )
        elif action == "combine":
            result = combine(done, limit)
        else:
            result = tune(done, limit, coverage=coverage)
        if result:
            p, parents = result
            return p, dict(packed_action=action, packed_parents=parents)
    return None, {}
