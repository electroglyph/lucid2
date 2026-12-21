# SPDX-License-Identifier: Apache-2.0
"""Journal-driven comparisons for the packed regression backend."""

import json
from collections import Counter, defaultdict
from itertools import combinations
from math import exp, isclose, sqrt
from statistics import median

from .balance import confidence
from .sampler import STRENGTH, joint_projections, strength_range


def _params(t):
    return t.user_attrs["parameters"]


def _kl(t):
    return t.user_attrs["mean_kl"]


def _value(t, limit):
    """Proposal priority only. Near misses still carry evidence."""
    return t.score * limit / max(limit, _kl(t))


def _key(p):
    # Startup omits the default used by PackedSession._edit_window.
    defaults = {
        "projection": "stochastic",
        "geometry": "centroid",
        "local_fraction": 0.0,
        "independent": False,
        "normalize": False,
    }
    canonical = {**defaults, **p}
    if "companion" in p:
        canonical["companion"] = {**defaults, **p["companion"]}
    return json.dumps(canonical, sort_keys=True)


def _seen(done):
    return {
        _key(p) for t in done for p in (_params(t), *t.user_attrs.get("rejected", ()))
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
            if _key(p) not in seen:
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
    return _key(base)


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


def tune(done, limit):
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
        return (sum(scores) + gain) / len(scores) + uncertainty / sqrt(len(scores))

    for family in sorted(families.values(), key=priority, reverse=True):
        leader = max(family, key=lambda t: (t.score, -_kl(t)))
        if not leader.score:
            continue
        bounds = STRENGTH
        if _params(leader).get("fit") in ("joint", "oblique"):
            bounds = strength_range(family, limit)
        for values, parent in _probes(family, leader, limit):
            values = [min(bounds.high, max(bounds.low, v)) for v in values]
            p = dict(_params(parent), strength=values[0])
            if len(values) == 2:
                p["companion"] = dict(p["companion"], strength=values[1])
            if _key(p) not in seen:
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


def compare_projection(done, methods, limit):
    """Compare methods at fixed settings, crediting same-method KL recovery."""
    singles = [t for t in done if "companion" not in _params(t)]
    seen = _seen(done)
    rewards = defaultdict(dict)
    for t in singles:
        method = _params(t).get("projection", "stochastic")
        scores = rewards[method]
        scores[t.number] = t.score if _kl(t) < limit else 0.0
        for parent in t.user_attrs.get("packed_parents", ()):
            if parent in scores:
                scores[parent] = max(scores[parent], scores[t.number])

    def priority(method):
        scores = rewards[method].values()
        return confidence(list(scores), len(singles))

    ordered = sorted(methods, key=priority, reverse=True)
    for t in sorted(singles, key=lambda t: _value(t, limit), reverse=True):
        if not t.score:
            continue
        choices = (
            joint_projections(ordered) if _params(t).get("fit") in ("joint", "oblique") else ordered
        )
        for method in choices:
            if method == "attention_redirect" and _params(t).get("input_protection"):
                continue
            if method == _params(t).get("projection", "stochastic"):
                continue
            p = dict(_params(t), projection=method)
            if _key(p) not in seen:
                return p, [t.number]


def candidate(done, methods, limit):
    """Compete with independent GP proposals using observed returns."""
    rewards = defaultdict(list)
    for t in done:
        rejected = t.user_attrs.get("rejected_packed_action")
        if rejected:
            rewards[rejected].append(0.0)
        action = t.user_attrs.get("packed_action")
        if action:
            rewards[action].append(_value(t, limit))
    actions = ("optimizer", "tune", "combine", "projection")
    ordered = sorted(
        actions, key=lambda a: confidence(rewards[a], len(done)), reverse=True
    )
    # The regular optimizer wins ties and handles all lower priorities.
    for action in ordered[: ordered.index("optimizer")]:
        if action == "projection":
            result = compare_projection(done, methods, limit)
        elif action == "combine":
            result = combine(done, limit)
        else:
            result = tune(done, limit)
        if result:
            p, parents = result
            return p, dict(packed_action=action, packed_parents=parents)
    return None, {}
