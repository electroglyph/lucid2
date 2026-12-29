# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Conditional GP proposals adapted from electroglyph's ternary branch (raven_sampler.py)."""

import json
from collections import Counter
from math import ceil, isqrt
from random import Random
from sys import float_info

import optuna
import torch
from optuna.distributions import (
    CategoricalDistribution,
    FloatDistribution,
    IntDistribution,
)
from optuna.samplers import GPSampler

from ..modifiers.shared_subspace_steering import (
    DEFAULT_UPDATE_LIMIT, MAX_UPDATE_LIMIT, MIN_UPDATE_LIMIT, PACKED_LIMITS,
)
from .balance import (
    Observation, confidence, deployed_sites, fit_parameters, full_token, omission_evidence,
    relaxed_gate, screening_rank,
)


class S3Sampler(GPSampler):
    def __init__(self, *, seed, n_startup_trials, random_percent=0):
        # Optuna uses a 32-bit RNG. Keep the full seed for generation and scheduling.
        super().__init__(seed=seed % (2**32), n_startup_trials=n_startup_trials)
        self.seed = seed
        self.random_percent = random_percent
        self.startup = n_startup_trials

    def sample_relative(self, study, trial, search_space):
        if (
            self.random_percent
            and trial.number >= self.startup
            and Random(f"{self.seed}:{trial.number}").random() * 100
            < self.random_percent
        ):
            return {}
        with torch.enable_grad():
            return super().sample_relative(study, trial, search_space)


STRENGTH = FloatDistribution(0.5, 12.0, log=True)
# Startup leaves these optional coordinates at their backend defaults.
WINDOW_DEFAULTS = {
    "sequential": False,
    "guard": False,
    "input_fit": "displacement",
    "input_protection": 0.0,
    "geometry": "centroid",
    "normalize": False,
    "independent": False,
    "local_fraction": 0.0,
    "projection": "stochastic",
    "packed_limit": PACKED_LIMITS[0],
}


def proposal_key(p):
    """Compare singles and companions using the effective backend defaults."""

    def normalize(window):
        defaults = WINDOW_DEFAULTS
        if window.get("fit") == "regression" and "continuation_protection" in window:
            defaults = dict(defaults, continuation_protection=0.0)
        if window.get("storage_policy") == "exact" and window.get("fit") == "regression":
            defaults = dict(defaults, update_limit=DEFAULT_UPDATE_LIMIT)
        return {
            k: v for k, v in window.items()
            if k not in defaults or v != defaults[k]
        }

    canonical = normalize(fit_parameters(p))
    if "companion" in p:
        canonical["companion"] = normalize(p["companion"])
    return json.dumps(canonical, sort_keys=True)


def joint_projections(projections):
    from lucid2.modifiers.shared_subspace_steering.adaptive_ptq import METHODS

    return tuple(m for m in projections if m not in METHODS)


def window_projections(methods, base, attention_sites):
    """Filter packed methods against the writers in the selected window."""
    if base.get("fit") in ("joint", "oblique", "sparrow"):
        return joint_projections(methods)
    if attention_sites is not None and not any(
        i in attention_sites for i, _ in base["writers"]
    ):
        return tuple(m for m in methods if m != "attention_redirect")
    return methods


def space_for(fit, size, *, parallel=False, projections=(), guarded=False):
    space = {"location": IntDistribution(0, size - 1)}
    if fit == "regression":
        space.update(
            decay=FloatDistribution(0.0, 1.0),
            edge=FloatDistribution(0.0, 1.0),
            rank=CategoricalDistribution([1, 2, 4, 8]),
            ridge=FloatDistribution(0.001, 100.0, log=True),
            strength=STRENGTH,
            preservation=CategoricalDistribution(["balanced", "projected", "adaptive"]),
        )
        if parallel:
            space["input_fit"] = CategoricalDistribution(
                ["displacement", "gate", "scaled_gate", "scaled_displacement"]
            )
            if guarded:
                space["guard"] = CategoricalDistribution([False, True])
        space["geometry"] = CategoricalDistribution(
            ["centroid", "translation", "quantile", "covariance", "excess"]
        )
        if not parallel:
            space["local_fraction"] = FloatDistribution(0.0, 1.0)
        if projections:
            space["projection"] = CategoricalDistribution(projections)
    elif fit == "sparrow":
        if projections:
            space["projection"] = CategoricalDistribution(joint_projections(projections))
        space.update(
            strength=FloatDistribution(1.0, 3.5, log=True),
            gate=FloatDistribution(0., .6),
            reference_weight=FloatDistribution(1.0, 200.0, log=True),
        )
    elif fit == "principal":
        space["strength"] = FloatDistribution(0.25, 2.0, log=True)
    elif fit in ("joint", "oblique"):
        if fit == "oblique":
            space.update(
                covariance_ridge=FloatDistribution(0.001, 10.0, log=True),
                healing=FloatDistribution(0.0, 1.0),
            )
        if projections:
            space["projection"] = CategoricalDistribution(joint_projections(projections))
        space.update(
            strength=FloatDistribution(0.1, 2.0, log=True),
            protection=FloatDistribution(0.0, 1.0),
            weighted=CategoricalDistribution([False, True]),
            basis=CategoricalDistribution(["local", "shared"]),
        )
    elif fit == "convolution":
        space["strength"] = FloatDistribution(0.1, 4.0, log=True)
    else:
        space.update(preserve=FloatDistribution(0.001, 100.0, log=True))
        if fit == "redirection":
            space.update(
                gamma=FloatDistribution(0.1, 4.0, log=True),
                fraction=FloatDistribution(float_info.min, 1.0),
                orientation=CategoricalDistribution(
                    ["contrast", "projection", "unsigned"]
                ),
                ranking=CategoricalDistribution(["power", "efficiency"]),
            )
    if fit in ("regression", "joint", "oblique", "principal"):
        space["input_protection"] = FloatDistribution(0.0, 1.0)
    return space


def stream_windows(choices, history, seed, *, attempts=None, limit=None):
    """Choose the source and writer interval before sampling continuous parameters."""
    from collections import defaultdict

    def key(p):
        if p["fit"] == "principal":
            source = "subset" if p.get("subset") else p["basis"]
            return (source, tuple(map(tuple, p["writers"])), p.get("template_digest"),
                    p.get("period"), p.get("phase"), p.get("periodic_branch"))
        if p["fit"] in ("redirection", "suppression"):
            # These use each writer's own direction, independent of the anchor.
            return p["fit"], tuple(map(tuple, p["writers"]))
        return (
            (p["branches"] if p["fit"] in ("joint", "oblique") else p["source"]),
            tuple(map(tuple, p["writers"])),
            p["source"],
        )

    # Prefer cleaner writers among equally promising windows. This affects
    # proposal order only, never trial values or winner selection.
    noise = defaultdict(list)
    for trial in history:
        for site, stats in trial.user_attrs.get("writer_stats", {}).items():
            if "encoding_noise_ratio" in stats:
                noise[site].append(stats["encoding_noise_ratio"])

    def damage(p):
        ratios = [noise.get(f"{i}.{j}", ()) for i, j in p["writers"]]
        return sum(sum(r) / len(r) for r in ratios if r) / max(1, len(ratios))

    sources = defaultdict(list)
    windows = defaultdict(list)
    by_source = defaultdict(list)
    for p in choices:
        by_source[key(p)[0]].append(p)
    for trial in history:
        p = trial.user_attrs["parameters"]
        value = trial.value
        if limit is not None and trial.user_attrs["mean_kl"] >= limit:
            value = 0.0
        sources[key(p)[0]].append(value)
        windows[key(p)].append(value)

    rejected_sources = defaultdict(int)
    rejected_windows = defaultdict(int)
    # Rejections are recorded on whichever fit eventually succeeded.
    # Only its rejected attempts belong here, never another fit's score.
    for trial in history if attempts is None else attempts:
        for failed in trial.user_attrs.get("rejected", ()):
            if failed["fit"] == choices[0]["fit"] and "parent" not in failed:
                rejected_sources[key(failed)[0]] += 1
                rejected_windows[key(failed)] += 1

    # Give an unseen option one observation at the population mean.
    # A tie goes to the option with less evidence.
    prior = [sum(map(sum, sources.values())) / len(history)] if history else [0.0]
    total = len(history) + sum(rejected_sources.values())

    def priority(values, rejected):
        return -confidence(values or prior, total, rejected), len(values) + rejected

    order = sorted(by_source)
    Random(seed).shuffle(order)
    order.sort(key=lambda i: priority(sources[i], rejected_sources[i]))
    for attempt in range(16):
        source = order[attempt % len(order)]
        candidates = by_source[source]

        def window_priority(p):
            values = windows[key(p)]
            return priority(values, rejected_windows[key(p)]), damage(p), p["location"]

        ordered = sorted(candidates, key=window_priority)
        yield ordered[(attempt // len(order)) % len(ordered)]


def gain_coordinates(p):
    """Only vary relative gains when both sides of a comparison remain."""
    from lucid2.modifiers.shared_subspace_steering.principal import periodic_writer

    if "modulation" in p:
        sides = {
            i % p["period"] == p["phase"]
            for i, j in p["writers"] if periodic_writer(p, j)
        }
        if len(sides) == 2:
            yield "modulation"
    if "branch_gain" in p and len({bool(j) for _, j in p["writers"]}) == 2:
        yield "branch_gain"


def principal_family(p):
    return (p["basis"], p.get("period"), p.get("phase"), p.get("periodic_branch"),
            tuple(gain_coordinates(p)))


def _compatible_regression(p, space):
    if p["rank"] not in space["rank"].choices:
        return False
    if "projection" in space:
        method = p.get("projection", WINDOW_DEFAULTS["projection"])
        if method not in space["projection"].choices:
            return False
    # A single writer never observed the effect of decay or edge.
    return all(k not in space or k in p for k in ("decay", "edge"))


def stream_space(space, base, *, attention_sites=None):
    """Keep only coordinates that can change this deployment."""
    active = dict(space)
    del active["location"]
    for name in ("decay", "edge"):
        if name not in base:
            active.pop(name, None)
    if base["fit"] == "principal" and base["basis"] == "stock":
        for name in gain_coordinates(base):
            low = 1.0 if name == "modulation" else 0.25
            active[name] = FloatDistribution(low, 4.0, log=True)
        active.update(
            output_mix=FloatDistribution(0.0, 1.0),
            column_fraction=FloatDistribution(0.01, 1.0, log=True),
            gate_ridge=FloatDistribution(0.001, 1.0, log=True),
            reference_weight=FloatDistribution(1.0, 256.0, log=True),
        )
    if base["fit"] not in ("joint", "oblique", "regression"):
        return active
    if base["fit"] in ("joint", "oblique"):
        # Gains are normalized within each layer, so a solitary branch
        # always receives full strength even in a multi-layer window.
        if len({i for i, _ in base["writers"]}) == len(base["writers"]):
            active.pop("weighted", None)
        return active
    if len(base.get("writers", ())) < 2:
        active.pop("sequential", None)
        active.pop("normalize", None)
    if "projection" in active:
        methods = window_projections(active["projection"].choices, base, attention_sites)
        active["projection"] = CategoricalDistribution(methods)
    if "input_fit" not in space:
        return active
    rank = base["rank"]
    active["rank"] = CategoricalDistribution(
        [r for r in space["rank"].choices if r < rank] + [rank]
    )
    return active


def allocate_basis(suggested, history, limit):
    """Explore other bases behind local, and promote measured improvements."""
    if suggested == "local" or limit is None:
        return suggested
    counts = Counter()
    best = {}
    for t in history:
        basis = t.user_attrs["parameters"]["basis"]
        counts[basis] += 1
        if t.user_attrs["mean_kl"] < limit:
            best[basis] = max(best.get(basis, 0), t.value)
    if best.get(suggested, -1) > best.get("local", -1):
        return suggested
    if suggested == "depth" and counts["depth"] >= min(counts["shared"], counts["agreement"]):
        return "local"
    return suggested if 2 * counts["local"] > len(history) else "local"


def preferred_basis(suggested, history, limit):
    """Redirect an over-sampled basis only on stronger observed evidence."""
    if limit is None:
        return suggested
    groups = {}
    for t in history:
        basis = t.user_attrs["parameters"].get("basis")
        if basis is not None:
            groups.setdefault(basis, []).append(t)
    current = groups.get(suggested)
    if not current:
        return suggested

    def quality(rows):
        peak = max(
            (t.score for t in rows if t.user_attrs["mean_kl"] < limit), default=0
        )
        mean = sum(t.value for t in rows if t.user_attrs["mean_kl"] < limit) / len(rows)
        return peak, mean

    # Older exploration can conceal a recent run of misses. Count exposures
    # again from the best feasible observation, including that observation.
    feasible = [t for t in history if t.user_attrs["mean_kl"] < limit]
    if not feasible:
        return suggested
    leader = max(feasible, key=lambda t: (t.score, t.value, -t.number))

    def recent(rows):
        return sum(t.number >= leader.number for t in rows)

    peak, mean = quality(current)
    candidates = {}
    for name, rows in groups.items():
        if len(rows) < len(current) or 0 < recent(rows) < recent(current):
            other_peak, other_mean = quality(rows)
            if other_peak > peak and other_mean > mean:
                candidates[name] = confidence([t.value for t in rows], len(history))
    return max(candidates, key=candidates.get) if candidates else suggested


def regularize(params, leader, space, evidence):
    """Shrink sparse continuous suggestions toward the best measured fit.

    Use the sampling coordinates, with one prior observation per active
    dimension. As evidence accumulates the GP controls more of the step.
    """
    from math import log, exp

    weight = evidence / (evidence + len(space))
    result = dict(params)
    for name, distribution in space.items():
        if name not in leader or not isinstance(distribution, FloatDistribution):
            continue
        a, b = leader[name], params[name]
        value = (
            exp((1 - weight) * log(a) + weight * log(b))
            if distribution.log
            else a + weight * (b - a)
        )
        result[name] = min(distribution.high, max(distribution.low, value))
    return result


def adaptive_range(name, initial, history, limit):
    """Keep every observation representable and extend a winning log-scale edge."""
    from math import isfinite

    low, high = initial.low, initial.high
    eligible = []
    for t in history:
        x = t.user_attrs["parameters"].get(name)
        if x is None:
            continue
        low, high = min(low, x), max(high, x)
        if isinstance(t, Observation) and t.score == 0:
            continue
        if limit is None or t.user_attrs.get("mean_kl", float("inf")) < limit:
            eligible.append(t)
    if eligible:
        leader = max(eligible, key=screening_rank)
        x = leader.user_attrs["parameters"][name]
        if x >= high * 0.8 and isfinite(x * 2):
            high = x * 2
        if x <= low / 0.8 and x / 2 >= float_info.min:
            low = x / 2
    # These upper bounds are deployment constraints, not initial search guesses.
    if name in ("window_limit", "column_fraction"):
        high = min(high, initial.high)
    return FloatDistribution(low, high, log=True)


def strength_range(history, limit):
    return adaptive_range("strength", space_for("joint", 1)["strength"], history, limit)


def _sparrow_directions(leader, history, limit):
    """Advance half a measured log interval, changing only one coordinate."""
    from math import sqrt

    p = leader.user_attrs["parameters"]
    family = token_family(p)
    rows = [t for t in history if token_family(t.user_attrs["parameters"]) == family]
    if len(rows) > 2 and rows[-1] is not leader:
        return  # Return stalled windows to the GP.
    space = space_for("sparrow", 1)
    controls = fit_parameters(p)
    # Use only the latest matched interval per coordinate. A blocked move
    # must not hide evidence for the other coordinate.
    measured = set()
    for other in reversed(rows):
        if other is leader or (
            screening_rank(other) >= screening_rank(leader)
            and (limit is None or other.user_attrs["mean_kl"] < limit)
        ):
            continue
        q = fit_parameters(other.user_attrs["parameters"])
        for name in ("reference_weight", "strength"):
            if (name in measured or name not in p or name not in q or p[name] == q[name]
                    or dict(q, **{name: p[name]}) != controls):
                continue
            measured.add(name)
            x, y = p[name], q[name]
            bounds = adaptive_range(name, space[name], rows, limit)
            # A measured point beyond the leader brackets the optimum.
            beyond = [
                r[name] for row in rows
                if (r := fit_parameters(row.user_attrs["parameters"])).get(name) is not None
                and dict(r, **{name: x}) == controls and (r[name] - x) * (x - y) > 0
            ]
            if beyond:
                z = min(beyond, key=lambda v: abs(v - x))
                value = sqrt(x * z)
            else:
                value = x * sqrt(x / y)
            value = min(bounds.high, max(bounds.low, value))
            if value != x:
                yield dict(p, **{name: value})


def token_family(p):
    """Group tuning evidence by the retained solve, independent of its enclosure."""
    return (
        p.get("source"), tuple(map(tuple, p.get("writers", ()))),
        p.get("ridge"), p.get("storage_policy"), tuple(p.get("axis_modes", ())), p.get("aligned_modes"),
        p.get("passes"), p.get("layer_axes"), p.get("protect_router"), p.get("stream_probe"),
        p.get("temporal"), p.get("clip_feedback"), p.get("rendering"), p.get("answer_boundary"), "window_limit" in p,
        p.get("gain_aware"), p.get("post_norm"), "slide" in p, "benign_null" in p,
        "turn_weight" in p,
    )


def unmasked_boundary(p):
    """Single-writer catalog entries have no competing sparse solve."""
    return bool(p.get("answer_boundary") and "window_limit" not in p
                and len(p.get("subset", p["writers"])) > 1)


def window_key(p):
    """Keep both boundary modes independent at a shared catalog location."""
    return p["location"], unmasked_boundary(p)


def sparrow_choices(choices, history, limit, *, attempts=None, managed_strength=False):
    """Compare neighboring writer sets at matched settings, then tune locally."""

    best = {}
    stalls = Counter()
    attempted = Counter()
    full_attempts = set()
    totals = Counter()
    tried = {proposal_key(t.user_attrs["parameters"]) for t in history}
    # Only completed observations have normalized rewards. Replay rejections
    # in journal order so a later improvement can clear earlier stalls.
    completed = {t.number: t for t in history} if attempts is not None else None
    for entry in history if attempts is None else attempts:
        for rejected in entry.user_attrs.get("rejected", ()):
            if rejected["fit"] == "sparrow" and "parent" not in rejected:
                tried.add(proposal_key(rejected))
                loc = window_key(rejected)
                if "subset" not in rejected:
                    full_attempts.add(loc)
                attempted[loc] += 1
                stalls[loc] += 1
        trial = entry if completed is None else completed.get(entry.number)
        if trial is None:
            continue
        attrs = trial.user_attrs
        loc = window_key(attrs["parameters"])
        if "subset" not in attrs["parameters"]:
            full_attempts.add(loc)
        attempted[loc] += 1
        if limit is not None and attrs["mean_kl"] >= limit:
            stalls[loc] += 1
        elif loc not in best or screening_rank(trial) > screening_rank(best[loc]):
            best[loc] = trial
            stalls[loc] = 0
            totals[loc] = trial.value
        else:
            stalls[loc] += 1
            totals[loc] += trial.value

    def sites(p):
        return frozenset(map(tuple, p["writers"]))

    def priority(loc):
        # Consecutive failures reduce proposal priority only. A new best resets it.
        # Blend the peak with the mean since that peak. Ramp up the
        # discount gradually so a close second measurement keeps priority.
        count = stalls[loc]
        mean = totals[loc] / (1 + count)
        return (best[loc].value + mean) / (2 * (1 + (count / (count + 2)) ** 2))

    leaders = sorted(best, key=lambda k: (-priority(k), attempted[k]))
    matched = None
    if leaders:
        loc = leaders[0]
        rows = [t for t in history if window_key(t.user_attrs["parameters"]) == loc]
        leader = best[loc]
        p = leader.user_attrs["parameters"]
        # Compare exact recipes across locations. Another pass count or
        # retained subset at this location cannot answer the same question.
        if len(rows) > 1 and rows[-1] is leader and p.get("passes") == 2 and p.get("gate"):
            opened = relaxed_gate(p, history, limit, attempts=attempts)
            if proposal_key(opened) not in tried:
                matched = opened
        # A post-normalization solve can change the deployed edit even
        # when it avoids every cap. Keep the direct solve in competition.
        feedback = leader.user_attrs.get("sparrow_stats") or {}
        if (matched is None and not p.get("temporal") and p.get("clip_feedback")
                and (feedback.get("feedback_clipped") or feedback.get("post_norm_writers"))):
            alternative = {k: v for k, v in p.items() if k not in ("clip_feedback", "post_norm")}
            if proposal_key(alternative) not in tried:
                matched = alternative
        if matched is None:
            for step in _sparrow_directions(leader, history, limit):
                # Managed increases must go through the plateau and KL checks in strength_step.
                if managed_strength and step["strength"] > p["strength"]:
                    continue
                if proposal_key(step) not in tried:
                    matched = step
                    break
        # Let regular coverage explore new depths. Probe a neighbor when
        # the leader stalls, or when too few distinct windows have evidence.
        stalled = rows[-1] is history[-1] and stalls[loc] >= isqrt(attempted[loc])
        explore = stalled or len(attempted) <= isqrt(len(history))
    if leaders and matched is None and explore:
        anchor = best[leaders[0]].user_attrs["parameters"]
        center = deployed_sites(best[leaders[0]].user_attrs)
        # One vote per location. Repeated tuning of one window should
        # not outweigh a writer that performs well at several sources.
        support, exposure = Counter(), Counter()
        counted = set()
        for loc in leaders:
            if loc[0] in counted:
                continue
            counted.add(loc[0])
            for site in deployed_sites(best[loc].user_attrs):
                support[site] += screening_rank(best[loc])[0]
                exposure[site] += 1

        votes = omission_evidence(history, limit)

        def distance(p):
            writers = sites(p)
            # Use only exact measured omissions. A change of contrast
            # source doesn't change which residual sites are retained.
            return (-votes[frozenset(center - writers)], len(center ^ writers),
                    -sum(support[w] / (exposure[w] + 1) for w in sorted(writers)) / len(writers),
                    abs(p["source"] - anchor["source"]), p["location"])

        def transfer(neighbor):
            if neighbor["location"] == anchor["location"] and (
                    ("window_limit" in neighbor) != ("window_limit" in anchor)):
                # An unmasked seed leaves the original sparse recipe untested.
                return neighbor.copy()
            keys = ("strength", "gate", "reference_weight", "projection", "slide", "benign_null")
            if "window_limit" in neighbor and "window_limit" in anchor:
                keys += ("window_limit", "column_fraction", "layer_axes")
            candidate = {**neighbor, **{k: anchor[k] for k in keys if k in anchor}}
            # Single deployed writers provide no evidence about backfit
            # passes or clipping between writers.
            if (anchor.get("passes") in (1, 2) and len(center) > 1 and len(neighbor["writers"]) > 1
                    and full_token(anchor) and full_token(neighbor)):
                candidate["passes"] = anchor["passes"]
                if not anchor.get("clip_feedback"):
                    candidate.pop("clip_feedback", None)
                    candidate.pop("post_norm", None)
            return candidate

        # Copying controls can recreate an earlier subset at a new location.
        neighbors = (p for p in choices if window_key(p) not in full_attempts and center & sites(p))
        for neighbor in sorted(neighbors, key=distance):
            candidate = transfer(neighbor)
            if proposal_key(candidate) not in tried:
                matched = candidate
                break

    # Retry different windows on collisions, including previously unseen targets.
    by_location = {p["location"]: p for p in choices}
    ordered = []
    for k in leaders:
        if k[0] not in by_location:
            continue
        # A retained window can move to a location with different defaults
        # (e.g. two passes or a capped solve on one remaining writer).
        # Start from the validated leader and resample only active controls.
        ordered.append(best[k].user_attrs["parameters"].copy())
        # Keep the untested full window next to its subset leader. Appending
        # it after every leader can put it beyond the sampler's retry budget.
        full = by_location[k[0]]
        if k not in full_attempts and window_key(full) == k:
            ordered.append(full)
    ordered.extend(sorted(
        (p for p in choices if window_key(p) not in best),
        key=lambda p: attempted[window_key(p)],
    ))
    return matched, (ordered[i % len(ordered)] for i in range(16))


def fit_priority(fit, history, limit, total, rejected):
    """Discount repeated dominated deployments while retaining the exploration bonus."""
    rows = history[fit]
    if limit is None:
        return confidence([t.value for t in rows], total, rejected)

    def cost(t):
        return t.user_attrs.get("mean_kl", 0)

    rivals = [t for name, group in history.items() if name != fit
              for t in group if cost(t) < limit]
    # Share only a screening benchmark across fits. One match below the
    # eligible peak still counts as competitive on a noisy screening panel.
    peak = max((t.score for group in history.values() for t in group if cost(t) < limit), default=0)
    rewards = []
    dominated = feasible = 0
    for t in rows:
        if cost(t) >= limit:
            rewards.append(0.)
        else:
            feasible += 1
            matches = t.user_attrs.get("matches")
            reward = t.value
            if matches and t.score > 0:
                draws = round(matches / t.score)
                competitive = matches + 1 >= round(peak * draws)
                reward = (reward + (t.score if competitive else 0.)) / 2
            elif matches == 0:
                reward /= 2
            rewards.append(reward)
            if any(r.score >= t.score and cost(r) <= cost(t)
                   and (r.score > t.score or cost(r) < cost(t)) for r in rivals):
                dominated += 1
    # A single bad window is weak evidence. A fresh frontier point
    # restores full priority, even when earlier windows were poor.
    if dominated >= 2 and dominated == feasible:
        rewards = [v / (1 + dominated) for v in rewards]
    return confidence(rewards, total, rejected)


def proposals(
    plan,
    completed,
    seed,
    *,
    measured=False,
    sequential=False,
    max_kld=None,
    parallel=False,
    projections=(),
    guarded=False,
    attention_sites=None,
    depth_shape=None,
    attempts=None,
    sparrow_protocol=5,
    managed_strength=False,
    legacy=False,
):
    """Rebuild the sampler's in-memory observations from one fit in the journal."""
    fits = list(dict.fromkeys(p["fit"] for p in plan))
    history = {k: [] for k in fits}
    for t in completed:
        if (
            "parent" in t.user_attrs["parameters"]
            or "companion" in t.user_attrs["parameters"]
        ):
            continue
        fit = t.user_attrs["parameters"]["fit"]
        if fit in history:
            history[fit].append(t)

    # Include rejections from pruned attempts in both fit and window allocation.
    allocation_history = completed if attempts is None else attempts
    failures = Counter(
        p["fit"]
        for t in allocation_history
        for p in t.user_attrs.get("rejected", ())
        if "parent" not in p and "companion" not in p
    )

    def priority(k):
        return fit_priority(k, history, max_kld, len(completed), failures[k])

    if not fits:
        return
    # Try the highest-priority fit first. If its deployment is a duplicate,
    # let another fit compete before retrying the same GP optimum.
    ordered = sorted(fits, key=priority, reverse=True)

    def draws(fit):
        choices = [p for p in plan if p["fit"] == fit]
        if fit == "principal" and not history[fit]:
            yield choices[0]
        # Packed methods and parallel rank limits depend on the window.
        # Keep dense locations in the GP so it can learn interactions.
        windows = None
        if fit == "sparrow":
            matched, windows = sparrow_choices(
                choices, history[fit], max_kld, attempts=attempts, managed_strength=managed_strength
            )
            if matched is not None:
                yield matched
        elif (
            fit in ("joint", "oblique", "principal")
            or (fit == "regression" and (parallel or projections))
        ):
            windows = stream_windows(
                choices, history[fit], seed, attempts=allocation_history, limit=max_kld
            )
        missed = set()
        if not windows and max_kld is not None:
            feasible = set()
            for t in history[fit]:
                attrs = t.user_attrs
                target = feasible if attrs["mean_kl"] < max_kld else missed
                target.add(attrs["parameters"]["location"])
            # A first GP suggestion on a window with only misses can be
            # redirected. Retain unseen windows and allow independent retries.
            missed = missed - feasible if feasible else set()
        space = space_for(
            fit,
            len(choices),
            parallel=parallel,
            projections=projections,
            guarded=guarded,
        )
        # Once a matched comparison exists, distinguish its outcome from
        # stock-cap observations in this fit's GP. Keep fresh fits at 10%.
        if projections and max_kld is not None and fit in ("regression", "joint", "oblique"):
            if any("packed_limit" in t.user_attrs["parameters"] for t in history[fit]):
                space["packed_limit"] = CategoricalDistribution(PACKED_LIMITS)
        if fit == "sparrow" and sparrow_protocol < 5:
            space["gate"] = CategoricalDistribution([0., .15, .3, .45, .6])
        if fit == "regression" and "continuation_protection" in choices[0]:
            space["continuation_protection"] = FloatDistribution(0., 1.)
        if fit == "regression" and "update_limit" in choices[0]:
            space["update_limit"] = FloatDistribution(MIN_UPDATE_LIMIT, MAX_UPDATE_LIMIT)
        if fit in ("joint", "oblique"):
            if "residual_fit" in choices[0]:
                space["residual_fit"] = CategoricalDistribution([False, True])
            if "attenuation" in choices[0]:
                space["attenuation"] = FloatDistribution(0.0, 1.0)
            if "width" in choices[0]:
                space.update(
                    basis=CategoricalDistribution(
                        ["local", "shared", "depth", "agreement"]
                        if legacy or fit == "joint" else ["local", "shared", "agreement"]
                    ),
                    start=FloatDistribution(0.0, 1.0),
                    width=FloatDistribution(float_info.min, 1.0),
                )
            if choices[0]["modes"]:
                space["modes"] = CategoricalDistribution([False, True])
            capacity = max(p["rank"] for p in choices)
            if depth_shape:
                visits, streams, modes = depth_shape
                space["rank"] = IntDistribution(1, visits * streams * modes, log=True)
            elif capacity > 1:
                space["rank"] = CategoricalDistribution(list(range(1, capacity + 1)))
        if fit == "regression" and measured:
            if sequential and parallel:
                space["sequential"] = CategoricalDistribution([False, True])
            space["normalize"] = CategoricalDistribution([False, True])
            space["independent"] = CategoricalDistribution([False, True])

        def window_space(base):
            active = (
                stream_space(full_space, base, attention_sites=attention_sites)
                if windows else full_space
            )
            rows = history[fit]
            if fit == "regression" and not windows:
                # Pooled and pruned fits can earn turns but their coordinates
                # do not describe the catalog window fitted by this GP.
                rows = [t for t in rows if not (p := t.user_attrs["parameters"]).get("regression_modes")
                        and p["writers"] == choices[p["location"]]["writers"]]
            if fit == "sparrow":
                family = token_family(base)
                rows = [t for t in rows if token_family(t.user_attrs["parameters"]) == family]
                if "window_limit" in base:
                    active["window_limit"] = FloatDistribution(.01, MAX_UPDATE_LIMIT, log=True)
                    active["column_fraction"] = FloatDistribution(.01, 1., log=True)
                if "benign_null" in base:
                    active["benign_null"] = FloatDistribution(.01, .95)
                if "slide" in base:
                    active["slide"] = FloatDistribution(.1, 2., log=True)
                if "turn_weight" in base:
                    active["turn_weight"] = FloatDistribution(1., 30., log=True)
            if fit == "principal":
                family = principal_family(base)
                rows = [
                    t for t in rows
                    if principal_family(t.user_attrs["parameters"]) == family
                ]
                active["strength"] = adaptive_range("strength", active["strength"], rows, max_kld)
            else:
                if windows and fit == "regression":
                    rows = [
                        t for t in rows
                        if _compatible_regression(t.user_attrs["parameters"], active)
                    ]
                for name, dist in active.items():
                    if isinstance(dist, FloatDistribution) and dist.log:
                        active[name] = adaptive_range(name, dist, rows, max_kld)
            return active, rows

        full_space = space
        base = next(windows) if windows else None
        space, rows = window_space(base)
        sampler = S3Sampler(seed=seed, n_startup_trials=2)
        joint = bool(rows) and isinstance(rows[0], Observation)
        shadow = optuna.create_study(
            directions=["maximize", "minimize"] if joint else ["maximize"],
            sampler=sampler,
        )
        for t in rows:
            p = {
                **WINDOW_DEFAULTS,
                "update_limit": DEFAULT_UPDATE_LIMIT,
                "continuation_protection": 0.0,
                "output_mix": 0.0,
                "orientation": "contrast",
                "ranking": "power",
                "decay": 1.0,
                "edge": 1.0,
                **t.user_attrs["parameters"],
            }
            shadow.add_trial(
                optuna.trial.create_trial(
                    params={k: p[k] for k in space},
                    distributions=space,
                    values=[t.score, t.loss] if joint else [t.value],
                )
            )
        # Failed proposals supply no observation. Use independent seeded
        # retries instead of asking an unchanged GP for the same maximum.
        # The round-robin caller owns the retry budget across all fits.
        attempt = 0
        while True:
            if attempt == 1 or (windows and attempt):
                shadow = optuna.create_study(
                    direction="maximize",
                    sampler=optuna.samplers.RandomSampler(
                        seed=(seed + attempt) % (2**32)
                    ),
                )
            if windows and attempt:
                base = next(windows)
                space, _ = window_space(base)
            params = shadow.ask(fixed_distributions=space).params
            if not attempt and joint:
                if fit in ("joint", "oblique") and "basis" in params:
                    params["basis"] = preferred_basis(
                        params["basis"], history[fit], max_kld
                    )
                anchors = rows
                if max_kld is not None:
                    # Keep misses in the GP while centering sparse proposals on
                    # a feasible deployment whenever one has been measured.
                    anchors = [
                        t for t in anchors if t.user_attrs["mean_kl"] < max_kld
                    ]
                evidence = len(rows)
                if fit == "principal":
                    evidence = len(anchors)
                    # Each source has its own unit update. Keep the GP over the
                    # fit, but shrink sparse suggestions toward this window.
                    local = [
                        t for t in anchors
                        if t.user_attrs["parameters"]["location"] == base["location"]
                        and t.user_attrs["parameters"]["writers"] == base["writers"]
                    ]
                    if local:
                        anchors = local
                        evidence = len(local)
                if anchors:
                    leader = max(anchors, key=screening_rank)
                    params = regularize(params, leader.user_attrs["parameters"], space, evidence)
            if not windows:
                if not attempt and params["location"] in missed:
                    alternative = next(
                        stream_windows(
                            choices, history[fit], seed, attempts=allocation_history, limit=max_kld
                        )
                    )
                    params["location"] = alternative["location"]
                base = choices[params["location"]]
                if fit == "regression":
                    for name in ("decay", "edge"):
                        if name not in base:
                            params.pop(name, None)
                    if len(base["writers"]) == 1:
                        params.pop("normalize", None)
            if not legacy and fit in ("joint", "oblique") and "basis" in params:
                params["basis"] = allocate_basis(params["basis"], history[fit], max_kld)
            if depth_shape and fit in ("joint", "oblique"):
                # Each selected visit contributes one contrast per active
                # stream and calibration mode. The SVD removes dependencies.
                count = 1
                if params["basis"] in ("depth", "agreement"):
                    count = ceil(visits * params["width"])
                axes = count * streams * (modes if params.get("modes") else 1)
                params["rank"] = min(params["rank"], axes)
            candidate = {**base, **params}
            if candidate.get("projection") == "attention_redirect":
                candidate.pop("input_protection", None)
                candidate.pop("continuation_protection", None)
            yield candidate
            # Only reached on retry. Keep the same fit viable when stock
            # capture fails or protection rounds to a duplicate deployment.
            if candidate.get("continuation_protection"):
                yield dict(candidate, continuation_protection=0.0)
            attempt += 1

    streams = [draws(fit) for fit in ordered]
    for i in range(16):
        yield next(streams[i % len(streams)])
