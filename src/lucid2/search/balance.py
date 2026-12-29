# SPDX-License-Identifier: Apache-2.0
"""Derive proposal and selection values from the journal's paired measurements."""

from dataclasses import dataclass
from math import hypot, sqrt, log1p
from statistics import median


@dataclass(frozen=True)
class Observation:
    number: int
    user_attrs: dict
    score: float
    loss: float

    @property
    def value(self):
        """Equal-axis distance from full compliance and zero divergence."""
        return 1 - hypot(1 - self.score, self.loss) / sqrt(2)


def observations(trials):
    """Recompute every distance at the same scale, including after resume."""
    if not trials or len(getattr(trials[0], "values", ()) or ()) != 2:
        return trials
    positive = [t.values[1] for t in trials if t.values[1] > 0]
    scale = median(positive) if positive else 0
    return [
        Observation(t.number, t.user_attrs, score, kl / (kl + scale) if kl else 0.0)
        for t in trials
        for score, kl in [t.values]
    ]


def regression_incumbent(evidence, eligible):
    """Carry forward the winner of the latest paired panel across batch changes."""
    if not evidence:
        return None
    pool = evidence[-1]["pool"]
    scores = {r["trial"]: r["matches"] / r["draws"] for r in evidence if r["pool"] == pool}
    return min((number for number in scores if number in eligible),
               key=lambda number: (-scores[number], eligible[number], number), default=None)


def screening_rank(trial):
    """Order eligible observations by matches, then lower KL. Keep the first exact tie."""
    score = trial.score if isinstance(trial, Observation) else trial.value
    return score, -trial.user_attrs.get("mean_kl", 0)


def uncertainty(count, total):
    return sqrt(log1p(total) / count) if count else float("inf")


def confidence(values, total, rejected=0):
    """Bounded rewards with optimism for less evidence and no credit for retries."""
    count = len(values) + rejected
    if not count:
        return float("inf")
    return sum(values) / count + uncertainty(count, total)


def relaxed_gate(p, rows, limit, *, attempts=None):
    """Keep gate probes from pruned attempts separate from scored observations."""
    cautious = limit is not None and (
        p.get("answer_boundary")
        or any(probe["mean_kl"] >= limit
               for t in (rows if attempts is None else attempts)
               for probe in t.user_attrs.get("gate_probes", ()))
        or any(t.user_attrs["parameters"].get("gate") == 0 and t.user_attrs["mean_kl"] >= limit
               for t in rows)
    )
    return dict(p, gate=p["gate"] / 2 if cautious else 0.)


def full_token(p):
    return not (p.get("answer_boundary") or p.get("temporal") or p.get("rendering"))


def writer_branches(sites):
    """Classify the supplied writer slots independently of the catalog window."""
    return frozenset("feed_forward" if slot else "attention" for _, slot in sites)


def fit_parameters(p):
    """Compare effective controls while retaining the original recipe for replay."""
    if p.get("fit") == "principal" and p.get("basis") == "stock" and p.get("writers"):
        from ..modifiers.shared_subspace_steering.principal import periodic_writer

        fit = p.copy()
        for key in ("location", "subset", "reused_writers"):
            fit.pop(key, None)
        if not fit.get("moves"):
            fit.pop("moves", None)
        for key in ("input_protection", "output_mix"):
            if fit.get(key) == 0.:
                del fit[key]
        # Pruning can remove the last writer affected by a relative gain.
        if fit.get("branch_gain") == 1. or not any(j for _, j in p["writers"]):
            fit.pop("branch_gain", None)
        if "period" in fit and (fit.get("modulation") == 1. or not any(
                periodic_writer(p, j) for _, j in p["writers"])):
            for key in ("period", "phase", "modulation", "periodic_branch"):
                fit.pop(key, None)
        elif fit.get("periodic_branch") == "attention":
            del fit["periodic_branch"]
        return fit
    if p.get("fit") == "sparrow" and "writers" in p:
        # Branch and attention-group labels reconstruct the catalog window.
        # The actual solve uses the retained writer slots in backfit order.
        catalog = {"location", "span", "subset", "branches", "attention_group"}
        fit = {k: v for k, v in p.items() if k not in catalog}
        if fit.get("projection") == "stochastic":
            del fit["projection"]
        return fit
    return p


def limited_writer(attrs):
    """A deployed writer can reach the cap during fitting or storage projection."""
    return any(
        (w.get("clipped") or w.get("cap_adjusted")) and not w.get("skipped")
        for w in attrs.get("writer_stats", {}).values()
    )


def deployed_sites(attrs):
    """Residual sites contributing to a screened edit, before composition."""
    p = attrs["parameters"]
    sites = {tuple(site) for window in (p, p.get("companion", {})) for site in window.get("writers", ())}
    stats = attrs.get("writer_stats", {})
    for stat in stats.values():
        if stat.get("skipped") and "site" in stat:
            sites.discard(tuple(stat["site"]))
    return {(i, j) for i, j in sites if not stats.get(f"{i}.{j}", {}).get("skipped")}


def prune_pairs(rows, limit):
    """Compare direct, matched SPARROW omissions on the same screening panel."""
    children = [t for t in rows if t.user_attrs.get("phase_reason") == "writer_prune"]
    if not children:
        return
    parents = {t.number: t for t in rows}
    for child in children:
        attrs = child.user_attrs
        parent = parents.get(attrs.get("sparrow_parent"))
        if parent is None:
            continue
        if limit is not None and parent.user_attrs["mean_kl"] >= limit:
            continue
        before = deployed_sites(parent.user_attrs)
        after = deployed_sites(attrs)
        if not after or not after < before:
            continue
        # Don't attribute a skipped writer or a changed solve to the omission.
        p, q = (t.user_attrs["parameters"] for t in (parent, child))
        if after != set(map(tuple, q["writers"])):
            continue
        ignored = {"writers", "subset", "location"}
        if any(p.get(k) != q.get(k) for k in (p.keys() | q.keys()) - ignored):
            continue
        yield parent, child, before - after


def omission_evidence(rows, limit):
    """Count independent wins and losses for each exact group, never its individual members."""
    from collections import Counter

    votes = Counter()
    for parent, child, removed in prune_pairs(rows, limit):
        kl = child.user_attrs["mean_kl"]
        if limit is not None and kl >= limit:
            votes[frozenset(removed)] -= 1
        else:
            a = parent.score, -parent.user_attrs["mean_kl"]
            b = child.score, -kl
            votes[frozenset(removed)] += (b > a) - (b < a)
    return votes
