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


def uncertainty(count, total):
    return sqrt(log1p(total) / count) if count else float("inf")


def confidence(values, total, rejected=0):
    """Bounded rewards with optimism for less evidence and no credit for retries."""
    count = len(values) + rejected
    if not count:
        return float("inf")
    return sum(values) / count + uncertainty(count, total)


def deployed_sites(attrs):
    """Residual sites contributing to a screened edit, before composition."""
    p = attrs["parameters"]
    sites = {tuple(site) for window in (p, p.get("companion", {})) for site in window.get("writers", ())}
    stats = attrs.get("writer_stats", {})
    for stat in stats.values():
        if stat.get("skipped") and "site" in stat:
            sites.discard(tuple(stat["site"]))
    return {(i, j) for i, j in sites if not stats.get(f"{i}.{j}", {}).get("skipped")}
