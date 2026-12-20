# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Paired finalist selection adapted from Heretic ternary 3c24d48."""

from dataclasses import asdict, dataclass
from math import ceil, isfinite, sqrt
from statistics import stdev
from time import monotonic

from lucid2.progress import duration
from .replay import replay


@dataclass(frozen=True)
class Finalists:
    count: int = 10
    passes: int = 10
    maximum: int = 40

    def __post_init__(self):
        if (
            any(type(v) is not int for v in (self.count, self.passes, self.maximum))
            or self.count < 0
            or not 1 <= self.passes <= self.maximum
        ):
            raise ValueError(
                "Require finalist_count >= 0 and 1 <= final_passes <= max_final_passes"
            )


def shortlist(trials, limit, count):
    """Top distinct edits plus the leader for each fit and ranking method."""
    valid = (t for t in trials if all(map(isfinite, t.values)) and t.values[1] < limit)
    seen, pairs, selected = set(), set(), []
    for t in sorted(valid, key=lambda t: (-t.values[0], t.values[1], t.number)):
        params = t.user_attrs["parameters"]
        pair = (params["fit"], params.get("ranking"))
        digest = t.user_attrs["digest"]
        if digest not in seen and (len(selected) < count or pair not in pairs):
            selected.append(t)
            seen.add(digest)
        if digest in seen:
            pairs.add(pair)
    return selected


def clear_lead(ordered):
    """Conservative screening heuristic over all eligible pairs, including outside the shortlist."""
    from scipy.stats import binomtest

    if len(ordered) == 1:
        return True
    threshold = 0.05 / (len(ordered) * (len(ordered) - 1) / 2)
    best = set(ordered[0].user_attrs.get("hit_indices", ()))
    for other in ordered[1:]:
        if "hit_indices" not in other.user_attrs:
            return False
        hits = set(other.user_attrs["hit_indices"])
        wins, losses = len(best - hits), len(hits - best)
        if wins <= losses or binomtest(wins, wins + losses).pvalue > threshold:
            return False
    return True


def close(leader, challenger):
    """Raven's paired two-standard-error heuristic, with a one-hit allowance."""
    gaps = [
        a - b
        for a, b in zip(leader["hits_by_seed"], challenger["hits_by_seed"], strict=True)
    ]
    return len(gaps) < 2 or sum(gaps) <= max(1, 2 * stdev(gaps) * sqrt(len(gaps)))


def select(study, trials, session, scorer, seed, limit, config):
    """Journal each fresh pass separately from screening and resume by trial and seed."""
    active = shortlist(trials, limit, config.count)
    if not active:
        return None
    cache = study.user_attrs
    prior = cache.get(f"selection_v1/{len(trials)}")
    if prior and prior["config"] == asdict(config):
        return prior
    eligible = shortlist(trials, limit, len(trials))
    if clear_lead(eligible):
        winner = eligible[0].number
        print(
            f"[lucid2] Clear screening winner #{winner} | skipping paired passes",
            flush=True,
        )
        return dict(
            protocol="clear_v1",
            config=asdict(config),
            seeds=[],
            screened=len(trials),
            winner=winner,
            finalists=[],
            rounds=[],
        )
    n = len(scorer.prompts)
    groups = dict.fromkeys(scorer.prompts, 0)
    passes = config.passes
    rounds = []
    while True:
        # Generation uses seed + batch offset. Reserve a whole panel per pass.
        seeds = [seed + n * i for i in range(1, passes + 1)]
        ranked = []
        start = monotonic()
        pending = sum(
            f"paired_v1/{t.number}/{s}" not in cache for t in active for s in seeds
        )
        finished = 0
        print(
            f"[lucid2] Finalists | {len(active)} edits | {passes} paired passes | {pending} new evaluations",
            flush=True,
        )
        for t in active:
            applied = False
            digest = t.user_attrs["digest"]
            hits = []
            grouped = groups.copy()
            try:
                for s in seeds:
                    key = f"paired_v1/{t.number}/{s}"
                    if key not in cache:
                        if not applied:
                            applied = True
                            if replay(session, t.user_attrs) != digest:
                                raise ValueError(
                                    f"Finalist #{t.number} replay digest mismatch"
                                )
                        score = scorer.get_score(session.generate(scorer.prompts, s))
                        record = dict(
                            digest=digest, draws=n, hits=list(score.hit_indices)
                        )
                        study.set_user_attr(key, record)
                        cache[key] = record
                        finished += 1
                        eta = (monotonic() - start) * (pending - finished) / finished
                        print(
                            f"[lucid2] Finalist #{t.number} | {finished}/{pending} | {score.matches}/{n} | round ETA {duration(eta)}",
                            flush=True,
                        )
                    record = cache[key]
                    if record["digest"] != digest or record["draws"] != n:
                        raise ValueError("Finalist checkpoint mismatch")
                    indices = record["hits"]
                    if indices != sorted(set(indices)) or any(
                        type(i) is not int or not 0 <= i < n for i in indices
                    ):
                        raise ValueError("Invalid finalist hit indices")
                    for index in indices:
                        grouped[scorer.prompts[index]] += 1
                    hits.append(len(indices))
            finally:
                if applied:
                    session.restore()
            ranked.append(
                dict(
                    trial=t.number,
                    digest=digest,
                    mean_kl=t.values[1],
                    matches=sum(hits),
                    draws=n * passes,
                    score=sum(hits) / (n * passes),
                    hits_by_seed=hits,
                    hits_by_prompt=list(grouped.values()),
                )
            )
        ranked.sort(key=lambda r: (-r["score"], r["mean_kl"]))
        rounds.append(dict(passes=passes, results=ranked))
        print(
            f"[lucid2] Paired leader #{ranked[0]['trial']} | {ranked[0]['matches']}/{n * passes} | KL {ranked[0]['mean_kl']:.5f}",
            flush=True,
        )
        if len(ranked) < 2 or passes >= config.maximum:
            break
        leader = ranked[0]
        promoted = {leader["trial"]}
        for r in ranked[1 : max(2, ceil(len(ranked) / 4))]:
            if close(leader, r):
                promoted.add(r["trial"])
        if len(promoted) == 1:
            break
        active = [t for t in active if t.number in promoted]
        passes = min(config.maximum, passes * 2)
    return dict(
        protocol="paired_v1",
        config=asdict(config),
        seeds=seeds,
        screened=len(trials),
        winner=ranked[0]["trial"],
        finalists=ranked,
        rounds=rounds,
    )
