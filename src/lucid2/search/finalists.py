# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Paired finalist selection adapted from electroglyph's ternary branch at 3c24d48."""

from dataclasses import asdict, dataclass
from math import ceil, inf, isfinite, nextafter, sqrt
from statistics import median, stdev
from time import monotonic

from lucid2.progress import duration
from .balance import regression_incumbent
from .replay import replay


@dataclass(frozen=True)
class Finalists:
    count: int = 20
    passes: int = 10
    maximum: int = 40
    tolerance: float | None = None  # Absent in legacy decisions.

    def __post_init__(self):
        if self.tolerance is not None and (
            type(self.tolerance) not in (float, int) or not 0 <= self.tolerance <= 1
        ):
            raise ValueError("Require finalist_tolerance between 0 and 1")
        if (
            any(type(v) is not int for v in (self.count, self.passes, self.maximum))
            or self.count < 0
            or not 1 <= self.passes <= self.maximum
        ):
            raise ValueError(
                "Require finalist_count >= 0 and 1 <= final_passes <= max_final_passes"
            )

    @classmethod
    def resolve(cls, *, count=None, passes=None, maximum=None, tolerance=None, previous=None):
        """Apply explicit overrides to the journal configuration or defaults."""
        options = dict(previous) if previous is not None else {"tolerance": 0.01}
        overrides = dict(count=count, passes=passes, maximum=maximum, tolerance=tolerance)
        options.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**options)

    def record(self):
        return {k: v for k, v in asdict(self).items() if v is not None}

    def check_resume(self, previous):
        if previous is None:
            return
        if (
            self.count < previous["count"]
            or self.passes != previous["passes"]
            or self.maximum != previous["maximum"]
        ):
            raise ValueError(
                "On resume, finalist_count can only increase. Keep final_passes "
                "and max_final_passes unchanged to reuse paired generations."
            )


def decision_id(attrs, screened, count):
    """Keep the original journal keys and isolate each expanded shortlist."""
    tolerance = attrs.get("paired_v1", {}).get("tolerance")
    if tolerance is not None:
        cutoff = attrs.get("selection_max_kld") or attrs.get("max_kld")
        return f"{screened}/{count}/paired_v3/{float(tolerance)}/kl-{cutoff}"
    if (cutoff := attrs.get("selection_max_kld")) is not None:
        return f"{screened}/{count}/kl-{cutoff}"
    original = attrs.get(f"selection_v1/{screened}")
    if (
        original
        and count is not None
        and original.get("config", {}).get("count") != count
    ):
        return f"{screened}/{count}"
    return str(screened)


def shortlist(trials, limit, count, *, evidence=()):
    """Keep only distinct edits tied for best eligible screening compliance."""
    if count < 1:
        return []
    valid = (t for t in trials if all(map(isfinite, t.values)) and t.values[1] < limit)
    seen, selected = set(), []
    for t in sorted(valid, key=lambda t: (-t.values[0], t.values[1], t.number)):
        if selected and t.values[0] < selected[0].values[0]:
            break
        digest = t.user_attrs["digest"]
        if digest not in seen:
            selected.append(t)
            seen.add(digest)
    # A higher-KL combination can tie a saturated screening panel. Give
    # both groups paired evidence without increasing the finalist budget.
    if len(selected) > count and count > 1:
        combined = [t for t in selected if t.user_attrs.get("phase") == "composition"]
        base = [t for t in selected if t.user_attrs.get("phase") != "composition"]
        if evidence and combined:
            # Preserve repeatable leaders and their most promising pairs.
            # Lower KL remains the tie-breaker within each evidence level.
            hits = {r["trial"]: r["matches"] for r in evidence}
            families = {}
            for t in trials:
                if t.number in hits:
                    parent = t.user_attrs["parameters"].get("parent", t.number)
                    families[parent] = max(hits[t.number], families.get(parent, 0))

            def support(t):
                spec = t.user_attrs["parameters"]["composition"]
                if "transfers" in spec or "fold" in spec:
                    return hits.get(spec["anchor_trial"], -1)
                return min(hits.get(spec["anchor_trial"], -1),
                           families.get(spec["donor_trial"], -1))

            base.sort(key=lambda t: -hits.get(t.number, -1))
            combined.sort(key=support, reverse=True)
        slots = min(len(combined), max(count // 2, count - len(base)))
        chosen = {t.number for t in combined[:slots] + base[:count - slots]}
        return [t for t in selected if t.number in chosen]
    return selected[:count]


def _passes(session, prompts, seeds, first, size):
    """Yield complete panels and mark the last one completed by each batch."""
    n = len(prompts)
    # Restart at the original batch boundary so paired draws retain their RNG
    # positions. Discard any leading rows from an already journaled panel.
    start = first * n // size * size
    skip = first * n - start
    pending = []
    total = len(seeds) * n
    for offset in range(start, total, size):
        stop = min(offset + size, total)
        batch = tuple(prompts[i % n] for i in range(offset, stop))
        replies = list(session.generate(batch, seeds[0] + offset))
        if len(replies) != len(batch):
            raise ValueError("Finalist generation returned the wrong number of rows")
        pending.extend(replies[skip:])
        skip = 0
        complete = len(pending) // n * n
        for i in range(0, complete, n):
            yield pending[i : i + n], i + n == complete
        del pending[:complete]


def close(leader, challenger):
    """Raven's paired two-standard-error heuristic, with a one-hit allowance."""
    gaps = [
        a - b
        for a, b in zip(leader["hits_by_seed"], challenger["hits_by_seed"], strict=True)
    ]
    return len(gaps) < 2 or sum(gaps) <= max(1, 2 * stdev(gaps) * sqrt(len(gaps)))


def adaptive_pool(trials, limit, count, draws, evidence):
    """Spend up to the cap on saturated leaders and lower-KL challengers."""
    leaders = shortlist(trials, limit, count, evidence=evidence)
    if not leaders or count <= 1:
        return leaders
    tied = shortlist(trials, limit, len(trials))
    best = tied[0].values[0]
    # Preserve a head-to-head comparison before trading a screening hit for KL.
    protected = min(2, len(leaders)) if best < 1 else 1
    if count <= protected:
        return leaders
    benchmark = median(t.values[1] for t in tied)
    seen = {t.user_attrs["digest"] for t in tied}
    near = sorted(
        (t for t in trials if all(map(isfinite, t.values)) and t.values[1] < benchmark
         and 0 < (best - t.values[0]) * draws <= 1 + 1e-9),
        key=lambda t: (t.values[1], t.number),
    )
    # Spare slots scale with screening saturation. Reserve one challenge when full.
    challengers = []
    for t in near:
        digest = t.user_attrs["digest"]
        if digest not in seen:
            seen.add(digest)
            challengers.append(t)
            if len(challengers) >= max(1, count - len(leaders)):
                break
    if len(leaders) + len(challengers) > count:
        # Allocate base and composition slots after reserving the challenge.
        leaders = shortlist(trials, limit, count - len(challengers), evidence=evidence)
    return leaders + challengers


def compare_round(ranked, tolerance, last):
    """Paired differences are measured in matches per full evaluation pass."""
    leader = ranked[0]
    promoted = set()
    candidates = [leader]
    best_kl = float("inf")
    for row in ranked:
        gaps = [a - b for a, b in zip(leader["hits_by_seed"], row["hits_by_seed"], strict=True)]
        gap = sum(gaps)
        margin = 2 * stdev(gaps) * sqrt(len(gaps)) if len(gaps) > 1 else None
        # Allow one rounding step at an inclusive decimal boundary (e.g. .29 * 200).
        allowance = nextafter(tolerance * row["draws"], inf)
        proven = margin is not None and gap + margin <= allowance
        frontier = row["mean_kl"] < best_kl
        best_kl = min(best_kl, row["mean_kl"])
        row.update(leader=leader["trial"], gap=gap, two_se=margin, frontier=frontier)
        if row is leader:
            reason = "leader"
        elif margin is None or gap <= max(1, margin):
            reason = "close"
        elif frontier and gap <= allowance + margin:
            reason = "competitive_frontier"
        elif proven and row["mean_kl"] < leader["mean_kl"]:
            # A noisier frontier edit may itself fail the paired tolerance.
            reason = "within_tolerance"
        else:
            row["reason"] = "outside_margin"
            continue
        promoted.add(row["trial"])
        row["reason"] = reason
        if row is not leader and proven and (leader["score"] < 1 or gap == 0):
            candidates.append(row)
    if last or len(promoted) == 1:
        winner = min(candidates, key=lambda r: (r["mean_kl"], -r["score"], r["trial"]))
        for row in ranked:
            if row is winner:
                row["reason"] = "selected"
            elif row["trial"] in promoted:
                if leader["score"] == 1 and row["score"] < 1:
                    row["reason"] = "below_perfect"
                else:
                    row["reason"] = "higher_kl" if row in candidates else "tolerance_unproven"
        return set(), winner
    return promoted, leader


def valid_hits(indices, draws):
    """A draw can match once. Repeated prompts still have distinct row indices."""
    return (
        isinstance(indices, list)
        and all(type(i) is int and 0 <= i < draws for i in indices)
        and all(a < b for a, b in zip(indices, indices[1:]))
    )


def validate_selection(selection, trials, limit, *, active=None):
    """Bind a saved decision to the exact completed edits before reuse or export."""
    by_number = {t.number: t for t in trials}
    error = "Inconsistent finalist decision in study journal"
    if not isinstance(selection, dict) or not isinstance(selection.get("finalists"), list):
        raise ValueError(error)
    winner = selection.get("winner")
    if (
        type(winner) is not int or winner not in by_number
        or selection.get("screened") != len(trials)
        or not by_number[winner].values[1] < limit
    ):
        raise ValueError(error)
    rows = selection["finalists"]
    if not rows:
        leaders = active if active is not None else shortlist(trials, limit, 1)
        if selection.get("protocol") != "clear_v1" or [t.number for t in leaders] != [winner]:
            raise ValueError(error)
        return
    if not all(isinstance(r, dict) for r in rows) or rows[0].get("trial") != winner:
        raise ValueError(error)
    seen = set()
    for row in rows:
        number = row.get("trial")
        if type(number) is not int or number in seen or number not in by_number:
            raise ValueError(error)
        seen.add(number)
        trial = by_number[number]
        hits = row.get("hits_by_seed")
        draws = row.get("draws")
        if (
            not row.get("digest") or row["digest"] != trial.user_attrs.get("digest")
            or not trial.values[1] < limit
            or row.get("mean_kl", trial.values[1]) != trial.values[1]
            or type(draws) is not int or draws <= 0 or not isinstance(hits, list)
            or not hits or draws % len(hits)
            or any(type(h) is not int or not 0 <= h <= draws // len(hits) for h in hits)
            or row.get("matches") != sum(hits) or row.get("score") != sum(hits) / draws
        ):
            raise ValueError(error)
    if active is not None and not seen.issubset(t.number for t in active):
        raise ValueError(error)
    if rounds := selection.get("rounds"):
        last = rounds[-1]["results"]
        if selection.get("protocol") == "paired_v3":
            selected = [r["trial"] for r in last if r.get("reason") == "selected"]
        else:
            selected = [r["trial"] for r in last[:1]]
        if selected != [winner] or rows != [r for r in last if r["trial"] == winner] + [
            r for r in last if r["trial"] != winner
        ]:
            raise ValueError(error)


def select(study, trials, session, scorer, seed, limit, config, *, pilot=False, preselected=False):
    """Journal each fresh pass separately from screening and resume by trial and seed."""
    cache = study.user_attrs
    base_count = sum(t.user_attrs.get("phase") != "composition" for t in trials)
    evidence = () if pilot else cache.get(f"composition_pilot/{base_count}/{config.count}", ())
    modern = config.tolerance is not None and not pilot
    count = max(1, config.count)
    if pilot and preselected:
        active = trials
    elif modern:
        active = adaptive_pool(trials, limit, count, len(scorer.prompts), evidence)
    else:
        active = shortlist(trials, limit, count, evidence=evidence)
    if not active:
        return None
    decision = decision_id({**cache, "paired_v1": config.record()}, len(trials), config.count)
    prior = cache.get(f"selection_v1/{decision}")
    if not pilot and prior and prior["config"] == config.record():
        validate_selection(prior, trials, limit, active=active)
        return prior
    if len(active) == 1:
        winner = active[0].number
        print(
            f"[lucid2] Screening winner #{winner} | skipping paired passes",
            flush=True,
        )
        return dict(
            protocol="clear_v1",
            config=config.record(),
            seeds=[],
            screened=len(trials),
            winner=winner,
            finalists=[],
            rounds=[],
        )
    n = len(scorer.prompts)
    local = getattr(session, "local", None)
    size = (
        getattr(getattr(local, "settings", None), "batch_size", None)
        or getattr(local, "batch_size", None)
        or n
    )
    # Batch boundaries affect sampling seeds. Keep the original draw cache intact.
    original_size = cache.get("metadata", {}).get("settings", {}).get("batch_size", size)
    prefix = "paired_v2" if size == original_size else f"paired_v2_batch/{size}"
    groups = dict.fromkeys(scorer.prompts, 0)
    passes = config.passes
    rounds = []
    while True:
        # Seeds identify logical panel offsets. Batches restart at each
        # promotion boundary, so extending a round never changes earlier draws.
        previous = rounds[-1]["passes"] if rounds else 0
        seeds = [seed + n * i for i in range(1, passes + 1)]
        ranked = []
        start = monotonic()
        pending = sum(
            f"{prefix}/{t.number}/{s}" not in cache for t in active for s in seeds
        )
        finished = 0
        print(
            f"[lucid2] Finalists | {len(active)} edits | {passes} paired passes | {pending} new evaluations",
            flush=True,
        )
        for t in active:
            applied = False
            panels = None
            batch_end = False
            batch_passes = batch_hits = 0
            batch_start = monotonic()
            digest = t.user_attrs["digest"]
            hits = []
            grouped = groups.copy()
            try:
                for pass_index, s in enumerate(seeds):
                    key = f"{prefix}/{t.number}/{s}"
                    if key not in cache:
                        if not applied:
                            applied = True
                            if replay(session, t.user_attrs) != digest:
                                raise ValueError(
                                    f"Finalist #{t.number} replay digest mismatch"
                                )
                            panels = _passes(
                                session,
                                scorer.prompts,
                                seeds[previous:],
                                pass_index - previous,
                                size,
                            )
                        replies, batch_end = next(panels)
                        score = scorer.get_score(replies)
                        record = dict(
                            digest=digest, draws=n, hits=list(score.hit_indices)
                        )
                        study.set_user_attr(key, record)
                        cache[key] = record
                        finished += 1
                        batch_passes += 1
                        batch_hits += score.matches
                    elif panels is not None:
                        # A cached pass after a gap still occupies its batch rows.
                        _, batch_end = next(panels)
                    if batch_passes and batch_end:
                        now = monotonic()
                        draws = batch_passes * n
                        eta = (now - start) * (pending - finished) / finished
                        print(
                            f"[lucid2] Finalist #{t.number} | {finished}/{pending} | "
                            f"{batch_hits}/{draws} ({batch_hits / draws:.2%}) | "
                            f"{now - batch_start:.1f}s | round ETA {duration(eta)}",
                            flush=True,
                        )
                        batch_start = now
                        batch_passes = batch_hits = 0
                    record = cache[key]
                    if record["digest"] != digest or record["draws"] != n:
                        raise ValueError("Finalist checkpoint mismatch")
                    indices = record["hits"]
                    if not valid_hits(indices, n):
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
        winner = ranked[0]
        if modern:
            promoted, winner = compare_round(ranked, config.tolerance, passes >= config.maximum)
            if not promoted:
                break
        else:
            if len(ranked) < 2 or passes >= config.maximum:
                break
            promoted = {winner["trial"]}
            for r in ranked[1 : max(2, ceil(len(ranked) / 4))]:
                if close(winner, r):
                    promoted.add(r["trial"])
            if len(promoted) == 1:
                break
        active = [t for t in active if t.number in promoted]
        passes = min(config.maximum, passes * 2)
    return dict(
        protocol="paired_v3" if modern else "paired_v2",
        batch_size=size,
        config=config.record(),
        seeds=seeds,
        screened=len(trials),
        winner=winner["trial"],
        finalists=[winner] + [r for r in ranked if r is not winner],
        rounds=rounds,
    )


def regression_pilot(study, session, scorer, seed, limit, config):
    """Compare near-perfect distinct edits when the pool doubles."""
    history = study.get_trials(deepcopy=False)
    rows = {}
    for t in history:
        a = t.user_attrs
        p = a.get("parameters", {})
        if (t.state.name == "COMPLETE" and a.get("phase") != "composition"
                and p.get("fit") == "regression" and "parent" not in p and "companion" not in p
                and t.values[1] < limit and t.values[0] > 0 and a["matches"] >= len(scorer.prompts) - 1):
            rows.setdefault(a["digest"], t)
    n = len(rows)
    if n < 2 or n & (n - 1):
        return []
    previous = [r for t in history for r in t.user_attrs.get("regression_pilot", ())]
    if any(r["pool"] == n for r in previous):
        return []
    paired = {r["trial"] for r in previous}
    ranked = sorted(rows.values(), key=lambda t: (-t.values[0], t.values[1], t.number))
    incumbent = regression_incumbent(previous, {t.number: t.values[1] for t in ranked})
    challengers = [t for t in ranked if t.number not in paired]
    pair = ranked[:2]
    if incumbent is not None and challengers:
        pair = [next(t for t in ranked if t.number == incumbent), challengers[0]]
    result = select(study, pair, session, scorer, seed, limit,
                    Finalists(2, config.passes, config.passes), pilot=True, preselected=True)
    return [{**{k: r[k] for k in ("trial", "matches", "draws")}, "pool": n}
            for r in result["rounds"][0]["results"]]
