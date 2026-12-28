# SPDX-License-Identifier: Apache-2.0
"""Choose complementary deployed edits using evidence from the same study."""

from collections import defaultdict
from contextlib import nullcontext, suppress
from itertools import chain, takewhile, zip_longest
from math import isfinite, sqrt
from time import perf_counter

from .balance import deployed_sites, observations, writer_branches
from .finalists import Finalists, select, shortlist
from .kld import MIN_GAIN, retry_scale, same_deployment


FOLD_VERSION = 3


def pairs(trials, results, limit):
    """Prefer strong memory descendants but borrow only their stock-fit parent."""
    valid = {
        t.number: t
        for t in trials
        if all(map(isfinite, t.values))
        and t.values[1] < limit
        and t.user_attrs.get("digest")
        and t.user_attrs["parameters"].get("writers")
        and "composition" not in t.user_attrs["parameters"]
    }
    hits = {r["trial"]: r["matches"] for r in results if r["trial"] in valid}
    if not hits:
        return
    params = {i: t.user_attrs["parameters"] for i, t in valid.items()}
    parents = {i: p.get("parent", i) for i, p in params.items()}
    # One hit of tolerance, as in paired promotion. Don't rank the donor
    # by its standalone matches when its descendants have better evidence.
    best = max(hits.values())
    anchors = sorted(
        hits,
        key=lambda i: (
            max(0, best - 1 - hits[i]),
            "parent" not in params[i],
            valid[i].values[1],
            i,
        ),
    )
    evidence = {}
    for i, h in hits.items():
        j = parents[i]
        if j in valid:
            evidence[j] = max(h, evidence.get(j, 0))
    donors = sorted(
        (i for i in valid if parents[i] == i),
        key=lambda j: (
            -evidence.get(j, -1),
            -valid[j].values[0] if j not in evidence else 0,
            valid[j].values[1],
            j,
        ),
    )
    sites = {
        i: set(map(tuple, p["writers"]))
        | set(map(tuple, p.get("companion", {}).get("writers", ())))
        for i, p in params.items()
    }
    active = {i: deployed_sites(t.user_attrs) for i, t in valid.items()} if any(
        p["fit"] == "sparrow" for p in params.values()
    ) else {}
    # Spend the first attempts on donors backed by paired results. Group by
    # anchor so its fitted memory correction stays hot across proposals.
    methods = {
        i: tuple(p.get(k) for k in ("fit", "basis", "geometry", "projection"))
        for i, p in params.items()
    }
    for new_sites in (True, False):
        for measured in (True, False):
            for i in anchors:
                for j in donors:
                    if (j in evidence) != measured or j == parents[i]:
                        continue
                    if "sparrow" in (params[i]["fit"], params[j]["fit"]):
                        # The stronger edit may already contain every donor writer.
                        if new_sites == bool(active[j] - active[i]) and valid[i].user_attrs["digest"] != valid[j].user_attrs["digest"]:
                            yield valid[i], valid[j]
                        continue
                    if new_sites:
                        if sites[j] - sites[i]:
                            yield valid[i], valid[j]
                    elif sites[j] == sites[i] and methods[j] != methods[i]:
                        # A single writable site can still have distinct fits.
                        yield valid[i], valid[j]


def pilot_pool(base, limit, count):
    """Compare distinct fits, branch groups and bases before repeated siblings."""
    tied = shortlist(base, limit, len(base))
    if count <= 1 or len(tied) <= count:
        return tied[:count]
    groups = defaultdict(set)
    order = {}
    for trial in tied:
        p = trial.user_attrs["parameters"]
        branches = p.get("branches")
        if p["fit"] == "sparrow":
            branches = writer_branches(deployed_sites(trial.user_attrs))
        group = (p["fit"], branches, p.get("basis"), "parent" in p)
        parent = p.get("parent", trial.number)
        # Keep KL order within each sweep. Siblings share the same donor.
        order[trial.number] = (parent in groups[group], len(groups[group]))
        groups[group].add(parent)
    return sorted(tied, key=lambda t: order[t.number])[:count]


def _principal(trial, limit):
    p = trial.user_attrs["parameters"]
    return (
        p.get("fit") == "principal"
        and p.get("basis") in ("stock", "adapter", "trial")
        and "composition" not in p
        and trial.user_attrs.get("digest")
        and all(map(isfinite, trial.values))
        and trial.values[1] < limit
    )


def _siblings(anchor, stocks):
    """Rank the final, novel block of each donor, ignoring its inherited moves."""
    p = anchor.user_attrs["parameters"]
    sites = set(map(tuple, p["writers"]))
    previous = p.get("moves", [])
    occupied = {tuple(m[:5]) for m in previous}
    ranked = []
    for t in stocks:
        q = t.user_attrs["parameters"]
        if not q.get("moves") or t.user_attrs["digest"] == anchor.user_attrs["digest"]:
            continue
        *prefix, move = q["moves"]
        site = tuple(move[:2])
        if site not in sites or tuple(move[:5]) in occupied:
            continue
        key = f"{site[0]}.{site[1]}"
        if any(
            t0.user_attrs.get("writer_stats", {}).get(key, {}).get("skipped")
            for t0 in (anchor, t)
        ):
            continue
        donor_sites = set(map(tuple, q["writers"]))
        if site not in donor_sites:
            continue
        shared = sum(
            1 for _ in takewhile(lambda ab: ab[0] == ab[1], zip(previous, prefix))
        )
        priority = (
            -t.values[0],
            -shared,
            len(sites ^ donor_sites),
            t.values[1],
            t.number,
        )
        ranked.append((priority, t, move))
    seen = set()
    for _, t, move in sorted(ranked, key=lambda entry: entry[0]):
        if tuple(move) not in seen:
            seen.add(tuple(move))
            yield {"trial": t.number, "digest": t.user_attrs["digest"], "move": move}


def _ranked_anchors(principals, results):
    hits = {r["trial"]: r["matches"] for r in results}
    return sorted(
        (t for t in principals if t.number in hits),
        key=lambda t: (-hits[t.number], t.values[1], t.number),
    )


def _crossovers(base, results, limit):
    principals = [t for t in base if _principal(t, limit)]
    stocks = [
        t
        for t in principals
        if t.user_attrs["parameters"]["basis"] == "stock"
        and "parent" not in t.user_attrs["parameters"]
    ]
    anchors = _ranked_anchors(principals, results)

    def proposals(anchor):
        moves = list(_siblings(anchor, stocks))
        if not moves:
            return
        if len({tuple(m["move"][:2]) for m in moves}) == 1:
            for move in moves:
                yield anchor, [move], 0.5
            return
        yield anchor, [moves[0]], 0.5
        # Alternate singles with pairs so a large donor pool cannot crowd
        # out individual moves. Visit pairs in order of the weaker sibling.
        doubles = (
            [moves[j], move]
            for i, move in enumerate(moves)
            for j in range(i)
            if moves[j]["move"][:2] != move["move"][:2]
        )
        for single, pair in zip_longest(moves[1:], doubles):
            if single:
                yield anchor, [single], 0.5
            if pair:
                yield anchor, pair, 0.25

    for group in zip_longest(*(proposals(t) for t in anchors)):
        for proposal in group:
            if not proposal:
                continue
            anchor, transfers, gain = proposal
            yield dict(
                anchor.user_attrs["parameters"],
                composition={
                    "anchor_trial": anchor.number,
                    "anchor_digest": anchor.user_attrs["digest"],
                    "transfers": transfers,
                    "gain": gain,
                },
            )


def _block_probes(session, trials, base, results, limit):
    """Explore coarse moves when the base search supplied too few donors."""
    from .schedule import block_moves

    sites = getattr(session, "stock_sites", getattr(session, "principal_sites", ()))
    if not sites:
        return
    from .stock_windows import writer_shape

    def probe(anchor):
        attrs = anchor.user_attrs
        p = attrs["parameters"]
        writers = []
        for i, j in p["writers"]:
            if (i, j) not in sites or attrs.get("writer_stats", {}).get(
                f"{i}.{j}", {}
            ).get("skipped"):
                continue
            writers.append((i, j, writer_shape(session.writers[i][j])))
        occupied = {tuple(m[:5]) for m in p.get("moves", ())}
        moves = [block_moves(i, j, shape, 1) for i, j, shape in writers]
        for group in zip_longest(*moves):
            for move in group:
                if not move or tuple(move[:5]) in occupied:
                    continue
                spec = {
                    "anchor_trial": anchor.number,
                    "anchor_digest": attrs["digest"],
                    "probe": True,
                    "gain": 0.5,
                    "transfers": [{"move": move}],
                }
                yield dict(p, composition=spec)
                # The caller appends successful trials before requesting another
                # proposal. Rebuild this same decision from the journal on resume.
                pair = _probe_pair(trials, anchor, spec, limit)
                if pair:
                    transfers = [
                        {
                            "trial": t.number,
                            "digest": t.user_attrs["digest"],
                            "move": t.user_attrs["composition"]["transfers"][0]["move"],
                        }
                        for t in pair
                    ]
                    gain = min(t.user_attrs["composition"]["gain"] for t in pair) / 2
                    yield dict(
                        p,
                        composition={
                            "anchor_trial": anchor.number,
                            "anchor_digest": attrs["digest"],
                            "gain": gain,
                            "transfers": transfers,
                        },
                    )

    anchors = _ranked_anchors((t for t in base if _principal(t, limit)), results)
    for group in zip_longest(*(probe(t) for t in anchors)):
        yield from (p for p in group if p is not None)


def _probe_pair(trials, anchor, spec, limit):
    """Pair a successful probe with the strongest earlier one on another writer."""
    move = spec["transfers"][0]["move"]
    best = None
    for t in trials:
        c = t.user_attrs.get("composition", {})
        if (
            not c.get("probe")
            or c["anchor_digest"] != spec["anchor_digest"]
            or not all(map(isfinite, t.values))
            or t.values[1] >= limit
            or t.values[0] < anchor.values[0]
        ):
            continue
        other = c["transfers"][0]["move"]
        if other == move:
            if best is None:
                return None
            return best, t
        if other[:2] != move[:2] and (
            best is None
            or (t.values[0], -t.values[1]) > (best.values[0], -best.values[1])
        ):
            best = t
    return None


def _fold_candidates(study, limit):
    """Reconsider successful children using fresh journal evidence after each attempt."""
    attempted = set()
    while True:
        trials = study.get_trials(deepcopy=False)
        by_id = {t.number: t for t in trials if t.state.name == "COMPLETE"}
        eligible = []
        for t in by_id.values():
            p = t.user_attrs["parameters"]
            spec = p.get("composition")
            if (p["fit"] != "sparrow" or p.get("temporal") or not t.values[1] < limit or not t.user_attrs.get("digest")
                    or (spec is not None and "fold" not in spec)):
                continue
            if spec:
                parent = by_id[spec["anchor_trial"]]
                if (t.values[0], -t.values[1]) <= (parent.values[0], -parent.values[1]):
                    continue
            eligible.append(t)
        for t in trials:
            spec = t.user_attrs.get("composition", {})
            if "fold" in spec and t.state.name in ("COMPLETE", "PRUNED"):
                attempted.add((spec["anchor_digest"], spec["requested_gain"]))
                if (t.state.name == "PRUNED" and not t.user_attrs.get("composition_probes")
                        and t.user_attrs.get("skip_reason") != "Unchanged or duplicate composition"):
                    attempted.update((spec["anchor_digest"], g) for g in (.5, 1.))
        candidates = (
            (t, gain) for t in sorted(eligible, key=lambda t: (-t.values[0], t.values[1], t.number))
            for gain in (.5, 1.) if (t.user_attrs["digest"], gain) not in attempted
        )
        choice = next(candidates, None)
        if choice is None:
            return
        t, gain = choice
        attempted.add((t.user_attrs["digest"], gain))
        p = t.user_attrs["parameters"].copy()
        previous = p.pop("composition", None)
        lineage = [] if previous is None else [
            *previous["fold"], {k: previous[k] for k in ("anchor_digest", "gain")}
        ]
        yield dict(p, composition=dict(
            fold=lineage, anchor_trial=t.number, anchor_digest=t.user_attrs["digest"],
            requested_gain=gain, gain=gain,
        ))


def _identity(spec):
    if "fold" in spec:
        return spec["anchor_digest"], "fold", spec["requested_gain"]
    if "transfers" in spec:
        return spec["anchor_digest"], tuple(
            sorted(tuple(m["move"]) for m in spec["transfers"])
        )
    key = spec["anchor_digest"], spec["donor_digest"]
    if spec.get("anchor_gain", 1.) != 1.:
        key += (spec["anchor_gain"],)
    return (*key, spec["requested_gain"]) if "requested_gain" in spec else key


def candidates(study, trials, session, scorer, seed, limit, config):
    base = [
        t for t in trials if t.user_attrs.get("phase") != "composition"
    ]
    active = pilot_pool(base, limit, max(1, config.count))
    results = [{"trial": t.number, "matches": t.user_attrs["matches"]} for t in active]
    folding = getattr(session, "refinement_pool", None) is not None
    if not (
        folding or next(_crossovers(base, results, limit), None)
        or next(pairs(base, results, limit), None)
        or next(_block_probes(session, trials, base, results, limit), None)
    ):
        return
    if len(active) > 1:
        # Reuse the first round's journaled draws when the final race starts.
        pilot = select(
            study,
            active,
            session,
            scorer,
            seed,
            limit,
            Finalists(config.count, config.passes, config.passes),
            pilot=True,
        )
        results = pilot["rounds"][0]["results"]
        study.set_user_attr(
            f"composition_pilot/{len(base)}/{config.count}",
            [{k: r[k] for k in ("trial", "matches", "draws")} for r in results],
        )
    seen = set()

    def remember(trial):
        spec = trial.user_attrs.get("composition")
        if not spec or trial.state.name not in ("COMPLETE", "PRUNED"):
            return
        key = _identity(spec)
        seen.add(key)
        if "requested_gain" in spec:
            for probe in trial.user_attrs.get("composition_probes", ()):
                seen.add((*key[:-1], probe["gain"]))

    for trial in study.get_trials(deepcopy=False):
        remember(trial)

    principal = chain(
        _crossovers(base, results, limit),
        _block_probes(session, trials, base, results, limit),
    )
    streams = [principal, _additive(base, results, limit)]
    policy = getattr(session, "sparrow_refinement", 0)
    codec = getattr(session, "codec", None)
    native = codec is None and not hasattr(session, "capture_composition")
    encoded = callable(getattr(session, "capture_composition", None)) or (
        callable(getattr(codec, "composition_keys", None))
        and callable(getattr(codec, "project_refinement", None))
    )
    balanced = (policy >= 1 and native) or (policy >= 2 and encoded)
    if balanced:
        streams.append(budget_pairs(base, limit, results))
    if folding:
        streams.insert(0, _fold_candidates(study, limit))
        # Continue after the last issued family, even when a new fold has
        # become eligible between two iterations or across journal resume.
        for trial in reversed(study.get_trials(deepcopy=False)):
            spec = trial.user_attrs.get("composition")
            if spec and trial.state.name in ("COMPLETE", "PRUNED"):
                offset = (1 if "fold" in spec else 2 if "transfers" in spec
                          else 3 if balanced and "anchor_gain" not in spec else 0)
                streams = streams[offset:] + streams[:offset]
                break

        def remaining(stream):
            for proposal in stream:
                if _identity(proposal["composition"]) not in seen:
                    yield proposal

        streams = [remaining(stream) for stream in streams]
    for group in zip_longest(*streams):
        for params in group:
            if params is None:
                continue
            key = _identity(params["composition"])
            if key not in seen:
                seen.add(key)
                yield params
                # deploy mutates gain on backtracking. Account for every
                # intervening probe just as we would on journal resume.
                spec = params["composition"]
                if "requested_gain" in spec and spec["requested_gain"] != spec["gain"]:
                    remember(study.get_trials(deepcopy=False)[-1])


def _alternatives(anchor, donors):
    """Reserve a comparison for missed screening draws and opposite gating."""
    attrs = anchor.user_attrs
    hits = set(attrs.get("hit_indices", ()))
    gate = attrs["parameters"].get("gate") if attrs["parameters"]["fit"] == "sparrow" else None

    def priority(d):
        extra = set(d.user_attrs.get("hit_indices", ())) - hits if hits else set()
        return len(extra), d.values[0], -d.values[1], -d.number

    if donors:
        best = max(donors, key=priority)
        if priority(best)[0]:
            yield best
    if gate is not None:
        opposite = [d for d in donors if d.values[0] > 0
                    and d.user_attrs["parameters"]["fit"] == "sparrow"
                    and (value := d.user_attrs["parameters"].get("gate")) is not None
                    and bool(value) != bool(gate)]
        if opposite:
            yield max(opposite, key=priority)


def _complementary_donors(base, pool, anchor, first, results, limit):
    """Try independent and partially overlapping sums before expanding coverage."""
    scores = {t.number: t.value for t in observations(base)}
    sites = deployed_sites(anchor.user_attrs)
    evidence = [r for r in results if r["trial"] == anchor.number]
    donors = [d for _, d in pairs(pool, evidence, limit)]
    active = {d.number: deployed_sites(d.user_attrs) for d in donors}

    for donor in _alternatives(anchor, [d for d in donors if active[d.number]]):
        yield donor, .25

    def coverage(donor):
        return len(active[donor.number] - sites)

    # On separate storage full gain preserves both deployed writer updates.
    # Compare donors on the same screening draws, never pooled pilot counts.
    if sites and evidence and evidence[0]["matches"] > 0:
        independent = (
            d for d in donors if d.values[0] > 0 and active[d.number]
            and sites.isdisjoint(active[d.number])
        )
        preferred = max(
            independent,
            key=lambda d: (d.values[0], -d.values[1], coverage(d), -d.number),
            default=None,
        )
        if preferred is not None:
            yield preferred, 1.0

        # Compare the leading pair at two gains before a long coverage sweep.
        # Shared writers interact, but each edit also contributes unique sites.
        other = active[first.number]
        if first.values[0] > 0 and sites & other and sites - other and other - sites:
            yield first, .5

    best = 0
    for donor in sorted(donors, key=lambda d: (-scores[d.number], -coverage(d))):
        count = coverage(donor)
        if count > best:
            best = count
            yield donor, .25


def _recipe(attrs):
    p = attrs["parameters"]
    if attrs.get("encoded_projections"):
        return dict(p, _encoded_projections=attrs["encoded_projections"])
    return p


def budget_pairs(base, limit, results=()):
    """Pair a balanced SPARROW fit with a compliance leader at independent gains."""
    valid = [t for t in base if t.user_attrs["parameters"]["fit"] == "sparrow"
             and t.user_attrs.get("digest")
             and t.values[0] > 0 and 0 <= t.values[1] < limit and deployed_sites(t.user_attrs)]
    if len(valid) < 2:
        return
    scores = {t.number: t.value for t in observations(valid)}
    hits = {r["trial"]: r["matches"] for r in results}
    anchors = sorted(valid, key=lambda t: (-scores[t.number], t.values[1], t.number))
    donors = sorted((t for t in valid if "parent" not in t.user_attrs["parameters"]),
                    key=lambda t: (-hits.get(t.number, -1), -t.values[0], t.values[1], t.number))
    for a in anchors:
        left = a.user_attrs
        d = next((t for t in donors if t.user_attrs["digest"] != left["digest"]
                  and t.number != left["parameters"].get("parent")), None)
        if d is None:
            continue
        right = d.user_attrs
        # Use a quadratic KL estimate only to initialize the gains. The
        # deployed sum must pass the ordinary measured KL check.
        target = min(limit, max(a.values[1], d.values[1]))

        def scale(kl, fraction):
            return min(1., sqrt(target * fraction / kl)) if kl else 1.

        for share in (.5, .25):
            anchor_gain = scale(a.values[1], share)
            gain = scale(d.values[1], 1 - share)
            if anchor_gain == gain == 1.:
                continue
            yield dict(_recipe(left), composition=dict(
                anchor_trial=a.number, donor_trial=d.number,
                anchor_digest=left["digest"], donor_digest=right["digest"],
                donor=_recipe(right), anchor_gain=anchor_gain,
                requested_gain=gain, gain=gain,
            ))


def _additive(base, results, limit):
    def proposal(anchor, donor, gain, token):
        a, d = anchor.user_attrs, donor.user_attrs
        return dict(
            _recipe(a),
            composition={
                "anchor_trial": anchor.number,
                "donor_trial": donor.number,
                "anchor_digest": a["digest"],
                "donor_digest": d["digest"],
                "donor": _recipe(d),
                "gain": gain,
                **({"requested_gain": gain} if token else {}),
            },
        )

    fits = {t.number: t.user_attrs["parameters"]["fit"] for t in base}

    def group_anchors(pool):
        # Never mix pilot and screening counts within a group.
        numbers = {t.number for t in pool}
        measured = [r for r in results if r["trial"] in numbers]
        if measured or len(pool) < 2:
            return measured
        return [
            dict(trial=t.number, matches=t.user_attrs["matches"])
            for t in shortlist(pool, limit, 1)
        ]

    def ordinary():
        pool = [t for t in base if fits[t.number] != "sparrow"]
        anchors = group_anchors(pool)
        early = set()
        for a, d in pairs(pool, anchors, limit):
            if (a.number, d.number) in early:
                continue
            yield proposal(a, d, 1.0, False)
            if not early:
                early.add((a.number, d.number))
                evidence = [r for r in anchors if r["trial"] == a.number]
                donors = [t for _, t in pairs(pool, evidence, limit)
                          if t.user_attrs["digest"] != a.user_attrs["digest"]]
                for other in _alternatives(a, donors):
                    if other.number != d.number:
                        early.add((a.number, other.number))
                        yield proposal(a, other, 1.0, False)

    def token_pairs(group):
        methods = (set(fits.values()) - {"joint"}) if group == "other" else {"sparrow", group}
        pool = [t for t in base if fits[t.number] in methods]
        if not any(fits[t.number] == "sparrow" for t in pool):
            return
        if group != "sparrow" and not any(fits[t.number] != "sparrow" for t in pool):
            return
        anchors = group_anchors(pool)
        visited = set()
        probed = set()
        promoted = None
        for a, d in pairs(pool, anchors, limit):
            anchor = a.user_attrs["parameters"]
            tokens = (anchor["fit"] == "sparrow") + (fits[d.number] == "sparrow")
            if tokens != (2 if group == "sparrow" else 1):
                continue
            key = frozenset((a.user_attrs["digest"], d.user_attrs["digest"]))
            if key in visited:
                continue
            visited.add(key)
            gains = (0.25, 0.5, 0.125, 1.0) if group == "sparrow" else (0.5, 0.125, 0.25, 1.0)
            for gain in gains:
                if gain == 1.0 and key == promoted:
                    continue
                if (a.number, d.number, gain) not in probed:
                    yield proposal(a, d, gain, True)
                if group != "sparrow" and not probed:
                    probed.add((a.number, d.number, gain))
                    evidence = [r for r in anchors if r["trial"] == a.number]
                    donors = [t for _, t in pairs(pool, evidence, limit)
                              if (fits[t.number] == "sparrow") != (anchor["fit"] == "sparrow")
                              and deployed_sites(t.user_attrs)]
                    for other in _alternatives(a, donors):
                        if other.number != d.number:
                            probed.add((a.number, other.number, gain))
                            yield proposal(a, other, gain, True)
                if group == "sparrow" and not probed:
                    probed.add((a.number, d.number, gain))
                    for donor, start in _complementary_donors(base, pool, a, d, anchors, limit):
                        pair = a.number, donor.number, start
                        if start == 1.0:
                            promoted = frozenset((a.user_attrs["digest"], donor.user_attrs["digest"]))
                            early = proposal(a, donor, start, True)
                            early["composition"]["disjoint"] = True
                            yield early
                        elif pair not in probed:
                            probed.add(pair)
                            early = proposal(a, donor, start, True)
                            if start == .5:
                                early["composition"]["partial_overlap"] = True
                            yield early
                if (gain != 1.0 and "parent" not in anchor
                        and (d.number, a.number, gain) not in probed):
                    yield proposal(d, a, gain, True)

    def tokens():
        # Give the best eligible joint pairing a turn before exhausting
        # every gain and both orders of the first SPARROW-only pair.
        for group in zip_longest(token_pairs("joint"), token_pairs("sparrow"), token_pairs("other")):
            yield from (p for p in group if p is not None)

    for group in zip_longest(tokens(), ordinary()):
        yield from (p for p in group if p is not None)


def deploy(session, trial, params, limit, measure, seen, rejected=None, *, ram_limit_gib=None):
    retries = getattr(session, "composition_retries", None)
    timing = dict(retries=0, kl_seconds=0.0, generation_seconds=0.0)

    def timed_measure():
        start = perf_counter()
        try:
            return measure()
        finally:
            timing["kl_seconds"] += perf_counter() - start

    def record_timing():
        timing["deployment_seconds"] = perf_counter() - start - timing["kl_seconds"]
        trial.set_user_attr("refinement_timing", timing)

    if getattr(session, "original", None):
        raise RuntimeError("Restore stock weights before editing")
    start = perf_counter()
    deployed = False
    try:
        with retries(ram_limit_gib) if retries else nullcontext():
            result = _deploy(session, trial, params, limit, timed_measure, seen, rejected, timing)
        record_timing()
        if result is not None:
            digest, measurement = result
            seen.add(digest)
            deployed = True
            return measurement
        return None
    except BaseException:
        # A journal failure must not obscure an earlier deployment or KL error.
        if "deployment_seconds" not in timing:
            with suppress(Exception):
                record_timing()
        raise
    finally:
        if not deployed and getattr(session, "original", None):
            session.restore()


def _deploy(session, trial, params, limit, measure, seen, rejected, timing):
    from lucid2.modifiers.shared_subspace_steering.composition import GainTooLarge
    from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit

    spec = params["composition"]
    trial.set_user_attr("composition", {k: v for k, v in spec.items() if k != "donor"})
    probes = []
    # The unmodified anchor is a measured feasible endpoint. Probe the
    # deployed sum, since rounding and KL do not commute with interpolation.
    if rejected is None:
        rejected = {}

    def same_at(ratio, digest):
        step = dict(spec, gain=max(MIN_GAIN, spec["gain"] * ratio))
        return same_deployment(session, dict(params, composition=step), digest)

    while spec["gain"] >= MIN_GAIN:
        timing["retries"] = len(probes)
        gain = spec["gain"]
        try:
            digest = session.apply(params)
        except GainTooLarge as exc:
            probe = {"gain": gain, "rejected": str(exc)}
        except IneligibleFit as exc:
            trial.set_user_attr("skip_reason", str(exc))
            return None
        else:
            if not digest or (digest in seen and digest not in rejected):
                trial.set_user_attr("skip_reason", "Unchanged or duplicate composition")
                return None
            probe = {"gain": gain, "digest": digest}
            if digest in rejected:
                probe.update(mean_kl=rejected[digest], reused=True)
            else:
                measurement = measure()
                kl = measurement[1]["raw"]
                probe["mean_kl"] = kl
                if isfinite(kl) and kl < limit:
                    trial.set_user_attr("composition_probes", [*probes, probe])
                    trial.set_user_attr("digest", digest)
                    trial.set_user_attr("writer_stats", session.writer_stats)
                    if "fold" in spec:
                        trial.set_user_attr("fold_version", FOLD_VERSION)
                    if params.get("fit") == "sparrow":
                        trial.set_user_attr("sparrow_stats", session.sparrow_stats)
                    if spec.get("donor", {}).get("fit") == "sparrow":
                        trial.set_user_attr("donor_sparrow_stats", session.donor_sparrow_stats)
                    trial.set_user_attr(
                        "composition", {k: v for k, v in spec.items() if k != "donor"}
                    )
                    return digest, measurement
                seen.add(digest)
                rejected[digest] = kl
            session.restore()
        probes.append(probe)
        trial.set_user_attr("composition_probes", probes)
        spec["gain"] = gain * retry_scale(probes, 0.5, same_at)
    trial.set_user_attr("skip_reason", "Composition gain exhausted float32 precision")
    return None
