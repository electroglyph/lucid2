# SPDX-License-Identifier: Apache-2.0
"""Choose complementary deployed edits using evidence from the same study."""

from collections import defaultdict
from itertools import chain, takewhile, zip_longest
from math import isfinite

from .finalists import Finalists, select, shortlist
from .kld import MIN_GAIN, retry_scale, same_deployment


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
                        if new_sites == bool(sites[j] - sites[i]) and valid[i].user_attrs["digest"] != valid[j].user_attrs["digest"]:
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
        group = (p["fit"], p.get("branches"), p.get("basis"), "parent" in p)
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


def _feedback(study, base, limit):
    eligible = shortlist(base, limit, 1)
    if not eligible:
        return
    anchor = eligible[0]
    attrs = anchor.user_attrs
    history = []
    for _ in range(2):
        spec = dict(anchor_trial=anchor.number, anchor_digest=attrs["digest"],
                    gain=1.0, feedback=history)

        def previous():
            for t in study.get_trials(deepcopy=False):
                other = t.user_attrs.get("composition", {})
                if (other.get("anchor_trial") == anchor.number and other.get("feedback") == history
                        and t.state.name in ("COMPLETE", "PRUNED")):
                    return t

        prior = previous()
        if prior is None:
            yield dict(attrs["parameters"], composition=spec)
            prior = previous()
        if prior is None or prior.state.name != "COMPLETE" or prior.values[0] < anchor.values[0]:
            return
        history = [dict(gain=prior.user_attrs["composition"]["gain"],
                        digest=prior.user_attrs["digest"], trial=prior.number)]


def _identity(spec):
    if "feedback" in spec:
        return spec["anchor_digest"], "feedback", len(spec["feedback"])
    if "transfers" in spec:
        return spec["anchor_digest"], tuple(
            sorted(tuple(m["move"]) for m in spec["transfers"])
        )
    key = spec["anchor_digest"], spec["donor_digest"]
    return (*key, spec["requested_gain"]) if "requested_gain" in spec else key


def candidates(study, trials, session, scorer, seed, limit, config):
    base = [
        t for t in trials if t.user_attrs.get("phase") != "composition"
    ]
    if getattr(session, "sparrow_feedback", None) is not None:
        from lucid2.modifiers.shared_subspace_steering.feedback import supported

        anchors = [t for t in base if t.user_attrs["parameters"]["fit"] == "sparrow"
                   and supported(session, t.user_attrs["parameters"])]
        if anchors:
            yield from _feedback(study, anchors, limit)
        else:
            print("[lucid2] Skipping SPARROW feedback, no dense attention anchor", flush=True)
    active = pilot_pool(base, limit, max(1, config.count))
    results = [{"trial": t.number, "matches": t.user_attrs["matches"]} for t in active]
    if not (
        next(_crossovers(base, results, limit), None)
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
                seen.add((*key[:2], probe["gain"]))

    for trial in study.get_trials(deepcopy=False):
        remember(trial)

    principal = chain(
        _crossovers(base, results, limit),
        _block_probes(session, trials, base, results, limit),
    )
    streams = principal, _additive(base, results, limit)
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


def _additive(base, results, limit):
    def recipe(attrs):
        p = attrs["parameters"]
        if attrs.get("encoded_projections"):
            return dict(p, _encoded_projections=attrs["encoded_projections"])
        return p

    def proposal(anchor, donor, gain, token):
        a, d = anchor.user_attrs, donor.user_attrs
        return dict(
            recipe(a),
            composition={
                "anchor_trial": anchor.number,
                "donor_trial": donor.number,
                "anchor_digest": a["digest"],
                "donor_digest": d["digest"],
                "donor": recipe(d),
                "gain": gain,
                **({"requested_gain": gain} if token else {}),
            },
        )

    # Reserve alternating opportunities for the existing non-token pairs.
    def ordinary():
        for a, d in pairs(base, results, limit):
            if "sparrow" not in (a.user_attrs["parameters"]["fit"], d.user_attrs["parameters"]["fit"]):
                yield proposal(a, d, 1.0, False)

    def token_pairs():
        if not any(t.user_attrs["parameters"]["fit"] == "sparrow" for t in base):
            return
        visited = set()
        for a, d in pairs(base, results, limit):
            anchor = a.user_attrs["parameters"]
            if "sparrow" not in (anchor["fit"], d.user_attrs["parameters"]["fit"]):
                continue
            key = frozenset((a.user_attrs["digest"], d.user_attrs["digest"]))
            if key in visited:
                continue
            visited.add(key)
            for gain in (0.5, 0.125, 0.25, 1.0):
                yield proposal(a, d, gain, True)
                if gain != 1.0 and "parent" not in anchor:
                    yield proposal(d, a, gain, True)

    for group in zip_longest(token_pairs(), ordinary()):
        yield from (p for p in group if p is not None)


def deploy(session, trial, params, limit, measure, seen, rejected=None):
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
                seen.add(digest)
                measurement = measure()
                kl = measurement[1]["raw"]
                probe["mean_kl"] = kl
                if isfinite(kl) and kl < limit:
                    trial.set_user_attr("composition_probes", [*probes, probe])
                    trial.set_user_attr("digest", digest)
                    trial.set_user_attr("writer_stats", session.writer_stats)
                    if params.get("fit") == "sparrow":
                        trial.set_user_attr("sparrow_stats", session.sparrow_stats)
                    if spec.get("donor", {}).get("fit") == "sparrow":
                        trial.set_user_attr("donor_sparrow_stats", session.donor_sparrow_stats)
                    trial.set_user_attr(
                        "composition", {k: v for k, v in spec.items() if k != "donor"}
                    )
                    return measurement
                rejected[digest] = kl
            session.restore()
        probes.append(probe)
        trial.set_user_attr("composition_probes", probes)
        spec["gain"] = gain * retry_scale(probes, 0.5, same_at)
    trial.set_user_attr("skip_reason", "Composition gain exhausted float32 precision")
    return None
