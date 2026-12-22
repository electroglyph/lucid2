# SPDX-License-Identifier: Apache-2.0
"""Choose complementary deployed edits using evidence from the same study."""

from collections import defaultdict
from math import isfinite

from .finalists import Finalists, select, shortlist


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


def candidates(study, trials, session, scorer, seed, limit, config):
    base = [t for t in trials if t.user_attrs.get("phase") != "composition"]
    active = pilot_pool(base, limit, max(1, config.count))
    results = [{"trial": t.number, "matches": t.user_attrs["matches"]} for t in active]
    if not next(pairs(base, results, limit), None):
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
    seen = {
        (c["anchor_digest"], c["donor_digest"])
        for t in study.get_trials(deepcopy=False)
        if t.state.name in ("COMPLETE", "PRUNED")
        and (c := t.user_attrs.get("composition"))
    }

    def recipe(attrs):
        p = attrs["parameters"]
        if attrs.get("encoded_projections"):
            return dict(p, _encoded_projections=attrs["encoded_projections"])
        return p

    for anchor, donor in pairs(base, results, limit):
        a, d = anchor.user_attrs, donor.user_attrs
        key = a["digest"], d["digest"]
        if key in seen:
            continue
        seen.add(key)
        yield dict(
            recipe(a),
            composition={
                "anchor_trial": anchor.number,
                "donor_trial": donor.number,
                "anchor_digest": key[0],
                "donor_digest": key[1],
                "donor": recipe(d),
                "gain": 1.0,
            },
        )


def deploy(session, trial, params, limit, measure, seen):
    from lucid2.modifiers.shared_subspace_steering.composition import GainTooLarge
    from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit

    spec = params["composition"]
    trial.set_user_attr("composition", {k: v for k, v in spec.items() if k != "donor"})
    probes = []
    # The unmodified anchor is a measured feasible endpoint. Probe the
    # deployed sum, since rounding and KL do not commute with interpolation.
    while True:
        gain = spec["gain"]
        try:
            digest = session.apply(params)
        except GainTooLarge as exc:
            probes.append({"gain": gain, "rejected": str(exc)})
            trial.set_user_attr("composition_probes", probes)
            spec["gain"] = gain / 2
            continue
        except IneligibleFit as exc:
            trial.set_user_attr("skip_reason", str(exc))
            return None
        if not digest or digest in seen:
            trial.set_user_attr("skip_reason", "Unchanged or duplicate composition")
            return None
        seen.add(digest)
        measurement = measure()
        kl = measurement[1]["raw"]
        probes.append({"gain": gain, "digest": digest, "mean_kl": kl})
        trial.set_user_attr("composition_probes", probes)
        if isfinite(kl) and kl < limit:
            trial.set_user_attr("digest", digest)
            trial.set_user_attr("writer_stats", session.writer_stats)
            trial.set_user_attr(
                "composition", {k: v for k, v in spec.items() if k != "donor"}
            )
            return measurement
        session.restore()
        spec["gain"] = gain / 2
