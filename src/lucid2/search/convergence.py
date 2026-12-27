"""Derive exploration and screening progress from completed journal rows."""

from collections import Counter


def summary(rows, limit, metadata):
    best = None
    last = compliance = frontier_gain = None
    frontier = {}
    locations = set()
    fits = Counter()
    branches = Counter()
    bases = Counter()
    oblique_bases = Counter()
    duplicates = attempts = 0
    for index, row in enumerate(rows):
        p = row.get("parameters", {})
        if "fit" in p:
            fits[p["fit"]] += 1
            if p["fit"] in ("joint", "oblique") and "branches" in p:
                branches[p["branches"]] += 1
                if "basis" in p:
                    counts = oblique_bases if p["fit"] == "oblique" else bases
                    counts[p["basis"]] += 1
        # Refitted trials are derived from observations outside the startup grid.
        if "location" in p and "template" not in p:
            locations.add((p["fit"], p["location"]))
        skipped = row.get("duplicates", 0)
        duplicates += skipped
        attempts += row.get("proposal_attempts", 1 + skipped)
        if limit is None or row.get("mean_kl", float("inf")) < limit:
            score, cost = row["score"], row.get("mean_kl", 0)
            quality = score, -cost
            if best is None or score > best[0]:
                compliance = index
            # Keep one cheapest eligible deployment per nondominated score.
            if not any(s >= score and k <= cost for s, (k, _) in frontier.items()):
                frontier = {s: point for s, point in frontier.items()
                            if s > score or point[0] < cost}
                frontier[score] = cost, row.get("trial", index)
                frontier_gain = index
            if best is None or quality > best:
                best, last = quality, index

    def since(index):
        return None if index is None else len(rows) - 1 - index

    return dict(
        since_improvement=since(last),
        since_compliance_gain=since(compliance),
        since_frontier_gain=since(frontier_gain),
        frontier=[dict(trial=n, score=s, mean_kl=k)
                  for s, (k, n) in sorted(frontier.items(), reverse=True)],
        duplicate_rate=duplicates / attempts if attempts else 0,
        locations_seen=len(locations),
        locations_total=sum(metadata.get("plan_counts", {}).values()) or None,
        by_fit=dict(fits),
        **({"by_joint_basis": dict(bases)} if bases else {}),
        **({"by_oblique_basis": dict(oblique_bases)} if oblique_bases else {}),
        **({"by_writer_group": dict(branches)} if branches else {}),
    )


def plateau(rows, limit, patience, delta, startup):
    """Compare the best eligible screening results before and within the patience window."""
    if patience is None or len(rows) <= patience:
        return False
    if len(rows) - patience < (startup or 0):
        return False
    if any(r.get("phase") == "startup" for r in rows[-patience:]):
        return False

    def best(group):
        return max(
            (
                (r["score"], -r.get("mean_kl", 0))
                for r in group
                if limit is None or r["mean_kl"] < limit
            ),
            default=None,
        )

    prior = best(rows[:-patience])
    if prior is None:
        return False
    # Measure cumulative compliance against the pre-window reference.
    # Only a tie with the leader at the time can count as a KL gain.
    leader = prior
    for row in rows[-patience:]:
        if limit is not None and row["mean_kl"] >= limit:
            continue
        score, cost = row["score"], row.get("mean_kl", 0)
        if score > leader[0]:
            if score == 1 or score > prior[0] + delta:
                return False
            leader = score, -cost
        elif score == leader[0] and -cost > leader[1]:
            return False
    return True
