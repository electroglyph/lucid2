"""Derive exploration and screening progress from completed journal rows."""

from collections import Counter


def summary(rows, limit, metadata):
    best = None
    last = None
    locations = set()
    fits = Counter()
    duplicates = attempts = 0
    for index, row in enumerate(rows):
        p = row.get("parameters", {})
        if "fit" in p:
            fits[p["fit"]] += 1
            if "location" in p:
                locations.add((p["fit"], p["location"]))
        skipped = row.get("duplicates", 0)
        duplicates += skipped
        attempts += row.get("proposal_attempts", 1 + skipped)
        if limit is None or row.get("mean_kl", float("inf")) < limit:
            quality = row["score"], -row.get("mean_kl", 0)
            if best is None or quality > best:
                best, last = quality, index
    return dict(
        since_improvement=None if last is None else len(rows) - 1 - last,
        duplicate_rate=duplicates / attempts if attempts else 0,
        locations_seen=len(locations),
        locations_total=sum(metadata.get("plan_counts", {}).values()) or None,
        by_fit=dict(fits),
    )
