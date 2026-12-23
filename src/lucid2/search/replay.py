"""Reapply the recorded edit, including the packing decisions made during screening."""


def replay(session, row):
    params = row["parameters"]
    if row.get("encoded_projections"):
        params = dict(params, _encoded_projections=row["encoded_projections"])
    digest = session.apply(params)
    if params.get("fit") == "sparrow" and "sparrow_stats" in row:
        if row["sparrow_stats"].get("capture_digest") != session.sparrow_stats["capture_digest"]:
            session.restore()
            raise ValueError("SPARROW capture differs from the journal")
    return digest
