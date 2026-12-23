"""Reapply the recorded edit, including the packing decisions made during screening."""


def replay(session, row):
    params = row["parameters"]
    if row.get("encoded_projections"):
        params = dict(params, _encoded_projections=row["encoded_projections"])
    digest = session.apply(params)
    for component, key in (
        (params, "sparrow_stats"),
        (params.get("composition", {}).get("donor", {}), "donor_sparrow_stats"),
    ):
        if component.get("fit") == "sparrow" and key in row:
            if row[key].get("capture_digest") != getattr(session, key)["capture_digest"]:
                session.restore()
                raise ValueError("SPARROW capture differs from the journal")
    return digest
