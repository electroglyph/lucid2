"""Reapply the recorded edit, including the packing decisions made during screening."""


def replay(session, row):
    params = row["parameters"]
    if row.get("encoded_projections"):
        params = dict(params, _encoded_projections=row["encoded_projections"])
    return session.apply(params)
