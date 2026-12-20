# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Deterministic matched windows and compliance-only Gaussian process refinement."""

from itertools import chain, islice


def locations(session):
    counters = {}
    for p in _locations(session):
        fit = p["fit"]
        p["location"] = counters.get(fit, 0)
        counters[fit] = p["location"] + 1
        yield p


def _locations(session):
    for source, window in session.windows:
        yield dict(
            source=source,
            fit="regression",
            writers=[[i, 0] for i in window],
            rank=4,
            preservation="balanced",
            ridge=1.0,
            strength=4.0,
        )
        sites = [list(k) for k in sorted(session.eligible) if k[0] in window]
        if sites:
            yield dict(
                source=source,
                fit="suppression",
                writers=sites,
                gamma=0.0,
                fraction=0.0,
                preserve=1.0,
            )
            yield dict(
                source=source,
                fit="redirection",
                writers=sites,
                gamma=1.0,
                fraction=0.25,
                preserve=1.0,
            )


def scheduler(session, startup, seed):
    plan = list(locations(session))

    def propose(trial):
        done = [t for t in trial.study.trials if t.state.name == "COMPLETE"]
        i = trial.number
        cursor = max((t.user_attrs.get("cursor", 0) for t in done), default=0)
        options = plan[cursor : cursor + 12] if i < startup else []
        count = len(options)
        from .sampler import proposals

        candidates = chain(options, proposals(plan, done, seed + i))
        seen = {t.user_attrs["digest"] for t in done}
        for attempt, p in enumerate(islice(candidates, 16)):
            digest = session.apply(p)
            if digest and digest not in seen:
                trial.set_user_attr("cursor", cursor + min(count, attempt + 1))
                trial.set_user_attr("digest", digest)
                trial.set_user_attr("duplicates", attempt)
                return p
            session.restore()
        return None

    return propose
