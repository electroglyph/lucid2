# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Deterministic matched windows and compliance-only Gaussian process refinement."""

import numpy as np


def locations(session):
    for source, window in session.windows:
        yield dict(
            source=source,
            fit="regression",
            writers=[[i, 0] for i in window],
            rank=4,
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


def features(p, depth):
    ids = [i for i, j in p["writers"]]
    return [
        p["source"] / depth,
        min(ids) / depth,
        max(ids) / depth,
        *(
            float(p["fit"] == key)
            for key in ("regression", "suppression", "redirection")
        ),
        p.get("rank", 0) / 8,
        np.log10(p.get("ridge", 1)) / 4,
        p.get("strength", 0) / 12,
        np.log10(p.get("preserve", 1)) / 4,
        p.get("gamma", 0) / 4,
        p.get("fraction", 0),
    ]


def refine(plan, completed, seed, depth):
    # Restart from journal history on every ask, including after interruption.
    rng = np.random.default_rng(seed)
    candidates = []
    for index in rng.integers(len(plan), size=128):
        p = plan[index].copy()
        if p["fit"] == "regression":
            p.update(
                rank=int(rng.choice([1, 2, 4, 8])),
                ridge=10 ** rng.uniform(-3, 2),
                strength=rng.uniform(0.5, 12),
            )
        else:
            p.update(preserve=10 ** rng.uniform(-3, 2))
            if p["fit"] == "redirection":
                p.update(gamma=rng.uniform(0.1, 4), fraction=rng.uniform(0.01, 1))
        candidates.append(p)
    if not completed:
        return candidates
    x = np.array([features(t.user_attrs["parameters"], depth) for t in completed])
    z = np.array([features(p, depth) for p in candidates])
    y = np.array([t.value for t in completed])

    def kernel(a, b):
        return np.exp(-2 * ((a[:, None] - b) ** 2).sum(-1))

    k = kernel(x, x) + np.eye(len(x)) * 1e-5
    cross = kernel(x, z)
    weights = np.linalg.solve(k, cross)
    mean = (y - y.mean()) @ weights
    std = np.sqrt(np.maximum(0, 1 - (weights * cross).sum(0)))
    return [candidates[i] for i in np.argsort(-(mean + max(0.05, y.std()) * std))]


def scheduler(session, startup, seed):
    plan = list(locations(session))

    def propose(trial):
        done = [t for t in trial.study.trials if t.state.name == "COMPLETE"]
        i = trial.number
        cursor = max((t.user_attrs.get("cursor", 0) for t in done), default=0)
        options = plan[cursor : cursor + 12] if i < startup else []
        count = len(options)
        options.extend(refine(plan, done, seed + i, len(session.local.get_layers())))
        seen = {t.user_attrs["digest"] for t in done}
        for attempt, p in enumerate(options[:16]):
            digest = session.apply(p)
            if digest and digest not in seen:
                trial.set_user_attr("cursor", cursor + min(count, attempt + 1))
                trial.set_user_attr("digest", digest)
                trial.set_user_attr("duplicates", attempt)
                return p
            session.restore()
        return None

    return propose
