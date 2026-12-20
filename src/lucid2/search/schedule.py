# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Deterministic matched windows and compliance-only Gaussian process refinement."""

from itertools import chain, islice


def locations(session):
    counters = {}
    parallel = bool(getattr(session, "injection", None))
    for p in stream_locations(session) if parallel else _locations(session):
        fit = p["fit"]
        p["location"] = counters.get(fit, 0)
        counters[fit] = p["location"] + 1
        yield p


def stream_locations(session):
    """Round-robin screened sources before expanding any one source's windows."""
    from collections import defaultdict
    from itertools import zip_longest

    from lucid2.modifiers.shared_subspace_steering.streams import stream_basis

    groups = defaultdict(list)
    for p in _locations(session):
        groups[p["source"]].append(p)
    for index, (source, choices) in enumerate(groups.items()):
        contrast = session.g[source].mean(0) - session.b[source].mean(0)
        rank = stream_basis(contrast, 8).shape[1]
        # Alternate the screened leader with a narrow, local intervention.
        if index % 2 == 0:
            choices.sort(key=lambda p: p["writers"] != [[source, 0]])
        for p in choices:
            p.update(rank=rank, strength=1.0, input_fit="displacement")
            if session.guards:
                p["guard"] = True
            if len(p["writers"]) == 1:
                del p["decay"]
            if p["center"] == p["writers"][-1][0]:
                del p["edge"]
    for group in zip_longest(*groups.values()):
        yield from (p for p in group if p is not None)


def _locations(session):
    ridge_sites = set()
    for source, window in session.windows:
        yield {
            "source": source,
            "fit": "regression",
            "writers": [[i, 0] for i in window],
            "rank": 4,
            "preservation": "balanced",
            "ridge": 1.0,
            "strength": 4.0,
            "center": min(window, key=lambda i: abs(2 * i - window[0] - window[-1])),
            "decay": 1.0,
            "edge": 1.0,
        }
        sites = [list(k) for k in sorted(session.eligible) if k[0] in window]
        # Ridge uses the local direction, independent of the regression source.
        key = tuple(map(tuple, sites))
        if sites and key not in ridge_sites:
            ridge_sites.add(key)
            yield {
                "source": source,
                "fit": "suppression",
                "writers": sites,
                "gamma": 0.0,
                "fraction": 0.0,
                "preserve": 1.0,
            }
            yield {
                "source": source,
                "fit": "redirection",
                "writers": sites,
                "gamma": 1.0,
                "orientation": "contrast",
                "ranking": "power",
                "fraction": 0.25,
                "preserve": 1.0,
            }


def memory_candidate(done):
    """Alternate compliance leaders with unseen spans, using completed trials only."""
    parents = {}
    tried = {}
    scores = {}
    gains = {}
    for trial in done:
        p = trial.user_attrs["parameters"]
        if p["fit"] != "regression":
            continue
        if "parent" not in p:
            parents[trial.number] = p
            scores[trial.number] = trial.value
            continue
        number = p["parent"]
        gain = (p["read"], p["write"])
        tried.setdefault(number, set()).add((*gain, p["balance"]))
        scores[number] = max(scores.get(number, trial.value), trial.value)
        gains[number, gain] = max(gains.get((number, gain), trial.value), trial.value)

    def span(number):
        p = parents[number]
        return tuple(sorted({i for i, _ in p["writers"]}))

    seen = {span(n) for n in tried if n in parents}
    explore = sum(map(len, tried.values())) % 2 == 1

    def priority(n):
        return (explore and span(n) in seen, -scores[n], len(tried.get(n, ())), n)

    for n in sorted(parents, key=priority):
        choices = [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.5)]
        choices.sort(key=lambda pair: -gains.get((n, pair), -1.0))
        for balance in (0.0, 1.0):
            for read, write in choices:
                if (read, write, balance) not in tried.get(n, ()):
                    return dict(
                        parents[n], parent=n, read=read, write=write, balance=balance
                    )
    return None


def saturated_single(p, completed):
    """An identical fit above its recorded single-writer cap cannot move farther."""
    if len(p["writers"]) != 1 or "parent" in p or p["fit"] != "regression":
        return False
    for trial in completed:
        stats = trial.user_attrs.get("writer_stats", {})
        if len(stats) != 1:
            continue
        info = next(iter(stats.values()))
        if info.get("clipped") and p["strength"] >= info["applied"]:
            if dict(trial.user_attrs["parameters"], strength=p["strength"]) == p:
                return True
    return False


def scheduler(session, startup, seed):
    plan = list(locations(session))

    def propose(trial):
        done = [t for t in trial.study.trials if t.state.name == "COMPLETE"]
        i = trial.number
        cursor = max((t.user_attrs.get("cursor", 0) for t in done), default=0)
        options = plan[cursor : cursor + 12] if i < startup else []
        count = len(options)
        if session.memory and i >= startup and (i - startup) % 2 == 0:
            candidate = memory_candidate(done)
            if candidate is not None:
                options.append(candidate)
        from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit
        from lucid2.modifiers.shared_subspace_steering.targets import (
            GradientUnavailable,
        )

        from .sampler import proposals

        disabled = next(
            (
                t.user_attrs.get("redirect_unavailable")
                for t in done
                if t.user_attrs.get("redirect_unavailable")
            ),
            None,
        )

        def refinements():
            had_redirect = not disabled
            active = [p for p in plan if not disabled or p["fit"] != "redirection"]
            history = [
                t
                for t in done
                if not disabled or t.user_attrs["parameters"]["fit"] != "redirection"
            ]
            for candidate in proposals(
                active,
                history,
                seed + i,
                guarded=bool(getattr(session, "guards", None)),
                parallel=bool(getattr(session, "injection", None)),
                projections=getattr(session, "projections", ()),
            ):
                yield candidate
                if had_redirect and disabled:
                    yield from refinements()
                    return

        candidates = chain(options, refinements())
        seen = {t.user_attrs["digest"] for t in done}
        duplicates = 0
        for attempt, p in enumerate(islice(candidates, 16)):
            if disabled and p["fit"] == "redirection":
                continue
            if getattr(session, "injection", None) and saturated_single(p, done):
                duplicates += 1
                continue
            try:
                digest = session.apply(p)
            except IneligibleFit as exc:
                session.restore()
                trial.set_user_attr("skipped_fit", str(exc))
                continue
            except GradientUnavailable as exc:
                if p["fit"] != "redirection":
                    raise
                session.restore()
                disabled = str(exc)
                trial.set_user_attr("redirect_unavailable", disabled)
                continue
            if digest and digest not in seen:
                trial.set_user_attr("cursor", cursor + min(count, attempt + 1))
                trial.set_user_attr("digest", digest)
                trial.set_user_attr("duplicates", duplicates)
                if getattr(session, "writer_stats", None):
                    trial.set_user_attr("writer_stats", session.writer_stats)
                if getattr(session, "projection_stats", None):
                    trial.set_user_attr("encoded_projections", session.projection_stats)
                return p
            duplicates += 1
            session.restore()
        return None

    return propose
