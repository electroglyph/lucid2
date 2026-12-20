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
        yield {
            "source": source,
            "fit": "regression",
            "writers": [[i, 0] for i in window],
            "rank": 4,
            "preservation": "balanced",
            "ridge": 1.0,
            "strength": 4.0,
        }
        sites = [list(k) for k in sorted(session.eligible) if k[0] in window]
        if sites:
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
                "fraction": 0.25,
                "preserve": 1.0,
            }


def scheduler(session, startup, seed):
    plan = list(locations(session))

    def propose(trial):
        done = [t for t in trial.study.trials if t.state.name == "COMPLETE"]
        i = trial.number
        cursor = max((t.user_attrs.get("cursor", 0) for t in done), default=0)
        options = plan[cursor : cursor + 12] if i < startup else []
        count = len(options)
        if session.memory and i >= startup and (i - startup) % 2 == 0:
            parents = [
                t
                for t in done
                if t.user_attrs["parameters"]["fit"] == "regression"
                and "parent" not in t.user_attrs["parameters"]
            ]
            if parents:
                leader = max(parents, key=lambda t: t.value)
                turn = (i - startup) // 2
                read, write = ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.5))[turn % 4]
                options.append(
                    dict(
                        leader.user_attrs["parameters"],
                        parent=leader.number,
                        read=read,
                        write=write,
                        balance=float(turn // 4 % 2),
                    )
                )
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
                if getattr(session, "projection_stats", None):
                    trial.set_user_attr("encoded_projections", session.projection_stats)
                return p
            duplicates += 1
            session.restore()
        return None

    return propose
