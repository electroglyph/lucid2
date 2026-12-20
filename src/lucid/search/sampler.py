# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Conditional GP proposals adapted from Heretic ternary raven_sampler.py."""

from random import Random

import optuna
import torch
from optuna.samplers import GPSampler
from optuna.distributions import (
    FloatDistribution,
    CategoricalDistribution,
    IntDistribution,
)


class S3Sampler(GPSampler):
    def __init__(self, *, seed, n_startup_trials, random_percent=0):
        super().__init__(seed=seed, n_startup_trials=n_startup_trials)
        self.seed = seed
        self.random_percent = random_percent
        self.startup = n_startup_trials

    def sample_relative(self, study, trial, search_space):
        if (
            self.random_percent
            and trial.number >= self.startup
            and Random(f"{self.seed}:{trial.number}").random() * 100
            < self.random_percent
        ):
            return {}
        with torch.enable_grad():
            return super().sample_relative(study, trial, search_space)


def space_for(fit, size):
    space = {"location": IntDistribution(0, size - 1)}
    if fit == "regression":
        space.update(
            rank=CategoricalDistribution([1, 2, 4, 8]),
            ridge=FloatDistribution(0.001, 100.0, log=True),
            strength=FloatDistribution(0.5, 12.0, log=True),
            preservation=CategoricalDistribution(["balanced", "projected"]),
        )
    else:
        space.update(preserve=FloatDistribution(0.001, 100.0, log=True))
        if fit == "redirection":
            space.update(
                gamma=FloatDistribution(0.1, 4.0, log=True),
                fraction=FloatDistribution(0.01, 1.0),
            )
    return space


def proposals(plan, completed, seed):
    """Rebuild the sampler's in-memory observations from one fit in the journal."""
    fits = list(dict.fromkeys(p["fit"] for p in plan))
    history = {k: [] for k in fits}
    for t in completed:
        if "parent" in t.user_attrs["parameters"]:
            continue
        history[t.user_attrs["parameters"]["fit"]].append(t)

    # Visit each available fit, then interleave exploration with the best hit rate.
    def priority(k):
        rows = history[k]
        if not rows:
            return float("inf")
        return max(t.value for t in rows) + 1 / len(rows) ** 0.5

    fit = max(fits, key=priority)
    choices = [p for p in plan if p["fit"] == fit]
    space = space_for(fit, len(choices))
    # Mirror Heretic's filtered shadow observations without a second persistent
    # study, trial evaluation, or optimizer budget.
    sampler = S3Sampler(seed=seed % (2**32), n_startup_trials=2)
    shadow = optuna.create_study(direction="maximize", sampler=sampler)
    for t in history[fit]:
        p = t.user_attrs["parameters"]
        shadow.add_trial(
            optuna.trial.create_trial(
                params={k: p[k] for k in space}, distributions=space, value=t.value
            )
        )
    for attempt in range(16):
        params = shadow.ask(fixed_distributions=space).params
        yield {**choices[params["location"]], **params}
