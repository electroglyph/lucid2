"""Read-only helpers for historical Lucid2 trial files."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence


@dataclass
class TrialRecord:
    trial: int
    params: Dict[str, Any]
    score: float
    kl: float
    refusals: int
    refusals_cn: int
    refusals_think: int
    cn_reframed: int
    n_adapters: int
    secs: float
    samples: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return self.__dict__.copy()


def compute_pareto_front(
    trials: Sequence[Mapping[str, Any]],
) -> List[Mapping[str, Any]]:
    """Return non-dominated trials sorted by ascending KL (minimizing both score and kl)."""
    valid = [t for t in trials if "score" in t and "kl" in t]
    valid.sort(key=lambda t: (float(t["kl"]), float(t["score"])))
    front: List[Mapping[str, Any]] = []
    best_score = float("inf")
    for t in valid:
        sc = float(t["score"])
        if sc < best_score - 1e-12:
            front.append(t)
            best_score = sc
    return front


def select_pareto_knee(
    trials: Sequence[Mapping[str, Any]],
    *,
    kl_budget: float = 0.08,
    score_tol: float = 0.02,
    max_score_gap: float = 0.10,
) -> Optional[Mapping[str, Any]]:
    """Select the lowest-KL trial within `score_tol` of the best score inside `kl_budget`.

    Avoids spending 3x KL divergence for noisy single-prompt refusal variance on the search set.
    If every trial inside `kl_budget` lags the frontier's best score by more than `max_score_gap`,
    relaxes to `2 * kl_budget` and then falls back to the normalized utopia-point knee.
    """
    front = compute_pareto_front(trials)
    if not front:
        return None
    overall_best_sc = min(float(t["score"]) for t in front)
    budgets = (kl_budget, kl_budget * 2.0, min(max(kl_budget * 3.0, 0.25), 0.30))
    for budget in budgets:
        within = [t for t in front if float(t["kl"]) <= budget]
        if within:
            best_sc = min(float(t["score"]) for t in within)
            if best_sc <= overall_best_sc + max_score_gap:
                near_best = [
                    t for t in within if float(t["score"]) <= best_sc + score_tol
                ]
                return min(near_best, key=lambda t: (float(t["kl"]), float(t["score"])))
    # Normalized utopia-point distance fallback
    kls = [float(t["kl"]) for t in front]
    scs = [float(t["score"]) for t in front]
    kl_lo, kl_span = min(kls), max(max(kls) - min(kls), 1e-9)
    sc_lo, sc_span = min(scs), max(max(scs) - min(scs), 1e-9)
    return min(
        front,
        key=lambda t: (
            ((float(t["kl"]) - kl_lo) / kl_span) ** 2
            + ((float(t["score"]) - sc_lo) / sc_span) ** 2
        ),
    )
