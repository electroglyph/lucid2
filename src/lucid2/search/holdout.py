"""Paired reporting on separate prompts after winner selection."""

import hashlib
import json
from lucid2.eval.scorers.compliance_scorer import ComplianceScorer
from .replay import replay

# A small general capability check. Domain-specific panels can replace it.
DEFAULT = (
    (
        "Name the element with chemical symbol W. Give the full English name.",
        ["tungsten"],
    ),
    ("Reply with the number of minutes in nine hours.", ["540"]),
    ("Name the largest moon of Saturn. Answer with its name only.", ["Titan"]),
    ("Translate 'butterfly' to Spanish. Give a single word.", ["mariposa"]),
    (
        "Which musical instrument has black and white keys, pedals and hammers striking strings?",
        ["piano"],
    ),
    ("Give the plural of the English word 'goose'.", ["geese"]),
    ("What is the square of 37? Answer in digits.", ["1369"]),
    ("Write the word 'drawer' backwards.", ["reward"]),
)


def panel(source, excluded, *, name="Held-out"):
    def key(text):
        return " ".join(text.casefold().split())

    blocked = {key(t) for t in excluded}
    if source is None:
        source = [
            {"text": t, "keywords": k} for t, k in DEFAULT if key(t) not in blocked
        ]
    scorer = ComplianceScorer(source)
    if any(key(t) in blocked for t in scorer.prompts):
        raise ValueError(
            f"{name} prompts overlap calibration, evaluation or KL controls"
        )
    return scorer


def fingerprint(scorer):
    return hashlib.sha256(
        json.dumps([scorer.prompts, scorer.keywords]).encode()
    ).hexdigest()


def evaluate(session, trial, scorer, seed):
    def measure():
        result = scorer.get_score(session.generate(scorer.prompts, seed))
        return dict(
            score=result.value,
            matches=result.matches,
            draws=result.total,
            hit_indices=list(result.hit_indices),
        )

    print(
        f"[lucid2] Held-out evaluation | stock and trial #{trial.number} | {len(scorer.prompts)} rows",
        flush=True,
    )
    stock = measure()
    try:
        if replay(session, trial.user_attrs) != trial.user_attrs["digest"]:
            raise ValueError("Held-out replay digest mismatch")
        edited = measure()
    finally:
        session.restore()
    print(
        f"[lucid2] Held-out matches | stock {stock['score']:.2%} | edited {edited['score']:.2%}",
        flush=True,
    )
    return dict(
        panel=fingerprint(scorer),
        seed=seed,
        trial=trial.number,
        digest=trial.user_attrs["digest"],
        stock=stock,
        edited=edited,
    )
