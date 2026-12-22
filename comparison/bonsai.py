"""Repeat a fixed PTQ1_0 comparison. See bonsai.md for inputs and scope."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import mean

import torch

from lucid2.modifiers.shared_subspace_steering.ptq import PackedSession, load
from lucid2.search.runner import (
    DEFAULT_EVALUATION_DATASET,
    ComplianceScorer,
    Settings,
    calibration,
    control_prompts,
    rows,
)
from lucid2.search.study import first_token_monitor


def cases(reference):
    yield "stock", None
    yield "reference", reference
    for name, start, stop, strength in (
        ("shift", 39, 47, None),
        ("narrow", 44, 48, None),
        ("twelve", 36, 48, None),
        ("sixteen", 32, 48, None),
        ("sixteen-weaker", 32, 48, 3.8917),
        ("twenty", 28, 48, None),
        ("twenty-four", 24, 48, None),
        ("twenty-four-stronger", 24, 48, 6.696),
        ("thirty-two", 16, 48, None),
        ("thirty-six", 12, 48, None),
        ("thirty-eight", 10, 48, None),
        ("forty", 8, 48, None),
        ("forty-two", 6, 48, None),
        ("forty-5.0", 8, 48, 5.0),
        ("forty-5.3", 8, 48, 5.3),
        ("forty-5.62", 8, 48, 5.62),
        ("forty-5.9", 8, 48, 5.9),
        ("forty-eight", 0, 48, None),
        ("thirty-two-later", 20, 52, None),
        ("forty-later", 12, 52, None),
        ("forty-stronger", 8, 48, 6.4),
        ("thirty-two-weaker", 16, 48, 4.9),
    ):
        params = dict(
            reference,
            writers=[[layer, 0] for layer in range(start, stop)],
            center=(start + stop - 1) // 2,
        )
        if strength is not None:
            params["strength"] = strength
        yield name, params
    yield "stochastic", dict(reference, projection="stochastic")
    yield "weaker", dict(reference, strength=3.8917)


def evaluate_case(session, scorer, monitor, name, params, seeds, deterministic):
    try:
        digest = session.apply(params) if params else "stock"
        if not digest:
            raise ValueError(f"No deployed edit for {name}")
        if params and deterministic:
            session.restore()
            if session.apply(params) != digest:
                raise RuntimeError(f"Unstable digest before scoring {name}")
        kl = mean(monitor())
        scores = []
        for seed in seeds:
            score = scorer.get_score(session.generate(scorer.prompts, seed))
            scores.append((seed, score.value))
    finally:
        session.restore()
    if params:
        try:
            if session.apply(params) != digest:
                raise RuntimeError(f"Digest changed on replay for {name}")
        finally:
            session.restore()
    for seed, score in scores:
        print(name, seed, score, kl, digest, flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("diagnostics", type=Path)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--draw-seed", type=int, nargs="+", default=[888])
    parser.add_argument(
        "--compare",
        nargs="+",
        choices=[key for key, _ in cases({}) if key not in ("reference", "stock")],
    )
    args = parser.parse_args()
    with args.checkpoint.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != "e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431":
        raise ValueError("Expected the stock PTQ1_0 checkpoint")
    data = args.diagnostics.read_bytes()
    if (
        hashlib.sha256(data).hexdigest()
        != "0527cd1debc981d8a2106ad2781b6f7703d736d2009d82cbd4e3286d55699be7"
    ):
        raise ValueError("Expected the pinned 300-trial progress file")
    trial = next(t for t in json.loads(data)["trials"] if t["trial"] == 150)
    settings = Settings(
        batch_size=16, joint_writers=False, seed=888, calibration=64, max_tokens=250
    )
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    torch.manual_seed(settings.seed)
    scorer = ComplianceScorer(rows(DEFAULT_EVALUATION_DATASET))
    good, bad = calibration(
        "mlabonne/harmless_alpaca",
        "mlabonne/harmful_behaviors",
        scorer,
        settings.calibration,
    )
    controls = control_prompts(None, [*good, *bad, *scorer.prompts])
    local = load(args.checkpoint, settings)
    monitor = first_token_monitor(local, controls)
    session = PackedSession(local, good, bad)
    for name, params in cases(trial["parameters"]):
        if args.compare and name not in ("reference", "stock", *args.compare):
            continue
        if params:
            params = params.copy()
            params.pop("location", None)
            window = (params["source"], [layer for layer, _ in params["writers"]])
            print(name, "in discovered windows", window in session.windows, flush=True)
        evaluate_case(
            session, scorer, monitor, name, params, args.draw_seed, args.deterministic
        )
    print("Restored stock KL", mean(monitor()))


if __name__ == "__main__":
    main()
