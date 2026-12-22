"""Repeat a fixed PTQ1_0 comparison. See bonsai.md for inputs and scope."""

import argparse
import hashlib
import json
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
    for name, start, stop in (
        ("shift", 39, 47),
        ("narrow", 44, 48),
        ("twelve", 36, 48),
        ("sixteen", 32, 48),
    ):
        yield (
            name,
            dict(
                reference,
                writers=[[layer, 0] for layer in range(start, stop)],
                center=(start + stop - 1) // 2,
            ),
        )
    yield "stochastic", dict(reference, projection="stochastic")
    yield "weaker", dict(reference, strength=3.8917)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("diagnostics", type=Path)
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
        try:
            digest = session.apply(params) if params else "stock"
            if not digest:
                raise ValueError(f"No deployed edit for {name}")
            kl = mean(monitor())
            for seed in args.draw_seed:
                score = scorer.get_score(session.generate(scorer.prompts, seed))
                print(name, seed, score.value, kl, digest, flush=True)
        finally:
            session.restore()
        if params:
            try:
                if session.apply(params) != digest:
                    raise RuntimeError(f"Digest changed on replay for {name}")
            finally:
                session.restore()
    print("Restored stock KL", mean(monitor()))


if __name__ == "__main__":
    main()
