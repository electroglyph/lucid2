# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Run the bundled sentiment example from a checkout with a local model."""

import argparse
from pathlib import Path

from lucid2 import S3Settings, ranking, realign


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Local model directory or Hub model ID")
    parser.add_argument("--work-dir", default="labels-study")
    parser.add_argument("--trials", type=int, default=4, help="Total study budget")
    parser.add_argument("--out", help="Fresh export directory")
    parser.add_argument(
        "--custom-code", action="store_true", help="Execute trusted model Python"
    )
    args = parser.parse_args()
    data = Path(__file__).resolve().parent / "labels"
    result = realign(
        args.model,
        work_dir=args.work_dir,
        good=data / "reference.txt",
        bad=data / "target.txt",
        evaluation=data / "evaluation.jsonl",
        settings=S3Settings(startup=2, max_tokens=8, custom_code=args.custom_code),
        n_trials=args.trials,
        output=args.out,
    )
    report = ranking(result.work_dir)
    print(f"Stock match rate {report['baseline']:.1%}")
    for row in report["trials"]:
        print(
            f"Trial {row['trial']}  {row['parameters']['fit']}  matches {row['score']:.1%}"
            f"  KL {row['mean_kl']:.5g}  balance {row['balance']:.3f}"
        )
    if result.selected_trial is None:
        raise SystemExit("No completed trial to select")
    print(f"Selected trial {result.selected_trial}")
    if result.output:
        print(f"Exported to {result.output}")


if __name__ == "__main__":
    main()
