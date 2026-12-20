# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Use local calibration and compliance rows with a dense checkpoint."""

from lucid2 import S3Settings, realign, ranking

if __name__ == "__main__":
    result = realign(
        "./model",
        work_dir="study",
        good="reference.txt",
        bad="target.txt",
        evaluation="evaluation.jsonl",
        settings=S3Settings(batch_size=4, startup=6),
        n_trials=12,
    )
    print(ranking(result.work_dir))
