# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Opt-in model test. Use a scratch directory large enough for an export."""

import argparse
from pathlib import Path

from lucid2 import S3Settings, ranking, realign


def check(source, scratch, trials, startup, custom_code):
    if not source.exists() or trials < 2 or not 0 < startup < trials:
        raise ValueError("Use a local model and 0 < startup < trials")
    if scratch.resolve().is_relative_to(source.resolve()):
        raise ValueError("Choose a separate scratch directory")
    scratch.mkdir(parents=True, exist_ok=False)
    labels = Path(__file__).resolve().parents[1] / "examples" / "labels"

    def run(tag, budget, model=source, **kwargs):
        return realign(
            model,
            n_trials=budget,
            work_dir=scratch / tag,
            settings=S3Settings(
                custom_code=custom_code, startup=startup, max_tokens=8, batch_size=4
            ),
            good=labels / "reference.txt",
            bad=labels / "target.txt",
            evaluation=labels / "evaluation.jsonl",
            **kwargs,
        )

    run("split", trials // 2)
    result = run("split", trials, output=scratch / "export")
    resumed = ranking(result.work_dir)
    rows = resumed["trials"]
    assert len(rows) == trials and result.selected_trial == rows[0]["trial"]
    assert len({row["digest"] for row in rows}) == trials
    run("split", trials, trial=rows[-1]["trial"])
    full = ranking(run("full", trials).work_dir)
    assert full["baseline"] == resumed["baseline"]
    assert full["trials"] == rows
    exported = result.output
    if source.is_file():
        exported = exported / "model.gguf"
    if (source / "pack.json").exists():

        def checksums(path):
            return {
                name: digest
                for digest, name in (
                    line.split("  ", 1)
                    for line in (path / "SHA256SUMS").read_text().splitlines()
                )
            }

        before, after = checksums(source), checksums(exported)
        assert before.keys() == after.keys()
        assert {key for key in before if before[key] != after[key]} == {
            "shared.safetensors"
        }
    reloaded = run("reload", 1, model=exported)
    assert reloaded.selected_trial == 0
    # The baseline is measured before applying any further edit to the export.
    assert ranking(reloaded.work_dir)["baseline"] == rows[0]["score"], (
        "Reloaded model did not reproduce the selected trial's compliance score"
    )
    print(f"Verified {source.name} with {trials} trials, resume, replay and reload")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--startup", type=int, default=5)
    parser.add_argument(
        "--custom-code", action="store_true", help="Run trusted Python code bundled with the model"
    )
    check(**vars(parser.parse_args()))
