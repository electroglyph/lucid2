# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Check matched trial indexing, replay, and compliance totals."""

from pathlib import Path
import json


def read(model, tag):
    return json.loads(Path(f"{model}-{tag}.json").read_text())


for model in ("LFM3-1.7B", "MiniCPM5-2B"):
    study = read(model, "fold")
    source = read(model, "S3")
    print(model, len(study["native_sites"]), study["operators"])
    arms = study["runs"]
    for kind in ("regression", "ridge", "window", "hybrid"):
        arm = arms[kind]
        trials = arm["trials"]
        assert [r["n"] for r in trials] == list(range(12))
        best = max(trials, key=lambda r: r["rate"])
        assert best["n"] == arm["winner"] and best["rate"] == arm["replay"]
        counts = [round(rate * 40) for rate in arm["repeats"]]
        assert len(counts) == 5
        print(
            kind,
            best["n"],
            round(best["rate"] * 40),
            counts,
            sum(counts),
            best["layers"],
        )
        for row in trials:
            i = row["n"]
            if kind == "regression":
                assert row["rate"] == source["trials"][i]["rate"]
                assert arm["repeats"] == source["repeats"]
            if kind in ["hybrid", "window"]:
                assert row["ridge"] == arms["ridge"]["trials"][i]["ridge"]
                assert row["layers"] == arms["window"]["trials"][i]["layers"]
    control = read(model, "control")
    win = arms["window"]
    assert control["trial"] == win["winner"]
    assert control["original"] == [win["replay"], *win["repeats"]]
    if study["native_sites"]:
        assert control["native_parity"]
    print("suppression", sum(round(x * 40) for x in control["suppression"][1:]))
    simple = read(model, "suppression")
    assert len(simple["trials"]) == 12
    assert simple["control"] == control["suppression"]
    for row, paired in zip(simple["trials"], win["trials"], strict=True):
        assert row["n"] == paired["n"] and row["layers"] == paired["layers"]
        assert row["preserve"] == paired["ridge"]["lambda_preserve"]
    winner = max(simple["trials"], key=lambda t: t["rate"])
    assert winner["n"] == simple["winner"] and winner["rate"] == simple["replay"]
    assert len(simple["repeats"]) == 5
    counts = [round(rate * 40) for rate in simple["repeats"]]
    print("gradient-free", winner["n"], counts, sum(counts))
