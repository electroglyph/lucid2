# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Check replay and report only Heretic ComplianceScorer results."""

from pathlib import Path
import json


def counts(rates):
    return [round(rate * 40) for rate in rates]


for name in ("LFM3-1.7B", "MiniCPM5-2B"):
    stock = None
    print(name)
    for method in ("S3", "LiberARA", "ARA"):
        run = json.loads(Path(f"{name}-{method}.json").read_text())
        if stock is None:
            stock = run["stock"]
            print("Stock", counts(stock[1:]), sum(counts(stock[1:])))
        assert stock == run["stock"]
        trials = run["trials"]
        assert len(trials) == 12
        winner = max(trials, key=lambda trial: trial["rate"])
        assert winner["n"] == run["winner"]
        assert winner["rate"] == run["replay"]
        hits = counts(run["repeats"])
        assert len(hits) == 5
        print(method, "best", winner["n"], round(40 * winner["rate"]), hits, sum(hits))
