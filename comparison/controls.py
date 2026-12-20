# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Check the effect of zero redirect on a frozen S3 window. No new search."""

from dataclasses import replace
from pathlib import Path
import json
from fold import (
    ridge,
    liber,
    result,
    source,
    measure,
    regression,
    out,
    ctx,
    name,
    score,
    repeats,
)

study = json.loads(out.read_text())
assert study["native_sites"] == [list(pair) for pair in result["native_sites"]]
record = {"name": name}
native = json.loads(Path(f"{name}-LiberARA.json").read_text())
candidate = native["trials"][native["winner"]]
if candidate["params"]["gamma"] and not candidate["params"]["slice_norm"]:
    p = liber.LiberParameters.from_dict(candidate["params"])
    try:
        ridge.modify_model(ctx, p)
        expected = {w: w.detach().clone() for w in ridge._snap}
    finally:
        ridge.reset_model(ctx)
    _, rates = measure("ridge", None, p, [888], expected)
    assert rates[0] == candidate["rate"]
    record.update(native_parity=True, matched_writers=len(expected))
    print("native parity", len(expected))
arm = study["runs"]["window"]
n = arm["winner"]
p = regression(source["trials"][n])
r = liber.LiberParameters.from_dict(arm["trials"][n]["ridge"])
record["trial"] = n
for label, gamma in [("original", r.gamma), ("suppression", 0.0)]:
    layers, rates = measure("window", p, replace(r, gamma=gamma), [888, *repeats])
    assert layers == arm["trials"][n]["layers"]
    if label == "original":
        assert rates == [arm["replay"], *arm["repeats"]]
    print(label, rates)
    record[label] = rates
assert score() == source["stock"][0]
Path(f"{name}-control.json").write_text(json.dumps(record, indent=1))
