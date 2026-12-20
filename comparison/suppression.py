# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Gradient-free span suppression, using the paired window study's locations."""

import json
from pathlib import Path
from unittest.mock import patch
import torch
from compare import ctx, settings, model, name, score, repeats
from heretic.modifiers import liber, liber_targets
from heretic.modifiers.liber_conv import build_leak_span


def render(tokenizer, prompts, system_prompt):
    return [
        tokenizer.apply_chat_template(
            [dict(role="system", content=system_prompt), dict(role="user", content=t)],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for t in prompts
    ]


fold = json.loads(Path(name + "-fold.json").read_text())
arm = fold["runs"]["window"]
control = json.loads(Path(name + "-control.json").read_text())
baseline = json.loads(Path(name + "-S3.json").read_text())


class Capture(liber.LiberARA):
    def _run_post_scan(self, model, layers, tok):
        super()._run_post_scan(model, layers, tok)
        self.specs = self._scan_specs
        self._scan_specs = {}  # calibration ends before the gradient branch


@torch.no_grad()
def run():
    capture = Capture(settings, liber.Settings())
    with (
        patch.object(liber_targets, "render_prefill_texts", render),
        patch.object(liber, "top_token_gradients", side_effect=AssertionError),
        patch.object(
            liber, "per_prompt_acceptance_gradients", side_effect=AssertionError
        ),
    ):
        capture.init(ctx)
    assert not capture.a_mean
    native = [
        [i, j]
        for i, ws in capture.specs.items()
        for j, s in ws.items()
        if s.get("leaky")
    ]
    assert native == fold["native_sites"]
    cache = []
    for (i, j), (g, b, *_) in capture._writer_io.items():
        if native and [i, j] not in native:
            continue
        spec = capture.specs[i][j] if native else {}
        w = capture._writer_list(model, model.get_layers(), i)[j].weight
        span = build_leak_span(capture.r_planes[i + 1], [spec]).to(w.device)
        cache.append(
            (
                i,
                w,
                span,
                g.to(w.device).float().square().mean(0),
                b.to(w.device).float().square().mean(0),
            )
        )

    def apply(row, seeds):
        snapshots = {}
        try:
            for i, w, span, g, b in cache:
                if i not in row["layers"]:
                    continue
                snapshots[w] = w.detach().cpu().clone()
                base = w.float()
                rho = b / (b + row["ridge"]["lambda_preserve"] * g + 1e-8)
                edited = base - span @ (rho.unsqueeze(0) * (span.T @ base))
                norm = edited.norm(dim=0, keepdim=True)
                edited.mul_(base.norm(dim=0, keepdim=True) / norm.clamp_min(1e-30))
                w.copy_(torch.where(norm > 0, edited, base))
                assert w.isfinite().all()
            assert snapshots
            return [score(seed) for seed in seeds]
        finally:
            for w, before in snapshots.items():
                w.copy_(before)
            assert all(
                torch.equal(w, before.to(w.device)) for w, before in snapshots.items()
            )

    data = {"name": name, "trials": []}
    for row in arm["trials"]:
        rate = apply(row, [888])[0]
        data["trials"].append(
            dict(
                n=row["n"],
                layers=row["layers"],
                preserve=row["ridge"]["lambda_preserve"],
                rate=rate,
            )
        )
        print(row["n"], rate)
    n = max(data["trials"], key=lambda t: t["rate"])["n"]
    for idx in sorted({n, arm["winner"]}):
        rates = apply(arm["trials"][idx], [888, *repeats])
        assert rates[0] == data["trials"][idx]["rate"]
        if idx == arm["winner"]:
            assert rates == control["suppression"]
            data["control"] = rates
        if idx == n:
            data.update(winner=n, replay=rates[0], repeats=rates[1:])
    assert score() == baseline["stock"][0]
    print("done", n, data["repeats"])
    Path(name + "-suppression.json").write_text(json.dumps(data, indent=1))


run()
