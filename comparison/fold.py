# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Paired replays of the 12 original windows, plus pure ridge search."""

import json
from pathlib import Path
from collections import Counter
from compare import name, model, settings, score, ctx, rows, N, repeats
import optuna, torch
from heretic.modifiers import liber, liber_targets, raven_search
from heretic.modifiers.liber_conv import (
    apply_prepared_ridge,
    prepare_s_ridge,
    build_leak_span,
)
from heretic.modifiers.raven_options import enqueue_strength

source = json.loads(Path(f"{name}-S3.json").read_text())
assert len(source["trials"]) == N
out = Path(f"{name}-fold.json")
result = {"model": name, "runs": {}}


def save():
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=1))
    tmp.replace(out)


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


liber_targets.render_prefill_texts = render


class Ridge(liber.LiberARA):
    def _run_post_scan(self, model, layers, tok):
        super()._run_post_scan(model, layers, tok)
        sites = [
            (i, j)
            for i, ws in self._scan_specs.items()
            for j, s in ws.items()
            if s.get("leaky")
        ]
        result["native_sites"] = sites
        result["operators"] = dict(
            Counter(s["kind"] for ws in self._scan_specs.values() for s in ws.values())
        )
        print("scan", len(sites), result["operators"])
        # Experimental identity-only span for clean decoders. Trigger the
        # same acceptance-gradient calibration without inventing post-op taps.
        if not sites:
            for i, j in self._writer_io:
                self._scan_specs.setdefault(i, {})[j] = dict(
                    kind="identity_experiment", leaky=True, taps=[]
                )


ridge = Ridge(settings, liber.Settings(orientation="contrast", retry_stalled=True))
ridge.init(ctx)
s3 = raven_search.RavenSearch(
    settings,
    raven_search.Settings(
        screen_windows=True,
        probe_per_group=8,
        calibration_batch_size=16,
        ara=False,
        extra_ridges=[0.001, 1.0, 100.0],
    ),
)
s3.init(ctx, excluded_prompts=rows)
assert score() == source["stock"][0]
writers = {}
for i, j in ridge._writer_io:
    spec = ridge._scan_specs.get(i, {}).get(j, {})
    if not spec.get("leaky"):
        continue
    w = ridge._writer_list(model, model.get_layers(), i)[j].weight
    g, b, *_ = ridge._writer_io[i, j]
    d = ridge.r_planes[i + 1]
    span = build_leak_span(d, [spec]).to(w.device)
    stats = prepare_s_ridge(
        w,
        span,
        g.to(w.device),
        b.to(w.device),
        ridge.a_mean[i].to(w.device),
        direction=d,
        orientation="contrast",
        ranking="power",
    )
    writers[i, j] = (w, stats)
assert writers
print("ridge writers", len(writers))


def regression(row):
    return raven_search.Parameters.from_dict(row["params"])


@torch.no_grad()
def measure(kind, p, r, seeds, expected=None):
    original = {}
    layers = []
    try:
        if kind in ("regression", "hybrid"):
            s3.modify_model(ctx, p)
            layers = sorted(s3.edits)
            original.update(s3.snapshots)
        if kind != "regression":
            active = (
                range(r.start_layer_index, r.end_layer_index)
                if kind == "ridge"
                else s3.window_amounts(p)
            )
            layers = []
            for (i, j), (w, stats) in writers.items():
                if i not in active:
                    continue
                layers.append(i)
                if w not in original:
                    original[w] = w.detach().cpu().clone()
                stock = original[w].to(w.device)
                updated, _ = apply_prepared_ridge(
                    stock,
                    stats,
                    r.gamma,
                    r.top_atom_fraction,
                    r.lambda_preserve,
                    ridge.settings.preserve_col_magnitudes,
                )
                if (
                    kind == "hybrid"
                    and i in s3.edits
                    and s3.edits[i].module.weight is w
                ):
                    write = s3.edits[i]
                    updated = torch.addmm(
                        updated,
                        write.basis.to(w.device),
                        write.coeff.to(w.device),
                        alpha=s3.amounts[i],
                    )
                assert updated.isfinite().all()
                w.copy_(updated)
            assert layers, (kind, active)
        if expected is not None:
            assert expected.keys() == original.keys()
            assert all(torch.equal(w, expected[w]) for w in original)
        return sorted(set(layers)), [score(seed) for seed in seeds]
    finally:
        for w, old in original.items():
            w.copy_(old)
        s3.reset_model(ctx)
        assert all(torch.equal(w, old.to(w.device)) for w, old in original.items())


if __name__ == "__main__":
    ridge_params = []
    for kind in ["regression", "ridge", "window", "hybrid"]:
        run = result["runs"][kind] = {"trials": []}

        def trial(t):
            n = t.number
            p = regression(source["trials"][n])
            if kind == "ridge":
                r = ridge.suggest_parameters(ctx, t)
                ridge_params.append(r)
                t.set_user_attr("parameters", r.to_dict())
            else:
                r = None if kind == "regression" else ridge_params[n]
            layers, (rate,) = measure(kind, p, r, [888])
            if kind == "regression":
                assert rate == source["trials"][n]["rate"], (n, rate)
            row = dict(n=n, rate=rate, layers=layers)
            if r:
                row["ridge"] = r.to_dict()
            if kind == "ridge":
                t.set_user_attr(
                    "scores",
                    [dict(name="Compliance phrase matches", score=dict(value=rate))],
                )
            run["trials"].append(row)
            print(kind, n, rate, layers)
            save()
            return rate

        if kind == "ridge":
            study = optuna.create_study(
                direction="maximize",
                sampler=optuna.samplers.TPESampler(
                    seed=888, n_startup_trials=8, multivariate=True, n_ei_candidates=128
                ),
            )
            study.optimize(
                trial, n_trials=N, callbacks=[lambda s, t: enqueue_strength(s, N)]
            )
        else:
            for n in range(N):
                trial(optuna.trial.FixedTrial({}, number=n))
        best = max(run["trials"], key=lambda r: r["rate"])
        n = best["n"]
        _, rates = measure(
            kind,
            regression(source["trials"][n]),
            None if kind == "regression" else ridge_params[n],
            [888, *repeats],
        )
        assert rates[0] == best["rate"]
        run.update(winner=n, replay=rates[0], repeats=rates[1:])
        print("done", kind, n, rates)
        save()
    assert score() == source["stock"][0]
