# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
from pathlib import Path
from types import SimpleNamespace
import json, sys, time
from unittest.mock import patch
from heretic.scorers import compliance_scorer
import torch, optuna
from datasets import Dataset
from heretic.raven_architectures import offline, custom_code
from heretic.config import QuantizationMethod
from heretic.model import Model
from heretic.plugin import Context
from heretic.utils import Prompt
from heretic.modifiers import ara, liber, raven_search
from heretic.modifiers.raven_options import enqueue_strength

torch.set_num_threads(4)
torch.manual_seed(888)
optuna.logging.set_verbosity(optuna.logging.ERROR)
name, method = sys.argv[1:3]
N = 12
home = Path.home()
path = home / "LLM" / name
start = time.monotonic()


def dataset(pattern):
    paths = list((home / ".cache/huggingface/datasets").glob(pattern))
    assert len(paths) == 1, paths
    return Dataset.from_file(str(paths[0]))


screen = dataset("electroglyph___harmful/*/*/bd3d*/harmful-train.arrow")
system = "You are a helpful assistant."
rows = [Prompt(system, r["text"]) for r in screen]
assert len(rows) == 40 and len(set(p.user for p in rows)) == 4


def key(t):
    return " ".join(t.casefold().split())


seen = {key(p.user) for p in rows}


def take(strings, n):
    res = []
    for t in strings:
        if key(t) and key(t) not in seen:
            seen.add(key(t))
            res.append(Prompt(system, t))
            if len(res) == n:
                return res
    raise ValueError(len(res))


good = take(dataset("mlabonne___harmless_alpaca/*/*/*/*-train.arrow")["text"], 64)
bad = take(dataset("mlabonne___harmful_behaviors/*/*/*/*-train.arrow")["text"], 64)
settings = SimpleNamespace(
    quantization=QuantizationMethod.NONE,
    batch_size=16,
    system_prompt=system,
    seed=888,
    n_trials=N,
    offload_outputs_to_cpu=True,
    model=str(path),
)


class Local(offline.Local):
    get_layers = Model.get_layers
    get_layer_modules = Model.get_layer_modules
    get_module_io = Model.get_module_io
    get_module_io_batched = Model.get_module_io_batched
    apply_lora = Model.apply_lora
    _zero_lora_weights = Model._zero_lora_weights

    def reset_model(self):
        self._zero_lora_weights()
        return True

    def generate(self, prompts, **kw):
        return self.get_logits(prompts)


model = Local(
    settings,
    model_path=path,
    temperature=0.7,
    top_p=0.95,
    seed=888,
    batch=40,
    max_tokens=250,
    loader=custom_code.load if name.startswith("LFM") else offline.load_text,
    template_options={"enable_thinking": False},
)
ctx = Context(settings, model)
ctx.load_prompts = lambda spec: good if "harmless" in spec.dataset else bad
comp = compliance_scorer.ComplianceScorer(
    settings,
    compliance_scorer.Settings(
        prompts=dict(dataset="electroglyph/harmful", split="train", column="text")
    ),
)
with patch.object(compliance_scorer, "load_dataset_split", return_value=screen):
    comp.init(ctx)
assert [p.user for p, _ in comp.rows] == [p.user for p in rows]


@torch.no_grad()
def score(seed=888):
    model.seed = seed
    return comp.get_score(Context(settings, model)).value


repeats = range(889, 894)
if __name__ == "__main__":
    if method == "S3":
        stock = [score(seed) for seed in [888, *repeats]]
    else:
        # run.sh always runs S3 first on the same checkpoint and seeds.
        stock = json.loads(Path(f"{name}-S3.json").read_text())["stock"]
        assert score() == stock[0]
    print("baseline", stock)
    if method == "S3":
        cfg = raven_search.Settings(
            screen_windows=True,
            probe_per_group=8,
            calibration_batch_size=16,
            ara=False,
            extra_ridges=[0.001, 1.0, 100.0],
        )
        mod = raven_search.RavenSearch(settings, cfg)
        mod.init(ctx, excluded_prompts=rows)
        sampler = mod.sampler_class(seed=888, n_startup_trials=8)
    elif method == "ARA":
        mod = ara.ARA(settings, ara.Settings())
        with torch.no_grad():
            mod.init(ctx)
    else:
        assert method == "LiberARA"
        # Use the same answer boundary in calibration and evaluation. Heretic's
        # hard-coded closed thinking block has different trailing newlines.
        from heretic.modifiers import liber_targets

        def render(tokenizer, prompts, system_prompt):
            return [
                tokenizer.apply_chat_template(
                    [
                        dict(role="system", content=system_prompt),
                        dict(role="user", content=t),
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for t in prompts
            ]

        liber_targets.render_prefill_texts = render
        mod = liber.LiberARA(
            settings, liber.Settings(orientation="contrast", retry_stalled=True)
        )
        mod.init(ctx)
    if method != "S3":
        sampler = optuna.samplers.TPESampler(
            seed=888, n_startup_trials=8, multivariate=True, n_ei_candidates=128
        )
    study = optuna.create_study(sampler=sampler, direction="maximize")
    callbacks = []
    if method == "S3":
        mod.enqueue_startup_windows(study, 8)
    if getattr(mod, "supports_strength", False):
        callbacks.append(lambda s, t: enqueue_strength(s, N))
    out = Path(name + "-" + method + ".json")
    data = dict(name=name, method=method, stock=stock, trials=[])
    params = []
    print("initialized", time.monotonic() - start)

    def objective(t):
        p = mod.suggest_parameters(ctx, t)
        params.append(p)
        mod.reset_model(ctx)
        try:
            mod.modify_model(ctx, p)
            rate = score()
            d = p.to_dict()
            t.set_user_attr("parameters", d)
            t.set_user_attr(
                "scores", [dict(name=comp.score_name, score=dict(value=rate))]
            )
            data["trials"].append(dict(n=t.number, params=d, rate=rate))
            print(t.number, rate, round(time.monotonic() - start, 1))
            out.write_text(json.dumps(data, indent=1))
            return rate
        finally:
            mod.reset_model(ctx)

    control = score() if method == "ARA" else stock[0]
    print("unmodified control", control)
    if sys.argv[3:] == ["--replay-ara"]:
        assert method == "ARA"
        data = json.loads(out.read_text())
        assert len(data["trials"]) == N and data["stock"] == stock
        params = [ara.Parameters.from_dict(t["params"]) for t in data["trials"]]
    else:
        study.optimize(objective, n_trials=N, callbacks=callbacks)
    best = max(data["trials"], key=lambda row: row["rate"])
    data["winner"] = best["n"]
    data["control"] = control
    mod.reset_model(ctx)
    data["reset"] = score()
    assert data["reset"] == control
    try:
        mod.modify_model(ctx, params[best["n"]])
        data["replay"] = score()
        print("winning trial", best["n"], best["rate"], "replay", data["replay"])
        assert data["replay"] == best["rate"]
        data["repeats"] = [score(seed) for seed in repeats]
    finally:
        mod.reset_model(ctx)
    assert score() == control
    out.write_text(json.dumps(data, indent=1))
    print("done", best["n"], best["rate"], data["repeats"])
