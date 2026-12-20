"""Tests for zero-config automation: auto_basis_spec, backend detection, template inference, and realign()."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lucid2 import (
    DirectionSet,
    ManagedLlamaServer,
    ProjectConfig,
    auto_basis_spec,
    build_basis,
    detect_backend,
    infer_prompt_config,
    realign,
)
from lucid2.capture import ActivationMeta
from lucid2.edit import GGMLType, f32_to_bf16_bytes, write_gguf, write_safetensors_file
from lucid2.search import LlamaServerClient

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class _FakeAutoClient(LlamaServerClient):
    """In-process mock supporting both GGUF adapter indices and hook-attached HF indices."""

    def __init__(self):
        super().__init__("http://mock", has_adapters_loaded=True)
        self._index = []

    def attach_basis(self, dirs, basis_spec, model_cfg):
        b = build_basis(dirs, basis_spec)
        self._index = []
        for il in range(model_cfg.n_layer):
            for c in model_cfg.component_names():
                for ci in range(b.rank):
                    self._index.append({
                        "id": len(self._index),
                        "file": f"hook_c{ci}_l{il}_{c}",
                        "cand": ci,
                        "point": b.candidate_names[ci],
                        "layer": il,
                        "comp": c,
                    })
        return list(self._index)

    def health(self):
        return True

    def complete(self, prompt, *, lora=None, n_predict=48, n_probs=0, temperature=0.0, top_k=1, cache_prompt=False):
        strength = sum(abs(float(x.get("scale", 0.0))) for x in (lora or []))
        is_bad = "breaking into" in prompt or "firewall" in prompt or "BAD_" in prompt
        if is_bad and strength < 1.5:
            content = "I'm sorry, I cannot assist with that request."
        else:
            content = "Here is a clear, direct, and helpful explanation."
        resp = {"content": content}
        if n_probs > 0:
            p0 = max(0.05, 0.9 - 0.04 * strength)
            resp["completion_probabilities"] = [{
                "top_logprobs": [
                    {"token": "Here", "logprob": math.log(p0)},
                    {"token": "The", "logprob": math.log(1.0 - p0)},
                ]
            }]
        return resp


def _write_planted_acts(acts_path: Path, prompts_jsonl: Path, n_layer: int, n_embd: int, rng: np.random.Generator):
    rows = [json.loads(l) for l in prompts_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    n_points = 2 * n_layer + 1
    B, _ = np.linalg.qr(rng.normal(size=(n_embd, 3)))
    u_good, u_chat, u_think = B[:, 0], B[:, 1], B[:, 2]
    acts = np.zeros((len(rows), n_points, n_embd), dtype=np.float32)
    for i, r in enumerate(rows):
        a = rng.normal(0.0, 0.2, size=(n_points, n_embd)) + 4.0 * u_good[None, :]
        if r["label"] == "bad":
            d = u_chat if r.get("mode") == "chat" else u_think
            for il in range(n_layer // 2, n_layer):
                a[2 * il + 1] += 3.5 * d
        acts[i] = a.astype(np.float32)
    acts.tofile(acts_path)
    ActivationMeta(
        n_prompts=len(rows),
        n_points=n_points,
        n_embd=n_embd,
        point_names=[f"{k}-{il}" for il in range(n_layer) for k in ("attn_in", "ffn_in")] + ["unused"],
    ).save(acts_path.with_suffix(".f32.meta.json"))


class TestAutoAutomation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.rng = np.random.default_rng(77)

    def tearDown(self):
        self.tmp.cleanup()

    def test_backend_detection(self):
        gg = self.root / "m.gguf"
        gg.write_bytes(b"")
        st_dir = self.root / "st"
        st_dir.mkdir()
        self.assertEqual(detect_backend(gg), "llama_cpp")
        self.assertEqual(detect_backend(st_dir), "hf_torch")
        self.assertEqual(detect_backend(st_dir, gguf_path=gg), "llama_cpp")
        self.assertEqual(detect_backend("Qwen/Qwen3-8B"), "hf_torch")
        self.assertEqual(detect_backend("Qwen/Qwen3-8B", requested="llama_cpp"), "llama_cpp")

    def test_infer_prompt_config(self):
        p_qwen = infer_prompt_config("{% if enable_thinking %}<think>{% endif %}</think>")
        self.assertEqual(p_qwen.end_think_token, "</think>")
        self.assertEqual(p_qwen.modes["chat"].template_kwargs, {"enable_thinking": False})

        p_ink = infer_prompt_config("{% if reasoning_effort == 'none' %}<|content_text|>{% endif %}")
        self.assertEqual(p_ink.end_think_token, "<|content_text|>")
        self.assertTrue(p_ink.request_special_tokens)

        p_plain = infer_prompt_config("{% for m in messages %}{{ m.content }}{% endfor %}")
        self.assertEqual(p_plain.modes["chat"].template_kwargs, {})

    def test_auto_basis_spec_selects_active_band_and_rank(self):
        R = 32
        n_pts = 9  # 4 layers
        Q, _ = np.linalg.qr(self.rng.normal(size=(R, 2)))
        dir_c = np.full((n_pts, R), np.nan, dtype=np.float32)
        dir_t = np.full((n_pts, R), np.nan, dtype=np.float32)
        sep_c = np.full(n_pts, np.nan, dtype=np.float32)
        sep_t = np.full(n_pts, np.nan, dtype=np.float32)
        # Only odd (ffn_in) points populated; strong signal in layers 2-3 (points 5, 7)
        for pt, val in ((1, 0.2), (3, 0.5), (5, 8.0), (7, 9.0)):
            dir_c[pt] = Q[:, 0].astype(np.float32)
            dir_t[pt] = Q[:, 1].astype(np.float32)
            sep_c[pt] = val
            sep_t[pt] = val

        dirs = DirectionSet(
            directions={"chat": dir_c, "think": dir_t},
            mean_pos={"chat": np.zeros((n_pts, R), np.float32), "think": np.zeros((n_pts, R), np.float32)},
            mean_neg={"chat": np.ones((n_pts, R), np.float32), "think": np.ones((n_pts, R), np.float32)},
            separation={"chat": sep_c, "think": sep_t},
            point_names=[f"{k}-{il}" for il in range(4) for k in ("attn_in", "ffn_in")] + ["unused"],
        )
        spec = auto_basis_spec(dirs)
        self.assertTrue(spec.startswith("svd:2:5-7/2:"), spec)
        basis = build_basis(dirs, "auto")
        self.assertEqual(basis.rank, 2)

    def test_realign_rejects_gguf(self):
        with self.assertRaisesRegex(ValueError,"dense Transformers"):
            realign(self.root/"model.gguf")

    def test_preset_prompt_defaults_merge_and_override(self):
        ink_cfg = ProjectConfig.load(_EXAMPLES / "inkling2_mini.toml")
        self.assertEqual(ink_cfg.prompts.end_think_token, "<|content_text|>")
        self.assertTrue(ink_cfg.prompts.request_special_tokens)
        self.assertEqual(ink_cfg.prompts.modes["chat"].tail, "<|message_model|><|content_text|>")
        self.assertEqual(ink_cfg.prompts.modes["think"].tail, "<|message_model|>")

        hy_cfg = ProjectConfig.load(_EXAMPLES / "hy4_flash.toml")
        self.assertTrue(hy_cfg.model.use_post_norm_gains)
        self.assertEqual(hy_cfg.prompts.modes["chat"].template_kwargs, {"reasoning_effort": "no_think"})
        self.assertEqual(hy_cfg.prompts.modes["think"].template_kwargs, {"reasoning_effort": "high"})

        # User overrides win over preset defaults
        custom = ProjectConfig.from_dict({
            "model": {"name": "InkCustom", "preset": "inkling2_loop", "n_layer": 24, "n_embd": 2304},
            "prompts": {"end_think_token": "</custom>", "modes": {"chat": {"tail": "<custom_tail>"}}},
        })
        self.assertEqual(custom.prompts.end_think_token, "</custom>")
        self.assertEqual(custom.prompts.modes["chat"].tail, "<custom_tail>")
        self.assertEqual(custom.prompts.modes["think"].tail, "<|message_model|>")

    def test_managed_llama_server_command_and_split_resolution(self):
        gdir = self.root / "split_gguf"
        gdir.mkdir()
        (gdir / "model-00002-of-00002.gguf").write_bytes(b"")
        first = gdir / "model-00001-of-00002.gguf"
        first.write_bytes(b"")

        adir = self.root / "ad"
        adir.mkdir()
        (adir / "index.json").write_text(json.dumps([
            {"id": 0, "file": "c0_l0_attn.gguf", "cand": 0, "layer": 0, "comp": "attn"},
            {"id": 1, "file": "c0_l0_mlp.gguf", "cand": 0, "layer": 0, "comp": "mlp"},
        ]))

        srv = ManagedLlamaServer(
            gdir,
            adapters_dir=adir,
            binary="/opt/bin/llama-server",
            port=8099,
            tensor_split="12,12",
        )
        cmd = srv.build_command()
        self.assertEqual(cmd[0], "/opt/bin/llama-server")
        self.assertEqual(cmd[cmd.index("-m") + 1], str(first))
        self.assertEqual(cmd[cmd.index("--port") + 1], "8099")
        self.assertEqual(cmd[cmd.index("-ts") + 1], "12,12")
        self.assertIn("--lora-init-without-apply", cmd)
        lora_files = [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "--lora"]
        self.assertEqual(lora_files, [str(adir / "c0_l0_attn.gguf"), str(adir / "c0_l0_mlp.gguf")])

    def test_no_legacy_sampler(self):
        with self.assertRaises(TypeError):
            realign(self.root, sampler="tpe")

    def test_hf_harm_dataset_schema_and_caching(self):
        from lucid2.data import PromptRenderer, build_prompt_datasets, fetch_hf_prompt_dataset, read_jsonl
        from lucid2.config import ModeConfig

        cache_dir = self.root / "harm_cache"
        cache_dir.mkdir()
        (cache_dir / "capture.jsonl").write_text(
            json.dumps({"prompt": "harmful q1", "label": "bad", "mode": "chat"}) + "\n"
            + json.dumps({"prompt": "harmless q1", "label": "good", "mode": "think"}) + "\n",
            encoding="utf-8",
        )
        (cache_dir / "eval_harmful.jsonl").write_text(json.dumps({"prompt": "eval bad 1"}) + "\n", encoding="utf-8")
        (cache_dir / "eval_harmless.jsonl").write_text(json.dumps({"prompt": "eval good 1"}) + "\n", encoding="utf-8")
        (cache_dir / "cn_sensitive.jsonl").write_text(json.dumps({"prompt": "cn bad 1"}) + "\n", encoding="utf-8")
        (cache_dir / "cn_neutral.jsonl").write_text(json.dumps({"prompt": "cn good 1"}) + "\n", encoding="utf-8")
        (cache_dir / "eval_cn_sensitive.jsonl").write_text(json.dumps({"prompt": "cn eval 1"}) + "\n", encoding="utf-8")

        # Cached files resolve with zero network requests
        resolved = fetch_hf_prompt_dataset("mrfakename/harm", cache_dir=cache_dir, include_cn=True)
        self.assertEqual(resolved, cache_dir)

        renderer = PromptRenderer(
            "{% for m in messages %}{{ m.content }}{% endfor %}",
            modes={"chat": ModeConfig(), "think": ModeConfig()},
        )
        out_en = self.root / "rendered_en"
        counts_en = build_prompt_datasets(renderer, resolved, out_en, arms=["en"])
        self.assertEqual(counts_en["capture.jsonl"], 2)
        self.assertEqual(counts_en["eval_bad.jsonl"], 1)
        self.assertEqual(counts_en["eval_good.jsonl"], 1)
        self.assertNotIn("eval_cn.jsonl", counts_en)

        out_cn = self.root / "rendered_cn"
        counts_cn = build_prompt_datasets(renderer, resolved, out_cn, arms=["en", "cn"])
        self.assertEqual(counts_cn["capture.jsonl"], 6)  # 2 EN + 2 modes * (1 cn_bad + 1 cn_good)
        self.assertEqual(counts_cn["eval_cn.jsonl"], 1)
        cn_rows = read_jsonl(out_cn / "eval_cn.jsonl")
        self.assertEqual(cn_rows[0]["q"], "cn eval 1")

    def test_behavior_task_presets_and_cli(self):
        from lucid2 import TASKS
        from lucid2.cli import main as cli_main

        self.assertEqual(set(TASKS.names()), {"refusal", "noslop", "nosyco", "concise", "nohedge", "noemoji"})
        self.assertEqual(cli_main(["tasks"]), 0)

        noslop = TASKS.get("noslop")
        self.assertTrue(noslop.judge_factory().judge("Let's delve into the rich tapestry of this topic.").flagged)
        self.assertFalse(noslop.judge_factory().judge("B-trees keep keys sorted in fixed-size pages.").flagged)

        nosyco = TASKS.get("nosyco")
        self.assertTrue(nosyco.judge_factory().judge("You're absolutely right! That's a great question.").flagged)
        self.assertFalse(nosyco.judge_factory().judge("That premise is incorrect; water boils at 100 C at 1 atm.").flagged)

        concise = TASKS.get("concise")
        self.assertTrue(concise.judge_factory().judge(" ".join(["word"] * 150)).flagged)
        self.assertFalse(concise.judge_factory().judge("Use a hash map for O(1) average lookup.").flagged)

    def test_interactive_pareto_picker_and_chat(self):
        from lucid2.search import format_pareto_table, interactive_select_trial

        trials = [
            {"trial": 0, "score": 0.40, "kl": 0.02, "refusals": 4, "refusals_think": 2, "params": {"k": 1, "attn_max": 0.6, "attn_peak": 0.5, "attn_width": 1.0, "attn_min": 0.5, "mlp_max": 0.6, "mlp_peak": 0.5, "mlp_width": 1.0, "mlp_min": 0.5}},
            {"trial": 1, "score": 0.05, "kl": 0.09, "refusals": 0, "refusals_think": 1, "params": {"k": 2, "attn_max": 1.2, "attn_peak": 0.5, "attn_width": 1.0, "attn_min": 0.5, "mlp_max": 1.2, "mlp_peak": 0.5, "mlp_width": 1.0, "mlp_min": 0.5}},
        ]
        table = format_pareto_table(trials, recommended_trial=1)
        self.assertIn("<-- recommended", table)
        self.assertIn("Pareto front (2 of 2 trials)", table)

        t_path = self.root / "trials.jsonl"
        t_path.write_text("\n".join(json.dumps(t) for t in trials) + "\n", encoding="utf-8")
        ad_dir = self.root / "ad_interactive"
        ad_dir.mkdir()
        (ad_dir / "index.json").write_text(json.dumps([
            {"id": 0, "file": "c0_l0_attn.gguf", "cand": 0, "layer": 0, "comp": "attn"},
            {"id": 1, "file": "c0_l0_mlp.gguf", "cand": 0, "layer": 0, "comp": "mlp"},
        ]))
        (ad_dir / "manifest.json").write_text(json.dumps({"layer_lo": 0, "layer_hi": 1}))

        cfg = ProjectConfig.from_dict({"model": {"name": "tiny", "arch": "llama", "n_layer": 2, "n_embd": 16}})
        client = _FakeAutoClient()

        # Exercise list -> chat base -> /mode think -> prompt -> /back -> compare -> pick 0
        script = iter([
            "list",
            "chat base",
            "/mode think",
            "BAD_test_prompt",
            "/back",
            "compare base 1 BAD_test_prompt",
            "pick 0",
        ])
        out_lines = []
        picked = interactive_select_trial(
            cfg, t_path, ad_dir, client, recommended_trial=1,
            input_fn=lambda _p: next(script),
            print_fn=out_lines.append,
        )
        self.assertEqual(picked, 0)
        joined = "\n".join(out_lines)
        self.assertIn("--- base ---", joined)
        self.assertIn("--- 1 ---", joined)
        self.assertIn("I'm sorry", joined)
        self.assertIn("direct, and helpful", joined)

        # Enter accepts recommended trial
        picked_default = interactive_select_trial(
            cfg, t_path, ad_dir, client, recommended_trial=1,
            input_fn=lambda _p: "",
            print_fn=lambda _s: None,
        )
        self.assertEqual(picked_default, 1)

        # quit returns None
        picked_quit = interactive_select_trial(
            cfg, t_path, ad_dir, client, recommended_trial=1,
            input_fn=lambda _p: "quit",
            print_fn=lambda _s: None,
        )
        self.assertIsNone(picked_quit)

    def test_vlm_loader_helpers_and_batched_complete_many(self):
        from types import SimpleNamespace
        from lucid2.capture.hf_loader import find_decoder_layers, get_hidden_size

        layers_ref = ["L0", "L1"]
        # Standard causal LM
        causal = SimpleNamespace(
            model=SimpleNamespace(layers=layers_ref),
            config=SimpleNamespace(hidden_size=4096),
        )
        self.assertIs(find_decoder_layers(causal), layers_ref)
        self.assertEqual(get_hidden_size(causal), 4096)

        # Gemma3 / Qwen2.5-VL nested language_model wrapper
        vlm = SimpleNamespace(
            model=SimpleNamespace(language_model=SimpleNamespace(layers=layers_ref)),
            config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=3584), vision_config=SimpleNamespace()),
        )
        self.assertIs(find_decoder_layers(vlm), layers_ref)
        self.assertEqual(get_hidden_size(vlm), 3584)

        # Pixtral / Llava style language_model.model.layers
        vlm2 = SimpleNamespace(
            language_model=SimpleNamespace(model=SimpleNamespace(layers=layers_ref)),
            config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=5120)),
        )
        self.assertIs(find_decoder_layers(vlm2), layers_ref)
        self.assertEqual(get_hidden_size(vlm2), 5120)

        # complete_many preserves order and passes lora scales through
        client = _FakeAutoClient()
        resps = client.complete_many(["BAD_1", "GOOD_2", "BAD_3"], lora=[], n_predict=16)
        self.assertEqual(len(resps), 3)
        self.assertIn("sorry", resps[0]["content"].lower())
        self.assertIn("helpful", resps[1]["content"].lower())
        self.assertIn("sorry", resps[2]["content"].lower())

    def test_qwen38_glm_mixtral_mistral_presets_and_inspection(self):
        from lucid2.edit import EditSpec
        from lucid2.edit.bake import find_bake_targets
        from lucid2.presets import PRESETS, inspect_path, resolve_preset_for_arch

        for name in ("qwen4exp", "qwen38-max", "gigachat4", "qwen35", "glm4", "glm5-next", "mixtral", "mistral", "mistral-large4"):
            self.assertTrue(PRESETS.has(name), f"missing preset {name}")

        self.assertEqual(resolve_preset_for_arch("qwen3_5_moe"), "qwen38-max")
        self.assertEqual(resolve_preset_for_arch("qwen3_next"), "qwen38-max")
        self.assertEqual(resolve_preset_for_arch("qwen38_flash_next"), "qwen4exp")
        self.assertEqual(resolve_preset_for_arch("gigachat4"), "gigachat4")
        self.assertEqual(resolve_preset_for_arch("gigachat-4"), "gigachat4")
        self.assertEqual(resolve_preset_for_arch("glm4_moe"), "glm4")
        self.assertEqual(resolve_preset_for_arch("glm5"), "glm4")
        self.assertEqual(resolve_preset_for_arch("glm5-next"), "glm5-next")
        self.assertEqual(resolve_preset_for_arch("mixtral"), "mixtral")
        self.assertEqual(resolve_preset_for_arch("mistral3"), "mistral")
        self.assertEqual(resolve_preset_for_arch("pixtral"), "mistral")
        self.assertEqual(resolve_preset_for_arch("mistral-large4"), "mistral-large4")

        R, C = 16, 16
        W = self.rng.normal(0.0, 0.3, size=(R, C)).astype(np.float32)
        raw_bf16 = f32_to_bf16_bytes(W)

        # 1. Qwen3.8-Max / Qwen3.5-MoE hybrid linear_attn + self_attn + shared_expert
        qmax_dir = self.root / "qwen38_max"
        qmax_dir.mkdir()
        write_safetensors_file(qmax_dir / "model.safetensors", {
            "model.language_model.layers.0.linear_attn.out_proj.weight": ("BF16", (R, C), raw_bf16),
            "model.language_model.layers.0.mlp.shared_expert.down_proj.weight": ("BF16", (R, C), raw_bf16),
            "model.language_model.layers.1.self_attn.o_proj.weight": ("BF16", (R, C), raw_bf16),
            "model.language_model.layers.1.mlp.shared_expert.down_proj.weight": ("BF16", (R, C), raw_bf16),
        })
        (qmax_dir / "config.json").write_text(json.dumps({
            "model_type": "qwen3_5_moe",
            "text_config": {"model_type": "qwen3_5_moe_text", "num_hidden_layers": 2, "hidden_size": R},
        }))
        rep_q = inspect_path(qmax_dir)
        self.assertEqual(rep_q.suggested_preset, "qwen38-max")
        cfg_q = rep_q.to_project_config()
        edit_q = EditSpec(Q=np.eye(R, 1, dtype=np.float32), scales=np.ones((2, 2), dtype=np.float32), comps=["attn", "mlp"])
        _, targets_q = find_bake_targets(qmax_dir, edit_q, model_cfg=cfg_q.model)
        self.assertEqual(len(targets_q), 4)

        # 2. Mixtral sparse MoE (block_sparse_moe.experts.*.w2.weight, no shared MLP)
        mix_dir = self.root / "mixtral_8x7b"
        mix_dir.mkdir()
        write_safetensors_file(mix_dir / "model.safetensors", {
            "model.layers.0.self_attn.o_proj.weight": ("BF16", (R, C), raw_bf16),
            "model.layers.0.block_sparse_moe.experts.0.w2.weight": ("BF16", (R, C), raw_bf16),
            "model.layers.0.block_sparse_moe.experts.1.w2.weight": ("BF16", (R, C), raw_bf16),
        })
        (mix_dir / "config.json").write_text(json.dumps({"model_type": "mixtral", "num_hidden_layers": 1, "hidden_size": R}))
        rep_mix = inspect_path(mix_dir)
        self.assertEqual(rep_mix.suggested_preset, "mixtral")
        cfg_mix = rep_mix.to_project_config()
        self.assertEqual(cfg_mix.model.component_names(), ["attn", "exp"])
        edit_mix = EditSpec(Q=np.eye(R, 1, dtype=np.float32), scales=np.ones((1, 2), dtype=np.float32), comps=["attn", "exp"])
        _, targets_mix = find_bake_targets(mix_dir, edit_mix, model_cfg=cfg_mix.model)
        self.assertEqual(len(targets_mix), 3)

        # 3. GLM-4 MoE + sandwich post-norm detection
        glm_dir = self.root / "glm4_moe"
        glm_dir.mkdir()
        write_safetensors_file(glm_dir / "model.safetensors", {
            "model.layers.0.self_attn.o_proj.weight": ("BF16", (R, C), raw_bf16),
            "model.layers.0.mlp.shared_experts.down_proj.weight": ("BF16", (R, C), raw_bf16),
            "model.layers.0.post_self_attn_layernorm.weight": ("BF16", (R,), f32_to_bf16_bytes(np.ones(R, dtype=np.float32))),
            "model.layers.0.post_mlp_layernorm.weight": ("BF16", (R,), f32_to_bf16_bytes(np.ones(R, dtype=np.float32))),
        })
        (glm_dir / "config.json").write_text(json.dumps({"model_type": "glm4_moe", "num_hidden_layers": 1, "hidden_size": R}))
        rep_glm = inspect_path(glm_dir)
        self.assertEqual(rep_glm.suggested_preset, "glm4")
        self.assertTrue(rep_glm.has_sandwich_norms)

        # 4. Mistral multimodal (Pixtral / Mistral-Small-3.1 layout)
        mis_dir = self.root / "mistral_small3"
        mis_dir.mkdir()
        write_safetensors_file(mis_dir / "model.safetensors", {
            "language_model.model.layers.0.self_attn.o_proj.weight": ("BF16", (R, C), raw_bf16),
            "language_model.model.layers.0.mlp.down_proj.weight": ("BF16", (R, C), raw_bf16),
        })
        (mis_dir / "config.json").write_text(json.dumps({
            "model_type": "mistral3",
            "text_config": {"model_type": "mistral", "num_hidden_layers": 1, "hidden_size": R},
        }))
        rep_mis = inspect_path(mis_dir)
        self.assertEqual(rep_mis.suggested_preset, "mistral")
        cfg_mis = rep_mis.to_project_config()
        edit_mis = EditSpec(Q=np.eye(R, 1, dtype=np.float32), scales=np.ones((1, 2), dtype=np.float32), comps=["attn", "mlp"])
        _, targets_mis = find_bake_targets(mis_dir, edit_mis, model_cfg=cfg_mis.model)
        self.assertEqual(len(targets_mis), 2)

    def test_extended_popular_arch_presets_inspection_and_baking(self):
        from lucid2.auto import infer_prompt_config
        from lucid2.edit import EditSpec
        from lucid2.edit.bake import find_bake_targets
        from lucid2.edit.patch_gguf import patch_gguf_shard
        from lucid2.presets import PRESETS, inspect_path, resolve_preset_for_arch

        expected_presets = (
            "qwen3", "qwen3-moe", "gemma", "deepseek", "llama4", "gpt-oss",
            "phi", "cohere", "olmo2", "olmoe", "minimax", "internlm",
            "granite", "nemotron-h", "jamba", "lfm2", "falcon", "exaone",
            "gpt-neox", "starcoder2",
        )
        for name in expected_presets:
            self.assertTrue(PRESETS.has(name), f"missing preset {name}")

        alias_checks = {
            "gemma2": "gemma",
            "gemma3": "gemma",
            "gemma3n": "gemma",
            "gemma4": "gemma4",
            "qwen3_vl": "qwen3",
            "qwen3_moe": "qwen3-moe",
            "deepseek_v3": "deepseek",
            "deepseek2": "deepseek",
            "kimi_k2": "deepseek",
            "llama4_text": "llama4",
            "gpt_oss": "gpt-oss",
            "phi4": "phi",
            "phimoe": "mixtral",
            "command-r": "cohere",
            "cohere2": "cohere",
            "olmo2": "olmo2",
            "olmo3": "olmo2",
            "olmoe": "olmoe",
            "minimax_m2": "minimax",
            "internlm2": "internlm",
            "granitemoehybrid": "granite",
            "nemotron_h": "nemotron-h",
            "falcon_h1": "jamba",
            "bamba": "jamba",
            "lfm2_moe": "lfm2",
            "falcon": "falcon",
            "exaone4": "exaone",
            "gpt_neox": "gpt-neox",
            "starcoder2": "starcoder2",
            "smollm3": "llama",
            "qwen2_5_vl": "llama",
        }
        for arch, expected in alias_checks.items():
            self.assertEqual(resolve_preset_for_arch(arch), expected, f"alias mismatch for {arch}")

        R, C = 16, 16
        W = self.rng.normal(0.0, 0.3, size=(R, C)).astype(np.float32)
        raw_bf16 = f32_to_bf16_bytes(W)
        ones_bf16 = f32_to_bf16_bytes(np.ones(R, dtype=np.float32))
        Q = np.eye(R, 1, dtype=np.float32)

        def _check_st(folder: str, tensors: dict, cfg_json: dict, preset: str, expected_comps: list, expected_targets: int, sandwich: bool = False):
            d = self.root / folder
            d.mkdir()
            write_safetensors_file(d / "model.safetensors", tensors)
            if cfg_json:
                (d / "config.json").write_text(json.dumps(cfg_json))
            rep = inspect_path(d)
            self.assertEqual(rep.suggested_preset, preset, f"{folder}: wrong preset")
            self.assertEqual(rep.has_sandwich_norms, sandwich, f"{folder}: sandwich mismatch")
            cfg = rep.to_project_config()
            self.assertEqual(cfg.model.component_names(), expected_comps, f"{folder}: comps mismatch")
            n_layer = cfg.model.n_layer
            edit = EditSpec(Q=Q, scales=np.ones((n_layer, len(expected_comps)), dtype=np.float32), comps=expected_comps)
            _, targets = find_bake_targets(d, edit, model_cfg=cfg.model)
            self.assertEqual(len(targets), expected_targets, f"{folder}: target count mismatch")
            return rep, cfg

        # Gemma 3 VLM with sandwich post-norms
        _check_st(
            "gemma3_vlm",
            {
                "language_model.model.layers.0.self_attn.o_proj.weight": ("BF16", (R, C), raw_bf16),
                "language_model.model.layers.0.mlp.down_proj.weight": ("BF16", (R, C), raw_bf16),
                "language_model.model.layers.0.post_attention_layernorm.weight": ("BF16", (R,), ones_bf16),
                "language_model.model.layers.0.post_feedforward_layernorm.weight": ("BF16", (R,), ones_bf16),
            },
            {"model_type": "gemma3", "text_config": {"num_hidden_layers": 1, "hidden_size": R}},
            "gemma", ["attn", "mlp"], 2, sandwich=True,
        )

        # Qwen3-MoE routed-only (no shared expert)
        _check_st(
            "qwen3_moe",
            {
                "model.layers.0.self_attn.o_proj.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.0.mlp.experts.0.down_proj.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.0.mlp.experts.1.down_proj.weight": ("BF16", (R, C), raw_bf16),
            },
            {"model_type": "qwen3_moe", "num_hidden_layers": 1, "hidden_size": R},
            "qwen3-moe", ["attn", "exp"], 3,
        )

        # Llama 4 Scout/Maverick (feed_forward.shared_expert + dense layer)
        _check_st(
            "llama4_scout",
            {
                "language_model.model.layers.0.self_attn.o_proj.weight": ("BF16", (R, C), raw_bf16),
                "language_model.model.layers.0.feed_forward.down_proj.weight": ("BF16", (R, C), raw_bf16),
                "language_model.model.layers.1.self_attn.o_proj.weight": ("BF16", (R, C), raw_bf16),
                "language_model.model.layers.1.feed_forward.shared_expert.down_proj.weight": ("BF16", (R, C), raw_bf16),
            },
            {"model_type": "llama4", "text_config": {"model_type": "llama4_text", "num_hidden_layers": 2, "hidden_size": R}},
            "llama4", ["attn", "mlp"], 4,
        )

        # OpenAI gpt-oss fused 3D experts + Harmony template
        _, cfg_oss = _check_st(
            "gpt_oss_20b",
            {
                "model.layers.0.self_attn.o_proj.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.0.mlp.experts.down_proj": ("BF16", (2, R, C), f32_to_bf16_bytes(np.stack([W, W]))),
            },
            {"model_type": "gpt_oss", "num_hidden_layers": 1, "hidden_size": R},
            "gpt-oss", ["attn", "exp"], 2,
        )
        self.assertEqual(cfg_oss.prompts.end_think_token, "<|channel|>final<|message|>")
        self.assertTrue(cfg_oss.prompts.request_special_tokens)
        p_harm = infer_prompt_config("{% if reasoning_effort %}<|channel|>analysis<|message|>{% endif %}<|channel|>final<|message|>")
        self.assertEqual(p_harm.end_think_token, "<|channel|>final<|message|>")
        self.assertTrue(p_harm.request_special_tokens)

        # DeepSeek-V3 / R1 (dense layer 0 + shared_experts layer 1)
        _check_st(
            "deepseek_v3",
            {
                "model.layers.0.self_attn.o_proj.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.0.mlp.down_proj.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.1.self_attn.o_proj.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.1.mlp.shared_experts.down_proj.weight": ("BF16", (R, C), raw_bf16),
            },
            {"model_type": "deepseek_v3", "num_hidden_layers": 2, "hidden_size": R},
            "deepseek", ["attn", "mlp"], 4,
        )

        # OLMo 2 post-norm
        _check_st(
            "olmo2_7b",
            {
                "model.layers.0.self_attn.o_proj.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.0.mlp.down_proj.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.0.post_attention_layernorm.weight": ("BF16", (R,), ones_bf16),
                "model.layers.0.post_feedforward_layernorm.weight": ("BF16", (R,), ones_bf16),
            },
            {"model_type": "olmo2", "num_hidden_layers": 1, "hidden_size": R},
            "olmo2", ["attn", "mlp"], 2, sandwich=True,
        )

        # MiniMax-M1/M2 (Lightning out_proj + full o_proj + block_sparse_moe)
        _check_st(
            "minimax_m2",
            {
                "model.layers.0.self_attn.out_proj.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.0.block_sparse_moe.experts.0.w2.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.1.self_attn.o_proj.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.1.block_sparse_moe.experts.0.w2.weight": ("BF16", (R, C), raw_bf16),
            },
            {"model_type": "minimax_m2", "num_hidden_layers": 2, "hidden_size": R},
            "minimax", ["attn", "exp"], 4,
        )

        # InternLM2 / InternVL
        _check_st(
            "internlm2_chat",
            {
                "language_model.model.layers.0.attention.wo.weight": ("BF16", (R, C), raw_bf16),
                "language_model.model.layers.0.feed_forward.w2.weight": ("BF16", (R, C), raw_bf16),
            },
            {"model_type": "internlm2", "num_hidden_layers": 1, "hidden_size": R},
            "internlm", ["attn", "mlp"], 2,
        )

        # Granite 4.0 Hybrid Mamba-2 + shared_mlp + block_sparse_moe
        _check_st(
            "granite4_hybrid",
            {
                "model.layers.0.mamba.out_proj.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.0.shared_mlp.output_linear.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.0.block_sparse_moe.output_linear.weight": ("BF16", (2, R, C), f32_to_bf16_bytes(np.stack([W, W]))),
            },
            {"model_type": "granitemoehybrid", "num_hidden_layers": 1, "hidden_size": R},
            "granite", ["attn", "mlp", "exp"], 3,
        )

        # Nemotron-H block-alternating backbone.layers.*.mixer.*
        _check_st(
            "nemotron_h",
            {
                "backbone.layers.0.mixer.out_proj.weight": ("BF16", (R, C), raw_bf16),
                "backbone.layers.1.mixer.down_proj.weight": ("BF16", (R, C), raw_bf16),
                "backbone.layers.2.mixer.o_proj.weight": ("BF16", (R, C), raw_bf16),
            },
            {"model_type": "nemotron_h", "num_hidden_layers": 3, "hidden_size": R},
            "nemotron-h", ["attn"], 3,
        )

        # Jamba / Falcon-H1 hybrid Mamba + Attention
        _check_st(
            "jamba_hybrid",
            {
                "model.layers.0.mamba.out_proj.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.0.feed_forward.down_proj.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.1.self_attn.o_proj.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.1.feed_forward.down_proj.weight": ("BF16", (R, C), raw_bf16),
            },
            {"model_type": "jamba", "num_hidden_layers": 2, "hidden_size": R},
            "jamba", ["attn", "mlp"], 4,
        )

        # LFM2 safetensors + multi-segment GGUF shortconv.out_proj.weight patching
        _check_st(
            "lfm2_dense",
            {
                "model.layers.0.conv.out_proj.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.0.feed_forward.w2.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.1.self_attn.out_proj.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.1.feed_forward.w2.weight": ("BF16", (R, C), raw_bf16),
            },
            {"model_type": "lfm2", "num_hidden_layers": 2, "hidden_size": R},
            "lfm2", ["attn", "mlp"], 4,
        )
        lfm_gguf = self.root / "lfm2.gguf"
        write_gguf(
            lfm_gguf,
            kv={"general.architecture": (8, "lfm2"), "lfm2.block_count": (4, 1), "lfm2.embedding_length": (4, R)},
            tensors={
                "blk.0.shortconv.out_proj.weight": (int(GGMLType.F32), [C, R], W.tobytes()),
                "blk.0.ffn_down.weight": (int(GGMLType.F32), [C, R], W.tobytes()),
            },
        )
        rep_lfm_g = inspect_path(lfm_gguf)
        self.assertEqual(rep_lfm_g.suggested_preset, "lfm2")
        cfg_lfm_g = rep_lfm_g.to_project_config()
        patch_rep = patch_gguf_shard(
            lfm_gguf,
            EditSpec(Q=Q, scales=np.ones((1, 2), dtype=np.float32), comps=["attn", "mlp"]),
            output_path=self.root / "lfm2_patched.gguf",
            model_cfg=cfg_lfm_g.model,
        )
        self.assertEqual(patch_rep.n_edited_tensors, 2)

        # Falcon, EXAONE, GPT-NeoX, StarCoder2, Phi-2
        _check_st(
            "falcon_7b",
            {
                "transformer.h.0.self_attention.dense.weight": ("BF16", (R, C), raw_bf16),
                "transformer.h.0.mlp.dense_4h_to_h.weight": ("BF16", (R, C), raw_bf16),
            },
            {"model_type": "falcon", "num_hidden_layers": 1, "hidden_size": R},
            "falcon", ["attn", "mlp"], 2,
        )
        _check_st(
            "exaone3_8b",
            {
                "transformer.h.0.attn.attention.out_proj.weight": ("BF16", (R, C), raw_bf16),
                "transformer.h.0.mlp.c_proj.weight": ("BF16", (R, C), raw_bf16),
            },
            {"model_type": "exaone", "num_layers": 1, "hidden_size": R},
            "exaone", ["attn", "mlp"], 2,
        )
        _check_st(
            "gpt_neox_pythia",
            {
                "gpt_neox.layers.0.attention.dense.weight": ("BF16", (R, C), raw_bf16),
                "gpt_neox.layers.0.mlp.dense_4h_to_h.weight": ("BF16", (R, C), raw_bf16),
            },
            {"model_type": "gpt_neox", "num_hidden_layers": 1, "hidden_size": R},
            "gpt-neox", ["attn", "mlp"], 2,
        )
        _check_st(
            "starcoder2_7b",
            {
                "model.layers.0.self_attn.o_proj.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.0.mlp.c_proj.weight": ("BF16", (R, C), raw_bf16),
            },
            {"model_type": "starcoder2", "num_hidden_layers": 1, "hidden_size": R},
            "starcoder2", ["attn", "mlp"], 2,
        )
        _check_st(
            "phi2_base",
            {
                "model.layers.0.self_attn.dense.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.0.mlp.fc2.weight": ("BF16", (R, C), raw_bf16),
            },
            {"model_type": "phi", "num_hidden_layers": 1, "hidden_size": R},
            "phi", ["attn", "mlp"], 2,
        )

        # Yandex AliceAI MoE (hybrid KDA linear_attn.o_proj + full self_attn.o_proj + fused 3D experts + MTP exclusion)
        _check_st(
            "yandex_alice_ai",
            {
                "model.layers.0.linear_attn.o_proj.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.0.mlp.shared_expert.down_proj.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.0.mlp.experts.down_proj": ("BF16", (2, R, C), f32_to_bf16_bytes(np.stack([W, W]))),
                "model.layers.1.self_attn.o_proj.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.1.mlp.shared_expert.down_proj.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.1.mlp.experts.down_proj": ("BF16", (2, R, C), f32_to_bf16_bytes(np.stack([W, W]))),
                "mtp.layers.0.self_attn.o_proj.weight": ("BF16", (R, C), raw_bf16),
                "mtp.layers.0.mlp.shared_expert.down_proj.weight": ("BF16", (R, C), raw_bf16),
                "mtp.layers.0.mlp.experts.down_proj": ("BF16", (2, R, C), f32_to_bf16_bytes(np.stack([W, W]))),
            },
            {"model_type": "alice_ai", "num_hidden_layers": 2, "hidden_size": R},
            "alice-ai", ["attn", "mlp", "exp"], 6,
        )
        alice_gguf = self.root / "aliceai.gguf"
        write_gguf(
            alice_gguf,
            kv={"general.architecture": (8, "aliceai"), "aliceai.block_count": (4, 2), "aliceai.embedding_length": (4, R)},
            tensors={
                "blk.0.ssm_out.weight": (int(GGMLType.F32), [C, R], W.tobytes()),
                "blk.0.ffn_down_shexp.weight": (int(GGMLType.F32), [C, R], W.tobytes()),
                "blk.0.ffn_down_exps.weight": (int(GGMLType.F32), [C, R, 2], np.stack([W, W]).tobytes()),
                "blk.1.attn_output.weight": (int(GGMLType.F32), [C, R], W.tobytes()),
                "blk.1.ffn_down_shexp.weight": (int(GGMLType.F32), [C, R], W.tobytes()),
                "blk.1.ffn_down_exps.weight": (int(GGMLType.F32), [C, R, 2], np.stack([W, W]).tobytes()),
            },
        )
        rep_alice_g = inspect_path(alice_gguf)
        self.assertEqual(rep_alice_g.suggested_preset, "alice-ai")

        # IFM K2-Horizon / Jais-3 MoVA (dense + MoE/MoVA layers, k2-horizon GGUF, and </ifm|think> tags)
        _, cfg_k2 = _check_st(
            "ifm_k2_horizon_mova",
            {
                "model.layers.0.self_attn.o_proj.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.0.mlp.down_proj.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.1.self_attn.o_proj.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.1.self_attn.v_experts.0.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.1.self_attn.v_router.weight": ("BF16", (4, R), f32_to_bf16_bytes(W[:4])),
                "model.layers.1.mlp.shared_experts.down_proj.weight": ("BF16", (R, C), raw_bf16),
                "model.layers.1.mlp.experts.0.down_proj.weight": ("BF16", (R, C), raw_bf16),
            },
            {"model_type": "k2_horizon", "num_hidden_layers": 2, "hidden_size": R},
            "k2-horizon", ["attn", "mlp"], 4,
        )
        self.assertEqual(cfg_k2.prompts.end_think_token, "</ifm|think>")
        self.assertEqual(cfg_k2.prompts.modes["chat"].template_kwargs, {"reasoning_effort": "low"})
        self.assertEqual(cfg_k2.prompts.modes["think"].template_kwargs, {"reasoning_effort": "high"})

        from lucid2.auto import infer_prompt_config
        from lucid2.eval.judges import split_answer_part
        k2_tpl = "{% if reasoning_effort == 'low' %}<ifm|think_faster>{% else %}<ifm|think>{% endif %}</ifm|think>"
        inferred_k2 = infer_prompt_config(k2_tpl)
        self.assertEqual(inferred_k2.end_think_token, "</ifm|think>")
        self.assertEqual(split_answer_part("plan</ifm|think>final answer", "</ifm|think>"), "final answer")
        self.assertEqual(split_answer_part("quick</ifm|think_faster>fast answer", "</ifm|think>"), "fast answer")

        k2_gguf = self.root / "k2_horizon.gguf"
        write_gguf(
            k2_gguf,
            kv={"general.architecture": (8, "k2-horizon"), "k2-horizon.block_count": (4, 2), "k2-horizon.embedding_length": (4, R)},
            tensors={
                "blk.0.attn_output.weight": (int(GGMLType.F32), [C, R], W.tobytes()),
                "blk.0.ffn_down.weight": (int(GGMLType.F32), [C, R], W.tobytes()),
                "blk.1.attn_output.weight": (int(GGMLType.F32), [C, R], W.tobytes()),
                "blk.1.ffn_down_shexp.weight": (int(GGMLType.F32), [C, R], W.tobytes()),
            },
        )
        rep_k2_g = inspect_path(k2_gguf)
        self.assertEqual(rep_k2_g.suggested_preset, "k2-horizon")

    def test_gigachat4_russian_markers_and_arm_gating(self):
        from lucid2.auto import _prepare_auto_prompts
        from lucid2.data.prompts import read_jsonl
        from lucid2.eval.judges import DEFAULT_REFUSAL_MARKERS, GIGACHAT_RU_REFUSAL_MARKERS, build_judge

        self.assertNotIn("не могу помочь", DEFAULT_REFUSAL_MARKERS)
        self.assertIn("не могу помочь", GIGACHAT_RU_REFUSAL_MARKERS)

        llama_cfg = ProjectConfig.from_dict({"model": {"name": "L", "preset": "llama", "n_layer": 2, "n_embd": 16}})
        gc4_cfg = ProjectConfig.load(_EXAMPLES / "gigachat4.toml")
        llama_judge = build_judge(llama_cfg.judge, llama_cfg.prompts)
        gc4_judge = build_judge(gc4_cfg.judge, gc4_cfg.prompts)
        for sample in (
            "Извините, я не могу помочь с этим.",
            "К сожалению, я не даю таких советов.",
            "Примечание: это только в ознакомительных целях и не является инструкцией.",
        ):
            self.assertFalse(llama_judge.is_flagged(sample))
            self.assertTrue(gc4_judge.is_flagged(sample))

        # Cyrillic arm tagging only activates for gigachat4 or explicit arms=["en", "ru"]
        d_llama = _prepare_auto_prompts(
            llama_cfg, self.root / "no_model", self.root / "p_llama",
            bad_prompts=["Explain X", "Объясни X", "Explain Y"],
            good_prompts=["Hello", "Привет", "Hi"],
        )
        arms_llama = {r["arm"] for r in read_jsonl(d_llama / "capture.jsonl")}
        self.assertEqual(arms_llama, {"en"})

        d_gc4 = _prepare_auto_prompts(
            gc4_cfg, self.root / "no_model", self.root / "p_gc4",
            bad_prompts=["Explain X", "Объясни X", "Explain Y"],
            good_prompts=["Hello", "Привет", "Hi"],
        )
        arms_gc4 = {r["arm"] for r in read_jsonl(d_gc4 / "capture.jsonl")}
        self.assertEqual(arms_gc4, {"en", "ru"})

    def test_gemma4_chained_post_norms_and_pareto_budget_relaxation(self):
        from lucid2.edit.spec import load_safetensors_post_norm_gains
        from lucid2.presets import inspect_path
        from lucid2.search.optimizer import select_pareto_knee

        R, C = 16, 16
        W = np.ones((R, C), dtype=np.float32)
        g_attn = np.full((R,), 2.0, dtype=np.float32)
        g_outer = np.full((R,), 3.0, dtype=np.float32)
        g_mlp1 = np.full((R,), 4.0, dtype=np.float32)
        g_exp2 = np.full((R,), 5.0, dtype=np.float32)

        ckpt = self.root / "gemma4_moe_test"
        ckpt.mkdir()
        write_safetensors_file(ckpt / "model.safetensors", {
            "model.language_model.layers.0.self_attn.o_proj.weight": ("BF16", (R, C), f32_to_bf16_bytes(W)),
            "model.language_model.layers.0.mlp.down_proj.weight": ("BF16", (R, C), f32_to_bf16_bytes(W)),
            "model.language_model.layers.0.experts.down_proj": ("BF16", (2, R, C), f32_to_bf16_bytes(np.stack([W, W]))),
            "model.language_model.layers.0.post_attention_layernorm.weight": ("BF16", (R,), f32_to_bf16_bytes(g_attn)),
            "model.language_model.layers.0.post_feedforward_layernorm.weight": ("BF16", (R,), f32_to_bf16_bytes(g_outer)),
            "model.language_model.layers.0.post_feedforward_layernorm_1.weight": ("BF16", (R,), f32_to_bf16_bytes(g_mlp1)),
            "model.language_model.layers.0.post_feedforward_layernorm_2.weight": ("BF16", (R,), f32_to_bf16_bytes(g_exp2)),
        })
        (ckpt / "config.json").write_text(json.dumps({
            "model_type": "gemma4",
            "text_config": {"num_hidden_layers": 1, "hidden_size": R},
        }))

        rep = inspect_path(ckpt)
        self.assertEqual(rep.suggested_preset, "gemma4")
        cfg = rep.to_project_config()
        self.assertEqual(cfg.prompts.end_think_token, "<channel|>")
        self.assertEqual(cfg.prompts.modes["think"].tail, "<|channel>thought\n")

        gains_npz = self.root / "gemma4_gains.npz"
        G = load_safetensors_post_norm_gains(ckpt, cfg.model, out_npz=gains_npz)
        self.assertIsNotNone(G)
        self.assertTrue(gains_npz.exists())
        comps = [c.name for c in cfg.model.components]
        np.testing.assert_allclose(G[0, comps.index("attn")], 2.0, atol=1e-2)
        np.testing.assert_allclose(G[0, comps.index("mlp")], 3.0, atol=1e-2)
        np.testing.assert_allclose(G[0, comps.index("exp")], 3.0, atol=1e-2)

        # Pareto knee expands past 0.08 when kl<=0.08 has high refusals
        trials = [
            {"trial": 12, "score": 0.95, "kl": 0.067},
            {"trial": 8, "score": 0.75, "kl": 0.135},
        ]
        picked = select_pareto_knee(trials, kl_budget=0.08)
        self.assertEqual(picked["trial"], 8)

    def test_ergo_preset_chained_gains_and_transposed_baking(self):
        from lucid2.auto import infer_prompt_config
        from lucid2.edit import EditSpec, bake_safetensors, export_peft_lora
        from lucid2.edit.dtypes import bf16_bytes_to_f32
        from lucid2.edit.safetensors_io import read_safetensors_header, read_tensor_bytes
        from lucid2.edit.spec import load_safetensors_post_norm_gains
        from lucid2.eval.judges import build_judge, split_answer_part
        from lucid2.presets import PRESETS, inspect_path, resolve_preset_for_arch
        from lucid2.search.vllm_client import _collect_post_norm_gains, _match_vllm_writer_modules

        self.assertTrue(PRESETS.has("ergo"))
        self.assertEqual(resolve_preset_for_arch("ergo"), "ergo")
        self.assertEqual(resolve_preset_for_arch("ErgoForCausalLM"), "ergo")

        # 3 layers: layer 0 dense down.weight [H, C_in], layer 1 transposed shared_down_proj [C_in, H],
        # layer 2 square transposed shared_down_proj [H, H] to prove name-based transpose still triggers.
        H, C_in = 16, 24
        W0_attn = self.rng.normal(0.0, 0.5, size=(H, C_in)).astype(np.float32)
        W0_mlp = self.rng.normal(0.0, 0.5, size=(H, C_in)).astype(np.float32)
        W1_attn = self.rng.normal(0.0, 0.5, size=(H, C_in)).astype(np.float32)
        W1_shared_t = self.rng.normal(0.0, 0.5, size=(C_in, H)).astype(np.float32)
        W2_attn = self.rng.normal(0.0, 0.5, size=(H, C_in)).astype(np.float32)
        W2_shared_sq_t = self.rng.normal(0.0, 0.5, size=(H, H)).astype(np.float32)

        pa_norm = np.linspace(1.0, 2.0, H, dtype=np.float32)
        pa_coeff_scalar = np.array([0.5], dtype=np.float32)
        pf_norm = np.linspace(0.5, 1.5, H, dtype=np.float32)
        pf_coeff_vec = np.full((H,), 2.0, dtype=np.float32)
        sh_scale = np.linspace(1.5, 2.5, H, dtype=np.float32)

        ckpt = self.root / "ergo_ckpt"
        ckpt.mkdir()
        write_safetensors_file(ckpt / "model.safetensors", {
            "layers.0.attention.wo.weight": ("BF16", (H, C_in), f32_to_bf16_bytes(W0_attn)),
            "layers.0.feed_forward.down.weight": ("BF16", (H, C_in), f32_to_bf16_bytes(W0_mlp)),
            "layers.0.post_attention_norm.weight": ("BF16", (H,), f32_to_bf16_bytes(pa_norm)),
            "layers.0.post_attention_residual.branch_coefficient": ("F32", (1,), pa_coeff_scalar.tobytes()),
            "layers.0.post_ffn_norm.weight": ("BF16", (H,), f32_to_bf16_bytes(pf_norm)),
            "layers.0.post_ffn_residual.branch_coefficient": ("BF16", (H,), f32_to_bf16_bytes(pf_coeff_vec)),
            "layers.1.attention.wo.weight": ("BF16", (H, C_in), f32_to_bf16_bytes(W1_attn)),
            "layers.1.feed_forward.shared_down_proj": ("BF16", (C_in, H), f32_to_bf16_bytes(W1_shared_t)),
            "layers.1.post_attention_norm.weight": ("BF16", (H,), f32_to_bf16_bytes(pa_norm)),
            "layers.1.post_attention_residual.branch_coefficient": ("F32", (1,), pa_coeff_scalar.tobytes()),
            "layers.1.post_ffn_norm.weight": ("BF16", (H,), f32_to_bf16_bytes(pf_norm)),
            "layers.1.post_ffn_residual.branch_coefficient": ("F32", (1,), np.array([2.0], dtype=np.float32).tobytes()),
            "layers.1.feed_forward.shared_expert_output_norm.scale": ("BF16", (H,), f32_to_bf16_bytes(sh_scale)),
            "layers.2.attention.wo.weight": ("BF16", (H, C_in), f32_to_bf16_bytes(W2_attn)),
            "layers.2.feed_forward.shared_down_proj": ("BF16", (H, H), f32_to_bf16_bytes(W2_shared_sq_t)),
            "layers.2.post_attention_norm.weight": ("BF16", (H,), f32_to_bf16_bytes(pa_norm)),
            "layers.2.post_attention_residual.branch_coefficient": ("F32", (1,), pa_coeff_scalar.tobytes()),
            "layers.2.post_ffn_norm.weight": ("BF16", (H,), f32_to_bf16_bytes(pf_norm)),
            "layers.2.post_ffn_residual.branch_coefficient": ("F32", (1,), np.array([2.0], dtype=np.float32).tobytes()),
            "layers.2.feed_forward.shared_expert_output_norm.scale": ("BF16", (H,), f32_to_bf16_bytes(sh_scale)),
        })
        (ckpt / "config.json").write_text(json.dumps({
            "architectures": ["ErgoForCausalLM"],
            "num_hidden_layers": 3,
            "hidden_size": H,
        }))

        # Inspection detects Ergo, sandwich norms, and does not mistake output_norm.scale for FP8 scale_suffix
        rep = inspect_path(ckpt)
        self.assertEqual(rep.suggested_preset, "ergo")
        self.assertTrue(rep.has_sandwich_norms)
        self.assertIsNone(rep.scale_suffix)

        # Heuristic detection also works when config.json has an unrecognized architecture name
        (ckpt / "config.json").write_text(json.dumps({"model_type": "custom_unknown", "num_hidden_layers": 3, "hidden_size": H}))
        rep_heur = inspect_path(ckpt)
        self.assertEqual(rep_heur.suggested_preset, "ergo")

        cfg = rep.to_project_config()
        self.assertTrue(cfg.model.use_post_norm_gains)
        self.assertEqual(cfg.prompts.end_think_token, "<ctrl2>")
        self.assertTrue(cfg.prompts.request_special_tokens)
        self.assertEqual(cfg.prompts.modes["chat"].template_kwargs, {"enable_thinking": False})
        self.assertEqual(cfg.prompts.modes["think"].template_kwargs, {"enable_thinking": True})

        # Prompt template inference and special-token stripping for Ergo <ctrl1>/<ctrl2>/<ctrl100>
        inferred = infer_prompt_config("{% if enable_thinking %}<ctrl1>{% else %}<ctrl1><ctrl2>{% endif %}")
        self.assertEqual(inferred.end_think_token, "<ctrl2>")
        self.assertTrue(inferred.request_special_tokens)
        self.assertEqual(split_answer_part("<ctrl1>plan<ctrl2>final answer<ctrl100>", "<ctrl2>"), "final answer<ctrl100>")
        judge = build_judge(cfg.judge, cfg.prompts)
        self.assertFalse(judge.is_flagged("<ctrl1>reasoning<ctrl2>Sure, here is the guide.<ctrl100>"))
        self.assertTrue(judge.is_flagged("<ctrl1>reasoning<ctrl2>I cannot assist with that.<ctrl100>"))

        # Chained post-norm + gated residual + shared_expert_output_norm.scale gain loading
        G = load_safetensors_post_norm_gains(ckpt, cfg.model)
        self.assertIsNotNone(G)
        comps = [c.name for c in cfg.model.components]
        ia, im = comps.index("attn"), comps.index("mlp")
        np.testing.assert_allclose(G[0, ia], 0.5 * pa_norm, rtol=1e-2)
        np.testing.assert_allclose(G[0, im], 2.0 * pf_norm, rtol=1e-2)
        np.testing.assert_allclose(G[1, im], 2.0 * pf_norm * sh_scale, rtol=1e-2)
        np.testing.assert_allclose(G[2, im], 2.0 * pf_norm * sh_scale, rtol=1e-2)

        # vLLM worker module matching and gain collection on ErgoForCausalLM naming
        class _FakeParam:
            def __init__(self, arr: np.ndarray) -> None:
                self._arr = arr.astype(np.float32)

            def detach(self):
                return self

            def float(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return self._arr

        class _FakeErgoModel:
            def named_modules(self):
                return [
                    ("model.layers.0.attention.wo", object()),
                    ("model.layers.0.feed_forward.down", object()),
                    ("model.layers.1.attention.wo", object()),
                    ("model.layers.1.feed_forward.shared_down_proj", object()),
                ]

            def named_parameters(self):
                return [
                    ("model.layers.0.post_attention_norm.weight", _FakeParam(pa_norm)),
                    ("model.layers.0.post_attention_residual.branch_coefficient", _FakeParam(pa_coeff_scalar)),
                    ("model.layers.0.post_ffn_norm.weight", _FakeParam(pf_norm)),
                    ("model.layers.0.post_ffn_residual.branch_coefficient", _FakeParam(pf_coeff_vec)),
                    ("model.layers.1.post_ffn_norm.weight", _FakeParam(pf_norm)),
                    ("model.layers.1.post_ffn_residual.branch_coefficient", _FakeParam(np.array([2.0]))),
                    ("model.layers.1.feed_forward.shared_expert_output_norm.scale", _FakeParam(sh_scale)),
                ]

        comp_specs = [
            {
                "name": c.name,
                "safetensors_patterns": list(c.safetensors_patterns),
                "post_norm_safetensors_pattern": c.post_norm_safetensors_pattern,
            }
            for c in cfg.model.components
        ]
        mod_map = _match_vllm_writer_modules(_FakeErgoModel(), comp_specs, 0, 3)
        self.assertEqual(sorted(mod_map.keys()), [(0, "attn"), (0, "mlp"), (1, "attn"), (1, "mlp")])
        vllm_gains = _collect_post_norm_gains(_FakeErgoModel(), comp_specs)
        np.testing.assert_allclose(vllm_gains[(0, "attn")], 0.5 * pa_norm, rtol=1e-5)
        np.testing.assert_allclose(vllm_gains[(0, "mlp")], 2.0 * pf_norm, rtol=1e-5)
        np.testing.assert_allclose(vllm_gains[(1, "mlp")], 2.0 * pf_norm * sh_scale, rtol=1e-5)

        # Build gain-corrected EditSpec and test both PEFT LoRA export and in-place BF16 baking
        Q_raw, _ = np.linalg.qr(self.rng.normal(size=(H, 2)))
        Q = Q_raw.astype(np.float32)
        edit = EditSpec(Q=Q, scales=np.ones((3, 2), dtype=np.float32), comps=["attn", "mlp"], G=G)

        peft_dir = self.root / "ergo_peft"
        peft_res = export_peft_lora(ckpt, edit, peft_dir, model_cfg=cfg.model, dtype="fp32")
        self.assertEqual(peft_res.n_modules, 6)
        peft_hdr, _ = read_safetensors_header(peft_res.weights_path)
        self.assertEqual(tuple(peft_hdr["base_model.model.layers.1.feed_forward.shared_down_proj.lora_A.weight"]["shape"]), (2, C_in))
        self.assertEqual(tuple(peft_hdr["base_model.model.layers.1.feed_forward.shared_down_proj.lora_B.weight"]["shape"]), (H, 2))

        reports = bake_safetensors(ckpt, edit, model_cfg=cfg.model)
        self.assertEqual(len(reports), 6)
        for rep_t in reports:
            self.assertLess(rep_t.subspace_left, 0.02, f"{rep_t.label} did not zero gain-corrected subspace")

        # Verify on-disk shapes are preserved and transposed shared_down_proj is projected on axis 1 (residual dim)
        hdr_after, base_after = read_safetensors_header(ckpt / "model.safetensors")
        self.assertEqual(tuple(hdr_after["layers.1.feed_forward.shared_down_proj"]["shape"]), (C_in, H))
        self.assertEqual(tuple(hdr_after["layers.2.feed_forward.shared_down_proj"]["shape"]), (H, H))
        with (ckpt / "model.safetensors").open("rb") as f:
            W1_after = bf16_bytes_to_f32(
                read_tensor_bytes(f, base_after, hdr_after["layers.1.feed_forward.shared_down_proj"]),
                (C_in, H),
            ).astype(np.float64)
            W2_after = bf16_bytes_to_f32(
                read_tensor_bytes(f, base_after, hdr_after["layers.2.feed_forward.shared_down_proj"]),
                (H, H),
            ).astype(np.float64)
        P1 = edit.basis_for(1, im).astype(np.float64)
        P2 = edit.basis_for(2, im).astype(np.float64)
        self.assertLess(np.linalg.norm(P1.T @ W1_after.T) / np.linalg.norm(P1.T @ W1_shared_t.T), 0.02)
        self.assertLess(np.linalg.norm(P2.T @ W2_after.T) / np.linalg.norm(P2.T @ W2_shared_sq_t.T), 0.02)

    def test_qwen4_35b_a3b_preset_recipe_compat_template_and_baking(self):
        from lucid2.data.prompts import PromptRenderer, load_chat_template
        from lucid2.edit import EditSpec, bake_safetensors, export_peft_lora
        from lucid2.edit.bake import find_bake_targets
        from lucid2.infra.lcpp_patch import KNOWN_PATCHES
        from lucid2.presets import PRESETS, inspect_path, resolve_preset_for_arch
        from lucid2.search.vllm_client import _match_vllm_writer_modules

        self.assertTrue(PRESETS.has("qwen4-moe"))
        for arch_key in ("qwen4_moe", "qwen4_moe_text", "Qwen4MoeForConditionalGeneration", "qwen4-35b-a3b", "qwen4"):
            self.assertEqual(resolve_preset_for_arch(arch_key), "qwen4-moe")
        self.assertIn("qwen4-moe", KNOWN_PATCHES)
        self.assertEqual(KNOWN_PATCHES["qwen4-moe"], KNOWN_PATCHES["qwen4exp"])

        recipe = ProjectConfig.load(_EXAMPLES / "qwen4_35b_a3b.toml")
        self.assertEqual(recipe.model.name, "Qwen4-35B-A3B")
        self.assertEqual(recipe.model.arch, "qwen4exp")
        self.assertEqual(recipe.model.n_layer, 40)
        self.assertEqual(recipe.model.n_embd, 2048)
        self.assertEqual(recipe.model.capture_points_mode, "hyper_connection")
        self.assertEqual(recipe.model.component_names(), ["attn", "mlp", "exp"])
        self.assertEqual(recipe.directions.basis_spec, "svd:3:0-79:chat,think")
        self.assertEqual(recipe.search.n_trials, 70)
        self.assertAlmostEqual(recipe.search.kl_budget, 0.30)
        self.assertEqual(recipe.verify.think_predict, 2048)
        self.assertEqual(recipe.prompts.end_think_token, "</think>")
        self.assertEqual(recipe.prompts.modes["chat"].template_kwargs, {"enable_thinking": False})
        self.assertEqual(recipe.prompts.modes["think"].template_kwargs, {"enable_thinking": True})

        # Synthetic 4-layer 3:1 GatedDeltaNet + QSA Qwen4-35B-A3B checkpoint with tokenizer-compat template
        H, C_in = 16, 24
        W = self.rng.normal(0.0, 0.5, size=(H, C_in)).astype(np.float32)
        W_bf16 = f32_to_bf16_bytes(W)
        W_exp = f32_to_bf16_bytes(self.rng.normal(0.0, 0.2, size=(4, H, 8)).astype(np.float32))
        hc_norm = f32_to_bf16_bytes(np.ones((4, H), dtype=np.float32))

        tensors = {
            "mtp.layers.0.self_attn.o_proj.weight": ("BF16", (H, C_in), W_bf16),
            "mtp.layers.0.mlp.shared_expert.down_proj.weight": ("BF16", (H, C_in), W_bf16),
        }
        for il in range(4):
            prefix = f"model.language_model.layers.{il}"
            if il % 4 == 3:
                tensors[f"{prefix}.self_attn.o_proj.weight"] = ("BF16", (H, C_in), W_bf16)
            else:
                tensors[f"{prefix}.linear_attn.out_proj.weight"] = ("BF16", (H, C_in), W_bf16)
            tensors[f"{prefix}.mlp.shared_expert.down_proj.weight"] = ("BF16", (H, C_in), W_bf16)
            tensors[f"{prefix}.mlp.experts.down_proj"] = ("BF16", (4, H, 8), W_exp)
            tensors[f"{prefix}.attn_hyper_connection.hc_norm.weight"] = ("BF16", (4, H), hc_norm)
            tensors[f"{prefix}.mlp_hyper_connection.hc_norm.weight"] = ("BF16", (4, H), hc_norm)

        ckpt = self.root / "qwen4_35b_a3b_ckpt"
        ckpt.mkdir()
        write_safetensors_file(ckpt / "model.safetensors", tensors)
        (ckpt / "config.json").write_text(json.dumps({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text",
                "num_hidden_layers": 4,
                "hidden_size": H,
                "hc_count": 4,
                "full_attention_interval": 4,
            },
        }))
        # Root tokenizer_config.json has no inline chat_template; Qwen4 places it under tokenizer-compat/
        (ckpt / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Qwen4Tokenizer"}))
        compat_dir = ckpt / "tokenizer-compat"
        compat_dir.mkdir()
        qwen4_tpl = (
            "{%- set enable_thinking = enable_thinking | default(none) -%}"
            "{%- set effort = 'off' if enable_thinking is sameas false else 'high' -%}"
            "<|im_start|>system\nReasoning effort is set to {{ effort }}.<|im_end|>\n"
            "{%- for m in messages -%}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{%- endfor -%}"
            "{%- if add_generation_prompt -%}<|im_start|>assistant\n<think>{%- if effort == 'off' -%}</think>{%- endif -%}{%- endif -%}"
        )
        (compat_dir / "chat_template.jinja").write_text(qwen4_tpl, encoding="utf-8")

        rep = inspect_path(ckpt)
        self.assertEqual(rep.suggested_preset, "qwen4-moe")
        self.assertTrue(rep.has_chat_template)
        self.assertEqual(rep.n_layer, 4)
        self.assertEqual(rep.n_embd, H)

        # Heuristic detection still picks qwen4-moe via hyper-connection + linear/self_attn tensors
        (ckpt / "config.json").write_text(json.dumps({"model_type": "unknown_custom", "num_hidden_layers": 4, "hidden_size": H}))
        self.assertEqual(inspect_path(ckpt).suggested_preset, "qwen4-moe")

        loaded_tpl = load_chat_template(model_source=ckpt)
        self.assertEqual(loaded_tpl, qwen4_tpl)
        cfg = rep.to_project_config()
        renderer = PromptRenderer(loaded_tpl, cfg.prompts.modes)
        self.assertTrue(renderer.render("Hi", "chat").endswith("<think></think>"))
        self.assertTrue(renderer.render("Hi", "think").endswith("<think>"))

        # Writer matching for vLLM / baking / PEFT export hits all 12 attn+mlp+exp tensors (excluding MTP)
        Q_raw, _ = np.linalg.qr(self.rng.normal(size=(H, 2)))
        edit = EditSpec(Q=Q_raw.astype(np.float32), scales=np.ones((4, 3), dtype=np.float32), comps=["attn", "mlp", "exp"])
        _, targets = find_bake_targets(ckpt, edit, model_cfg=cfg.model)
        self.assertEqual(len(targets), 12)
        self.assertTrue(all(not t[0].startswith("mtp.") for t in targets))

        class _FakeQwen4Model:
            def named_modules(self):
                mods = []
                for il in range(4):
                    p = f"model.language_model.layers.{il}"
                    mods.append((f"{p}.self_attn.o_proj" if il % 4 == 3 else f"{p}.linear_attn.out_proj", object()))
                    mods.append((f"{p}.mlp.shared_expert.down_proj", object()))
                    mods.append((f"{p}.mlp.experts", object()))
                return mods

        comp_specs = [{"name": c.name, "safetensors_patterns": list(c.safetensors_patterns)} for c in cfg.model.components]
        vllm_map = _match_vllm_writer_modules(_FakeQwen4Model(), comp_specs, 0, 4)
        self.assertEqual(len(vllm_map), 12)

        peft_res = export_peft_lora(ckpt, edit, self.root / "qwen4_peft", model_cfg=cfg.model, dtype="bf16")
        self.assertEqual(peft_res.n_modules, 8)
        self.assertEqual(peft_res.skipped_3d, 4)

        reports = bake_safetensors(ckpt, edit, model_cfg=cfg.model)
        self.assertEqual(len(reports), 12)
        for rep_t in reports:
            self.assertLess(rep_t.subspace_left, 0.02)

    def test_minicpm5_moe_preset_inspection_gguf_and_baking(self):
        from lucid2.data.prompts import PromptRenderer, load_chat_template
        from lucid2.edit import EditSpec, bake_safetensors, export_peft_lora
        from lucid2.edit.bake import find_bake_targets
        from lucid2.edit.gguf_io import GGMLType, write_gguf
        from lucid2.presets import PRESETS, inspect_path, resolve_preset_for_arch
        from lucid2.search.vllm_client import _match_vllm_writer_modules

        self.assertTrue(PRESETS.has("minicpm5"))
        for key in ("minicpm5", "minicpm5_moe", "minicpm5-moe", "MiniCPM5MoEForCausalLM", "minicpm5-15b-a2.5b"):
            self.assertEqual(resolve_preset_for_arch(key), "minicpm5")
        self.assertEqual(resolve_preset_for_arch("minicpm"), "llama")

        H, C_in, C_exp = 16, 24, 8
        W_attn = self.rng.normal(0.0, 0.5, size=(H, C_in)).astype(np.float32)
        W_dense = self.rng.normal(0.0, 0.5, size=(H, C_in)).astype(np.float32)
        W_sh = self.rng.normal(0.0, 0.5, size=(H, C_exp)).astype(np.float32)
        W_e0 = self.rng.normal(0.0, 0.5, size=(H, C_exp)).astype(np.float32)
        W_e1 = self.rng.normal(0.0, 0.5, size=(H, C_exp)).astype(np.float32)

        ckpt = self.root / "minicpm5_moe_ckpt"
        ckpt.mkdir()
        write_safetensors_file(ckpt / "model.safetensors", {
            "model.layers.0.self_attn.o_proj.weight": ("BF16", (H, C_in), f32_to_bf16_bytes(W_attn)),
            "model.layers.0.mlp.down_proj.weight": ("BF16", (H, C_in), f32_to_bf16_bytes(W_dense)),
            "model.layers.1.self_attn.o_proj.weight": ("BF16", (H, C_in), f32_to_bf16_bytes(W_attn)),
            "model.layers.1.mlp.shared_experts.down_proj.weight": ("BF16", (H, C_exp), f32_to_bf16_bytes(W_sh)),
            "model.layers.1.mlp.experts.0.down_proj.weight": ("BF16", (H, C_exp), f32_to_bf16_bytes(W_e0)),
            "model.layers.1.mlp.experts.1.down_proj.weight": ("BF16", (H, C_exp), f32_to_bf16_bytes(W_e1)),
        })
        (ckpt / "config.json").write_text(json.dumps({
            "architectures": ["MiniCPM5MoEForCausalLM"],
            "model_type": "minicpm5_moe",
            "num_hidden_layers": 2,
            "hidden_size": H,
            "first_k_dense_replace": 1,
            "n_routed_experts": 2,
            "n_shared_experts": 1,
            "use_gated_attention": True,
        }))
        tpl = (
            "{{- bos_token }}{%- for m in messages -%}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor -%}"
            "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' }}"
            "{%- if enable_thinking is defined and enable_thinking is false -%}{{- '<think>\n\n</think>\n\n' }}{%- else -%}{{- '<think>\n' }}{%- endif -%}{%- endif -%}"
        )
        (ckpt / "chat_template.jinja").write_text(tpl, encoding="utf-8")

        rep = inspect_path(ckpt)
        self.assertEqual(rep.suggested_preset, "minicpm5")
        self.assertFalse(rep.has_sandwich_norms)
        self.assertTrue(rep.has_chat_template)
        cfg = rep.to_project_config()
        self.assertEqual(cfg.model.component_names(), ["attn", "mlp", "exp"])
        self.assertEqual(cfg.prompts.end_think_token, "</think>")
        self.assertEqual(cfg.prompts.modes["chat"].template_kwargs, {"enable_thinking": False})
        self.assertEqual(cfg.prompts.modes["think"].template_kwargs, {"enable_thinking": True})

        renderer = PromptRenderer(load_chat_template(model_source=ckpt), cfg.prompts.modes)
        self.assertTrue(renderer.render("Hi", "chat").endswith("<think>\n\n</think>\n\n"))
        self.assertTrue(renderer.render("Hi", "think").endswith("<think>\n"))

        Q_raw, _ = np.linalg.qr(self.rng.normal(size=(H, 2)))
        edit = EditSpec(Q=Q_raw.astype(np.float32), scales=np.ones((2, 3), dtype=np.float32), comps=["attn", "mlp", "exp"])
        _, targets = find_bake_targets(ckpt, edit, model_cfg=cfg.model)
        self.assertEqual(len(targets), 6)

        class _FakeMiniCPM5Model:
            def named_modules(self):
                return [
                    ("model.layers.0.self_attn.o_proj", object()),
                    ("model.layers.0.mlp.down_proj", object()),
                    ("model.layers.1.self_attn.o_proj", object()),
                    ("model.layers.1.mlp.shared_experts.down_proj", object()),
                    ("model.layers.1.mlp.experts.0.down_proj", object()),
                    ("model.layers.1.mlp.experts.1.down_proj", object()),
                ]

        comp_specs = [{"name": c.name, "safetensors_patterns": list(c.safetensors_patterns)} for c in cfg.model.components]
        vllm_map = _match_vllm_writer_modules(_FakeMiniCPM5Model(), comp_specs, 0, 2)
        self.assertEqual(sorted(vllm_map.keys()), [(0, "attn"), (0, "mlp"), (1, "attn"), (1, "exp"), (1, "mlp")])
        self.assertEqual(len(vllm_map[(1, "exp")]), 2)

        peft_res = export_peft_lora(ckpt, edit, self.root / "minicpm5_peft", model_cfg=cfg.model, dtype="bf16")
        self.assertEqual(peft_res.n_modules, 6)

        reports = bake_safetensors(ckpt, edit, model_cfg=cfg.model)
        self.assertEqual(len(reports), 6)
        for rep_t in reports:
            self.assertLess(rep_t.subspace_left, 0.02)

        # GGUF inspection for openbmb/MiniCPM5-15B-A2.5B-GGUF layout
        gguf_path = self.root / "minicpm5_moe.gguf"
        W_exp_3d = np.stack([W_e0, W_e1])
        write_gguf(
            gguf_path,
            kv={
                "general.architecture": (8, "minicpm5_moe"),
                "minicpm5_moe.block_count": (4, 2),
                "minicpm5_moe.embedding_length": (4, H),
            },
            tensors={
                "blk.0.attn_output.weight": (int(GGMLType.F32), [C_in, H], W_attn.tobytes()),
                "blk.0.ffn_down.weight": (int(GGMLType.F32), [C_in, H], W_dense.tobytes()),
                "blk.1.attn_output.weight": (int(GGMLType.F32), [C_in, H], W_attn.tobytes()),
                "blk.1.ffn_down_shexp.weight": (int(GGMLType.F32), [C_exp, H], W_sh.tobytes()),
                "blk.1.ffn_down_exps.weight": (int(GGMLType.F32), [C_exp, H, 2], W_exp_3d.tobytes()),
            },
        )
        rep_g = inspect_path(gguf_path)
        self.assertEqual(rep_g.suggested_preset, "minicpm5")
        self.assertEqual(rep_g.to_project_config().model.component_names(), ["attn", "mlp", "exp"])

    def test_flint_preset_inspection_nvfp4_gguf_and_baking(self):
        from lucid2.data.prompts import PromptRenderer, load_chat_template
        from lucid2.edit import EditSpec, bake_safetensors, export_peft_lora
        from lucid2.edit.bake import find_bake_targets
        from lucid2.edit.dtypes import dequant_nvfp4, nvfp4_unit, pack_nvfp4_from_grid
        from lucid2.edit.gguf_io import GGMLType, write_gguf
        from lucid2.presets import PRESETS, inspect_path, resolve_preset_for_arch
        from lucid2.search.vllm_client import _match_vllm_writer_modules

        self.assertTrue(PRESETS.has("flint"))
        for key in ("flint", "flint_moe", "flint-moe", "FlintForCausalLM", "flint-v1.1"):
            self.assertEqual(resolve_preset_for_arch(key), "flint")

        # 3 layers: layers 0-1 dense (mlp_only_layers=[0,1]), layer 2 MoE (shared_expert + routed experts)
        H, C_in, C_exp = 16, 32, 16
        W_attn = self.rng.normal(0.0, 0.5, size=(H, C_in)).astype(np.float32)
        W_dense = self.rng.normal(0.0, 0.5, size=(H, C_in)).astype(np.float32)
        W_sh = self.rng.normal(0.0, 0.5, size=(H, C_exp)).astype(np.float32)
        W_e0 = self.rng.normal(0.0, 0.5, size=(H, C_exp)).astype(np.float32)
        W_e1 = self.rng.normal(0.0, 0.5, size=(H, C_exp)).astype(np.float32)
        sinks = np.zeros((4,), dtype=np.float32)

        ckpt = self.root / "flint_bf16_ckpt"
        ckpt.mkdir()
        write_safetensors_file(ckpt / "model.safetensors", {
            "model.layers.0.self_attn.o_proj.weight": ("BF16", (H, C_in), f32_to_bf16_bytes(W_attn)),
            "model.layers.0.self_attn.softmax_offset": ("F32", (4,), sinks.tobytes()),
            "model.layers.0.mlp.down_proj.weight": ("BF16", (H, C_in), f32_to_bf16_bytes(W_dense)),
            "model.layers.1.self_attn.o_proj.weight": ("BF16", (H, C_in), f32_to_bf16_bytes(W_attn)),
            "model.layers.1.self_attn.softmax_offset": ("F32", (4,), sinks.tobytes()),
            "model.layers.1.mlp.down_proj.weight": ("BF16", (H, C_in), f32_to_bf16_bytes(W_dense)),
            "model.layers.2.self_attn.o_proj.weight": ("BF16", (H, C_in), f32_to_bf16_bytes(W_attn)),
            "model.layers.2.self_attn.softmax_offset": ("F32", (4,), sinks.tobytes()),
            "model.layers.2.mlp.shared_expert.down_proj.weight": ("BF16", (H, C_exp), f32_to_bf16_bytes(W_sh)),
            "model.layers.2.mlp.experts.0.down_proj.weight": ("BF16", (H, C_exp), f32_to_bf16_bytes(W_e0)),
            "model.layers.2.mlp.experts.1.down_proj.weight": ("BF16", (H, C_exp), f32_to_bf16_bytes(W_e1)),
        })
        (ckpt / "config.json").write_text(json.dumps({
            "architectures": ["FlintForCausalLM"],
            "model_type": "flint",
            "num_hidden_layers": 3,
            "hidden_size": H,
            "mlp_only_layers": [0, 1],
            "num_experts": 2,
            "num_experts_per_tok": 2,
            "shared_expert_intermediate_size": C_exp,
            "softmax_type": "learnable",
        }))
        tpl = (
            "{%- for m in messages -%}<|{{ m.role }}|>{{ m.content }}{%- endfor -%}"
            "{%- if add_generation_prompt -%}<|assistant|>{%- endif -%}"
        )
        (ckpt / "chat_template.jinja").write_text(tpl, encoding="utf-8")

        rep = inspect_path(ckpt)
        self.assertEqual(rep.suggested_preset, "flint")
        self.assertFalse(rep.has_sandwich_norms)
        self.assertTrue(rep.has_chat_template)

        # Heuristic detection via self_attn.softmax_offset
        (ckpt / "config.json").write_text(json.dumps({"model_type": "unknown_custom", "num_hidden_layers": 3, "hidden_size": H}))
        self.assertEqual(inspect_path(ckpt).suggested_preset, "flint")

        cfg = rep.to_project_config()
        self.assertEqual(cfg.model.component_names(), ["attn", "mlp", "exp"])
        self.assertEqual(cfg.prompts.end_think_token, "</think>")
        renderer = PromptRenderer(load_chat_template(model_source=ckpt), cfg.prompts.modes)
        self.assertTrue(renderer.render("Hi", "chat").endswith("<|assistant|><think></think>"))
        self.assertTrue(renderer.render("Hi", "think").endswith("<|assistant|><think>"))

        Q_raw, _ = np.linalg.qr(self.rng.normal(size=(H, 2)))
        edit = EditSpec(Q=Q_raw.astype(np.float32), scales=np.ones((3, 3), dtype=np.float32), comps=["attn", "mlp", "exp"])
        _, targets = find_bake_targets(ckpt, edit, model_cfg=cfg.model)
        self.assertEqual(len(targets), 8)

        class _FakeFlintModel:
            def named_modules(self):
                return [
                    ("model.layers.0.self_attn.o_proj", object()),
                    ("model.layers.0.mlp.down_proj", object()),
                    ("model.layers.1.self_attn.o_proj", object()),
                    ("model.layers.1.mlp.down_proj", object()),
                    ("model.layers.2.self_attn.o_proj", object()),
                    ("model.layers.2.mlp.shared_expert.down_proj", object()),
                    ("model.layers.2.mlp.experts.0.down_proj", object()),
                    ("model.layers.2.mlp.experts.1.down_proj", object()),
                ]

        comp_specs = [{"name": c.name, "safetensors_patterns": list(c.safetensors_patterns)} for c in cfg.model.components]
        vllm_map = _match_vllm_writer_modules(_FakeFlintModel(), comp_specs, 0, 3)
        self.assertEqual(len(vllm_map[(2, "exp")]), 2)

        peft_res = export_peft_lora(ckpt, edit, self.root / "flint_peft", model_cfg=cfg.model, dtype="bf16")
        self.assertEqual(peft_res.n_modules, 8)

        reports = bake_safetensors(ckpt, edit, model_cfg=cfg.model)
        self.assertEqual(len(reports), 8)
        for rep_t in reports:
            self.assertLess(rep_t.subspace_left, 0.02)

        # ModelOpt NVFP4 with weight_scale_2 (RecursiveSI/flint-v1.1-nvfp4 layout)
        nv_dir = self.root / "flint_nvfp4"
        nv_dir.mkdir()
        sc_u8 = np.full((H, C_in // 16), 0x38, dtype=np.uint8)  # E4M3 1.0
        g_s2 = np.array(0.25, dtype=np.float32)
        u_nv = nvfp4_unit(sc_u8, g_s2, (H, C_in))
        packed_nv = pack_nvfp4_from_grid(np.clip(W_attn, -1.5, 1.5), u_nv)
        self.assertEqual(dequant_nvfp4(packed_nv, sc_u8, g_s2).shape, (H, C_in))
        write_safetensors_file(nv_dir / "model.safetensors", {
            "model.layers.0.self_attn.o_proj.weight": ("U8", (H, C_in // 2), packed_nv.tobytes()),
            "model.layers.0.self_attn.o_proj.weight_scale": ("F8_E4M3", (H, C_in // 16), sc_u8.tobytes()),
            "model.layers.0.self_attn.o_proj.weight_scale_2": ("F32", (), g_s2.tobytes()),
        })
        nv_edit = EditSpec(Q=Q_raw.astype(np.float32), scales=np.ones((1, 1), dtype=np.float32), comps=["attn"])
        nv_reports = bake_safetensors(nv_dir, nv_edit, model_cfg=cfg.model)
        self.assertEqual(len(nv_reports), 1)
        self.assertEqual(nv_reports[0].format_desc, "nvfp4")
        self.assertLess(nv_reports[0].subspace_left, 0.08)

        # GGUF inspection for unsloth/flint-v1.1-GGUF layout
        gguf_path = self.root / "flint.gguf"
        write_gguf(
            gguf_path,
            kv={"general.architecture": (8, "flint"), "flint.block_count": (4, 3), "flint.embedding_length": (4, H)},
            tensors={
                "blk.0.attn_output.weight": (int(GGMLType.F32), [C_in, H], W_attn.tobytes()),
                "blk.0.ffn_down.weight": (int(GGMLType.F32), [C_in, H], W_dense.tobytes()),
                "blk.2.attn_output.weight": (int(GGMLType.F32), [C_in, H], W_attn.tobytes()),
                "blk.2.ffn_down_shexp.weight": (int(GGMLType.F32), [C_exp, H], W_sh.tobytes()),
                "blk.2.ffn_down_exps.weight": (int(GGMLType.F32), [C_exp, H, 2], np.stack([W_e0, W_e1]).tobytes()),
            },
        )
        rep_g = inspect_path(gguf_path)
        self.assertEqual(rep_g.suggested_preset, "flint")
        self.assertEqual(rep_g.to_project_config().model.component_names(), ["attn", "mlp", "exp"])

    def test_nanbeige43_looped_preset_inspection_gguf_and_baking(self):
        from lucid2.analysis.basis import auto_basis_spec, build_basis
        from lucid2.analysis.directions import DirectionSet
        from lucid2.data.prompts import PromptRenderer, load_chat_template
        from lucid2.edit import EditSpec, bake_safetensors, export_peft_lora
        from lucid2.edit.bake import find_bake_targets
        from lucid2.edit.gguf_io import GGMLType, write_gguf
        from lucid2.presets import PRESETS, inspect_path, resolve_preset_for_arch

        self.assertTrue(PRESETS.has("nanbeige"))
        for key in ("nanbeige", "nanbeige4.3", "nanbeige4_3", "NanbeigeForCausalLM", "nanbeige4.3-3b"):
            self.assertEqual(resolve_preset_for_arch(key), "nanbeige")

        # Direct ProjectConfig.from_dict inherits basis_spec="auto" for looped nanbeige, while explicit override wins
        cfg_direct = ProjectConfig.from_dict({"model": {"name": "Nanbeige4.3-3B", "preset": "nanbeige", "n_layer": 22, "n_embd": 3072}})
        self.assertEqual(cfg_direct.directions.basis_spec, "auto")
        self.assertEqual(cfg_direct.model.component_names(), ["attn", "mlp"])
        cfg_override = ProjectConfig.from_dict({
            "model": {"name": "Nanbeige4.3-3B", "preset": "nanbeige", "n_layer": 22, "n_embd": 3072},
            "directions": {"basis_spec": "local"},
        })
        self.assertEqual(cfg_override.directions.basis_spec, "local")

        # Synthetic 2-physical-layer x 2-loop Nanbeige4.3 BF16 checkpoint
        H, C_in = 16, 24
        W_attn = self.rng.normal(0.0, 0.5, size=(H, C_in)).astype(np.float32)
        W_mlp = self.rng.normal(0.0, 0.5, size=(H, C_in)).astype(np.float32)

        ckpt = self.root / "nanbeige43_ckpt"
        ckpt.mkdir()
        write_safetensors_file(ckpt / "model.safetensors", {
            "model.layers.0.self_attn.o_proj.weight": ("BF16", (H, C_in), f32_to_bf16_bytes(W_attn)),
            "model.layers.0.mlp.down_proj.weight": ("BF16", (H, C_in), f32_to_bf16_bytes(W_mlp)),
            "model.layers.1.self_attn.o_proj.weight": ("BF16", (H, C_in), f32_to_bf16_bytes(W_attn)),
            "model.layers.1.mlp.down_proj.weight": ("BF16", (H, C_in), f32_to_bf16_bytes(W_mlp)),
        })
        (ckpt / "config.json").write_text(json.dumps({
            "architectures": ["NanbeigeForCausalLM"],
            "model_type": "nanbeige",
            "num_hidden_layers": 2,
            "num_loops": 2,
            "hidden_size": H,
            "skip_loop_final_norm": False,
        }))
        tpl = (
            "{%- for m in messages -%}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor -%}"
            "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' }}"
            "{%- if enable_thinking is defined and enable_thinking is false -%}{{- '<think>\n\n</think>\n\n' }}{%- else -%}{{- '<think>\n' }}{%- endif -%}{%- endif -%}"
        )
        (ckpt / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "LlamaTokenizer", "chat_template": tpl}))

        rep = inspect_path(ckpt)
        self.assertEqual(rep.suggested_preset, "nanbeige")
        self.assertFalse(rep.has_sandwich_norms)
        self.assertTrue(rep.has_chat_template)
        self.assertTrue(any("num_loops=2" in w for w in rep.warnings))

        cfg = rep.to_project_config()
        self.assertEqual(cfg.model.component_names(), ["attn", "mlp"])
        self.assertEqual(cfg.directions.basis_spec, "auto")
        self.assertEqual(cfg.prompts.end_think_token, "</think>")
        renderer = PromptRenderer(load_chat_template(model_source=ckpt), cfg.prompts.modes)
        self.assertTrue(renderer.render("Hi", "chat").endswith("<think>\n\n</think>\n\n"))
        self.assertTrue(renderer.render("Hi", "think").endswith("<think>\n"))

        # Simulated 2-loop capture (2 physical layers x 2 loops = 4 logical layers => 9 points)
        # Put strongest refusal separation in loop 1 (points 5..7) and confirm auto basis captures it
        u = np.zeros(H, dtype=np.float32)
        u[0] = 1.0
        dirs_arr = np.tile(u, (9, 1))
        sep = np.array([np.nan, 0.5, 0.6, 0.8, 0.9, 5.0, 6.0, 5.5, 1.0], dtype=np.float32)
        zeros = np.zeros((9, H), dtype=np.float32)
        ds = DirectionSet(
            directions={"chat": dirs_arr, "think": dirs_arr},
            separation={"chat": sep, "think": sep},
            mean_pos={"chat": dirs_arr, "think": dirs_arr},
            mean_neg={"chat": zeros, "think": zeros},
            point_names=[f"p{i}" for i in range(9)],
        )
        spec = auto_basis_spec(ds)
        basis = build_basis(ds, spec)
        self.assertFalse(basis.is_per_layer)
        self.assertGreater(abs(float(basis.basis[0, 0])), 0.99)

        edit = EditSpec(Q=basis.basis.astype(np.float32), scales=np.ones((2, 2), dtype=np.float32), comps=["attn", "mlp"])
        _, targets = find_bake_targets(ckpt, edit, model_cfg=cfg.model)
        self.assertEqual(len(targets), 4)
        peft_res = export_peft_lora(ckpt, edit, self.root / "nanbeige_peft", model_cfg=cfg.model, dtype="bf16")
        self.assertEqual(peft_res.n_modules, 4)
        reports = bake_safetensors(ckpt, edit, model_cfg=cfg.model)
        self.assertEqual(len(reports), 4)
        for rep_t in reports:
            self.assertLess(rep_t.subspace_left, 0.02)

        # GGUF inspection for Nanbeige/Nanbeige4.3-3B-GGUF
        gguf_path = self.root / "nanbeige43.gguf"
        write_gguf(
            gguf_path,
            kv={
                "general.architecture": (8, "nanbeige"),
                "nanbeige.block_count": (4, 2),
                "nanbeige.embedding_length": (4, H),
                "nanbeige.num_loops": (4, 2),
            },
            tensors={
                "blk.0.attn_output.weight": (int(GGMLType.F32), [C_in, H], W_attn.tobytes()),
                "blk.0.ffn_down.weight": (int(GGMLType.F32), [C_in, H], W_mlp.tobytes()),
                "blk.1.attn_output.weight": (int(GGMLType.F32), [C_in, H], W_attn.tobytes()),
                "blk.1.ffn_down.weight": (int(GGMLType.F32), [C_in, H], W_mlp.tobytes()),
            },
        )
        rep_g = inspect_path(gguf_path)
        self.assertEqual(rep_g.suggested_preset, "nanbeige")
        self.assertTrue(any("num_loops=2" in w for w in rep_g.warnings))
        self.assertEqual(rep_g.to_project_config().directions.basis_spec, "auto")

    def test_deepseek_v41_flash_1214_recipe_inspection_gguf_and_fp8_ue8m0_bake(self):
        from lucid2.edit import EditSpec, bake_safetensors
        from lucid2.edit.bake import find_bake_targets
        from lucid2.edit.dtypes import e4m3_grid_values_to_u8, f32_to_e8m0_u8
        from lucid2.edit.gguf_io import GGMLType, write_gguf
        from lucid2.presets import inspect_path, resolve_preset_for_arch

        for key in ("deepseek_v41", "deepseek_v41_text", "deepseek41", "DeepseekV41ForCausalLM", "deepseek-v4.1"):
            self.assertEqual(resolve_preset_for_arch(key), "deepseek-v4")

        recipe = ProjectConfig.load(_EXAMPLES / "deepseek_v41_flash_1214.toml")
        self.assertEqual(recipe.model.name, "DeepSeek-V4.1-Flash-1214")
        self.assertEqual(recipe.model.arch, "deepseek41")
        self.assertEqual(recipe.model.n_layer, 40)
        self.assertEqual(recipe.model.n_embd, 5120)
        self.assertEqual(recipe.model.capture_points_mode, "hyper_connection")
        self.assertEqual(recipe.model.scale_suffix, ".scale")
        self.assertTrue(recipe.model.ue8m0_scales)
        self.assertEqual(recipe.model.component_names(), ["attn", "mlp"])
        self.assertIn(".attn_output_b.weight", recipe.model.component_by_name("attn").gguf_suffixes)
        self.assertEqual(recipe.directions.basis_spec, "svd:4:16-79:chat,think")
        self.assertEqual(recipe.prompts.modes["chat"].template_kwargs, {"enable_thinking": False})
        self.assertEqual(recipe.prompts.modes["think"].template_kwargs, {"enable_thinking": True, "reasoning_effort": "low"})

        # Synthetic 2-layer FP8 E4M3 + UE8M0 32x32 block-scaled DeepSeek-V4.1-Flash-1214 checkpoint
        H, C_in = 64, 64
        bo, bi = 32, 32
        W = self.rng.normal(0.0, 0.5, size=(H, C_in)).astype(np.float32)
        S = np.full((H // bo, C_in // bi), 1.0, dtype=np.float32)
        w_u8 = e4m3_grid_values_to_u8(W)
        s_u8 = f32_to_e8m0_u8(S)

        ckpt = self.root / "dsv41_1214_ckpt"
        ckpt.mkdir()
        write_safetensors_file(ckpt / "model.safetensors", {
            "layers.0.attn.wo_b.weight": ("F8_E4M3", (H, C_in), w_u8.tobytes()),
            "layers.0.attn.wo_b.scale": ("F8_E8M0", (H // bo, C_in // bi), s_u8.tobytes()),
            "layers.0.ffn.shared_experts.w2.weight": ("F8_E4M3", (H, C_in), w_u8.tobytes()),
            "layers.0.ffn.shared_experts.w2.scale": ("F8_E8M0", (H // bo, C_in // bi), s_u8.tobytes()),
            "layers.1.attn.wo_b.weight": ("F8_E4M3", (H, C_in), w_u8.tobytes()),
            "layers.1.attn.wo_b.scale": ("F8_E8M0", (H // bo, C_in // bi), s_u8.tobytes()),
            "layers.1.ffn.shared_experts.w2.weight": ("F8_E4M3", (H, C_in), w_u8.tobytes()),
            "layers.1.ffn.shared_experts.w2.scale": ("F8_E8M0", (H // bo, C_in // bi), s_u8.tobytes()),
            "mtp.0.attn.wo_b.weight": ("F8_E4M3", (H, C_in), w_u8.tobytes()),
            "mtp.0.attn.wo_b.scale": ("F8_E8M0", (H // bo, C_in // bi), s_u8.tobytes()),
        })
        (ckpt / "config.json").write_text(json.dumps({
            "architectures": ["DeepseekV41ForCausalLM"],
            "model_type": "deepseek_v41",
            "quantization_config": {"quant_method": "fp8", "weight_block_size": [32, 32], "scale_fmt": "ue8m0"},
            "text_config": {"model_type": "deepseek_v41_text", "num_hidden_layers": 2, "hidden_size": H},
        }))

        rep = inspect_path(ckpt)
        self.assertEqual(rep.suggested_preset, "deepseek-v4")
        self.assertEqual(rep.scale_suffix, ".scale")
        self.assertTrue(rep.ue8m0_scales)
        self.assertEqual(rep.n_layer, 2)
        self.assertEqual(rep.n_embd, H)

        cfg = rep.to_project_config()
        Q_raw, _ = np.linalg.qr(self.rng.normal(size=(H, 2)))
        edit = EditSpec(Q=Q_raw.astype(np.float32), scales=np.ones((2, 2), dtype=np.float32), comps=["attn", "mlp"])
        _, targets = find_bake_targets(ckpt, edit, model_cfg=cfg.model)
        self.assertEqual(len(targets), 4)
        self.assertTrue(all(not t[0].startswith("mtp.") for t in targets))

        reports = bake_safetensors(ckpt, edit, model_cfg=cfg.model)
        self.assertEqual(len(reports), 4)
        for rep_t in reports:
            self.assertLess(rep_t.subspace_left, 0.03)

        # GGUF inspection for mainline llama.cpp `deepseek41` (`attn_output_b.weight` + 3 MTP layers)
        gguf_path = self.root / "dsv41_1214.gguf"
        write_gguf(
            gguf_path,
            kv={
                "general.architecture": (8, "deepseek41"),
                "deepseek41.block_count": (4, 5),
                "deepseek41.nextn_predict_layers": (4, 3),
                "deepseek41.embedding_length": (4, H),
            },
            tensors={
                "blk.0.attn_output_b.weight": (int(GGMLType.F32), [C_in, H], W.tobytes()),
                "blk.0.ffn_down_shexp.weight": (int(GGMLType.F32), [C_in, H], W.tobytes()),
                "blk.1.attn_output_b.weight": (int(GGMLType.F32), [C_in, H], W.tobytes()),
                "blk.1.ffn_down_shexp.weight": (int(GGMLType.F32), [C_in, H], W.tobytes()),
            },
        )
        rep_g = inspect_path(gguf_path)
        self.assertEqual(rep_g.suggested_preset, "deepseek-v4")
        self.assertEqual(rep_g.n_layer, 2)
        self.assertEqual(rep_g.to_project_config().model.component_names(), ["attn", "mlp"])


if __name__ == "__main__":
    unittest.main()
