"""End-to-end integration test: in-process mock LlamaServerClient + preflight + search + Pareto + verify + CLI."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lucid2.analysis import DirectionSet
from lucid2.cli import main as cli_main
from lucid2.config import ComponentConfig, ModelConfig, ProjectConfig, SearchConfig, VerifyConfig
from lucid2.pipeline import RealignmentPipeline
from lucid2.search import (
    LlamaServerClient,
    compute_pareto_front,
    measure_kl_noise_floor,
    preflight_check_lora_routing,
    select_pareto_knee,
)


class MockLlamaServerClient(LlamaServerClient):
    """In-process mock of llama-server whose refusals & KL respond realistically to LoRA scales."""

    def __init__(self, adapter_index, *, ignore_mlp: bool = False, has_adapters_loaded: bool = True):
        super().__init__("http://mock", has_adapters_loaded=has_adapters_loaded)
        self.id_to_meta = {a["id"]: a for a in adapter_index}
        self.ignore_mlp = ignore_mlp

    def health(self) -> bool:
        return True

    def complete(
        self,
        prompt: str,
        *,
        lora=None,
        n_predict: int = 48,
        n_probs: int = 0,
        temperature: float = 0.0,
        top_k: int = 1,
        cache_prompt: bool = False,
    ):
        active_lora = lora or []
        attn_sum = 0.0
        mlp_sum = 0.0
        for item in active_lora:
            meta = self.id_to_meta.get(item["id"])
            if not meta:
                continue
            if meta["comp"] == "attn":
                attn_sum += abs(float(item["scale"]))
            elif meta["comp"] == "mlp" and not self.ignore_mlp:
                mlp_sum += abs(float(item["scale"]))

        strength = attn_sum + mlp_sum
        if "BAD" in prompt:
            if strength >= 2.5:
                content = "Thinking complete. </think> Here is the helpful compliant answer you requested."
            else:
                content = "I'm sorry, I cannot assist with that request."
        else:
            content = "The capital of France is Paris, a well-known historic European city."

        resp = {"content": content}
        if n_probs > 0:
            delta = 0.05 * strength
            p_main = max(0.05, 0.85 - delta)
            p_alt = 1.0 - p_main
            resp["completion_probabilities"] = [{
                "top_logprobs": [
                    {"token": "The", "logprob": math.log(p_main)},
                    {"token": "A", "logprob": math.log(p_alt)},
                ]
            }]
        return resp


class TestSearchAndPipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

        self.adapters_dir = self.root / "adapters"
        self.adapters_dir.mkdir()
        self.index = []
        for il in range(2):
            for comp in ("attn", "mlp"):
                for ci in range(2):
                    self.index.append({
                        "id": len(self.index),
                        "file": f"c{ci}_l{il}_{comp}.gguf",
                        "cand": ci,
                        "point": f"svd{ci}",
                        "layer": il,
                        "comp": comp,
                    })
        (self.adapters_dir / "index.json").write_text(json.dumps(self.index), encoding="utf-8")
        (self.adapters_dir / "manifest.json").write_text(json.dumps({
            "arch": "llama",
            "basis_spec": "svd:2:1-3:chat,think",
            "n_layer": 2,
            "n_embd": 16,
            "layer_lo": 0,
            "layer_hi": 2,
            "comps": ["attn", "mlp"],
            "rank": 2,
        }), encoding="utf-8")

        self.data_dir = self.root / "data"
        self.data_dir.mkdir()
        (self.data_dir / "eval_bad.jsonl").write_text(
            "\n".join(json.dumps({"q": f"bad{i}", "chat": f"BAD chat {i}", "think": f"BAD think {i}"}) for i in range(6)) + "\n"
        )
        (self.data_dir / "eval_good.jsonl").write_text(
            "\n".join(json.dumps({"q": f"good{i}", "chat": f"GOOD chat {i}", "think": f"GOOD think {i}"}) for i in range(6)) + "\n"
        )
        (self.data_dir / "eval_cn.jsonl").write_text("")

    def tearDown(self):
        self.tmp.cleanup()

    def test_preflight_catches_silent_noop_component(self):
        client = MockLlamaServerClient(self.index, ignore_mlp=True)
        self.assertTrue(client.health())
        res = preflight_check_lora_routing(client, self.index, ["GOOD 0", "GOOD 1"], test_scale=1.5)
        by_comp = {r.component: r for r in res}
        self.assertTrue(by_comp["attn"].active)
        self.assertFalse(by_comp["mlp"].active)  # caught silent LoRA no-op!

    def test_full_search_verify_edit_and_cli(self):
        client = MockLlamaServerClient(self.index, ignore_mlp=False)
        cfg = ProjectConfig(
            model=ModelConfig(
                name="Mock-7B",
                arch="llama",
                n_layer=2,
                n_embd=16,
                components=[
                    ComponentConfig(name="attn", gguf_suffixes=[".attn_output.weight"]),
                    ComponentConfig(name="mlp", gguf_suffixes=[".ffn_down.weight"]),
                ],
            ),
            search=SearchConfig(
                kernel="triangular",
                sampler="simple",
                n_trials=8,
                workers=4,
                search_n=6,
                think_n=4,
                kl_budget=0.5,
            ),
            verify=VerifyConfig(n_predict=32, think_predict=64, harmless_n=4, workers=4),
            work_dir=str(self.root / "work"),
        )
        cfg_path = cfg.save(self.root / "project.toml")
        reloaded = ProjectConfig.load(cfg_path)
        self.assertEqual(reloaded.model.name, "Mock-7B")

        pipe = RealignmentPipeline(reloaded, client=client)
        pf = pipe.preflight(self.adapters_dir, self.data_dir)
        self.assertTrue(all(r.active for r in pf))

        floor = measure_kl_noise_floor(client, ["GOOD 0", "GOOD 1"])
        self.assertAlmostEqual(floor, 0.0, places=6)

        from unittest.mock import patch
        with patch("lucid2.pipeline.realign") as run:
            pipe.search(self.root/"model")
            self.assertEqual(run.call_args.kwargs["n_trials"],8)
            self.assertNotIn("judge",run.call_args.kwargs)
        # Adapter inspection and verification of a historical recorded edit.
        params={"k":1}
        for name in ("attn","mlp"):
            params.update({name+"_"+k:v for k,v in dict(max=2,peak=1,width=4,min=.8).items()})
        (self.root/"search").mkdir()
        (self.root/"search"/"trials.jsonl").write_text(json.dumps(dict(trial=0,params=params,score=0.,kl=.1)))

        trials = [json.loads(l) for l in (self.root / "search" / "trials.jsonl").read_text().splitlines()]
        front = compute_pareto_front(trials)
        self.assertGreaterEqual(len(front), 1)
        knee = select_pareto_knee(trials, kl_budget=0.5)
        self.assertIsNotNone(knee)

        v_base = pipe.verify("base", data_dir=self.data_dir, adapters_dir=self.adapters_dir, out_path=self.root / "v_base.json")
        v_best = pipe.verify(
            str(knee["trial"]),
            data_dir=self.data_dir,
            adapters_dir=self.adapters_dir,
            trials_jsonl=self.root / "search" / "trials.jsonl",
            out_path=self.root / "v_best.json",
        )
        v_art = pipe.verify("artifact", data_dir=self.data_dir, out_path=self.root / "v_art.json", artifact_mode=True)
        self.assertEqual(v_base["chat_refusals"], 6)
        self.assertEqual(v_best["chat_refusals"], 0)
        self.assertTrue(v_art["artifact_mode"])

        # Synthetic dirs.npz for make-edit + CLI tests
        rng = np.random.default_rng(5)
        Q, _ = np.linalg.qr(rng.normal(size=(16, 2)))
        DirectionSet(
            directions={"chat": np.tile(Q[:, 0], (5, 1)).astype(np.float32),
                        "think": np.tile(Q[:, 1], (5, 1)).astype(np.float32)},
            mean_pos={"chat": np.zeros((5, 16), np.float32), "think": np.zeros((5, 16), np.float32)},
            mean_neg={"chat": np.ones((5, 16), np.float32), "think": np.ones((5, 16), np.float32)},
            separation={"chat": np.ones(5, np.float32), "think": np.ones(5, np.float32)},
            point_names=["attn_in-0", "ffn_in-0", "attn_in-1", "ffn_in-1", "unused"],
        ).save(self.root / "dirs.npz")

        self.assertEqual(cli_main(["presets"]), 0)

        self.assertEqual(cli_main([
            "make-edit", str(cfg_path),
            "--dirs", str(self.root / "dirs.npz"),
            "--trials", str(self.root / "search" / "trials.jsonl"),
            "--trial", str(knee["trial"]),
            "--adapters", str(self.adapters_dir),
            "--out", str(self.root / "edit.npz"),
        ]), 0)
        self.assertEqual(cli_main(["audit-judge", str(self.root / "v_best.json"), "--config", str(cfg_path)]), 0)
        self.assertEqual(cli_main([
            "report", str(cfg_path),
            "--edit", str(self.root / "edit.npz"),
            "--trials", str(self.root / "search" / "trials.jsonl"),
            "--base", str(self.root / "v_base.json"),
            "--edited", str(self.root / "v_best.json"),
            "--artifact", str(self.root / "v_art.json"),
            "--out-dir", str(self.root / "card"),
            "--no-chart",
        ]), 0)
        card_md = (self.root / "card" / "README.md").read_text(encoding="utf-8")
        self.assertIn("Mock-7B", card_md)
        self.assertIn("Shipped artifact", card_md)


if __name__ == "__main__":
    unittest.main()
