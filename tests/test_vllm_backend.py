"""Tests for the vLLM sampling backend, worker hooks, auto-detection, fallback, and HF Jobs wiring."""

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from lucid2 import (
    DirectionSet,
    HFJobSpec,
    Lucid2VLLMWorkerExtension,
    VLLMInferenceClient,
    detect_backend,
)
from lucid2.eval.metrics import extract_first_token_dist
from lucid2.infra.hf_jobs import build_hf_job_command
from lucid2.presets import PRESETS
from lucid2.search.vllm_client import _match_vllm_writer_modules


class _FakeTokenizer:
    def __init__(self):
        self.encode_calls = []

    def encode(self, text, add_special_tokens=True):
        self.encode_calls.append((text, add_special_tokens))
        return [10 + (ord(c) % 50) for c in text[:8]] or [1]

    def decode(self, ids):
        return f"tok_{ids[0]}"


class _FakeVLLMEngine:
    def __init__(self, slots_per_worker=None):
        self.slots_per_worker = slots_per_worker or [[(0, "attn"), (0, "mlp")], [(1, "attn"), (1, "mlp")]]
        self.rpc_calls = []
        self.reset_cache_calls = 0
        self.generate_calls = []
        self._tok = _FakeTokenizer()

    def get_tokenizer(self):
        return self._tok

    def collective_rpc(self, method, args=()):
        self.rpc_calls.append((method, args))
        if method == "lucid2_attach_basis":
            return self.slots_per_worker
        if method == "lucid2_set_scales":
            return [True] * len(self.slots_per_worker)
        if method == "lucid2_detach_hooks":
            return [len(s) for s in self.slots_per_worker]
        raise AssertionError(f"Unexpected RPC {method}")

    def reset_prefix_cache(self):
        self.reset_cache_calls += 1
        return True

    def generate(self, prompts, sampling_params, use_tqdm=False):
        self.generate_calls.append((prompts, sampling_params))
        outs = []
        for i, _ in enumerate(prompts):
            lps = None
            if getattr(sampling_params, "logprobs", None):
                lps = [{
                    101: SimpleNamespace(logprob=math.log(0.25), decoded_token="The"),
                    102: SimpleNamespace(logprob=math.log(0.75), decoded_token="Here"),
                }]
            outs.append(SimpleNamespace(outputs=[SimpleNamespace(text=f"reply_{i}", logprobs=lps)]))
        return outs


class _FakeModule:
    def __init__(self, submods=None):
        self._submods = submods or {}

    def named_modules(self):
        yield "", self
        for k, v in self._submods.items():
            yield k, v


class TestVLLMBackend(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.rng = np.random.default_rng(123)

    def tearDown(self):
        self.tmp.cleanup()

    def test_detect_backend_prefers_vllm_on_cuda_and_preserves_gguf(self):
        gg = self.root / "model.gguf"
        gg.write_bytes(b"")
        st_dir = self.root / "st"
        st_dir.mkdir()

        with patch("lucid2.auto.is_vllm_available", return_value=True):
            self.assertEqual(detect_backend(gg), "llama_cpp")
            self.assertEqual(detect_backend(st_dir, gguf_path=gg), "llama_cpp")
            self.assertEqual(detect_backend(st_dir), "vllm")
            self.assertEqual(detect_backend("Qwen/Qwen3-8B"), "vllm")
            self.assertEqual(detect_backend("Qwen/Qwen3-8B", load_in_4bit=True), "hf_torch")
            self.assertEqual(detect_backend("Qwen/Qwen3-8B", requested="hf_torch"), "hf_torch")
            self.assertEqual(detect_backend("Qwen/Qwen3-8B", requested="torch"), "hf_torch")
            self.assertEqual(detect_backend("Qwen/Qwen3-8B", requested="cpp"), "llama_cpp")
            self.assertEqual(detect_backend("Qwen/Qwen3-8B", requested="llama.cpp"), "llama_cpp")
            self.assertEqual(detect_backend("Qwen/Qwen3-8B", requested="vllm", load_in_4bit=True), "vllm")

        with patch("lucid2.auto.is_vllm_available", return_value=False):
            self.assertEqual(detect_backend(st_dir), "hf_torch")
            self.assertEqual(detect_backend("Qwen/Qwen3-8B"), "hf_torch")
            self.assertEqual(detect_backend("Qwen/Qwen3-8B", requested="vllm"), "vllm")

        with self.assertRaises(ValueError):
            detect_backend(st_dir, requested="bogus")

    def test_vllm_client_attach_rpc_cache_reset_and_logprobs(self):
        R = 16
        Q, _ = np.linalg.qr(self.rng.normal(size=(R, 2)))
        dirs = DirectionSet(
            directions={"chat": np.stack([Q[:, 0]] * 5).astype(np.float32)},
            mean_pos={"chat": np.zeros((5, R), np.float32)},
            mean_neg={"chat": np.ones((5, R), np.float32)},
            separation={"chat": np.array([0.0, 5.0, 1.0, 6.0, 0.0], np.float32)},
            point_names=["a0", "f0", "a1", "f1", "out"],
        )
        from lucid2.config import ComponentConfig, ModelConfig
        mcfg = ModelConfig(
            name="tiny",
            arch="llama",
            n_layer=2,
            n_embd=R,
            components=[ComponentConfig(**c) for c in PRESETS.get("llama").components],
        )

        engine = _FakeVLLMEngine()
        with VLLMInferenceClient("tiny", llm=engine) as client:
            self.assertTrue(client.health())
            index = client.attach_basis(dirs, "svd:1:1-3/2:chat", mcfg)
            self.assertEqual(len(index), 4)
            self.assertEqual([(e["layer"], e["comp"]) for e in index], [(0, "attn"), (0, "mlp"), (1, "attn"), (1, "mlp")])

            # First attach sets empty scales once
            self.assertEqual(engine.reset_cache_calls, 1)

            # Two consecutive calls with identical lora scales must NOT re-send RPC or reset prefix cache
            lora = [{"id": 0, "scale": 1.25}, {"id": 3, "scale": 0.75}]
            res1 = client.complete_many(["prompt A", "prompt B"], lora=lora, n_predict=32)
            self.assertEqual([r["content"] for r in res1], ["reply_0", "reply_1"])
            self.assertEqual(engine.reset_cache_calls, 2)
            # Pre-tokenized with add_special_tokens=False (no double-BOS)
            self.assertTrue(all(flag is False for _, flag in engine._tok.encode_calls))
            self.assertIn("prompt_token_ids", engine.generate_calls[-1][0][0])

            # Check msgpack-safe list payload sent to lucid2_set_scales
            set_calls = [args[0] for m, args in engine.rpc_calls if m == "lucid2_set_scales"]
            self.assertEqual(set_calls[-1], [[0, "attn", [[0, 1.25]]], [1, "mlp", [[0, 0.75]]]])

            # Same lora scales -> no extra RPC or prefix cache invalidation
            res_kl = client.complete_many(["prompt C"], lora=lora, n_predict=1, n_probs=40)
            self.assertEqual(engine.reset_cache_calls, 2)
            dist = extract_first_token_dist(res_kl[0])
            self.assertAlmostEqual(dist["Here"], math.log(0.75), places=5)
            self.assertAlmostEqual(dist["The"], math.log(0.25), places=5)

            # Switching back to base (empty lora) triggers scale update + prefix cache reset
            client.complete("prompt D", lora=[], n_predict=16)
            self.assertEqual(engine.reset_cache_calls, 3)

        # Exiting context manager detaches hooks
        self.assertEqual(engine.rpc_calls[-1][0], "lucid2_detach_hooks")

    def test_vllm_fused_moe_module_matching(self):
        fake_o = object()
        fake_experts = object()
        model = _FakeModule({
            "model.layers.0.self_attn.o_proj": fake_o,
            "model.layers.0.mlp.experts": fake_experts,
        })
        comp_specs = [
            {"name": "attn", "safetensors_patterns": []},
            {"name": "exp", "safetensors_patterns": []},
        ]
        matched = _match_vllm_writer_modules(model, comp_specs, 0, 2)
        self.assertEqual(matched[(0, "attn")], [fake_o])
        self.assertEqual(matched[(0, "exp")], [fake_experts])

    def test_worker_extension_hooks_if_torch_available(self):
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            self.skipTest("torch not installed")

        class Gemma3RMSNorm(nn.Module):
            def __init__(self, d):
                super().__init__()
                self.weight = nn.Parameter(torch.zeros(d))  # zero-centered -> effective gain = 1.0

        class _RowParallelStub(nn.Module):
            def __init__(self, d):
                super().__init__()
                self.weight = nn.Parameter(torch.eye(d))

            def forward(self, x):
                return x @ self.weight.T, None

        class _TinyModel(nn.Module):
            def __init__(self, d):
                super().__init__()
                self.model = nn.Module()
                layer = nn.Module()
                layer.self_attn = nn.Module()
                layer.self_attn.o_proj = _RowParallelStub(d)
                layer.post_attention_layernorm = Gemma3RMSNorm(d)
                self.model.layers = nn.ModuleList([layer])

        class _FakeWorker(Lucid2VLLMWorkerExtension):
            def __init__(self, m):
                self.model_runner = SimpleNamespace(model=m)

        d = 8
        m = _TinyModel(d)
        worker = _FakeWorker(m)
        basis = np.eye(d, 1, dtype=np.float64)
        comp_specs = [{
            "name": "attn",
            "safetensors_patterns": [r"^model\.layers\.(\d+)\.self_attn\.o_proj\.weight$"],
            "post_norm_safetensors_pattern": r"^model\.layers\.(\d+)\.post_attention_layernorm\.weight$",
        }]
        slots = worker.lucid2_attach_basis(basis.tolist(), 0, 1, comp_specs, use_post_norm_gains=True)
        self.assertEqual(slots, [(0, "attn")])

        x = torch.arange(1, d + 1, dtype=torch.float32).unsqueeze(0)
        # Scale 0 -> identity
        y0, bias0 = m.model.layers[0].self_attn.o_proj(x)
        self.assertIsNone(bias0)
        self.assertTrue(torch.allclose(y0, x))

        # Scale 1.0 along e_0 -> zero out coordinate 0 exactly
        worker.lucid2_set_scales([[0, "attn", [[0, 1.0]]]])
        y1, bias1 = m.model.layers[0].self_attn.o_proj(x)
        self.assertIsNone(bias1)
        self.assertAlmostEqual(float(y1[0, 0].detach()), 0.0, places=5)
        self.assertTrue(torch.allclose(y1[0, 1:], x[0, 1:]))

        self.assertEqual(worker.lucid2_detach_hooks(), 1)

    def test_s3_job_requires_dense_backend(self):
        spec=HFJobSpec("org/model","org/result")
        self.assertNotIn("vllm",build_hf_job_command(spec)[2])
        with self.assertRaises(ValueError):
            HFJobSpec("org/model","org/result",backend="vllm")


if __name__ == "__main__":
    unittest.main()
