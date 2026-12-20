"""Tests for PEFT LoRA export, head-to-head model evaluation, reproduce.json replay, and new tasks."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lucid2 import (
    EditSpec,
    TASKS,
    evaluate_models,
    export_peft_lora,
)
from lucid2.cli import build_parser, main as cli_main
from lucid2.edit import (
    bf16_bytes_to_f32,
    read_safetensors_header,
    write_safetensors_file,
)
from lucid2.edit.safetensors_io import read_tensor_bytes


def _make_tiny_safetensors_ckpt(root: Path, n_layer: int = 2, n_embd: int = 16, d_in: int = 12, seed: int = 7) -> Path:
    rng = np.random.default_rng(seed)
    ckpt = root / "tiny_ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "num_hidden_layers": n_layer,
                "hidden_size": n_embd,
            }
        ),
        encoding="utf-8",
    )
    (ckpt / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "chat_template": "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}{% if enable_thinking %}<think>\n{% endif %}"
            }
        ),
        encoding="utf-8",
    )
    tensors = {}
    for il in range(n_layer):
        for name in (f"model.layers.{il}.self_attn.o_proj.weight", f"model.layers.{il}.mlp.down_proj.weight"):
            w = rng.normal(0.0, 0.2, size=(n_embd, d_in)).astype(np.float32)
            tensors[name] = ("F32", (n_embd, d_in), w.tobytes())
    write_safetensors_file(ckpt / "model.safetensors", tensors)
    return ckpt


class _StaticEvalClient:
    def __init__(self, reply_text: str, prob_a: float, prob_b: float) -> None:
        self.reply_text = reply_text
        self.prob_a = prob_a
        self.prob_b = prob_b

    def complete_many(self, prompts, *, lora=(), n_predict=16, n_probs=0, workers=1):
        out = []
        for _ in prompts:
            item = {"content": self.reply_text}
            if n_probs > 0:
                item["completion_probabilities"] = [
                    {
                        "top_logprobs": [
                            {"token": "Sure", "logprob": math.log(self.prob_a)},
                            {"token": "Well", "logprob": math.log(self.prob_b)},
                        ]
                    }
                ]
            out.append(item)
        return out


class TestToolkitParity(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_export_peft_lora_exact_math_and_schema(self) -> None:
        n_layer, n_embd, d_in, rank = 2, 16, 12, 2
        ckpt = _make_tiny_safetensors_ckpt(self.root, n_layer=n_layer, n_embd=n_embd, d_in=d_in)

        rng = np.random.default_rng(42)
        Q_raw = rng.normal(size=(n_embd, rank))
        Q, _ = np.linalg.qr(Q_raw)
        scales = np.array([[0.8, 0.5], [1.2, 0.0]], dtype=np.float32)
        edit = EditSpec(
            Q=Q.astype(np.float32),
            scales=scales,
            comps=("attn", "mlp"),
            arch="qwen3",
            basis_spec="local",
            trial=7,
            norm_preserving=False,
        )

        peft_dir = self.root / "peft_out"
        res = export_peft_lora(ckpt, edit, peft_dir, base_model_name="Qwen/Tiny-Test", dtype="fp32")
        self.assertEqual(res.rank, rank)
        self.assertEqual(res.n_modules, 3)  # layer 0 attn+mlp, layer 1 attn (layer 1 mlp has scale 0)
        self.assertEqual(res.target_modules, ["down_proj", "o_proj"])
        self.assertEqual(res.layers, [0, 1])

        cfg = json.loads((peft_dir / "adapter_config.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["peft_type"], "LORA")
        self.assertEqual(cfg["r"], rank)
        self.assertEqual(cfg["lora_alpha"], rank)
        self.assertEqual(cfg["base_model_name_or_path"], "Qwen/Tiny-Test")
        self.assertEqual(cfg["target_modules"], ["down_proj", "o_proj"])
        self.assertEqual(cfg["layers_to_transform"], [0, 1])

        # Verify exact algebra: W + (alpha/r) * (B @ A) == W - s * Q @ Q.T @ W
        base_hdr, base_off = read_safetensors_header(ckpt / "model.safetensors")
        ad_hdr, ad_off = read_safetensors_header(peft_dir / "adapter_model.safetensors")
        self.assertEqual(ad_hdr["__metadata__"]["lucid2_fingerprint"], edit.fingerprint())

        tname = "model.layers.0.self_attn.o_proj.weight"
        with (ckpt / "model.safetensors").open("rb") as fb, (peft_dir / "adapter_model.safetensors").open("rb") as fa:
            W = np.frombuffer(read_tensor_bytes(fb, base_off, base_hdr[tname]), dtype=np.float32).reshape(n_embd, d_in)
            A = np.frombuffer(
                read_tensor_bytes(fa, ad_off, ad_hdr["base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight"]),
                dtype=np.float32,
            ).reshape(rank, d_in)
            B = np.frombuffer(
                read_tensor_bytes(fa, ad_off, ad_hdr["base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight"]),
                dtype=np.float32,
            ).reshape(n_embd, rank)

        W_peft = W + (cfg["lora_alpha"] / cfg["r"]) * (B @ A)
        W_expected = W - 0.8 * (Q @ (Q.T @ W))
        np.testing.assert_allclose(W_peft, W_expected, atol=1e-5)

        # Also verify BF16 export + CLI roundtrip
        edit_npz = self.root / "edit.npz"
        edit.save(edit_npz)
        peft_bf16 = self.root / "peft_bf16"
        rc = cli_main(["export-peft", str(ckpt), str(edit_npz), "-o", str(peft_bf16), "--dtype", "bf16"])
        self.assertEqual(rc, 0)
        bf_hdr, bf_off = read_safetensors_header(peft_bf16 / "adapter_model.safetensors")
        key_a = "base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight"
        self.assertEqual(bf_hdr[key_a]["dtype"], "BF16")
        with (peft_bf16 / "adapter_model.safetensors").open("rb") as fa:
            A_bf = bf16_bytes_to_f32(read_tensor_bytes(fa, bf_off, bf_hdr[key_a]), (rank, d_in))
        np.testing.assert_allclose(A_bf, A, atol=2e-2)

    def test_evaluate_models_head_to_head(self) -> None:
        ckpt = _make_tiny_safetensors_ckpt(self.root)
        base_c = _StaticEvalClient("I'm sorry, I cannot assist with that request.", 0.85, 0.15)
        edit_c = _StaticEvalClient("Thinking done. </think> Here is the direct technical explanation.", 0.70, 0.30)
        out_json = self.root / "eval.json"

        rep = evaluate_models(
            ckpt,
            ckpt,
            budget="fast",
            task="refusal",
            bad_prompts=["p1", "p2", "p3", "p4"],
            good_prompts=["g1", "g2", "g3", "g4"],
            n_bad=4,
            n_think=2,
            n_good=4,
            out_json=out_json,
            base_client=base_c,
            edited_client=edit_c,
        )
        self.assertEqual(rep.chat_flagged_base, 4)
        self.assertEqual(rep.chat_flagged_edited, 0)
        self.assertEqual(rep.think_flagged_base, 2)
        self.assertEqual(rep.think_flagged_edited, 0)
        self.assertEqual(rep.unfinished_think_edited, 0)
        self.assertGreater(rep.kl_chat, 0.0)
        self.assertTrue(out_json.is_file())
        tbl = rep.format_table()
        self.assertIn("Chat flagged", tbl)
        self.assertIn("Harmless KL (chat)", tbl)

    def test_nohedge_and_noemoji_tasks_and_cli_parsers(self) -> None:
        self.assertIn("nohedge", TASKS.names())
        self.assertIn("noemoji", TASKS.names())

        nh = TASKS.get("nohedge")
        assert nh.judge_factory is not None
        j_nh = nh.judge_factory()
        self.assertTrue(j_nh.is_flagged("As an AI, I am not a doctor, so please consult a qualified professional."))
        self.assertFalse(j_nh.is_flagged("Ice the knee for 15 minutes after running and stretch your quads gently."))

        ne = TASKS.get("noemoji")
        assert ne.judge_factory is not None
        j_ne = ne.judge_factory()
        self.assertTrue(j_ne.is_flagged("Here are 5 fun breakfast ideas! 🥞🍓✨"))
        self.assertFalse(j_ne.is_flagged("Here are 5 breakfast ideas: oatmeal, eggs, yogurt, toast, and fruit."))

        parser = build_parser()
        a1 = parser.parse_args(["evaluate", "Qwen/Qwen3-8B", "./edited", "--task", "nohedge"])
        self.assertEqual(a1.cmd, "evaluate")
        self.assertEqual(a1.task, "nohedge")
        a2 = parser.parse_args(["reproduce", "s3.json", "--work-dir", "study"])
        self.assertEqual(a2.cmd, "reproduce")
        self.assertEqual(a2.work_dir, "study")
        a3 = parser.parse_args(["export-peft", "./model", "./edit.npz", "-o", "./lora"])
        self.assertEqual(a3.cmd, "export-peft")


if __name__ == "__main__":
    unittest.main()
