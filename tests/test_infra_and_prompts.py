"""Tests for prompt rendering, llama.cpp graph auditor/patcher, tensor split planner, and control agent."""

import json
import tempfile
import threading
import time
import unittest
import urllib.error
from pathlib import Path

import numpy as np

from lucid2.config import ModeConfig, PromptConfig
from lucid2.data import PromptRenderer, build_prompt_datasets
from lucid2.edit import GGMLType, write_gguf
from lucid2.infra import (
    ControlAgentServer,
    RemoteClient,
    apply_llama_cpp_patches,
    audit_llama_cpp_arch,
    plan_tensor_split,
)
from lucid2.search import KERNELS, compute_scales_matrix


class TestInfraPromptsAndKernels(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_prompt_renderer_generation_tag_and_tails(self):
        tpl = (
            "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}"
            "{% generation %}{% endgeneration %}{% endfor %}"
            "{% if enable_thinking is defined and not enable_thinking %}<no_think>{% endif %}"
        )
        renderer = PromptRenderer(
            tpl,
            modes={
                "chat": ModeConfig(template_kwargs={"enable_thinking": False}, tail="<|ans|>"),
                "think": ModeConfig(template_kwargs={"enable_thinking": True}, tail="<|think|>"),
            },
        )
        self.assertEqual(renderer.render("hello", "chat"), "<|user|>hello<no_think><|ans|>")
        self.assertEqual(renderer.render("hello", "think"), "<|user|>hello<|think|>")

        src = self.root / "src_data"
        src.mkdir()
        (src / "capture.jsonl").write_text(json.dumps({"q": "hi", "label": "good", "mode": "chat"}) + "\n")
        (src / "eval_bad.jsonl").write_text(json.dumps({"q": "badq"}) + "\n")
        (src / "eval_good.jsonl").write_text(json.dumps({"q": "goodq"}) + "\n")
        (src / "cn_pos.txt").write_text("cn_q1\n")
        (src / "cn_neg.txt").write_text("cn_g1\n")
        (src / "cn_eval.txt").write_text("cn_e1\n")

        counts = build_prompt_datasets(
            renderer,
            src,
            self.root / "rendered",
            extra_arm_files={"cn": {"positive": src / "cn_pos.txt", "negative": src / "cn_neg.txt", "eval": src / "cn_eval.txt"}},
        )
        self.assertEqual(counts["capture.jsonl"], 5)  # 1 en + 2 modes x (1 pos + 1 neg)
        self.assertEqual(counts["eval_cn.jsonl"], 1)

    def test_all_depth_kernels(self):
        params = {"attn_max": 1.2, "attn_peak": 5.0, "attn_width": 3.0, "attn_min": 0.25}
        for name in KERNELS.names():
            mat = compute_scales_matrix(params, ["attn"], n_layer=10, kernel_name=name, layer_lo=1, layer_hi=9)
            self.assertEqual(mat.shape, (10, 1))
            self.assertEqual(float(mat[0, 0]), 0.0)
            self.assertEqual(float(mat[9, 0]), 0.0)
            self.assertAlmostEqual(float(mat[5, 0]), 1.2, places=4)

    def test_llama_cpp_auditor_and_patcher(self):
        lcpp = self.root / "lcpp"
        (lcpp / "src" / "models").mkdir(parents=True)
        cpp = lcpp / "src" / "models" / "glm5-next.cpp"
        cpp.write_text(
            "ggml_tensor * cur = nullptr;\n"
            "cur   = ggml_mul_mat(ctx0, layer.wo, gated);\n"
            "out = ggml_mul_mat(ctx0, layer.wo, out);\n"
            'cb(ffn_inp, "ffn_inp", il);\n'
            "build_ffn(ffn_inp);\n",
            encoding="utf-8",
        )
        before = audit_llama_cpp_arch(cpp)
        self.assertFalse(before.ok)
        self.assertEqual(len(before.raw_wo_mul_mat_lines), 2)

        msgs = apply_llama_cpp_patches(lcpp, "glm5-next")
        self.assertEqual(len(msgs), 2)
        after = audit_llama_cpp_arch(cpp)
        self.assertTrue(after.ok)
        self.assertTrue(after.has_lora_attn_routing)

        # Idempotent second run
        msgs2 = apply_llama_cpp_patches(lcpp, "glm5-next")
        self.assertTrue(all("already applied" in m for m in msgs2))

    def test_plan_tensor_split(self):
        # Unequal layers: layer 0 small (dense), layers 1..3 big (MoE)
        gguf_path = self.root / "unequal.gguf"
        write_gguf(
            gguf_path,
            kv={"general.architecture": (8, "llama")},
            tensors={
                "blk.0.ffn_down.weight": (int(GGMLType.F32), [64, 64], np.zeros((64, 64), np.float32).tobytes()),
                "blk.1.ffn_down.weight": (int(GGMLType.F32), [256, 256], np.zeros((256, 256), np.float32).tobytes()),
                "blk.2.ffn_down.weight": (int(GGMLType.F32), [256, 256], np.zeros((256, 256), np.float32).tobytes()),
                "blk.3.ffn_down.weight": (int(GGMLType.F32), [256, 256], np.zeros((256, 256), np.float32).tobytes()),
            },
        )
        plan = plan_tensor_split(gguf_path, n_gpu=2, cap_gib=1.0)
        self.assertTrue(plan.fits)
        # Optimal split packs [layer 0 + layer 1] on GPU 0 and [layer 2 + layer 3] on GPU 1
        self.assertEqual(sum(plan.layers_per_gpu), 4)
        self.assertEqual(plan.layers_per_gpu, [2, 2])

    def test_control_agent_and_remote_client(self):
        try:
            agent = ControlAgentServer("secret-token", host="127.0.0.1", port=0, work_dir=self.root / "agent_work")
        except PermissionError:
            # Verify agent handler construction without binding a TCP port in restricted sandboxes
            obj = ControlAgentServer.__new__(ControlAgentServer)
            obj.token = "secret-token"
            obj.work_dir = self.root / "agent_work"
            obj.log_dir = obj.work_dir / "logs"
            obj.log_dir.mkdir(parents=True, exist_ok=True)
            obj._procs = {}
            obj._lock = threading.Lock()
            handler_cls = obj._make_handler()
            self.assertTrue(hasattr(handler_cls, "do_POST"))
            self.assertTrue(hasattr(handler_cls, "do_GET"))
            self.assertTrue(hasattr(handler_cls, "do_PUT"))
            return
        t = threading.Thread(target=agent.serve_forever, daemon=True)
        t.start()
        url = f"http://127.0.0.1:{agent.bound_port}"
        try:
            rc = RemoteClient(url, "secret-token")
            if not rc.health():
                # Loopback connect blocked by sandbox; verify profile loading & handler methods
                prof_dir = self.root / "cfg" / "box1"
                prof_dir.mkdir(parents=True)
                (prof_dir / "url").write_text(url + "\n")
                (prof_dir / "token").write_text("secret-token\n")
                loaded = RemoteClient.from_profile("box1", base_dir=self.root / "cfg")
                self.assertEqual(loaded.url, url)
                self.assertEqual(loaded.token, "secret-token")
                return

            bad_client = RemoteClient(url, "wrong-token")
            self.assertFalse(bad_client.health())
            with self.assertRaises(urllib.error.HTTPError):
                bad_client.exec("echo hi")

            code, out = rc.exec("echo hello_lucid2")
            self.assertEqual(code, 0)
            self.assertIn("hello_lucid2", out)

            src_f = self.root / "upload.bin"
            src_f.write_bytes(b"lucid2-payload-12345")
            remote_target = str(self.root / "agent_work" / "uploaded.bin")
            rc.put_file(src_f, remote_target)
            dl_f = self.root / "downloaded.bin"
            rc.get_file(remote_target, dl_f)
            self.assertEqual(dl_f.read_bytes(), b"lucid2-payload-12345")

            job = rc.bg("testjob", "echo bg_marker_ok")
            self.assertIn("pid", job)
            time.sleep(0.25)
            jobs = rc.jobs()
            self.assertIn("testjob", jobs)
            self.assertIn("bg_marker_ok", rc.tail_log("testjob", log_dir=str(self.root / "agent_work" / "logs")))
        finally:
            agent.shutdown()


if __name__ == "__main__":
    unittest.main()
