"""Unit and HTTP integration tests for the zero-dependency Lucid2 web GUI."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from lucid2.cli import build_parser
from lucid2.gui import (
    Lucid2GuiServer,
    build_hf_job_argv,
    build_run_argv,
    detect_environment,
    format_cli_preview,
    load_pareto_summary,
    parse_trial_line,
)


class TestGuiHelpers(unittest.TestCase):
    def test_cli_parser_accepts_gui_and_ui_alias(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["gui", "--port", "7899", "--no-browser"])
        self.assertEqual(args.cmd, "gui")
        self.assertEqual(args.port, 7899)
        self.assertTrue(args.no_browser)

        alias_args = parser.parse_args(["ui", "--host", "127.0.0.1"])
        self.assertEqual(alias_args.cmd, "ui")
        self.assertEqual(alias_args.port, 7860)

    def test_build_run_argv_and_preview(self) -> None:
        argv, work_dir, _warnings = build_run_argv(
            {
                "model": "Qwen/Qwen3-8B",
                "output": "./Qwen3-8B-Lucid2",
                "budget": "fast",
                "push_to_hub": "alice/Qwen3-8B-Lucid2",
                "private": True,
                "upload_lora": True,
                "batch_size": "2",
            }
        )
        self.assertEqual(work_dir, "Qwen3-8B-Lucid2.work")
        cmd = format_cli_preview(argv)
        self.assertTrue(cmd.startswith("lucid2 run Qwen/Qwen3-8B"))
        self.assertIn("--budget fast", cmd)
        self.assertIn("--push-to-hub alice/Qwen3-8B-Lucid2", cmd)
        self.assertIn("--private", cmd)
        self.assertIn("--upload-lora", cmd)
        self.assertIn("--batch-size 2", cmd)

    def test_build_run_argv_rejects_missing_model_or_bad_inputs(self) -> None:
        with self.assertRaises(ValueError):
            build_run_argv({"model": ""})
        with self.assertRaises(ValueError):
            build_run_argv({"model": "Qwen/Qwen3-8B", "bad_file": "only_bad.txt"})
        with self.assertRaises(ValueError):
            build_run_argv({"model": "Qwen/Qwen3-8B", "push_to_hub": "no-slash"})

    def test_build_hf_job_argv(self) -> None:
        argv, _warns = build_hf_job_argv(
            {
                "source_model": "Qwen/Qwen3-8B",
                "dest_repo": "alice/Qwen3-8B-Lucid2",
                "flavor": "l4x1",
                "budget": "balanced",
                "private": True,
                "upload_lora": True,
            },
            dry_run=True,
        )
        cmd = format_cli_preview(argv)
        self.assertIn("lucid2 hf-job run Qwen/Qwen3-8B alice/Qwen3-8B-Lucid2", cmd)
        self.assertIn("--flavor l4x1", cmd)
        self.assertIn("--private", cmd)
        self.assertIn("--upload-lora", cmd)
        self.assertIn("--dry-run", cmd)

    def test_parse_trial_line(self) -> None:
        line = "[lucid2] trial  11 (12/20)  score=0.9510  kl=0.0640  ref=0  think=0  k=3  (11.3s)"
        rec = parse_trial_line(line)
        assert rec is not None
        self.assertEqual(rec["trial"], 11)
        self.assertEqual(rec["index"], 12)
        self.assertEqual(rec["total"], 20)
        self.assertAlmostEqual(rec["score"], 0.9510)
        self.assertAlmostEqual(rec["kl"], 0.0640)
        self.assertEqual(rec["k"], 3)
        self.assertIsNone(parse_trial_line("random log line"))

    def test_detect_environment_shape(self) -> None:
        env = detect_environment()
        self.assertIn("hardware_summary", env)
        self.assertIn("packages", env)
        self.assertIn("hf_flavors", env)
        self.assertTrue(len(env["hf_flavors"]) >= 5)
        self.assertTrue(len(env["starter_models"]) >= 3)

    def test_load_pareto_summary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td)
            (wdir / "search").mkdir()
            rows = [
                {"trial": 0, "score": 0.60, "kl": 0.01, "refusals": 14, "refusals_think": 4, "params": {"k": 1}, "secs": 10.0},
                {"trial": 1, "score": 0.05, "kl": 0.05, "refusals": 1, "refusals_think": 0, "params": {"k": 2}, "secs": 10.5},
                {"trial": 2, "score": 0.30, "kl": 0.07, "refusals": 6, "refusals_think": 2, "params": {"k": 3}, "secs": 11.0},
                {"trial": 3, "score": 0.02, "kl": 0.25, "refusals": 0, "refusals_think": 0, "params": {"k": 5}, "secs": 11.2},
            ]
            (wdir / "search" / "trials.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n",
                encoding="utf-8",
            )
            summary = load_pareto_summary(str(wdir), kl_budget=0.08)
            self.assertEqual(summary["n_trials"], 4)
            self.assertEqual(summary["recommended_trial"], 1)
            front_ids = {t["trial"] for t in summary["trials"] if t["on_front"]}
            self.assertEqual(front_ids, {0, 1, 3})


class TestGuiServerHTTP(unittest.TestCase):
    def setUp(self) -> None:
        self.server = Lucid2GuiServer(host="127.0.0.1", port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.close()

    def test_serves_html_env_and_enforces_token_on_post(self) -> None:
        with urllib.request.urlopen(f"{self.server.url}/") as resp:
            html = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
            self.assertIn(self.server.token, html)
            self.assertIn("Lucid2 GUI", html)

        with urllib.request.urlopen(f"{self.server.url}/api/env") as resp:
            env = json.loads(resp.read().decode("utf-8"))
            self.assertIn("budgets", env)

        # POST without token must be rejected with 403
        req_bad = urllib.request.Request(
            f"{self.server.url}/api/preview",
            data=json.dumps({"kind": "local", "model": "Qwen/Qwen3-8B"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req_bad)
        self.assertEqual(ctx.exception.code, 403)

        # POST with valid token succeeds
        req_ok = urllib.request.Request(
            f"{self.server.url}/api/preview",
            data=json.dumps({"kind": "local", "model": "Qwen/Qwen3-8B", "budget": "fast"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Lucid2-Token": self.server.token},
            method="POST",
        )
        with urllib.request.urlopen(req_ok) as resp:
            out = json.loads(resp.read().decode("utf-8"))
            self.assertIn("lucid2 run Qwen/Qwen3-8B", out["command"])
            self.assertIn("--budget fast", out["command"])


if __name__ == "__main__":
    unittest.main()


def test_s3_preview_and_cancel():
    import sys
    from lucid2.gui.server import JobManager
    from lucid2.cli import build_parser

    args,_,_=build_run_argv(dict(model="local",evaluation="eval.jsonl",trial=0,custom_code=True))
    parsed=build_parser().parse_args(args[3:])
    assert parsed.trial==0 and parsed.custom_code and parsed.evaluation=="eval.jsonl"
    assert parse_trial_line('[s3] {"trial":0,"score":1,"total":2,"matches":4,"fit":"regression"}')["trial"]==0
    manager=JobManager()
    manager.start([sys.executable,"-c","import time;time.sleep(30)"],kind="local",command_display="fixture")
    assert manager.stop()
    assert manager.snapshot()["status"]=="cancelled"


def test_rocm_environment(monkeypatch):
    from lucid2.gui import server
    from subprocess import CompletedProcess

    monkeypatch.setattr(server, "_detect_nvidia_gpus", lambda: [])
    monkeypatch.setattr(server, "_detect_apple_silicon_ram_gb", lambda: None)
    monkeypatch.setattr(server, "_has_module", lambda name: True)
    monkeypatch.setattr(server, "_detect_hf_logged_in", lambda: False)
    monkeypatch.setattr(server.os.path, "exists", lambda path: path == "/dev/kfd")
    probe = CompletedProcess([], 0, stdout='[["AMD Radeon", 8589934592]]')
    monkeypatch.setattr(server.subprocess, "run", lambda *args, **kwargs: probe)
    env = detect_environment()
    assert env["recommended_mode"] == "local"
    assert env["has_rocm"] and not env["has_cuda"]
    assert env["gpus"] == [{"name": "AMD Radeon", "vram_gb": 8.0}]
    assert "ROCm" in env["hardware_summary"]

    probe.returncode = 1
    assert detect_environment()["recommended_mode"] == "hf_job"


def test_kl_controls_reach_local_and_remote_commands():
    from lucid2.infra.hf_jobs import HFJobSpec, _lucid2_run_cli_args

    argv, _, _ = build_run_argv(dict(model="model", max_kld=0.02, kl_prompts="control rows.txt"))
    assert build_parser().parse_args(argv[3:]).max_kld == 0.02
    assert build_parser().parse_args(argv[3:]).kl_prompts == "control rows.txt"
    remote, _ = build_hf_job_argv(dict(
        source_model="org/model", dest_repo="org/out", max_kld=0.03, kl_prompts="org/control"
    ))
    args = build_parser().parse_args(remote[3:])
    spec = HFJobSpec(args.source_model, args.dest_repo, max_kld=args.max_kld, kl_prompts=args.kl_prompts)
    assert build_parser().parse_args(_lucid2_run_cli_args(spec)[1:]).max_kld == 0.03
    assert build_parser().parse_args(_lucid2_run_cli_args(spec)[1:]).kl_prompts == "org/control"


def test_trial_budgets_reach_local_and_remote_runs():
    from lucid2.infra.hf_jobs import HFJobSpec, _lucid2_run_cli_args

    config = dict(trials=500, startup=0, finalist_count=7, final_passes=2, max_final_passes=8)
    local, _, _ = build_run_argv(dict(model="model", **config))
    remote, _ = build_hf_job_argv(dict(source_model="org/m", dest_repo="org/out", **config))
    parser = build_parser()
    args = parser.parse_args(remote[3:])
    spec = HFJobSpec(args.source_model, args.dest_repo,
                     n_trials=args.trials, n_startup_trials=args.startup,
                     finalist_count=args.finalist_count, final_passes=args.final_passes,
                     max_final_passes=args.max_final_passes)
    for argv in (local[3:], _lucid2_run_cli_args(spec)[1:]):
        run = parser.parse_args(argv)
        assert (run.trials, run.startup) == (500, 0)
        assert (run.finalist_count, run.final_passes, run.max_final_passes) == (7, 2, 8)


def test_remote_job_preserves_batch_revision_and_evaluation():
    remote, _ = build_hf_job_argv(
        {
            "source_model": "org/model",
            "dest_repo": "org/out",
            "batch_size": "40",
            "revision": "branch",
            "evaluation": "org/eval",
        }
    )
    args = build_parser().parse_args(remote[3:])
    assert (args.batch_size, args.revision, args.dataset) == (40, "branch", "org/eval")


def test_local_gui_preserves_explicit_zero_and_disabled_options():
    local, _, _ = build_run_argv(
        {
            "model": "org/model",
            "revision": "branch",
            "drift_tokens": 0,
            "joint_writers": False,
            "reasoning_calibration": "false",
            "compact_edit": False,
            "capability_checks": False,
            "lora": True,
        }
    )
    args = build_parser().parse_args(local[3:])
    assert (args.revision, args.drift_tokens, args.lora) == ("branch", 0, True)
    assert args.joint_writers is args.reasoning_calibration is False
    assert args.compact_edit is args.capability_checks is False


def test_gui_does_not_coerce_invalid_trial_budgets():
    import pytest

    for budget in (True, 1.5):
        with pytest.raises(ValueError):
            build_run_argv({"model": "org/model", "trials": budget})
        with pytest.raises(ValueError):
            build_hf_job_argv({"source_model": "org/model", "dest_repo": "org/out", "trials": budget})


def test_every_search_setting_reaches_local_and_remote_workers(monkeypatch):
    from dataclasses import asdict
    from types import SimpleNamespace
    from lucid2 import cli
    from lucid2.infra import hf_jobs
    from lucid2.search.runner import Settings

    options = dict(
        seed=0,
        batch_size=40,
        startup=0,
        max_tokens=23,
        calibration=11,
        joint_writers=False,
        reasoning_calibration=False,
        drift_tokens=0,
        capability_checks=False,
        compact_edit=False,
        lora=True,
        custom_code=True,
        system_prompt="--literal 'text' $HOME",
        kl_mode="weighted",
        kl_tokens=12,
        kl_first_weight=0.4,
        kl_rechecks=0,
        drift_strategy="sample",
    )
    assert options.keys() == asdict(Settings()).keys()
    payload = dict(
        model="org/model",
        source_model="org/model",
        dest_repo="org/out",
        good="org/ref",
        bad="org/target",
        **options,
    )
    jobs = []
    runs = []

    def submit(spec, **kwargs):
        jobs.append(spec)
        return SimpleNamespace(
            job_id="mock",
            url="mock",
            flavor=spec.flavor,
            source_model=spec.source_model,
            dest_repo=spec.dest_repo,
        )

    monkeypatch.setattr(cli, "submit_hf_job", submit)
    monkeypatch.setattr(hf_jobs, "submit_hf_job", submit)
    from lucid2.search.runner import RealignResult

    result = RealignResult(Path("work"), 0, {"trial": 0})
    monkeypatch.setattr(cli, "realign", lambda *a, **kw: runs.append(kw) or result)
    parser = build_parser()
    remote, _ = build_hf_job_argv(payload)
    job = parser.parse_args(remote[3:])
    job.func(job)
    api = dict(options)
    api["n_startup_trials"] = api.pop("startup")
    hf_jobs.run_hf_job("org/model", "org/out", good="org/ref", bad="org/target", **api)
    local, _, _ = build_run_argv(payload)
    for argv in [local[3:], *(hf_jobs._lucid2_run_cli_args(s)[1:] for s in jobs)]:
        args = parser.parse_args(argv)
        args.func(args)
        assert asdict(runs[-1]["settings"]) == options
        assert (runs[-1]["good"], runs[-1]["bad"]) == ("org/ref", "org/target")
    assert len(runs) == 3


def test_gui_form_exposes_search_settings():
    from dataclasses import asdict
    from lucid2.search.runner import Settings
    import lucid2.gui

    html = Path(lucid2.gui.__file__).with_name("index.html").read_text()
    assert not {name for name in asdict(Settings()) if f'name="{name}"' not in html}


def test_remote_defaults_empty_prompt_and_invalid_options():
    import pytest
    from lucid2.infra.hf_jobs import HFJobSpec, _lucid2_run_cli_args

    def worker(**kwargs):
        spec = HFJobSpec("org/model", "org/out", **kwargs)
        return build_parser().parse_args(_lucid2_run_cli_args(spec)[1:])

    default = worker()
    assert default.system_prompt is None and not default.custom_code
    assert default.lora is None
    assert worker(system_prompt="").system_prompt == ""
    with pytest.raises(ValueError, match="conflicts"):
        worker(upload_lora=True, lora=False)
    with pytest.raises(ValueError):
        worker(custom_code="false")
