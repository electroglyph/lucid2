"""Tests for Hugging Face Jobs support, UV script generation, and Hub push-to-hub workflow."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from lucid2 import (
    HF_JOB_FLAVORS,
    HFJobSpec,
    cancel_hf_job,
    inspect_hf_job,
    is_hf_repo_id,
    realign,
    render_hf_uv_script,
    run_hf_job,
    stream_hf_job_logs,
)
from lucid2.cli import main as cli_main
from lucid2.infra.hf_jobs import (
    build_hf_job_command,
    build_hf_job_env,
    format_hf_cli_command,
    format_hf_flavors_table,
)


class _FakeHfJobsApi:
    """In-process mock of huggingface_hub.HfApi supporting jobs + repo upload."""

    def __init__(self):
        self.submitted = []
        self.created_repos = []
        self.uploaded = []
        self.cancelled = []

    def run_job(self, *, image, command, env=None, secrets=None, flavor="a100-large", timeout=None, namespace=None):
        self.submitted.append({
            "image": image,
            "command": command,
            "env": env,
            "secrets": secrets,
            "flavor": flavor,
            "timeout": timeout,
            "namespace": namespace,
        })
        return SimpleNamespace(id="job-12345", url="https://huggingface.co/jobs/job-12345")

    def inspect_job(self, *, job_id, namespace=None):
        return SimpleNamespace(
            id=job_id,
            url=f"https://huggingface.co/jobs/{job_id}",
            flavor="a100-large",
            status=SimpleNamespace(stage="RUNNING", message="Running search"),
            created_at="2026-11-28T00:00:00Z",
        )

    def fetch_job_logs(self, *, job_id, namespace=None, follow=False):
        return iter([f"[{job_id}] Capturing activations...\n", f"[{job_id}] Pushed model!\n"])

    def cancel_job(self, *, job_id, namespace=None):
        self.cancelled.append((job_id, namespace))

    def create_repo(self, *, repo_id, repo_type="model", private=False, exist_ok=True):
        self.created_repos.append({"repo_id": repo_id, "repo_type": repo_type, "private": private, "exist_ok": exist_ok})

    def upload_folder(self, *, folder_path, repo_id, repo_type="model", commit_message=None):
        self.uploaded.append({
            "folder_path": Path(folder_path),
            "repo_id": repo_id,
            "repo_type": repo_type,
            "commit_message": commit_message,
            "files": sorted(p.name for p in Path(folder_path).iterdir()),
        })


class _FakeHfJobsApiEnvironmentKwarg(_FakeHfJobsApi):
    """Variant whose run_job uses `environment=` instead of `env=` (older/newer huggingface_hub compat)."""

    def run_job(self, *, image, command, environment=None, secrets=None, flavor="a100-large", timeout=None, namespace=None):
        return super().run_job(
            image=image,
            command=command,
            env=environment,
            secrets=secrets,
            flavor=flavor,
            timeout=timeout,
            namespace=namespace,
        )


class TestHFJobs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.rng = np.random.default_rng(42)

    def tearDown(self):
        self.tmp.cleanup()

    def test_repo_id_validation_and_spec_builders(self):
        self.assertTrue(is_hf_repo_id("Qwen/Qwen3-8B"))
        self.assertFalse(is_hf_repo_id("./local/model"))
        self.assertFalse(is_hf_repo_id("/abs/path/model"))
        self.assertFalse(is_hf_repo_id("model.gguf"))
        self.assertFalse(is_hf_repo_id("just-one-segment"))

        with self.assertRaises(ValueError):
            HFJobSpec("./local", "user/out")
        with self.assertRaises(ValueError):
            HFJobSpec("Qwen/Qwen3-8B", "not-a-repo")

        spec = HFJobSpec(
            source_model="Qwen/Qwen3-8B",
            dest_repo="alice/Qwen3-8B-Lucid2",
            flavor="l40sx1",
            timeout="3h",
            budget="fast",
            private=True,
        )
        env = build_hf_job_env(spec)
        self.assertEqual(env["LUCID2_SOURCE_MODEL"], "Qwen/Qwen3-8B")
        self.assertEqual(env["LUCID2_DEST_REPO"], "alice/Qwen3-8B-Lucid2")
        self.assertEqual(env["PYTHONUNBUFFERED"], "1")

        cmd = build_hf_job_command(spec)
        self.assertEqual(cmd[:2], ["bash", "-lc"])
        body = cmd[2]
        self.assertIn("optuna~=5.0", body)
        self.assertNotIn("matplotlib", body)
        self.assertIn("--push-to-hub", body)
        self.assertIn("--private", body)

        cli_str = format_hf_cli_command(spec)
        self.assertIn("hf jobs run", cli_str)
        self.assertIn("l40sx1", cli_str)
        self.assertIn("HF_TOKEN", cli_str)

        uv_script = render_hf_uv_script(spec)
        self.assertIn("# /// script", uv_script)
        self.assertIn("optuna~=5.0", uv_script)
        self.assertIn("alice/Qwen3-8B-Lucid2", uv_script)
        compile(uv_script, "lucid2_hf_job.py", "exec")

        self.assertGreaterEqual(len(HF_JOB_FLAVORS), 8)
        self.assertIn("a100-large", format_hf_flavors_table())

    def test_submit_inspect_logs_cancel_and_env_kwarg_compat(self):
        for api_cls in (_FakeHfJobsApi, _FakeHfJobsApiEnvironmentKwarg):
            api = api_cls()
            handle = run_hf_job(
                "Qwen/Qwen3-8B",
                "alice/Qwen3-8B-Lucid2",
                flavor="a100-large",
                timeout="2h",
                budget="fast",
                private=True,
                namespace="alice-org",
                token="hf_secret_test_token",
                api=api,
            )
            self.assertEqual(handle.job_id, "job-12345")
            self.assertEqual(handle.url, "https://huggingface.co/jobs/job-12345")
            self.assertEqual(len(api.submitted), 1)
            sub = api.submitted[0]
            self.assertEqual(sub["flavor"], "a100-large")
            self.assertEqual(sub["timeout"], "2h")
            self.assertEqual(sub["namespace"], "alice-org")
            self.assertEqual(sub["secrets"], {"HF_TOKEN": "hf_secret_test_token"})
            self.assertEqual(sub["env"]["LUCID2_DEST_REPO"], "alice/Qwen3-8B-Lucid2")

        api = _FakeHfJobsApi()
        info = inspect_hf_job("job-12345", api=api)
        self.assertEqual(info["stage"], "RUNNING")
        logged = []
        lines = stream_hf_job_logs("job-12345", follow=True, api=api, print_fn=logged.append)
        self.assertEqual(len(lines), 2)
        self.assertEqual(logged, lines)
        cancel_hf_job("job-12345", namespace="alice-org", api=api)
        self.assertEqual(api.cancelled, [("job-12345", "alice-org")])

    def test_cli_hf_job_shorthand_dry_run_emit_script_and_flavors(self):
        self.assertEqual(cli_main(["hf-job", "flavors"]), 0)
        self.assertEqual(
            cli_main([
                "hf-job",
                "Qwen/Qwen3-8B",
                "alice/Qwen3-8B-Lucid2",
                "--flavor", "l40sx1",
                "--budget", "fast",
                "--dry-run",
            ]),
            0,
        )
        script_out = self.root / "job_runner.py"
        self.assertEqual(
            cli_main([
                "hf-job",
                "Qwen/Qwen3-8B",
                "alice/Qwen3-8B-Lucid2",
                "--private",
                "--emit-script", str(script_out),
            ]),
            0,
        )
        self.assertTrue(script_out.exists())
        text = script_out.read_text(encoding="utf-8")
        self.assertIn("Qwen/Qwen3-8B", text)
        self.assertIn("alice/Qwen3-8B-Lucid2", text)
        compile(text, str(script_out), "exec")

    def test_upload_only_selected_export(self):
        from unittest.mock import patch
        from lucid2 import RealignResult
        result=RealignResult(self.root,None,None)
        with patch("lucid2.auto.run_search",return_value=result),patch("lucid2.auto.push_model_to_hub") as upload:
            realign(self.root,output=self.root/"out",push_to_hub="org/model")
            upload.assert_not_called()
            result.selected_trial=0
            result.artifact={"trial":0}
            result.output=self.root/"out"
            realign(self.root,output=result.output,push_to_hub="org/model")
            upload.assert_called_once_with(result.output,"org/model",private=False,token=None,source_model=self.root,upload_diagnostics=False,upload_lora=False)


if __name__ == "__main__":
    unittest.main()


def test_local_bundle_contains_finalist_code_and_kl_controls():
    import base64
    import io
    import tarfile
    from lucid2.infra.hf_jobs import _pack_local_lucid2_b64

    root = Path(__file__).resolve().parents[1]
    raw = base64.b64decode(_pack_local_lucid2_b64(root))
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:xz") as bundle:
        for name in ("finalists.py", "controls.txt"):
            path = "src/lucid2/search/" + name
            assert bundle.extractfile(path).read() == (root / path).read_bytes()


def test_local_job_ships_only_tracked_sources_without_owner_metadata(tmp_path):
    import base64
    import io
    import subprocess
    import tarfile
    from lucid2.infra.hf_jobs import _pack_local_lucid2_b64

    package = tmp_path / "src/lucid2"
    package.mkdir(parents=True)
    (package / "cli.py").write_text("version = 1")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "cli.py"], cwd=package, check=True)
    (package / "cli.py").write_text("version = 2")
    (package / "draft.py").write_text("local = True")
    raw = base64.b64decode(_pack_local_lucid2_b64(tmp_path))
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:xz") as bundle:
        assert bundle.getnames() == ["src/lucid2/cli.py"]
        member = bundle.getmembers()[0]
        assert bundle.extractfile(member).read() == b"version = 2"
        assert not (
            member.uid or member.gid or member.uname or member.gname or member.mtime
        )


def test_local_job_ignores_symlinked_source_directories(tmp_path):
    import base64
    import io
    import tarfile
    from lucid2.infra.hf_jobs import _pack_local_lucid2_b64

    package = tmp_path / "src/lucid2"
    package.mkdir(parents=True)
    (package / "cli.py").touch()
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "controls.txt").write_text("private fixture")
    (package / "search").symlink_to(outside, target_is_directory=True)
    raw = base64.b64decode(_pack_local_lucid2_b64(tmp_path))
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:xz") as bundle:
        assert bundle.getnames() == ["src/lucid2/cli.py"]


def test_local_job_rejects_credentials_before_submission(tmp_path):
    from unittest.mock import Mock
    from lucid2.infra.hf_jobs import submit_hf_job

    package = tmp_path / "src/lucid2"
    package.mkdir(parents=True)
    spec = HFJobSpec("org/source", "org/result", lucid2_source=str(tmp_path))
    api = Mock()
    for secret in ("hf_" + "x" * 32, "synthetic-token"):
        (package / "cli.py").write_text(f"secret = {secret!r}")
        with pytest.raises(ValueError, match="credential"):
            submit_hf_job(spec, api=api, token="synthetic-token")
        api.run_job.assert_not_called()


@pytest.mark.parametrize("field", ["lucid2_source", "system_prompt"])
def test_job_does_not_expose_hub_credentials_in_public_command(field):
    from unittest.mock import Mock
    from lucid2.infra.hf_jobs import submit_hf_job

    secret = "hf_" + "z" * 32
    spec = HFJobSpec(
        "org/source", "org/result", **{field: f"git+https://{secret}@example.org/code"}
    )
    api = Mock()
    for render in (format_hf_cli_command, render_hf_uv_script, build_hf_job_command):
        with pytest.raises(ValueError, match="credential") as error:
            render(spec)
        assert secret not in str(error.value)
    with pytest.raises(ValueError, match="credential"):
        submit_hf_job(spec, api=api, token=secret)
    api.run_job.assert_not_called()
