"""Local web GUI server for Lucid2 (pure Python stdlib HTTP server + single-page HTML UI)."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import secrets
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from lucid2.progress import duration
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from lucid2.auto import BUDGET_PRESETS
from lucid2.search.study import has_journal
from lucid2.infra.hf_jobs import DEFAULT_HF_JOB_FLAVOR, DEFAULT_HF_JOB_TIMEOUT, HF_JOB_FLAVORS


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _detect_nvidia_gpus() -> List[Dict[str, Any]]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
    except Exception:
        return []
    if proc.returncode != 0:
        return []
    gpus: List[Dict[str, Any]] = []
    for raw in proc.stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            try:
                vram_gb = round(float(parts[1]) / 1024.0, 1)
            except ValueError:
                vram_gb = 0.0
            gpus.append({"name": parts[0], "vram_gb": vram_gb})
    return gpus


def _detect_rocm_gpus() -> List[Dict[str, Any]]:
    """Keep HIP initialization and any driver failures out of the GUI process."""
    probe = """
import json
import torch

devices = []
if torch.version.hip and torch.cuda.is_available():
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        devices.append((props.name, props.total_memory))
print(json.dumps(devices))
"""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe], capture_output=True, text=True, timeout=15,
        )
        if proc.returncode:
            return []
        return [
            {"name": name, "vram_gb": round(size / (1024 ** 3), 1)}
            for name, size in json.loads(proc.stdout)
        ]
    except (OSError, subprocess.TimeoutExpired, TypeError, ValueError):
        return []


def _detect_apple_silicon_ram_gb() -> Optional[float]:
    if platform.system() != "Darwin" or platform.machine().lower() not in ("arm64", "aarch64"):
        return None
    try:
        proc = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0:
            return round(int(proc.stdout.strip()) / (1024 ** 3), 1)
    except Exception:
        return None
    return None


def _detect_hf_logged_in() -> bool:
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return True
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    token_file = hf_home / "token"
    if token_file.is_file():
        try:
            return bool(token_file.read_text(encoding="utf-8").strip())
        except OSError:
            return False
    return False


def detect_environment() -> Dict[str, Any]:
    """Probe local GPUs, installed S³ dependencies and Hub login without heavy imports."""
    gpus = _detect_nvidia_gpus()
    apple_ram = _detect_apple_silicon_ram_gb()
    packages = {
        "optuna": _has_module("optuna"),
        "torch": _has_module("torch"),
        "gguf": _has_module("gguf"),
        "huggingface_hub": _has_module("huggingface_hub"),
    }
    hf_logged_in = _detect_hf_logged_in()

    has_cuda = bool(gpus)
    if not gpus and packages["torch"] and os.path.exists("/dev/kfd"):
        gpus = _detect_rocm_gpus()
    has_rocm = bool(gpus) and not has_cuda
    total_vram_gb = round(sum(g["vram_gb"] for g in gpus), 1)
    is_apple_silicon = apple_ram is not None

    if gpus:
        count = f"{len(gpus)}x " if len(gpus) > 1 else ""
        memory = "GB GPU memory, ROCm" if has_rocm else "GB VRAM"
        gpu_desc = f"{count}{gpus[0]['name']} ({total_vram_gb:.0f} {memory})"
        recommended_mode = "local"
    elif is_apple_silicon:
        gpu_desc = f"Apple Silicon ({apple_ram:.0f} GB unified memory)"
        recommended_mode = "local" if (apple_ram >= 16.0 and packages["torch"]) else "hf_job"
    else:
        gpu_desc = "No local GPU detected"
        recommended_mode = "hf_job"

    missing_install: Optional[str] = None
    if not (packages["torch"] and packages["optuna"]):
        missing_install = 'uv pip install --torch-backend=auto lucid2-toolkit'

    return {
        "platform": platform.system(),
        "cwd": str(Path.cwd()),
        "gpus": gpus,
        "total_vram_gb": total_vram_gb,
        "has_cuda": has_cuda,
        "has_rocm": has_rocm,
        "apple_silicon_ram_gb": apple_ram,
        "hardware_summary": gpu_desc,
        "recommended_mode": recommended_mode,
        "missing_install": missing_install,
        "packages": packages,
        "hf_logged_in": hf_logged_in,
        "budgets": [dict(id=name, **preset) for name, preset in BUDGET_PRESETS.items()],
        "hf_flavors": [
            {
                "name": f.name,
                "gpu": f.gpu,
                "vram_gb": f.vram_gb,
                "recommended_for": f.recommended_for,
            }
            for f in HF_JOB_FLAVORS
        ],
        "default_hf_flavor": DEFAULT_HF_JOB_FLAVOR,
        "default_hf_timeout": DEFAULT_HF_JOB_TIMEOUT,
    }


def _clean_str(val: Any) -> str:
    return str(val).strip() if val is not None else ""


def _integer_arg(key, value):
    if type(value) not in (str, int):
        raise ValueError(f"{key} must be an integer")
    return str(int(value))


def _bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in ("1", "true", "yes", "on")
    return bool(val)


def format_cli_preview(argv: Sequence[str]) -> str:
    """Render an internal `[python, -m, lucid2.cli, ...]` argv list as a copyable `lucid2 ...` command."""
    if len(argv) >= 3 and argv[1] == "-m" and argv[2] == "lucid2.cli":
        display = ["lucid2", *argv[3:]]
    else:
        display = list(argv)
    return " ".join(shlex.quote(tok) for tok in display)


def _append_search_options(argv, payload):
    from lucid2.infra.hf_jobs import JOB_FLOATS, JOB_NUMBERS, JOB_SWITCHES

    for key in JOB_SWITCHES:
        if payload.get(key) not in (None, ""):
            prefix = "--" if _bool(payload[key]) else "--no-"
            argv.append(prefix + key.replace("_", "-"))
    for key in (
        *JOB_NUMBERS,
        "batch_size",
        "trials",
        "refinement_trials",
        "startup",
        "finalist_count",
        "final_passes",
        "max_final_passes",
        "diagnostics_interval",
        "early_stop_patience",
    ):
        if payload.get(key) not in (None, ""):
            argv.extend(["--" + key.replace("_", "-"), _integer_arg(key, payload[key])])
    for key in (*JOB_FLOATS, "ram_limit_gib", "min_improvement", "finalist_tolerance"):
        if payload.get(key) not in (None, ""):
            argv.extend(["--" + key.replace("_", "-"), str(float(payload[key]))])
    for key in ("private", "upload_lora", "upload_diagnostics", "no_archive"):
        if _bool(payload.get(key)):
            argv.append("--" + key.replace("_", "-"))
    for key in ("good", "bad", "principal_adapter", "holdout", "refinement_pool", "archive_repo", "revision", "kl_prompts"):
        if value := _clean_str(payload.get(key)):
            argv.extend(["--" + key.replace("_", "-"), value])
    if payload.get("system_prompt") is not None:
        argv.append("--system-prompt=" + payload["system_prompt"])
    if _bool(payload.get("custom_code")):
        argv.append("--custom-code")

    from lucid2.search.kld import DEFAULTS
    for key in DEFAULTS:
        if payload.get(key) not in (None, ""):
            argv.extend(["--" + key.replace("_", "-"), str(payload[key])])
    if payload.get("max_kld") not in (None, ""):
        argv.extend(["--max-kld", str(float(payload["max_kld"]))])


def build_run_argv(payload: Mapping[str, Any]) -> Tuple[List[str], str, List[str]]:
    """Build safe subprocess argv for `lucid2 run`, returning `(argv, work_dir, warnings)`."""
    model = _clean_str(payload.get("model"))
    if not model:
        raise ValueError("Please enter a Hugging Face repo ID or local model path.")

    argv: List[str] = [sys.executable, "-m", "lucid2.cli", "run", model]
    warnings: List[str] = []

    output = _clean_str(payload.get("output"))
    if output:
        argv.extend(["-o", output])

    work_dir = _clean_str(payload.get("work_dir"))
    if not work_dir:
        work_dir = str(Path(output).with_suffix(".work")) if output else "./lucid2_work"
    argv.extend(["--work-dir", work_dir])

    budget = _clean_str(payload.get("budget")) or "balanced"
    if budget not in BUDGET_PRESETS: raise ValueError("Unknown budget")
    argv.extend(["--budget",budget])
    if payload.get("bad_file") or payload.get("good_file"):
        raise ValueError("Use good and bad dataset fields")
    _append_search_options(argv, payload)
    if payload.get("trial") not in (None, ""):
        argv.extend(["--trial", _integer_arg("trial", payload["trial"])])
    for key in ("evaluation", "push_to_hub", "base_model"):
        if value := _clean_str(payload.get(key)):
            if key == "push_to_hub" and "/" not in value:
                raise ValueError("Invalid repository")
            argv.extend(["--" + key.replace("_", "-"), value])
    return argv, work_dir, warnings


def build_hf_job_argv(payload: Mapping[str, Any], *, dry_run: bool = False) -> Tuple[List[str], List[str]]:
    """Build safe subprocess argv for `lucid2 hf-job run`."""
    source_model = _clean_str(payload.get("source_model"))
    dest_repo = _clean_str(payload.get("dest_repo"))
    if not source_model or "/" not in source_model:
        raise ValueError("Source model must be a Hugging Face repo ID like 'Qwen/Qwen3-8B'.")
    if not dest_repo or "/" not in dest_repo:
        raise ValueError("Destination repo must be a Hugging Face repo ID like 'your-username/Qwen3-8B-Lucid2'.")

    flavor = _clean_str(payload.get("flavor")) or DEFAULT_HF_JOB_FLAVOR
    timeout = _clean_str(payload.get("timeout")) or DEFAULT_HF_JOB_TIMEOUT
    budget = _clean_str(payload.get("budget")) or "balanced"
    if budget not in BUDGET_PRESETS:
        raise ValueError(f"Unsupported budget: {budget}")
    argv: List[str] = [
        sys.executable,
        "-m",
        "lucid2.cli",
        "hf-job",
        "run",
        source_model,
        dest_repo,
        "--flavor",
        flavor,
        "--timeout",
        timeout,
        "--budget",
        budget,
    ]
    _append_search_options(argv, payload)
    if dataset := _clean_str(payload.get("evaluation") or payload.get("dataset")):
        argv.extend(["--dataset", dataset])
    namespace = _clean_str(payload.get("namespace"))
    if namespace:
        argv.extend(["--namespace", namespace])

    if dry_run:
        argv.append("--dry-run")
    else:
        argv.append("--follow")

    warnings: List[str] = []
    if not _detect_hf_logged_in() and not _clean_str(payload.get("hf_token")):
        warnings.append("No HF token detected. Run `hf auth login` or enter a write token before launching.")
    return argv, warnings


def parse_trial_line(line: str) -> Optional[Dict[str, Any]]:
    """Extract structured S³ screening progress."""
    if not line.startswith("[s3] "):
        return None
    try:
        fields = json.loads(line[5:])
    except ValueError:
        return None
    required = {"total", "trial", "score", "matches", "fit"}
    if isinstance(fields, dict) and required <= fields.keys():
        return fields
    return None


def detect_phase_from_line(line: str, current: str) -> str:
    low = line.lower()
    if "hf job" in low and ("submitted" in low or "dashboard" in low):
        return "Running on Hugging Face cloud GPU"
    if "calibrating model" in low or "measuring stock" in low:
        return "Measuring stock behavior"
    if low.startswith("[s3] ") or "additive refinement" in low:
        return "Finding the best edit"
    if "replaying selected edit" in low:
        return "Saving final weights"
    if "reloading staged export" in low:
        return "Verifying the exported model"
    if "uploading" in low:
        return "Uploading to Hugging Face"
    return current


def phase_to_stage(phase: str, status: str) -> int:
    if status == "succeeded":
        return 5
    if status == "idle":
        return -1
    p = phase.lower()
    if "saving" in p or "uploading" in p:
        return 4
    if "verif" in p:
        return 3
    if "finding" in p or "trial" in p:
        return 2
    if "measur" in p:
        return 1
    return 0


def list_local_entries(path_str: str) -> Dict[str, Any]:
    """List subdirectories and model files for the built-in path picker."""
    target = Path(path_str).expanduser() if path_str.strip() else Path.cwd()
    if target.is_file():
        target = target.parent
    if not target.exists():
        target = Path.cwd()
    target = target.resolve()

    dirs: List[Dict[str, Any]] = []
    files: List[Dict[str, Any]] = []
    try:
        entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    except PermissionError as exc:
        raise ValueError(f"Permission denied reading {target}") from exc

    for entry in entries:
        if entry.name.startswith("."):
            continue
        if entry.is_dir():
            is_ckpt = (entry / "config.json").is_file() or any(entry.glob("*.safetensors"))
            is_work = has_journal(entry)
            dirs.append(
                {
                    "name": entry.name,
                    "path": str(entry),
                    "is_checkpoint": is_ckpt,
                    "is_work_dir": is_work,
                }
            )
        elif entry.suffix.lower() in (".gguf", ".txt", ".toml"):
            try:
                size_mb = round(entry.stat().st_size / (1024 * 1024), 1)
            except OSError:
                size_mb = 0.0
            files.append({"name": entry.name, "path": str(entry), "size_mb": size_mb})

    return {
        "path": str(target),
        "parent": str(target.parent) if target.parent != target else None,
        "dirs": dirs[:120],
        "files": files[:120],
    }


class JobManager:
    """Thread-safe single-process runner with live log buffer and trial parsing."""

    def __init__(self, max_lines: int = 8000) -> None:
        self._lock = threading.Lock()
        self._max_lines = max_lines
        self._proc: Optional[subprocess.Popen[str]] = None
        self._status: str = "idle"
        self._kind: str = ""
        self._phase: str = "Idle"
        self._command_display: str = ""
        self._work_dir: str = ""
        self._output_path: str = ""
        self._exit_code: Optional[int] = None
        self._started_at: Optional[float] = None
        self._finished_at: Optional[float] = None
        self._logs: List[str] = []
        self._log_offset: int = 0
        self._trials: List[Dict[str, Any]] = []
        self._total_trials: int = 0

    def start(
        self,
        argv: Sequence[str],
        *,
        kind: str,
        command_display: str,
        work_dir: str = "",
        output_path: str = "",
        extra_env: Optional[Mapping[str, str]] = None,
    ) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                raise RuntimeError("A job is already running. Stop it first before starting another.")

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            if extra_env:
                for k, v in extra_env.items():
                    if v:
                        env[k] = v

            self._proc = subprocess.Popen(
                list(argv),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )
            self._status = "running"
            self._kind = kind
            self._phase = "Starting..."
            self._command_display = command_display
            self._work_dir = work_dir
            self._output_path = output_path
            self._exit_code = None
            self._started_at = time.time()
            self._finished_at = None
            self._logs = [f"$ {command_display}"]
            self._log_offset = 0
            self._trials = []
            self._total_trials = 0

            t = threading.Thread(target=self._reader_loop, args=(self._proc,), daemon=True)
            t.start()

    def _reader_loop(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        try:
            for raw in proc.stdout:
                line = raw.rstrip("\r\n")
                parsed = parse_trial_line(line)
                with self._lock:
                    if proc is not self._proc:
                        return
                    self._logs.append(line)
                    if len(self._logs) > self._max_lines:
                        drop = len(self._logs) - self._max_lines
                        del self._logs[:drop]
                        self._log_offset += drop
                    self._phase = detect_phase_from_line(line, self._phase)
                    if parsed is not None:
                        self._trials.append(parsed)
                        self._total_trials = parsed["total"]
        finally:
            code = proc.wait()
            with self._lock:
                if proc is self._proc:
                    self._exit_code = code
                    self._finished_at = time.time()
                    if self._status != "cancelled":
                        self._status = "succeeded" if code == 0 else "failed"
                        self._phase = "Finished" if code == 0 else f"Failed (exit {code})"

    def stop(self) -> bool:
        with self._lock:
            proc = self._proc
            if proc is None or proc.poll() is not None:
                return False
            self._status = "cancelled"
            self._phase = "Stopped by user"
            self._logs.append("[gui] Stopping process...")
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        except Exception:
            pass
        return True

    def snapshot(self, since: int = 0) -> Dict[str, Any]:
        with self._lock:
            total_lines = self._log_offset + len(self._logs)
            start_idx = max(0, since - self._log_offset)
            new_lines = self._logs[start_idx:]
            elapsed = 0.0
            if self._started_at is not None:
                end = self._finished_at if self._finished_at is not None else time.time()
                elapsed = round(max(0.0, end - self._started_at), 1)

            return {
                "status": self._status,
                "kind": self._kind,
                "phase": self._phase,
                "stage": phase_to_stage(self._phase, self._status),
                "command": self._command_display,
                "work_dir": self._work_dir,
                "output_path": self._output_path,
                "exit_code": self._exit_code,
                "elapsed_secs": elapsed,
                "elapsed": duration(elapsed),
                "next_cursor": total_lines,
                "lines": new_lines,
                "trials": list(self._trials),
                "total_trials": self._total_trials,
            }


class Lucid2GuiServer:
    """Wrapper around `ThreadingHTTPServer` serving the Lucid2 local web GUI."""

    def __init__(self, host: str = "127.0.0.1", port: int = 7860) -> None:
        self.host = host
        self.port = port
        self.token = secrets.token_urlsafe(24)
        self.jobs = JobManager()
        html_path = Path(__file__).with_name("index.html")
        self._html_bytes = (
            html_path.read_text(encoding="utf-8")
            .replace("__LUCID2_GUI_TOKEN__", self.token)
            .encode("utf-8")
        )
        self._httpd = ThreadingHTTPServer((host, port), self._make_handler())
        self.bound_port: int = int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        display_host = "127.0.0.1" if self.host in ("0.0.0.0", "") else self.host
        return f"http://{display_host}:{self.bound_port}"

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
                body = json.dumps(data).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> Dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length > 2_000_000:
                    raise ValueError("Request body too large.")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                data = json.loads(raw.decode("utf-8") or "{}")
                if not isinstance(data, dict):
                    raise ValueError("Expected JSON object.")
                return data

            def _check_token(self) -> bool:
                tok = self.headers.get("X-Lucid2-Token") or ""
                if not secrets.compare_digest(tok, parent.token):
                    self._send_json({"error": "Invalid or missing session token."}, HTTPStatus.FORBIDDEN)
                    return False
                return True

            def do_GET(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                route = parsed.path
                qs = urllib.parse.parse_qs(parsed.query)

                if route in ("/", "/index.html"):
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(parent._html_bytes)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(parent._html_bytes)
                    return

                if route == "/api/env":
                    self._send_json(detect_environment())
                    return

                if route == "/api/job":
                    try:
                        since = int((qs.get("since") or ["0"])[0])
                    except ValueError:
                        since = 0
                    self._send_json(parent.jobs.snapshot(since=since))
                    return

                if route == "/api/trials":
                    if not self._check_token(): return
                    from lucid2.search.study import ranking
                    try: self._send_json(ranking((qs.get("work_dir") or [""])[0]))
                    except Exception as exc: self._send_json({"error":str(exc)},HTTPStatus.BAD_REQUEST)
                    return

                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

            def do_POST(self) -> None:
                if not self._check_token():
                    return
                parsed = urllib.parse.urlparse(self.path)
                route = parsed.path
                try:
                    body = self._read_json()
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return

                try:
                    if route == "/api/browse":
                        res = list_local_entries(_clean_str(body.get("path")))
                        self._send_json(res)
                        return

                    if route == "/api/preview":
                        kind = _clean_str(body.get("kind")) or "local"
                        if kind == "hf_job":
                            argv, warns = build_hf_job_argv(body, dry_run=_bool(body.get("dry_run")))
                            self._send_json({"command": format_cli_preview(argv), "warnings": warns})
                        else:
                            argv, wdir, warns = build_run_argv(body)
                            self._send_json({"command": format_cli_preview(argv), "work_dir": wdir, "warnings": warns})
                        return

                    if route == "/api/start":
                        kind = _clean_str(body.get("kind")) or "local"
                        extra_env: Dict[str, str] = {}
                        tok = _clean_str(body.get("hf_token"))
                        if tok:
                            extra_env["HF_TOKEN"] = tok

                        if kind == "local":
                            argv, wdir, _warns = build_run_argv(body)
                            cmd_str = format_cli_preview(argv)
                            parent.jobs.start(
                                argv,
                                kind="local",
                                command_display=cmd_str,
                                work_dir=wdir,
                                output_path=_clean_str(body.get("output")),
                                extra_env=extra_env,
                            )
                            self._send_json({"started": True, "command": cmd_str, "work_dir": wdir})
                            return

                        if kind == "hf_job":
                            dry_run = _bool(body.get("dry_run"))
                            argv, _warns = build_hf_job_argv(body, dry_run=dry_run)
                            cmd_str = format_cli_preview(argv)
                            parent.jobs.start(
                                argv,
                                kind="hf_job_dry" if dry_run else "hf_job",
                                command_display=cmd_str,
                                extra_env=extra_env,
                            )
                            self._send_json({"started": True, "command": cmd_str})
                            return

                        raise ValueError(f"Unknown job kind: {kind}")

                    if route == "/api/stop":
                        stopped = parent.jobs.stop()
                        self._send_json({"stopped": stopped})
                        return

                    self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

        return Handler

    def serve_forever(self) -> None:
        try:
            self._httpd.serve_forever()
        finally:
            self.jobs.stop()
            self._httpd.server_close()

    def close(self) -> None:
        self.jobs.stop()
        self._httpd.shutdown()
        self._httpd.server_close()


def serve_gui(*, host: str = "127.0.0.1", port: int = 7860, open_browser: bool = True) -> None:
    """Launch the Lucid2 local web GUI and optionally open it in the default browser."""
    srv = Lucid2GuiServer(host=host, port=port)
    print(f"Lucid2 GUI running at {srv.url}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(srv.url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Lucid2 GUI...", flush=True)
        srv.close()
