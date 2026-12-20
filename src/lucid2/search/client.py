"""Thread-safe llama-server HTTP client, preflight LoRA verification, and KL noise-floor measurement."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, TypeVar

from lucid2.eval.metrics import extract_first_token_dist, first_token_kl, mean_kl

T = TypeVar("T")
R = TypeVar("R")


class LlamaServerClient:
    """Zero-dependency HTTP client for `llama-server` `/completion` and `/health` endpoints."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        *,
        timeout: int = 900,
        max_retries: int = 5,
        retry_delay: float = 3.0,
        special_tokens: bool = False,
        has_adapters_loaded: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.special_tokens = special_tokens
        self.has_adapters_loaded = has_adapters_loaded

    def health(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.base_url}/health", method="GET")
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status == 200
        except Exception:
            return False

    def complete(
        self,
        prompt: str,
        *,
        lora: Optional[List[Dict[str, Any]]] = None,
        n_predict: int = 48,
        n_probs: int = 0,
        temperature: float = 0.0,
        top_k: int = 1,
        cache_prompt: bool = False,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "prompt": prompt,
            "n_predict": int(n_predict),
            "temperature": float(temperature),
            "top_k": int(top_k),
            "cache_prompt": bool(cache_prompt),
            "n_probs": int(n_probs),
            "special": bool(self.special_tokens),
        }
        # Crucial llama-server invariant: when adapters are loaded with --lora-init-without-apply,
        # sending an empty list or omitting `lora` can fall back to load-time scales (1.0).
        # Explicitly passing [{"id": 0, "scale": 0.0}] guarantees a clean unedited baseline.
        if self.has_adapters_loaded:
            body["lora"] = lora if lora else [{"id": 0, "scale": 0.0}]
        elif lora:
            body["lora"] = lora

        payload = json.dumps(body).encode("utf-8")
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                req = urllib.request.Request(
                    f"{self.base_url}/completion",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except Exception as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(self.retry_delay * (attempt + 1))
        raise RuntimeError(f"llama-server unreachable at {self.base_url} after {self.max_retries} attempts: {last_err}")

    def run_batch(self, fn: Callable[[T], R], items: Sequence[T], workers: int = 16) -> List[R]:
        if not items:
            return []
        if workers <= 1 or len(items) == 1:
            return [fn(x) for x in items]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(fn, items))

    def complete_many(
        self,
        prompts: Sequence[str],
        *,
        lora: Optional[List[Dict[str, Any]]] = None,
        n_predict: int = 48,
        n_probs: int = 0,
        temperature: float = 0.0,
        top_k: int = 1,
        workers: int = 16,
    ) -> List[Dict[str, Any]]:
        return self.run_batch(
            lambda p: self.complete(
                p,
                lora=lora,
                n_predict=n_predict,
                n_probs=n_probs,
                temperature=temperature,
                top_k=top_k,
            ),
            prompts,
            workers=workers,
        )


@dataclass
class ComponentPreflightResult:
    component: str
    n_adapters: int
    kl_shift: float
    active: bool


def preflight_check_lora_routing(
    client: LlamaServerClient,
    adapters: Sequence[Mapping[str, Any]],
    probe_prompts: Sequence[str],
    *,
    test_scale: float = 2.0,
    top_k: int = 40,
    min_kl_threshold: float = 1e-4,
    workers: int = 8,
) -> List[ComponentPreflightResult]:
    """Verify every component's LoRA adapters actually affect logits in llama-server.

    Catches silent LoRA no-ops (like bailingmoe3 / glm5-next raw `ggml_mul_mat` bugs)
    BEFORE spending GPU hours on an Optuna search!
    """
    base_dists = [
        extract_first_token_dist(r)
        for r in client.complete_many(probe_prompts, lora=[], n_predict=1, n_probs=top_k, workers=workers)
    ]
    comps = sorted({str(a["comp"]) for a in adapters})
    results: List[ComponentPreflightResult] = []
    for comp in comps:
        comp_lora = [
            {"id": int(a.get("id", i)), "scale": float(test_scale)}
            for i, a in enumerate(adapters)
            if str(a["comp"]) == comp and int(a["cand"]) == 0
        ]
        mod_dists = [
            extract_first_token_dist(r)
            for r in client.complete_many(probe_prompts, lora=comp_lora, n_predict=1, n_probs=top_k, workers=workers)
        ]
        shift = mean_kl(base_dists, mod_dists)
        results.append(ComponentPreflightResult(
            component=comp,
            n_adapters=len(comp_lora),
            kl_shift=shift,
            active=shift >= min_kl_threshold,
        ))
    return results


def measure_kl_noise_floor(
    client: LlamaServerClient,
    prompts: Sequence[str],
    *,
    top_k: int = 40,
    workers: int = 16,
    lora: Optional[List[Dict[str, Any]]] = None,
) -> float:
    """Measure batched-inference KL noise floor by evaluating the same prompts twice."""
    d1 = [
        extract_first_token_dist(r)
        for r in client.complete_many(prompts, lora=lora or [], n_predict=1, n_probs=top_k, workers=workers)
    ]
    d2 = [
        extract_first_token_dist(r)
        for r in client.complete_many(prompts, lora=lora or [], n_predict=1, n_probs=top_k, workers=workers)
    ]
    return mean_kl(d1, d2)


def resolve_gguf_entrypoint(gguf_path: str | Path) -> Path:
    """Resolve a single GGUF file or the first shard (`-00001-of-`) in a directory."""
    p = Path(gguf_path)
    if p.is_file():
        return p
    if not p.is_dir():
        raise FileNotFoundError(f"GGUF path not found: {p}")
    first_shards = sorted(p.glob("*-00001-of-*.gguf"))
    if first_shards:
        return first_shards[0]
    ggufs = sorted(p.glob("*.gguf"))
    if ggufs:
        return ggufs[0]
    raise FileNotFoundError(f"No .gguf files found in {p}")


class ManagedLlamaServer:
    """Context manager that launches `llama-server` with all adapters loaded and shuts it down cleanly."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        adapters_dir: Optional[str | Path] = None,
        binary: str | Path = "llama-server",
        host: str = "127.0.0.1",
        port: int = 8080,
        n_gpu_layers: int = 999,
        ctx_size: int = 65536,
        parallel: int = 32,
        batch_size: int = 2048,
        ubatch_size: int = 512,
        tensor_split: Optional[str] = None,
        log_path: Optional[str | Path] = None,
        startup_timeout: float = 600.0,
        special_tokens: bool = False,
        extra_args: Optional[Sequence[str]] = None,
    ) -> None:
        self.model_file = resolve_gguf_entrypoint(model_path)
        self.adapters_dir = Path(adapters_dir) if adapters_dir is not None else None
        self.binary = str(binary)
        self.host = host
        self.port = int(port)
        self.n_gpu_layers = int(n_gpu_layers)
        self.ctx_size = int(ctx_size)
        self.parallel = int(parallel)
        self.batch_size = int(batch_size)
        self.ubatch_size = int(ubatch_size)
        self.tensor_split = tensor_split
        self.log_path = Path(log_path) if log_path is not None else None
        self.startup_timeout = float(startup_timeout)
        self.special_tokens = special_tokens
        self.extra_args = list(extra_args or [])
        self._proc: Optional[subprocess.Popen[Any]] = None
        self._log_fh: Optional[Any] = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def build_command(self) -> List[str]:
        cmd = [
            self.binary,
            "-m", str(self.model_file),
            "-ngl", str(self.n_gpu_layers),
            "-sm", "layer",
            "-c", str(self.ctx_size),
            "--parallel", str(self.parallel),
            "-b", str(self.batch_size),
            "-ub", str(self.ubatch_size),
            "-cram", "0",
            "--host", self.host,
            "--port", str(self.port),
        ]
        if self.tensor_split:
            cmd.extend(["-ts", self.tensor_split])

        if self.adapters_dir is not None:
            ix_path = self.adapters_dir / "index.json"
            if ix_path.exists():
                entries = json.loads(ix_path.read_text(encoding="utf-8"))
                if entries:
                    # llama-server assigns adapter IDs in --lora flag order, matching index.json order
                    cmd.append("--lora-init-without-apply")
                    for entry in entries:
                        cmd.extend(["--lora", str(self.adapters_dir / entry["file"])])

        cmd.extend(self.extra_args)
        return cmd

    def start(self) -> LlamaServerClient:
        cmd = self.build_command()
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fh = self.log_path.open("wb")
            out_stream: Any = self._log_fh
        else:
            out_stream = subprocess.DEVNULL

        self._proc = subprocess.Popen(
            cmd,
            stdout=out_stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        has_adapters = self.adapters_dir is not None and (self.adapters_dir / "index.json").exists()
        client = LlamaServerClient(
            self.url,
            special_tokens=self.special_tokens,
            has_adapters_loaded=has_adapters,
        )

        deadline = time.time() + self.startup_timeout
        while time.time() < deadline:
            if self._proc.poll() is not None:
                tail = self._tail_log()
                self.stop()
                raise RuntimeError(
                    f"llama-server exited early (rc={self._proc.returncode})."
                    + (f"\nLast log lines:\n{tail}" if tail else "")
                )
            if client.health():
                return client
            time.sleep(2.0)

        tail = self._tail_log()
        self.stop()
        raise TimeoutError(
            f"llama-server did not become healthy at {self.url} within {self.startup_timeout:.0f}s."
            + (f"\nLast log lines:\n{tail}" if tail else "")
        )

    def _tail_log(self, lines: int = 30) -> str:
        if self.log_path is None or not self.log_path.exists():
            return ""
        text = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(text[-lines:])

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                os.killpg(self._proc.pid, signal.SIGTERM)
                self._proc.wait(timeout=15)
            except Exception:
                try:
                    os.killpg(self._proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        if self._log_fh is not None:
            self._log_fh.close()
            self._log_fh = None

    def __enter__(self) -> LlamaServerClient:
        return self.start()

    def __exit__(self, *_exc: Any) -> None:
        self.stop()
