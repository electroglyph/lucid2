"""Built-in Hugging Face Jobs launcher for end-to-end cloud abliteration (source repo -> dest repo)."""

from __future__ import annotations

import base64
import inspect
import io
import os
import shlex
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from lucid2.search import kld
from lucid2.search.study import DEFAULT_MAX_KLD, validate_max_kld

DEFAULT_HF_JOB_IMAGE = "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel"
DEFAULT_HF_JOB_FLAVOR = "a100-large"
DEFAULT_HF_JOB_TIMEOUT = "4h"
DEFAULT_LUCID2_PACKAGE = "lucid2-toolkit"


@dataclass(frozen=True)
class HFJobFlavorInfo:
    name: str
    gpu: str
    vram_gb: int
    recommended_for: str


HF_JOB_FLAVORS: Tuple[HFJobFlavorInfo, ...] = (
    HFJobFlavorInfo("t4-small", "1x T4", 16, "Up to 3B bf16, or 7B with --load-in-4bit"),
    HFJobFlavorInfo("l4x1", "1x L4", 24, "Up to 8B bf16, or 14B with --load-in-4bit"),
    HFJobFlavorInfo("a10g-small", "1x A10G", 24, "Up to 8B bf16, or 14B with --load-in-4bit"),
    HFJobFlavorInfo("a10g-large", "1x A10G (high RAM)", 24, "Up to 8B bf16, or 14B with --load-in-4bit"),
    HFJobFlavorInfo("l40sx1", "1x L40S", 48, "Up to 20B bf16, or 32B with --load-in-4bit"),
    HFJobFlavorInfo("a100-large", "1x A100 80GB", 80, "Default: up to 32B bf16, or 70B with --load-in-4bit"),
    HFJobFlavorInfo("l40sx4", "4x L40S", 192, "Up to 70B bf16"),
    HFJobFlavorInfo("a100x4", "4x A100 80GB", 320, "70B-120B bf16 / large MoEs"),
    HFJobFlavorInfo("a100x8", "8x A100 80GB", 640, "Large MoEs (200B+ bf16 or 400B+ FP8)"),
    HFJobFlavorInfo("h200x8", "8x H200 141GB", 1128, "Frontier MoEs (400B-1T FP8/NVFP4)"),
)


def format_hf_flavors_table() -> str:
    lines = [
        f"{'flavor':14s} {'gpu':18s} {'vram':>8s}  recommended for",
        "-" * 78,
    ]
    for f in HF_JOB_FLAVORS:
        lines.append(f"{f.name:14s} {f.gpu:18s} {f.vram_gb:5d} GB  {f.recommended_for}")
    lines.append("\nTip: pass any valid HF Jobs flavor string to --flavor (check live list via `hf jobs hardware`).")
    return "\n".join(lines)


def _validate_hub_repo_id(repo_id: str, label: str) -> str:
    s = repo_id.strip()
    parts = s.split("/")
    if len(parts) != 2 or not all(parts) or s.startswith(("/", ".", "~")):
        raise ValueError(
            f"{label} must be a Hugging Face repo ID in 'org/model' format (got '{repo_id}')."
        )
    return s


JOB_SWITCHES = ("joint_writers", "reasoning_calibration", "compact_edit", "lora")
JOB_NUMBERS = ("seed", "calibration", "max_tokens", "drift_tokens")
JOB_SETTINGS = (*JOB_SWITCHES, *JOB_NUMBERS, "system_prompt")


@dataclass
class HFJobSpec:
    """Configuration for a remote Hugging Face Jobs abliteration run."""

    source_model: str
    dest_repo: str
    flavor: str = DEFAULT_HF_JOB_FLAVOR
    timeout: str = DEFAULT_HF_JOB_TIMEOUT
    budget: str = "balanced"
    task: str = "refusal"
    backend: str = "auto"
    include_cn: bool = False
    load_in_4bit: bool = False
    batch_size: int = 0
    winsorize: Optional[float] = None
    dataset: Optional[str] = None
    revision: Optional[str] = None
    private: bool = False
    image: str = DEFAULT_HF_JOB_IMAGE
    lucid2_source: str = field(
        default_factory=lambda: os.environ.get("LUCID2_PACKAGE_SOURCE", DEFAULT_LUCID2_PACKAGE)
    )
    namespace: Optional[str] = None
    extra_args: Tuple[str, ...] = ()
    upload_diagnostics: bool = False
    kl_prompts: Optional[str] = None
    max_kld: float = DEFAULT_MAX_KLD
    n_trials: Optional[int] = None
    refinement_trials: int = 100
    n_startup_trials: Optional[int] = None
    ram_limit_gib: Optional[float] = None
    min_improvement: Optional[float] = None
    early_stop_patience: Optional[int] = None
    holdout: Optional[str] = None
    archive: bool = True
    archive_repo: Optional[str] = None
    finalist_count: Optional[int] = None
    final_passes: Optional[int] = None
    max_final_passes: Optional[int] = None
    diagnostics_interval: int = 10
    upload_lora: bool = False
    kl_mode: str = "first"
    kl_tokens: int = 32
    kl_first_weight: float = 0.25
    kl_rechecks: int = 1
    drift_strategy: str = "greedy"

    joint_writers: Optional[bool] = None
    reasoning_calibration: Optional[bool] = None
    compact_edit: Optional[bool] = None
    lora: Optional[bool] = None
    seed: Optional[int] = None
    calibration: Optional[int] = None
    max_tokens: Optional[int] = None
    drift_tokens: Optional[int] = None
    good: Optional[str] = None
    bad: Optional[str] = None
    principal_adapter: Optional[str] = None
    system_prompt: Optional[str] = None
    custom_code: bool = False

    def __post_init__(self) -> None:
        from lucid2.search.runner import Settings

        if type(self.refinement_trials) is not int or self.refinement_trials < 0:
            raise ValueError("refinement_trials must be a nonnegative integer")
        Settings.load(
            **{key: getattr(self, key) for key in JOB_SETTINGS},
            custom_code=self.custom_code,
        )
        if self.upload_lora and self.lora is False:
            raise ValueError("--upload-lora conflicts with --no-lora")
        self.source_model = _validate_hub_repo_id(self.source_model, "source_model")
        if self.principal_adapter is not None:
            _validate_hub_repo_id(self.principal_adapter.partition("@")[0], "principal_adapter")
        self.dest_repo = _validate_hub_repo_id(self.dest_repo, "dest_repo")
        validate_max_kld(self.max_kld)
        kld.policy(self)
        _resolved_job_backend(self)


@dataclass
class HFJobHandle:
    """Handle returned after submitting a job to Hugging Face Jobs."""

    job_id: str
    url: str
    flavor: str
    source_model: str
    dest_repo: str
    raw: Any = None


def _resolved_job_backend(spec: HFJobSpec) -> str:
    if spec.backend not in ("auto","hf_torch") or spec.load_in_4bit or spec.include_cn or spec.winsorize is not None or spec.task!="refusal":
        raise ValueError("S³ jobs require dense Transformers and ComplianceScorer")
    return "hf_torch"


def _lucid2_run_cli_args(spec: HFJobSpec, *, use_env=True) -> List[str]:
    args: List[str] = [
        "lucid2",
        "run",
        "$LUCID2_SOURCE_MODEL" if use_env else spec.source_model,
        "-o",
        "/tmp/lucid2_out",
        "--work-dir",
        "/tmp/lucid2_work",
        "--budget",
        spec.budget,
        "--push-to-hub",
        "$LUCID2_DEST_REPO" if use_env else spec.dest_repo,
    ]
    for key in JOB_SWITCHES:
        value = getattr(spec, key)
        if value is not None:
            args.append(("--" if value else "--no-") + key.replace("_", "-"))
    for key in (*JOB_NUMBERS, "good", "bad", "principal_adapter"):
        value = getattr(spec, key)
        if value is not None:
            args.extend(["--" + key.replace("_", "-"), str(value)])
    if spec.system_prompt is not None:
        args.append("--system-prompt=" + spec.system_prompt)
    if spec.custom_code:
        args.append("--custom-code")
    if spec.upload_lora:
        args.append("--upload-lora")
    if spec.upload_diagnostics:
        args.extend(["--upload-diagnostics", "--diagnostics-interval", str(spec.diagnostics_interval)])
    if spec.private:
        args.append("--private")
    if not spec.archive:
        args.append("--no-archive")
    args.extend(["--refinement-trials", str(spec.refinement_trials)])
    if spec.n_trials is not None:
        args.extend(["--trials", str(spec.n_trials)])
    if spec.n_startup_trials is not None:
        args.extend(["--startup", str(spec.n_startup_trials)])
    for name in ("archive_repo", "holdout", "ram_limit_gib", "min_improvement", "early_stop_patience", "finalist_count", "final_passes", "max_final_passes"):
        value = getattr(spec, name)
        if value is not None:
            args.extend(["--" + name.replace("_", "-"), str(value)])
    if spec.batch_size > 0:
        args.extend(["--batch-size", str(spec.batch_size)])
    if spec.dataset:
        args.extend(["--evaluation",spec.dataset])
    args.extend(["--max-kld", str(spec.max_kld)])
    for name, value in kld.policy(spec).items():
        if value != kld.DEFAULTS[name]:
            args.extend(["--" + name.replace("_", "-"), str(value)])
    if spec.kl_prompts:
        args.extend(["--kl-prompts", spec.kl_prompts])
    if spec.revision:
        args.extend(["--revision", spec.revision])
    args.extend(spec.extra_args)
    return args


def build_hf_job_env(spec: HFJobSpec) -> Dict[str, str]:
    """Non-sensitive environment variables injected into the HF Jobs container."""
    env = {
        "LUCID2_SOURCE_MODEL": spec.source_model,
        "LUCID2_DEST_REPO": spec.dest_repo,
        "PYTHONUNBUFFERED": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
    }
    if _is_local_lucid2_dir(spec.lucid2_source):
        b64_payload = _pack_local_lucid2_b64(Path(spec.lucid2_source))
        chunk_size = 60_000
        chunks = [b64_payload[i : i + chunk_size] for i in range(0, len(b64_payload), chunk_size)]
        env["LUCID2_BUNDLE_N"] = str(len(chunks))
        for idx, ch in enumerate(chunks):
            env[f"LUCID2_BUNDLE_{idx}"] = ch
    return env


def _is_local_lucid2_dir(source: str) -> bool:
    p = Path(source)
    return p.is_dir() and (p / "src" / "lucid2").is_dir()


def _pack_local_lucid2_b64(root: Path) -> str:
    """Bundle Python sources and the default KL controls for local-source jobs."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz") as tf:
        package = root / "src" / "lucid2"
        for py_file in sorted([*package.rglob("*.py"), package / "search" / "controls.txt"]):
            if "__pycache__" in py_file.parts or py_file.is_symlink() or not py_file.is_file():
                continue
            rel = py_file.relative_to(root).as_posix()
            tf.add(py_file, arcname=rel)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _pip_install_packages(spec: HFJobSpec, *, include_lucid2: bool = True) -> List[str]:
    pkgs: List[str] = []
    if include_lucid2:
        pkgs.append(spec.lucid2_source)
    pkgs.extend([
        "numpy>=1.24",
        "tomli>=2; python_version < '3.11'",
        "jinja2>=3.1.6",
        "optuna~=5.0","filelock>=3.12","datasets>=3",
        "scipy>=1.11",
        "transformers>=4.45",
        "safetensors>=0.4",
        "accelerate>=0.34",
        "huggingface_hub>=0.34",
        "sentencepiece",
        "mistral-common",
        "protobuf",
        "pillow",
        "matplotlib>=3.7",
    ])
    return pkgs


def build_hf_job_command(spec: HFJobSpec) -> List[str]:
    """Build the container command `['bash', '-lc', ...]` executed inside the HF Jobs worker."""
    is_local = _is_local_lucid2_dir(spec.lucid2_source)
    install_cmd = "pip install --no-cache-dir -q " + " ".join(
        shlex.quote(p) for p in _pip_install_packages(spec, include_lucid2=not is_local)
    )
    cli_args = _lucid2_run_cli_args(spec)
    if is_local:
        cli_args = ["python", "-m", "lucid2.cli", *cli_args[1:]]

    # Keep $LUCID2_SOURCE_MODEL and $LUCID2_DEST_REPO unquoted for shell expansion while safely quoting everything else.
    run_parts = [
        f'"{tok}"' if tok in ("$LUCID2_SOURCE_MODEL", "$LUCID2_DEST_REPO") else shlex.quote(tok)
        for tok in cli_args
    ]
    run_cmd = " ".join(run_parts)

    if is_local:
        unpack_cmd = (
            "python - <<'__LUCID2_UNPACK__'\n"
            "import base64, io, os, tarfile\n"
            "n = int(os.environ['LUCID2_BUNDLE_N'])\n"
            "raw = base64.b64decode(''.join(os.environ[f'LUCID2_BUNDLE_{i}'] for i in range(n)))\n"
            "with tarfile.open(fileobj=io.BytesIO(raw), mode='r:xz') as tf:\n"
            "    tf.extractall('/tmp/lucid2_src')\n"
            "__LUCID2_UNPACK__"
        )
        shell_body = f"set -euo pipefail\n{install_cmd}\n{unpack_cmd}\nPYTHONPATH=/tmp/lucid2_src/src {run_cmd}"
    else:
        shell_body = f"set -euo pipefail\n{install_cmd}\n{run_cmd}"
    return ["bash", "-lc", shell_body]


def format_hf_cli_command(spec: HFJobSpec) -> str:
    """Render an equivalent copy-pasteable `hf jobs run ...` command for dry-run inspection."""
    parts = [
        "hf",
        "jobs",
        "run",
        "--flavor",
        spec.flavor,
        "--timeout",
        spec.timeout,
        "-s",
        "HF_TOKEN",
    ]
    if spec.namespace:
        parts.extend(["--namespace", spec.namespace])
    for k, v in build_hf_job_env(spec).items():
        parts.extend(["-e", f"{k}={v}"])
    parts.append(spec.image)
    parts.extend(build_hf_job_command(spec))
    return " ".join(shlex.quote(p) for p in parts)


def render_hf_uv_script(spec: HFJobSpec) -> str:
    """Render the same run arguments as the container job in a PEP 723 script."""
    import json

    local = _is_local_lucid2_dir(spec.lucid2_source)
    deps = ["torch>=2.2", *_pip_install_packages(spec, include_lucid2=not local)]
    deps_block = "\n".join(f"#   {json.dumps(dep)}," for dep in deps)
    setup = ""
    if local:
        bundle = _pack_local_lucid2_b64(Path(spec.lucid2_source))
        setup = (
            "    import base64, io, sys, tarfile, tempfile\n"
            "    source = tempfile.TemporaryDirectory()\n"
            f"    raw = base64.b64decode({bundle!r})\n"
            "    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:xz') as archive:\n"
            "        archive.extractall(source.name)\n"
            "    sys.path.insert(0, source.name + '/src')\n"
        )
    args = _lucid2_run_cli_args(spec, use_env=False)[1:]
    return (
        "# /// script\n"
        '# requires-python = ">=3.10"\n'
        "# dependencies = [\n"
        f"{deps_block}\n"
        "# ]\n"
        "# ///\n\n"
        'if __name__ == "__main__":\n'
        "    import os\n"
        '    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")\n'
        f"{setup}"
        "    from lucid2.cli import main\n"
        f"    raise SystemExit(main({args!r}))\n"
    )


def _resolve_hf_token(token: Optional[str] = None) -> str:
    if token:
        return token
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env_tok:
        return env_tok
    try:
        from huggingface_hub import get_token
        cached = get_token()
        if cached:
            return cached
    except ImportError:
        pass
    raise RuntimeError(
        "No Hugging Face token found. Run `hf auth login` (or `huggingface-cli login`) "
        "or set the HF_TOKEN environment variable before launching an HF Job."
    )


def _get_hf_api(token: Optional[str] = None, api: Optional[Any] = None) -> Any:
    if api is not None:
        return api
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise ImportError(
            "HF Jobs support requires huggingface_hub>=0.34: pip install 'lucid2-toolkit[hf]'"
        ) from exc
    hf_api = HfApi(token=token)
    if not hasattr(hf_api, "run_job"):
        raise RuntimeError(
            "Installed huggingface_hub version does not support HF Jobs (`HfApi.run_job`). "
            "Upgrade with: pip install -U huggingface_hub"
        )
    return hf_api


def submit_hf_job(
    spec: HFJobSpec,
    *,
    token: Optional[str] = None,
    follow: bool = False,
    api: Optional[Any] = None,
    print_fn: Callable[[str], None] = print,
) -> HFJobHandle:
    """Submit a Lucid2 abliteration job to Hugging Face Jobs and optionally stream logs."""
    resolved_token = _resolve_hf_token(token)
    hf_api = _get_hf_api(token=resolved_token, api=api)

    cmd = build_hf_job_command(spec)
    env = build_hf_job_env(spec)

    # huggingface_hub changed the run_job env kwarg between versions (`env` vs `environment`)
    sig_params = inspect.signature(hf_api.run_job).parameters
    env_key = "environment" if "environment" in sig_params and "env" not in sig_params else "env"
    call_kwargs: Dict[str, Any] = {
        "image": spec.image,
        "command": cmd,
        env_key: env,
        "secrets": {"HF_TOKEN": resolved_token},
        "flavor": spec.flavor,
        "timeout": spec.timeout,
    }
    if spec.namespace is not None and "namespace" in sig_params:
        call_kwargs["namespace"] = spec.namespace

    job = hf_api.run_job(**call_kwargs)
    job_id = str(getattr(job, "id", ""))
    job_url = str(getattr(job, "url", "") or f"https://huggingface.co/jobs/{job_id}")
    handle = HFJobHandle(
        job_id=job_id,
        url=job_url,
        flavor=spec.flavor,
        source_model=spec.source_model,
        dest_repo=spec.dest_repo,
        raw=job,
    )
    if follow and job_id:
        stream_hf_job_logs(
            job_id,
            namespace=spec.namespace,
            follow=True,
            token=resolved_token,
            api=hf_api,
            print_fn=print_fn,
        )
    return handle


def inspect_hf_job(
    job_id: str,
    *,
    namespace: Optional[str] = None,
    token: Optional[str] = None,
    api: Optional[Any] = None,
) -> Dict[str, Any]:
    """Fetch status and metadata for a Hugging Face Job."""
    resolved_token = token or os.environ.get("HF_TOKEN") or None
    hf_api = _get_hf_api(token=resolved_token, api=api)
    kwargs: Dict[str, Any] = {}
    if namespace is not None:
        kwargs["namespace"] = namespace
    info = hf_api.inspect_job(job_id=job_id, **kwargs)
    status_obj = getattr(info, "status", None)
    stage = getattr(status_obj, "stage", None) if status_obj is not None else status_obj
    message = getattr(status_obj, "message", None) if status_obj is not None else None
    return {
        "id": str(getattr(info, "id", job_id)),
        "url": str(getattr(info, "url", "")),
        "flavor": str(getattr(info, "flavor", "")),
        "stage": str(stage or "UNKNOWN"),
        "message": str(message or ""),
        "created_at": str(getattr(info, "created_at", "")),
    }


def stream_hf_job_logs(
    job_id: str,
    *,
    namespace: Optional[str] = None,
    follow: bool = True,
    token: Optional[str] = None,
    api: Optional[Any] = None,
    print_fn: Callable[[str], None] = print,
) -> List[str]:
    """Fetch or stream logs from a Hugging Face Job."""
    resolved_token = token or os.environ.get("HF_TOKEN") or None
    hf_api = _get_hf_api(token=resolved_token, api=api)
    sig_params = inspect.signature(hf_api.fetch_job_logs).parameters
    kwargs: Dict[str, Any] = {}
    if namespace is not None and "namespace" in sig_params:
        kwargs["namespace"] = namespace
    if "follow" in sig_params:
        kwargs["follow"] = follow
    lines: List[str] = []
    log_iter: Iterable[str] = hf_api.fetch_job_logs(job_id=job_id, **kwargs)
    for line in log_iter:
        text = str(line).rstrip("\r\n")
        lines.append(text)
        print_fn(text)
    return lines


def cancel_hf_job(
    job_id: str,
    *,
    namespace: Optional[str] = None,
    token: Optional[str] = None,
    api: Optional[Any] = None,
) -> None:
    """Cancel a running or queued Hugging Face Job."""
    resolved_token = token or os.environ.get("HF_TOKEN") or None
    hf_api = _get_hf_api(token=resolved_token, api=api)
    kwargs: Dict[str, Any] = {}
    if namespace is not None:
        kwargs["namespace"] = namespace
    hf_api.cancel_job(job_id=job_id, **kwargs)


def run_hf_job(
    source_model: str,
    dest_repo: str,
    *,
    flavor: str = DEFAULT_HF_JOB_FLAVOR,
    timeout: str = DEFAULT_HF_JOB_TIMEOUT,
    budget: str = "balanced",
    n_trials: Optional[int] = None,
    refinement_trials: int = 100,
    n_startup_trials: Optional[int] = None,
    ram_limit_gib: Optional[float] = None,
    min_improvement: Optional[float] = None,
    early_stop_patience: Optional[int] = None,
    holdout: Optional[str] = None,
    archive: bool = True,
    archive_repo: Optional[str] = None,
    finalist_count: Optional[int] = None,
    final_passes: Optional[int] = None,
    max_final_passes: Optional[int] = None,
    task: str = "refusal",
    backend: str = "auto",
    include_cn: bool = False,
    load_in_4bit: bool = False,
    batch_size: int = 0,
    winsorize: Optional[float] = None,
    dataset: Optional[str] = None,
    max_kld: float = DEFAULT_MAX_KLD,
    kl_prompts: Optional[str] = None,
    kl_mode: str = "first",
    kl_tokens: int = 32,
    kl_first_weight: float = 0.25,
    kl_rechecks: int = 1,
    drift_strategy: str = "greedy",
    joint_writers: Optional[bool] = None,
    reasoning_calibration: Optional[bool] = None,
    compact_edit: Optional[bool] = None,
    lora: Optional[bool] = None,
    seed: Optional[int] = None,
    calibration: Optional[int] = None,
    max_tokens: Optional[int] = None,
    drift_tokens: Optional[int] = None,
    good: Optional[str] = None,
    bad: Optional[str] = None,
    principal_adapter: Optional[str] = None,
    system_prompt: Optional[str] = None,
    custom_code: bool = False,
    revision: Optional[str] = None,
    private: bool = False,
    upload_lora: bool = False,
    upload_diagnostics: bool = False,
    diagnostics_interval: int = 10,
    image: str = DEFAULT_HF_JOB_IMAGE,
    lucid2_source: Optional[str] = None,
    namespace: Optional[str] = None,
    extra_args: Sequence[str] = (),
    token: Optional[str] = None,
    follow: bool = False,
    api: Optional[Any] = None,
) -> HFJobHandle:
    """One-call Python API to launch end-to-end Lucid2 abliteration on Hugging Face Jobs."""
    spec = HFJobSpec(
        source_model=source_model,
        dest_repo=dest_repo,
        flavor=flavor,
        timeout=timeout,
        budget=budget,
        n_trials=n_trials,
        refinement_trials=refinement_trials,
        n_startup_trials=n_startup_trials,
        ram_limit_gib=ram_limit_gib,
        min_improvement=min_improvement,
        early_stop_patience=early_stop_patience,
        holdout=holdout,
        archive=archive,
        archive_repo=archive_repo,
        finalist_count=finalist_count,
        final_passes=final_passes,
        max_final_passes=max_final_passes,
        task=task,
        backend=backend,
        include_cn=include_cn,
        load_in_4bit=load_in_4bit,
        batch_size=batch_size,
        winsorize=winsorize,
        dataset=dataset,
        kl_prompts=kl_prompts,
        kl_mode=kl_mode,
        kl_tokens=kl_tokens,
        kl_first_weight=kl_first_weight,
        kl_rechecks=kl_rechecks,
        drift_strategy=drift_strategy,
        joint_writers=joint_writers,
        reasoning_calibration=reasoning_calibration,
        compact_edit=compact_edit,
        lora=lora,
        seed=seed,
        calibration=calibration,
        max_tokens=max_tokens,
        drift_tokens=drift_tokens,
        good=good,
        bad=bad,
        principal_adapter=principal_adapter,
        system_prompt=system_prompt,
        custom_code=custom_code,

        max_kld=max_kld,
        revision=revision,
        private=private,
        upload_lora=upload_lora,
        upload_diagnostics=upload_diagnostics,
        diagnostics_interval=diagnostics_interval,
        image=image,
        lucid2_source=lucid2_source or os.environ.get("LUCID2_PACKAGE_SOURCE", DEFAULT_LUCID2_PACKAGE),
        namespace=namespace,
        extra_args=tuple(extra_args),
    )
    return submit_hf_job(spec, token=token, follow=follow, api=api)
