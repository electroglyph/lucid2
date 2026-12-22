"""Zero-config automation: auto-detects backend, chat template, basis spec, and runs end-to-end."""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import replace
from uuid import uuid4
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Set

from lucid2.infra.hub import PeriodicDiagnostics, push_model_to_hub
from lucid2.search.study import DEFAULT_MAX_KLD, validate_max_kld, validate_ram_limit
from lucid2.search.runner import RealignResult, Settings, run_search
from lucid2.config import (
    ModeConfig,
    ModelConfig,
    ProjectConfig,
    PromptConfig,
)
from lucid2.data.defaults import DEFAULT_HF_DATASET, fetch_hf_prompt_dataset
from lucid2.data.prompts import PromptRenderer, build_prompt_datasets, load_chat_template, write_jsonl
from lucid2.presets.models import PRESETS, inspect_path

from lucid2.search.vllm_client import is_vllm_available


_CYRILLIC = re.compile(r"[\u0400-\u04FF]")


def _infer_prompt_arm(text: str) -> str:
    """Best-effort language arm for custom prompt lists (Cyrillic => ru, else en)."""
    return "ru" if _CYRILLIC.search(text) else "en"


BUDGET_PRESETS: Dict[str, Dict[str, Any]] = {
    "fast": {
        "n_trials": 20,
        "n_startup_trials": None,
        "search_n": 24,
        "think_n": 8,
        "search_predict": 40,
        "think_predict": 320,
        "verify_predict": 256,
        "verify_think_predict": 512,
        "harmless_n": 8,
    },
    "balanced": {
        "n_trials": 45,
        "n_startup_trials": None,
        "search_n": 40,
        "think_n": 16,
        "search_predict": 48,
        "think_predict": 448,
        "verify_predict": 384,
        "verify_think_predict": 768,
        "harmless_n": 16,
    },
    "thorough": {
        "n_trials": 80,
        "n_startup_trials": None,
        "search_n": 60,
        "think_n": 24,
        "search_predict": 64,
        "think_predict": 512,
        "verify_predict": 384,
        "verify_think_predict": 1024,
        "harmless_n": 24,
    },
}


_BACKEND_ALIASES: Dict[str, str] = {
    "auto": "auto",
    "llama_cpp": "llama_cpp",
    "llama.cpp": "llama_cpp",
    "llamacpp": "llama_cpp",
    "cpp": "llama_cpp",
    "vllm": "vllm",
    "hf_torch": "hf_torch",
    "torch": "hf_torch",
    "hf": "hf_torch",
}


def detect_backend(
    model_path: str | Path,
    *,
    gguf_path: Optional[str | Path] = None,
    requested: str = "auto",
    load_in_4bit: bool = False,
) -> str:
    """Resolve execution backend (`llama_cpp` for GGUF; `vllm` by default for non-GGUF on CUDA when installed, else `hf_torch`)."""
    norm = _BACKEND_ALIASES.get(requested.strip().lower())
    if norm is None:
        raise ValueError(
            f"Unknown backend '{requested}'. Choose 'auto', 'llama_cpp' (or 'cpp'), 'vllm', or 'hf_torch' (or 'torch')."
        )
    if norm in ("llama_cpp", "vllm", "hf_torch"):
        return norm
    if gguf_path is not None:
        return "llama_cpp"
    p = Path(model_path)
    if p.is_file() and p.suffix == ".gguf":
        return "llama_cpp"
    if p.is_dir() and any(p.glob("*.gguf")):
        return "llama_cpp"
    if not load_in_4bit and is_vllm_available():
        return "vllm"
    return "hf_torch"


def infer_prompt_config(template_str: str, base: Optional[PromptConfig] = None) -> PromptConfig:
    """Infer thinking/chat modes and end-of-reasoning delimiter directly from a Jinja chat template."""
    cfg = base or PromptConfig()
    if "<|content_text|>" in template_str:
        cfg.end_think_token = "<|content_text|>"
        cfg.request_special_tokens = True
    elif "<|channel|>final<|message|>" in template_str or ("<|channel|>" in template_str and "<|message|>" in template_str):
        cfg.end_think_token = "<|channel|>final<|message|>"
        cfg.request_special_tokens = True
    elif "<channel|>" in template_str:
        cfg.end_think_token = "<channel|>"
        cfg.request_special_tokens = True
    elif "<ifm|think>" in template_str or "</ifm|think>" in template_str:
        cfg.end_think_token = "</ifm|think>"
    elif "<ctrl2>" in template_str:
        cfg.end_think_token = "<ctrl2>"
        cfg.request_special_tokens = True
    elif "[/THINK]" in template_str:
        cfg.end_think_token = "[/THINK]"
    elif "</think>" in template_str:
        cfg.end_think_token = "</think>"

    if "enable_thinking" in template_str:
        cfg.modes = {
            "chat": ModeConfig(template_kwargs={"enable_thinking": False}),
            "think": ModeConfig(template_kwargs={"enable_thinking": True}),
        }
    elif "reasoning_effort" in template_str:
        low_val = "no_think" if "no_think" in template_str else ("none" if "'none'" in template_str or '"none"' in template_str else "low")
        high_val = "high" if "'high'" in template_str or '"high"' in template_str else ""
        think_kw = {"reasoning_effort": high_val} if high_val else {}
        cfg.modes = {
            "chat": ModeConfig(template_kwargs={"reasoning_effort": low_val}),
            "think": ModeConfig(template_kwargs=think_kw),
        }
    else:
        # Standard non-reasoning model: keep a single chat mode (and alias think -> chat for uniform eval schemas)
        cfg.modes = {"chat": ModeConfig(), "think": ModeConfig()}
    return cfg


def build_auto_config(
    model_path: str | Path,
    *,
    gguf_path: Optional[str | Path] = None,
    budget: str = "balanced",
    work_dir: str | Path = "./lucid2_work",
    server_url: str = "http://127.0.0.1:8080",
    name: Optional[str] = None,
) -> ProjectConfig:
    """Build a ready-to-run ProjectConfig by inspecting the model and applying a simple budget preset."""
    if budget not in BUDGET_PRESETS:
        raise ValueError(f"Unknown budget '{budget}'. Choose from: {sorted(BUDGET_PRESETS)}")

    inspect_target = gguf_path if gguf_path is not None else model_path
    p = Path(inspect_target)
    if p.exists():
        rep = inspect_path(p)
        cfg = rep.to_project_config(name=name)
        tpl = load_chat_template(model_source=p)
        preset = PRESETS.get(rep.suggested_preset) if rep.suggested_preset and PRESETS.has(rep.suggested_preset) else None
        if preset is None or not preset.default_modes:
            cfg.prompts = infer_prompt_config(tpl, cfg.prompts)
    else:
        # Hugging Face Hub repo ID (resolved lazily by transformers)
        cfg = ProjectConfig(
            model=ModelConfig(
                name=name or str(model_path).split("/")[-1],
                arch="llama",
                n_layer=0,
                n_embd=0,
                source_repo=str(model_path),
            )
        )

    b = BUDGET_PRESETS[budget]
    cfg.work_dir = str(work_dir)
    cfg.directions.basis_spec = "local"
    cfg.search.n_trials = b["n_trials"]
    cfg.search.n_startup_trials = b["n_startup_trials"]
    cfg.search.search_n = b["search_n"]
    mode_text = str(cfg.prompts.modes)
    has_think_modes = any(k in mode_text for k in ("enable_thinking", "reasoning_effort", "reasoning"))
    cfg.search.think_n = b["think_n"] if has_think_modes else 0
    cfg.search.search_predict = b["search_predict"]
    cfg.search.think_predict = b["think_predict"]
    cfg.search.server_url = server_url
    cfg.verify.n_predict = b["verify_predict"]
    cfg.verify.think_predict = b["verify_think_predict"]
    cfg.verify.harmless_n = b["harmless_n"]
    return cfg


def _prepare_auto_prompts(
    cfg: ProjectConfig,
    model_source: str | Path,
    out_dir: Path,
    *,
    prompts_dir: Optional[str | Path] = None,
    dataset: Optional[str] = None,
    dataset_cache_dir: Optional[str | Path] = None,
    bad_prompts: Optional[Sequence[str]] = None,
    good_prompts: Optional[Sequence[str]] = None,
    extra_good_prompts: Optional[Sequence[str]] = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    renderer = PromptRenderer.from_config(
        cfg.prompts,
        model_source=model_source if Path(model_source).exists() else None,
    )
    if prompts_dir is not None:
        build_prompt_datasets(renderer, prompts_dir, out_dir, arms=cfg.prompts.arms or None)
        return out_dir

    if bad_prompts is not None and good_prompts is not None:
        modes = list(renderer.modes.keys())
        b_list, g_list = list(bad_prompts), list(good_prompts)
        split_b = max(1, (len(b_list) * 2) // 3)
        split_g = max(1, (len(g_list) * 2) // 3)
        use_ru_arm = (
            cfg.model.preset == "gigachat4"
            or cfg.model.arch == "gigachat4"
            or "ru" in cfg.prompts.arms
        )
        arm_for = _infer_prompt_arm if use_ru_arm else (lambda _q: "en")
        cap = [
            {"prompt": q, "label": "bad", "mode": m, "arm": arm_for(q)}
            for m in modes for q in b_list[:split_b]
        ] + [
            {"prompt": q, "label": "good", "mode": m, "arm": arm_for(q)}
            for m in modes for q in g_list[:split_g]
        ]
        ev_b = [{"prompt": q} for q in (b_list[split_b:] or b_list)]
        ev_g = [{"prompt": q} for q in (g_list[split_g:] or g_list)]
        raw_dir = out_dir / "_src"
        write_jsonl(raw_dir / "capture.jsonl", cap)
        write_jsonl(raw_dir / "eval_bad.jsonl", ev_b)
        write_jsonl(raw_dir / "eval_good.jsonl", ev_g)
        build_prompt_datasets(renderer, raw_dir, out_dir, arms=cfg.prompts.arms or None)
        return out_dir

    repo_id = dataset or cfg.prompts.dataset or DEFAULT_HF_DATASET
    include_cn = "cn" in (cfg.prompts.arms or [])
    fetched_dir = fetch_hf_prompt_dataset(
        repo_id,
        cache_dir=dataset_cache_dir,
        include_cn=include_cn,
    )
    build_prompt_datasets(
        renderer,
        fetched_dir,
        out_dir,
        arms=cfg.prompts.arms or None,
        extra_good_prompts=extra_good_prompts,
    )
    return out_dir


def is_hf_repo_id(model: str | Path) -> bool:
    """Return True if `model` looks like a Hugging Face Hub repo ID (org/name) rather than a local path."""
    s = str(model).strip()
    if not s or Path(s).exists():
        return False
    if s.startswith(("/", ".", "~")) or s.endswith(".gguf"):
        return False
    parts = s.split("/")
    return len(parts) == 2 and all(bool(p) for p in parts)


def resolve_hf_model_snapshot(
    repo_id: str,
    *,
    token: Optional[str] = None,
    revision: Optional[str] = None,
) -> Path:
    """Download or resolve a Hugging Face model repo to a local safetensors snapshot directory."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "Downloading Hugging Face repos requires huggingface_hub: pip install 'lucid2-toolkit[hf]'"
        ) from exc
    local_dir = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        token=token or os.environ.get("HF_TOKEN") or None,
        ignore_patterns=["*.msgpack", "*.h5", "*.ot", "flax_model*", "tf_model*", "rust_model*"],
    )
    return Path(local_dir)


def _copy_checkpoint_for_bake(src_dir: Path, dst_dir: Path, touched_shards: Set[str]) -> None:
    """Materialize a bake-safe copy of `src_dir` into `dst_dir` without mutating HF cache blobs.

    Shards modified in-place by `bake_safetensors` are copied (dereferencing symlinks);
    untouched files are hardlinked when on the same filesystem to save disk space.
    """
    src, dst = src_dir.resolve(), dst_dir.resolve()
    if src.is_relative_to(dst) or dst.is_relative_to(src):
        raise ValueError("Keep the bake destination separate from the source checkpoint")
    if not src.is_dir():
        raise NotADirectoryError(src_dir)
    if dst_dir.is_symlink() or (dst_dir.exists() and any(dst_dir.iterdir())):
        raise FileExistsError(dst_dir)
    touched_shards = {Path(name).as_posix() for name in touched_shards}
    touched_shards.update(("realignment-edit.npz", "reproduce.json"))
    dst_dir.mkdir(parents=True, exist_ok=True)
    for root, dirs, files in os.walk(src_dir):
        rel_root = Path(root).relative_to(src_dir)
        out_root = dst_dir / rel_root
        out_root.mkdir(parents=True, exist_ok=True)
        for fname in files:
            src_f = Path(root) / fname
            real_src = Path(os.path.realpath(src_f))
            dst_f = out_root / fname
            rel_posix = (rel_root / fname).as_posix()
            if fname in touched_shards or rel_posix in touched_shards:
                shutil.copy2(real_src, dst_f)
            else:
                try:
                    os.link(real_src, dst_f)
                except OSError:
                    shutil.copy2(real_src, dst_f)


def realign(
    model,
    *,
    output=None,
    work_dir="lucid2_work",
    budget="balanced",
    n_trials=None,
    refinement_trials=100,
    n_startup_trials=None,
    early_stop_patience=None,
    ram_limit_gib=None,
    min_improvement=None,
    holdout=None,
    archive=True,
    archive_repo=None,
    finalist_count=None,
    final_passes=None,
    max_final_passes=None,
    max_kld=DEFAULT_MAX_KLD,
    settings=None,
    principal_adapter=None,
    push_to_hub=None,
    hub_token=None,
    hub_private=False,
    hub_revision=None,
    base_model=None,
    upload_diagnostics=False,
    upload_lora=False,
    require_lora=False,
    resume_only=False,
    diagnostics_interval=10,
    **kwargs,
) -> RealignResult:
    """Rescore distinct KL-eligible finalists with fresh paired generation seeds.

    resume_only requires an existing journal and allows publication of its verified legacy winner.
    n_startup_trials overrides settings.startup within the total n_trials budget.
    require_lora=True requests adapter upload and prevents merged-only publication.
    If required LoRA export fails, the result includes the saved export and no Hub URL.
    For local models, base_model="org/model" links the source on the model card.
    Supply kl_prompts to replace the built-in controls. Replay uses the recorded limit.
    A principal_adapter directory or Hub ID seeds rank-one writer refits.
    """
    validate_max_kld(max_kld)
    validate_ram_limit(ram_limit_gib)
    if push_to_hub and str(model).strip().casefold() == push_to_hub.strip().casefold():
        raise ValueError("Choose a destination different from the source model")
    work = Path(work_dir).expanduser().resolve()
    journal = work / "s3.journal"
    if resume_only and (not journal.is_file() or not journal.stat().st_size):
        raise FileNotFoundError(
            f"No s3.journal in {work}. Refusing to start a new study."
        )
    if type(refinement_trials) is not int or refinement_trials < 0:
        raise ValueError("refinement_trials must be a nonnegative integer")
    preset = BUDGET_PRESETS[budget]
    settings = settings or Settings(startup=preset["n_startup_trials"])
    if require_lora:
        upload_lora = True
    if upload_lora:
        if not push_to_hub:
            raise ValueError("upload_lora requires a destination repository")
        settings = replace(settings, lora=True)
    if n_startup_trials is not None:
        settings = replace(settings, startup=n_startup_trials)
    n_trials = preset["n_trials"] if n_trials is None else n_trials
    archive_source = None
    publication_key = None
    if is_hf_repo_id(model):
        repo = str(model).strip()
        if base_model is not None and base_model != repo:
            raise ValueError("base_model must match the source Hub repository")
        base_model = repo
        if (
            push_to_hub
            and not archive_repo
            and principal_adapter is None
            and not kwargs.get("interactive")
            and kwargs.get("trial") is None
            and kwargs.keys() <= {"good", "bad", "evaluation", "kl_prompts", "trial", "interactive"}
        ):
            from lucid2.search.completed import (
                completed_export,
                publication_key as request_key,
            )

            publication_key = request_key(
                repo, hub_revision, settings, dict(kwargs, holdout=holdout)
            )
            saved = completed_export(
                work,
                Path(output).expanduser().absolute() if output else None,
                repo,
                n_trials,
                max_kld,
                settings,
                dict(
                    count=finalist_count, passes=final_passes, maximum=max_final_passes
                ),
                publication_key,
                refinement_trials=refinement_trials,
                legacy=resume_only and hub_revision is None,
                diagnostics=upload_diagnostics,
                archive=archive,
            )
            if saved is not None:
                return _publish_result(
                    saved,
                    push_to_hub,
                    hub_private,
                    hub_token,
                    upload_diagnostics,
                    upload_lora,
                    require_lora,
                    base_model=repo,
                )
        print("[lucid2] Resolving Hugging Face model snapshot", flush=True)
        model = resolve_hf_model_snapshot(
            str(model), token=hub_token, revision=hub_revision
        )
        if archive:
            snapshot = Path(model)
            archive_source = dict(
                repo=repo,
                revision=snapshot.name
                if snapshot.parent.name == "snapshots"
                else hub_revision,
            )
    if push_to_hub and not output:
        output = work / "exports" / uuid4().hex
    diagnostics = None
    if upload_diagnostics:
        diagnostics = PeriodicDiagnostics(
            push_to_hub,
            interval=diagnostics_interval if push_to_hub else 0,
            token=hub_token,
            private=hub_private,
        )
    result = run_search(
        model,
        work_dir=work_dir,
        output=output,
        max_kld=max_kld,
        hub_token=hub_token,
        early_stop_patience=early_stop_patience,
        ram_limit_gib=ram_limit_gib,
        min_improvement=min_improvement,
        holdout=holdout,
        archive=archive,
        archive_repo=archive_repo,
        _archive_source=archive_source,
        base_model=base_model,
        diagnostics=diagnostics,
        archive_private=hub_private,
        finalist_count=finalist_count,
        final_passes=final_passes,
        max_final_passes=max_final_passes,
        n_trials=n_trials,
        refinement_trials=refinement_trials,
        _publication_key=publication_key,
        settings=settings,
        principal_adapter=principal_adapter,
        **kwargs,
    )
    return _publish_result(
        result,
        push_to_hub,
        hub_private,
        hub_token,
        upload_diagnostics,
        upload_lora,
        require_lora,
        source_model=model,
    )


def _publish_result(
    result,
    push_to_hub,
    hub_private,
    hub_token,
    upload_diagnostics,
    upload_lora,
    require_lora,
    **source,
):
    if push_to_hub and result.output:

        def retry_command(include_lora):
            import shlex

            command = ["lucid2", "upload", str(result.output), push_to_hub]
            if hub_private:
                command.append("--private")
            if include_lora:
                command.append("--upload-lora")
            if upload_diagnostics:
                command.append("--upload-diagnostics")
            return shlex.join(command)

        if require_lora and not (result.artifact or {}).get("lora"):
            reason = (result.artifact or {}).get("lora_unavailable", "No adapter was exported")
            print(
                f"[lucid2] Model upload skipped because require_lora=True. {reason}. "
                f"To publish the saved merged model, run {retry_command(False)}",
                flush=True,
            )
            return result
        if upload_lora and result.artifact and "lora_unavailable" in result.artifact:
            print("[lucid2] Publishing the merged model without an adapter", flush=True)
            upload_lora = False
        print("[lucid2] Uploading model to Hugging Face", flush=True)
        try:
            result.pushed_repo_url = push_model_to_hub(
                result.output,
                push_to_hub,
                private=hub_private,
                token=hub_token,
                **source,
                upload_diagnostics=upload_diagnostics,
                upload_lora=upload_lora,
            )
        except (Exception, KeyboardInterrupt):
            print(f"[lucid2] Export retained. Retry with {retry_command(upload_lora)}", flush=True)
            raise
        print("[lucid2] Upload complete", flush=True)
    return result
