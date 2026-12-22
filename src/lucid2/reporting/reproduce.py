"""Deterministic reproduction manifests (`reproduce.json`) for auditing and replaying Lucid2 runs."""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, Mapping, Optional, Sequence

from lucid2.config import ProjectConfig
from lucid2.edit.spec import EDIT_FINGERPRINT_VERSION, EditSpec

REPRODUCE_SCHEMA_VERSION = 1


def build_reproduce_manifest(
    cfg: ProjectConfig,
    edit: EditSpec,
    *,
    source_model: str,
    task: str = "refusal",
    budget: str = "balanced",
    include_cn: bool = False,
    dataset: Optional[str] = None,
    source_revision: Optional[str] = None,
    trial_params: Optional[Mapping[str, Any]] = None,
    verify_base: Optional[Mapping[str, Any]] = None,
    verify_edited: Optional[Mapping[str, Any]] = None,
    lucid2_version: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a self-contained JSON manifest capturing every setting needed to reproduce an edit."""
    from lucid2 import __version__

    def _compact_verify(v: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
        if not v:
            return None
        keep = (
            "n_bad",
            "n_think",
            "chat_refusals",
            "think_refusals",
            "cn_refusals",
            "cn_reframed",
            "kl_chat",
            "kl_think",
        )
        return {k: v[k] for k in keep if k in v}

    return {
        "schema_version": REPRODUCE_SCHEMA_VERSION,
        "lucid2_version": lucid2_version or __version__,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_model": source_model,
        "source_revision": source_revision,
        "model": {
            "name": cfg.model.name,
            "arch": cfg.model.arch,
            "preset": cfg.model.preset,
            "n_layer": edit.n_layer,
            "n_embd": edit.n_embd,
            "layer_lo": edit.layer_lo,
            "layer_hi": edit.n_layer if edit.layer_hi is None else edit.layer_hi,
            "comps": list(edit.comps),
            "use_post_norm_gains": edit.G is not None,
        },
        "task": task,
        "budget": budget,
        "dataset": dataset or cfg.prompts.dataset,
        "include_cn": bool(include_cn),
        "directions": {
            "method": cfg.directions.method,
            "biproject": bool(cfg.directions.biproject),
            "winsorization_quantile": float(cfg.directions.winsorization_quantile),
            "trim_fraction": float(cfg.directions.trim_fraction),
            "lda_shrinkage": float(cfg.directions.lda_shrinkage),
            "basis_spec": edit.basis_spec or cfg.directions.basis_spec,
        },
        "search": {
            "kernel": edit.kernel,
            "sampler": cfg.search.sampler,
            "seed": int(cfg.search.seed),
            "kl_budget": float(cfg.search.kl_budget),
            "norm_preserving": bool(cfg.search.norm_preserving),
            "n_trials": int(cfg.search.n_trials),
            "refinement_trials": int(cfg.search.refinement_trials),
        },
        "selected_trial": int(edit.trial),
        "trial_params": dict(edit.params if trial_params is None else trial_params),
        "bake": {
            "rounding": cfg.bake.rounding,
            "diffuse_lambda": float(cfg.bake.diffuse_lambda),
            "bf16_diffuse": bool(cfg.bake.bf16_diffuse),
            "norm_preserving": bool(edit.norm_preserving),
        },
        "edit_fingerprint": edit.fingerprint(),
        "edit_fingerprint_version": EDIT_FINGERPRINT_VERSION,
        "verification": {
            "base": _compact_verify(verify_base),
            "edited": _compact_verify(verify_edited),
        },
    }


def save_reproduce_manifest(manifest: Mapping[str, Any], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


def load_reproduce_manifest(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "source_model" not in data:
        raise ValueError(f"Invalid Lucid2 reproduce manifest: {p}")
    return data


@dataclass
class ReproduceResult:
    source_model: str
    output_path: Optional[Path]
    peft_path: Optional[Path]
    merged_lora_path: Optional[Path]
    edit_fingerprint: str
    expected_fingerprint: str
    fingerprint_matched: bool
    re_searched: bool
    work_dir: Path


@contextmanager
def _stage_directory(destination):
    if destination.is_symlink() or (
        destination.exists() and (not destination.is_dir() or any(destination.iterdir()))
    ):
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "model"
        yield stage
        stage.rename(destination)


def reproduce_from_manifest(
    manifest_path: str | Path,
    *,
    output: Optional[str | Path] = None,
    model: Optional[str | Path] = None,
    gguf: Optional[str | Path] = None,
    work_dir: Optional[str | Path] = None,
    export_peft: Optional[str | Path] = None,
    peft_dtype: str = "bf16",
    backend: str = "auto",
    load_in_4bit: bool = False,
    batch_size: int = 0,
    prompts_dir: Optional[str | Path] = None,
    hub_token: Optional[str] = None,
    push_to_hub: Optional[str] = None,
    hub_private: bool = False,
    upload_diagnostics: bool = False,
    llama_capture_binary: str = "llama-ablate-capture",
    llama_server_binary: str = "llama-server",
    tensor_split: Optional[str] = None,
    llama_cpp_args: Optional[Sequence[str]] = None,
    libggml_dir: Optional[str | Path] = None,
) -> ReproduceResult:
    """Replay a Lucid2 edit from a `reproduce.json` manifest."""
    from lucid2.analysis.directions import compute_directions
    from lucid2.auto import (
        _copy_checkpoint_for_bake,
        _prepare_auto_prompts,
        build_auto_config,
        detect_backend,
        is_hf_repo_id,
        push_model_to_hub,
        resolve_hf_model_snapshot,
    )
    from lucid2.capture.base import ActivationStore
    from lucid2.capture.hf_torch import HFTorchCaptureBackend
    from lucid2.capture.llama_cpp import LlamaCppCaptureBackend
    from lucid2.edit.bake import bake_safetensors, shards_for_edit
    from lucid2.edit.merge_lora import build_merged_lora
    from lucid2.edit.patch_gguf import patch_gguf_shard
    from lucid2.edit.peft_lora import export_peft_lora
    from lucid2.edit.spec import build_edit_spec, load_safetensors_post_norm_gains
    from lucid2.presets.tasks import TASKS

    manifest = load_reproduce_manifest(manifest_path)
    target_model: str | Path = model if model is not None else manifest["source_model"]
    task = str(manifest.get("task", "refusal"))
    budget = str(manifest.get("budget", "balanced"))
    include_cn = bool(manifest.get("include_cn", False))
    dataset = manifest.get("dataset")
    revision = manifest.get("source_revision")
    expected_fp = manifest.get("edit_fingerprint") or ""
    fp_version = manifest.get("edit_fingerprint_version", 1)
    if push_to_hub and not expected_fp:
        raise ValueError("Cannot publish a historical replay without an edit fingerprint")

    wdir = Path(work_dir or (Path(output).with_suffix(".repro.work") if output else "./lucid2_reproduce.work"))

    source_repo_id: Optional[str] = str(target_model) if is_hf_repo_id(target_model) else None
    model_path: str | Path = target_model
    if source_repo_id is not None and gguf is None:
        model_path = resolve_hf_model_snapshot(source_repo_id, token=hub_token, revision=revision)

    src_p = Path(model_path)
    for target in (wdir, output, export_peft):
        if target is not None and Path(target).resolve().is_relative_to(src_p.resolve()):
            raise ValueError("Keep replay files outside the source checkpoint")
    wdir.mkdir(parents=True, exist_ok=True)

    cfg = build_auto_config(
        model_path,
        gguf_path=gguf,
        budget=budget,
        work_dir=wdir,
        name=manifest.get("model", {}).get("name"),
    )
    if source_repo_id and not cfg.model.source_repo:
        cfg.model.source_repo = source_repo_id

    dir_m = manifest.get("directions", {})
    cfg.directions.method = str(dir_m.get("method", cfg.directions.method))
    cfg.directions.biproject = bool(dir_m.get("biproject", cfg.directions.biproject))
    cfg.directions.winsorization_quantile = float(
        dir_m.get("winsorization_quantile", cfg.directions.winsorization_quantile)
    )
    cfg.directions.trim_fraction = float(dir_m.get("trim_fraction", cfg.directions.trim_fraction))
    cfg.directions.lda_shrinkage = float(dir_m.get("lda_shrinkage", cfg.directions.lda_shrinkage))
    if dir_m.get("basis_spec"):
        cfg.directions.basis_spec = str(dir_m["basis_spec"])

    search_m = manifest.get("search", {})
    cfg.search.kernel = str(search_m.get("kernel", cfg.search.kernel))
    cfg.search.sampler = str(search_m.get("sampler", cfg.search.sampler))
    cfg.search.seed = int(search_m.get("seed", cfg.search.seed))
    cfg.search.kl_budget = float(search_m.get("kl_budget", cfg.search.kl_budget))
    cfg.search.norm_preserving = bool(search_m.get("norm_preserving", cfg.search.norm_preserving))
    cfg.search.refinement_trials = int(search_m.get("refinement_trials", 0))
    if search_m.get("n_trials"):
        cfg.search.n_trials = int(search_m["n_trials"])

    bake_m = manifest.get("bake", {})
    cfg.bake.rounding = str(bake_m.get("rounding", cfg.bake.rounding))
    cfg.bake.diffuse_lambda = float(bake_m.get("diffuse_lambda", cfg.bake.diffuse_lambda))
    cfg.bake.bf16_diffuse = bool(bake_m.get("bf16_diffuse", cfg.bake.bf16_diffuse))
    cfg.bake.norm_preserving = bool(bake_m.get("norm_preserving", cfg.bake.norm_preserving))

    trial_params = manifest.get("trial_params") or {}
    if not trial_params:
        raise ValueError("Historical manifests require recorded parameters. Use lucid2 run for a new S³ study.")

    # Fast deterministic replay: capture activations, extract directions, synthesize single recorded trial, bake/export
    if include_cn:
        if "cn" not in cfg.prompts.arms:
            cfg.prompts.arms.append("cn")
        cfg.judge.enable_reframe = True

    task_preset = TASKS.get(task)
    bad_prompts = task_preset.bad_prompts if (prompts_dir is None and task_preset.bad_prompts) else None
    good_prompts = task_preset.good_prompts if (prompts_dir is None and task_preset.good_prompts) else None
    data_dir = _prepare_auto_prompts(
        cfg,
        gguf or model_path,
        wdir / "data",
        prompts_dir=prompts_dir,
        dataset=dataset if not bad_prompts else None,
        bad_prompts=bad_prompts,
        good_prompts=good_prompts,
    )

    acts_path = wdir / "acts.f32"
    if not acts_path.exists():
        resolved_backend = detect_backend(model_path, gguf_path=gguf, requested=backend, load_in_4bit=load_in_4bit)
        if resolved_backend == "llama_cpp":
            LlamaCppCaptureBackend(
                binary=llama_capture_binary,
                tensor_split=tensor_split,
                extra_args=list(llama_cpp_args or ()),
            ).capture(gguf or model_path, data_dir / "capture.jsonl", acts_path)
        else:
            meta = HFTorchCaptureBackend(load_in_4bit=load_in_4bit, batch_size=batch_size).capture(
                model_path, data_dir / "capture.jsonl", acts_path
            )
            if cfg.model.n_layer == 0:
                cfg.model.n_layer = (meta.n_points - 1) // 2
            if cfg.model.n_embd == 0:
                cfg.model.n_embd = meta.n_embd

    store = ActivationStore(acts_path, data_dir / "capture.jsonl", n_embd=cfg.model.n_embd or None)
    if cfg.model.n_embd == 0:
        cfg.model.n_embd = store.n_embd
    if cfg.model.n_layer == 0:
        cfg.model.n_layer = (store.n_points - 1) // 2

    dirs = compute_directions(
        store,
        method=cfg.directions.method,
        biproject=cfg.directions.biproject,
        winsorization_quantile=cfg.directions.winsorization_quantile,
        opts={"trim_fraction": cfg.directions.trim_fraction, "lda_shrinkage": cfg.directions.lda_shrinkage},
    )
    dirs.save(wdir / "dirs.npz")

    search_dir = wdir / "search"
    search_dir.mkdir(parents=True, exist_ok=True)
    trial_num = int(manifest.get("selected_trial", 0))
    trials_jsonl = search_dir / "trials.jsonl"
    trials_jsonl.write_text(
        json.dumps({"trial": trial_num, "kernel": cfg.search.kernel, "params": dict(trial_params)}) + "\n",
        encoding="utf-8",
    )

    model_m = manifest.get("model", {})
    adapters_dir = wdir / "adapters"
    adapters_dir.mkdir(parents=True, exist_ok=True)
    use_gains = bool(model_m.get("use_post_norm_gains", cfg.model.use_post_norm_gains))
    manifest_json = adapters_dir / "manifest.json"
    manifest_json.write_text(
        json.dumps(
            {
                "arch": cfg.model.arch,
                "edit_fingerprint_version": fp_version,
                "use_post_norm_gains": use_gains,
                "basis_spec": cfg.directions.basis_spec,
                "n_layer": cfg.model.n_layer,
                "n_embd": cfg.model.n_embd,
                "layer_lo": int(model_m.get("layer_lo", cfg.model.layer_lo)),
                "layer_hi": int(model_m.get("layer_hi", cfg.model.resolved_layer_hi())),
                "comps": list(model_m.get("comps") or cfg.model.component_names()),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    gains_npz = None
    if use_gains and Path(model_path).is_dir() and not any(Path(model_path).glob("*.gguf")):
        path = adapters_dir / "gains.npz"
        if load_safetensors_post_norm_gains(model_path, cfg.model, out_npz=path) is not None:
            gains_npz = path

    if use_gains and gains_npz is None and fp_version >= 2:
        raise ValueError("Recorded post-normalization gains are unavailable for this source")

    edit = build_edit_spec(
        dirs,
        cfg.directions.basis_spec,
        trials_jsonl,
        trial_num,
        cfg.model,
        gains_npz=gains_npz,
        adapters_manifest=manifest_json,
        norm_preserving=cfg.bake.norm_preserving,
    )
    fp = edit.fingerprint(version=fp_version)
    if push_to_hub and fp != expected_fp:
        raise ValueError("Historical edit fingerprint differs from the manifest. Upload cancelled.")
    edit.save(wdir / "edit.npz")

    out_path = Path(output) if output is not None else None
    if push_to_hub and out_path is None:
        out_path = wdir / ("baked.gguf" if src_p.is_file() else "baked")
    merged_lora_path: Optional[Path] = None
    peft_path: Optional[Path] = None

    if out_path is not None:
        if src_p.is_file() and src_p.suffix == ".gguf":
            patch_gguf_shard(src_p, edit, libggml_dir=libggml_dir, output_path=out_path, model_cfg=cfg.model, bake_cfg=cfg.bake)
            merged_lora_path = build_merged_lora(src_p, edit, out_path.with_name("realignment-lora.gguf"), model_cfg=cfg.model).out_path
        elif src_p.is_dir() and any(src_p.glob("*.gguf")):
            out_path.mkdir(parents=True, exist_ok=True)
            for shard in sorted(src_p.glob("*.gguf")):
                patch_gguf_shard(shard, edit, libggml_dir=libggml_dir, output_path=out_path / shard.name, model_cfg=cfg.model, bake_cfg=cfg.bake)
            merged_lora_path = build_merged_lora(src_p, edit, out_path / "realignment-lora.gguf", model_cfg=cfg.model).out_path
        elif src_p.is_dir():
            with _stage_directory(out_path) as stage:
                touched = set(shards_for_edit(src_p, edit, model_cfg=cfg.model))
                _copy_checkpoint_for_bake(src_p, stage, touched)
                bake_safetensors(stage, edit, model_cfg=cfg.model, bake_cfg=cfg.bake)
                edit.save(stage / "realignment-edit.npz")
                save_reproduce_manifest(manifest, stage / "reproduce.json")

    if export_peft is not None and src_p.is_dir() and not any(src_p.glob("*.gguf")):
        peft_path = Path(export_peft)
        with _stage_directory(peft_path) as stage:
            export_peft_lora(
                src_p,
                edit,
                stage,
                model_cfg=cfg.model,
                base_model_name=source_repo_id or cfg.model.source_repo or cfg.model.name,
                dtype=peft_dtype,
            )
            save_reproduce_manifest(manifest, stage / "reproduce.json")

    if push_to_hub and out_path is not None:
        push_model_to_hub(
            out_path,
            push_to_hub,
            private=hub_private,
            token=hub_token,
            upload_diagnostics=upload_diagnostics,
            commit_message="Upload Lucid2 reproduced model",
            source_model=src_p,
            base_model=source_repo_id,
        )

    return ReproduceResult(
        source_model=str(target_model),
        output_path=out_path,
        peft_path=peft_path,
        merged_lora_path=merged_lora_path,
        edit_fingerprint=fp,
        expected_fingerprint=expected_fp,
        fingerprint_matched=(bool(expected_fp) and fp == expected_fp),
        re_searched=False,
        work_dir=wdir,
    )


def replay_s3(manifest, *, model, work_dir, custom_code=False, system_prompt=None, **kwargs):
    """Verify the selected journal row before loading any model or exporting."""
    from lucid2.auto import is_hf_repo_id, realign
    from lucid2.search.runner import Settings
    from lucid2.search.study import ranking

    archived_repo = None
    archive_files = ("run.json", "s3.json", "evaluation.jsonl", "good.jsonl", "bad.jsonl")
    if work_dir and all((Path(work_dir) / name).is_file() for name in archive_files):
        root=Path(work_dir)
        archive=json.loads((root/"run.json").read_text())
        if archive.get("format")==1:
            archived_repo = (archive.get("source") or {}).get("repo")
            for panel in ("good","bad","evaluation"):
                kwargs.setdefault(panel,root/f"{panel}.jsonl")
            if system_prompt is None:
                system_prompt=archive["settings"]["system_prompt"]
            if not model and archive.get("source"):
                from huggingface_hub.utils import validate_repo_id
                model=archive["source"]["repo"]
                validate_repo_id(model)
                if "/" not in model or Path(model).exists():
                    raise ValueError("Specify the source model explicitly")
                kwargs.setdefault("hub_revision",archive["source"]["revision"])
    if not model or not work_dir:
        raise ValueError("S³ replay needs the original model and study directory")
    selection = manifest.get("selection")
    if selection is not None and not isinstance(selection, dict):
        raise ValueError("Invalid finalist selection in manifest")
    screened = selection.get("screened") if selection is not None else None
    config = (selection or {}).get("config", {})
    if not isinstance(config, dict):
        raise ValueError("Invalid finalist configuration in manifest")
    count = config.get("count")
    snapshot = None
    if "refinement_trials" in manifest or "refinement_attempts" in manifest:
        snapshot = manifest.get("refinement_trials"), manifest.get("refinement_attempts")
    report = ranking(work_dir, screened=screened, finalist_count=count,
                     refinement_snapshot=snapshot)
    recorded=next((row for row in report["trials"] if row["trial"]==manifest["trial"]),None)
    if (manifest["study"]!=report["study"] or recorded is None or
        any(recorded[k]!=manifest.get(k) for k in ("parameters","digest","score"))):
        raise ValueError("S³ manifest does not match this study")
    metrics = (
        "matches", "hit_indices", "response_lengths", "mean_kl", "kl_measurement",
        "kl_by_prompt", "eligible", "hits_by_prompt", "lucid2_version",
    )
    expected = {key: recorded.get(key) for key in metrics}
    # Balance is scaled by the median KL of the screened population.
    # Manual exports without a snapshot can outlive that population.
    if screened is not None:
        expected["balance"] = recorded.get("balance")
    expected.update(
        baseline=report["baseline"],
        draws=report["metadata"].get("draws"),
        checkpoint=report["metadata"].get("checkpoint"),
        schema=report["metadata"].get("schema"),
        max_kld=report["max_kld"],
        validation=report["validation"]
        if selection and selection.get("winner") == recorded["trial"] else None,
    )
    if any(key in manifest and manifest[key] != value for key, value in expected.items()):
        raise ValueError("Evaluation manifest does not match the journal")
    if selection is not None or "final" in manifest:
        if selection != report["selection"] or manifest.get("final") != recorded.get("final"):
            raise ValueError("Finalist manifest does not match the journal")
    if "holdout" in manifest and (
        manifest["holdout"] != report["holdout"]
        or (report["holdout"] or {}).get("trial") != recorded["trial"]
    ):
        raise ValueError("Holdout manifest does not match the journal")
    digest = manifest.get("response_digest")
    if "response_digest" in recorded and digest != recorded["response_digest"]:
        raise ValueError("Generation manifest does not match the journal")
    if "verification" in manifest and manifest["verification"] != dict(
        rows=report["metadata"]["draws"],
        seed=report["metadata"]["settings"]["seed"],
        response_digest=digest,
    ):
        raise ValueError("Export verification manifest does not match the journal")
    settings=dict(manifest["settings"])
    settings.pop("capability_checks", None)
    if settings.pop("custom_code",False) and not custom_code:
        raise ValueError("Replay requires explicit opt-in to model Python")
    if system_prompt is not None: settings["system_prompt"]=system_prompt
    if not kwargs.get("base_model") and not is_hf_repo_id(model):
        kwargs["base_model"] = (
            report["metadata"].get("base_model") or manifest.get("base_model") or archived_repo
        )
    return realign(model,work_dir=work_dir,settings=Settings(**settings,custom_code=custom_code),
                   trial=recorded["trial"], _replay_screened=screened,
                   _replay_refinements=snapshot,
                   _replay_finalist_count=count, **kwargs)
