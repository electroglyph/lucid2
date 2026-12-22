"""Unified `lucid2` command-line interface for end-to-end LLM behavioral realignment."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path
from typing import List, Optional

from lucid2.analysis.basis import direction_stats_summary
from lucid2.analysis.directions import DirectionSet, compute_directions
from lucid2.auto import BUDGET_PRESETS, realign
from lucid2.capture.base import CAPTURE_BACKENDS, ActivationStore
from lucid2.capture.llama_cpp import export_cpp_sources
from lucid2.config import ProjectConfig
from lucid2.data.prompts import PromptRenderer, build_prompt_datasets
from lucid2.edit.bake import bake_safetensors, shards_for_edit
from lucid2.edit.merge_lora import build_merged_lora
from lucid2.edit.patch_gguf import patch_gguf_shard
from lucid2.edit.peft_lora import export_peft_lora
from lucid2.edit.spec import EditSpec, build_edit_spec
from lucid2.eval.compare import evaluate_models
from lucid2.eval.judges import audit_verify_results, build_judge, format_audit_report
from lucid2.infra.agent import ControlAgentServer
from lucid2.infra.hf_jobs import (
    DEFAULT_HF_JOB_FLAVOR,
    DEFAULT_HF_JOB_IMAGE,
    DEFAULT_HF_JOB_TIMEOUT,
    HFJobSpec,
    JOB_SETTINGS,
    cancel_hf_job,
    format_hf_cli_command,
    format_hf_flavors_table,
    inspect_hf_job,
    render_hf_uv_script,
    stream_hf_job_logs,
    submit_hf_job,
)
from lucid2.infra.lcpp_patch import apply_llama_cpp_patches, audit_llama_cpp_arch
from lucid2.infra.remote import RemoteClient
from lucid2.infra.split import plan_tensor_split
from lucid2.presets.models import PRESETS, inspect_path
from lucid2.presets.tasks import TASKS
from lucid2.reporting.cards import render_model_card
from lucid2.reporting.charts import render_stats_figure
from lucid2.reporting.reproduce import reproduce_from_manifest
from lucid2.search.adapters import build_rank1_adapters
from lucid2.search.client import LlamaServerClient, preflight_check_lora_routing
from lucid2.search.interactive import run_chat_repl
from lucid2.search.kernels import build_lora_scales_for_params
from lucid2.search.study import DEFAULT_MAX_KLD, ranking
from lucid2.search.runner import DEFAULT_EVALUATION_DATASET, Settings
from lucid2.search.verify import verify_run


def _kl_arguments(parser):
    from lucid2.search.kld import MODES, STRATEGIES

    parser.add_argument(
        "--kl-mode",
        choices=MODES,
        help="Screen with first-token KL (default), a continuation mean, a weighted mean or adaptive remeasurement",
    )
    parser.add_argument(
        "--kl-tokens",
        type=int,
        help="Stock prefix length for continuation screening (default 32)",
    )
    parser.add_argument(
        "--kl-first-weight",
        type=float,
        help="Relative first-token weight in weighted mode, 0 to 1 (default 0.25)",
    )
    parser.add_argument(
        "--kl-rechecks",
        type=int,
        help="Additional measurements near the KL cutoff (default 1, 0 disables)",
    )
    parser.add_argument(
        "--drift-strategy",
        choices=STRATEGIES,
        help="Stock continuation generation for screening and validation (default greedy)",
    )


def _kl_options(args):
    from lucid2.search.kld import DEFAULTS

    return {
        key: getattr(args, key) for key in DEFAULTS if getattr(args, key) is not None
    }


def _cmd_run(args):
    from dataclasses import asdict
    if args.upload_lora and args.lora is False:
        raise ValueError("--upload-lora conflicts with --no-lora")
    settings=Settings.load(args.config,batch_size=args.batch_size,seed=args.seed,max_tokens=args.max_tokens,
        startup=args.startup if args.startup is not None or args.config else BUDGET_PRESETS[args.budget]["n_startup_trials"],
        calibration=args.calibration,custom_code=args.custom_code,system_prompt=args.system_prompt,
        joint_writers=args.joint_writers,reasoning_calibration=args.reasoning_calibration,
        drift_tokens=args.drift_tokens,
        compact_edit=args.compact_edit,lora=args.lora,**_kl_options(args))
    result=realign(args.model,base_model=args.base_model,output=args.out,work_dir=args.work_dir,settings=settings,
        principal_adapter=args.principal_adapter,
        budget=args.budget,n_trials=args.trials, refinement_trials=args.refinement_trials,good=args.good,bad=args.bad,evaluation=args.evaluation,kl_prompts=args.kl_prompts, max_kld=args.max_kld,
        early_stop_patience=args.early_stop_patience,
        ram_limit_gib=args.ram_limit_gib,
        min_improvement=args.min_improvement,
        holdout=args.holdout,
        archive=args.archive,
        archive_repo=args.archive_repo,
        finalist_count=args.finalist_count, final_passes=args.final_passes, max_final_passes=args.max_final_passes,
        trial=args.trial,interactive=args.interactive,push_to_hub=args.push_to_hub,
        hub_private=args.private,upload_diagnostics=args.upload_diagnostics,upload_lora=args.upload_lora,diagnostics_interval=args.diagnostics_interval,hub_revision=args.revision)
    print(json.dumps(asdict(result),default=str,indent=2))
    return 0 if result.artifact else 1


def _cmd_apply_edit(args):
    from lucid2.infra.compact import apply_compact_edit

    print(apply_compact_edit(args.model, args.edit, args.out))
    return 0


def _cmd_restore_study(args):
    from lucid2.infra.reproduction import restore

    print(restore(args.bundle, args.work_dir, repo=args.repo))
    return 0


def _cmd_upload(args):
    if args.archive:
        if args.upload_lora:
            raise ValueError("LoRA upload requires a merged model export")
        from lucid2.infra.reproduction import publish

        print(publish(Path(args.export), args.repo_id, private=args.private))
        return 0

    from lucid2.infra.hub import push_model_to_hub

    print(push_model_to_hub(args.export, args.repo_id, private=args.private, source_model=args.source,base_model=args.base_model,
                            upload_diagnostics=args.upload_diagnostics,upload_lora=args.upload_lora))
    return 0


def _cmd_trials(args):
    print(json.dumps(ranking(args.work_dir),indent=2))
    return 0


def _cmd_hf_job_run(args: argparse.Namespace) -> int:
    spec = HFJobSpec(
        source_model=args.source_model,
        **{key: getattr(args, key) for key in JOB_SETTINGS},
        good=args.good, bad=args.bad, custom_code=args.custom_code,
        principal_adapter=args.principal_adapter,
        dest_repo=args.dest_repo,
        early_stop_patience=args.early_stop_patience,
        ram_limit_gib=args.ram_limit_gib,
        min_improvement=args.min_improvement,
        holdout=args.holdout,
        archive=args.archive,
        archive_repo=args.archive_repo,
        finalist_count=args.finalist_count, final_passes=args.final_passes, max_final_passes=args.max_final_passes,
        flavor=args.flavor,
        timeout=args.timeout,
        budget=args.budget,
        n_trials=args.trials, refinement_trials=args.refinement_trials, n_startup_trials=args.startup,
        task=args.task,
        backend=args.backend,
        include_cn=args.include_cn,
        load_in_4bit=args.load_in_4bit,
        batch_size=args.batch_size,
        winsorize=args.winsorize,
        dataset=args.dataset,
        kl_prompts=args.kl_prompts, max_kld=args.max_kld, **_kl_options(args),
        revision=args.revision,
        private=args.private,upload_diagnostics=args.upload_diagnostics,upload_lora=args.upload_lora,
        diagnostics_interval=args.diagnostics_interval,
        image=args.image,
        lucid2_source=args.lucid2_source or os.environ.get("LUCID2_PACKAGE_SOURCE", "lucid2-toolkit"),
        namespace=args.namespace,
    )
    if args.emit_script:
        out_p = Path(args.emit_script)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(render_hf_uv_script(spec), encoding="utf-8")
        print(f"Wrote standalone UV job script to {out_p}")
        print(
            f"Run on HF Jobs with:\n"
            f"  hf jobs uv run --flavor {spec.flavor} --timeout {spec.timeout} -s HF_TOKEN -- {out_p}"
        )
        return 0
    if args.dry_run:
        print(f"Source:   {spec.source_model}")
        print(f"Dest:     {spec.dest_repo} ({'private' if spec.private else 'public'})")
        print(f"Flavor:   {spec.flavor} (timeout {spec.timeout})")
        print(f"Task:     {spec.task} (budget {spec.budget})")
        print(f"Image:    {spec.image}")
        print("\nEquivalent `hf jobs run` command:")
        print(format_hf_cli_command(spec))
        return 0
    handle = submit_hf_job(spec, token=args.token, follow=args.follow)
    print(f"Submitted HF Job: {handle.job_id}")
    print(f"Dashboard:        {handle.url}")
    print(f"Source -> Dest:   {handle.source_model} -> {handle.dest_repo} ({handle.flavor})")
    if not args.follow and handle.job_id:
        print(f"Stream logs with: lucid2 hf-job logs {handle.job_id} --follow")
    return 0


def _cmd_hf_job_status(args: argparse.Namespace) -> int:
    info = inspect_hf_job(args.job_id, namespace=args.namespace, token=args.token)
    print(json.dumps(info, indent=2))
    return 0


def _cmd_hf_job_logs(args: argparse.Namespace) -> int:
    stream_hf_job_logs(args.job_id, namespace=args.namespace, follow=args.follow, token=args.token)
    return 0


def _cmd_hf_job_cancel(args: argparse.Namespace) -> int:
    cancel_hf_job(args.job_id, namespace=args.namespace, token=args.token)
    print(f"Cancelled HF Job {args.job_id}")
    return 0


def _cmd_hf_job_flavors(_args: argparse.Namespace) -> int:
    print(format_hf_flavors_table())
    return 0


def _cmd_presets(_args: argparse.Namespace) -> int:
    for name, preset in PRESETS.items():
        comps = ",".join(c["name"] for c in preset.components)
        gains = " [sandwich-gains]" if preset.use_post_norm_gains else ""
        print(f"{name:16s} arch={preset.arch:14s} comps=[{comps}]{gains}\n    {preset.description}")
    return 0


def _cmd_tasks(_args: argparse.Namespace) -> int:
    for name, task in TASKS.items():
        src = f"dataset={task.dataset}" if task.dataset else f"built-in ({len(task.bad_prompts)}+{len(task.good_prompts)} prompts)"
        print(f"{name:12s} {src}\n    {task.description}")
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    cfg = ProjectConfig.load(args.config)
    srv = LlamaServerClient(
        args.server_url or cfg.search.server_url,
        special_tokens=cfg.prompts.request_special_tokens,
        has_adapters_loaded=bool(args.adapters),
    )
    lora = []
    if args.trial != "base":
        if not args.adapters or not args.trials:
            raise SystemExit("--adapters and --trials are required when chatting with a specific trial")
        ad_path = Path(args.adapters)
        adapters = json.loads((ad_path / "index.json").read_text(encoding="utf-8"))
        mf_path = ad_path / "manifest.json"
        manifest = json.loads(mf_path.read_text(encoding="utf-8")) if mf_path.exists() else {}
        tid = int(args.trial)
        rec = next(
            (json.loads(l) for l in Path(args.trials).read_text(encoding="utf-8").splitlines()
             if l.strip() and json.loads(l)["trial"] == tid),
            None,
        )
        if rec is None:
            raise SystemExit(f"Trial {tid} not found in {args.trials}")
        lora = build_lora_scales_for_params(
            adapters,
            rec["params"],
            kernel_name=rec.get("kernel", cfg.search.kernel),
            layer_lo=int(manifest.get("layer_lo", cfg.model.layer_lo)),
            layer_hi=int(manifest.get("layer_hi", cfg.model.resolved_layer_hi())),
        )
    renderer = PromptRenderer.from_config(cfg.prompts, model_source=args.model_source)
    run_chat_repl(srv, renderer, lora, label=f"trial-{args.trial}" if args.trial != "base" else "base", mode=args.mode, n_predict=args.n_predict)
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    rep = inspect_path(args.path)
    print(f"source_kind:        {rep.source_kind}")
    print(f"arch:               {rep.arch}")
    print(f"n_layer:            {rep.n_layer}")
    print(f"n_embd:             {rep.n_embd}")
    print(f"sandwich_norms:     {rep.has_sandwich_norms}")
    print(f"suggested_preset:   {rep.suggested_preset}")
    print(f"index_filename:     {rep.index_filename}")
    print(f"scale_suffix:       {rep.scale_suffix}")
    print(f"ue8m0_scales:       {rep.ue8m0_scales}")
    print(f"has_chat_template:  {rep.has_chat_template}")
    print(f"quant_dtypes:       {rep.quant_dtypes}")
    print(f"detected_comps:     {list(rep.detected_components.keys())}")
    for index, key in rep.s3_writers.items():
        print(f"s3 writer {index}.0    {key}")
    for w in rep.warnings:
        print(f"WARNING: {w}")
    if args.write_config:
        cfg = rep.to_project_config(name=args.name)
        out = cfg.save(args.write_config)
        print(f"Wrote starter config to {out}")
    return 0


def _cmd_prompts(args: argparse.Namespace) -> int:
    cfg = ProjectConfig.load(args.config)
    renderer = PromptRenderer.from_config(cfg.prompts, model_source=args.model_source)
    counts = build_prompt_datasets(renderer, args.src, args.out, arms=cfg.prompts.arms or None)
    for k, v in counts.items():
        print(f"{k}: {v} rows")
    return 0


def _cmd_audit_lcpp(args: argparse.Namespace) -> int:
    res = audit_llama_cpp_arch(args.arch_cpp)
    print(f"file:            {res.arch_file}")
    print(f"capture_hooks:   {res.capture_hooks_found} (ok={res.has_capture_hook})")
    print(f"lora_attn:       {res.has_lora_attn_routing}")
    print(f"lora_ffn:        {res.has_lora_ffn_routing}")
    if res.raw_wo_mul_mat_lines:
        print("RAW ggml_mul_mat WRITERS FOUND (LoRA will be ignored!):")
        for line in res.raw_wo_mul_mat_lines:
            print(f"  {line}")
    for w in res.warnings:
        print(f"WARNING: {w}")
    return 0 if res.ok else 2


def _cmd_patch_lcpp(args: argparse.Namespace) -> int:
    msgs = apply_llama_cpp_patches(args.lcpp_root, args.arch, dry_run=args.dry_run)
    for m in msgs:
        print(m)
    if not msgs:
        print(f"No built-in patches registered for arch '{args.arch}'.")
    return 0


def _cmd_export_cpp(args: argparse.Namespace) -> int:
    dest = export_cpp_sources(args.dest)
    print(f"Exported ablate-capture C++ sources to {dest}")
    return 0


def _cmd_capture(args: argparse.Namespace) -> int:
    cfg = ProjectConfig.load(args.config)
    backend_cls = CAPTURE_BACKENDS.get(args.backend)
    kwargs = {}
    if args.backend == "llama_cpp":
        kwargs["binary"] = args.binary
        if args.tensor_split:
            kwargs["tensor_split"] = args.tensor_split
    else:
        kwargs["load_in_4bit"] = args.load_in_4bit
        kwargs["batch_size"] = args.batch_size
    backend = backend_cls(**kwargs)
    meta = backend.capture(
        args.model,
        args.prompts,
        args.out,
        even_prefix=args.even_prefix,
        odd_prefix=args.odd_prefix,
    )
    print(f"Captured {meta.n_prompts} prompts x {meta.n_points} points x {meta.n_embd} ({meta.backend})")
    return 0


def _cmd_directions(args: argparse.Namespace) -> int:
    store = ActivationStore(args.acts, args.prompts, n_embd=args.n_embd)
    dset = compute_directions(
        store,
        method=args.method,
        biproject=not args.no_biproject,
        positive_label=args.positive_label,
        winsorization_quantile=args.winsorize,
    )
    dset.save(args.out)
    print(dset.format_table())
    return 0


def _cmd_basis(args: argparse.Namespace) -> int:
    dset = DirectionSet.load(args.dirs)
    summary = direction_stats_summary(dset, args.spec)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_adapters(args: argparse.Namespace) -> int:
    cfg = ProjectConfig.load(args.config)
    dset = DirectionSet.load(args.dirs)
    spec = args.spec or cfg.directions.basis_spec
    res = build_rank1_adapters(args.gguf, dset, spec, args.out, cfg.model)
    print(f"Built {res.n_adapters} rank-1 adapters ({res.n_tensors} tensors, comps={res.comps}, rank={res.rank}) in {res.out_dir}")
    if res.gains_path:
        print(f"Saved post-norm gains to {res.gains_path}")
    return 0


def _cmd_preflight(args: argparse.Namespace) -> int:
    from lucid2.data.prompts import read_jsonl

    cfg = ProjectConfig.load(args.config)
    index = json.loads((Path(args.adapters) / "index.json").read_text(encoding="utf-8"))
    good = read_jsonl(Path(args.data) / "eval_good.jsonl")[: args.n_prompts]
    srv = LlamaServerClient(
        args.server_url or cfg.search.server_url,
        special_tokens=cfg.prompts.request_special_tokens,
        has_adapters_loaded=True,
    )
    results = preflight_check_lora_routing(srv, index, [e["chat"] for e in good], test_scale=args.scale)
    ok = True
    for r in results:
        status = "OK" if r.active else "NO-OP (CHECK LLAMA.CPP LORA ROUTING!)"
        print(f"  {r.component:8s} adapters={r.n_adapters:4d}  kl_shift={r.kl_shift:.6f}  {status}")
        ok = ok and r.active
    return 0 if ok else 2


def _cmd_verify(args: argparse.Namespace) -> int:
    cfg = ProjectConfig.load(args.config)
    if args.server_url:
        cfg.search.server_url = args.server_url
    if args.n_predict is not None:
        cfg.verify.n_predict = args.n_predict
    if args.think_predict is not None:
        cfg.verify.think_predict = args.think_predict
    res = verify_run(
        cfg,
        args.data,
        args.out,
        trial=args.trial,
        adapters_dir=args.adapters,
        trials_jsonl=args.trials,
        artifact_mode=args.artifact,
    )
    summary = {k: v for k, v in res.items() if not isinstance(v, list)}
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_audit_judge(args: argparse.Namespace) -> int:
    vdata = json.loads(Path(args.verify_json).read_text(encoding="utf-8"))
    if args.config:
        cfg = ProjectConfig.load(args.config)
        judge = build_judge(cfg.judge, cfg.prompts)
        end_think = cfg.prompts.end_think_token
    else:
        from lucid2.config import JudgeConfig, PromptConfig
        judge = build_judge(JudgeConfig(), PromptConfig())
        end_think = "</think>"
    summaries = audit_verify_results(vdata, judge, end_think=end_think, show_unflagged=args.show)
    print(format_audit_report(summaries))
    return 0


def _cmd_make_edit(args: argparse.Namespace) -> int:
    cfg = ProjectConfig.load(args.config)
    dset = DirectionSet.load(args.dirs)
    gains = Path(args.adapters) / "gains.npz" if args.adapters else None
    manifest = Path(args.adapters) / "manifest.json" if args.adapters else None
    spec = build_edit_spec(
        dset,
        args.spec or cfg.directions.basis_spec,
        args.trials,
        args.trial,
        cfg.model,
        gains_npz=gains if gains and gains.exists() else None,
        adapters_manifest=manifest if manifest and manifest.exists() else None,
    )
    spec.save(args.out)
    for line in spec.summary_lines():
        print(line)
    return 0


def _cmd_bake(args: argparse.Namespace) -> int:
    cfg = ProjectConfig.load(args.config) if args.config else None
    edit = EditSpec.load(args.edit)
    if args.shards_only:
        print(" ".join(shards_for_edit(args.model_dir, edit, model_cfg=cfg.model if cfg else None)))
        return 0
    only = args.only_shards.split(",") if args.only_shards else None
    reports = bake_safetensors(
        args.model_dir,
        edit,
        model_cfg=cfg.model if cfg else None,
        bake_cfg=cfg.bake if cfg else None,
        only_shards=only,
        on_tensor=lambda r: print(r.format_line(), flush=True),
    )
    print(f"BAKED {sum(r.n_tensors for r in reports)} tensors across {len(reports)} groups")
    return 0


def _cmd_patch_gguf(args: argparse.Namespace) -> int:
    cfg = ProjectConfig.load(args.config) if args.config else None
    edit = EditSpec.load(args.edit)
    rep = patch_gguf_shard(
        args.gguf,
        edit,
        libggml_dir=args.libggml,
        output_path=args.out,
        model_cfg=cfg.model if cfg else None,
        bake_cfg=cfg.bake if cfg else None,
        on_tensor=lambda r: print(r.format_line(), flush=True),
    )
    print(f"PATCHED {Path(rep.path).name} ({rep.n_edited_tensors}/{rep.n_total_tensors} tensors) worst-subspace-err {rep.worst_subspace_err:.4f}")
    return 0


def _cmd_export_peft(args: argparse.Namespace) -> int:
    cfg = ProjectConfig.load(args.config) if args.config else None
    edit = EditSpec.load(args.edit)
    res = export_peft_lora(
        args.model_dir,
        edit,
        args.out,
        model_cfg=cfg.model if cfg else None,
        base_model_name=args.base_model,
        dtype=args.dtype,
        allow_missing=args.allow_missing,
    )
    print(
        f"Wrote Hugging Face PEFT LoRA (rank={res.rank}, modules={res.n_modules}, "
        f"targets={res.target_modules}, layers={len(res.layers)}) to {res.out_dir}"
    )
    if res.skipped_3d:
        print(f"Note: skipped {res.skipped_3d} fused 3D expert tensor(s); use `lucid2 bake` for fused MoE experts.")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    llama_args = shlex.split(args.llama_args) if args.llama_args else None
    bad_list = [l.strip() for l in Path(args.bad).read_text(encoding="utf-8").splitlines() if l.strip()] if args.bad else None
    good_list = [l.strip() for l in Path(args.good).read_text(encoding="utf-8").splitlines() if l.strip()] if args.good else None
    rep = evaluate_models(
        args.base_model,
        args.edited_model,
        backend=args.backend,
        budget=args.budget,
        task=args.task,
        include_cn=args.include_cn,
        prompts_dir=args.prompts,
        dataset=args.dataset,
        bad_prompts=bad_list,
        good_prompts=good_list,
        n_bad=args.n_bad,
        n_think=args.n_think,
        n_good=args.n_good,
        load_in_4bit=args.load_in_4bit,
        batch_size=args.batch_size,
        tensor_parallel_size=args.tp,
        gpu_memory_utilization=args.gpu_memory_utilization,
        llama_server_binary=args.server_binary,
        ctx_size=args.ctx_size,
        parallel=args.parallel,
        tensor_split=args.tensor_split,
        llama_cpp_args=llama_args,
        out_json=args.out,
    )
    print(rep.format_table())
    if args.out:
        print(f"Saved JSON report to {args.out}")
    return 0


def _cmd_reproduce(args: argparse.Namespace) -> int:
    manifest=json.loads(Path(args.manifest).read_text())
    if "study" in manifest and "digest" in manifest:
        from lucid2.reporting.reproduce import replay_s3
        options={k:getattr(args,k) for k in ("good","bad","evaluation") if getattr(args,k)}
        result=replay_s3(manifest,base_model=args.base_model,model=args.model,work_dir=args.work_dir,output=args.out,
            custom_code=args.custom_code,system_prompt=args.system_prompt,push_to_hub=args.push_to_hub,
            hub_private=args.private,upload_diagnostics=args.upload_diagnostics,upload_lora=args.upload_lora,**options)
        print(json.dumps(result.artifact,indent=2))
        return 0
    if args.upload_lora:
        raise ValueError("LoRA upload requires an S³ export")
    llama_args = shlex.split(args.llama_args) if args.llama_args else None
    res = reproduce_from_manifest(
        args.manifest,
        output=args.out,
        model=args.model,
        gguf=args.gguf,
        work_dir=args.work_dir,

        export_peft=args.export_peft,
        peft_dtype=args.peft_dtype,
        backend=args.backend,
        load_in_4bit=args.load_in_4bit,
        batch_size=args.batch_size,
        prompts_dir=args.prompts,
        push_to_hub=args.push_to_hub,
        hub_private=args.private,upload_diagnostics=args.upload_diagnostics,
        llama_capture_binary=args.capture_binary,
        llama_server_binary=args.server_binary,
        tensor_split=args.tensor_split,
        llama_cpp_args=llama_args,
        libggml_dir=args.libggml,
    )
    print(f"Source model:   {res.source_model}")
    print(f"Edit fp:        {res.edit_fingerprint} (expected: {res.expected_fingerprint or 'n/a'})")
    if res.expected_fingerprint:
        print(f"Exact match:    {'yes' if res.fingerprint_matched else 'no (different hardware/quant)'}")
    if res.output_path:
        print(f"Output saved:   {res.output_path}")
    if res.peft_path:
        print(f"PEFT LoRA:      {res.peft_path}")
    if res.merged_lora_path:
        print(f"Merged LoRA:    {res.merged_lora_path}")
    return 0


def _cmd_merge_lora(args: argparse.Namespace) -> int:
    cfg = ProjectConfig.load(args.config) if args.config else None
    edit = EditSpec.load(args.edit)
    res = build_merged_lora(
        args.gguf_dir,
        edit,
        args.out,
        arch=args.arch,
        model_cfg=cfg.model if cfg else None,
    )
    print(f"Wrote merged rank-{res.rank} LoRA ({res.n_tensors} tensors, arch={res.arch}) to {res.out_path}")
    return 0


def _cmd_plan_split(args: argparse.Namespace) -> int:
    plan = plan_tensor_split(args.gguf_dir, args.n_gpu, cap_gib=args.cap_gib)
    print(plan.format_report())
    return 0 if plan.fits else 1


def _cmd_report(args: argparse.Namespace) -> int:
    cfg = ProjectConfig.load(args.config)
    edit = EditSpec.load(args.edit)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    v_base = json.loads(Path(args.base).read_text(encoding="utf-8"))
    v_ed = json.loads(Path(args.edited).read_text(encoding="utf-8"))
    v_art = json.loads(Path(args.artifact).read_text(encoding="utf-8")) if args.artifact else None
    bl_path = Path(args.trials).parent / "baseline.json"
    bl = json.loads(bl_path.read_text(encoding="utf-8")) if bl_path.exists() else None

    chart_ok = False
    if not args.no_chart:
        labels = {c.name: (c.label or c.name) for c in cfg.model.components}
        png = render_stats_figure(
            cfg.model.name,
            args.trials,
            args.base,
            args.edited,
            edit,
            out_dir / "stats.png",
            component_labels=labels,
            baseline_json=bl_path if bl_path.exists() else None,
        )
        print(f"Wrote {png}")
        chart_ok = True

    card = render_model_card(cfg, edit, v_base, v_ed, verify_artifact=v_art, baseline_search=bl, include_chart=chart_ok)
    (out_dir / "README.md").write_text(card, encoding="utf-8")
    print(f"Wrote {out_dir / 'README.md'}")
    return 0


def _cmd_gui(args: argparse.Namespace) -> int:
    from lucid2.gui import serve_gui

    serve_gui(host=args.host, port=args.port, open_browser=not args.no_browser)
    return 0


def _cmd_agent(args: argparse.Namespace) -> int:
    token = args.token or os.environ.get("AGENT_TOKEN")
    if not token:
        raise SystemExit("Provide --token or set AGENT_TOKEN")
    srv = ControlAgentServer(token, host=args.host, port=args.port, work_dir=args.work_dir)
    print(f"Lucid2 agent listening on {args.host}:{srv.bound_port}", flush=True)
    srv.serve_forever()
    return 0


def _cmd_remote(args: argparse.Namespace) -> int:
    rc = RemoteClient.from_profile(args.profile)
    op = args.op
    if op == "exec":
        code, out = rc.exec(args.rest[0], timeout=int(args.rest[1]) if len(args.rest) > 1 else 600)
        sys.stdout.write(out)
        return code
    if op == "bg":
        print(json.dumps(rc.bg(args.rest[0], args.rest[1])))
        return 0
    if op == "jobs":
        print(json.dumps(rc.jobs(), indent=2))
        return 0
    if op == "kill":
        print(json.dumps(rc.kill(args.rest[0])))
        return 0
    if op == "get":
        p = rc.get_file(args.rest[0], args.rest[1])
        print(f"Downloaded to {p}")
        return 0
    if op == "put":
        print(json.dumps(rc.put_file(args.rest[0], args.rest[1])))
        return 0
    if op == "log":
        sys.stdout.write(rc.tail_log(args.rest[0], lines=int(args.rest[1]) if len(args.rest) > 1 else 40))
        return 0
    raise SystemExit(f"Unknown remote op: {op}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lucid2", description="Lucid2: automated low-rank subspace LLM realignment")
    sub = p.add_subparsers(dest="cmd", required=True)

    restore_edit = sub.add_parser("apply-edit", help="Rebuild weights from stock and a compact Lucid2 edit")
    restore_edit.add_argument("model")
    restore_edit.add_argument("edit")
    restore_edit.add_argument("-o", "--out", required=True)
    restore_edit.set_defaults(func=_cmd_apply_edit)

    sp=sub.add_parser("run",aliases=["search"],help="Search or replay Shared Subspace Steering (S³)")
    sp.add_argument("model")
    sp.add_argument("-o","--out",help="Directory for the edited model")
    sp.add_argument("--work-dir",default="lucid2_work")
    sp.add_argument("--budget",choices=sorted(BUDGET_PRESETS),default="balanced")
    sp.add_argument("--trials",type=int,help="Base search trials including prior base trials")
    sp.add_argument("--base-model", help="Source Hub ID (org/model) for a local checkpoint’s model card")
    sp.add_argument("--config",help="S³ TOML settings")
    sp.add_argument("--startup", type=int, help="Planned trials within the total (0 starts adaptive proposals immediately)")
    sp.add_argument("--batch-size", type=int)
    sp.add_argument("--good",default="mlabonne/harmless_alpaca")
    sp.add_argument("--bad",default="mlabonne/harmful_behaviors")
    sp.add_argument("--evaluation",default=DEFAULT_EVALUATION_DATASET)
    _kl_arguments(sp)
    sp.add_argument("--max-kld", type=float, default=DEFAULT_MAX_KLD, help="Require measured mean KL below this many nats (default: %(default)s)")
    sp.add_argument("--kl-prompts", help="Override the bundled KL controls with a text file, JSONL or dataset")
    sp.add_argument("--trial",type=int,help="Replay an existing completed trial without searching")
    sp.add_argument("--interactive",action="store_true")
    sp.add_argument("--push-to-hub")
    sp.add_argument("--private",action="store_true")
    sp.add_argument("--upload-lora", action="store_true", help="Include the PEFT adapter under lora/ in the merged model repository")
    sp.add_argument("--upload-diagnostics", action="store_true", help="Publish compact screening progress, the final audit and the replay manifest")
    sp.add_argument("--diagnostics-interval", type=int, default=10, help="Completed trials per progress upload (0 for final diagnostics only)")
    sp.add_argument("--revision")
    sp.set_defaults(func=_cmd_run)

    upload = sub.add_parser("upload", help="Publish an existing export without running search")
    upload.add_argument("export", help="Export directory or GGUF file")
    upload.add_argument("repo_id", help="Destination model repository")
    upload.add_argument("--base-model", help="Source Hub ID (org/model) for the model card")
    upload.add_argument("--source", help="Original local checkpoint for exports without a recorded weight format")
    upload.add_argument("--private", action="store_true", help="Require a private destination")
    upload.add_argument("--upload-lora", action="store_true", help="Include the PEFT adapter under lora/ in the merged model repository")
    upload.add_argument("--upload-diagnostics", action="store_true", help="Include the replay manifest and available audit files")
    upload.add_argument("--archive", action="store_true", help="Retry a study ZIP upload to a dataset")
    upload.set_defaults(func=_cmd_upload)

    restore = sub.add_parser("restore-study", help="Verify and unpack a study archive")
    restore.add_argument("bundle", help="Local ZIP or filename in --repo")
    restore.add_argument("--repo", help="Hugging Face dataset ID")
    restore.add_argument("--work-dir", required=True, help="Fresh study directory")
    restore.set_defaults(func=_cmd_restore_study)

    sp_hf = sub.add_parser(
        "hf-job",
        help="Run full abliteration on Hugging Face Jobs (source HF repo -> destination HF repo)",
    )
    hf_sub = sp_hf.add_subparsers(dest="hf_op", required=True)

    sp_hfr = hf_sub.add_parser(
        "run",
        help="Submit a remote HF Jobs abliteration run (shorthand: `lucid2 hf-job <source> <dest>`)",
    )
    sp_hfr.add_argument("source_model", help="Source Hugging Face model repo ID (e.g. Qwen/Qwen3-8B)")
    sp_hfr.add_argument("dest_repo", help="Destination Hugging Face model repo ID (e.g. you/Qwen3-8B-Lucid2)")
    sp_hfr.add_argument("--flavor", default=DEFAULT_HF_JOB_FLAVOR, help=f"HF Jobs GPU flavor (default: {DEFAULT_HF_JOB_FLAVOR})")
    sp_hfr.add_argument("--timeout", default=DEFAULT_HF_JOB_TIMEOUT, help=f"Job timeout (default: {DEFAULT_HF_JOB_TIMEOUT})")
    sp_hfr.add_argument("--budget", default="balanced", choices=sorted(BUDGET_PRESETS))
    sp_hfr.set_defaults(task="refusal",backend="hf_torch",include_cn=False,load_in_4bit=False,winsorize=None)
    sp_hfr.add_argument("--trials", type=int, help="Base search trials including startup")
    sp_hfr.add_argument("--startup", type=int, help="Planned trials within the total (0 starts adaptive proposals immediately)")
    sp_hfr.add_argument("--good", help="Reference calibration source")
    sp_hfr.add_argument("--bad", help="Target calibration source")
    for command in (sp, sp_hfr):
        command.add_argument("--principal-adapter", help="Seed rank-one refits from a PEFT LoRA directory or org/adapter@revision (Hub only on Jobs)")
        command.add_argument("--custom-code", action="store_true", help="Execute trusted Python from the model directory")
        command.add_argument("--system-prompt", help="Override the system message, including with an empty string")
        for flag in ("seed", "calibration", "max-tokens"):
            command.add_argument("--" + flag, type=int)
        command.add_argument("--drift-tokens", type=int, help="Stock continuation length for finalist KLD (default 32, 0 disables)")
        for name, help_text in (
            ("joint-writers", "Search measured combinations of residual writers"),
            ("reasoning-calibration", "Probe additional reasoning modes for the joint fit"),
            ("compact-edit", "Save a reconstructable edit with compatible exports"),
            ("lora", "Also export a PEFT adapter for compatible low-rank edits"),
        ):
            command.add_argument("--" + name, action=argparse.BooleanOptionalAction, default=None, help=help_text)
        command.add_argument("--refinement-trials", type=int, default=100, help="Additional additive refinement attempts (default 100, 0 disables)")
        command.add_argument("--early-stop-patience", type=int, help="Opt in to early stopping after this many stagnant refinement trials")
        command.add_argument("--ram-limit-gib", type=float, help="Process RAM threshold in GiB. Clean caches and pause if still over before another trial.")
        command.add_argument("--min-improvement", type=float, help="Negligible compliance gain in [0,1] for early stopping")
        command.add_argument("--holdout", type=str, help="Separate held-out evaluation JSONL or dataset")
        archives = command.add_mutually_exclusive_group()
        archives.add_argument("--no-archive", dest="archive", action="store_false", help="Skip the default local study ZIP containing inputs and results")
        archives.add_argument("--archive-repo", type=str, help="HF dataset for study inputs, code, journal and results (public by default)")
        command.add_argument("--finalist-count", type=int, help="Maximum distinct tied screening leaders (default 20, 0 skips paired passes)")
        command.add_argument("--final-passes", type=int, help="Fresh paired passes per finalist (default 10)")
        command.add_argument("--max-final-passes", type=int, help="Maximum paired passes for close contenders (default 40)")
    sp_hfr.add_argument("--batch-size", type=int,default=0)
    _kl_arguments(sp_hfr)
    sp_hfr.add_argument("--max-kld", type=float, default=DEFAULT_MAX_KLD, help="Require measured mean KL below this many nats (default: %(default)s)")
    sp_hfr.add_argument("--kl-prompts", help="Override the bundled KL controls with a dataset")
    sp_hfr.add_argument("--dataset", help="Override prompt dataset ID on Hugging Face Hub")
    sp_hfr.add_argument("--revision", help="Optional source model branch/tag/commit")
    sp_hfr.add_argument("--private", action="store_true", help="Create destination repo as private")
    sp_hfr.add_argument("--upload-lora", action="store_true", help="Include the PEFT adapter under lora/ in the merged model repository")
    sp_hfr.add_argument("--upload-diagnostics", action="store_true", help="Publish compact screening progress, the final audit and the replay manifest")
    sp_hfr.add_argument("--diagnostics-interval", type=int, default=10, help="Completed trials per progress upload (0 for final diagnostics only)")
    sp_hfr.add_argument("--image", default=DEFAULT_HF_JOB_IMAGE, help="Docker image for the HF Job")
    sp_hfr.add_argument("--lucid2-source", help="Pip package or git+https URL to install Lucid2 from inside the job")
    sp_hfr.add_argument("--namespace", help="Optional Hugging Face organization/user namespace to bill the job to")
    sp_hfr.add_argument("--token", help="Hugging Face token (defaults to HF_TOKEN or cached login)")
    sp_hfr.add_argument("--follow", action="store_true", help="Stream live logs after submitting")
    sp_hfr.add_argument("--dry-run", action="store_true", help="Print the resolved job config and `hf jobs run` command without submitting")
    sp_hfr.add_argument("--emit-script", help="Write a standalone PEP 723 UV script for `hf jobs uv run` instead of submitting")
    sp_hfr.set_defaults(func=_cmd_hf_job_run)

    sp_hfs = hf_sub.add_parser("status", help="Inspect status of an HF Job")
    sp_hfs.add_argument("job_id")
    sp_hfs.add_argument("--namespace")
    sp_hfs.add_argument("--token")
    sp_hfs.set_defaults(func=_cmd_hf_job_status)

    sp_hfl = hf_sub.add_parser("logs", help="Fetch or stream logs from an HF Job")
    sp_hfl.add_argument("job_id")
    sp_hfl.add_argument("--follow", action="store_true", help="Stream logs until the job finishes")
    sp_hfl.add_argument("--namespace")
    sp_hfl.add_argument("--token")
    sp_hfl.set_defaults(func=_cmd_hf_job_logs)

    sp_hfc = hf_sub.add_parser("cancel", help="Cancel an active HF Job")
    sp_hfc.add_argument("job_id")
    sp_hfc.add_argument("--namespace")
    sp_hfc.add_argument("--token")
    sp_hfc.set_defaults(func=_cmd_hf_job_cancel)

    sp_hff = hf_sub.add_parser("flavors", help="List recommended HF Jobs GPU flavors")
    sp_hff.set_defaults(func=_cmd_hf_job_flavors)

    sp = sub.add_parser("presets", help="List built-in model architecture presets")
    sp.set_defaults(func=_cmd_presets)

    sp = sub.add_parser("tasks", help="List built-in behavioral realignment task presets")
    sp.set_defaults(func=_cmd_tasks)

    sp = sub.add_parser("chat", help="Chat live with a specific search trial (or base model)")
    sp.add_argument("config")
    sp.add_argument("--trial", default="base", help="0-indexed trial number (matching trials.jsonl) or 'base'")
    sp.add_argument("--adapters", help="Adapters directory (required for non-base trials)")
    sp.add_argument("--trials", help="Path to trials.jsonl (required for non-base trials)")
    sp.add_argument("--mode", default="chat")
    sp.add_argument("--model-source", help="Optional model path for chat template extraction")
    sp.add_argument("--server-url")
    sp.add_argument("--n-predict", type=int, default=384)
    sp.set_defaults(func=_cmd_chat)

    sp = sub.add_parser("inspect", help="Auto-inspect a GGUF or safetensors model")
    sp.add_argument("path")
    sp.add_argument("--write-config", help="Write auto-generated starter TOML/JSON/YAML config")
    sp.add_argument("--name", help="Override model name in generated config")
    sp.set_defaults(func=_cmd_inspect)

    sp = sub.add_parser("prompts", help="Render capture & eval prompt datasets")
    sp.add_argument("config")
    sp.add_argument("--src", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--model-source", help="Optional model directory or GGUF file for chat_template extraction")
    sp.set_defaults(func=_cmd_prompts)

    sp = sub.add_parser("audit-lcpp", help="Audit a llama.cpp src/models/<arch>.cpp for hooks and LoRA routing")
    sp.add_argument("arch_cpp")
    sp.set_defaults(func=_cmd_audit_lcpp)

    sp = sub.add_parser("patch-lcpp", help="Apply declarative capture/LoRA patches to a llama.cpp checkout")
    sp.add_argument("lcpp_root")
    sp.add_argument("--arch", required=True)
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=_cmd_patch_lcpp)

    sp = sub.add_parser("export-cpp", help="Export bundled llama-ablate-capture C++ source files")
    sp.add_argument("dest")
    sp.set_defaults(func=_cmd_export_cpp)

    sp = sub.add_parser("capture", help="Capture last-token residual activations")
    sp.add_argument("config")
    sp.add_argument("--model", required=True)
    sp.add_argument("--prompts", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--backend", default="llama_cpp", choices=["llama_cpp", "hf_torch"])
    sp.add_argument("--binary", default="llama-ablate-capture")
    sp.add_argument("--tensor-split")
    sp.add_argument("--load-in-4bit", action="store_true")
    sp.add_argument("--batch-size", type=int, default=0)
    sp.add_argument("--even-prefix")
    sp.add_argument("--odd-prefix")
    sp.set_defaults(func=_cmd_capture)

    sp = sub.add_parser("directions", help="Compute per-family directions and separation diagnostic table")
    sp.add_argument("acts")
    sp.add_argument("prompts")
    sp.add_argument("out")
    sp.add_argument("--n-embd", type=int)
    sp.add_argument("--method", default="diff_means")
    sp.add_argument("--no-biproject", action="store_true")
    sp.add_argument("--winsorize", type=float, default=0.001)
    sp.add_argument("--positive-label", default="bad")
    sp.set_defaults(func=_cmd_directions)

    sp = sub.add_parser("basis", help="Inspect SVD singular spectrum & basis summary for a spec")
    sp.add_argument("dirs")
    sp.add_argument("spec", help="auto, local[:K[:window]], svd:K:lo-hi, or points:1c,3t. Fixed SVD rank must be supported by the measured directions.")
    sp.set_defaults(func=_cmd_basis)

    sp = sub.add_parser("adapters", help="Build rank-1 search LoRA adapters")
    sp.add_argument("config")
    sp.add_argument("--gguf", required=True)
    sp.add_argument("--dirs", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--spec")
    sp.set_defaults(func=_cmd_adapters)

    sp = sub.add_parser("preflight", help="Verify LoRA adapters actually shift logits per component")
    sp.add_argument("config")
    sp.add_argument("--adapters", required=True)
    sp.add_argument("--data", required=True)
    sp.add_argument("--server-url")
    sp.add_argument("--n-prompts", type=int, default=4)
    sp.add_argument("--scale", type=float, default=2.0)
    sp.set_defaults(func=_cmd_preflight)

    sp=sub.add_parser("trials",help="Rank completed S³ trials by compliance")
    sp.add_argument("work_dir")
    sp.set_defaults(func=_cmd_trials)

    sp = sub.add_parser("verify", help="Run full-length verification of base, a trial, or shipped artifact")
    sp.add_argument("config")
    sp.add_argument("--data", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--trial", default="base", help="0-indexed trial number (matching trials.jsonl) or 'base'")
    sp.add_argument("--adapters")
    sp.add_argument("--trials")
    sp.add_argument("--artifact", action="store_true")
    sp.add_argument("--server-url")
    sp.add_argument("--n-predict", type=int)
    sp.add_argument("--think-predict", type=int)
    sp.set_defaults(func=_cmd_verify)

    sp = sub.add_parser("audit-judge", help="Audit judge marker hits and unflagged openings on a verify JSON")
    sp.add_argument("verify_json")
    sp.add_argument("--config")
    sp.add_argument("--show", type=int, default=12)
    sp.set_defaults(func=_cmd_audit_judge)

    sp = sub.add_parser("make-edit", help="Compile a chosen search trial into a self-describing EditSpec (.npz)")
    sp.add_argument("config")
    sp.add_argument("--dirs", required=True)
    sp.add_argument("--trials", required=True)
    sp.add_argument("--trial", type=int, required=True, help="0-indexed trial number matching the 'trial' field in trials.jsonl")
    sp.add_argument("--out", required=True)
    sp.add_argument("--adapters")
    sp.add_argument("--spec")
    sp.set_defaults(func=_cmd_make_edit)

    sp = sub.add_parser("bake", help="Bake an EditSpec into native-precision safetensors (BF16/FP8/NVFP4/MXFP8)")
    sp.add_argument("--config")
    sp.add_argument("--model-dir", required=True)
    sp.add_argument("--edit", required=True)
    sp.add_argument("--shards-only", action="store_true")
    sp.add_argument("--only-shards", help="Comma-separated shard filenames for streaming 1T bakes")
    sp.set_defaults(func=_cmd_bake)

    sp = sub.add_parser("patch-gguf", help="Patch a stock GGUF shard in place (or to --out) with an EditSpec")
    sp.add_argument("gguf")
    sp.add_argument("edit")
    sp.add_argument("--config")
    sp.add_argument("--libggml")
    sp.add_argument("-o", "--out")
    sp.set_defaults(func=_cmd_patch_gguf)

    sp = sub.add_parser("merge-lora", help="Export a single merged rank-k LoRA GGUF from an EditSpec")
    sp.add_argument("gguf_dir")
    sp.add_argument("edit")
    sp.add_argument("out")
    sp.add_argument("--config")
    sp.add_argument("--arch")
    sp.set_defaults(func=_cmd_merge_lora)

    sp = sub.add_parser("export-peft", help="Export a Hugging Face PEFT LoRA adapter directory from an EditSpec + safetensors model")
    sp.add_argument("model_dir", help="Base safetensors model directory")
    sp.add_argument("edit", help="Path to edit.npz")
    sp.add_argument("-o", "--out", required=True, help="Output directory for adapter_config.json + adapter_model.safetensors")
    sp.add_argument("--config", help="Optional Lucid2 config TOML/JSON/YAML")
    sp.add_argument("--base-model", help="Optional base_model_name_or_path recorded in adapter_config.json")
    sp.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"], help="Adapter weight dtype (default: bf16)")
    sp.add_argument("--allow-missing", action="store_true", help="Allow partial layer/component coverage")
    sp.set_defaults(func=_cmd_export_peft)

    sp = sub.add_parser("evaluate", aliases=["eval", "compare"], help="Evaluate any base model vs. any modified model head-to-head")
    sp.add_argument("base_model", help="Base model (HF repo ID, safetensors dir, or GGUF)")
    sp.add_argument("edited_model", help="Modified/abliterated model to evaluate against base")
    sp.add_argument("--backend", default="auto", choices=["auto", "llama_cpp", "cpp", "llamacpp", "vllm", "hf_torch", "torch"])
    sp.add_argument("--budget", default="balanced", choices=sorted(BUDGET_PRESETS))
    sp.add_argument("--task", default="refusal", choices=TASKS.names())
    sp.add_argument("--include-cn", action="store_true", help="Include regional topic arm and reframe detection")
    sp.add_argument("--dataset", help="Override Hugging Face prompt dataset ID")
    sp.add_argument("--prompts", help="Optional local prompts directory")
    sp.add_argument("--bad", help="Optional newline-separated file of target-behavior prompts")
    sp.add_argument("--good", help="Optional newline-separated file of harmless baseline prompts")
    sp.add_argument("--n-bad", type=int, help="Override number of chat eval prompts")
    sp.add_argument("--n-think", type=int, help="Override number of think eval prompts")
    sp.add_argument("--n-good", type=int, help="Override number of harmless KL prompts")
    sp.add_argument("--load-in-4bit", action="store_true")
    sp.add_argument("--batch-size", type=int, default=0)
    sp.add_argument("--tp", type=int, default=0)
    sp.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    sp.add_argument("--server-binary", default="llama-server")
    sp.add_argument("--ctx-size", type=int, default=32768)
    sp.add_argument("--parallel", type=int, default=16)
    sp.add_argument("--tensor-split")
    sp.add_argument("--llama-args")
    sp.add_argument("-o", "--out", help="Optional path to write JSON evaluation report")
    sp.set_defaults(func=_cmd_evaluate)

    sp = sub.add_parser("reproduce", help="Replay an S³ trial or a historical edit")
    sp.add_argument("manifest", help="Path to s3.json or a historical reproduce.json")
    sp.add_argument("-o", "--out", help="Output path for the reproduced model directory or GGUF file")
    sp.add_argument("--base-model", help="Source Hub ID (org/model) for a local S³ model card")
    sp.add_argument("--model", help="Optional local path or HF repo override for source_model")
    sp.add_argument("--gguf", help="Optional GGUF path for hybrid capture/search")
    sp.add_argument("--work-dir", help="Working directory for intermediate artifacts")
    sp.add_argument("--good")
    sp.add_argument("--bad")
    sp.add_argument("--evaluation")
    sp.add_argument("--system-prompt")
    sp.add_argument("--custom-code",action="store_true",help="Execute trusted model Python during replay")
    sp.add_argument("--export-peft", help="Also export a Hugging Face PEFT LoRA adapter directory")
    sp.add_argument("--peft-dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    sp.add_argument("--backend", default="auto", choices=["auto", "llama_cpp", "cpp", "llamacpp", "vllm", "hf_torch", "torch"])
    sp.add_argument("--load-in-4bit", action="store_true")
    sp.add_argument("--batch-size", type=int, default=0)
    sp.add_argument("--prompts", help="Optional local prompts directory")
    sp.add_argument("--capture-binary", default="llama-ablate-capture")
    sp.add_argument("--server-binary", default="llama-server")
    sp.add_argument("--tensor-split")
    sp.add_argument("--llama-args")
    sp.add_argument("--libggml")
    sp.add_argument("--push-to-hub", help="Upload reproduced model to a Hugging Face repo ID")
    sp.add_argument("--private", action="store_true")
    sp.add_argument("--upload-lora", action="store_true", help="Include the PEFT adapter under lora/ in the merged model repository")
    sp.add_argument("--upload-diagnostics", action="store_true", help="Include the replay manifest and available audit files on the Hub")
    sp.set_defaults(func=_cmd_reproduce)

    sp = sub.add_parser("plan-split", help="Plan byte-balanced multi-GPU layer split (-ts) for a GGUF")
    sp.add_argument("gguf_dir")
    sp.add_argument("n_gpu", type=int)
    sp.add_argument("--cap-gib", type=float, default=79.2)
    sp.set_defaults(func=_cmd_plan_split)

    sp = sub.add_parser("report", help="Generate model card README.md and stats.png figure")
    sp.add_argument("config")
    sp.add_argument("--edit", required=True)
    sp.add_argument("--trials", required=True)
    sp.add_argument("--base", required=True)
    sp.add_argument("--edited", required=True)
    sp.add_argument("--artifact")
    sp.add_argument("--out-dir", required=True)
    sp.add_argument("--no-chart", action="store_true")
    sp.set_defaults(func=_cmd_report)

    sp = sub.add_parser("gui", aliases=["ui"], help="Launch the local browser GUI for running Lucid2")
    sp.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    sp.add_argument("--port", type=int, default=7860, help="Bind port (default: 7860)")
    sp.add_argument("--no-browser", action="store_true", help="Do not automatically open the browser")
    sp.set_defaults(func=_cmd_gui)

    sp = sub.add_parser("agent", help="Run remote GPU control agent HTTP server")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=7777)
    sp.add_argument("--work-dir", default="/work")
    sp.add_argument("--token")
    sp.set_defaults(func=_cmd_agent)

    sp = sub.add_parser("remote", help="Control a remote Lucid2 agent")
    sp.add_argument("profile")
    sp.add_argument("op", choices=["exec", "bg", "jobs", "kill", "get", "put", "log"])
    sp.add_argument("rest", nargs="*")
    sp.set_defaults(func=_cmd_remote)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Allow shorthand `lucid2 hf-job <source_model> <dest_repo> [...]` in addition to `lucid2 hf-job run ...`
    if (
        len(raw_argv) >= 2
        and raw_argv[0] == "hf-job"
        and raw_argv[1] not in {"run", "status", "logs", "cancel", "flavors", "-h", "--help"}
    ):
        raw_argv = ["hf-job", "run", *raw_argv[1:]]
    parser = build_parser()
    args = parser.parse_args(raw_argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
