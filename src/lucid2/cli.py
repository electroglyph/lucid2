"""Unified `lucid2` command-line interface for end-to-end LLM behavioral realignment."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

from lucid2.auto import BUDGET_PRESETS, realign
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
from lucid2.infra.remote import RemoteClient
from lucid2.search.study import DEFAULT_MAX_KLD, ranking
from lucid2.search.runner import DEFAULT_EVALUATION_DATASET, Settings
from lucid2.reporting.reproduce import replay_s3


def _kl_arguments(parser):
    from lucid2.search.kld import MODES, STRATEGIES

    parser.add_argument(
        "--kl-mode",
        choices=MODES,
        help="Screen with first-token KL, a continuation mean (default), a weighted mean or adaptive remeasurement",
    )
    parser.add_argument(
        "--kl-tokens",
        type=int,
        help="Stock prefix length for continuation screening (default 16)",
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
    settings = Settings.load(
        args.config,
        batch_size=args.batch_size,
        seed=args.seed,
        max_tokens=args.max_tokens,
        startup=args.startup,
        calibration=args.calibration,
        custom_code=args.custom_code,
        system_prompt=args.system_prompt,
        sparrow=args.sparrow,
        sparrow_trials=args.sparrow_trials,
        joint_writers=args.joint_writers,
        reasoning_calibration=args.reasoning_calibration,
        drift_tokens=args.drift_tokens,
        top_k=args.top_k,
        top_p=args.top_p,
        temperature=args.temperature,
        compact_edit=args.compact_edit,
        lora=args.lora,
        **_kl_options(args),
    )
    result = realign(
        args.model,
        base_model=args.base_model,
        output=args.out,
        work_dir=args.work_dir,
        settings=settings,
        principal_adapter=args.principal_adapter,
        budget=args.budget,
        n_trials=args.trials,
        refinement_trials=args.refinement_trials,
        good=args.good,
        bad=args.bad,
        evaluation=args.evaluation,
        kl_prompts=args.kl_prompts,
        max_kld=args.max_kld,
        early_stop_patience=args.early_stop_patience,
        ram_limit_gib=args.ram_limit_gib,
        min_improvement=args.min_improvement,
        holdout=args.holdout,
        refinement_pool=args.refinement_pool,
        archive=args.archive,
        archive_repo=args.archive_repo,
        finalist_count=args.finalist_count, finalist_tolerance=args.finalist_tolerance,
        final_passes=args.final_passes,
        max_final_passes=args.max_final_passes,
        trial=args.trial,
        interactive=args.interactive,
        push_to_hub=args.push_to_hub,
        hub_private=args.private,
        upload_diagnostics=args.upload_diagnostics,
        upload_lora=args.upload_lora,
        diagnostics_interval=args.diagnostics_interval,
        hub_revision=args.revision,
    )
    print(json.dumps(asdict(result), default=str, indent=2))
    return 0 if result.artifact else 1


def _cmd_chat(args):
    import signal
    from threading import current_thread, main_thread

    from lucid2.chat_terminal import chat_diagnostics

    # A parent process can leave SIGINT ignored across exec.
    handle_interrupt = current_thread() is main_thread()
    if handle_interrupt:
        previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with chat_diagnostics(args.raw_stderr):
            return _run_chat(args)
    except KeyboardInterrupt:
        print(flush=True)
        return 130
    finally:
        if handle_interrupt:
            signal.signal(signal.SIGINT, previous)


def _run_chat(args):
    if args.max_tokens < 1:
        raise SystemExit("--max-tokens must be positive")
    print(
        f"[lucid2] Initializing chat | Output limit {args.max_tokens:,} tokens per turn "
        "(including thinking) | /max-tokens N",
        file=sys.stderr, flush=True,
    )
    try:
        from lucid2.chat import chat
    except (ImportError, OSError) as exc:
        raise SystemExit(
            f"Cannot load chat dependencies with {sys.executable}: {exc}\n"
            "In a clean environment run uv pip install --torch-backend=auto lucid2-toolkit. "
            "See https://electroglyph.github.io/lucid2/docs/getting-started/"
        ) from exc

    try:
        chat(args.model, thinking=args.thinking, max_tokens=args.max_tokens, show_thinking=args.show_thinking)
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc
    return 0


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

    print(
        push_model_to_hub(
            args.export,
            args.repo_id,
            private=args.private,
            source_model=args.source,
            base_model=args.base_model,
            upload_diagnostics=args.upload_diagnostics,
            upload_lora=args.upload_lora,
        )
    )
    return 0


def _cmd_trials(args):
    print(json.dumps(ranking(args.work_dir), indent=2))
    return 0


def _cmd_hf_job_run(args: argparse.Namespace) -> int:
    spec = HFJobSpec(
        source_model=args.source_model,
        **{key: getattr(args, key) for key in JOB_SETTINGS},
        good=args.good,
        bad=args.bad,
        custom_code=args.custom_code,
        principal_adapter=args.principal_adapter,
        dest_repo=args.dest_repo,
        early_stop_patience=args.early_stop_patience,
        ram_limit_gib=args.ram_limit_gib,
        min_improvement=args.min_improvement,
        holdout=args.holdout,
        refinement_pool=args.refinement_pool,
        archive=args.archive,
        archive_repo=args.archive_repo,
        finalist_count=args.finalist_count, finalist_tolerance=args.finalist_tolerance,
        final_passes=args.final_passes,
        max_final_passes=args.max_final_passes,
        flavor=args.flavor,
        timeout=args.timeout,
        budget=args.budget,
        n_trials=args.trials,
        refinement_trials=args.refinement_trials,
        n_startup_trials=args.startup,
        batch_size=args.batch_size,
        dataset=args.dataset,
        kl_prompts=args.kl_prompts,
        max_kld=args.max_kld,
        **_kl_options(args),
        revision=args.revision,
        private=args.private,
        upload_diagnostics=args.upload_diagnostics,
        upload_lora=args.upload_lora,
        diagnostics_interval=args.diagnostics_interval,
        image=args.image,
        lucid2_source=args.lucid2_source
        or os.environ.get("LUCID2_PACKAGE_SOURCE", "lucid2-toolkit"),
        namespace=args.namespace,
    )
    if args.emit_script:
        out_p = Path(args.emit_script)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(render_hf_uv_script(spec, token=args.token), encoding="utf-8")
        print(f"Wrote standalone UV job script to {out_p}")
        print(
            f"Run on HF Jobs with:\n"
            f"  hf jobs uv run --flavor {spec.flavor} --timeout {spec.timeout} -s HF_TOKEN -- {out_p}"
        )
        return 0
    if args.dry_run:
        preview = format_hf_cli_command(spec, token=args.token)
        print(f"Source:   {spec.source_model}")
        print(f"Dest:     {spec.dest_repo} ({'private' if spec.private else 'public'})")
        print(f"Flavor:   {spec.flavor} (timeout {spec.timeout})")
        print(f"Study:    S³ (budget {spec.budget})")
        print(f"Image:    {spec.image}")
        print("\nEquivalent `hf jobs run` command:")
        print(preview)
        return 0
    handle = submit_hf_job(spec, token=args.token, follow=args.follow)
    print(f"Submitted HF Job: {handle.job_id}")
    print(f"Dashboard:        {handle.url}")
    print(
        f"Source -> Dest:   {handle.source_model} -> {handle.dest_repo} ({handle.flavor})"
    )
    if not args.follow and handle.job_id:
        print(f"Stream logs with: lucid2 hf-job logs {handle.job_id} --follow")
    return 0


def _cmd_hf_job_status(args: argparse.Namespace) -> int:
    info = inspect_hf_job(args.job_id, namespace=args.namespace, token=args.token)
    print(json.dumps(info, indent=2))
    return 0


def _cmd_hf_job_logs(args: argparse.Namespace) -> int:
    stream_hf_job_logs(
        args.job_id, namespace=args.namespace, follow=args.follow, token=args.token
    )
    return 0


def _cmd_hf_job_cancel(args: argparse.Namespace) -> int:
    cancel_hf_job(args.job_id, namespace=args.namespace, token=args.token)
    print(f"Cancelled HF Job {args.job_id}")
    return 0


def _cmd_hf_job_flavors(_args: argparse.Namespace) -> int:
    print(format_hf_flavors_table())
    return 0


def _cmd_reproduce(args: argparse.Namespace) -> int:
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    options = {
        k: getattr(args, k) for k in ("good", "bad", "evaluation", "refinement_pool") if getattr(args, k)
    }
    result = replay_s3(
        manifest,
        base_model=args.base_model,
        model=args.model,
        work_dir=args.work_dir,
        output=args.out,
        custom_code=args.custom_code,
        system_prompt=args.system_prompt,
        push_to_hub=args.push_to_hub,
        hub_private=args.private,
        upload_diagnostics=args.upload_diagnostics,
        upload_lora=args.upload_lora,
        **options,
    )
    print(json.dumps(result.artifact, indent=2))
    return 0 if result.artifact else 1


def _cmd_gui(args: argparse.Namespace) -> int:
    from lucid2.gui import serve_gui

    serve_gui(host=args.host, port=args.port, open_browser=not args.no_browser)
    return 0


def _cmd_agent(args: argparse.Namespace) -> int:
    token = args.token or os.environ.get("AGENT_TOKEN")
    if not token:
        raise SystemExit("Provide --token or set AGENT_TOKEN")
    srv = ControlAgentServer(
        token, host=args.host, port=args.port, work_dir=args.work_dir
    )
    print(f"Lucid2 agent listening on {args.host}:{srv.bound_port}", flush=True)
    srv.serve_forever()
    return 0


def _cmd_remote(args: argparse.Namespace) -> int:
    rc = RemoteClient.from_profile(args.profile)
    op = args.op
    if op == "exec":
        code, out = rc.exec(
            args.rest[0], timeout=int(args.rest[1]) if len(args.rest) > 1 else 600
        )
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
        sys.stdout.write(
            rc.tail_log(
                args.rest[0], lines=int(args.rest[1]) if len(args.rest) > 1 else 40
            )
        )
        return 0
    raise SystemExit(f"Unknown remote op: {op}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="lucid2", description="Shared Subspace Steering (S³) for language models"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    from lucid2.chat_terminal import DEFAULT_MAX_TOKENS

    chat = sub.add_parser(
        "chat", help="Chat with a local model in the terminal",
        epilog="Use /new to start a fresh conversation. Press Ctrl+C or type /exit to quit.",
    )
    chat.add_argument("model", help="Local checkpoint directory or supported GGUF file")
    chat.add_argument("--thinking", default="auto", help="Initial thinking mode (default auto). Use /thinking to list supported modes")
    chat.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="Output tokens per turn including thinking (default %(default)s). Change with /max-tokens N")
    chat.add_argument("--show-thinking", action=argparse.BooleanOptionalAction, default=True, help="Stream thinking before replies (default on, toggle with /show-thinking)")
    chat.add_argument("--raw-stderr", action="store_true", help="Show all native diagnostics, including known ROCm startup noise")
    chat.set_defaults(func=_cmd_chat)

    restore_edit = sub.add_parser(
        "apply-edit", help="Rebuild weights from stock and a compact Lucid2 edit"
    )
    restore_edit.add_argument("model")
    restore_edit.add_argument("edit")
    restore_edit.add_argument("-o", "--out", required=True)
    restore_edit.set_defaults(func=_cmd_apply_edit)

    sp = sub.add_parser(
        "run", aliases=["search"], help="Search or replay Shared Subspace Steering (S³)"
    )
    sp.add_argument("model", help="Hub repo ID, local checkpoint directory or supported GGUF file")
    sp.add_argument("-o", "--out", help="Directory for the edited model")
    sp.add_argument("--work-dir", default="lucid2_work")
    sp.add_argument("--budget", choices=sorted(BUDGET_PRESETS), default="balanced")
    sp.add_argument(
        "--trials", type=int, help="Base trial total, at least the base attempts already used (0 for SPARROW only)"
    )
    sp.add_argument(
        "--base-model",
        help="Source Hub ID (org/model) for a local checkpoint’s model card",
    )
    sp.add_argument("--config", help="S³ TOML settings")
    sp.add_argument(
        "--startup",
        type=int,
        help="Planned base trials (0 starts adaptive base proposals immediately). New studies start joint and oblique coverage with local directions. SPARROW has its own startup.",
    )
    sp.add_argument("--batch-size", type=int, help="Rows per batch. Omit on resume to reuse the original size.")
    sp.add_argument("--good", default="mlabonne/harmless_alpaca")
    sp.add_argument("--bad", default="mlabonne/harmful_behaviors")
    sp.add_argument("--evaluation", default=DEFAULT_EVALUATION_DATASET)
    _kl_arguments(sp)
    sp.add_argument(
        "--max-kld",
        type=float,
        default=DEFAULT_MAX_KLD,
        help="Require measured mean KL below this many nats (default: %(default)s)",
    )
    sp.add_argument(
        "--kl-prompts",
        help="Override the bundled KL controls with a text file, JSONL or dataset",
    )
    sp.add_argument(
        "--trial", type=int, help="Replay an existing completed trial without searching"
    )
    sp.add_argument("--interactive", action="store_true")
    sp.add_argument("--push-to-hub")
    sp.add_argument("--private", action="store_true")
    sp.add_argument(
        "--upload-lora",
        action="store_true",
        help="Include the PEFT adapter under lora/ in the merged model repository",
    )
    sp.add_argument(
        "--upload-diagnostics",
        action="store_true",
        help="Publish screening progress, the resumable journal with per-row metrics, the final audit and the replay manifest",
    )
    sp.add_argument(
        "--diagnostics-interval",
        type=int,
        default=10,
        help="Completed trials per progress upload (0 for final diagnostics only)",
    )
    sp.add_argument("--revision")
    sp.set_defaults(func=_cmd_run)

    upload = sub.add_parser(
        "upload", help="Publish an existing export without running search"
    )
    upload.add_argument("export", help="Export directory or GGUF file")
    upload.add_argument("repo_id", help="Destination model repository")
    upload.add_argument(
        "--base-model", help="Source Hub ID (org/model) for the model card"
    )
    upload.add_argument(
        "--source",
        help="Original local checkpoint for exports without a recorded weight format",
    )
    upload.add_argument(
        "--private", action="store_true", help="Require a private destination"
    )
    upload.add_argument(
        "--upload-lora",
        action="store_true",
        help="Include the PEFT adapter under lora/ in the merged model repository",
    )
    upload.add_argument(
        "--upload-diagnostics",
        action="store_true",
        help="Include the replay manifest and available audit files",
    )
    upload.add_argument(
        "--archive", action="store_true", help="Retry a study ZIP upload to a dataset"
    )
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
        help="Submit a remote S³ study on Hugging Face Jobs (shorthand: `lucid2 hf-job <source> <dest>`)",
    )
    sp_hfr.add_argument(
        "source_model", help="Source Hugging Face model repo ID (e.g. Qwen/Qwen3-8B)"
    )
    sp_hfr.add_argument(
        "dest_repo",
        help="Destination Hugging Face model repo ID (e.g. you/Qwen3-8B-Lucid2)",
    )
    sp_hfr.add_argument(
        "--flavor",
        default=DEFAULT_HF_JOB_FLAVOR,
        help=f"HF Jobs GPU flavor (default: {DEFAULT_HF_JOB_FLAVOR})",
    )
    sp_hfr.add_argument(
        "--timeout",
        default=DEFAULT_HF_JOB_TIMEOUT,
        help=f"Job timeout (default: {DEFAULT_HF_JOB_TIMEOUT})",
    )
    sp_hfr.add_argument("--budget", default="balanced", choices=sorted(BUDGET_PRESETS))
    sp_hfr.add_argument(
        "--trials", type=int, help="Base trial total including startup and prior base attempts (0 for SPARROW only)"
    )
    sp_hfr.add_argument(
        "--startup",
        type=int,
        help="Planned base trials (0 starts adaptive base proposals immediately). New studies start joint and oblique coverage with local directions. SPARROW has its own startup.",
    )
    sp_hfr.add_argument("--good", help="Reference calibration source")
    sp_hfr.add_argument("--bad", help="Target calibration source")
    for command in (sp, sp_hfr):
        command.add_argument(
            "--principal-adapter",
            help="Seed rank-one refits from a PEFT LoRA directory or org/adapter@revision (Hub only on Jobs)",
        )
        command.add_argument(
            "--custom-code",
            action="store_true",
            help="Execute trusted Python from the model directory",
        )
        command.add_argument(
            "--system-prompt",
            help="Override the system message, including with an empty string",
        )
        for flag in ("seed", "calibration", "max-tokens"):
            command.add_argument("--" + flag, type=int)
        command.add_argument(
            "--drift-tokens",
            type=int,
            help="Stock continuation length for finalist KLD (default 32, 0 disables)",
        )
        for name, help_text in (
            ("sparrow", "Include experimental SPARROW token-level ridge fitting on measured attention and feed-forward outputs, including verified causal filters, repeated writers, shared gates, stream propagation, hybrid attention subsets and router protection (default off)"),
            ("joint-writers", "Search measured combinations of residual writers"),
            (
                "reasoning-calibration",
                "Probe additional reasoning modes for joint, oblique and SPARROW fits",
            ),
            ("compact-edit", "Save a reconstructable edit with compatible exports"),
            ("lora", "Also export a PEFT adapter for compatible low-rank edits"),
        ):
            command.add_argument(
                "--" + name,
                action=argparse.BooleanOptionalAction,
                default=None,
                help=help_text,
            )
        command.add_argument(
            "--temperature", type=float, help="Sampling temperature (default 0.7)"
        )
        command.add_argument("--top-p", type=float, help="Nucleus probability (default 0.95)")
        command.add_argument("--top-k", type=int, help="Sampling shortlist size (default 0 disables)")
        command.add_argument(
            "--sparrow-trials", type=int,
            help="Additional attempts interleaved with base search. --sparrow alone shares --trials adaptively using results and trial durations. A positive count enables SPARROW, 0 disables it even with --sparrow. Writer and source probes share this budget. Paired refinement checks can add generation passes.",
        )
        command.add_argument(
            "--refinement-trials",
            type=int,
            default=20,
            help="Refinement total including prior refinement attempts (default 20, 0 disables)",
        )
        command.add_argument(
            "--early-stop-patience",
            type=int,
            help="Stop base search after this many stagnant adaptive trials",
        )
        command.add_argument(
            "--ram-limit-gib",
            type=float,
            help="Process RAM threshold in GiB. Clean caches and pause if still over before another trial.",
        )
        command.add_argument(
            "--min-improvement",
            type=float,
            help="Negligible compliance gain in [0,1] for early stopping",
        )
        command.add_argument(
            "--holdout", type=str, help="Separate held-out evaluation JSONL or dataset"
        )
        command.add_argument(
            "--refinement-pool",
            help=(
                "Separate JSONL or Hub source with text and keywords for SPARROW answer folds. "
                "Requires SPARROW and uses the additional refinement budget. Included in the study ZIP."
            ),
        )
        archives = command.add_mutually_exclusive_group()
        archives.add_argument(
            "--no-archive",
            dest="archive",
            action="store_false",
            help="Skip the default local study ZIP containing inputs and results",
        )
        archives.add_argument(
            "--archive-repo",
            type=str,
            help="HF dataset for study inputs, code, journal and results (public by default)",
        )
        command.add_argument(
            "--finalist-count",
            type=int,
            help="Maximum distinct paired candidates (default 20, 0 skips paired passes)",
        )
        command.add_argument(
            "--finalist-tolerance", type=float,
            help="Paired compliance loss allowed for lower KLD below 100%% compliance (default 0.01). Perfect paired results always win over imperfect ones.",
        )
        command.add_argument(
            "--final-passes",
            type=int,
            help="Fresh paired passes per finalist (default 10)",
        )
        command.add_argument(
            "--max-final-passes",
            type=int,
            help="Maximum paired passes for close contenders (default 40)",
        )
    sp_hfr.add_argument("--batch-size", type=int, default=0)
    _kl_arguments(sp_hfr)
    sp_hfr.add_argument(
        "--max-kld",
        type=float,
        default=DEFAULT_MAX_KLD,
        help="Require measured mean KL below this many nats (default: %(default)s)",
    )
    sp_hfr.add_argument(
        "--kl-prompts", help="Override the bundled KL controls with a dataset"
    )
    sp_hfr.add_argument(
        "--dataset", help="Override prompt dataset ID on Hugging Face Hub"
    )
    sp_hfr.add_argument("--revision", help="Optional source model branch/tag/commit")
    sp_hfr.add_argument(
        "--private", action="store_true", help="Create destination repo as private"
    )
    sp_hfr.add_argument(
        "--upload-lora",
        action="store_true",
        help="Include the PEFT adapter under lora/ in the merged model repository",
    )
    sp_hfr.add_argument(
        "--upload-diagnostics",
        action="store_true",
        help="Publish screening progress, the resumable journal with per-row metrics, the final audit and the replay manifest",
    )
    sp_hfr.add_argument(
        "--diagnostics-interval",
        type=int,
        default=10,
        help="Completed trials per progress upload (0 for final diagnostics only)",
    )
    sp_hfr.add_argument(
        "--image", default=DEFAULT_HF_JOB_IMAGE, help="Docker image for the HF Job"
    )
    sp_hfr.add_argument(
        "--lucid2-source",
        help="Pip package, git+https URL or local Lucid2 source tree (Git checkouts bundle tracked sources)",
    )
    sp_hfr.add_argument(
        "--namespace",
        help="Optional Hugging Face organization/user namespace to bill the job to",
    )
    sp_hfr.add_argument(
        "--token", help="Hugging Face token (defaults to HF_TOKEN or cached login)"
    )
    sp_hfr.add_argument(
        "--follow", action="store_true", help="Stream live logs after submitting"
    )
    sp_hfr.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved job config and `hf jobs run` command without submitting",
    )
    sp_hfr.add_argument(
        "--emit-script",
        help="Write a standalone PEP 723 UV script for `hf jobs uv run` instead of submitting",
    )
    sp_hfr.set_defaults(func=_cmd_hf_job_run)

    sp_hfs = hf_sub.add_parser("status", help="Inspect status of an HF Job")
    sp_hfs.add_argument("job_id")
    sp_hfs.add_argument("--namespace")
    sp_hfs.add_argument("--token")
    sp_hfs.set_defaults(func=_cmd_hf_job_status)

    sp_hfl = hf_sub.add_parser("logs", help="Fetch or stream logs from an HF Job")
    sp_hfl.add_argument("job_id")
    sp_hfl.add_argument(
        "--follow", action="store_true", help="Stream logs until the job finishes"
    )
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

    sp = sub.add_parser("trials", help="Rank completed S³ trials by compliance")
    sp.add_argument("work_dir")
    sp.set_defaults(func=_cmd_trials)

    sp = sub.add_parser("reproduce", help="Replay a verified S³ trial")
    sp.add_argument("manifest", help="Path to the exported s3.json manifest")
    sp.add_argument("-o", "--out", help="Directory for the verified model export")
    sp.add_argument(
        "--base-model", help="Source Hub ID (org/model) for a local S³ model card"
    )
    sp.add_argument(
        "--model",
        help="Original checkpoint path or Hub ID (optional for a restored Hub study)",
    )
    sp.add_argument("--work-dir", help="Directory containing s3.journal")
    sp.add_argument("--good")
    sp.add_argument("--bad")
    sp.add_argument("--evaluation")
    sp.add_argument(
        "--refinement-pool",
        help="Original SPARROW refinement source. Restored archives supply it automatically.",
    )
    sp.add_argument("--system-prompt")
    sp.add_argument(
        "--custom-code",
        action="store_true",
        help="Execute trusted model Python during replay",
    )
    sp.add_argument(
        "--push-to-hub", help="Upload reproduced model to a Hugging Face repo ID"
    )
    sp.add_argument("--private", action="store_true")
    sp.add_argument(
        "--upload-lora",
        action="store_true",
        help="Include the PEFT adapter under lora/ in the merged model repository",
    )
    sp.add_argument(
        "--upload-diagnostics",
        action="store_true",
        help="Include the replay manifest and available audit files on the Hub",
    )
    sp.set_defaults(func=_cmd_reproduce)

    sp = sub.add_parser(
        "gui", aliases=["ui"], help="Launch the local browser GUI for running Lucid2"
    )
    sp.add_argument(
        "--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)"
    )
    sp.add_argument("--port", type=int, default=7860, help="Bind port (default: 7860)")
    sp.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the browser",
    )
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
        and raw_argv[1]
        not in {"run", "status", "logs", "cancel", "flavors", "-h", "--help"}
    ):
        raw_argv = ["hf-job", "run", *raw_argv[1:]]
    parser = build_parser()
    args = parser.parse_args(raw_argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
