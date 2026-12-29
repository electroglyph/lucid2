"""Run a local or Hub S³ study and optionally publish the verified export."""

from __future__ import annotations

import os
from dataclasses import replace
from uuid import uuid4
from pathlib import Path
from typing import Optional

from lucid2.infra.hub import PeriodicDiagnostics, push_model_to_hub
from lucid2.search.study import (
    BUDGET_PRESETS as BUDGET_PRESETS,
    DEFAULT_MAX_KLD,
    has_journal,
    resolve_budget,
    validate_max_kld,
    validate_ram_limit,
)
from lucid2.search.runner import RealignResult, Settings, run_search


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
    """Download or resolve a Hugging Face model repo to a local snapshot directory."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "Downloading Hugging Face repos requires huggingface_hub: uv pip install --torch-backend=auto lucid2-toolkit"
        ) from exc
    local_dir = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        token=token or os.environ.get("HF_TOKEN") or None,
        ignore_patterns=[
            "*.msgpack",
            "*.h5",
            "*.ot",
            "flax_model*",
            "tf_model*",
            "rust_model*",
        ],
    )
    return Path(local_dir)


def realign(
    model,
    *,
    output=None,
    work_dir="lucid2_work",
    budget="balanced",
    n_trials=None,
    refinement_trials=20,
    sparrow_trials=None,
    n_startup_trials=None,
    early_stop_patience=None,
    ram_limit_gib=None,
    min_improvement=None,
    holdout=None,
    refinement_pool=None,
    archive=True,
    archive_repo=None,
    finalist_count=None,
    finalist_tolerance=None,
    final_passes=None,
    max_final_passes=None,
    max_kld=DEFAULT_MAX_KLD,
    selection_max_kld=None,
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
    recover_from=None,
    diagnostics_interval=10,
    **kwargs,
) -> RealignResult:
    """Rescore distinct KL-eligible finalists with fresh paired generation seeds.

    Set settings.batch_size to change the execution batch size on resume.
    resume_only requires an existing journal. Upload retries must match the original request.
    On resume, n_trials and refinement_trials can be reduced to the attempts
    already used in each phase. Keep sparrow_trials unchanged.
    n_trials is the base budget. n_startup_trials overrides settings.startup within it.
    SPARROW shares n_trials using observed rewards and trial durations when enabled. An explicit positive sparrow_trials
    adds a fixed number of attempts and overrides settings.sparrow_trials and the switch. Zero disables SPARROW.
    Use n_trials=0 to skip base search with an explicit positive SPARROW count and eligible writers. Set refinement_trials=0
    to skip the separate additive phase, which defaults to 20 attempts.
    Supply refinement_pool with disjoint text and keywords rows to let native
    SPARROW edits compete for answer folds within that same additive budget.
    require_lora=True requests adapter upload and prevents merged-only publication.
    If required LoRA export fails, the result includes the saved export and no Hub URL.
    For local models, base_model="org/model" links the source on the model card.
    Supply kl_prompts to replace the built-in controls. Replay uses the recorded limit.
    A principal_adapter directory or Hub ID seeds rank-one writer refits.
    """
    validate_max_kld(max_kld)
    if selection_max_kld is not None:
        if validate_max_kld(selection_max_kld) >= max_kld or kwargs.get("trial") is not None:
            raise ValueError("selection_max_kld requires a stricter limit and automatic selection")
        resume_only = True
    validate_ram_limit(ram_limit_gib)
    if push_to_hub and str(model).strip().casefold() == push_to_hub.strip().casefold():
        raise ValueError("Choose a destination different from the source model")
    work = Path(work_dir).expanduser().resolve()
    recovery = None
    if recover_from and not has_journal(work):
        from lucid2.search.recovery import restore

        recovery = restore(work, recover_from, hub_token)
    if selection_max_kld is not None and not has_journal(work):
        raise FileNotFoundError("Reselection requires a completed s3.journal")
    if resume_only and not has_journal(work) and recovery is None:
        raise FileNotFoundError(
            f"No s3.journal in {work}. Refusing to start a new study."
        )
    if archive_repo and not archive:
        raise ValueError("archive_repo requires archive=True")
    settings = settings or Settings()
    if sparrow_trials is not None:
        settings = replace(settings, sparrow_trials=sparrow_trials)
    n_trials = resolve_budget(
        budget, n_trials, refinement_trials, early_stop_patience, min_improvement,
        # Manual replay recovers the phase settings from its journal in run_search.
        sparrow=bool(settings.sparrow_trials) or kwargs.get("trial") is not None,
    )
    if require_lora:
        upload_lora = True
    if upload_lora:
        if not push_to_hub:
            raise ValueError("upload_lora requires a destination repository")
        settings = replace(settings, lora=True)
    if n_startup_trials is not None:
        settings = replace(settings, startup=n_startup_trials)
    diagnostics = None
    if upload_diagnostics:
        diagnostics = PeriodicDiagnostics(
            push_to_hub,
            interval=diagnostics_interval if push_to_hub else 0,
            token=hub_token,
            private=hub_private,
        )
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
            and refinement_pool is None
            and not kwargs.get("interactive")
            and kwargs.get("trial") is None
            and kwargs.keys()
            <= {"good", "bad", "evaluation", "kl_prompts", "trial", "interactive"}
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
                    count=finalist_count, tolerance=finalist_tolerance, passes=final_passes, maximum=max_final_passes
                ),
                publication_key,
                selection_max_kld=selection_max_kld,
                refinement_trials=refinement_trials,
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
    result = run_search(
        model,
        work_dir=work_dir,
        output=output,
        max_kld=max_kld,
        selection_max_kld=selection_max_kld,
        hub_token=hub_token,
        early_stop_patience=early_stop_patience,
        ram_limit_gib=ram_limit_gib,
        min_improvement=min_improvement,
        holdout=holdout,
        refinement_pool=refinement_pool,
        archive=archive,
        archive_repo=archive_repo,
        _archive_source=archive_source,
        base_model=base_model,
        diagnostics=diagnostics,
        recovery=recovery,
        archive_private=hub_private,
        finalist_count=finalist_count, finalist_tolerance=finalist_tolerance,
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
            reason = (result.artifact or {}).get(
                "lora_unavailable", "No adapter was exported"
            )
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
        if upload_diagnostics and isinstance(getattr(result, "work_dir", None), Path) and has_journal(result.work_dir):
            source["journal_path"] = result.work_dir / "s3.journal"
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
            print(
                f"[lucid2] Export retained. Retry with {retry_command(upload_lora)}",
                flush=True,
            )
            raise
        print("[lucid2] Upload complete", flush=True)
    return result
