# SPDX-License-Identifier: Apache-2.0
"""Replay an exported S³ manifest against its authoritative journal."""

import json
from pathlib import Path


def replay_s3(
    manifest, *, model, work_dir, custom_code=False, system_prompt=None, **kwargs
):
    """Verify the selected journal row before loading any model or exporting."""
    from lucid2.auto import is_hf_repo_id, realign
    from lucid2.search.manifest import matches_study, snapshot
    from lucid2.search.runner import Settings
    from lucid2.search.study import ranking

    required = {"study", "trial", "parameters", "digest", "score", "settings"}
    if not isinstance(manifest, dict) or not required <= manifest.keys():
        raise ValueError("Expected an S³ export manifest (s3.json)")
    archived_repo = None
    archive_files = (
        "run.json",
        "s3.json",
        "evaluation.jsonl",
        "good.jsonl",
        "bad.jsonl",
    )
    if work_dir and all((Path(work_dir) / name).is_file() for name in archive_files):
        root = Path(work_dir)
        archive = json.loads((root / "run.json").read_text())
        if archive.get("format") == 1:
            archived_repo = (archive.get("source") or {}).get("repo")
            for panel in ("good", "bad", "evaluation"):
                kwargs.setdefault(panel, root / f"{panel}.jsonl")
            if (root / "refinement_pool.jsonl").is_file():
                kwargs.setdefault("refinement_pool", root / "refinement_pool.jsonl")
            if system_prompt is None:
                system_prompt = archive["settings"]["system_prompt"]
            if not model and archive.get("source"):
                from huggingface_hub.utils import validate_repo_id

                model = archive["source"]["repo"]
                validate_repo_id(model)
                if "/" not in model or Path(model).exists():
                    raise ValueError("Specify the source model explicitly")
                kwargs.setdefault("hub_revision", archive["source"]["revision"])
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
    boundary = snapshot(manifest) if selection is not None else None
    report = ranking(
        work_dir, screened=screened, finalist_count=count, refinement_snapshot=boundary,
        replay_tolerance=config.get("tolerance"), replay_max_kld=manifest.get("max_kld"),
    )
    recorded = next(
        (row for row in report["trials"] if row["trial"] == manifest["trial"]), None
    )
    if recorded is None or not matches_study(manifest, report, recorded):
        raise ValueError("S³ manifest does not match this study")
    settings = dict(manifest["settings"])
    if settings.pop("custom_code", False) and not custom_code:
        raise ValueError("Replay requires explicit opt-in to model Python")
    if system_prompt is not None:
        settings["system_prompt"] = system_prompt
    if not kwargs.get("base_model") and not is_hf_repo_id(model):
        kwargs["base_model"] = (
            report["metadata"].get("base_model")
            or manifest.get("base_model")
            or archived_repo
        )
    return realign(
        model,
        work_dir=work_dir,
        settings=Settings(**settings, custom_code=custom_code),
        trial=recorded["trial"],
        _replay_screened=screened,
        _replay_tolerance=config.get("tolerance"), _replay_max_kld=manifest.get("max_kld"),
        _replay_refinements=boundary,
        _replay_finalist_count=count,
        **kwargs,
    )
