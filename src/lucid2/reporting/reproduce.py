# SPDX-License-Identifier: Apache-2.0
"""Replay an exported S³ manifest against its authoritative journal."""

import json
from pathlib import Path


def replay_s3(
    manifest, *, model, work_dir, custom_code=False, system_prompt=None, **kwargs
):
    """Verify the selected journal row before loading any model or exporting."""
    from lucid2.auto import is_hf_repo_id, realign
    from lucid2.search.manifest import matches_study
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
    snapshot = None
    if "refinement_trials" in manifest or "refinement_attempts" in manifest:
        snapshot = (
            manifest.get("refinement_trials"),
            manifest.get("refinement_attempts"),
        )
    report = ranking(
        work_dir, screened=screened, finalist_count=count, refinement_snapshot=snapshot
    )
    recorded = next(
        (row for row in report["trials"] if row["trial"] == manifest["trial"]), None
    )
    if (
        not matches_study(manifest, report["metadata"])
        or manifest["study"] != report["study"]
        or recorded is None
        or any(
            recorded[k] != manifest.get(k) for k in ("parameters", "digest", "score")
        )
    ):
        raise ValueError("S³ manifest does not match this study")
    metrics = (
        "matches",
        "hit_indices",
        "response_lengths",
        "mean_kl",
        "kl_measurement",
        "kl_by_prompt",
        "eligible",
        "hits_by_prompt",
        "lucid2_version",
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
        if selection and selection.get("winner") == recorded["trial"]
        else None,
    )
    if any(
        key in manifest and manifest[key] != value for key, value in expected.items()
    ):
        raise ValueError("Evaluation manifest does not match the journal")
    if selection is not None or "final" in manifest:
        if selection != report["selection"] or manifest.get("final") != recorded.get(
            "final"
        ):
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
    settings = dict(manifest["settings"])
    settings.pop("capability_checks", None)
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
        _replay_refinements=snapshot,
        _replay_finalist_count=count,
        **kwargs,
    )
