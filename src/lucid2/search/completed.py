# SPDX-License-Identifier: Apache-2.0
"""Recover a verified Hub export from the authoritative finalist decision."""

import hashlib
import json
from dataclasses import asdict
from zipfile import BadZipFile, ZipFile

from .runner import RealignResult, Settings
from .study import ranking


def publication_key(repo, revision, settings, inputs):
    """Bind automatic retries to named inputs. In-memory and local inputs need normal validation."""
    from pathlib import Path

    sources = {}
    for name in ("good", "bad", "evaluation", "kl_prompts", "holdout"):
        value = inputs.get(name)
        if value is not None:
            if (
                not isinstance(value, str)
                or value.count("/") != 1
                or Path(value).exists()
            ):
                return None
            sources[name] = value
    request = [repo, revision, asdict(settings), sources]
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()


def _archive(work, row):
    for path in sorted(work.glob("study-*.zip")):
        if path.is_symlink():
            continue
        try:
            with ZipFile(path) as bundle:
                if json.loads(bundle.read("s3.json")) == row:
                    return path
        except (BadZipFile, KeyError, OSError, ValueError):
            continue
    return None


def completed_export(
    work,
    output,
    repo,
    budget,
    limit,
    settings,
    finalists,
    key,
    *,
    refinement_trials=100,
    legacy,
    diagnostics,
    archive,
):
    if not (work / "s3.journal").is_file():
        return None
    report = ranking(work)
    decision = report["selection"]
    metadata = report["metadata"]
    if (
        not decision
        or report["budget"] != budget
        or report.get("refinement_trials", 100) != refinement_trials
        or sum(t.get("phase") != "composition" for t in report["trials"]) != budget
        or decision.get("screened") != len(report["trials"])
        or report["max_kld"] != limit
        or metadata.get("base_model") != repo
        or not report["study"]
        or any(
            v is not None and decision.get("config", {}).get(k) != v
            for k, v in finalists.items()
        )
    ):
        return None
    winner = report["trials"][0]
    if not winner.get("eligible") or winner["trial"] != decision["winner"]:
        return None
    # The exporter copies the winning trial verbatim, apart from its private audit.
    # Check these values against the journal, including the response digest.
    expected = {
        **{k: v for k, v in winner.items() if k != "audit"},
        **{k: metadata[k] for k in ("draws", "schema") if k in metadata},
        "baseline": report["baseline"],
        "study": report["study"],
        "checkpoint": metadata["checkpoint"],
        "base_model": repo,
        "selection": decision,
        "final": winner.get("final"),
        "max_kld": limit,
        "validation": report["validation"],
        "holdout": report["holdout"],
    }
    root = work / "exports"
    if root.is_symlink():
        return None
    paths = [output] if output else sorted(root.glob("*"))
    for path in paths:
        manifest = path / "s3.json"
        if path.is_symlink() or manifest.is_symlink() or not manifest.is_file():
            continue
        try:
            row = json.loads(manifest.read_text())
        except (ValueError, OSError):
            continue
        if not isinstance(row, dict) or any(
            row.get(k) != v for k, v in expected.items()
        ):
            continue
        if row.get("refinement_trials", 100) != refinement_trials or row.get(
            "refinement_attempts", 0
        ) != report.get("refinement_attempts", 0):
            continue
        if "publication_key" in row:
            if not key or row["publication_key"] != key:
                continue
        elif not legacy or settings.system_prompt != Settings().system_prompt:
            continue
        # Older manifests omit the system prompt and resolve automatic batch sizes.
        recorded = row.get("settings", {})
        if not isinstance(recorded, dict) or any(
            recorded.get(k) != v
            for k, v in asdict(settings).items()
            if k not in ("system_prompt", "lora") and v is not None
        ):
            continue
        if settings.lora and not (row.get("lora") or "lora_unavailable" in row):
            continue
        # Earlier consolidated exports rejected all native projections.
        # Replay the saved decision once with the new adapter exporter.
        if (
            settings.lora
            and output is None
            and "lora_unavailable" in row
            and not row.get("native_adapter_attempted")
            and (path / "consolidated.safetensors.index.json").is_file()
        ):
            continue
        if diagnostics and not (path / "audit.json").is_file():
            continue
        if not row.get("source_weight_format") or not row.get("response_digest"):
            continue
        if row.get("verification") != {
            "rows": row.get("draws"),
            "seed": settings.seed,
            "response_digest": row["response_digest"],
        }:
            continue
        print(
            f"[lucid2] Finalists complete. Reusing verified trial #{winner['trial']} at {path}",
            flush=True,
        )
        return RealignResult(
            work,
            winner["trial"],
            row,
            path,
            backend="consolidated"
            if (path / "consolidated.safetensors.index.json").exists()
            else "hf_torch",
            archive_path=_archive(work, row) if archive else None,
        )
    return None
