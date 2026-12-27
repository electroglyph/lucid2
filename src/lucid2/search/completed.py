# SPDX-License-Identifier: Apache-2.0
"""Recover a verified Hub export from the authoritative finalist decision."""

import hashlib
import json
import zlib
from dataclasses import asdict
from zipfile import BadZipFile, ZipFile

from .finalists import Finalists
from .manifest import matches_study
from .runner import RealignResult
from .study import has_journal, ranking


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
    from .manifest import SAMPLING

    flags = asdict(settings)
    for k, v in SAMPLING.items():
        if flags.get(k) == v:
            del flags[k]
    if flags.get("sparrow_trials") is None:
        flags.pop("sparrow_trials", None)
    if flags.get("sparrow") is False:
        del flags["sparrow"]
    request = [repo, revision, flags, sources]
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()


def _archive(work, row):
    from lucid2.infra.reproduction import encode, verify_bundle

    for path in sorted(work.glob("study-*.zip")):
        if path.is_symlink():
            continue
        try:
            with ZipFile(path) as bundle:
                if encode(json.loads(bundle.read("s3.json"))) != encode(row):
                    continue
            verify_bundle(path)
            return path
        except (BadZipFile, KeyError, OSError, ValueError, zlib.error):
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
    selection_max_kld=None,
    refinement_trials=20,
    diagnostics,
    archive,
):
    if not key or not has_journal(work):
        return None
    report = ranking(work)
    budget += report.get("sparrow_trials", 0)
    decision = report["selection"]
    metadata = report["metadata"]
    if (
        not decision
        or report["budget"] != budget
        or report.get("refinement_trials") != refinement_trials
        or report["attempts"] - report["refinement_attempts"] != budget
        or any(state in ("RUNNING", "WAITING") for state in report["states"].values())
        or decision.get("screened") != len(report["trials"])
        or report.get("screening_max_kld", report["max_kld"]) != limit
        or report["max_kld"] != (selection_max_kld or limit)
        or metadata.get("base_model") != repo
        or not report["study"]
        or Finalists.resolve(previous=decision.get("config"), **finalists).record()
        != decision.get("config")
    ):
        return None
    winner = report["trials"][0]
    if not winner.get("eligible") or winner["trial"] != decision["winner"]:
        return None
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
        if (
            not isinstance(row, dict)
            or row.get("publication_key") != key
            or row.get("base_model") != repo
            or row.get("selection") != decision
            or not matches_study(row, report, winner)
        ):
            continue
        if settings.lora and not (row.get("lora") or "lora_unavailable" in row):
            continue
        native = (path / "consolidated.safetensors.index.json").is_file()
        if native != bool(metadata.get("native_decode")):
            continue
        if diagnostics and not (path / "audit.json").is_file():
            continue
        if not row.get("source_weight_format") or "verification" not in row:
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
            backend="consolidated" if native else "hf_torch",
            archive_path=_archive(work, row) if archive else None,
        )
    return None
