# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph

"""Publish a selected Lucid2 export without exposing the study directory."""

import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from . import ternary
from .credentials import check_credentials
from .model_code import checkpoint_sources
from .weight_format import INDEXES, PACKING, WEIGHTS, packed_identity, verify_staged

_INFERENCE_FILES = {
    "generation_config.json",
    "tekken.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "tokenizer.tiktoken",
    "chat_template.json",
    "chat_template.jinja",
}
_MODEL_FILES = {
    *_INFERENCE_FILES,
    *PACKING,
    "config.json",
    "SHA256SUMS",
    "USAGE_POLICY.md",
    "NOTICE",
    "NOTICE.md",
}
_PROGRESS = "diagnostics/progress.json"
_DIAGNOSTICS = {"audit.json", "lucid2-edit.zip", "s3.json"}


def inference_asset(relative):
    """Tokenizer and generation files that can change inference on reload."""
    if len(relative.parts) > 1:
        return _model_file(relative)
    return relative.name in _INFERENCE_FILES or relative.suffix in {".model", ".jinja"}


def tokenizer_assets(root):
    """Known auxiliary tokenizer inputs, including the fallback tokenizer."""
    yield from (root / "chat_templates").glob("*.jinja")
    yield from (root / "tiktoken").glob("*.model")
    compat = root / "tokenizer-compat"
    for path in compat.glob("*"):
        if _model_file(path.relative_to(root)):
            yield path


def _model_file(relative):
    name = relative.name
    if name == "realignment-lora.gguf" or any(
        part.startswith(".") for part in relative.parts
    ):
        return False
    if len(relative.parts) == 2 and relative.parts[0] == "tokenizer-compat":
        return name in {
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "chat_template.jinja",
            "chat_template.json",
            "vocab.json",
            "vocab.txt",
            "merges.txt",
            "tokenizer.tiktoken",
        } or name.endswith(".model")
    if len(relative.parts) > 1:
        return (
            relative.parts[0] == "chat_templates" and relative.suffix == ".jinja"
        ) or (
            len(relative.parts) == 2
            and relative.parts[0] == "tiktoken"
            and relative.suffix == ".model"
        )
    return (
        name in _MODEL_FILES
        or name.startswith("LICENSE")
        or name.endswith(
            (
                *WEIGHTS,
                ".model",
                ".jinja",
                "_config.json",
                ".safetensors.index.json",
                ".bin.index.json",
            )
        )
    )


def _stage(source, stage, diagnostics, adapter_repo=None, base_model=None):
    single = source.is_file()
    # Nested shards are valid only when declared by the model itself.
    files = {source} if single else set(source.iterdir())
    root = source.parent if single and source.name == "model.gguf" else source
    card = root / "README.md"
    manifest = root / "s3.json"
    if single and diagnostics and manifest.is_file() and not manifest.is_symlink():
        files.update(root / name for name in _DIAGNOSTICS if (root / name).is_file())
    declared = set()
    code = set() if single else checkpoint_sources(source)
    files.update(code)
    if not single:
        files.update(tokenizer_assets(source))
        for index in source.glob("*.index.json"):
            if not index.is_symlink() and _model_file(Path(index.name)):
                declared.update(json.loads(index.read_text())["weight_map"].values())
        pack = source / "pack.json"
        if pack.is_file() and not pack.is_symlink():
            meta = json.loads(pack.read_text())
            declared.update(ternary.packed_files(meta))
            if ternary.supports(source):
                code.update(source / n for n in ternary.assets(source) if (source / n).is_file())
                files.update(code)
            declared.update(meta.get("lookup", {}).values())
        declared = {Path(name).as_posix() for name in declared}
        for name in declared:
            relative = Path(name)
            if (
                relative.is_absolute()
                or any(p.startswith(".") for p in relative.parts)
                or name in _DIAGNOSTICS
                or name in {"README.md", "s3.journal"}
                or relative.suffix not in WEIGHTS
                and relative.parts[0] != "lookup"
            ):
                raise ValueError(f"Invalid weight shard: {name}")
            path = source / relative
            if not path.is_file():
                raise FileNotFoundError(path)
            files.add(path)
    weights = False
    for path in files:
        relative = Path(path.name) if single else path.relative_to(source)
        if not (
            path in code
            or relative.as_posix() in declared
            or _model_file(relative)
            or (diagnostics and str(relative) in _DIAGNOSTICS)
        ):
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Refusing to publish a symlink: {relative}")
        if not path.is_file():
            continue
        weights |= path.suffix in WEIGHTS
        target = stage / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(path, target)
        except OSError:
            shutil.copyfile(path, target)
    if not weights:
        raise ValueError(f"No model weights in {source}")
    # Publish the final report in the same commit as the weights, including
    # retries where the periodic uploader never ran. Ignore local progress files.
    audit = stage / "audit.json"
    if diagnostics and audit.is_file():
        progress = stage / _PROGRESS
        progress.parent.mkdir(exist_ok=True)
        shutil.copyfile(audit, progress)

    from lucid2.reporting.cards import upload_card

    text = ""
    record = None
    if manifest.is_file() and not manifest.is_symlink():
        record = json.loads(manifest.read_text(encoding="utf-8"))
        if card.is_file() and not card.is_symlink():
            text = card.read_text(encoding="utf-8")
    if base_model:
        record = dict(record or {}, base_model=base_model)
    (stage / "README.md").write_text(upload_card(text, record=record, adapter_repo=adapter_repo), encoding="utf-8")


def push_model_to_hub(
    local_dir: str | Path,
    repo_id: str,
    *,
    private=False,
    token=None,
    commit_message=None,
    api=None,
    upload_diagnostics=False,
    upload_lora=False,
    source_model=None,
    journal_path=None,
    base_model=None,
) -> str:
    """Publish an export or one GGUF. Opt in to include the raw diagnostic files."""
    from lucid2.reporting.cards import base_model_id, snapshot_repo

    if base_model is None and source_model:
        base_model = snapshot_repo(source_model)
    base_model = base_model_id(base_model)
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=token or os.environ.get("HF_TOKEN") or None)
    source = Path(local_dir).expanduser().absolute()
    if not source.exists():
        raise FileNotFoundError(source)
    # Stage beside the export so even large models can use hard links.
    with TemporaryDirectory(dir=source.parent) as tmp:
        _stage(source, Path(tmp), upload_diagnostics, repo_id if upload_lora else None, base_model)
        if upload_diagnostics and journal_path is not None:
            journal = Path(tmp) / "diagnostics/s3.journal"
            journal.parent.mkdir(exist_ok=True)
            shutil.copyfile(journal_path, journal)
        verify_staged(source, Path(tmp), source_model)
        pack = Path(tmp) / "pack.json"
        if pack.is_file():
            meta = json.loads(pack.read_bytes())
            if (
                (Path(tmp) / "SHA256SUMS").is_file()
                or ternary.layer_archive(meta)
                or meta.get("format") == "pack-of-pups"
            ):
                packed_identity(Path(tmp))
        if upload_lora:
            adapter = source / "lora"
            if adapter.is_symlink() or not adapter.is_dir():
                raise ValueError("Expected a local lora/ adapter directory")
            dest = Path(tmp) / "lora"
            dest.mkdir()
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                path = adapter / name
                if path.is_symlink() or not path.is_file():
                    raise ValueError(f"Missing or unsafe adapter file: lora/{name}")
                shutil.copyfile(path, dest / name)
        for path in Path(tmp).rglob("*"):
            if path.is_file() and (
                path.suffix in {".journal", ".json", ".md", ".jinja", ".py", ".txt", ".tiktoken"}
                or path.name.startswith("LICENSE")
                or path.name in {"NOTICE", "SHA256SUMS"}
            ):
                check_credentials(path.read_bytes(), token)
        repo = api.create_repo(
            repo_id=repo_id, repo_type="model", private=private, exist_ok=True
        )
        if private and not api.model_info(repo_id).private:
            raise ValueError(f"Destination {repo_id} is public")
        staged = {
            p.relative_to(tmp).as_posix() for p in Path(tmp).rglob("*") if p.is_file()
        }
        stale = [
            name
            for name in api.list_repo_files(repo_id=repo_id, repo_type="model")
            if name not in staged
            and (
                name.endswith(WEIGHTS + INDEXES)
                or name in PACKING
                or name == "config.json"
                or inference_asset(Path(name))
            )
        ]
        if stale:
            raise ValueError(
                f"Destination contains conflicting weight files or inference assets: {stale[:3]}"
            )
        api.upload_folder(
            folder_path=tmp,
            repo_id=repo_id,
            repo_type="model",
            commit_message=commit_message or "Upload Lucid2 realigned model",
        )
    return str(repo or f"https://huggingface.co/{repo_id}")


def validate_diagnostics_interval(interval):
    if type(interval) is not int or interval < 0:
        raise ValueError("diagnostics_interval must be a nonnegative integer")


class PeriodicDiagnostics:
    """Upload cumulative screening results, including the resumable journal."""

    def __init__(self, repo_id, *, interval=10, private=False, token=None):
        validate_diagnostics_interval(interval)
        self.interval = interval
        self.repo_id = repo_id
        self.private = private
        self.token = token
        self.api = None
        self._uploaded = None

    def __call__(self, study, completed, *, final=False):
        if not self.interval or (
            not final and (not completed or completed % self.interval)
        ):
            return
        try:
            from huggingface_hub import HfApi

            from lucid2.search import audit
            from lucid2.search.study import _ranking

            payload = audit.payload(_ranking(study))
            payload["completed"] = completed
            payload["budget"] = study.user_attrs.get("budget")
            data = audit.encode(payload)
            # A finalist decision or a pruned refinement can arrive at the
            # same completed count. Only skip a successful identical upload.
            journal = study._lucid2_journal.read_bytes()
            digest = hashlib.sha256(data).digest(), hashlib.sha256(journal).digest()
            if digest == self._uploaded:
                return
            check_credentials(data, self.token)
            check_credentials(journal, self.token)
            if self.api is None:
                api = HfApi(token=self.token or os.environ.get("HF_TOKEN") or None)
                api.create_repo(
                    repo_id=self.repo_id,
                    repo_type="model",
                    private=self.private,
                    exist_ok=True,
                )
                self.api = api
            if self.private and not self.api.model_info(self.repo_id).private:
                print(
                    "[lucid2] Skipping diagnostics because the destination is public",
                    flush=True,
                )
                return
            status = f"{payload.get('attempts', completed)} attempts, {completed} completed trials"
            if payload.get("selection"):
                status += f", winner #{payload['selection']['winner']}"
            from huggingface_hub import CommitOperationAdd

            self.api.create_commit(
                operations=[
                    CommitOperationAdd(path_in_repo=_PROGRESS, path_or_fileobj=data),
                    CommitOperationAdd(path_in_repo="diagnostics/s3.journal", path_or_fileobj=journal),
                ],
                repo_id=self.repo_id,
                repo_type="model",
                commit_message=f"update lucid2 diagnostics after {status}",
            )
            self._uploaded = digest
            print(
                f"[lucid2] Uploaded diagnostics for {status}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - diagnostics must not interrupt a study
            # Hub errors can contain credentials and private request details.
            print(
                f"[lucid2] Diagnostics upload failed at {completed} trials ({type(exc).__name__}). Search will continue.",
                flush=True,
            )
