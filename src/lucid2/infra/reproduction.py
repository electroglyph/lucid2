"""Reproducible study bundles. Never recursively upload a user's work directory."""

import hashlib
import json
import os
import platform
import re
import subprocess
import tempfile
from importlib import metadata
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from .credentials import check_credentials


def encode(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False
    ).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dependencies():
    versions = {}
    for name in (
        "lucid2-toolkit",
        "torch",
        "transformers",
        "datasets",
        "optuna",
        "huggingface-hub",
        "numpy",
        "scipy",
        "safetensors",
        "accelerate",
        "triton",
        "fla-core",
        "mistral-common",
        "tokenizers",
        "gguf",
        "bonsai-ptq-trainer",
        "filelock",
        "jinja2",
        "tomli",
    ):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def package_sources(root):
    """Use the same working-tree sources for study archives and local Jobs."""
    if root.resolve() != root:
        raise ValueError("Cannot bundle a symlinked package directory")
    if root.parent.name == "src" and (root.parents[1] / ".git").exists():
        # Keep local changes to tracked sources, excluding private scratch files.
        names = subprocess.check_output(
            ["git", "ls-files", "-z", "--", "*.py", "search/controls.txt"], cwd=root
        )
        sources = [root / os.fsdecode(name) for name in names.split(b"\0") if name]
    else:
        sources = [*root.rglob("*.py"), root / "search" / "controls.txt"]
    for path in sorted(sources):
        if (
            "__pycache__" not in path.relative_to(root).parts
            and path.is_file()
            and path.resolve() == path
        ):
            yield path.relative_to(root).as_posix(), path.read_bytes()


def build(work, manifest, config, inputs, *, token=None):
    """Take a locked snapshot and produce a deterministic, content-addressed ZIP."""
    from filelock import FileLock

    work = Path(work)
    journal = work / "s3.journal"
    with FileLock(str(journal) + ".runner", timeout=0):
        if journal.is_symlink():
            raise ValueError("Cannot archive a symlinked journal")
        files = {"s3.journal": journal.read_bytes()}
        if "principal_factors" in config:
            from .principal import filename, read_factors

            key = config["principal_factors"]
            files[filename(key)] = read_factors(work, key)
    files["s3.json"] = encode(manifest)
    files["run.json"] = encode(
        dict(
            config, format=1, python=platform.python_version(), packages=dependencies()
        )
    )
    for name, rows in inputs.items():
        files[f"{name}.jsonl"] = b"".join(encode(row) + b"\n" for row in rows)
    # Keep exact algorithm sources for unpublished versions. No notebook or environment files.
    root = Path(__file__).resolve().parents[1]
    for name, data in package_sources(root):
        files["source/lucid2/" + name] = data
    for data in files.values():
        check_credentials(data, token)
    files["checksums.json"] = encode({k: digest(v) for k, v in files.items()})
    with tempfile.NamedTemporaryFile(dir=work, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with ZipFile(path, "w") as archive:
            for name, data in sorted(files.items()):
                archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
        target = work / f"study-{digest(path.read_bytes())}.zip"
        path.replace(target)
        return target
    finally:
        path.unlink(missing_ok=True)


def unpack(bundle, destination):
    """Check all member names and hashes before making replay data visible."""
    bundle = Path(bundle)
    target = Path(destination)
    if target.exists():
        raise FileExistsError(target)
    if (
        bundle.name.startswith("study-")
        and bundle.name != f"study-{digest(bundle.read_bytes())}.zip"
    ):
        raise ValueError("Archive checksum mismatch")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "study"
        _verify_members(bundle, stage)
        stage.rename(target)
    return target


def _verify_members(bundle, stage=None, *, token=None):
    with ZipFile(bundle) as archive:
        checks = json.loads(archive.read("checksums.json"))
        if (
            not isinstance(checks, dict)
            or sorted(archive.namelist()) != sorted([*checks, "checksums.json"])
            or not {"s3.journal", "s3.json", "run.json"} <= checks.keys()
        ):
            raise ValueError("Unexpected archive contents")
        for name, expected in checks.items():
            if not re.fullmatch(
                r"(?:s3\.journal|s3\.json|run\.json|principal-[0-9a-f]{64}\.safetensors|(?:good|bad|evaluation|controls|holdout|refinement_pool)\.jsonl|source/lucid2/(?:[\w-]+/)*[\w-]+\.(?:py|txt))",
                name,
            ):
                raise ValueError("Invalid archive path")
            data = archive.read(name)
            if digest(data) != expected:
                raise ValueError(f"Invalid checksum for {name}")
            if stage is None:
                check_credentials(data, token)
            else:
                path = stage / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)


def verify_bundle(bundle, *, token=None):
    """Check the content address and every member before reusing a study ZIP."""
    bundle = Path(bundle)
    if (
        not re.fullmatch(r"study-[0-9a-f]{64}\.zip", bundle.name)
        or bundle.name != f"study-{digest(bundle.read_bytes())}.zip"
    ):
        raise ValueError("Expected a verified Lucid2 archive")
    _verify_members(bundle, token=token)


def publish(bundle, repo, *, token=None, api=None, private=False):
    """One upload commit, independent of the model repository and visibility."""
    bundle = Path(bundle)
    verify_bundle(bundle, token=token)
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=token or os.getenv("HF_TOKEN") or None)
    api.create_repo(repo_id=repo, repo_type="dataset", exist_ok=True, private=private)
    if private and api.repo_info(repo_id=repo, repo_type="dataset").private is not True:
        raise ValueError(
            "Requested a private archive but the destination is public"
        )
    name = Path(bundle).name
    api.upload_file(
        path_or_fileobj=str(bundle),
        path_in_repo=name,
        repo_id=repo,
        repo_type="dataset",
        commit_message="archive reproducible lucid2 study",
    )
    return f"https://huggingface.co/datasets/{repo}/blob/main/{name}"


def restore(bundle, destination, *, repo=None, token=None):
    if repo:
        from huggingface_hub import hf_hub_download

        if not re.fullmatch(r"study-[0-9a-f]{64}\.zip", bundle):
            raise ValueError("Expected the study ZIP filename from the upload")
        bundle = hf_hub_download(
            repo_id=repo,
            repo_type="dataset",
            filename=bundle,
            token=token or os.getenv("HF_TOKEN") or None,
        )
    return unpack(bundle, destination)
