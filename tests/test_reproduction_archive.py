from unittest.mock import Mock
from zipfile import ZipFile

import pytest


def test_archive_visibility_and_verification(tmp_path):
    from lucid2.infra.reproduction import build, publish, unpack

    (tmp_path / "s3.journal").write_text("journal")
    (tmp_path / ".env").write_text("unrelated")
    bundle = build(
        tmp_path,
        {"trial": 1, "study": "test"},
        {"source": None},
        {"good": [{"text": "one"}]},
    )
    hub = Mock()
    hub.repo_info.return_value.private = False
    publish(bundle, "org/study", api=hub)
    assert hub.create_repo.call_args.kwargs["private"] is False
    with pytest.raises(ValueError, match="private"):
        publish(bundle, "org/study", api=hub, private=True)
    assert hub.upload_file.call_count == 1
    hub.repo_info.return_value.private = True
    publish(bundle, "org/study", api=hub, private=True)
    assert hub.create_repo.call_args.kwargs["private"] is True
    assert hub.upload_file.call_count == 2
    assert hub.upload_file.call_args.kwargs["repo_type"] == "dataset"
    dest = tmp_path / "verified"
    unpack(bundle, dest)
    assert (dest / "s3.journal").read_text() == "journal"
    assert not (dest / ".env").exists()
    with ZipFile(bundle, "a") as z:
        z.writestr("../unexpected", "bad")
    with pytest.raises(ValueError):
        unpack(bundle, tmp_path / "corrupt")
    assert not (tmp_path / "unexpected").exists()


def test_credential_rejected(tmp_path):
    from lucid2.infra.reproduction import build

    (tmp_path / "s3.journal").write_text("journal")
    with pytest.raises(ValueError, match="credential"):
        build(
            tmp_path,
            {"trial": 1, "study": "test"},
            {},
            {"good": [{"text": "hf_" + "x" * 36}]},
        )


def test_checkout_archive_excludes_untracked_python(tmp_path, monkeypatch):
    import subprocess
    from lucid2.infra import reproduction

    root = tmp_path / "src" / "lucid2"
    root.mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (root / "module.py").write_text("public = True")
    subprocess.run(["git", "add", "module.py"], cwd=root, check=True)
    (root / "notes.py").write_text("private = True")
    monkeypatch.setattr(reproduction, "__file__", str(root / "infra" / "reproduction.py"))
    (tmp_path / "s3.journal").write_text("journal")
    with ZipFile(reproduction.build(tmp_path, {}, {}, {})) as archive:
        assert "source/lucid2/module.py" in archive.namelist()
        assert "source/lucid2/notes.py" not in archive.namelist()


def test_archive_defaults_and_opt_out():
    from lucid2.cli import build_parser
    from lucid2.infra.hf_jobs import HFJobSpec, _lucid2_run_cli_args

    parser = build_parser()
    assert parser.parse_args(["run", "model"]).archive
    job = HFJobSpec("org/source", "org/target", archive=False)
    args = _lucid2_run_cli_args(job, use_env=False)
    assert not parser.parse_args(args[1:]).archive
    with pytest.raises(SystemExit):
        parser.parse_args(["run", "model", "--no-archive", "--archive-repo", "org/repo"])


def test_publish_checks_members_before_contacting_hub(tmp_path):
    from lucid2.infra.reproduction import build, digest, publish

    (tmp_path / "s3.journal").write_text("journal")
    bundle = build(tmp_path, {}, {}, {})
    with ZipFile(bundle, "a") as archive:
        archive.writestr("unrelated.txt", "unexpected")
    renamed = bundle.rename(tmp_path / f"study-{digest(bundle.read_bytes())}.zip")
    hub = Mock()
    with pytest.raises(ValueError, match="contents"):
        publish(renamed, "org/study", api=hub)
    assert not hub.mock_calls


def test_archive_retry_checks_current_credentials(tmp_path):
    from lucid2.infra.reproduction import build, publish

    (tmp_path / "s3.journal").write_text("journal")
    secret = "synthetic-test-credential"
    bundle = build(tmp_path, {}, {"origin": secret}, {})
    api = Mock()
    with pytest.raises(ValueError, match="credential"):
        publish(bundle, "org/run", api=api, token=secret)
    api.create_repo.assert_not_called()


@pytest.mark.parametrize("damage", ["filename", "deflate", "member", "extra", "checks", "types", None])
def test_publication_retry_only_returns_restorable_study(tmp_path, damage):
    import json
    from lucid2.infra.reproduction import build, digest, unpack
    from lucid2.search.completed import _archive

    (tmp_path / "s3.journal").write_text("fixture")
    row = {"trial": 1, "study": "test"}
    bundle = build(tmp_path, row, {}, {})
    if damage == "filename":
        bundle = bundle.rename(tmp_path / "study-bad.zip")
    elif damage == "deflate":
        with ZipFile(bundle) as archive:
            info = archive.getinfo("s3.json")
        # Set the reserved DEFLATE block type in the first compressed byte.
        data = bytearray(bundle.read_bytes())
        data[info.header_offset + 30 + len(info.filename) + len(info.extra)] |= 6
        bundle.write_bytes(data)
        bundle = bundle.rename(tmp_path / f"study-{digest(data)}.zip")
    elif damage in ("extra", "member", "checks"):
        with ZipFile(bundle) as archive:
            files = {name: archive.read(name) for name in archive.namelist()}
        if damage == "checks":
            files["checksums.json"] = b"null"
        else:
            files["s3.journal" if damage == "member" else "extra"] = b"changed"
        with ZipFile(bundle, "w") as archive:
            for name, data in files.items():
                archive.writestr(name, data)
        bundle = bundle.rename(tmp_path / f"study-{digest(bundle.read_bytes())}.zip")
    elif damage == "types":
        row["trial"] = True
    if damage:
        assert _archive(tmp_path, row) is None
    else:
        assert _archive(tmp_path, row) == bundle
        restored = unpack(bundle, tmp_path / "out")
        assert json.loads((restored / "s3.json").read_bytes()) == row
