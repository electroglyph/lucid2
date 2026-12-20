from unittest.mock import Mock
from zipfile import ZipFile

import pytest


def test_archive_private_and_verified(tmp_path):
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
    with pytest.raises(ValueError, match="private"):
        publish(bundle, "org/study", api=hub)
    hub.upload_file.assert_not_called()
    hub.repo_info.return_value.private = True
    publish(bundle, "org/study", api=hub)
    assert hub.upload_file.call_count == 1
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
