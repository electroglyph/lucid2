# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace as NS
from zipfile import ZipFile

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import save_file

from lucid2 import apply_compact_edit
from lucid2.infra.compact import NAME, build
from lucid2.search.runner import checkpoint_id


def test_low_rank_roundtrip_and_wrong_source(tmp_path):
    src = tmp_path / "stock"
    stage = tmp_path / "export"
    src.mkdir()
    stage.mkdir()
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(128, 128, bias=False)).bfloat16()
    w = model[0].weight
    left, right = torch.randn(128, 2), torch.randn(2, 128)
    frozen = torch.arange(32)

    def save(folder, weight):
        save_file(
            {"0.weight": weight, "frozen": frozen},
            folder / "model.safetensors",
            metadata={"format": folder.name},
        )

    save(src, w)
    changed = (w.float() + left @ right).bfloat16()
    changed[0, 0] += 1
    save(stage, changed)
    session = NS(factors={w: (left, right)}, local=NS(model=model), codec=None)
    row = {"checkpoint": checkpoint_id(src), "lucid2_version": "0.7.29"}
    build(src, stage, row, session)
    with ZipFile(stage / NAME) as archive:
        assert any(k.endswith(".factors") for k in archive.namelist())
    dest = apply_compact_edit(src, stage / NAME, tmp_path / "restored")
    assert (dest / "model.safetensors").read_bytes() == (
        stage / "model.safetensors"
    ).read_bytes()
    save(src, changed)
    with pytest.raises(ValueError, match="checkpoint"):
        apply_compact_edit(src, stage / NAME, tmp_path / "wrong")
    assert not (tmp_path / "wrong").exists()


def test_packed_delta_and_unsafe_path(tmp_path):
    src = tmp_path / "original.gguf"
    stage = tmp_path / "model"
    stage.mkdir()
    src.write_bytes(bytes(500))
    edited = bytes(200) + b"changed" + bytes(293)
    (stage / "model.gguf").write_bytes(edited)
    build(src, stage, {"checkpoint": "fixture"}, NS())
    result = apply_compact_edit(src, stage / NAME, tmp_path / "dest")
    assert (result / "model.gguf").read_bytes() == edited
    with ZipFile(stage / NAME, "w") as z:
        z.writestr(
            "manifest.json", json.dumps({"format": 1, "files": {"../escape.gguf": {}}})
        )
    with pytest.raises(ValueError, match="Unsafe"):
        apply_compact_edit(src, stage / NAME, tmp_path / "bad")
    assert not (tmp_path / "escape.gguf").exists()


def test_packed_archive_rebuilds_checksums_and_lookup(tmp_path):
    from lucid2.infra.compact import digest
    from lucid2.cli import main

    src, stage, dest = [tmp_path / x for x in ("stock", "export", "restored")]
    (src / "lookup").mkdir(parents=True)
    stage.mkdir()
    (src / "lookup/table.dat").write_bytes(b"frozen")
    (src / "pack.json").write_text(
        json.dumps(dict(files=["shared.safetensors"], lookup={"x": "lookup/table.dat"}))
    )
    for folder, v in ((src, 0), (stage, 1)):
        save_file({"x": torch.tensor([v])}, folder / "shared.safetensors")
    names = ["pack.json", "shared.safetensors", "lookup/table.dat"]
    (src / "SHA256SUMS").write_text(
        "".join(f"{digest(src / name)}  {name}\n" for name in names)
    )
    build(src, stage, {"checkpoint": checkpoint_id(src)}, NS())
    assert main(["apply-edit", str(src), str(stage / NAME), "--out", str(dest)]) == 0
    assert checkpoint_id(dest) != checkpoint_id(src)
    assert (dest / "lookup/table.dat").read_bytes() == b"frozen"
    with pytest.raises(FileExistsError):
        apply_compact_edit(src, stage / NAME, dest)


@pytest.mark.parametrize("damage", ["source", "span", "delta", "hash", "format"])
def test_corrupt_delta_publishes_no_partial_files(tmp_path, damage):
    src = tmp_path / "source.gguf"
    stage = tmp_path / "export"
    stage.mkdir()
    src.write_bytes(b"original")
    (stage / "model.gguf").write_bytes(b"modified")
    build(src, stage, {"checkpoint": "fixture"}, NS())
    with ZipFile(stage / NAME) as archive:
        contents = {k: archive.read(k) for k in archive.namelist()}
    manifest = json.loads(contents["manifest.json"])
    entry = manifest["files"]["model.gguf"]
    if damage == "source":
        src.write_bytes(b"mismatch")
    elif damage == "span":
        entry["changes"][0][1] = -1
    elif damage == "delta":
        contents[entry["changes"][0][3]] = bytes(8)
    elif damage == "hash":
        entry["edited"] = "wrong"
    else:
        manifest["format"] = 999
    contents["manifest.json"] = json.dumps(manifest)
    with ZipFile(stage / NAME, "w") as archive:
        for k, v in contents.items():
            archive.writestr(k, v)
    with pytest.raises(ValueError):
        apply_compact_edit(src, stage / NAME, tmp_path / "dest")
    assert not (tmp_path / "dest").exists()


def test_stage_export_restores_even_when_optional_formats_are_incompatible(tmp_path):
    from lucid2.search.runner import stage_export
    from unittest.mock import Mock

    model = torch.nn.Sequential(torch.nn.Linear(3, 3, bias=False))
    source = tmp_path / "stock"
    source.mkdir()
    stage = tmp_path / "stage"

    def save(path):
        path.mkdir()
        save_file(model.state_dict(), path / "renamed.safetensors")

    session = NS(
        apply=lambda p: "ok",
        restore=Mock(),
        save=save,
        local=NS(
            model=model, settings=NS(compact_edit=True, lora=True, custom_code=False)
        ),
    )
    row = dict(checkpoint="test", digest="ok", parameters={}, response_digest="test")
    stage_export(session, source, stage, row, None)
    session.restore.assert_called_once()
    assert "lora_unavailable" in row and (stage / "renamed.safetensors").exists()
    assert not (stage / NAME).exists() and not (stage / "lora").exists()
