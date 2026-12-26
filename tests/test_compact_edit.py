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


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_low_rank_roundtrip_and_wrong_source(tmp_path, dtype):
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
    class FrozenProjection(torch.nn.Module):
        @property
        def weight(self):
            raise AssertionError("decoded a frozen projection for compact export")

    model.frozen = FrozenProjection()
    session = NS(factors={w: (left.to(dtype), right.to(dtype))}, local=NS(model=model), codec=None)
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
    from lucid2.cli import main
    from lucid2.infra.compact import digest

    src, stage, dest = [tmp_path / x for x in ("stock", "export", "restored")]
    (src / "lookup").mkdir(parents=True)
    stage.mkdir()
    (src / "lookup/table.dat").write_bytes(b"frozen")
    (src / "pack.json").write_text(
        json.dumps(
            {"files": ["shared.safetensors"], "lookup": {"x": "lookup/table.dat"}}
        )
    )
    for folder, v in ((src, 0), (stage, 1)):
        save_file({"x": torch.tensor([v])}, folder / "shared.safetensors")
    (src / "README.md").write_text("old model card")
    names = ["pack.json", "shared.safetensors", "lookup/table.dat", "README.md"]
    (src / "SHA256SUMS").write_text(
        "".join(f"{digest(src / name)}  {name}\n" for name in names)
    )
    build(src, stage, {"checkpoint": checkpoint_id(src)}, NS())
    assert main(["apply-edit", str(src), str(stage / NAME), "--out", str(dest)]) == 0
    (dest / "README.md").write_text("new model card")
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


@pytest.mark.parametrize("write_failure", [False, True])
def test_stage_export_restores_even_when_optional_formats_are_incompatible(
    tmp_path, monkeypatch, write_failure
):
    if write_failure:
        def fail_write(session, directory):
            directory.mkdir()
            (directory / "adapter_model.safetensors").write_bytes(b"partial")
            raise OSError("adapter write failed")

        monkeypatch.setattr("lucid2.infra.lora.export_lora", fail_write)

    from unittest.mock import Mock

    from lucid2.search.runner import stage_export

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
        generate=lambda prompts, seed: ["ok"],
        local=NS(
            model=model,
            settings=NS(seed=0, compact_edit=True, lora=True, custom_code=False),
        ),
    )
    row = dict(
        checkpoint="test", digest="ok", parameters={}, hit_indices=[0],
        response_digest="measured",
    )
    stage_export(session, source, stage, row)
    assert row["response_digest"] == "measured"
    session.restore.assert_called_once()
    assert "lora_unavailable" in row and (stage / "renamed.safetensors").exists()
    assert not (stage / NAME).exists() and not (stage / "lora").exists()


def test_layout_validation_and_reconstruction_header(tmp_path):
    from lucid2.infra.compact import encode_file, reconstruct, xor

    with pytest.raises(ValueError, match="delta length"):
        xor(b"ab", b"a")
    src, dst = tmp_path / "src.safetensors", tmp_path / "dst.safetensors"
    save_file({"w": torch.zeros(2)}, src)
    with ZipFile(tmp_path / "test.zip", "w") as z:
        save_file({"other": torch.zeros(2)}, dst)
        with pytest.raises(ValueError, match="layout"):
            encode_file(z, src, dst, {})
        z.writestr("wrong", dst.read_bytes())
        save_file({"w": torch.zeros(1, 2)}, dst)
        with pytest.raises(ValueError, match="tensor layout"):
            encode_file(z, src, dst, {})
        save_file({"w": torch.ones(2)}, dst)
        entry = encode_file(z, src, dst, {})
    with ZipFile(tmp_path / "test.zip") as z, pytest.raises(ValueError, match="keys"):
        reconstruct(z, src, tmp_path / "result.safetensors", dict(entry, header="wrong"))


@pytest.mark.parametrize(
    "relative",
    [
        "tokenizer.tiktoken",
        "tokenizer-compat/chat_template.jinja",
        "tokenizer-compat/tokenizer.json",
        "shards/part.bin",
    ],
)
def test_checkpoint_id_tracks_inference_inputs(tmp_path, relative):
    if relative.endswith(".bin"):
        (tmp_path / "pytorch_model.bin.index.json").write_text(
            json.dumps({"weight_map": {"weight": relative}})
        )
    path = tmp_path / relative
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"before")
    before = checkpoint_id(tmp_path)
    path.write_bytes(b"after")
    assert checkpoint_id(tmp_path) != before


@pytest.mark.parametrize("missing", [False, True])
def test_compact_retains_compat_tokenizer_and_rejects_missing_shard(tmp_path, missing):
    src, stage = tmp_path / "stock", tmp_path / "edited"
    src.mkdir()
    stage.mkdir()
    compat = src / "tokenizer-compat"
    compat.mkdir()
    (compat / "chat_template.jinja").write_text("template")
    (compat / "private.txt").write_text("not model data")
    names = ["first.safetensors", "second.safetensors"]
    (src / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict(zip(["a", "b"], names, strict=True))})
    )
    for key, name in zip(["a", "b"], names, strict=True):
        save_file({key: torch.tensor([0])}, src / name)
        save_file({key: torch.tensor([1])}, stage / name)
    row = {"checkpoint": checkpoint_id(src)}
    if missing:
        (stage / names[1]).unlink()
        with pytest.raises(ValueError, match="shard"):
            build(src, stage, row, NS())
        return
    build(src, stage, row, NS())
    dest = apply_compact_edit(src, stage / NAME, tmp_path / "restored")
    assert (dest / "tokenizer-compat/chat_template.jinja").read_text() == "template"
    assert not (dest / "tokenizer-compat/private.txt").exists()


@pytest.mark.parametrize("publish", [False, True])
def test_relative_index_paths_survive_staging_and_compact_rebuild(tmp_path, publish):
    from lucid2.infra.hub import _stage

    src, stage, dest = (tmp_path / name for name in ("stock", "edited", "dest"))
    name = "./nested/shard.safetensors"
    for root in (src, stage):
        (root / "nested").mkdir(parents=True)
        (root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"a": name}})
        )
        save_file({"a": torch.tensor([int(root == stage)])}, root / name)
    if publish:
        dest.mkdir()
        _stage(stage, dest, False)
    else:
        build(src, stage, {"checkpoint": checkpoint_id(src)}, NS())
        apply_compact_edit(src, stage / NAME, dest)
    assert (dest / name).read_bytes() == (stage / name).read_bytes()


@pytest.mark.parametrize("where", ["build", "apply"])
def test_compact_checks_unindexed_shards_against_source(tmp_path, where):
    src, stage, result = (tmp_path / n for n in ("stock", "export", "result"))
    src.mkdir()
    stage.mkdir()
    for key in ("a", "b"):
        for root in (src, stage):
            save_file(
                {key: torch.tensor([int(root == stage)])}, root / (key + ".safetensors")
            )
    row = {"checkpoint": checkpoint_id(src)}
    if where == "build":
        (stage / "b.safetensors").unlink()
        with pytest.raises(ValueError, match="shard"):
            build(src, stage, row, NS())
        return

    build(src, stage, row, NS())
    bad = tmp_path / "incomplete.zip"
    with ZipFile(stage / NAME) as original, ZipFile(bad, "w") as archive:
        manifest = json.loads(original.read("manifest.json"))
        del manifest["files"]["b.safetensors"]
        archive.writestr("manifest.json", json.dumps(manifest))
        for name in original.namelist():
            if name != "manifest.json":
                archive.writestr(name, original.read(name))
    with pytest.raises(ValueError, match="shard"):
        apply_compact_edit(src, bad, result)
    assert not result.exists()


def test_compact_build_checks_pack_manifest_for_missing_nested_shards(tmp_path):
    src, stage = tmp_path / "stock", tmp_path / "export"
    (src / "weights").mkdir(parents=True)
    stage.mkdir()
    for root in (src, stage):
        save_file({"a": torch.tensor([0])}, root / "shared.safetensors")
    save_file({"b": torch.tensor([1])}, src / "weights/expert.safetensors")
    (src / "pack.json").write_text(
        json.dumps({"files": ["shared.safetensors", "weights/expert.safetensors"]})
    )
    with pytest.raises(ValueError, match="shard"):
        build(src, stage, {"checkpoint": "fixture"}, NS())


@pytest.mark.parametrize("damage", ["shape", "dtype", "missing-header", "extra-bytes"])
def test_compact_rejects_layout_changes_even_with_matching_hashes(tmp_path, damage):
    import hashlib
    from lucid2.edit.safetensors_io import write_safetensors_file
    from lucid2.infra.compact import digest, reconstruct

    src = tmp_path / "original.safetensors"
    alt = tmp_path / "other.safetensors"
    write_safetensors_file(src, {"w": ("I16", (2,), b"abcd")})
    dtype, shape = ("F16", (2,)) if damage == "dtype" else ("I16", (1, 2))
    if damage == "extra-bytes":
        dtype, shape = "I16", (2,)
    write_safetensors_file(alt, {"w": (dtype, shape, b"abcd")})
    header = alt.read_bytes()[:-4]
    if damage == "extra-bytes":
        header += b"extra"
    predicted = src.read_bytes() if damage == "missing-header" else header + b"abcd"
    entry = {
        "original": digest(src),
        "edited": hashlib.sha256(predicted).hexdigest(),
        "header": None if damage == "missing-header" else "header",
        "changes": [],
    }
    with ZipFile(tmp_path / "artifact.zip", "w") as z:
        z.writestr("header", header)
    with (
        ZipFile(tmp_path / "artifact.zip") as z,
        pytest.raises(ValueError, match="layout|header"),
    ):
        reconstruct(z, src, tmp_path / "out.safetensors", entry)


def test_stage_export_cannot_invent_unrecorded_screening_evidence(tmp_path):
    from unittest.mock import Mock
    from lucid2.search.runner import stage_export

    session = NS(
        apply=Mock(return_value="edit"),
        restore=Mock(),
        save=Mock(),
        generate=Mock(return_value=["ok"]),
        local=NS(settings=NS(seed=0, custom_code=False)),
    )
    row = dict(parameters={}, digest="edit", hit_indices=[0])
    with pytest.raises(ValueError, match="screening response digest"):
        stage_export(session, tmp_path, tmp_path / "stage", row)
    session.generate.assert_not_called()
    session.save.assert_not_called()
    session.restore.assert_called_once()
    assert "response_digest" not in row
