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
