# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

import lucid2
from lucid2.cli import build_parser
from lucid2.infra.hf_jobs import HFJobSpec, build_hf_job_command, render_hf_uv_script


@pytest.fixture
def hub():
    api = Mock()
    api.create_repo.return_value = "https://huggingface.co/org/model"
    api.model_info.return_value.private = True

    def upload(folder_path, **kwargs):
        root = Path(folder_path)
        api.files = {
            p.relative_to(root).as_posix(): p.read_bytes()
            for p in root.rglob("*")
            if p.is_file()
        }

    api.upload_folder.side_effect = upload
    return api


@pytest.mark.parametrize("diagnostics", [False, True])
def test_export_contents(tmp_path, hub, diagnostics):
    model = {
        "model.safetensors",
        "config.json",
        "tokenizer.json",
        "modeling_custom.py",
        "LICENSE",
        "lookup/table.dat",
        "chat_templates/tool.jinja",
    }
    for name in model | {
        "s3.json",
        "README.md",
        "s3.journal",
        "prompts.txt",
        ".env",
        ".cache/copy.bin",
        "diagnostics.json",
        "logs/run.txt",
        "other/model.safetensors",
    }:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(name)
    model.add("pack.json")
    (tmp_path / "pack.json").write_text(
        '{"files":["model.safetensors"],"lookup":{"k":"lookup/table.dat"}}'
    )
    card = tmp_path / "README.md"
    card.write_text("Trial 10 scored 50%")
    opts = {"upload_diagnostics": True} if diagnostics else {}
    url = lucid2.push_model_to_hub(tmp_path, "org/model", api=hub, private=True, **opts)
    assert url == "https://huggingface.co/org/model"
    assert set(hub.files) == model | {"README.md"} | (
        {"s3.json"} if diagnostics else set()
    )
    assert (b"Trial 10" in hub.files["README.md"]) == diagnostics
    assert card.read_text() == "Trial 10 scored 50%"
    assert not Path(hub.upload_folder.call_args.kwargs["folder_path"]).exists()


def test_single_file_and_private_destination(tmp_path, hub):
    model = tmp_path / "model.gguf"
    model.touch()
    (tmp_path / "other.gguf").touch()
    hub.model_info.return_value.private = False
    with pytest.raises(ValueError, match="public"):
        lucid2.push_model_to_hub(model, "org/model", private=True, api=hub)
    hub.upload_folder.assert_not_called()
    lucid2.push_model_to_hub(model, "org/model", api=hub, upload_diagnostics=True)
    assert set(hub.files) == {"model.gguf", "README.md"}


def test_notebook_export(tmp_path):
    def search(model, *, output, **kwargs):
        return SimpleNamespace(output=output)

    with (
        patch("lucid2.auto.run_search", side_effect=search),
        patch("lucid2.auto.push_model_to_hub", return_value="url") as push,
    ):
        result = lucid2.realign(
            tmp_path,
            work_dir=tmp_path / "study",
            push_to_hub="org/model",
            hub_private=True,
            upload_diagnostics=True,
        )
        assert result.output.parent == tmp_path / "study" / "exports"
        assert result.pushed_repo_url == "url"
        push.assert_called_once_with(
            result.output,
            "org/model",
            private=True,
            token=None,
            upload_diagnostics=True,
        )
        again = lucid2.realign(
            tmp_path, work_dir=tmp_path / "study", push_to_hub="org/model"
        )
        assert result.output != again.output


@pytest.mark.parametrize("enabled", [True, False])
def test_job_options(enabled):
    spec = HFJobSpec("org/source", "org/model", upload_diagnostics=enabled)
    assert ("--upload-diagnostics" in build_hf_job_command(spec)[-1]) == enabled
    assert f"upload_diagnostics={enabled}" in render_hf_uv_script(spec)
    flags = ["--upload-diagnostics"] if enabled else []
    assert (
        build_parser().parse_args(["run", "org/source", *flags]).upload_diagnostics
        == enabled
    )
