# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

import lucid2
from lucid2.edit.gguf_io import write_gguf
from lucid2.edit.safetensors_io import write_safetensors_file
from lucid2.infra.weight_format import fingerprint
from lucid2.cli import build_parser
from lucid2.infra.hf_jobs import HFJobSpec, build_hf_job_command, render_hf_uv_script


@pytest.fixture
def hub():
    api = Mock()
    api.list_repo_files.return_value = []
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


def record_format(root, model):
    (root / "s3.json").write_text(json.dumps({"source_weight_format": fingerprint(model)}))


@pytest.mark.parametrize("diagnostics", [False, True])
@pytest.mark.parametrize("adapter", [False, True])
def test_export_contents(tmp_path, hub, diagnostics, adapter):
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
    (tmp_path / "config.json").write_text(
        json.dumps({"auto_map": {"AutoModelForCausalLM": "modeling_custom.Decoder"}})
    )
    write_safetensors_file(tmp_path / "model.safetensors", {"w": ("U8", (1,), b"x")})
    record_format(tmp_path, tmp_path)
    card = tmp_path / "README.md"
    card.write_text("Trial 10 scored 50%")
    lora = tmp_path / "lora"
    lora.mkdir()
    files = {"lora/adapter_config.json", "lora/adapter_model.safetensors"}
    for name in files | {"lora/secret.txt", "lora/extra.safetensors"}:
        (tmp_path / name).write_text(name)
    opts = dict(upload_diagnostics=diagnostics, upload_lora=adapter)
    if adapter:
        model.update(files)
    url = lucid2.push_model_to_hub(tmp_path, "org/model", api=hub, private=True, **opts)
    assert url == "https://huggingface.co/org/model"
    assert set(hub.files) == model | {"README.md"} | (
        {"s3.json"} if diagnostics else set()
    )
    assert (b"LoRA adapter" in hub.files["README.md"]) == adapter
    if adapter:
        assert b"https://huggingface.co/org/model/tree/main/lora" in hub.files["README.md"]
        assert b'"org/model", subfolder="lora"' in hub.files["README.md"]
    assert b"Trial 10" in hub.files["README.md"]
    assert hub.files["README.md"].startswith(
        b"[Created with Lucid2](https://github.com/electroglyph/lucid2)"
    )
    assert card.read_text() == "Trial 10 scored 50%"
    assert not Path(hub.upload_folder.call_args.kwargs["folder_path"]).exists()


def test_single_file_and_private_destination(tmp_path, hub):
    model = tmp_path / "model.gguf"
    write_gguf(model, {}, {"w": (0, [1], bytes(4))})
    record_format(tmp_path, model)
    (tmp_path / "other.gguf").touch()
    hub.model_info.return_value.private = False
    with pytest.raises(ValueError, match="public"):
        lucid2.push_model_to_hub(model, "org/model", private=True, api=hub)
    hub.upload_folder.assert_not_called()
    lucid2.push_model_to_hub(model, "org/model", api=hub)
    assert set(hub.files) == {"model.gguf", "README.md"}
    assert hub.files["README.md"].startswith(b"[Created with Lucid2]")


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
            source_model=tmp_path,
            upload_lora=False,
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
    assert ("--upload-diagnostics" in render_hf_uv_script(spec)) == enabled
    assert "mistral-common" in render_hf_uv_script(spec)
    assert "mistral-common" in build_hf_job_command(spec)[-1]
    flags = ["--upload-diagnostics"] if enabled else []
    assert (
        build_parser().parse_args(["run", "org/source", *flags]).upload_diagnostics
        == enabled
    )


def test_trial_card_on_every_export_upload(tmp_path, hub):
    from lucid2.reporting.cards import CREDIT, s3_card

    trials = [
        dict(trial=i, parameters={"fit": "regression"}, matches=i, score=i / 10)
        for i in range(6)
    ]
    card = s3_card(dict(trials[-1], draws=10, baseline=0.1), trials)
    (tmp_path / "README.md").write_text(card)
    (tmp_path / "s3.json").write_text("{}")
    model = tmp_path / "model.gguf"
    write_gguf(model, {}, {"w": (0, [1], bytes(4))})
    record_format(tmp_path, model)
    for source in (tmp_path, model):
        lucid2.push_model_to_hub(source, "org/model", api=hub)
        text = hub.files["README.md"].decode()
        assert text == card and text.count(CREDIT) == 1
        assert text.split("\n---\n")[1].lstrip().startswith(CREDIT)
        assert "Shared Subspace Steering" in text and "Stock scored 10.00%" in text
        for i in range(6):
            assert f"| {i} | regression | {i} | {i * 10}.00% |" in text
        assert "s3.json" not in hub.files


def test_single_gguf_diagnostics_require_export_manifest(tmp_path, hub):
    model = tmp_path / "model.gguf"
    write_gguf(model, {}, {"w": (0, [1], bytes(4))})
    original = write_gguf(tmp_path / "original.gguf", {}, {"w": (0, [1], bytes(4))})
    (tmp_path / "stats.png").write_bytes(b"stats")
    (tmp_path / "lucid2-edit.zip").write_bytes(b"edit")
    (tmp_path / "other.gguf").touch()
    lucid2.push_model_to_hub(model, "org/model", api=hub, upload_diagnostics=True, source_model=original)
    assert set(hub.files) == {"model.gguf", "README.md"}
    record_format(tmp_path, model)
    lucid2.push_model_to_hub(model, "org/model", api=hub)
    assert set(hub.files) == {"model.gguf", "README.md"}
    lucid2.push_model_to_hub(model, "org/model", api=hub, upload_diagnostics=True)
    assert set(hub.files) == {"model.gguf", "README.md", "s3.json", "lucid2-edit.zip"}


def test_local_job_uses_bundled_cli(tmp_path):
    import subprocess
    import sys

    package = tmp_path / "src/lucid2"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    (package / "cli.py").write_text("def main(args):\n    print(args)\n    return 0\n")
    spec = HFJobSpec("org/source", "org/model", lucid2_source=str(tmp_path))
    assert "python -m lucid2.cli run" in build_hf_job_command(spec)[-1]
    script = tmp_path / "job.py"
    script.write_text(render_hf_uv_script(spec))
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(script)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "org/source" in result.stdout and "org/model" in result.stdout


def test_uv_script_forwards_job_arguments(monkeypatch):
    from unittest.mock import Mock

    import lucid2.cli

    spec = HFJobSpec(
        "org/source",
        "org/model",
        extra_args=("--seed", "123"),
        private=True,
        revision="rev",
        upload_diagnostics=True,
    )
    run = Mock(return_value=0)
    monkeypatch.setattr(lucid2.cli, "main", run)
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    with pytest.raises(SystemExit) as result:
        exec(render_hf_uv_script(spec), {"__name__": "__main__"})
    assert result.value.code == 0
    args = build_parser().parse_args(run.call_args.args[0])
    assert args.seed == 123 and args.private and args.upload_diagnostics
    assert args.revision == "rev"


def test_recover_upload_without_model_load(tmp_path,hub,monkeypatch,capsys):
    from lucid2.cli import main
    monkeypatch.setenv("HF_TOKEN","mock")
    write_safetensors_file(tmp_path / "model.safetensors", {"w": ("U8", (1,), b"x")})
    record_format(tmp_path, tmp_path)
    (tmp_path/"s3.journal").write_text("private")
    with patch("huggingface_hub.HfApi",return_value=hub) as api, patch("lucid2.auto.run_search") as search:
        assert main(["upload",str(tmp_path),"org/model","--private","--upload-diagnostics"])==0
        search.assert_not_called()
        api.assert_called_once_with(token="mock")
        assert hub.create_repo.call_args.kwargs["private"]
        assert set(hub.files)=={"README.md","s3.json","model.safetensors"}
        assert "https://huggingface.co/org/model" in capsys.readouterr().out


@pytest.mark.parametrize("upload_lora", [False, True])
def test_upload_failure_prints_recovery_command(tmp_path, capsys, upload_lora):
    with (
        patch(
            "lucid2.auto.run_search",
            return_value=SimpleNamespace(
                output=tmp_path / "export dir", artifact={"lora": {}}
            ),
        ),
        patch("lucid2.auto.push_model_to_hub", side_effect=OSError("offline")),
    ):
        with pytest.raises(OSError):
            lucid2.realign(
                tmp_path,
                push_to_hub="org/model",
                hub_private=True,
                hub_token="secret",
                upload_lora=upload_lora,
                upload_diagnostics=True,
            )
    output = capsys.readouterr().out
    assert ("--upload-lora" in output) == upload_lora
    assert "--upload-diagnostics" in output
    assert (
        "lucid2 upload" in output and "--private" in output and "secret" not in output
    )


def test_readable_run_card_and_recovery(tmp_path, hub):
    from lucid2.reporting.cards import CREDIT, METHOD, s3_card

    row = dict(
        trial=4,
        parameters={
            "fit": "convolution",
            "strength": 1.5,
            "source": 6,
            "writers": [[1, 0], [3, 0]],
        },
        matches=8,
        draws=10,
        score=0.8,
        baseline=0.1,
        mean_kl=0.02345,
        balance=0.7,
        max_kld=0.1,
        final=dict(matches=15, draws=20, score=0.75, hits_by_seed=[7, 8]),
        holdout=dict(stock=dict(draws=5, score=0.2), edited=dict(score=0.6)),
    )
    card = s3_card(row, [row])
    from lucid2.reporting.cards import upload_card
    exported = dict(row, lora={"rank": 2, "modules": 4})
    local = s3_card(exported, [row])
    assert "[PEFT adapter](./lora)" in local
    assert "## LoRA adapter" not in upload_card(local, record=exported)
    published = upload_card(local, record=exported, adapter_repo="org/model")
    assert published.count("## LoRA adapter") == 1
    assert "rank 2 across 4 modules" in published
    metrics, rest = card.split("## Winning method")
    assert CREDIT in metrics and "**Compliance**" in metrics and "75.00%" in metrics
    assert "**KLD**" in metrics and "0.02345" in metrics and "0.1" in metrics
    assert "80.00%" in metrics
    winner, method = rest.split("## Run methodology")
    assert "Convolution" in winner and "1.5" in winner and "1, 3" in winner
    assert "Shared Subspace Steering" in method and "2 passes" in method
    assert "## Held-out evaluation" in method and "60.00%" in method
    assert "## Screening trials" in method
    assert "Not measured" in s3_card(
        {
            k: v
            for k, v in row.items()
            if k not in ("mean_kl", "balance", "max_kld", "final", "holdout")
        },
        [],
    )
    model = tmp_path / "model.gguf"
    write_gguf(model, {}, {"w": (0, [1], bytes(4))})
    row["source_weight_format"] = fingerprint(model)
    (tmp_path / "s3.json").write_text(json.dumps(row))
    old = f"---\ntags: [lucid2]\n---\n\n{CREDIT}\n\n{METHOD}\n\n**Trial 4** old\n\n| Trial | Fit | Matches | Compliance |\n"
    (tmp_path / "README.md").write_text(old)
    lucid2.push_model_to_hub(model, "org/model", api=hub)
    uploaded = hub.files["README.md"].decode()
    assert uploaded.startswith("---\ntags: [lucid2]\n---")
    assert "**Lucid2 version** Not recorded" in uploaded
    assert "## Winning method" in uploaded and "| Trial | Fit |" in uploaded
    assert uploaded.count(CREDIT) == 1 and "**Trial 4** old" not in uploaded
    assert (tmp_path / "README.md").read_text() == old


def test_upload_lora_enables_export(tmp_path):
    with (
        patch("lucid2.auto.run_search") as search,
        patch("lucid2.auto.push_model_to_hub") as push,
    ):
        search.return_value.output = tmp_path
        lucid2.realign(tmp_path, push_to_hub="org/model", upload_lora=True)
        assert search.call_args.kwargs["settings"].lora
        assert push.call_args.kwargs["upload_lora"]
    assert (
        "--upload-lora"
        in build_hf_job_command(HFJobSpec("org/src", "org/model", upload_lora=True))[-1]
    )
    assert (
        build_parser()
        .parse_args(["upload", "export", "org/model", "--upload-lora"])
        .upload_lora
    )


def test_missing_or_symlinked_lora_never_published(tmp_path, hub):
    write_safetensors_file(tmp_path / "model.safetensors", {"w": ("U8", (1,), b"x")})
    record_format(tmp_path, tmp_path)
    adapter = tmp_path / "lora"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    for symlink in (False, True):
        if symlink:
            (adapter / "adapter_model.safetensors").symlink_to(
                tmp_path / "model.safetensors"
            )
        with pytest.raises(ValueError, match="unsafe adapter"):
            lucid2.push_model_to_hub(tmp_path, "org/model", api=hub, upload_lora=True)
    hub.create_repo.assert_not_called()


def test_incompatible_edit_keeps_merged_upload(tmp_path):
    with (
        patch("lucid2.auto.run_search") as search,
        patch("lucid2.auto.push_model_to_hub") as push,
    ):
        search.return_value.output = tmp_path
        search.return_value.artifact = {"lora_unavailable": "unsupported fit"}
        lucid2.realign(tmp_path, push_to_hub="org/model", upload_lora=True)
        assert push.call_args.kwargs["upload_lora"] is False


def test_adapter_requires_model_destination_and_compatible_options(tmp_path,hub):
    from lucid2.cli import main

    with pytest.raises(ValueError, match="destination"):
        lucid2.realign(tmp_path, upload_lora=True)
    with pytest.raises(ValueError, match="conflicts"):
        main(["run", "org/model", "--no-lora", "--upload-lora"])
    with pytest.raises(ValueError, match="merged model"):
        main(["upload", "export", "org/model", "--archive", "--upload-lora"])
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    with pytest.raises(ValueError, match="S³ export"):
        main(["reproduce", str(manifest), "--upload-lora"])
    write_safetensors_file(tmp_path / "model.safetensors", {"w": ("U8", (1,), b"x")})
    record_format(tmp_path, tmp_path)
    with pytest.raises(ValueError, match="adapter directory"):
        lucid2.push_model_to_hub(tmp_path, "org/model", api=hub, upload_lora=True)
    hub.create_repo.assert_not_called()


def test_upload_options_reach_current_commands(tmp_path):
    from lucid2.cli import main
    from lucid2.search.runner import RealignResult

    with patch(
        "lucid2.cli.realign", return_value=RealignResult(tmp_path, 1, {"trial": 1})
    ) as run:
        assert (
            main(["run", "org/src", "--push-to-hub", "org/model", "--upload-lora"]) == 0
        )
        assert run.call_args.kwargs["upload_lora"]
    with patch("lucid2.infra.reproduction.publish") as publish:
        main(["upload", "bundle.zip", "org/archive", "--archive"])
        publish.assert_called_once()
    manifest = tmp_path / "s3.json"
    manifest.write_text("{}")
    with patch("lucid2.cli.replay_s3", return_value=RealignResult(tmp_path, 1, {"trial": 1})) as replay:
        assert main(["reproduce", str(manifest), "--upload-lora"]) == 0
        assert replay.call_args.kwargs["upload_lora"]


def test_failed_adapter_upload_retains_retry_flag_without_diagnostics(tmp_path, capsys):
    result = SimpleNamespace(output=tmp_path, artifact={"lora": {"rank": 2}})
    with (
        patch("lucid2.auto.run_search", return_value=result),
        patch("lucid2.auto.push_model_to_hub", side_effect=OSError),
        pytest.raises(OSError),
    ):
        lucid2.realign(tmp_path, push_to_hub="org/model", upload_lora=True)
    output = capsys.readouterr().out
    assert "--upload-lora" in output and "--upload-diagnostics" not in output


def test_card_separates_screened_techniques_from_export():
    from lucid2.reporting.cards import s3_card, upload_card

    joint = {
        "fit": "joint",
        "basis": "agreement",
        "branches": "attention",
        "modes": True,
        "rank": 2,
        "weighted": True,
        "protection": 0.5,
        "writers": [[2, 0]],
    }
    winner = {"trial": 0, "parameters": joint, "matches": 2, "score": 1.0}
    row = {
        "trial": 1,
        "matches": 1,
        "score": 0.5,
        "draws": 2,
        "baseline": 0.0,
        "selection": {"winner": 0},
        "calibration_modes": ["thinking"],
        "generation": {"enable_thinking": False, "answer_prefix": "<think></think>"},
        "parameters": {
            "fit": "regression",
            "geometry": "centroid",
            "preservation": "adaptive",
            "parent": 0,
            "read": 0.5,
            "write": 0.25,
            "protect_read": True,
        },
    }
    trials = [winner, row]
    card = upload_card(s3_card(row, trials), record=row)
    chosen, rest = card.split("## Exported method")
    exported, run = rest.split("## Run methodology")
    assert (
        "Basis** agreement" in chosen and "Extra calibration modes** thinking" in chosen
    )
    assert "Extra calibration modes" not in exported
    assert "centroid" in exported and "adaptive" in exported
    assert "Memory refinement" in exported and "trial 0" in exported
    assert "Readout protection" in exported and "Readout protection" not in chosen
    del row["parameters"]["protect_read"]
    assert "Readout protection" not in s3_card(row, trials)
    assert "thinking" in run and "direct answers" in run
    assert "<think>" not in card
    assert "Joint bases tested** agreement" in run
    row["selection"] = None
    pending = s3_card(row, trials)
    assert "## Exported method" in pending and "## Winning method" not in pending
    row.pop("selection")
    card = s3_card(row, trials)
    selected, run = card.split("## Run methodology")
    assert "Extra calibration modes" not in selected and "thinking" in run
    joint["modes"] = False
    assert "thinking" not in s3_card(row, trials).split("## Run methodology")[1]


def test_card_includes_packed_projection_and_companion():
    from lucid2.reporting.cards import s3_card

    row = {
        "trial": 3,
        "matches": 1,
        "score": 0.5,
        "draws": 2,
        "baseline": 0.0,
        "parameters": {
            "fit": "regression",
            "projection": "adaptive_budget",
            "writers": [[1, 0]],
            "companion": {
                "fit": "regression",
                "projection": "iterative",
                "writers": [[4, 0]],
            },
        },
    }
    card = s3_card(row, [])
    assert "adaptive budget" in card and "iterative" in card
    assert "Edited layers** 1, 4" in card


def test_interrupted_publication_retries_cleanly(tmp_path, hub):
    model = tmp_path / "model.safetensors"
    write_safetensors_file(model, {"w": ("U8", (1,), b"x")})
    record_format(tmp_path, tmp_path)
    original = model.read_bytes()
    upload = hub.upload_folder.side_effect
    hub.upload_folder.side_effect = OSError("interrupted")
    with pytest.raises(OSError, match="interrupted"):
        lucid2.push_model_to_hub(tmp_path, "org/model", api=hub)
    assert not Path(hub.upload_folder.call_args.kwargs["folder_path"]).exists()
    assert model.read_bytes() == original
    hub.upload_folder.side_effect = upload
    hub.list_repo_files.return_value = ["README.md", "docs/notes.md", model.name]
    lucid2.push_model_to_hub(tmp_path, "org/model", api=hub)
    assert hub.files[model.name] == original


@pytest.mark.parametrize("name", ["s3.json", "audit.json", "config.json", "LICENSE", "vocab.txt", "tokenizer.tiktoken"])
def test_staged_metadata_cannot_publish_credentials(tmp_path, hub, name):
    secret = "hf_" + "X" * 32
    write_safetensors_file(tmp_path / "model.safetensors", {"w": ("U8", (1,), b"x")})
    record_format(tmp_path, tmp_path)
    path = tmp_path / name
    meta = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(
        json.dumps(dict(meta, origin="https://user:" + secret + "@example.invalid"))
    )
    with pytest.raises(ValueError, match="credential") as exc:
        lucid2.push_model_to_hub(
            tmp_path, "org/model", api=hub, upload_diagnostics=True
        )
    assert secret not in str(exc.value)
    hub.create_repo.assert_not_called()
    hub.upload_folder.assert_not_called()


def test_base_model_card_and_upload_retry(tmp_path, hub):
    from lucid2.reporting.cards import s3_card, upload_card

    row = dict(trial=0, parameters={"fit": "regression"}, matches=1, draws=2,
               score=0.5, baseline=0, base_model="org/stock")
    card = s3_card(row, [])
    link = "[org/stock](https://huggingface.co/org/stock)"
    assert card.split("---")[1].count("base_model: org/stock") == 1
    assert card.count(link) == 1
    assert upload_card(card, record=row) == card
    model = tmp_path / "model.gguf"
    write_gguf(model, {}, {"w": (0, [1], bytes(4))})
    (tmp_path / "s3.json").write_text(json.dumps(dict(row, source_weight_format=fingerprint(model))))
    for source in (model, tmp_path):
        lucid2.push_model_to_hub(source, "org/edit", api=hub)
        published = hub.files["README.md"].decode()
        assert published.count(link) == 1
        assert "base_model: org/stock" in published
        assert "s3.json" not in hub.files


def test_base_model_local_upload(tmp_path, hub):
    model = tmp_path / "model.gguf"
    write_gguf(model, {}, {"w": (0, [1], bytes(4))})
    record_format(tmp_path, model)
    (tmp_path / "README.md").write_text("---\ntags: [custom]\n---\n\nOriginal description")
    lucid2.push_model_to_hub(tmp_path, "org/edit", api=hub, base_model="org/stock")
    card = hub.files["README.md"].decode()
    assert "tags: [custom]" in card and "Original description" in card
    assert "base_model: org/stock" in card
    assert "[org/stock](https://huggingface.co/org/stock)" in card
    assert str(tmp_path) not in card
    for invalid in (str(tmp_path), "../stock", "org/name\ntags: [bad]", "org/../name"):
        with pytest.raises(ValueError, match="base_model"):
            lucid2.push_model_to_hub(tmp_path, "org/edit", api=hub, base_model=invalid)
    hub.upload_folder.assert_called_once()


def test_base_model_hub_without_archive(tmp_path):
    result = SimpleNamespace(output=None)
    with patch("lucid2.auto.resolve_hf_model_snapshot", return_value=tmp_path), \
         patch("lucid2.auto.run_search", return_value=result) as search:
        lucid2.realign("org/stock", archive=False)
        assert search.call_args.kwargs["base_model"] == "org/stock"


def test_base_model_snapshot_and_existing_header(tmp_path):
    from lucid2.reporting.cards import snapshot_repo, upload_card

    root = tmp_path / "models--org--stock" / "snapshots" / ("a" * 40)
    assert snapshot_repo(root) == snapshot_repo(root / "model.gguf") == "org/stock"
    assert snapshot_repo(tmp_path / "org" / "stock") is None
    text = "---\nbase_model: org/stock\ntags: [local]\n---\n\nSummary"
    linked = upload_card(text)
    assert "[org/stock](https://huggingface.co/org/stock)" in linked
    assert upload_card(linked) == linked
    updated = upload_card(linked, record={"base_model": "org/corrected"})
    assert "org/stock" not in updated
    assert updated.count("base_model: org/corrected") == 1
    assert updated.count("[org/corrected](https://huggingface.co/org/corrected)") == 1
    assert "tags: [local]" in updated


def test_local_base_model_cli_and_gui():
    from lucid2.gui.server import build_run_argv

    argv, _, _ = build_run_argv({"model": "./stock", "base_model": "org/stock"})
    for args in (argv[3:], ["upload", "./out", "org/edit", "--base-model", "org/stock"],
                 ["reproduce", "s3.json", "--base-model", "org/stock"]):
        assert build_parser().parse_args(args).base_model == "org/stock"


def test_replay_with_local_override_recovers_archived_base_model(tmp_path):
    from lucid2.reporting.reproduce import replay_s3

    from dataclasses import asdict
    from lucid2.search.manifest import export_manifest

    row = dict(trial=2, digest="edit", score=1.0, parameters={}, response_digest="measured")
    settings = asdict(lucid2.S3Settings(batch_size=2))
    settings.pop("system_prompt")
    report = dict(
        study="study", trials=[row], baseline=0, max_kld=0.1, selection=None,
        budget=3, attempts=3, refinement_trials=0, refinement_attempts=0,
        metadata=dict(checkpoint="stock", schema=3, draws=1, settings=settings),
    )
    manifest = export_manifest(report, row)
    archive = dict(format=1, source={"repo": "org/stock", "revision": "abc"}, settings={"system_prompt": ""})
    (tmp_path / "run.json").write_text(json.dumps(archive))
    for name in ("s3.json", "evaluation.jsonl", "good.jsonl", "bad.jsonl"):
        (tmp_path / name).touch()
    with patch("lucid2.search.study.ranking", return_value=report), patch("lucid2.auto.realign") as run:
        replay_s3(manifest, model=tmp_path / "local", work_dir=tmp_path)
    assert run.call_args.kwargs["base_model"] == "org/stock"


def test_require_lora_blocks_merged_only_publication(tmp_path, capsys):
    with (
        patch("lucid2.auto.run_search") as search,
        patch("lucid2.auto.push_model_to_hub") as push,
    ):
        search.return_value.output = tmp_path
        search.return_value.artifact = {"lora_unavailable": "unsupported fit"}
        result = lucid2.realign(tmp_path, push_to_hub="org/model", require_lora=True)
        assert result is search.return_value
        output = capsys.readouterr().out
        assert "unsupported fit" in output
        assert f"lucid2 upload {tmp_path} org/model" in output
        assert "--upload-lora" not in output
        push.assert_not_called()
        assert search.call_args.kwargs["settings"].lora
        assert "require_lora" not in search.call_args.kwargs
        search.return_value.artifact = {"lora": {"rank": 2, "modules": 3}}
        lucid2.realign(tmp_path, push_to_hub="org/model", require_lora=True)
        push.assert_called_once()
        assert push.call_args.kwargs["upload_lora"] is True


def _technique_row(fit="oblique", **options):
    params = dict(fit=fit, writers=[[1, 0]], strength=1.0)
    if fit == "oblique":
        params.update(branches="attention", basis="local", rank=2,
                      weighted=False, protection=0.25, covariance_ridge=0.01)
    params.update(options)
    return dict(trial=0, parameters=params, draws=2, matches=1, score=0.5,
                baseline=0, base_model="org/stock")


@pytest.mark.parametrize("alpha,healing,expected", [
    (0, 0, "Disabled"),
    (1, 0.5, "No additional correction"),
    (0.25, 0.5, "37.5%"),
    (0, 1, "100%"),
])
def test_card_describes_effective_healing(alpha, healing, expected):
    from lucid2.reporting.cards import s3_card, upload_card

    row = _technique_row(input_protection=alpha, healing=healing)
    card = upload_card(s3_card(row, [row]), record=row)
    method, run = card.split("## Run methodology")
    assert f"Input protection** {alpha:.6g}" in method
    assert expected in method.split("**Healing** ")[1].splitlines()[0]
    assert ("oblique healing" in run) == bool(healing and alpha < 1)
    assert "https://huggingface.co/org/stock" in method


def test_card_separates_principal_source_corrections_from_deployment():
    from lucid2.reporting.cards import s3_card

    source = _technique_row(input_protection=.25, healing=.5)
    row = _technique_row("principal", basis="trial", template=source["parameters"],
                         input_protection=.8)
    row["trial"] = 1
    method, run = s3_card(row, [source, row]).split("## Run methodology")
    assert "Source trial healing" in method and "37.5%" in method
    assert "**Healing**" not in method and "Input protection** 0.8" in method
    assert "Joint bases tested" not in run
    assert "Oblique bases tested** local" in run
    assert "Principal sources tested** oblique trial" in run


def test_regression_card_distinguishes_windows_and_packed_choices():
    from lucid2.reporting.cards import s3_card

    second = dict(fit="regression", writers=[[2, 0]], strength=.5,
                  projection="iterative", input_protection=.75)
    row = _technique_row("regression", local_fraction=.25, companion=second)
    row["encoded_projections"] = {"a": "stochastic", "b": {"method": "iterative", "variant": "base"}}
    method, run = s3_card(row, [row]).split("## Run methodology")
    assert "Local energy fraction** 0.25" in method
    assert "Packed projection** stochastic" in method
    assert "Input protection** 0.75" in method.split("Second regression window")[1]
    assert "Packed projections tested** iterative, stochastic" in run
    stream = _technique_row("regression", sequential=True, writers=[[0, 0], [1, 0]])
    assert "Sequential regression" in s3_card(stream, [])


def test_card_omits_skipped_and_unchanged_packed_writers():
    from lucid2.reporting.cards import s3_card

    row = _technique_row(writers=[[1, 0], [2, 0], [3, 1]], healing=.5)
    row["writer_stats"] = {
        "blk.1.attn_output.weight": {"skipped": "no contrast"},
        "blk.2.ssm_out.weight": {"deployed_relative_norm": 0, "rank": 2},
        "blk.3.ffn_down.weight": {"deployed_relative_norm": .1, "rank": 1},
    }
    card = s3_card(row, [])
    assert "**Edited layers** 3\n" in card
    assert "**Fitted writer ranks** 1\n" in card


def test_card_reports_stock_fit_and_only_active_writers():
    from lucid2.reporting.cards import s3_card, upload_card

    row = _technique_row(
        "principal", basis="stock", writers=[[2, 0], [2, 1], [3, 1]],
        column_fraction=.075, gate_ridge=.035, reference_weight=64., output_mix=.25,
        period=2, phase=0, modulation=1.5, periodic_branch="feed_forward",
        branch_gain=.8, reused_writers=[[3, 1]], subset=True,
        moves=[[2, 0, "output", 0, 3, -.5], [3, 1, "input", 1, 2, .25]],
    )
    row["writer_stats"] = {
        "2.0": {"skipped": "Unchanged after rounding"},
        "2.1": {"rank": 1, "applied": 1.2},
        "3.1": {"rank": 1, "applied": .8 / 1.5},
    }
    row["strength_probes"] = [{"mean_kl": .14}, {"mean_kl": .07}]
    method, run = upload_card(s3_card(row, [row]), record=row).split("## Run methodology")
    assert "7.5%" in method and "0.035" in method and "64" in method
    assert "25%" in method and "residual contrast" in method
    assert "Feed-forward gains" in method and "Attention gains" not in method
    assert "Active writers** 2.1, 3.1" in method
    assert "all visits" in method and "writer omission" in method
    assert "input coordinate" in method and "output block" not in method
    assert "periodic feed-forward gains" in run and "writer omission" in run
    assert "strength screening" in run and "input coordinate" in run
    assert "output block" in run
    row["parameters"]["reused_writers"] = [[2, 0]]
    method, run = s3_card(row, [row]).split("## Run methodology")
    assert "all visits" not in method and "all visits" in run


def test_card_distinguishes_all_screened_fits_from_lora_export():
    from lucid2.reporting.cards import s3_card

    rows = [
        _technique_row("principal", basis="adapter"),
        _technique_row("regression", geometry="quantile", preservation="projected",
                       input_fit="scaled_gate", guard=True, normalize=True,
                       independent=True, rank=2, sequential=True, local_fraction=.2),
        _technique_row("suppression", preserve=2),
        _technique_row("redirection", orientation="projection", ranking="efficiency"),
        _technique_row("convolution"),
        _technique_row("joint", basis="agreement", branches="attention", weighted=True,
                       protection=.5, attenuation=.5, rank=2),
        _technique_row("oblique", healing=.5),
        _technique_row("principal", basis="stock", modulation=1., period=2, phase=1,
                       branch_gain=1., output_mix=0., moves=[]),
    ]
    for index, trial in enumerate(rows):
        trial["trial"] = index
    method, run = s3_card(rows[0], rows).split("## Run methodology")
    assert "supplied LoRA" in method and "stock writer calibration" not in method
    assert "Methods tested** convolution, joint, oblique, principal, redirection, regression, suppression" in run
    for term in ("quantile", "projected", "scaled gate", "stream guard", "sequential regression",
                 "efficiency", "agreement", "oblique healing", "reference PCA",
                 "independent direction gains", "local energy", "measured branch weighting",
                 "visit attenuation", "column norm restoration"):
        assert term in run
    assert "periodic attention gains" not in run and "writer omission" not in run


def test_card_discloses_regression_profile_and_ignores_inactive_redirect_options():
    from lucid2.reporting.cards import s3_card

    row = _technique_row("regression", writers=[[0, 0], [1, 0]], center=0, decay=.6, edge=.8)
    row["writer_stats"] = {"0.0": {"clipped": True}, "1.0": {"clipped": False}}
    method, _ = s3_card(row, [row]).split("## Run methodology")
    assert "Window center** 0" in method and "Decay** 0.6" in method
    assert "Last-layer multiplier** 0.8" in method and "clipped" in method
    row = _technique_row("regression", projection="attention_redirect",
                         input_protection=1., geometry="quantile", normalize=True)
    card = s3_card(row, [row])
    assert "attention redirect" in card and "quantile" not in card
    assert "input protection" not in card.lower()


def test_card_separates_requested_packing_from_active_writer_choices():
    from lucid2.reporting.cards import s3_card

    row = _technique_row("regression", projection="adaptive_budget")
    row["writer_stats"] = {
        "blk.1.attn.weight": {"deployed_relative_norm": .01},
        "blk.2.attn.weight": {"deployed_relative_norm": 0.},
    }
    row["encoded_projections"] = {
        "blk.1.attn.weight": {"method": "adaptive_budget", "variant": "base"},
        "blk.2.attn.weight": {"method": "adaptive_budget", "variant": "unused"},
    }
    method, run = s3_card(row, [row]).split("## Run methodology")
    assert "adaptive budget (base)" in method and "unused" not in method
    assert "Regression targets tested** centroid" in run
    assert "Regression preservation tested** balanced" in run
    assert "Recorded writer projections** adaptive budget (base)" in run


def test_card_drops_gains_for_a_branch_removed_by_omission():
    from lucid2.reporting.cards import s3_card

    row = _technique_row("principal", basis="stock", subset=True, branch_gain=.8,
                         modulation=1.25, periodic_branch="feed_forward", period=2, phase=1)
    card = s3_card(row, [row])
    assert "writer omission" in card
    assert "feed-forward gain" not in card.lower()


def test_legacy_synthetic_checks_never_appear_on_card():
    from lucid2.reporting.cards import s3_card

    row = _technique_row("regression")
    row["validation"] = {"capabilities": {
        "stock": {"arithmetic": {"correct": 4, "total": 4}},
        "edited": {"arithmetic": {"correct": 3, "total": 4}},
    }}
    card = s3_card(row, [])
    assert "Exact-answer checks" not in card
    assert "Arithmetic" not in card


def test_retry_removes_retired_table_only_from_generated_card():
    from lucid2.reporting.cards import CREDIT, upload_card

    section = (
        "## Exact-answer checks\n\nSmall synthetic probes with strict answer formatting.\n\n"
        "| Task | Original | Edited |\n| --- | ---: | ---: |\n| Arithmetic | 4/4 | 3/4 |\n\n"
    )
    tail = "## Screening trials\n\nResults\n"
    assert upload_card(CREDIT + "\n\n" + section + tail) == CREDIT + "\n\n" + tail
    assert section in upload_card("# Custom card\n\n" + section + tail)


@pytest.mark.parametrize("single", [False, True])
def test_opt_in_diagnostics_exclude_stale_sidecars(tmp_path, hub, single):
    source = tmp_path
    if single:
        source = write_gguf(tmp_path / "model.gguf", {}, {"w": (0, [1], bytes(4))})
    else:
        write_safetensors_file(tmp_path / "model.safetensors", {"w": ("U8", (1,), b"x")})
    record_format(tmp_path, source)
    for name in ("reproduce.json", "realignment-edit.npz", "stats.png"):
        (tmp_path / name).write_text("unrelated private inputs")
    (tmp_path / "audit.json").write_text("{}")
    lucid2.push_model_to_hub(source, "org/model", api=hub, upload_diagnostics=True)
    assert {"s3.json", "audit.json"} <= hub.files.keys()
    assert not any(b"private inputs" in data for data in hub.files.values())


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_final_publication_refreshes_progress_from_audit(tmp_path, hub, single, enabled):
    source = tmp_path
    if single:
        source = write_gguf(tmp_path / "model.gguf", {}, {"w": (0, [1], bytes(4))})
    else:
        write_safetensors_file(tmp_path / "model.safetensors", {"w": ("U8", (1,), b"x")})
    record_format(tmp_path, source)
    progress = "diagnostics/progress.json"
    stale = tmp_path / progress
    stale.parent.mkdir()
    stale.write_bytes(b"private stale data")
    audit = json.dumps({
        "schema": 2, "attempts": 2, "completed": 1,
        "trials": [{"trial": 0}],
        "audit_failures": [{"trial": 1, "state": "PRUNED"}],
        "selection": {"winner": 0}, "export": {"trial": 0},
    }).encode()
    (tmp_path / "audit.json").write_bytes(audit)
    lucid2.push_model_to_hub(source, "org/model", api=hub, upload_diagnostics=enabled)
    hub.upload_folder.assert_called_once()
    hub.upload_file.assert_not_called()
    if enabled:
        assert hub.files[progress] == hub.files["audit.json"] == audit
    else:
        assert progress not in hub.files and "audit.json" not in hub.files
    assert stale.read_bytes() == b"private stale data"


def test_card_frontloads_weighted_and_validation_kld():
    from lucid2.reporting.cards import s3_card

    row = _technique_row("regression")
    metrics = dict(tokens=11, mean=.034, first_mean=.012, later_mean=.045,
                   p95=.078, maximum=.099)
    row.update(mean_kl=.023, max_kld=.1, kl_by_prompt=[.021, .025],
               kl_measurement=dict(mode="weighted", measured="weighted", strategy="greedy",
                                   tokens=8, first_weight=.25, noise_floor=.001, excess=.022,
                                   passes=1, pass_means=[.023], prompt_se=.002, repeat_se=None),
               validation=dict(drift=dict(controls=2, limit=8, stock_repeat=metrics,
                                          trials={"0": metrics})))
    other = dict(row, trial=1, phase="refinement", strength_parent=0, mean_kl=.017)
    front, method = s3_card(row, [row, other]).split("## Winning method")
    for term in ("0.017", "0.012", "0.045", "0.078", "0.099", "0.25",
                 "equal weight", "same prefix", "nats", "0.021"):
        assert term in front
    assert "strength refinement" in method
    assert "## Continuation KLD" not in method
    assert "strength refinement" not in s3_card(row, [row])


def test_card_marks_only_recorded_refinements():
    from lucid2.reporting.cards import s3_card

    row = _technique_row("regression")
    trials = [row, dict(row, trial=1, endpoint_parent=0, packed_action="tune"),
              dict(row, trial=2, protection_parent=0, direction_probe=True),
              dict(row, trial=3, packed_action="combine", composition_probes=[{"mean_kl": .031}],
                   mean_kl=.02, rejected_strength_parent=0)]
    front, body = s3_card(row, trials).split("## Winning method")
    assert "composition 0.031" in front
    for label in ("full protection comparison", "input protection refinement",
                  "packed strength tuning", "packed window combination",
                  "principal direction probe", "composition gain screening", "from trial 0"):
        assert label in body.split("## Screening trials")[1]
    assert "strength refinement" not in body


@pytest.mark.parametrize("enabled", [False, True])
def test_final_journal_upload(tmp_path, hub, enabled):
    export = tmp_path / "export"
    export.mkdir()
    write_safetensors_file(export / "model.safetensors", {"w": ("U8", (1,), b"x")})
    record_format(export, export)
    journal = tmp_path / "s3.journal"
    journal.write_bytes(b"study records")
    lucid2.push_model_to_hub(export, "org/model", api=hub, upload_diagnostics=enabled, journal_path=journal)
    assert hub.files.get("diagnostics/s3.journal") == (journal.read_bytes() if enabled else None)
