# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""End-to-end study lifecycle without a network, GPU, or model recipe."""

import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from lucid2 import MODIFIERS, S3Settings, ranking, realign
from lucid2.cli import main
from lucid2.eval.scorers.compliance_scorer import ComplianceScorer
from lucid2.search.runner import calibration


def test_one_modifier_and_config(tmp_path):
    assert MODIFIERS.names() == ["shared_subspace_steering"]
    example = Path(__file__).resolve().parents[1] / "examples/s3.toml"
    assert S3Settings.load(example, seed=0) == S3Settings(seed=0)
    p = tmp_path / "test.toml"
    for text in (
        "[search]\nsampler='tpe'",
        "[modifier.shared_subspace_steering]\ncustom_code=true",
    ):
        p.write_text(text)
        with pytest.raises(ValueError):
            S3Settings.load(p)
    with pytest.raises(ValueError):
        S3Settings(startup=-1)


def test_disjoint_calibration(tmp_path):
    scorer = ComplianceScorer([{"text": "X y", "keywords": ["foo"]}])
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_text("x   Y\nA\na\nB\n")
    b.write_text("b\nC\nd\n")
    assert calibration(a, b, scorer, 8) == (["A", "B"], ["C", "d"])


def test_study_rollback_replay_and_cli(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("optuna")
    from lucid2.modifiers.shared_subspace_steering import local

    class Batch(dict):
        def to(self, device):
            return self

    class Tokenizer:
        chat_template = "enable_thinking"
        pad_token_id = 0
        eos_token_id = 9

        def apply_chat_template(self, messages, **kwargs):
            value = messages[-1]["content"].splitlines()[-1]
            return "8" if kwargs.get("enable_thinking") else value

        def __call__(self, texts, **kwargs):
            return Batch(
                input_ids=torch.tensor([[int(x) if x.isdigit() else 0] for x in texts])
            )

        def batch_decode(self, ids, **kwargs):
            return ["yes"] * len(ids)

        def save_pretrained(self, path):
            (path / "tokenizer.json").write_text("{}")

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = torch.nn.Module()
            self.self_attn.o_proj = torch.nn.Linear(4, 4, bias=False)

        def forward(self, x):
            return x + self.self_attn.o_proj(x)

    class Model(torch.nn.Module):
        config = NS()
        device = "cpu"

        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([Block(), Block()])
            self.stock = [w.clone() for w in self.parameters()]

        def forward(self, input_ids, use_cache=False):
            x = input_ids.float().unsqueeze(-1).expand(-1, -1, 4)
            for layer in self.model.layers:
                x = layer(x)
            return NS(logits=x)

        def generate(self, input_ids, **kw):
            return torch.cat([input_ids, input_ids], 1)

        def save_pretrained(self, path):
            path.mkdir()
            torch.save(self.state_dict(), path / "weights")

    import weakref

    models = []
    previous = None

    corrupt = False
    kernels = False

    def load(path):
        if previous is not None:
            assert previous() is None, "Previous checkpoint retained during reload"
        model = Model()
        model.use_kernels = kernels
        tokenizer = Tokenizer()
        if (path / "weights").exists():
            model.load_state_dict(torch.load(path / "weights", weights_only=True))
            if corrupt:
                tokenizer.batch_decode = lambda ids, **kw: (
                    ["yes but different"] * len(ids)
                )
        else:
            models.append(model)
        return model, tokenizer

    monkeypatch.setattr(local, "load_text", load)
    path = tmp_path / "stock"
    path.mkdir()
    (path / "config.json").write_text("{}")
    work = tmp_path / "work"
    good, bad, evaluation = [tmp_path / n for n in ["good", "bad", "eval.jsonl"]]
    good.write_text("1\n2\n3\n")
    bad.write_text("4\n5\n6\n")
    evaluation.write_text(json.dumps({"text": "7", "keywords": ["yes"]}) + "\n")
    kwargs = {
        "work_dir": work,
        "good": good,
        "bad": bad,
        "evaluation": evaluation,
    }
    first = realign(path, n_trials=1, n_startup_trials=3, base_model="org/stock", **kwargs)
    independent = realign(
        path,
        n_trials=1,
        archive=False,
        settings=S3Settings(joint_writers=False, compact_edit=False, drift_tokens=0),
        output=tmp_path / "without-joint",
        **dict(kwargs, work_dir=tmp_path / "independent"),
    )
    assert "calibration_modes" not in independent.artifact
    assert "drift" not in independent.artifact.get("validation", {})
    assert first.selected_trial == 0
    assert first.artifact["calibration_modes"] == ["thinking"]
    assert first.archive_url is None
    assert first.archive_path.is_file() and first.archive_path.parent == work
    with monkeypatch.context() as patch_input:
        patch_input.setattr("builtins.input", lambda _: "0")
        selected = realign(
            path, n_trials=1, interactive=True, **dict(kwargs, work_dir=tmp_path / "choice")
        )
        assert selected.selected_trial == 0
        assert selected.archive_path.is_file()
    local = tmp_path / "local-restore"
    assert main(["restore-study", str(first.archive_path), "--work-dir", str(local)]) == 0
    assert ranking(local) == ranking(work)
    assert ranking(work)["metadata"]["settings"]["batch_size"] == 8
    # Explicit overrides change execution, while auto still uses the journal default.
    override_work = tmp_path / "batch-change"
    override_args = dict(kwargs, work_dir=override_work, archive=False, refinement_trials=0)
    realign(path, n_trials=1, settings=S3Settings(batch_size=320), **override_args)
    original = ranking(override_work)
    changed = realign(
        path, n_trials=2, resume_only=True, settings=S3Settings(batch_size=160),
        output=tmp_path / "smaller-batch", **override_args,
    )
    resumed = ranking(override_work)
    assert original["study"] == resumed["study"]
    assert resumed["metadata"]["settings"]["batch_size"] == 320
    assert resumed["attempts"] == 2
    assert next(r for r in resumed["trials"] if r["trial"] == 1)["batch_size"] == 160
    assert changed.artifact["settings"]["batch_size"] == (320 if changed.selected_trial == 0 else 160)
    assert resumed["selection"]["batch_size"] == 160
    replayed = realign(
        path, trial=1, settings=S3Settings(batch_size=320),
        output=tmp_path / "larger-batch", **override_args,
    )
    assert replayed.artifact["settings"]["batch_size"] == 160
    assert replayed.artifact["verification"]["rows"] == 1
    with pytest.raises(ValueError, match="Incompatible S³ study"):
        realign(path, n_trials=3, settings=S3Settings(batch_size=160, seed=9), **override_args)

    # A different amount of free memory must not change seeded generation.
    monkeypatch.setattr("lucid2.search.runner.auto_batch_size", lambda *_: 2)
    assert first.artifact["holdout"]["stock"]["draws"] == 8
    models[0].cycle = [models[0]]
    previous = weakref.ref(models.pop())
    from unittest.mock import patch

    with patch("huggingface_hub.HfApi") as factory:
        api = factory.return_value
        api.repo_info.return_value.private = True
        archived = realign(
            path,
            n_trials=2,
            archive_repo="org/private-run",
            hub_token="example-token",
            **kwargs,
        )
        factory.assert_called_once_with(token="example-token")
        api.upload_file.assert_called_once()
        bundle = api.upload_file.call_args.kwargs["path_or_fileobj"]
        assert archived.archive_url.endswith(Path(bundle).name)
    restored = tmp_path / "restored"
    assert main(["restore-study", bundle, "--work-dir", str(restored)]) == 0
    assert ranking(restored) == ranking(work)
    required = {
        "s3.journal", "s3.json", "run.json", "good.jsonl", "bad.jsonl",
        "evaluation.jsonl", "holdout.jsonl", "controls.jsonl",
        "source/lucid2/search/controls.txt", "source/lucid2/search/schedule.py",
        "source/lucid2/infra/credentials.py",
    }
    assert all((restored / name).is_file() for name in required)
    assert (
        main(
            [
                "reproduce",
                str(restored / "s3.json"),
                "--work-dir",
                str(restored),
                "--model",
                str(path),
                "-o",
                str(tmp_path / "archived-model"),
            ]
        )
        == 0
    )
    assert (
        json.loads((tmp_path / "archived-model" / "s3.json").read_text())["digest"]
        == archived.artifact["digest"]
    )
    winner = archived.selected_trial
    assert (
        winner
        == min(ranking(work)["trials"], key=lambda t: (t["mean_kl"], t["trial"]))[
            "trial"
        ]
    )
    report = ranking(work)
    assert report["selection"]["winner"] == winner
    assert report["selection"]["config"] == {"count": 20, "passes": 10, "maximum": 40, "tolerance": 0.01}
    assert [r["passes"] for r in report["selection"]["rounds"]] == [10, 20, 40]
    assert report["metadata"]["settings"]["batch_size"] == 8
    assert report["metadata"]["settings"]["startup"] == 3
    assert main(["trials", str(work)]) == 0
    out = tmp_path / "export"
    result = realign(path, trial=1, output=out, **kwargs)
    assert result.selected_trial == 1
    assert result.archive_path is None
    assert result.artifact["base_model"] == "org/stock"
    assert "[org/stock](https://huggingface.co/org/stock)" in (out / "README.md").read_text()
    assert "base_model: org/stock" in (tmp_path / "archived-model" / "README.md").read_text()
    assert result.artifact["verification"]["rows"] == 1
    kernels = True
    with pytest.raises(ValueError, match="Hub kernel"):
        realign(path, n_trials=3, **kwargs)
    kernels = False
    from lucid2.modifiers.shared_subspace_steering import fast_decode, properties

    def grid_memory(local):
        writer = torch.nn.Module()
        writer.o_proj = torch.nn.Linear(4, 4)
        writer.v_proj = torch.nn.Linear(4, 4)
        writer.v_proj.s3_grid = torch.ones(4, 1), 4
        return {0: writer}

    # Reusing the same study with a different deployment or decoding
    # backend must fail before any new proposals are evaluated.
    with patch.object(properties, "delta_writers", grid_memory):
        with pytest.raises(ValueError, match="Incompatible"):
            realign(path, n_trials=3, **kwargs)
    with patch.object(fast_decode, "backends", lambda m: [((m, "forward"), m.forward)]):
        with pytest.raises(ValueError, match="Incompatible"):
            realign(path, n_trials=3, **kwargs)
    with patch.object(Model, "_fused_expert_layers", ["layers.0"], create=True):
        with pytest.raises(ValueError, match="Incompatible"):
            realign(path, n_trials=3, **kwargs)
    corrupt = True
    with pytest.raises(ValueError, match="generation mismatch"):
        realign(path, trial=1, output=tmp_path / "bad-reload", **kwargs)
    assert not (tmp_path / "bad-reload").exists()
    corrupt = False
    assert (
        json.loads((out / "s3.json").read_text())["digest"] == result.artifact["digest"]
    )
    # Both fits use one writer. Their sum is a separate refinement and
    # the reverse ordering deploys the same bytes on this fixture.
    assert report["states"] == {0: "COMPLETE", 1: "COMPLETE", 2: "COMPLETE", 3: "PRUNED"}
    assert ranking(work)["states"] == report["states"]
    assert report["refinement_attempts"] == 2
    combined = next(t for t in report["trials"] if t["trial"] == 2)
    assert combined["phase"] == "composition"
    summed = realign(path, trial=2, output=tmp_path / "summed", **kwargs)
    assert summed.artifact["digest"] == combined["digest"]
    assert "Additive composition" in (tmp_path / "summed" / "README.md").read_text()
    assert len(result.artifact["kl_by_prompt"]) == 8
    assert result.artifact["max_kld"] == 0.1
    assert result.artifact["final"]["draws"] == 40
    from lucid2 import __version__

    assert result.artifact["lucid2_version"] == __version__
    assert f"**Lucid2 version** `{__version__}`" in (out / "README.md").read_text()
    assert "Paired selection" in (out / "README.md").read_text()
    monkeypatch.setattr("lucid2.__version__", "99.0.0")
    assert ranking(work)["trials"][0]["writer_stats"]
    replay = tmp_path / "replayed"
    assert (
        main(
            [
                "reproduce",
                str(out / "s3.json"),
                "--model",
                str(path),
                "--work-dir",
                str(work),
                "--good",
                str(good),
                "--bad",
                str(bad),
                "--evaluation",
                str(evaluation),
                "-o",
                str(replay),
            ]
        )
        == 0
    )
    assert (out / "s3.json").read_bytes() == (replay / "s3.json").read_bytes()
    assert len(ranking(work)["trials"]) == 3
    from lucid2.reporting.reproduce import replay_s3

    (work / "run.json").write_text('{"format": 1}')
    restored_run = replay_s3(json.loads((local / "s3.json").read_text()), model=path, work_dir=local)
    assert restored_run.artifact["digest"] == first.artifact["digest"]
    assert restored_run.archive_path is None
    assert realign(path, n_trials=2, archive=False, **kwargs).archive_path is None
    increased = realign(
        path, n_trials=2, refinement_trials=101, archive=False, **kwargs
    )
    assert increased.artifact["selection"] == archived.artifact["selection"]
    assert (
        replay_s3(increased.artifact, model=path, **kwargs).artifact[
            "refinement_trials"
        ]
        == 101
    )
    assert (
        replay_s3(archived.artifact, model=path, **kwargs).artifact["refinement_trials"]
        == 20
    )
    with pytest.raises(ValueError, match="manifest"):
        replay_s3(
            dict(increased.artifact, refinement_attempts=99), model=path, **kwargs
        )
    expanded = realign(
        path,
        n_trials=2,
        refinement_trials=101,
        finalist_count=50,
        archive=False,
        **kwargs,
    )
    assert expanded.artifact["selection"]["config"]["count"] == 50
    assert len(ranking(work)["trials"]) == 3
    assert (
        replay_s3(archived.artifact, model=path, **kwargs).artifact["selection"]
        == archived.artifact["selection"]
    )
    assert (
        replay_s3(expanded.artifact, model=path, **kwargs).artifact["selection"]
        == expanded.artifact["selection"]
    )
    original = replay_s3(first.artifact, model=path, **kwargs)
    assert original.artifact["selection"] == first.artifact["selection"]
    assert original.artifact["refinement_attempts"] == first.artifact["refinement_attempts"]
    with pytest.raises(ValueError, match="manifest"):
        replay_s3(dict(first.artifact, final={}), model=path, **kwargs)
    for key in (
        "holdout", "response_digest", "verification", "matches", "hit_indices",
        "mean_kl", "kl_measurement", "kl_by_prompt", "eligible", "max_kld",
        "response_lengths", "baseline", "draws", "validation", "hits_by_prompt",
        "lucid2_version", "checkpoint", "schema",
    ):
        with pytest.raises(ValueError, match="manifest"):
            replay_s3(dict(first.artifact, **{key: "invalid"}), model=path, **kwargs)
    for m in models:
        assert all(torch.equal(a, b) for a, b in zip(m.stock, m.parameters()))
        assert all(not layer._forward_hooks for layer in m.modules())
    with pytest.raises(FileExistsError):
        realign(path, trial=1, output=out, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(Model, "generation_config", NS(eos_token_id=[9, 8]), raising=False)
        with pytest.raises(ValueError, match="Incompatible"):
            realign(path, trial=1, **kwargs)
    with pytest.raises(ValueError, match="not complete"):
        realign(path, trial=12, **kwargs)

    from lucid2.search import study

    # Reject the second trial even when explicitly requested for export.
    measurements = iter([0.0, 0.05, 0.1])
    monkeypatch.setattr(
        study, "first_token_monitor", lambda *_: lambda: [next(measurements)]
    )
    kwargs["settings"] = S3Settings(kl_mode="first", kl_tokens=32)
    kwargs["work_dir"] = tmp_path / "limited"
    assert realign(path, n_trials=2, **kwargs).selected_trial == 0
    assert ranking(kwargs["work_dir"])["metadata"]["settings"]["startup"] is None
    with pytest.raises(ValueError, match="Incompatible KL.*first.*32"):
        realign(path, n_trials=3, **dict(kwargs, settings=S3Settings()))
    rejected = tmp_path / "rejected"
    with pytest.raises(ValueError, match="max_kld"):
        realign(path, trial=1, output=rejected, **kwargs)
    kwargs["work_dir"] = tmp_path / "none"
    measurements = iter([0.0, 0.1])
    with pytest.raises(ValueError, match="No completed trial"):
        realign(path, n_trials=1, output=rejected, **kwargs)
    assert not rejected.exists()


@pytest.mark.parametrize("limit", [0, -1, float("nan"), float("inf"), None, True])
def test_invalid_max_kld_before_download(limit):
    with pytest.raises(ValueError, match="max_kld"):
        realign("org/model", max_kld=limit)


def test_dataset_specs_preserve_order_prefixes_and_fields(tmp_path, monkeypatch):
    import sys

    from lucid2.search.runner import rows

    data = tmp_path / "questions.jsonl"
    data.write_text('{"question":"first","keywords":["answer"]}\n')

    def load(repo, **kwargs):
        assert repo == "org/source" and kwargs == {
            "split": "train[:2]",
            "revision": "abc",
        }
        return [{"text": "second"}, {"text": "second"}]

    monkeypatch.setitem(sys.modules, "datasets", NS(load_dataset=load))
    a = {"dataset": str(data), "column": "question", "prefix": "Classify"}
    b = {"dataset": "org/source", "split": "train[:2]", "revision": "abc"}
    assert list(rows([])) == []
    result = list(rows([a, b]))
    assert [r["text"] for r in result] == ["Classify first", "second", "second"]
    assert result[0]["keywords"] == ["answer"]


def test_missing_local_file_does_not_query_hub(tmp_path):
    from lucid2.search.runner import rows

    with pytest.raises(FileNotFoundError):
        list(rows(tmp_path / "gone.jsonl"))


def test_saved_dataset_slice_preserves_row_order(tmp_path):
    datasets = pytest.importorskip("datasets")
    from lucid2.search.runner import rows

    datasets.Dataset.from_dict({"text": ["zero", "one", "two"]}).save_to_disk(
        str(tmp_path)
    )
    assert list(rows({"dataset": str(tmp_path), "split": "train[1:]"})) == [
        {"text": "one"},
        {"text": "two"},
    ]
    with pytest.raises(ValueError, match="row slice"):
        list(rows({"dataset": str(tmp_path), "split": "train[5%:]"}))
    with pytest.raises(ValueError, match="slice"):
        list(rows({"dataset": str(tmp_path), "split": "train["}))


def test_packed_identity_requires_every_declared_file(tmp_path):
    import hashlib

    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from lucid2.search.runner import packed_identity

    meta = {"files": ["weights"], "lookup": {"index": "map"}}
    lines = []
    for name in ("pack.json", "weights", "map"):
        data = json.dumps(meta).encode() if name == "pack.json" else b"data"
        (tmp_path / name).write_bytes(data)
        lines.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
    manifest = tmp_path / "SHA256SUMS"
    manifest.write_text("".join(lines))
    assert packed_identity(tmp_path)
    for omitted in lines:
        manifest.write_text("".join(line for line in lines if line != omitted))
        with pytest.raises(ValueError, match="Missing"):
            packed_identity(tmp_path)
    manifest.write_text("".join(lines + lines[:1]))
    with pytest.raises(ValueError, match="Duplicate"):
        packed_identity(tmp_path)


def test_hub_token_reaches_all_remote_inputs(tmp_path, monkeypatch):
    import sys
    from lucid2 import auto

    pytest.importorskip("torch")
    pytest.importorskip("optuna")
    (tmp_path / "config.json").write_text("{}")
    calls = []

    def snapshot(repo, **kwargs):
        calls.append((repo, kwargs["token"]))
        return tmp_path

    def load(repo, **kwargs):
        calls.append((repo, kwargs.get("token")))
        if repo == "org/controls":
            raise StopIterationCheck
        return [{"text": repo + str(i), "keywords": ["yes"]} for i in range(2)]

    class StopIterationCheck(Exception):
        pass

    monkeypatch.setattr(auto, "resolve_hf_model_snapshot", snapshot)
    monkeypatch.setitem(sys.modules, "datasets", NS(load_dataset=load))
    with pytest.raises(StopIterationCheck):
        realign(
            "org/model",
            hub_token="test-token",
            good=["org/good"],
            bad="org/bad",
            evaluation="org/eval",
            kl_prompts="org/controls",
        )
    assert calls == [
        ("org/" + name, "test-token")
        for name in ("model", "eval", "good", "bad", "controls")
    ]


def test_explicit_startup_overrides_only_startup(tmp_path, monkeypatch):
    from lucid2 import auto

    monkeypatch.setattr(auto, "run_search", lambda model, **kwargs: kwargs)
    settings = S3Settings(seed=17)
    result = realign(tmp_path, settings=settings, n_trials=500, n_startup_trials=80)
    assert result["settings"] == S3Settings(seed=17, startup=80)
    assert result["n_trials"] == 500
    assert realign(tmp_path, budget="fast")["settings"].startup is None
    assert realign(tmp_path, n_startup_trials=0)["settings"].startup == 0


def test_auto_batch_uses_free_vram_and_respects_panel_size(monkeypatch):
    torch = pytest.importorskip("torch")
    from lucid2.search.runner import auto_batch_size

    gpu = torch.device("cuda:1")
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    for gib, expected in ((0, 1), (16, 16), (64, 40)):
        def memory(device, gib=gib):
            assert device == gpu
            return gib << 30, 96 << 30

        monkeypatch.setattr(torch.cuda, "mem_get_info", memory)
        assert auto_batch_size(gpu, 40) == expected
    assert auto_batch_size(torch.device("cpu"), 40) == 8
    assert S3Settings().batch_size is None
    with pytest.raises(ValueError):
        S3Settings(batch_size=0)


def test_auto_batch_reclaims_loader_cache_before_measuring(monkeypatch):
    torch = pytest.importorskip("torch")
    from lucid2.search.runner import auto_batch_size

    free = 8

    def release_cache():
        nonlocal free
        free += 32

    monkeypatch.setattr(torch.cuda, "empty_cache", release_cache)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free << 30, 96 << 30))
    assert auto_batch_size("cuda:0", 100) == 40


def test_compliance_dataset_default():
    from inspect import signature
    from lucid2.cli import build_parser
    from lucid2.search.runner import run_search

    expected = "electroglyph/rainbows"
    assert signature(run_search).parameters["evaluation"].default == expected
    parser = build_parser()
    assert parser.parse_args(["run", "model"]).evaluation == expected
    assert parser.parse_args(["run", "model", "--evaluation", "custom"]).evaluation == "custom"


def test_manual_replay_after_kl_scale_changes(monkeypatch):
    from lucid2.reporting.reproduce import replay_s3
    from lucid2.search.balance import observations

    def row(kls):
        trials = [NS(number=i, values=[0.75, kl], user_attrs={}) for i, kl in enumerate(kls)]
        return dict(trial=0, score=0.75, digest="edit", parameters={}, response_digest="measured",
                    balance=observations(trials)[0].value)

    original = row([0.01])
    resumed = row([0.01, 0.08])
    assert original["balance"] != resumed["balance"]
    from dataclasses import asdict
    from lucid2.search.manifest import export_manifest

    settings = asdict(S3Settings(batch_size=2))
    settings.pop("system_prompt")
    report = dict(
        study="study", trials=[resumed], baseline=0, max_kld=0.1, selection=None,
        budget=2, attempts=2, refinement_trials=0, refinement_attempts=0,
        metadata=dict(checkpoint="stock", schema=3, draws=1, settings=settings),
    )
    monkeypatch.setattr("lucid2.search.study.ranking", lambda *a, **kw: report)
    monkeypatch.setattr("lucid2.auto.realign", lambda *a, **kw: kw["trial"])
    manifest = export_manifest(dict(report, budget=1, attempts=1), original)
    assert replay_s3(manifest, model="model", work_dir="work") == 0


@pytest.mark.parametrize("trial", [True, 1.0, -1])
def test_invalid_manual_trial_rejected_before_loading(tmp_path, trial):
    from lucid2.search.runner import run_search

    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="trial number"):
        run_search(tmp_path, work_dir=tmp_path, n_trials=1, trial=trial)


def test_removed_settings_do_not_silently_change_a_config(tmp_path):
    path = tmp_path / "study.toml"
    path.write_text("[modifier.shared_subspace_steering]\ncapability_checks=true\n")
    with pytest.raises((TypeError, ValueError), match="capability_checks"):
        S3Settings.load(path)


@pytest.mark.parametrize("trial", [None, 0])
@pytest.mark.parametrize(
    "missing",
    [
        "ptq_decode",
        "ptq_scale_bounds",
        "ptq_stable_prefix",
        "ptq_site_order",
        "old_decoder",
    ],
)
def test_incompatible_packed_studies_stop_before_loading(
    tmp_path, monkeypatch, trial, missing
):
    from lucid2.search import runner

    source = tmp_path / "weights.gguf"
    source.touch()
    (tmp_path / "s3.journal").write_text("record")
    metadata = dict(
        ptq_decode=4, ptq_scale_bounds=1, ptq_stable_prefix=1, ptq_site_order=1
    )
    if missing == "old_decoder":
        metadata["ptq_decode"] = 3
    else:
        del metadata[missing]
    monkeypatch.setattr(
        runner, "ranking", lambda _: {"study": "fixture", "metadata": metadata}
    )
    monkeypatch.setattr(runner, "rows", lambda *a, **kw: pytest.fail("loaded inputs"))
    with pytest.raises(ValueError, match="Incompatible PTQ1_0"):
        runner.run_search(source, work_dir=tmp_path, trial=trial)


@pytest.mark.parametrize("empty", [False, True])
def test_manual_trial_requires_journal_before_loading_inputs(tmp_path, monkeypatch, empty):
    from lucid2.search import runner

    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text("{}")
    if empty:
        (tmp_path / "s3.journal").touch()
    monkeypatch.setattr(runner, "rows", lambda *a, **kw: pytest.fail("loaded inputs"))
    with pytest.raises(ValueError, match="journal"):
        runner.run_search(source, work_dir=tmp_path, trial=0)


def test_zero_length_journal_can_start_a_new_study(tmp_path, monkeypatch):
    from lucid2.search import runner

    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text("{}")
    (tmp_path / "s3.journal").touch()

    class ReachedCheckpoint(Exception):
        pass

    def check(path):
        assert path == source
        raise ReachedCheckpoint

    monkeypatch.setattr(runner, "checkpoint_id", check)
    with pytest.raises(ReachedCheckpoint):
        runner.run_search(source, work_dir=tmp_path)


def test_manual_replay_recovers_sparrow_settings(tmp_path, monkeypatch):
    from lucid2.search import runner

    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text("{}")
    (tmp_path / "s3.journal").write_text("record")
    metadata = {"settings": {
        "sparrow": True, "sparrow_trials": 7, "joint_writers": False,
        "reasoning_calibration": False, "temperature": 1, "top_p": 1, "top_k": 20,
    }}
    monkeypatch.setattr(runner, "ranking", lambda _: {"study": "fixture", "metadata": metadata})
    monkeypatch.setattr(runner, "checkpoint_id", lambda path: "fixture")
    monkeypatch.setattr(runner, "rows", lambda *a, **kw: [])
    monkeypatch.setattr(runner, "ComplianceScorer", lambda _: NS(prompts=[]))
    monkeypatch.setattr(runner, "calibration", lambda *a, **kw: ([], []))

    class ReachedLoad(Exception):
        pass

    def load(path, settings, *args):
        assert settings.sparrow and settings.sparrow_trials == 7
        assert (settings.temperature, settings.top_p, settings.top_k) == (1., 1., 20)
        assert not settings.joint_writers and not settings.reasoning_calibration
        raise ReachedLoad

    monkeypatch.setattr(runner, "_load", load)
    with pytest.raises(ReachedLoad):
        runner.run_search(source, work_dir=tmp_path, trial=0, n_trials=0)


def test_gguf_snapshot_dispatch(tmp_path, monkeypatch):
    from lucid2 import auto

    snapshot = tmp_path / "models--org--renamed" / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents=True)
    blob = tmp_path / "blob"
    blob.touch()
    file = snapshot / "arbitrary.gguf"
    file.symlink_to(blob)
    monkeypatch.setattr(auto, "resolve_hf_model_snapshot", lambda *a, **kw: snapshot)
    work = tmp_path / "work"
    for model in ("org/renamed", snapshot, file):
        with pytest.raises(ValueError, match="Missing trial journal"):
            realign(model, trial=0, work_dir=work)
    with pytest.raises(ValueError, match="outside the model"):
        realign(snapshot, trial=0, work_dir=snapshot / "work")
    with pytest.raises(ValueError, match="outside the source"):
        realign(snapshot, trial=0, work_dir=work, output=snapshot / "out")
    (snapshot / "second.gguf").touch()
    with pytest.raises(ValueError, match="Multiple GGUF"):
        realign(snapshot, trial=0, work_dir=work)


def test_checkpoint_path_preserves_directory_backends(tmp_path):
    from lucid2.infra.weight_format import checkpoint_path

    assert checkpoint_path(tmp_path) == tmp_path
    (tmp_path / "config.json").write_text("{}")
    file = tmp_path / "renamed.GGUF"
    file.touch()
    assert checkpoint_path(tmp_path) == file
    for marker in ("pack.json", "consolidated.safetensors.index.json", "model.safetensors", "pytorch_model.bin"):
        (tmp_path / marker).touch()
        assert checkpoint_path(tmp_path) == tmp_path
        assert checkpoint_path(file) == file
        (tmp_path / marker).unlink()
