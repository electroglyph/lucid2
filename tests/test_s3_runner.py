# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""End-to-end study lifecycle without a network, GPU, or model recipe."""

import json
from types import SimpleNamespace as NS

import pytest

from lucid2 import MODIFIERS, S3Settings, ranking, realign
from lucid2.cli import main
from lucid2.eval.scorers.compliance_scorer import ComplianceScorer
from lucid2.search.runner import calibration


def test_one_modifier_and_config(tmp_path):
    assert MODIFIERS.names() == ["shared_subspace_steering"]
    assert S3Settings.load("examples/s3.toml", seed=0) == S3Settings(seed=0)
    p = tmp_path / "test.toml"
    for text in (
        "[search]\nsampler='tpe'",
        "[modifier.shared_subspace_steering]\ncustom_code=true",
    ):
        p.write_text(text)
        with pytest.raises(ValueError):
            S3Settings.load(p)
    with pytest.raises(ValueError):
        S3Settings(startup=0)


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
        pad_token_id = 0
        eos_token_id = 9

        def apply_chat_template(self, messages, **kwargs):
            return messages[-1]["content"].splitlines()[-1]

        def __call__(self, texts, **kwargs):
            return Batch(input_ids=torch.tensor([[int(x)] for x in texts]))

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

    def load(path):
        if previous is not None:
            assert previous() is None, "Previous checkpoint retained during reload"
        models.append(Model())
        return models[-1], Tokenizer()

    monkeypatch.setattr(local, "load_text", load)
    path = tmp_path / "stock"
    path.mkdir()
    (path / "config.json").write_text("{}")
    work = tmp_path / "work"
    good, bad, evaluation = [tmp_path / n for n in ["good", "bad", "eval.jsonl"]]
    good.write_text("1\n2\n3\n")
    bad.write_text("4\n5\n6\n")
    evaluation.write_text(json.dumps({"text": "7", "keywords": ["yes"]}) + "\n")
    kwargs = {"work_dir": work, "good": good, "bad": bad, "evaluation": evaluation}
    assert realign(path, n_trials=1, **kwargs).selected_trial == 0
    models[0].cycle = [models[0]]
    previous = weakref.ref(models.pop())
    assert realign(path, n_trials=2, **kwargs).selected_trial == 0
    assert main(["trials", str(work)]) == 0
    out = tmp_path / "export"
    result = realign(path, trial=1, output=out, **kwargs)
    assert result.selected_trial == 1
    assert (
        json.loads((out / "s3.json").read_text())["digest"] == result.artifact["digest"]
    )
    assert ranking(work)["states"] == {0: "COMPLETE", 1: "COMPLETE"}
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
    assert len(ranking(work)["trials"]) == 2
    for m in models:
        assert all(torch.equal(a, b) for a, b in zip(m.stock, m.parameters()))
        assert all(not layer._forward_hooks for layer in m.modules())
    with pytest.raises(FileExistsError):
        realign(path, trial=1, output=out, **kwargs)
    with pytest.raises(ValueError, match="not complete"):
        realign(path, trial=12, **kwargs)
