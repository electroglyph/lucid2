# SPDX-License-Identifier: Apache-2.0
"""Synthetic stock and edited distributions with known position-wise changes."""

from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
optuna = pytest.importorskip("optuna")
from lucid2 import S3Settings
from lucid2.eval.scorers.compliance_scorer import ComplianceScorer
from lucid2.reporting.cards import s3_card
from lucid2.search import kld, study, verification


class Decoder:
    tokenizer = NS(eos_token_id=3, pad_token_id=0)
    model = NS()

    def __init__(self, mode):
        self.settings = S3Settings(batch_size=2, kl_mode=mode, kl_tokens=4)
        self.edit = 0.0
        self.prompts = []
        self.reads = []

    def draw(self, rows, seed, length, *, sample):
        assert self.edit == 0
        self.prompts.append((rows[0].user, seed, sample))
        return torch.tensor([[1, 2, 3, 0]])

    def get_logits(self, rows):
        return torch.tensor([[0.0, self.edit]] * len(rows))

    def teacher_logits(self, row, tokens):
        assert tokens.tolist() == [1, 2, 3]
        self.reads.append((row.user, self.edit))
        return torch.tensor([[0.0, self.edit], [0.0, 0.0], [0.0, 0.0]])


@pytest.mark.parametrize("mode", kld.MODES)
def test_screening_branches_and_fixed_prefixes(mode):
    local = Decoder(mode)
    with kld.monitor(local, ("a", "a", "b"), 7, 0.1, study.first_token_monitor) as (
        measure,
        noise,
    ):
        assert all(floor["mean"] == 0.0 for floor in noise.values())
        assert len(local.prompts) == (0 if mode == "first" else 3)
        local.edit = 0.1
        before = len(local.reads)
        _, small = measure()
        if mode == "adaptive":
            assert small["measured"] == "first" and len(local.reads) == before
        local.edit = 1.0
        values, report = measure()
        first = 0.120114506958
        expected = {
            "first": first,
            "mean": first / 3,
            "adaptive": first / 3,
            "weighted": first / 9,
        }
        assert values == pytest.approx([expected[mode]] * 3)
        assert report["raw"] == pytest.approx(expected[mode])
        assert report["excess"] == report["raw"] and report["passes"] == 1
        if mode == "adaptive":
            assert report["first"]["raw"] > 0.1 > report["raw"]
        if mode != "first":
            assert local.prompts == [("a", 7, False), ("a", 8, False), ("b", 9, False)]
        row = {
            "trial": 0,
            "score": 0.5,
            "matches": 1,
            "draws": 2,
            "baseline": 0.0,
            "parameters": {"fit": "regression"},
            "mean_kl": report["raw"],
            "kl_measurement": report,
        }
        card = s3_card(row, [])
        assert "Stock repeat KLD" in card and "Estimated excess" in card
        if mode == "adaptive":
            assert "rechecked" in card


def test_noise_band_and_strict_raw_limit():
    floor = {"mean": 0.02, "prompt_se": 0.005}
    reads = iter([[0.12, 0.12], [0.08, 0.08]])
    values, info = kld.measure_panel(lambda: next(reads), floor, 0.1, 1)
    assert values == pytest.approx([0.1, 0.1])
    assert info["pass_means"] == [0.12, 0.08]
    assert info["repeat_se"] == pytest.approx(0.02)
    assert info["excess"] == pytest.approx(0.08)
    assert not study.eligible({"mean_kl": info["raw"]}, 0.1)
    for value, rechecks in ((0.01, 2), (0.11, 0), (0.14, 2)):
        _, info = kld.measure_panel(lambda value=value: [value], floor, 0.1, rechecks)
        assert info["passes"] == 1 and info["repeat_se"] is None
    assert kld.aggregate([torch.tensor([4.0]), torch.tensor([3.0, 1.0])], 0.0) == [
        4.0,
        1.0,
    ]


def test_adaptive_rechecks_and_resume(tmp_path):
    local = Decoder("adaptive")

    def apply(p):
        local.edit = p["strength"]

    session = NS(
        local=local,
        apply=apply,
        restore=lambda: setattr(local, "edit", 0.0),
        generate=lambda prompts, seed: ["yes"],
    )

    def run(budget):
        return study.run_study(
            tmp_path,
            identity={"fixture": 1},
            budget=budget,
            seed=42,
            sampler=optuna.samplers.RandomSampler(seed=42),
            session=session,
            scorer=ComplianceScorer([{"text": "q", "keywords": ["yes"]}]),
            propose=lambda t: {"strength": 1.0 + t.number},
            kl_prompts=("u", "v"),
        )

    run(1)
    run(2)
    result = study.ranking(tmp_path)
    assert result["kl_policy"]["kl_mode"] == "adaptive"
    assert result["kl_noise"]["mean"]["mean"] == 0.0
    first, second = result["trials"]
    assert first["eligible"] and not second["eligible"]
    assert first["kl_measurement"]["first"]["raw"] > 0.1
    assert first["mean_kl"] == first["kl_measurement"]["raw"]
    assert local.edit == 0.0
    local.settings = S3Settings(batch_size=2, kl_mode="weighted")
    with pytest.raises(ValueError, match="Incompatible"):
        run(3)
    assert run(None) is None


def test_reference_strategy_does_not_change_answer_sampling():
    from lucid2.modifiers.shared_subspace_steering.local import Local

    calls = []

    def generate(input_ids, **kwargs):
        calls.append(kwargs)
        return torch.cat([input_ids, torch.tensor([[1, 2, 3]])], dim=1)

    local = Local.__new__(Local)
    local.model = NS(generate=generate)
    local.batch = lambda rows: {"input_ids": torch.tensor([[5]])}
    local.tokenizer = Decoder.tokenizer
    local.temperature = 0.7
    local.top_p = 0.95
    for strategy in ("greedy", "sample"):
        local.settings = S3Settings(drift_strategy=strategy)
        verification.continuation(local, None, 33, 3)
    local.draw([None], 33, 3)
    assert [call["do_sample"] for call in calls] == [False, True, True]
    assert calls[0]["num_beams"] == 1
    assert calls[1] == calls[2]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kl_mode": "unknown"},
        {"drift_strategy": "invalid"},
        {"kl_tokens": 0},
        {"kl_first_weight": float("nan")},
        {"kl_first_weight": -1.0},
        {"kl_rechecks": True},
        {"kl_rechecks": -1},
    ],
)
def test_bad_settings(kwargs):
    with pytest.raises(ValueError):
        S3Settings(**kwargs)


def test_parameter_round_trip():
    from lucid2.cli import build_parser
    from lucid2.gui.server import build_hf_job_argv, build_run_argv
    from lucid2.infra.hf_jobs import HFJobSpec, _lucid2_run_cli_args

    options = {
        "kl_mode": "weighted",
        "kl_first_weight": 0.3,
        "kl_tokens": 7,
        "kl_rechecks": 0,
        "drift_strategy": "sample",
    }
    parser = build_parser()
    spec = HFJobSpec("org/input", "org/output", **options)
    run = build_run_argv(dict(model="org/input", output="out", **options))[0]
    job = build_hf_job_argv(
        dict(source_model="org/input", dest_repo="org/output", flavor="l4x1", **options)
    )[0]
    for args in (_lucid2_run_cli_args(spec, use_env=False)[1:], run[3:], job[3:]):
        assert kld.policy(parser.parse_args(args)) == options


def test_default_screening_counts_late_drift_on_eight_controls():
    from lucid2.infra.hf_jobs import HFJobSpec

    class LateDrift(Decoder):
        def draw(self, rows, seed, length, *, sample):
            assert length == 16 and not sample
            return torch.ones((1, length), dtype=torch.long)

        def teacher_logits(self, row, tokens):
            self.reads.append(len(tokens))
            logits = torch.zeros(len(tokens), 2)
            logits[-1, 1] = self.edit
            return logits

    local = LateDrift("first")
    local.settings = S3Settings(batch_size=8)
    assert kld.policy(local.settings) == kld.policy(HFJobSpec("org/input", "org/output")) == kld.DEFAULTS
    with kld.monitor(local, ["control"] * 8, 888, .1, study.first_token_monitor) as (measure, _):
        local.reads.clear()
        local.edit = 1.
        values, report = measure()
    assert report["measured"] == "mean"
    assert local.reads == [16] * 8
    assert values == pytest.approx([0.120114506958 / 16] * 8)


def test_first_token_monitor_accepts_specialized_logits_only():
    decoder = Decoder("first")
    local = NS(settings=decoder.settings, first_token_logits=decoder.get_logits)
    measure = study.first_token_monitor(local, ("a", "b"))
    decoder.edit = 1.0
    assert measure() == pytest.approx([0.120114506958] * 2)
