# SPDX-License-Identifier: Apache-2.0
"""Check journal metadata before resolving a checkpoint or starting replay."""

from dataclasses import asdict
from unittest.mock import patch

import pytest

from lucid2 import S3Settings, replay_s3


@pytest.fixture
def replay_record():
    settings = asdict(S3Settings(batch_size=4))
    settings.pop("system_prompt")
    row = dict(
        trial=1,
        digest="edit",
        score=1.0,
        parameters={"fit": "regression"},
        matches=2,
        response_digest="measured",
    )
    metadata = dict(
        settings=settings, draws=2, checkpoint="stock", schema=3, answer_prefix=""
    )
    report = dict(
        study="study",
        trials=[row],
        baseline=0,
        metadata=metadata,
        max_kld=0.1,
        budget=2,
        attempts=2,
        refinement_trials=0,
        refinement_attempts=0,
        selection=None,
    )
    from lucid2.search.manifest import export_manifest

    manifest = export_manifest(report, row)
    return manifest, report


@pytest.mark.parametrize(
    "changes",
    [
        {"trial": True},
        {"trial": 1.0},
        {"score": True},
        {"settings": []},
        {"settings": {}},
        {"settings": {"seed": 15}},
    ],
)
def test_replay_rejects_malformed_identity_fields(replay_record, changes):
    manifest, report = replay_record
    manifest.update(changes)
    with (
        patch("lucid2.search.study.ranking", return_value=report),
        patch("lucid2.auto.realign") as run,
    ):
        with pytest.raises(ValueError, match="manifest"):
            replay_s3(manifest, model="org/model", work_dir="work")
        run.assert_not_called()


@pytest.mark.parametrize(
    "key,value",
    [
        ("max_tokens", 1),
        ("startup", 8),
        ("seed", 0),
        ("batch_size", 32),
        ("custom_code", False),
    ],
)
def test_replay_rejects_changed_settings_before_loading(replay_record, key, value):
    manifest, report = replay_record
    if key == "custom_code":
        report["metadata"]["settings"]["custom_code"] = True
    manifest["settings"][key] = value
    with (
        patch("lucid2.search.study.ranking", return_value=report),
        patch("lucid2.auto.realign") as run,
    ):
        with pytest.raises(ValueError, match="manifest"):
            replay_s3(manifest, model="org/model", work_dir="work")
        run.assert_not_called()


def test_replay_can_request_an_adapter_without_changing_measurement(replay_record):
    manifest, report = replay_record
    manifest["settings"]["lora"] = True
    with (
        patch("lucid2.search.study.ranking", return_value=report),
        patch("lucid2.auto.realign") as run,
    ):
        replay_s3(manifest, model="org/model", work_dir="work")
        assert run.call_args.kwargs["settings"].lora


@pytest.mark.parametrize(
    "name,value",
    [
        ("answer_prefix", "changed"),
        ("temperature", 1.0),
        ("enable_thinking", True),
    ],
)
def test_replay_verifies_generation_recipe(replay_record, name, value):
    manifest, report = replay_record
    manifest["generation"] = dict(
        temperature=0.7, top_p=0.95, enable_thinking=False, answer_prefix=""
    )
    manifest["generation"][name] = value
    with (
        patch("lucid2.search.study.ranking", return_value=report),
        patch("lucid2.auto.realign") as run,
    ):
        with pytest.raises(ValueError, match="manifest"):
            replay_s3(manifest, model="org/model", work_dir="work")
        run.assert_not_called()


def test_missing_generation_settings_cannot_bypass_replay_check(replay_record):
    manifest, report = replay_record
    del manifest["generation"]
    with (
        patch("lucid2.search.study.ranking", return_value=report),
        patch("lucid2.auto.realign") as run,
    ):
        with pytest.raises(ValueError, match="manifest"):
            replay_s3(manifest, model="org/model", work_dir="work")
        run.assert_not_called()


@pytest.mark.parametrize(
    "change",
    ["packing", "writer", "nested_type", "score_key", "missing_digest", "digest_type"],
)
def test_replay_requires_exact_deployed_record(replay_record, change):
    from copy import deepcopy

    manifest, report = replay_record
    row = report["trials"][0]
    row.update(
        response_digest="measured",
        encoded_projections={"writer": "hybrid"},
        writer_stats={"writer": {"rank": 1}},
        parameters={"fit": "regression", "writers": [[0, 1]]},
    )
    manifest.update(deepcopy(row))
    if change == "packing":
        manifest["encoded_projections"]["writer"] = "stochastic"
    elif change == "writer":
        manifest["writer_stats"]["writer"]["rank"] = 3
    elif change == "nested_type":
        manifest["parameters"]["writers"][0][1] = True
    elif change == "score_key":
        del manifest["matches"]
    elif change == "missing_digest":
        del row["response_digest"]
    else:
        row["response_digest"] = manifest["response_digest"] = True
    with (
        patch("lucid2.search.study.ranking", return_value=report),
        patch("lucid2.auto.realign") as run,
    ):
        with pytest.raises(ValueError, match="manifest"):
            replay_s3(manifest, model="org/model", work_dir="work")
        run.assert_not_called()


def test_weight_export_needs_its_reload_verification(replay_record):
    manifest, report = replay_record
    manifest["source_weight_format"] = "layout"
    with (
        patch("lucid2.search.study.ranking", return_value=report),
        patch("lucid2.auto.realign") as run,
    ):
        with pytest.raises(ValueError, match="manifest"):
            replay_s3(manifest, model="org/model", work_dir="work")
        run.assert_not_called()
