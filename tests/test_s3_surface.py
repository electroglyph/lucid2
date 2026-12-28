# SPDX-License-Identifier: Apache-2.0
"""The public entry points all operate on S³ studies."""

import json

import pytest

import lucid2
from lucid2.cli import build_parser, main
from lucid2.gui import server


def test_only_current_editing_and_scoring_entry_points_are_advertised():
    public = {"realign", "ranking", "S3Settings", "run_search", "apply_compact_edit"}
    assert public <= set(lucid2.__all__)
    assert not {"EditSpec", "RealignmentPipeline", "MarkerJudge"} & set(lucid2.__all__)
    assert all(hasattr(lucid2, name) for name in lucid2.__all__)
    help_text = build_parser().format_help()
    assert "restore-study" in help_text
    assert "make-edit" not in help_text
    assert "audit-judge" not in help_text
    assert "evaluate" not in help_text


def test_replay_requires_a_study_manifest_before_loading_anything(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"parameters": {}}))
    with pytest.raises(ValueError, match="S³.*s3.json"):
        main(["reproduce", str(path)])


def test_gui_identifies_work_directories_by_the_journal(tmp_path):
    current = tmp_path / "current"
    current.mkdir()
    (current / "s3.journal").write_text("record")
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "s3.journal").touch()
    old = tmp_path / "old"
    (old / "search").mkdir(parents=True)
    (old / "search" / "trials.jsonl").touch()
    entries = server.list_local_entries(str(tmp_path))
    assert {row["name"] for row in entries["dirs"] if row["is_work_dir"]} == {"current"}


@pytest.mark.parametrize(
    "line, stage",
    [
        ("[lucid2] Calibrating model and scanning writers", 1),
        ('[s3] {"trial":3,"total":10,"score":0.5,"matches":2,"fit":"ridge"}', 2),
        ("[lucid2] Replaying selected edit and exporting model", 4),
        ("[lucid2] Reloading staged export and checking screening generations", 3),
    ],
)
def test_gui_tracks_current_study_progress(line, stage):
    phase = server.detect_phase_from_line(line, "Starting")
    assert server.phase_to_stage(phase, "running") == stage


def test_jobs_never_recommend_a_removed_option():
    from lucid2.infra import format_hf_flavors_table

    table = format_hf_flavors_table()
    assert "--load-in-4bit" not in table
    assert "per GPU" in table


@pytest.mark.parametrize("key", ["early_stop_patience", "diagnostics_interval"])
@pytest.mark.parametrize("value", [True, 2.25])
@pytest.mark.parametrize("remote", [False, True])
def test_gui_rejects_fractional_or_boolean_counts(key, value, remote):
    payload = dict(model="org/model", source_model="org/model", dest_repo="org/out")
    payload[key] = value
    with pytest.raises(ValueError, match=key):
        (server.build_hf_job_argv if remote else server.build_run_argv)(payload)


def test_unsupported_input_and_sampler_fail_before_model_loading(tmp_path):
    with pytest.raises(ValueError, match="supported GGUF file"):
        lucid2.realign(tmp_path / "missing.gguf")
    with pytest.raises(TypeError, match="sampler"):
        lucid2.realign(tmp_path, sampler="tpe")


@pytest.mark.parametrize(
    "options",
    [
        {"batch_size": -2},
        {"batch_size": True},
        {"n_trials": 1.5},
        {"n_trials": 0},
        {"n_startup_trials": -1},
        {"budget": "unknown"},
        {"ram_limit_gib": float("nan")},
        {"early_stop_patience": 0},
        {"min_improvement": 0.1},
        {"final_passes": 9, "max_final_passes": 2},
        {"finalist_count": -1},
        {"upload_diagnostics": True, "diagnostics_interval": -1},
        {"archive": False, "archive_repo": "org/archive"},
    ],
)
def test_jobs_reject_unrunnable_options_before_dispatch(options):
    with pytest.raises(ValueError):
        lucid2.HFJobSpec("org/stock", "org/result", **options)


def test_jobs_reject_source_as_destination():
    with pytest.raises(ValueError, match="destination"):
        lucid2.HFJobSpec("org/model", "ORG/Model")
