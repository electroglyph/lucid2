# SPDX-License-Identifier: Apache-2.0
import json
from dataclasses import asdict, replace
from unittest.mock import patch

import pytest

import lucid2
from lucid2.search.completed import publication_key


@pytest.fixture
def completed(tmp_path):
    optuna = pytest.importorskip("optuna")
    from optuna.storages.journal import JournalFileBackend

    storage = optuna.storages.JournalStorage(
        JournalFileBackend(str(tmp_path / "s3.journal"))
    )
    study = optuna.create_study(
        study_name="s3", storage=storage, directions=["maximize", "minimize"]
    )
    measured = {
        "mean_kl": 0.02715,
        "parameters": {"fit": "regression", "strength": 0.5},
        "response_digest": "resp",
        "matches": 8,
        "hit_indices": list(range(8)),
    }
    for i in range(500):
        study.add_trial(
            optuna.trial.create_trial(
                values=[1.0, 0.02715], user_attrs={**measured, "digest": str(i)}
            )
        )
    selection = {
        "winner": 419,
        "config": {"count": 20, "passes": 10, "maximum": 40},
        "screened": 500,
        "finalists": [{"trial": 419, "digest": "419"}],
    }
    settings = lucid2.S3Settings(seed=777, batch_size=80, lora=True)
    recorded = asdict(settings)
    recorded.pop("system_prompt")
    metadata = {
        "base_model": "org/source",
        "checkpoint": "stock",
        "draws": 8,
        "settings": recorded,
        "answer_prefix": "",
    }
    for key, value in {
        "selection_v1/500": selection,
        "identity": "study",
        "metadata": metadata,
        "budget": 500,
        "max_kld": 0.1,
        "validation_v1/500": {"done": True},
        "holdout_v1/419": {"trial": 419},
    }.items():
        study.set_user_attr(key, value)
    export = tmp_path / "exports" / "saved"
    export.mkdir(parents=True)
    row = dict(
        **metadata,
        study="study",
        publication_key=publication_key("org/source", None, settings, {}),
        selection=selection,
        trial=419,
        digest="419",
        max_kld=0.1,
        generation=dict(
            temperature=0.7, top_p=0.95, enable_thinking=False, answer_prefix=""
        ),
        source_weight_format="layout",
        **measured,
        score=1.0,
        eligible=True,
        final=selection["finalists"][0],
        balance=1 - 0.5 / 2**0.5,
        verification={"rows": 8, "seed": 777, "response_digest": "resp"},
        validation={"done": True},
        holdout={"trial": 419},
        lora_unavailable="unsupported",
    )
    (export / "s3.json").write_text(json.dumps(row))
    (export / "audit.json").write_text("{}")
    options = {
        "work_dir": tmp_path,
        "n_trials": 500,
        "settings": settings,
        "max_kld": 0.1,
        "push_to_hub": "org/out",
        "hub_private": True,
        "upload_diagnostics": True,
        "upload_lora": True,
        "resume_only": True,
    }
    return export, options, row


def test_completed_publication_skips_snapshot_and_search(completed):
    export, options, _ = completed
    with (
        patch(
            "lucid2.auto.resolve_hf_model_snapshot",
            side_effect=AssertionError("download"),
        ),
        patch("lucid2.auto.run_search", side_effect=AssertionError("search")),
        patch("lucid2.auto.push_model_to_hub", return_value="url") as upload,
    ):
        result = lucid2.realign("org/source", **options)
    assert result.selected_trial == 419 and result.output == export
    assert result.pushed_repo_url == "url"
    upload.assert_called_once_with(
        export,
        "org/out",
        token=None,
        private=True,
        base_model="org/source",
        upload_diagnostics=True,
        upload_lora=False,
    )


def test_resume_only_never_starts_over(tmp_path):
    with (
        patch(
            "lucid2.auto.resolve_hf_model_snapshot",
            side_effect=AssertionError("download"),
        ),
        pytest.raises(FileNotFoundError, match="journal"),
    ):
        lucid2.realign("org/source", work_dir=tmp_path, resume_only=True)


@pytest.mark.parametrize(
    "change",
    [
        "digest",
        "selection",
        "verification",
        "study",
        "source_weight_format",
        "budget",
        "seed",
        "finalists",
        "expanded",
        "legacy_native_adapter",
        "score",
        "mean_kl",
        "parameters",
        "final",
        "hit_indices",
        "inconsistent_digest",
        "inconsistent_draws",
        "generation",
        "malformed_settings",
        "refinement_budget",
        "refinement_attempts",
    ],
)
def test_stale_export_uses_normal_journal_resume(completed, change):
    export, options, row = completed
    if change == "legacy_native_adapter":
        (export / "consolidated.safetensors.index.json").touch()
    elif change in ("refinement_budget", "refinement_attempts"):
        row.update(
            refinement_trials=10 if change == "refinement_budget" else 100,
            refinement_attempts=int(change == "refinement_attempts"),
        )
        (export / "s3.json").write_text(json.dumps(row))
    elif change == "inconsistent_digest":
        row["response_digest"] = row["verification"]["response_digest"] = "wrong"
        (export / "s3.json").write_text(json.dumps(row))
    elif change == "inconsistent_draws":
        row["draws"] = row["verification"]["rows"] = 16
        (export / "s3.json").write_text(json.dumps(row))
    elif change == "malformed_settings":
        row["settings"] = None
        (export / "s3.json").write_text(json.dumps(row))
    elif change == "budget":
        options["n_trials"] += 1
    elif change == "seed":
        options["settings"] = lucid2.S3Settings(seed=1)
    elif change == "expanded":
        options["finalist_count"] = 50
    elif change == "finalists":
        options["final_passes"] = 30
    else:
        row.pop(change)
        (export / "s3.json").write_text(json.dumps(row))
    with (
        patch("lucid2.auto.resolve_hf_model_snapshot", return_value=export.parent),
        patch(
            "lucid2.auto.run_search",
            return_value=lucid2.RealignResult(export.parent, None, None),
        ) as search,
        patch("lucid2.auto.push_model_to_hub") as upload,
    ):
        lucid2.realign("org/source", **options)
        search.assert_called_once()
        upload.assert_not_called()


def test_identical_publication_retries_automatically(completed):
    export, options, row = completed
    options.pop("resume_only")
    options.update(good="org/reference", bad="org/target")
    with (
        patch(
            "lucid2.auto.resolve_hf_model_snapshot", return_value=export.parent
        ) as resolve,
        patch("lucid2.auto.run_search") as search,
        patch("lucid2.auto.push_model_to_hub", return_value="url") as upload,
    ):
        # Different inputs require validation against the journal before reuse.
        search.return_value = lucid2.RealignResult(export.parent, 419, row, export)
        lucid2.realign("org/source", **options)
        key = search.call_args.kwargs["_publication_key"]
        assert key
        row["publication_key"] = key
        (export / "s3.json").write_text(json.dumps(row))
        search.reset_mock()
        resolve.reset_mock()
        upload.reset_mock()
        assert lucid2.realign("org/source", **options).output == export
        resolve.assert_not_called()
        search.assert_not_called()
        upload.assert_called_once()
        options["good"] = "org/changed"
        lucid2.realign("org/source", **options)
        search.assert_called_once()


def test_recovered_upload_still_checks_weight_format(completed):
    export, options, _ = completed
    from lucid2.edit.safetensors_io import write_safetensors_file

    write_safetensors_file(export / "model.safetensors", {"w": ("F32", [1], bytes(4))})
    (export / "config.json").write_text("{}")
    with (
        patch(
            "lucid2.auto.resolve_hf_model_snapshot",
            side_effect=AssertionError("download"),
        ),
        patch("huggingface_hub.HfApi") as api,
        pytest.raises(ValueError, match="Staged weight format differs"),
    ):
        lucid2.realign("org/source", **options)
    api.return_value.create_repo.assert_not_called()


@pytest.mark.parametrize(
    "override", [{}, {"good": "org/changed"}, {"kl_prompts": object()}]
)
def test_resume_only_never_publishes_an_unbound_export(completed, override):
    export, options, row = completed
    row.pop("publication_key", None)
    (export / "s3.json").write_text(json.dumps(row))
    with (
        patch("lucid2.auto.resolve_hf_model_snapshot", return_value=export.parent),
        patch(
            "lucid2.auto.run_search",
            return_value=lucid2.RealignResult(export.parent, None, None),
        ) as search,
        patch("lucid2.auto.push_model_to_hub") as upload,
    ):
        lucid2.realign("org/source", **options, **override)
        upload.assert_not_called()
        search.assert_called_once()


@pytest.mark.parametrize(
    "override",
    [
        {"n_trials": 500.0},
        {"final_passes": 10.0},
        {"early_stop_patience": True},
        {"min_improvement": 0.1},
        {"diagnostics_interval": -1},
    ],
)
def test_cached_upload_checks_budget_before_publishing(completed, override):
    _, options, _ = completed
    options.update(override)
    with (
        patch(
            "lucid2.auto.resolve_hf_model_snapshot",
            side_effect=AssertionError("download"),
        ),
        patch("lucid2.auto.push_model_to_hub") as upload,
    ):
        with pytest.raises(ValueError):
            lucid2.realign("org/source", **options)
        upload.assert_not_called()


@pytest.mark.parametrize("change", ["batch", "startup", "generation", "trial"])
def test_retry_requires_resolved_settings_and_journal_trial_type(completed, change):
    export, options, row = completed

    if change == "batch":
        options["settings"] = replace(options["settings"], batch_size=None)
        row["settings"]["batch_size"] = 5
    elif change == "startup":
        row["settings"]["startup"] = 30
    elif change == "trial":
        row["trial"] = float(row["trial"])
    else:
        row["generation"] = {"answer_prefix": "different"}
    row["publication_key"] = publication_key(
        "org/source", None, options["settings"], {}
    )
    (export / "s3.json").write_text(json.dumps(row))
    with (
        patch("lucid2.auto.resolve_hf_model_snapshot", return_value=export.parent),
        patch(
            "lucid2.auto.run_search",
            return_value=lucid2.RealignResult(export.parent, None, None),
        ) as search,
        patch("lucid2.auto.push_model_to_hub") as upload,
    ):
        lucid2.realign("org/source", **options)
        upload.assert_not_called()
        search.assert_called_once()


def test_empty_journal_has_no_completed_upload(tmp_path):
    from lucid2.search.completed import completed_export

    (tmp_path / "s3.journal").touch()
    assert completed_export(
        tmp_path, None, "org/source", 1, 0.1, lucid2.S3Settings(), {}, "key",
        diagnostics=False, archive=False,
    ) is None
