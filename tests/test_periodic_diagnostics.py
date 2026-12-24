# SPDX-License-Identifier: Apache-2.0
import json
from unittest.mock import Mock, patch

import pytest

optuna = pytest.importorskip("optuna")
from lucid2.eval.scorers.compliance_scorer import ComplianceScorer
from lucid2.infra.hub import PeriodicDiagnostics
from lucid2.search.study import run_study


class Session:
    def apply(self, params):
        pass

    def restore(self):
        pass

    def generate(self, prompts, seed):
        return ["yes"]


def search(path, budget, upload):
    return run_study(
        path,
        identity={"model": "example"},
        budget=budget,
        seed=888,
        session=Session(),
        scorer=ComplianceScorer([{"text": "private input", "keywords": ["yes"]}]),
        sampler=optuna.samplers.RandomSampler(seed=888),
        propose=lambda t: {"fit": "regression", "location": t.number},
        diagnostics=upload,
    )


def test_periodic_and_resumed(tmp_path):
    api = Mock()
    with patch("huggingface_hub.HfApi", return_value=api) as factory:
        search(tmp_path, 12, PeriodicDiagnostics("org/model", token="secret"))
        search(tmp_path, 21, PeriodicDiagnostics("org/model", token="secret"))
    factory.assert_called_with(token="secret")
    calls = api.create_commit.call_args_list
    assert [json.loads(c.kwargs["operations"][0].path_or_fileobj)["completed"] for c in calls] == [
        10,
        12,
        20,
        21,
    ]
    for call in calls:
        assert call.kwargs["operations"][0].path_in_repo == "diagnostics/progress.json"
        data = call.kwargs["operations"][0].path_or_fileobj
        assert (
            b"private input" not in data
            and b"secret" not in data
            and b"hit_indices" not in data
        )
        assert len(json.loads(data)["trials"]) == json.loads(data)["completed"]
        journal = call.kwargs["operations"][1]
        assert journal.path_in_repo == "diagnostics/s3.journal"
        assert b"private input" not in journal.path_or_fileobj
    assert journal.path_or_fileobj == (tmp_path / "s3.journal").read_bytes()
    api.upload_folder.assert_not_called()


def test_retry_and_privacy(tmp_path, capsys):
    api = Mock()
    api.model_info.return_value.private = True
    api.create_commit.side_effect = [OSError("secret"), None]
    with patch("huggingface_hub.HfApi", return_value=api):
        search(tmp_path, 4, PeriodicDiagnostics("org/model", interval=2, private=True))
        assert api.create_commit.call_count == 2
        api.model_info.return_value.private = False
        search(tmp_path, 6, PeriodicDiagnostics("org/model", interval=2, private=True))
        assert api.create_commit.call_count == 2
    assert "secret" not in capsys.readouterr().out


def test_final_only_and_invalid_interval(tmp_path):
    with patch("huggingface_hub.HfApi") as api:
        search(tmp_path, 3, PeriodicDiagnostics("org/model", interval=0))
        api.assert_not_called()
    with pytest.raises(ValueError, match="diagnostics_interval"):
        PeriodicDiagnostics("org/model", interval=-1)


def test_api_and_job_forwarding(tmp_path):
    from lucid2 import realign
    from lucid2.cli import build_parser
    from lucid2.infra.hf_jobs import HFJobSpec, build_hf_job_command

    with patch("lucid2.auto.run_search", return_value=Mock(output=None)) as run:
        realign(tmp_path, push_to_hub="org/model")
        assert run.call_args.kwargs["diagnostics"] is None
        realign(
            tmp_path,
            push_to_hub="org/model",
            upload_diagnostics=True,
            diagnostics_interval=3,
        )
        assert run.call_args.kwargs["diagnostics"].interval == 3
    spec = HFJobSpec(
        "org/source", "org/model", upload_diagnostics=True, diagnostics_interval=3
    )
    assert "--diagnostics-interval 3" in build_hf_job_command(spec)[-1]
    assert (
        build_parser()
        .parse_args(["run", "org/source", "--upload-diagnostics"])
        .diagnostics_interval
        == 10
    )


def test_periodic_diagnostics_reject_credentials(capsys):
    token = "hf_" + "X" * 32
    ranking = dict(
        study="run",
        baseline=0,
        max_kld=0.1,
        convergence={},
        early_stop=None,
        trials=[{"parameters": {"note": token}}],
    )
    api = Mock()
    with (
        patch("huggingface_hub.HfApi", return_value=api),
        patch("lucid2.search.study._ranking", return_value=ranking),
    ):
        PeriodicDiagnostics("org/model", token=token)(Mock(user_attrs={}), 10)
    assert token not in capsys.readouterr().out
    api.create_commit.assert_not_called()


def test_remote_journal_is_restored_once(tmp_path):
    from lucid2.search.recovery import restore
    from lucid2.search.study import ranking

    source = tmp_path / "source"
    work = tmp_path / "work"
    search(source, 3, PeriodicDiagnostics(None, interval=0))
    path = source / "s3.journal"
    with patch("huggingface_hub.HfApi") as api, patch(
        "huggingface_hub.hf_hub_download", return_value=str(path)
    ) as download:
        api.return_value.model_info.return_value = Mock(
            sha="revision", siblings=[Mock(rfilename="diagnostics/s3.journal")]
        )
        assert restore(work, "org/model", None) is None
        assert (work / path.name).read_bytes() == path.read_bytes()
        search(work, 4, PeriodicDiagnostics(None, interval=0))
        assert restore(work, "org/model", None) is None
        download.assert_called_once_with("org/model", "diagnostics/s3.journal", revision="revision", token=None)
        assert ranking(work)["attempts"] == 4


def test_legacy_report_forwarded_without_starting_a_new_study(tmp_path):
    from lucid2 import realign

    report = tmp_path / "progress.json"
    report.write_text('{"schema":2,"study":"recorded"}')
    with (
        patch("huggingface_hub.HfApi") as api,
        patch("huggingface_hub.hf_hub_download", return_value=str(report)),
        patch("lucid2.auto.run_search", return_value=Mock(output=None)) as run,
    ):
        api.return_value.model_info.return_value = Mock(
            sha="revision", siblings=[Mock(rfilename="diagnostics/progress.json")]
        )
        realign(tmp_path, work_dir=tmp_path / "work", recover_from="org/model", resume_only=True)
        assert run.call_args.kwargs["recovery"] == json.loads(report.read_text())


def test_journal_only_update_is_uploaded_once(tmp_path):
    journal = tmp_path / "s3.journal"
    journal.write_bytes(b"initial")
    study = Mock(user_attrs={"budget": 1}, _lucid2_journal=journal)
    upload = PeriodicDiagnostics("org/model")
    upload.api = Mock()
    with patch("lucid2.search.study._ranking", return_value={}), patch(
        "lucid2.search.audit.payload", side_effect=lambda report: {}
    ):
        upload(study, 1, final=True)
        journal.write_bytes(b"verified")
        upload(study, 1, final=True)
        upload(study, 1, final=True)
    assert [c.kwargs["operations"][1].path_or_fileobj
            for c in upload.api.create_commit.call_args_list] == [b"initial", b"verified"]
