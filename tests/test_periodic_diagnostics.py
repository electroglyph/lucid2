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
    calls = api.upload_file.call_args_list
    assert [json.loads(c.kwargs["path_or_fileobj"])["completed"] for c in calls] == [
        10,
        12,
        20,
        21,
    ]
    for call in calls:
        assert call.kwargs["path_in_repo"] == "diagnostics/progress.json"
        data = call.kwargs["path_or_fileobj"]
        assert (
            b"private input" not in data
            and b"secret" not in data
            and b"hit_indices" not in data
        )
        assert len(json.loads(data)["trials"]) == json.loads(data)["completed"]
    api.upload_folder.assert_not_called()


def test_retry_and_privacy(tmp_path, capsys):
    api = Mock()
    api.model_info.return_value.private = True
    api.upload_file.side_effect = [OSError("secret"), None]
    with patch("huggingface_hub.HfApi", return_value=api):
        search(tmp_path, 4, PeriodicDiagnostics("org/model", interval=2, private=True))
        assert api.upload_file.call_count == 2
        api.model_info.return_value.private = False
        search(tmp_path, 6, PeriodicDiagnostics("org/model", interval=2, private=True))
        assert api.upload_file.call_count == 2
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
    api.upload_file.assert_not_called()
