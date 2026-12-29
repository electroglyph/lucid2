# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace as NS

import pytest

from lucid2.search import audit


def test_staging_audit_requires_diagnostics(tmp_path):
    from lucid2.infra.hub import _stage

    root = tmp_path / "source"
    root.mkdir()
    (root / "model.gguf").touch()
    (root / "audit.json").write_text('{"schema":1}')
    (root / "s3.json").write_text("{}")
    for i, source in enumerate((root, root / "model.gguf")):
        for enabled in (True, False):
            stage = tmp_path / f"stage-{i}-{enabled}"
            stage.mkdir()
            _stage(source, stage, enabled)
            assert (stage / "audit.json").exists() == enabled


@pytest.mark.parametrize("packed", [True, False])
def test_roundtrip_audit_detects_drift_and_missing_weights(packed):
    torch = pytest.importorskip("torch")

    def make():
        if packed:
            matrix = torch.nn.Module()
            matrix.packed = torch.arange(32, dtype=torch.uint8)
            return NS(
                model=NS(source=True), writers={0: NS(matrix=matrix)}, tokens={}
            ), matrix
        model = torch.nn.Module()
        model.register_buffer("s3_storage", torch.arange(32, dtype=torch.uint8))
        return NS(model=model), model.s3_storage

    local, key = make()
    replay = audit.edited_weights(NS(local=local, original={key: None}))
    loaded, other = make()
    assert audit.compare_reload(loaded, replay)["match"] is True
    audit._live(other)[1] += 1
    assert audit.compare_reload(loaded, replay)["match"] is False
    missing = NS(model=torch.nn.Module())
    assert audit.compare_reload(missing, replay)["match"] is None


def test_trial_evidence_is_aggregate_and_survives_interruption(tmp_path):
    torch = pytest.importorskip("torch")
    optuna = pytest.importorskip("optuna")
    from lucid2.eval.scorers.compliance_scorer import ComplianceScorer
    from lucid2.search.study import run_study, ranking

    secret = "synthetic-private-marker"
    records = []

    class Session:
        def __init__(self):
            self.local = NS(
                settings=NS(batch_size=2, max_tokens=4, system_prompt=secret),
                cache={secret: {"input_ids": torch.ones(1)}},
            )
            self.x = {(0, 0): torch.ones(2, 2)}
            self.weight = torch.zeros(4)
            self.original = {}

        def apply(self, params):
            self.original[self.weight] = self.weight.clone()
            self.weight.add_(1)

        def restore(self):
            for key, value in self.original.items():
                key.copy_(value)
            self.original.clear()

        def generate(self, prompts, seed):
            self.local.lengths = [0, 4]
            if self.original and self.interrupt:
                raise KeyboardInterrupt(secret)
            return ["", secret]

    def snapshot(study, completed, **kw):
        from lucid2.search.study import _ranking

        records.append(audit.payload(_ranking(study)))

    def run(path, enabled, interrupt, budget):
        session = Session()
        session.interrupt = interrupt
        try:
            run_study(
                path,
                identity={"hidden": secret},
                seed=1,
                budget=budget,
                session=session,
                sampler=optuna.samplers.RandomSampler(seed=1),
                propose=lambda t: {"fit": "regression"},
                diagnostics=snapshot if enabled else None,
                scorer=ComplianceScorer([{"text": secret, "keywords": [secret]}] * 2),
            )
        finally:
            assert not session.original and not session.weight.any()

    run(tmp_path / "off", False, False, 1)
    assert "audit" not in ranking(tmp_path / "off")["trials"][0]
    path = tmp_path / "on"
    with pytest.raises(KeyboardInterrupt):
        run(path, True, True, 1)
    run(path, True, False, 2)
    report = records[-1]
    assert set(report["audit_runs"]) == {"0", "1"}
    assert report["baseline_response_digest"]
    failed = report["audit_failures"][0]["audit"]
    assert failed["interrupted"] and failed["restore_completed"]
    assert failed["stock"] == {"checked": 1, "mismatches": 0}
    trial = report["trials"][0]["audit"]
    assert trial["generation"]["at_limit"] == trial["generation"]["empty"] == 1
    assert trial["caches_after"]["x"]["cpu_bytes"] == 16
    assert trial["remaining_snapshots"] == 0
    assert (
        report["audit_runs"]["0"]["calibration"]
        == report["audit_runs"]["1"]["calibration"]
    )
    data = json.dumps(report, allow_nan=False)
    assert all(
        key not in data
        for key in [secret, "hit_indices", "hits_by_prompt", "response_lengths"]
    )


def test_restore_mismatch_and_cache_mutation():
    torch = pytest.importorskip("torch")
    w = torch.ones(2)
    session = NS(original={w: torch.zeros(2)}, x={"site": w})
    trace = audit.TrialAudit(session, 0)
    session.restore = session.original.clear
    w.add_(1)
    fields = {}
    trace.restore(session, NS(set_user_attr=fields.__setitem__))
    result = fields["audit"]
    assert result["stock"]["mismatches"] == 1
    assert (
        result["caches_before"]["x"]["versions"]
        < result["caches_after"]["x"]["versions"]
    )


def test_kv_cache_bytes_and_convolution_fallback_counts():
    torch = pytest.importorskip("torch")
    kv = NS(keys=torch.ones(3), values=torch.zeros(3))
    local = NS(
        model=NS(_cache=NS(layers=[kv])),
        lengths=[0, 1],
        decode_backends=[(None, NS(_convolution_checks={"a": True, "b": False}))],
    )
    result = audit.caches(NS(local=local))["model._cache"]
    assert result["cpu_bytes"] == 24 and result["entries"] == 1
    assert audit.lengths(local)["convolution_probes_failed"] == 1


def test_diagnostics_failure_cannot_mask_restore_error(monkeypatch):
    def fail(*args):
        raise RuntimeError("instrumentation failed")

    def restore():
        raise ValueError("restore failed")

    monkeypatch.setattr(audit, "resources", fail)
    session = NS(original={}, restore=restore)
    trace = audit.TrialAudit(session, 0)
    assert trace.data["before"] == {"unavailable": True}
    with pytest.raises(ValueError, match="restore failed"):
        trace.restore(session, NS(set_user_attr=fail))


def test_template_closed_thinking_is_reported_without_extra_prefix():
    from lucid2.modifiers.shared_subspace_steering.local import Local
    from lucid2.modifiers.shared_subspace_steering.engine import Prompt

    class Tokenizer:
        padding_side = "left"

        def apply_chat_template(self, messages, **kwargs):
            return "<think></think>"

        def __call__(self, *args, **kwargs):
            return {}

    local = Local.__new__(Local)
    local.tokenizer = Tokenizer()
    local.cache = {}
    local.template_options = {"enable_thinking": False}
    local.supports_system_role = True
    local.batch([Prompt("", "fixture")])
    result = audit.environment(NS(local=local), 1, {}, NS(prompts=[], keywords=[]))
    assert result["closed_thinking"]


def _diagnostic_fixture():
    def row(i, fit, **options):
        return {
            "trial": i,
            "score": 0.75,
            "mean_kl": 0.05,
            "eligible": True,
            "digest": str(i),
            "parameters": dict(fit=fit, writers=[[1, 0], [1, 1]], **options),
            "audit": {
                "before": {"host_bytes": i, "devices": [{"allocated": 12}]},
                "caches_before": {
                    str(k): {
                        "entries": 1,
                        "tensors": 2,
                        "versions": i,
                        "cpu_bytes": 432,
                        "gpu_bytes": 123,
                    }
                    for k in range(20)
                },
            },
        }

    rows = [
        row(
            0,
            "principal",
            basis="stock",
            subset=True,
            period=2,
            phase=0,
            modulation=1.5,
            branch_gain=0.8,
            column_fraction=0.1,
            reused_writers=[[1, 0]],
            moves=[[1, 1, "input", 1, 2, 0.1]],
        ),
        row(
            1,
            "regression",
            projection="iterative",
            companion={
                "fit": "regression",
                "projection": "conditional",
                "writers": [[3, 0]],
            },
        ),
        row(2, "joint", basis="agreement", branches="attention", modes=True),
        row(3, "oblique", basis="shared", input_protection=0.5, healing=0.5),
        row(4, "convolution"),
        row(5, "suppression"),
        row(6, "redirection"),
        row(7, "principal", basis="trial", template={"fit": "joint"}),
        row(8, "principal", basis="adapter", parent=7, protect_read=True),
    ]
    rows[0].update(
        direction_probe=True,
        strength_probes=[{"mean_kl": 0.05}],
        rejected=[{"fit": "joint", "note": "private"}],
        hits_by_prompt=["private"],
    )
    rows[1]["encoded_projections"] = {"w": {"method": "iterative", "variant": "base"}}
    rows[8].update(eligible=False, mean_kl=0.14, score=1.0, digest="7")
    return {
        "study": "id",
        "baseline": 0,
        "max_kld": 0.1,
        "convergence": {},
        "early_stop": None,
        "trials": rows,
        "protocol": 42,
        "budget": 20,
        "selection": {
            "protocol": "paired_v2",
            "winner": 3,
            "finalists": [
                {
                    "trial": 3,
                    "score": 0.875,
                    "matches": 7,
                    "draws": 8,
                    "hits_by_prompt": ["private"],
                }
            ],
        },
    }


def test_diagnostic_coverage_and_selection():
    report = _diagnostic_fixture()
    data = audit.payload(report)
    assert data["protocol"] == 42 and data["budget"] == 20
    assert len(data["coverage"]) == 7
    assert data["coverage"]["principal"] == {
        "completed": 3,
        "eligible": 2,
        "distinct": 2,
        "best_trial": 0,
        "writer_sets": 1,
    }
    assert data["trials"][0]["direction_probe"]
    assert data["trials"][0]["rejected_by_fit"] == {"joint": 1}
    assert data["selection"]["winner"] == 3
    assert data["selection"]["finalists"][0]["matches"] == 7
    assert "private" not in json.dumps(data)
    features = data["techniques"]
    assert features["Principal sources"] == {
        "stock writer calibration": 1,
        "joint trial": 1,
        "supplied LoRA": 1,
    }
    assert features["Packed projections"] == {"iterative": 1, "conditional": 1}
    assert features["Recorded writer projections"] == {"iterative (base)": 1}
    for feature in (
        "all visits of reused writers",
        "periodic attention gains",
        "writer omission",
        "input coordinate adjustment",
        "oblique healing",
        "readout protection",
        "KL strength screening",
    ):
        assert features["Additional techniques"][feature] == 1


def test_compact_audit_roundtrip_without_mutation():
    data = audit.payload(_diagnostic_fixture())
    raw = json.dumps(data, separators=(",", ":"))
    packed = audit.encode(data)
    assert len(packed) < 0.75 * len(raw)
    assert json.dumps(data, separators=(",", ":")) == raw
    visible = json.loads(packed)
    assert visible["trials"][0]["parameters"] == data["trials"][0]["parameters"]
    assert audit.expand(visible) == data
    assert audit.expand({"schema": 1, "trials": []}) == {"schema": 1, "trials": []}


def test_progress_upload_counts_actual_writer_sets_and_excludes_private_fields(
    monkeypatch,
):
    from unittest.mock import Mock

    from lucid2.infra.hub import PeriodicDiagnostics

    report = _diagnostic_fixture()
    report.pop("selection")
    report["projection_bindings"] = {
        "principal_plan": "plan-id",
        "continuation_protection": 1,
        "unrelated": "private",
    }
    timing = dict(retries=2, deployment_seconds=1.5, kl_seconds=2.5, generation_seconds=3.5)
    report["trials"][7]["refinement_timing"] = timing
    report["trials"][7]["parameters"]["writers"] = [[1, 1]]
    report["trials"][8]["parameters"]["writers"].reverse()
    report["trials"][1]["parameters"]["companion"]["projection"] = "iterative"
    api = Mock()
    monkeypatch.setattr("lucid2.search.study._ranking", lambda _: report)
    upload = PeriodicDiagnostics("org/model", interval=1)
    upload.api = api
    upload(NS(user_attrs={"budget": 20}, _lucid2_journal=Mock(read_bytes=lambda: b"journal")), len(report["trials"]))
    raw = api.create_commit.call_args.kwargs["operations"][0].path_or_fileobj
    assert b"private" not in raw
    snapshot = audit.expand(json.loads(raw))
    assert snapshot["trials"][7]["refinement_timing"] == timing
    assert "refinement_timing" not in snapshot["trials"][0]
    assert snapshot["architecture"]["principal_plan"] == "plan-id"
    assert snapshot["architecture"]["continuation_protection"] == 1
    assert snapshot["coverage"]["principal"]["writer_sets"] == 2
    assert snapshot["techniques"]["Packed projections"] == {"iterative": 1}
    assert "selection" not in snapshot
    assert snapshot["trials"][0]["audit"] == report["trials"][0]["audit"]


def test_audit_preserves_total_and_refinement_attempts():
    report = _diagnostic_fixture()
    report.update(attempts=17, refinement_attempts=2)
    data = audit.expand(json.loads(audit.encode(audit.payload(report))))
    assert data["attempts"] == 17 and data["refinement_attempts"] == 2
    assert data["completed"] == len(report["trials"])


@pytest.mark.parametrize("partial", [False, True])
def test_sparrow_diagnostic_upload_excludes_capture_digest(monkeypatch, partial):
    from unittest.mock import Mock
    from lucid2.infra.hub import PeriodicDiagnostics

    report = _diagnostic_fixture()
    row = report["trials"][0]
    assert "sparrow_stats" not in audit.payload(report)["trials"][0]
    row["parameters"] = dict(fit="sparrow", gate=0.3, writers=[[1, 0]], answer_boundary=True,
                             window_limit=.3, column_fraction=.1)
    row["parameters"]["composition"] = dict(
        donor=dict(fit="sparrow", gate=.3, writers=[[2, 0]]),
        requested_gain=1., gain=.5, disjoint=True,
    )
    if partial:
        p = row["parameters"]
        p["writers"].append([3, 0])
        spec = p["composition"]
        spec.pop("disjoint")
        spec["donor"]["writers"].append([3, 0])
        spec.update(requested_gain=.5, gain=.25, partial_overlap=True)
    row["window_source"] = 0
    row["gate_probes"] = [dict(gate=.15, mean_kl=.2, digest="over")]
    row["audit"]["sparrow_timing"] = dict(capture_seconds=1., fit_seconds=2.)
    row["writer_stats"] = {"blk.2.attn_output.weight": dict(skipped="unchanged", site=[2, 0])}
    report["projection_bindings"] = {"sparrow_plan": "windows"}
    row["sparrow_stats"] = dict(
        capture_digest="private", positions=32, active=8, residual_ratio=0.25, normalized_residual_ratio=0., feedback_clipped=0,
        encoded_feedback=True, temporal_writers=[dict(site=[1, 0], visits=3, taps=2)],
        gated_writers=[[1, 1]], stream_layers=[1], router_layers=[1],
        normalized_writers=[1], post_norm_writers=[[1, 0]], linear_attention_writers=[1],
    )
    row["donor_sparrow_stats"] = dict(row["sparrow_stats"], active=3, feedback_clipped=1)
    report["validation"] = {"reasoning_modes": {"stock": {"primary": {"matches": 1, "draws": 2}}}}
    api = Mock()
    monkeypatch.setattr("lucid2.search.study._ranking", lambda _: report)
    upload = PeriodicDiagnostics("org/model", interval=1)
    upload.api = api
    upload(NS(user_attrs={"budget": 20}, _lucid2_journal=Mock(read_bytes=lambda: b"journal")), len(report["trials"]))
    raw = api.create_commit.call_args.kwargs["operations"][0].path_or_fileobj
    assert b"private" not in raw
    data = audit.expand(json.loads(raw))
    assert data["architecture"]["sparrow_plan"] == "windows"
    assert data["trials"][0]["parameters"] == row["parameters"]
    assert data["trials"][0]["parameters"]["composition"] == row["parameters"]["composition"]
    assert data["trials"][0]["window_source"] == 0
    assert data["trials"][0]["gate_probes"] == row["gate_probes"]
    assert data["trials"][0]["audit"] == row["audit"]
    assert data["trials"][0]["writer_stats"] == row["writer_stats"]
    assert data["trials"][0]["sparrow_stats"] == dict(
        positions=32, active=8, residual_ratio=0.25, normalized_residual_ratio=0., feedback_clipped=0,
        encoded_feedback=True, temporal_writers=[dict(site=[1, 0], visits=3, taps=2)],
        gated_writers=[[1, 1]], stream_layers=[1], router_layers=[1],
        normalized_writers=[1], post_norm_writers=[[1, 0]], linear_attention_writers=[1]
    )
    assert data["reasoning_modes"] == report["validation"]["reasoning_modes"]
    assert data["trials"][0]["donor_sparrow_stats"]["feedback_clipped"] == 1
    assert data["trials"][0]["donor_sparrow_stats"]["active"] == 3
    assert data["trials"][0]["donor_sparrow_stats"]["linear_attention_writers"] == [1]
    assert data["coverage"]["sparrow"]["completed"] == 1


def test_recipient_header_in_diagnostics_and_card():
    from lucid2.reporting.cards import s3_card

    for prefix, active in [(" to=user<|message|>", True), ("", False), ("PRIVATE_PREFIX_MARKER", False)]:
        result = audit.environment(
            NS(local=NS()), 1, {"answer_prefix": prefix}, NS(prompts=[], keywords=[])
        )
        assert bool(result.get("user_recipient")) == active
        row = dict(
            trial=0, parameters={"fit": "regression"}, matches=1, score=1.,
            draws=1, baseline=0., generation={"answer_prefix": prefix, "enable_thinking": False},
        )
        card = s3_card(row, [])
        assert ("user recipient" in card) == active
        assert "PRIVATE_PREFIX_MARKER" not in card and "PRIVATE_PREFIX_MARKER" not in str(result)


@pytest.mark.parametrize("reason,parent", [
    ("cost_boundary", None),
    ("source_compare", "sparrow_parent"),
    ("pass_compare", "sparrow_parent"),
    ("boundary_shift", "sparrow_parent"),
    ("boundary_feedback", "sparrow_parent"),
    ("boundary_transfer", "window_source"),
    ("leader_strength", "strength_parent"),
])
def test_comparison_diagnostic_upload(monkeypatch, reason, parent):
    from unittest.mock import Mock
    from lucid2.infra.hub import PeriodicDiagnostics

    report = _diagnostic_fixture()
    row = report["trials"][1]
    if parent:
        row[parent] = 0
    row.update(phase_reason=reason,
               parameters=dict(fit="sparrow", gate=.3, source=2, writers=[[1, 0]], subset=[[2, 0], [1, 0]]))
    if reason.startswith("boundary_") or reason == "cost_boundary":
        row["parameters"].update(answer_boundary=True, clip_feedback=True, reference_weight=1.,
                                 writers=row["parameters"].pop("subset"))
    monkeypatch.setattr("lucid2.search.study._ranking", lambda _: report)
    upload = PeriodicDiagnostics("org/model", interval=1)
    upload.api = Mock()
    upload(NS(user_attrs={"budget": 20}, _lucid2_journal=Mock(read_bytes=lambda: b"journal")), len(report["trials"]))
    raw = upload.api.create_commit.call_args.kwargs["operations"][0].path_or_fileobj
    assert b"private" not in raw
    saved = audit.expand(json.loads(raw))["trials"][1]
    for field in filter(None, ("phase_reason", parent, "parameters")):
        assert saved[field] == row[field]
