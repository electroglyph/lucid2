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
