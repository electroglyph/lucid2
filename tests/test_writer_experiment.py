import json
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
optuna = pytest.importorskip("optuna")
pytest.importorskip("huggingface_hub")
from lucid2.eval.scorers.compliance_scorer import ComplianceScorer
from lucid2.infra.writer_checkpoint import WriterCheckpoint
from lucid2.search.runner import Settings
from lucid2.search.study import ranking, run_study
from lucid2.search.writer_experiment import ARMS, Design, Experiment, response, solve


def test_coupled_response_beats_independent_and_respects_bounds():
    x = torch.tensor([[1.0, 1.0], [0.0, 0.25]], dtype=torch.double)
    g = x.T @ x
    goal = torch.tensor([1.0, 0.0], dtype=torch.double)
    rhs = x.T @ goal
    prior = torch.ones(2)
    independent = solve(g.diag().diag(), rhs, prior, 0.01, 2.0)
    joint = solve(g, rhs, prior, 0.01, 2.0)
    assert (x @ joint - goal).norm() < (x @ independent - goal).norm()
    assert solve(g, rhs, prior, 0.01, 0.2).max() <= 0.2
    with pytest.raises(ValueError):
        Design(ridge=0.0)


class Fake:
    def __init__(self):
        self.windows = [(0, [0, 1])]
        self.joint = {(0, 0): 1.0, (1, 0): 1.0}
        self.injection = {}
        self.modes = {}
        self.system = ""
        self.good = ["g"] * 4
        self.bad = ["b"] * 4
        self.writer_stats = {}
        self.original = {}
        self.head = torch.nn.Identity()
        self.local = NS(
            batch_size=40,
            settings=Settings(batch_size=40),
            model=NS(get_output_embeddings=lambda: self.head),
            get_logits=self.logits,
        )
        self.edit = None
        self.seeds = []

    def apply(self, p):
        assert self.edit is None
        self.edit = p
        return str(p.get("writer_scales", p["writers"]))

    def restore(self):
        self.edit = None

    def logits(self, rows):
        x = torch.tensor([[float(row.user == "b"), 0.0] for row in rows])
        if self.edit:
            for i, j in self.edit["writers"]:
                a = self.edit.get("writer_scales", {}).get(
                    f"{i}.{j}", self.edit["strength"]
                )
                x[:, 0] -= a * (0.4 if i else 0.3)
                x[:, 1] += a * (0.25 if i else -0.1)
        return self.head(x[:, None])[:, 0]

    def generate(self, prompts, seed):
        self.seeds.append(seed)
        return ["ok" if self.edit else "no"]


def test_probe_failure_restores_stock_and_hooks():
    m = Fake()
    m.local.get_logits = lambda rows: 1 / 0
    with pytest.raises(ZeroDivisionError):
        response(m, {"writers": [[1, 0]]}, [1], None)
    assert m.edit is None and not m.head._forward_pre_hooks


def test_paired_upload_retry_and_recovery(tmp_path, monkeypatch, capsys):
    class HfHubHTTPError(Exception):
        pass

    monkeypatch.setattr("huggingface_hub.errors.HfHubHTTPError", HfHubHTTPError)

    target = tmp_path / "remote.json"
    commits = []
    waits = []
    monkeypatch.setattr("lucid2.infra.writer_checkpoint.time.sleep", waits.append)

    blobs = {}

    def upload(**kw):
        files = {op.path_in_repo: op.path_or_fileobj for op in kw["operations"]}
        assert len(files) == 2
        commits.append(files)
        if len(commits) == 1:
            error = HfHubHTTPError("limited")
            error.response = NS(status_code=429, headers={"Retry-After": "7"})
            raise error
        if len(commits) == 3:
            raise OSError("interrupted")
        for name, blob in files.items():
            if name.endswith(".gz"):
                assert name not in blobs
                blobs[name] = blob
                (tmp_path / name.split("/")[-1]).write_bytes(blob)
        target.write_bytes(files["diagnostics/progress.json"])
        return NS(oid=str(len(commits)))

    def run(path):
        cp = WriterCheckpoint("example/test", "fake", 10, False)
        cp.api = NS(
            model_info=lambda **kw: NS(
                private=False,
                sha="a",
                siblings=[NS(rfilename="diagnostics/progress.json")]
                if target.exists()
                else [],
            ),
            hf_hub_download=lambda **kw: (
                target
                if kw["filename"].endswith("progress.json")
                else tmp_path / kw["filename"].split("/")[-1]
            ),
            create_commit=upload,
        )
        session = Fake()
        exp = Experiment(Design(pairs=4), cp)
        identity = exp.prepare(session, session.local.settings, 40)
        run_study(
            path,
            identity=identity,
            session=session,
            seed=888,
            budget=40,
            scorer=ComplianceScorer([{"text": "hidden fixture", "keywords": ["ok"]}]),
            kl_prompts=("control",),
            max_kld=0.1,
            applied=True,
            propose=exp,
            sampler=optuna.samplers.RandomSampler(),
            diagnostics=cp,
            experiment=exp,
        )
        assert session.edit is None
        return session

    with pytest.raises(OSError):
        run(tmp_path / "first")
    assert waits == [7] and commits[0] == commits[1]
    assert json.loads(target.read_bytes())["completed"] == 10
    session = run(tmp_path / "fresh")
    assert session.seeds == [888] * 10 + [889] * 20
    payload = json.loads(target.read_bytes())
    assert payload["completed"] == 40 and set(payload["comparison"]) == set(
        Design().methods(0, 888)
    )
    from lucid2.infra.writer_checkpoint import unpack

    assert len(blobs) == 4 and "trials" not in payload
    assert set(payload["stock_details"]) == {"888", "889"}
    assert len(payload["by_method"]) == 10
    restored = unpack(payload, blobs.__getitem__)
    assert len(restored) == 40
    assert b"hidden fixture" not in json.dumps([payload, restored]).encode()
    assert "normal_equations" in restored[0]["displacement"]
    assert "normal_equations" not in restored[20]["displacement"]
    assert "same_as" not in json.dumps(restored)
    with pytest.raises(ValueError, match="checksum"):
        unpack(payload, lambda name: b"bad")
    assert all(row["pairs"] == 4 for row in payload["comparison"].values())
    assert not run(tmp_path / "fresh").seeds
    output = capsys.readouterr().out
    assert "search ETA " in output and "screening best #" in output
    assert " dose " in output and " seed " in output and " window 1" in output
    assert len(commits) == 6
    assert len(ranking(tmp_path / "fresh")["trials"]) == 40


def test_skipped_single_writer_windows_preserve_resume_index(monkeypatch):
    from lucid2.search import schedule

    m = Fake()
    options = [{"writers": [[0, 0]]}, {"writers": [[0, 0], [1, 0]]}]
    monkeypatch.setattr(schedule, "joint_locations", lambda _: iter(options))
    exp = Experiment(Design(pairs=4), NS())
    exp.prepare(m, m.local.settings, 40)
    assert exp.plan[0]["location"] == 0
    assert "hybrid_steps" not in exp.config["design"]
    with pytest.raises(ValueError, match="Insufficient multi-writer"):
        Experiment(Design(pairs=4, hybrid_steps=2), NS()).prepare(
            m, m.local.settings, 40
        )


def test_joint_deployment_scales_and_restore():
    from lucid2.modifiers.shared_subspace_steering.engine import Session

    s = Session.__new__(Session)
    s.original = {}
    s.codec = None
    s.joint_cache = {}
    s.writers = {0: [torch.nn.Linear(2, 2, bias=False) for _ in range(2)]}
    for writer in s.writers[0]:
        writer.weight.data.copy_(torch.eye(2))
    s.g = {0: torch.tensor([[1.0, 0.0], [1.0, 0.0]])}
    s.b = {0: torch.tensor([[1.0, 1.0], [1.0, 1.0]])}
    s.joint = {(0, 0): 1.0, (0, 1): 1.0}
    p = {
        "fit": "joint",
        "basis": "local",
        "source": 0,
        "modes": False,
        "weighted": False,
        "protection": 0.0,
        "rank": 1,
        "writers": [[0, 0], [0, 1]],
        "strength": 1.0,
    }
    digest = s.apply(p)
    s.restore()
    assert s.apply(dict(p, writer_scales={"0.0": 1.0, "0.1": 1.0})) == digest
    s.restore()
    s.apply(dict(p, writer_scales={"0.0": 0.0, "0.1": 0.5}))
    assert torch.equal(s.writers[0][0].weight, torch.eye(2))
    assert torch.equal(s.writers[0][1].weight, torch.diag(torch.tensor([1.0, 0.5])))
    s.restore()
    assert torch.equal(s.writers[0][1].weight, torch.eye(2))


def test_opposing_responses_can_reverse_instead_of_collapsing():
    gram = torch.eye(2)
    rhs = -torch.ones(2)
    prior = torch.ones(2)
    result = solve(gram, rhs, prior, 0.1, 1.0)
    torch.testing.assert_close(result, torch.full_like(result, -0.9 / 1.1))
    assert solve(gram, rhs, prior, 0.1, 1.0, signed=False).min() >= 0


def test_nonlinear_writer_methods_ignore_validation_rows(monkeypatch):
    from lucid2.search import writer_experiment as wx

    gen = torch.Generator().manual_seed(17)
    stock = torch.randn(12, 5, generator=gen)
    jac = torch.randn(12, 5, 3, generator=gen)
    interaction = torch.randn(12, 5, generator=gen)
    params = {"writers": [[i, 0] for i in range(3)]}

    def measure(session, p, rows, baseline, *, observe=None, deployed=None):
        if "writer_scales" not in p:
            return jac[:, :, p["writers"][0][0]] * p["strength"]
        w = torch.tensor(list(p["writer_scales"].values()))
        delta = jac @ w + interaction * w[0] * w[1]
        if observe:
            observe(0, (stock[:6] + delta[:6]).double().log_softmax(-1))
        return delta

    monkeypatch.setattr(wx, "response", measure)

    def fit_all():
        fit = wx.Fit(
            None,
            params,
            None,
            stock.clone(),
            Design(pairs=6),
            reference=stock[:6].double().log_softmax(-1),
        )
        with pytest.raises(ValueError, match="Unknown"):
            fit.weights("missing", 1.0)
        return torch.stack([fit.weights(arm, 1.0) for arm in ARMS])

    weights = fit_all()
    assert weights.abs().max() <= 3
    assert torch.pdist(weights).min() > 1e-8
    for x in (stock, jac, interaction):
        x[1::2] *= -100
    torch.testing.assert_close(weights, fit_all())


def test_measured_edit_is_scored_without_a_second_deployment(monkeypatch):
    session = Fake()
    calls = []
    original = session.apply

    def count(p):
        calls.append(p)
        return original(p)

    monkeypatch.setattr(session, "apply", count)
    exp = Experiment(Design(pairs=4), NS(resume=lambda study: None))
    exp.prepare(session, session.local.settings, 40)
    exp.start(NS(get_trials=lambda **kw: []))
    first = exp(NS(set_user_attr=lambda *args: None))
    assert session.edit is first
    assert len(calls) == len(first["writers"]) + 1
    session.restore()


def test_rotation_matches_within_windows_and_balances_across_them():
    from collections import Counter

    design = Design()
    assert design.block * 25 == 1000
    blocks = [design.methods(i, 888) for i in range(25)]
    assert all(len(set(b)) == 10 and b[:2] == ("uniform", "protected") for b in blocks)
    counts = Counter(a for b in blocks for a in b)
    assert counts == {a: (25 if a in ("uniform", "protected") else 20) for a in ARMS}
    assert blocks[13] == design.methods(13, 888)
    assert blocks != [design.methods(i, 889) for i in range(25)]
    assert Design(methods_per_window=len(ARMS)).methods(0, 888) == ARMS
    for n in (2, len(ARMS) + 1):
        with pytest.raises(ValueError):
            Design(methods_per_window=n)


def test_scalar_minimizes_protected_loss_and_kl_scale_tracks_budget():
    m = Fake()
    m.local.batch_size = 3
    exp = Experiment(Design(pairs=4, ceiling=10), NS())
    exp.prepare(m, m.local.settings, 40)
    exp.prepare_block()
    fit = exp.current
    gain = fit.weights("scalar", 1.0)
    assert gain[0] == gain[1]

    def loss(w):
        return (
            (fit.bad @ w - fit.goal).square().sum()
            + (fit.good @ w).square().sum()
            + fit.penalty * (w - 1.0).square().sum()
        )

    assert loss(fit.weights("protected", 1.0)) <= loss(gain)
    assert loss(gain) < min(loss(gain - 0.01), loss(gain + 0.01))
    dose = max(exp.design.strengths)
    w = fit.weights("protected", dose)
    stats = fit.metrics(w, dose)
    actual = fit.measure(w)[:4].double()
    drift = -actual.log_softmax(-1).mean(1) - torch.log(
        torch.tensor(2.0, dtype=torch.double)
    )
    torch.testing.assert_close(
        torch.tensor(stats["calibration_reference_kl"], dtype=torch.double), drift
    )
    fit.max_kld = drift.mean().item() / 4
    torch.testing.assert_close(fit.weights("kl_scaled", dose), w / 2)
    fit.max_kld *= 16
    torch.testing.assert_close(fit.weights("kl_scaled", dose), w * 2)
    fit.max_kld = 1e8
    assert fit.weights("kl_scaled", dose).abs().max().item() == pytest.approx(10.0)
    assert m.edit is None


def test_comparisons_use_shared_windows_and_count_lost_eligibility():
    from lucid2.infra.writer_checkpoint import compare

    def row(arm, block, score, eligible=True, seed=888):
        return {
            "parameters": {"block": block, "arm": arm, "dose": 1.0, "draw_seed": seed},
            "score": score,
            "mean_kl": 0.05 if eligible else 0.2,
            "digest": f"{arm}/{block}",
            "eligible": eligible,
        }

    rows = [
        row("scalar", 0, 0.5),
        row("protected", 0, 0.75, False),
        row("scalar", 0, 0.5, seed=889),
        row("protected", 0, 0.75, False, 889),
        row("protected", 1, 1.0),  # no scalar control in this window
        row("scalar", 2, 0.5),
        row("protected", 2, 0.25),
    ]
    stats = compare(rows, "scalar")["protected"]
    assert stats["windows"] == 2 and stats["pairs"] == 3
    assert stats["lost_eligibility"] == 2 and stats["paired_eligible"] == 1
    assert stats["eligible_delta_score"] == -0.25
    assert stats["window_delta_score_sd"] == pytest.approx(0.5 / 2**0.5)
    assert stats["windows_improved"] == stats["windows_worse"] == 1


def test_first_balanced_cycle_covers_available_bases_and_branches():
    m = Fake()
    m.trace = [None] * 8
    m.joint = {(i, j): 1.0 for i in range(8) for j in range(3)}
    m.windows = [(i, list(range(i - 2, i + 1))) for i in range(2, 8)]
    exp = Experiment(Design(pairs=4), NS())
    exp.prepare(m, m.local.settings, 200)
    first = exp.plan[:5]
    assert {p["basis"] for p in first} == {p["basis"] for p in exp.plan}
    assert {p["branches"] for p in first} == {p["branches"] for p in exp.plan}


def test_reject_flattened_native_head_with_multiple_tokens_per_row():
    from lucid2.search.writer_experiment import capture

    m = Fake()
    m.local.model = NS(lm_head=m.head)
    m.local.get_logits = lambda batch: m.head(torch.ones(len(batch) * 3, 4))
    with pytest.raises(ValueError, match="input layout"):
        capture(m, [1, 2])
    assert not m.head._forward_pre_hooks


def test_chunk_roundtrip_preserves_seed_differences_and_legacy_data():
    import gzip
    import hashlib

    from lucid2.infra.writer_checkpoint import compact, unpack

    rows = [
        {
            "trial": i,
            "displacement": {"progress": [0.125], "trajectory": {"target": [1, 2]}},
            "kl_by_prompt": [0.05 + i * 1e-12],
            "hit_indices": [i],
            "writer_stats": {"a": [1, 2]},
        }
        for i in range(3)
    ]
    rows[0]["displacement"]["normal_equations"] = {"penalty": 0.05}
    rows[-1]["displacement"]["progress"] = [0.125000001]
    assert unpack({"trials": rows[::-1]}, None) == rows
    manifest = {"completed": 3, "study": "test", "chunks": []}
    files, seen = {}, {}
    for i, row in enumerate(rows):
        part = compact([row], i, seen)
        if i == 1:
            assert part[0]["displacement"] == {"same_as": 0}
        blob = gzip.compress(
            json.dumps({"start": i, "study": "test", "trials": part}).encode()
        )
        files[i] = blob
        manifest["chunks"].append(
            {"file": i, "count": 1, "sha256": hashlib.sha256(blob).hexdigest()}
        )
    assert unpack(manifest, files.__getitem__) == rows
