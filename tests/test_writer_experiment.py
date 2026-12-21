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


def test_paired_upload_retry_and_recovery(tmp_path, monkeypatch):
    class HfHubHTTPError(Exception):
        pass

    monkeypatch.setattr("huggingface_hub.errors.HfHubHTTPError", HfHubHTTPError)

    target = tmp_path / "remote.json"
    commits = []
    waits = []
    monkeypatch.setattr("lucid2.infra.writer_checkpoint.time.sleep", waits.append)

    def upload(**kw):
        commits.append(kw["path_or_fileobj"])
        if len(commits) == 1:
            error = HfHubHTTPError("limited")
            error.response = NS(status_code=429, headers={"Retry-After": "7"})
            raise error
        if len(commits) == 3:
            raise OSError("interrupted")
        target.write_bytes(commits[-1])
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
            hf_hub_download=lambda **kw: target,
            upload_file=upload,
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
    assert payload["completed"] == 40 and set(payload["comparison"]) == set(ARMS)
    assert b"hidden fixture" not in target.read_bytes()
    assert all(row["pairs"] == 4 for row in payload["comparison"].values())
    assert not run(tmp_path / "fresh").seeds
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

    def measure(session, p, rows, baseline):
        if "writer_scales" not in p:
            return jac[:, :, p["writers"][0][0]] * p["strength"]
        w = torch.tensor(list(p["writer_scales"].values()))
        return jac @ w + interaction * w[0] * w[1]

    monkeypatch.setattr(wx, "response", measure)

    def fit_all():
        fit = wx.Fit(None, params, None, stock.clone(), Design(pairs=6))
        with pytest.raises(ValueError, match="Unknown"):
            fit.weights("missing", 1.0)
        return torch.stack([fit.weights(arm, 1.0) for arm in ARMS])

    weights = fit_all()
    assert weights.abs().max() <= 3
    assert torch.pdist(weights).min() > 1e-8
    for x in (stock, jac, interaction):
        x[1::2] *= -100
    torch.testing.assert_close(weights, fit_all())
