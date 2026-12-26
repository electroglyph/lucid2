import pytest
import torch

from lucid2.modifiers.shared_subspace_steering.engine import Session
from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit


@pytest.mark.parametrize(
    "width,visits,grid", [(5, 1, False), (7, 2, False), (32, 1, True)]
)
def test_oblique_replay(width, visits, grid):
    s = Session.__new__(Session)
    s.original, s.joint_cache, s.codec = {}, {}, None
    s.g = {0: torch.eye(4)[[0, 0, 0]]}
    s.b = {0: s.g[0] + torch.eye(4)[1]}
    s.joint = {(0, 0): 1.0}
    m = torch.nn.Linear(width, 4, bias=False).requires_grad_(False)
    rng = torch.Generator().manual_seed(25)
    m.weight.copy_(torch.randn(4, width, generator=rng))
    if grid:
        m.s3_grid = (torch.ones(4, 1), 32)
        m.weight.copy_(m.weight.to(torch.float8_e4m3fn).float())
    s.writers = {0: [m]}
    s.x = {(0, 0): torch.randn(6, width, generator=rng)}
    s.visits = (
        {(0, 0): torch.randn(6, visits, width, generator=rng)} if visits > 1 else {}
    )
    p = {
        "fit": "oblique",
        "basis": "local",
        "rank": 1,
        "strength": 0.75,
        "source": 0,
        "writers": [[0, 0]],
        "weighted": False,
        "modes": False,
        "protection": 0.0,
        "covariance_ridge": 0.1,
        "healing": 1.0,
    }
    stock = m.weight.clone()
    digest = s.apply(p)
    assert digest
    healed = m.weight.clone()
    assert s.writer_stats["0.0"]["executions"] == visits
    if grid:
        assert "encoding_noise_ratio" in s.writer_stats["0.0"]
        x = s.x[0, 0][:3]
        assert s.writer_stats["0.0"]["deployed_reference_rms"] == pytest.approx(
            float((x @ (healed - stock).T).square().mean().sqrt())
        )
    s.restore()
    assert torch.equal(stock, m.weight)
    assert s.apply(p) == digest
    s.restore()
    s.apply(dict(p, healing=0.0))
    if not grid:
        x = s.visits.get((0, 0), s.x[0, 0])[:3]
        assert torch.allclose(healed[1], stock[1] * 0.25, atol=1e-6)
        assert (x @ (healed - stock).T).norm() < (x @ (m.weight - stock).T).norm()
    s.restore()
    s.x[0, 0].zero_()
    s.visits.clear()
    assert not s.apply(p)
    assert "skipped" in s.writer_stats["0.0"]
    assert torch.equal(stock, m.weight)


def test_hybrid_inventory_and_oblique_search(tmp_path):
    from lucid2.modifiers.shared_subspace_steering.engine import inventory
    from lucid2.search.sampler import proposals, space_for
    from lucid2.search.schedule import locations

    def block(branch, output):
        layer = torch.nn.Module()
        module = torch.nn.Module()
        module.add_module(output, torch.nn.Linear(4, 4, bias=False))
        layer.add_module(branch, module)
        return layer.requires_grad_(False)

    layers = torch.nn.ModuleList(
        [
            block("self_attn", "o_proj"),
            block("conv", "out_proj"),
            block("linear_attn", "out_proj"),
        ]
    )
    s = Session.__new__(Session)
    s.writers = inventory(layers)
    layers.name_or_path = "renamed"
    assert inventory(layers) == s.writers
    layers[1] = block("self_attn", "out_proj")
    changed = inventory(layers)
    assert [i for i in changed if changed[i] != s.writers[i]] == [1]
    layers[1] = block("conv", "out_proj")
    s.writers = inventory(layers)
    s.original, s.joint_cache, s.codec = {}, {}, None
    s.injection, s.visits, s.modes, s.eligible = {}, {}, {}, set()
    s.oblique = True
    s.windows = [(1, [0, 1, 2])]
    s.joint = {(i, 0): 1.0 for i in s.writers}
    rng = torch.Generator().manual_seed(4)
    for group in s.writers.values():
        group[0].weight.copy_(torch.randn(4, 4, generator=rng))
    s.x = {k: torch.randn(8, 4, generator=rng) for k in s.joint}
    s.g = {i: torch.randn(4, 4, generator=rng) for i in s.writers}
    s.b = {i: s.g[i] + torch.eye(4)[i] for i in s.writers}
    plan = [p for p in locations(s) if p["fit"] == "oblique"]
    assert plan[0]["writers"] == [[0, 0], [1, 0], [2, 0]]
    assert "healing" not in space_for("joint", 1)
    candidate = next(proposals(plan, [], 12))
    assert candidate == next(proposals(plan, [], 12))
    assert 0 < candidate["healing"] < 1
    p = dict(plan[0], basis="shared")
    stock = {k: v.clone() for k, v in layers.state_dict().items()}
    digest = s.apply(p)
    assert digest and len(s.original) == 3
    path = tmp_path / "edited.pt"
    torch.save(layers.state_dict(), path)
    s.restore()
    s.x[2, 0].zero_()
    with pytest.raises(IneligibleFit):
        s.apply(p)
    assert not s.original
    assert all(torch.equal(stock[k], v) for k, v in layers.state_dict().items())
    layers.load_state_dict(torch.load(path, weights_only=True))
    assert all(not torch.equal(stock[k], v) for k, v in layers.state_dict().items())


def test_multi_axis_oblique_matches_primal_and_keeps_experts_frozen():
    from lucid2.modifiers.shared_subspace_steering.engine import inventory
    from lucid2.modifiers.shared_subspace_steering.oblique import factors

    layer = torch.nn.Module()
    layer.self_attn = torch.nn.Module()
    layer.self_attn.o_proj = torch.nn.Linear(4, 4, bias=False)
    layer.mlp = torch.nn.Module()
    layer.mlp.shared_expert = torch.nn.Module()
    layer.mlp.shared_expert.down_proj = torch.nn.Linear(7, 4, bias=False)
    layer.mlp.routed_output = torch.nn.Linear(6, 4, bias=False)
    layer.mlp.register_buffer("experts", torch.arange(64, dtype=torch.uint8))
    frozen = layer.mlp.experts.clone()
    s = Session.__new__(Session)
    s.writers = inventory([layer.requires_grad_(False)])
    assert len(s.writers[0]) == 3
    rng = torch.Generator().manual_seed(3)
    s.joint_cache, s.original, s.visits, s.codec = {}, {}, {}, None
    s.joint = {(0, 1): 1.0, (0, 2): 1.0}
    s.g = {0: torch.eye(4)[[0] * 5]}
    s.b = {0: s.g[0] + torch.eye(4)[1]}
    s.modes = {"extra": {0: (torch.zeros(4), torch.eye(4)[2])}}
    s.x = {}
    u = torch.eye(4)[:, 1:3]
    p = {
        "fit": "oblique",
        "rank": 2,
        "basis": "local",
        "modes": True,
        "weighted": False,
        "source": 0,
        "writers": [[0, 1], [0, 2]],
        "strength": 1.0,
        "protection": 0.0,
        "healing": 0.0,
        "covariance_ridge": 0.2,
    }
    for _, j in s.joint:
        w = s.writers[0][j].weight
        w.copy_(torch.randn(w.shape, generator=rng))
        x = s.x[0, j] = torch.randn(10, w.size(1), generator=rng)
        left, right = factors(s, 0, j, w, u, -u.T @ w, p)
        y = (x[:5] @ w.T).double()
        penalty = (y - y @ u.double() @ u.T.double()).square().sum() / 5 * 0.2
        raw = torch.linalg.solve(y.T @ y + penalty * torch.eye(4), u.double())
        expected = raw @ torch.linalg.inv(u.T.double() @ raw)
        torch.testing.assert_close(left @ right, -expected.float() @ u.T @ w)
    assert s.apply(dict(p, healing=0.8))
    assert len(s.original) == 2
    assert torch.equal(layer.mlp.experts, frozen)
    s.restore()


def test_roundoff_outside_noncoordinate_steering_span_is_not_covariance():
    from lucid2.modifiers.shared_subspace_steering.oblique import fit

    u = torch.nn.functional.normalize(torch.arange(1.0, 5.0), dim=0)[:, None]
    x = torch.tensor([[1.0], [3.0], [7.0]])
    with pytest.raises(IneligibleFit, match="outside steering span"):
        fit(x, u, u, -u.T @ u, dict(covariance_ridge=0.1, healing=0.0))


@pytest.mark.parametrize("healing", [0.0, 0.35, 1.0])
@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
def test_oblique_healing_matches_primal_with_dependent_inputs(healing, alpha):
    from lucid2.modifiers.shared_subspace_steering.oblique import fit

    rng = torch.Generator().manual_seed(88)
    u = torch.linalg.qr(torch.randn(7, 2, generator=rng)).Q
    w = torch.randn(7, 5, generator=rng)
    x = torch.randn(3, 5, generator=rng).repeat(3, 1)
    c = -0.7 * u.T @ w
    left, right = fit(
        x, w, u, c, dict(covariance_ridge=0.03, healing=healing, input_protection=alpha)
    )
    delta = (left @ right).double()
    y = (x @ w.T).double()
    u, x, c = u.double(), x.double(), c.double()
    penalty = 0.03 * (y - y @ u @ u.T).square().sum() / len(x)
    raw = torch.linalg.solve(y.T @ y + penalty * torch.eye(7), u)
    d = raw @ torch.linalg.inv(u.T @ raw) - u
    ridge = 0.03 * x.square().sum() / len(x)
    repair = torch.linalg.solve(x.T @ x + ridge * torch.eye(5), x.T @ x @ c.T)
    torch.testing.assert_close(
        delta,
        u @ (c - alpha * repair.T)
        + d @ (c - (alpha + (1 - alpha) * healing) * repair.T),
        atol=2e-5,
        rtol=2e-5,
    )
    torch.testing.assert_close(u.T @ delta, c - alpha * repair.T, atol=2e-6, rtol=2e-6)


def test_soft_input_protection_matches_primal():
    from lucid2.modifiers.shared_subspace_steering.oblique import protect

    rng = torch.Generator().manual_seed(421)
    x = torch.randn(4, 7, generator=rng, dtype=torch.double).repeat(2, 1)
    c = torch.randn(2, 7, generator=rng, dtype=torch.double)
    ridge = 0.1 * x.square().sum() / len(x)
    repair = torch.linalg.solve(
        x.T @ x + ridge * torch.eye(7, dtype=x.dtype), x.T @ x @ c.T
    )
    assert protect(x, c, {}) is c
    torch.testing.assert_close(
        protect(x, c, dict(input_protection=0.6)), c - 0.6 * repair.T
    )


def test_local_cache_reuses_only_matching_stock_factors(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import oblique

    rng = torch.Generator().manual_seed(15)
    session = Session.__new__(Session)
    session.original, session.joint_cache, session.codec = {}, {}, None
    session.g = {0: torch.randn(4, 5, generator=rng)}
    session.b = {0: session.g[0] + torch.eye(5)[1]}
    session.joint = {(0, 0): 1.0}
    m = torch.nn.Linear(7, 5, bias=False).requires_grad_(False)
    m.weight.copy_(torch.randn(5, 7, generator=rng))
    session.writers = {0: [m]}
    session.x = {(0, 0): torch.randn(8, 7, generator=rng)}
    session.visits = {}
    p = dict(
        fit="oblique",
        basis="local",
        rank=1,
        strength=1.0,
        source=0,
        writers=[[0, 0]],
        weighted=False,
        modes=False,
        protection=0.0,
        covariance_ridge=0.1,
        healing=0.5,
        input_protection=0.3,
    )
    calls = []
    dual = oblique.dual

    def count(*args):
        calls.append(1)
        return dual(*args)

    monkeypatch.setattr(oblique, "dual", count)

    def apply(**kw):
        stock = m.weight.clone()
        digest = session.apply(dict(p, **kw))
        session.restore()
        assert torch.equal(stock, m.weight)
        return digest

    apply()
    from lucid2.search import audit

    retained = list(audit.tensors(session._fit_cache))
    assert retained
    report = audit.caches(session)["_fit_cache"]
    assert report["tensors"] == len(retained)
    assert report["cpu_bytes"] == sum(t.nbytes for t in retained)
    assert len(calls) == 2
    apply(healing=0.7, input_protection=0.6)
    assert len(calls) == 2
    warm = apply(strength=1.01)
    assert len(calls) == 3
    session._fit_versions = {}
    assert apply(strength=1.01) == warm
    assert len(calls) == 5
    m.weight.add_(0.03)
    assert apply(strength=1.01) != warm
    assert len(calls) == 7
    apply(covariance_ridge=0.2)
    assert len(calls) == 9
    session.b[0].add_(torch.eye(5)[2])
    updated = apply(covariance_ridge=0.2)
    session.joint_cache.clear()
    session._fit_versions = {}
    assert apply(covariance_ridge=0.2) == updated
    from types import SimpleNamespace

    session.local = SimpleNamespace(cache={})
    session.release_caches()
    assert "_fit_cache" not in audit.caches(session)
    assert apply(covariance_ridge=0.2) == updated

    # Conversion can preserve Parameter identity and the in-place counter.
    m.half().float()
    converted = apply(covariance_ridge=0.2)
    session._fit_versions = {}
    assert apply(covariance_ridge=0.2) == converted

    # Rebinding the input to a different view can leave the counter unchanged.
    x = session.x[0, 0]
    x.data = x.detach().view(7, 8).T
    rebound = apply(covariance_ridge=0.2)
    session._fit_versions = {}
    assert apply(covariance_ridge=0.2) == rebound
