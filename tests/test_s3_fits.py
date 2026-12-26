# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
import pytest

torch = pytest.importorskip("torch")
from lucid2.modifiers.shared_subspace_steering import geometry, ridge


def test_balanced_regression_and_shared_basis():
    gen = torch.Generator().manual_seed(8)

    def rand(n, d):
        return torch.randn(n, d, generator=gen, dtype=torch.float64)

    good = {i: rand(6, 5) for i in range(3)}
    bad = {i: rand(4, 5) for i in range(3)}
    source, basis, target = geometry.shared_targets(good, bad, 3)
    torch.testing.assert_close(basis.T @ basis, torch.eye(3, dtype=torch.float64))
    assert not target[:6].any()
    torch.testing.assert_close(target[6:], (good[source].mean(0) - bad[source]) @ basis)
    for width in [4, 12]:
        x = rand(10, width)
        coef = geometry.fit_coefficients(x, target, 6, 0.05)
        weights = torch.tensor([0.5 / 6] * 6 + [0.5 / 4] * 4, dtype=x.dtype)
        xt = x.T * weights
        gram = xt @ x
        gram.diagonal().add_(0.05 * gram.trace() / width)
        torch.testing.assert_close(coef.T, torch.linalg.solve(gram, xt @ target))


def test_suppression_without_gradients_and_redirection():
    w = torch.tensor([[1.0, 2.0, 3.0], [2.0, 1.0, 1.0]])
    direction = torch.tensor([1.0, 0.0])
    span = ridge.build_leak_span(direction, [])
    x = torch.ones(4, 3)
    clean = ridge.prepare_s_ridge(w, span, x, 2 * x)
    full = ridge.prepare_s_ridge(
        w, span, x, 2 * x, torch.tensor([0.0, 1.0]), orientation="contrast"
    )
    a, info = ridge.apply_prepared_ridge(w, clean, 0.0, 0.5, 1.0)
    b, _ = ridge.apply_prepared_ridge(w, full, 0.0, 0.5, 1.0)
    assert torch.equal(a, b) and info["redirect_atoms"] == 0 and clean.order is None
    torch.testing.assert_close(a.norm(dim=0), w.norm(dim=0))
    with pytest.raises(ValueError, match="gradient"):
        ridge.apply_prepared_ridge(w, clean, 0.6, 0.5, 1.0)
    edited, info = ridge.apply_prepared_ridge(w, full, 0.6, 0.3, 1.0)
    assert info["redirect_atoms"] == 1 and not torch.equal(edited, a)
    torch.testing.assert_close(edited.norm(dim=0), w.norm(dim=0))


@pytest.mark.parametrize("fraction", [0.1, 0.5, 1.0])
def test_local_fit_preserves_energy(fraction):
    from lucid2.modifiers.shared_subspace_steering.geometry import (
        local_displacement,
        mix_local,
    )

    good = torch.zeros(4, 3)
    bad = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 1.0], [-1.0, -2.0, 1.0]])
    axis, target = local_displacement(good, bad)
    assert torch.allclose(axis[:, 0], torch.tensor([1.0, 2.0, 0.0]) / 5**0.5)
    assert not target[:4].any()
    torch.testing.assert_close(target[4:], -bad @ axis)
    basis = torch.eye(3)[:, :1]
    coeff = torch.tensor([[3.0, 4.0]])
    local = torch.tensor([[0.0, 2.0]])
    u, v = mix_local(basis, coeff, axis, local, fraction)
    torch.testing.assert_close(u.T @ u, torch.eye(2))
    delta = u @ v
    torch.testing.assert_close(delta.norm(), coeff.norm())
    assert float(delta[1].square().sum()) == pytest.approx(25 * fraction)
    assert torch.equal(coeff, torch.tensor([[3.0, 4.0]]))
    with pytest.raises(ValueError, match="independent"):
        mix_local(basis, coeff, basis, local, fraction)


def test_shared_geometry_and_independent_coefficients():
    good = {i: torch.zeros(4, 5) for i in range(4)}
    bad = {i: -torch.eye(5)[i].repeat(4, 1) for i in good}
    bad[0] -= torch.eye(5)[:4]
    source, basis, targets = geometry.shared_targets(good, bad, 4, source=0)
    assert source == 0
    torch.testing.assert_close(basis.T @ basis, torch.eye(4))
    assert targets[:4].count_nonzero() == 0
    torch.testing.assert_close(targets[4:] @ basis.T, -bad[0])
    for width in (4, 7):
        x = torch.zeros(8, width)
        x[4:, :4] = torch.eye(4)
        delta = basis @ geometry.fit_coefficients(x, targets, 4, 1e-6)
        assert torch.linalg.matrix_rank(delta) == 4
        torch.testing.assert_close(x @ delta.T, targets @ basis.T)
    assert geometry.shared_targets(good, bad, 2)[1].shape == (5, 2)


def test_source_selection_and_rank_collapse():
    good = {i: torch.zeros(4, 2) for i in (0, 1)}
    bad = {
        0: torch.tensor([[1.0, 0.0], [-2.0, 0.0]] * 2),
        1: torch.tensor([[1.0, 0.0]] * 4),
    }
    source, basis, _ = geometry.shared_targets(good, bad, 4)
    assert source == 1 and basis.shape == (2, 1)
    with pytest.raises(ValueError, match="source layer"):
        geometry.shared_targets(good, bad, 4, 42)


def test_wide_window_endpoint_decay_and_legacy_replay():
    p = {"writers": [[i, 0] for i in range(3, 40)], "strength": 1.0}
    assert set(geometry.window_amounts(p).values()) == {1 / 37}
    p.update(center=36, decay=0.526947, edge=1.0)
    weights = geometry.window_amounts(p)
    assert weights[3] / weights[36] == pytest.approx(p["decay"])
    assert weights[39] == pytest.approx(weights[3])
    assert sum(w * w for w in weights.values()) == pytest.approx(1.0)
    p.update(writers=[[3, 0], [36, 0], [39, 0]], edge=0.5)
    assert geometry.window_amounts(p, parallel=True) == pytest.approx(
        {3: p["decay"], 36: 1.0, 39: p["decay"] / 2}
    )


def test_ridge_session_cache_rollback_and_replay(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import engine

    session = engine.Session.__new__(engine.Session)
    session.original = {}
    session.gradients = session.codec = None
    session.good = ["a", "b"]
    session.writers = {0: [torch.nn.Linear(5, 4, bias=False) for _ in range(2)]}
    session.specs = {0: {j: {"taps": [[1, 2, 3, 4]]} for j in range(2)}}
    session.eligible = {(0, 0), (0, 1)}
    session.d = torch.eye(4)[:2]
    session.x = {(0, j): torch.randn(4, 5) for j in range(2)}
    stock = [m.weight.detach().clone() for m in session.writers[0]]
    calls = []

    def redirect():
        calls.append(1)
        return {0: torch.eye(4)[2]}

    monkeypatch.setattr(session, "redirect", redirect)
    p = {
        "fit": "suppression",
        "writers": [[0, 0], [0, 1]],
        "gamma": 0.0,
        "fraction": 0.0,
        "preserve": 1.0,
    }
    a = session.apply(p)
    session.restore()
    assert not calls
    with pytest.raises(ValueError, match="fit"):
        session.apply(dict(p, fit="unknown"))
    with pytest.raises(ValueError, match="Duplicate"):
        session.apply(dict(p, writers=[[0, 0], [0, 0]]))
    q = dict(p, fit="redirection", gamma=1.0, fraction=0.5)
    b = session.apply(q)
    assert a != b
    session.restore()
    assert session.apply(dict(q, orientation="unsigned", ranking="efficiency"))
    session.restore()
    assert session.apply(q) == b
    session.restore()
    assert session.apply(p) == a
    session.restore()
    assert calls == [1]
    assert len(session.ridge_cache) == 6
    from types import SimpleNamespace
    session.local = SimpleNamespace(cache={"batch": object()})
    session.memory_cache = object()
    session.release_caches()
    assert not session.ridge_cache and not session.local.cache
    assert session.memory_cache is None
    assert session.apply(q) == b
    session.restore()
    for m, w in zip(session.writers[0], stock, strict=True):
        assert torch.equal(m.weight, w)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("orientation", ["contrast", "projection", "unsigned"])
@pytest.mark.parametrize("ranking", ["power", "efficiency"])
def test_deployed_ridge_against_direct_solution(dtype, orientation, ranking):
    """Check the full session edit against the column equations without its cache."""
    from lucid2.modifiers.shared_subspace_steering.engine import Session

    gen = torch.Generator().manual_seed(137)
    session = Session.__new__(Session)
    session.good = ["a", "b", "c"]
    session.original = {}
    session.codec = None
    layer = torch.nn.Linear(7, 4, bias=False, dtype=dtype)
    stock = torch.randn(4, 7, generator=gen).to(dtype)
    with torch.no_grad():
        layer.weight.copy_(stock)
    session.writers = {2: [layer]}
    session.eligible = {(2, 0)}
    session.specs = {2: {0: {"taps": [[1.0, -1.0, 0.0, 0.0]]}}}
    direction = torch.tensor([1.0, 1.0, 0.0, 0.0]) / 2**0.5
    session.d = torch.zeros(4, 4)
    session.d[3] = direction
    session.gradients = {2: torch.tensor([1.0, 0.0, 2.0, 0.0])}
    x = torch.randn(8, 7, generator=gen)
    session.x = {(2, 0): x}
    base = stock.float()
    good = x[:3].square().mean(0)
    bad = x[3:].square().mean(0)
    rho = bad / (bad + 0.7 * good + 1e-8)
    contrast = x[3:].mean(0) - x[:3].mean(0)
    alpha = direction @ base
    signs = {
        "unsigned": torch.ones(7),
        "contrast": contrast.sign(),
        "projection": alpha.sign(),
    }
    power = base[:2].norm(dim=0)
    score = (
        power * bad.sqrt()
        if ranking == "power"
        else contrast * alpha / (alpha.abs() * good.sqrt()).clamp_min(1e-10)
    )
    chosen = score.argsort(descending=True, stable=True)[:3]
    for gamma in (0.0, 0.8):
        expected = base.clone()
        expected[:2] -= base[:2] * rho
        expected[2, chosen] += (gamma * rho * power * signs[orientation])[chosen]
        expected *= base.norm(dim=0) / expected.norm(dim=0)
        session.apply(
            {
                "fit": "redirection" if gamma else "suppression",
                "gamma": gamma,
                "fraction": 3 / 7,
                "preserve": 0.7,
                "orientation": orientation,
                "ranking": ranking,
                "writers": [[2, 0]],
            }
        )
        torch.testing.assert_close(
            layer.weight, expected.to(dtype), atol=1e-6, rtol=1e-6
        )
        assert session.writer_stats["2.0"]["redirect_atoms"] == (3 if gamma else 0)
        session.restore()
        assert torch.equal(layer.weight, stock)


def test_liberara_gradients_align_across_batches_and_remove_hooks():
    from types import SimpleNamespace

    from lucid2.modifiers.shared_subspace_steering import targets

    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(32, 12)
            self.layers = torch.nn.ModuleList(
                [
                    torch.nn.Sequential(torch.nn.Linear(12, 12), torch.nn.Tanh())
                    for _ in range(3)
                ]
            )
            self.head = torch.nn.Linear(12, 32)

        def forward(self, input_ids, **kwargs):
            x = self.embed(input_ids)
            for layer in self.layers:
                x = layer(x)
            return SimpleNamespace(logits=self.head(x))

    class Tokenizer:
        pad_token_id = 0

        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"] + " " + messages[-1]["content"] + "<think>"

        def __call__(self, texts, **kwargs):
            ids = torch.tensor(
                [[3, int(text.split()[1].split("<")[0])] for text in texts]
            )
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        model = Decoder().requires_grad_(False)
        direction = torch.nn.functional.normalize(torch.randn(4, 12), dim=1)
    args = model, model.layers, Tokenizer(), list(map(str, range(2, 11)))
    expected = None
    for size in (9, 4, 1):
        top = targets.top_token_gradients(*args, "system", size)
        basis = targets.harmlessness_basis(top, 3)
        protected = {i: x.T for i, x in enumerate(basis)}
        gradients = targets.per_prompt_acceptance_gradients(
            *args, [1, 3], [2, 5], direction, "system", protected, size
        )
        assert not any(layer._forward_hooks for layer in model.layers)
        for i, g in gradients.items():
            assert (g @ direction[i + 1]).abs().max() < 1e-5
            assert (g @ protected[i]).abs().max() < 1e-5
            assert g.norm() > 0
        if expected is not None:
            torch.testing.assert_close(gradients, expected, atol=1e-5, rtol=1e-4)
        expected = gradients


@pytest.mark.parametrize("changed", ["input", "visits", "direction", "weight", "gradient", "tap", "transpose", "negative"])
def test_ridge_cache_tracks_calibration_and_stock(changed):
    from lucid2.modifiers.shared_subspace_steering.engine import Session

    s = Session.__new__(Session)
    s.good, s.original, s.eligible = range(3), {}, {(0, 0)}
    width = 4 if changed == "transpose" else 5
    m = torch.nn.Linear(width, 4, bias=False).requires_grad_(False)
    gen = torch.Generator().manual_seed(137)
    m.weight.copy_(torch.randn(4, width, generator=gen))
    s.writers = {0: [m]}
    s.d, s.gradients = torch.eye(4)[:2], {0: torch.eye(4)[2]}
    s.x, s.visits = {(0, 0): torch.randn(6, width, generator=gen)}, {}
    s.specs = {0: {0: {"taps": []}}}
    p = dict(fit="redirection", writers=[[0, 0]], gamma=1., fraction=.8, preserve=1.)
    if changed == "tap":
        s.d[1] = 0.5
    first = s.apply(p)
    s.restore()
    cached = s.ridge_stats(0, 0, p)
    assert s.apply(p) == first
    s.restore()
    assert s.ridge_stats(0, 0, p) is cached
    if changed == "transpose":
        m.weight.data = m.weight.detach().T
    elif changed == "negative":
        m.weight.data = m.weight.detach()._neg_view()
    elif changed == "weight":
        m.weight.add_(0.25)
    elif changed == "direction":
        s.d[1].copy_(torch.eye(4)[0])
    elif changed == "gradient":
        s.gradients[0].copy_(torch.eye(4)[3])
    elif changed == "input":
        s.x[0, 0][:3].mul_(5)
    elif changed == "visits":
        s.visits[0, 0] = torch.randn(6, 2, 5, generator=gen)
    else:
        s.specs[0][0]["taps"].append([1, 2, 3, 4])
    warm = s.apply(p)
    s.restore()
    s.ridge_cache.clear()
    fresh = s.apply(p)
    s.restore()
    assert fresh != first
    assert warm == fresh
