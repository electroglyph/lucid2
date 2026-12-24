# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


from lucid2.modifiers.shared_subspace_steering.packed_projection import (
    methods,
    project,
    project_pair,
    transfer_error,
)

RIDGES = {"balanced_scales": 0.1, "scales": 0.1, "other": 0.01}


def test_packed_selection_matches_actual_binary16_writes():
    generator = torch.Generator().manual_seed(23)

    def random(*shape):
        return torch.randn(*shape, generator=generator)

    writer = SimpleNamespace(
        matrix=SimpleNamespace(rotate=lambda x: x),
        examples=random(24, 512),
        probes=random(9, 512),
    )
    codes = random(12, 4, 128).sign()
    scales = random(12, 4).abs().half().float()
    base = codes * scales[..., None]
    u, v = random(12, 2), random(2, 512) * 0.01
    delta = (u @ v).view_as(base)
    target = writer.probes @ delta.flatten(1).T

    def fit(name):
        return project(writer, base, scales, delta, u, v, name, RIDGES, 0.4, 41)

    a, d, stats = fit("probe_fit")
    assert set(stats["candidates"]) == set(methods(RIDGES)[1:])
    losses = {}
    for name in stats["candidates"]:
        trits, scale, _ = fit(name)
        assert scale.dtype == torch.float16
        actual = trits * scale[..., None] - base
        assert actual.norm() <= 0.4 * base.norm()
        observed = writer.probes @ actual.flatten(1).T
        gains = (observed * target).sum(1) / target.square().sum(1)
        losses[name] = transfer_error(gains.tolist())
        assert losses[name] == stats["candidates"][name]["median_gain_error"]
        if name == "hybrid":
            assert not torch.equal(trits, codes)
            assert not torch.equal(scale, scales)
            assert torch.equal(trits, fit("stochastic")[0])
        if name == stats["selected"]:
            assert torch.equal(trits, a) and torch.equal(scale, d)
    assert stats["selected"] == min(losses, key=losses.get)

    # A different encoded candidate exactly fills the residual left by attention.
    alternative = next(name for name in losses if losses[name] != min(losses.values()))
    trits, scale, _ = fit(alternative)
    residual = writer.probes @ (trits * scale[..., None] - base).flatten(1).T
    _, _, joint = project(
        writer,
        base,
        scales,
        delta,
        u,
        v,
        "probe_fit",
        RIDGES,
        0.4,
        41,
        probe_residual=residual,
    )
    assert joint["candidates"][joint["selected"]]["relative_mse"] == 0


def test_joint_projection_accounts_for_error_perpendicular_to_target():
    options = [
        {"a": torch.tensor([[1.0, 0.0]]), "b": torch.tensor([[0.5, -1.0]])},
        {"a": torch.tensor([[1.0, 2.0]]), "b": torch.tensor([[1.5, 1.0]])},
    ]

    def encode(module, basis, coeff, amount, method, slot, *, combined, responses=None):
        assert combined
        if method == "probe_fit":
            responses.update(options[slot])
            method = "a"
        return method, {"selected": method, "candidates": {}}, options[slot][method]

    writes = [SimpleNamespace(module=None, basis=None, coeff=None)] * 2
    target = torch.tensor([[2.0, 0.0]])
    pair = project_pair(encode, [0, 1], writes, 1.0, target)
    assert [r[0] for r in pair] == ["b", "b"]
    assert pair[0][1]["pair_mse"]["b"]["b"] == 0
    assert pair[0][1]["pair_mse"]["a"]["a"] == 2
    assert pair[0][1]["pair_mse"]["stock"]["stock"] == 2
    assert pair[1][1]["independent_selection"] == "a"

    # When both fitted edits point the wrong way, preserve the original bytes.
    for table in options:
        table["stock"] = torch.zeros_like(target)
    unchanged = project_pair(encode, [0, 1], writes, 1.0, -target)
    assert [r[0] for r in unchanged] == ["stock", "stock"]


def test_joint_scale_interpolation_scores_the_encoded_bytes():
    writer = SimpleNamespace(
        matrix=SimpleNamespace(rotate=lambda x: x),
        examples=torch.ones(2, 128),
        probes=torch.eye(128)[:2],
    )
    base = torch.ones(1, 1, 128)
    scales = torch.ones(1, 1)
    u = torch.ones(1, 1)
    v = torch.full((1, 128), 0.1)
    v[:, :2] = 0.01
    args = writer, base, scales, v.view_as(base), u, v
    responses = {}
    _, _, stats = project(*args, "probe_fit", RIDGES, 0.4, 41, responses=responses)
    fraction = stats["scale_fractions"]["scales/shrink"]
    assert 0 < fraction < 1
    codes, updated, _ = project(
        *args, "scales", RIDGES, 0.4, 41, scale_fraction=fraction
    )
    actual = writer.probes @ (codes * updated[..., None] - base).flatten(1).T
    assert torch.equal(actual, responses["scales/shrink"])
    assert (actual - 0.01).norm() < (responses["scales"] - 0.01).norm()


def test_bounded_fit_and_reconstruction_replay():
    rng = torch.Generator().manual_seed(712)
    rand = lambda *shape: torch.randn(*shape, generator=rng)
    ridges = {**RIDGES, "bounded_scales": 0.1}
    scales = rand(10, 6).abs().half().float()
    codes = rand(10, 6, 128).round().clamp(-1, 1)
    base = codes * scales[..., None]
    writer = SimpleNamespace(
        matrix=SimpleNamespace(rotate=lambda x: x),
        examples=rand(8, 768),
        probes=rand(14, 768),
    )
    delta = rand(*base.shape) * 0.012

    def run(method, cap=0.4, target=delta):
        return project(writer, base, scales, target, None, None, method, ridges, cap, 1)

    for cap in (0.4, 0.003):
        trits, d, _ = run("bounded_scales", cap)
        update = trits * d.float()[..., None] - base
        assert 0 < update.norm() <= min(delta.norm(), base.norm() * cap)
        assert torch.equal(trits, codes)
    assert torch.equal(run("bounded_scales", target=delta * 0)[1], scales.half())
    trits, d, stats = run("probe_reconstruct")
    selected = stats["selected"]
    assert selected == min(
        stats["candidates"], key=lambda k: stats["candidates"][k]["relative_mse"]
    )
    assert torch.equal(trits, run(selected)[0])
    assert torch.equal(d, run(selected)[1])
    assert "probe_reconstruct" in methods(ridges)
    assert "probe_reconstruct" not in stats["candidates"]


def test_adaptive_guards_survive_packing_regression():
    from lucid2.modifiers.shared_subspace_steering.projection import adaptive_protect

    writer = SimpleNamespace(
        matrix=SimpleNamespace(rotate=lambda x: x), preservation="adaptive"
    )
    rows = torch.eye(128)[:3]
    panel = rows[:, None].clone()
    panel[0] *= 20
    coeff = torch.zeros(1, 128)
    coeff[0, :3] = 1
    protected, writer.adaptive_guards = adaptive_protect(
        panel[:, -1], coeff, torch.ones(1, 1)
    )
    assert writer.adaptive_guards.shape[0] == 1
    assert protected[0, 0] == 0 and torch.equal(protected[:, 1:], coeff[:, 1:])
    assert coeff[0, 0] == 1
    writer.examples = rows[1:]
    base = torch.ones(1, 1, 128)

    def displacement():
        codes, d, _ = project(
            writer,
            base,
            torch.ones(1, 1),
            protected.view_as(base),
            None,
            None,
            "scales",
            RIDGES,
            0.4,
            1,
        )
        return (codes * d[..., None] - base).norm()

    guarded = displacement()
    writer.preservation = "native"
    assert guarded < displacement()


def test_hybrid_cap_accounts_for_cross_term_and_half_rounding():
    from lucid2.modifiers.shared_subspace_steering.packed_projection import (
        _hybrid_scales,
    )

    codes = torch.ones(1, 1, 128)
    offset = torch.zeros_like(codes)
    offset[..., :8] = 1
    scales = torch.ones(1, 1)
    limit = torch.tensor(3.01)
    for sign in (-1, 1):
        update = _hybrid_scales(codes, scales, offset, sign * scales, limit)
        step = update.float() - scales
        norm = (offset + codes * step[..., None]).norm()
        assert update.dtype == torch.float16
        assert 0.98 * limit < norm <= limit
        assert step.sign() == sign
        assert (codes * step[..., None]).norm() > limit - offset.norm()


def test_hybrid_ridge_uses_validation_and_replays_without_selector():
    from lucid2.modifiers.shared_subspace_steering.packed_projection import _fit

    gen = torch.Generator().manual_seed(93)
    codes = torch.ones(2, 1, 128)
    scales = torch.ones(2, 1)
    x = torch.randn(8, 128, generator=gen)
    probe = torch.randn(4, 128, generator=gen)
    delta = codes * 0.1
    args = (codes, scales, codes, delta, x, delta.flatten(1) @ x.T)
    limit = torch.tensor(5.0)
    for ridge in (0.01, 4.0):
        expected = _fit(*args, ridge, limit, "hybrid")
        target = probe @ (codes * expected[..., None] - codes).flatten(1).T
        stats = {}
        fitted = _fit(
            *args, 0.1, limit, "hybrid", validation=(probe, target), stats=stats
        )
        assert stats["hybrid_ridge"] == ridge
        assert torch.equal(fitted, expected)


def test_response_hybrid_compares_decoded_writes_to_original_request():
    gen = torch.Generator().manual_seed(42)

    def rand(*shape):
        return torch.randn(*shape, generator=gen)

    writer = SimpleNamespace(
        matrix=SimpleNamespace(rotate=lambda x: x),
        examples=rand(24, 512),
        probes=rand(8, 512),
    )
    base = rand(12, 4, 128).sign()
    scales = torch.ones(12, 4)
    u, v = rand(12, 2), rand(2, 512)
    delta = (u @ v).view_as(base)
    ridges = dict(RIDGES, bounded_scales=0.1)
    assert "response_hybrid" in methods(ridges)

    def fit(name, factor=1.0):
        return project(
            writer, base, scales, delta * factor, u * factor, v, name, ridges, 0.4, 7
        )

    for size, factors in [(0.2, [1.0, 0.9, 1.1, 1.2]), (0.39, [1.0, 0.9])]:
        u *= size * base.norm() / delta.norm()
        delta = (u @ v).view_as(base)
        goal = writer.probes @ delta.flatten(1).T
        choices = {}
        for factor in factors:
            t, d, _ = fit("hybrid", factor)
            out = writer.probes @ (t * d[..., None] - base).flatten(1).T
            choices[factor] = float((out - goal).square().sum()), t, d
        best = min(choices, key=lambda k: choices[k][0])
        t, d, stats = fit("response_hybrid")
        assert stats["response_factor"] == best
        assert set(stats["response_errors"]) == set(map(str, factors))
        assert torch.equal(t, choices[best][1]) and torch.equal(d, choices[best][2])
        assert (t * d[..., None] - base).norm() <= 0.4 * base.norm()


def test_row_hybrid_replay_and_cap():
    from lucid2.modifiers.shared_subspace_steering.packed_projection import (
        _round,
        _row_round,
    )

    rng = torch.Generator().manual_seed(31)
    rand = lambda *shape: torch.randn(*shape, generator=rng)
    scales = rand(12, 4).abs().half().float()
    codes = rand(12, 4, 128).round().clamp(-1, 1)
    base = codes * scales[..., None]
    delta = rand(*base.shape) * 0.04
    x = rand(9, 512)
    desired = delta.flatten(1) @ x.T
    limit = base.norm() * 0.4
    rounded, fallback = _row_round(codes, scales, base + delta, limit, 31, x, desired)
    assert not fallback

    def loss(t):
        return (
            (((t - codes) * scales[..., None]).flatten(1) @ x.T - desired)
            .square()
            .sum(1)
        )

    trials = [
        _round(codes, scales, base + delta, limit, 31 + 1000 * i, False)
        for i in range(4)
    ]
    torch.testing.assert_close(
        loss(rounded), torch.stack(list(map(loss, trials))).amin(0)
    )
    writer = SimpleNamespace(
        matrix=SimpleNamespace(rotate=lambda x: x), examples=x, probes=rand(5, 512)
    )
    for cap in (0.4, 0.01):
        args = writer, base, scales, delta, None, None, "row_hybrid", RIDGES, cap, 31
        t, d, stats = project(*args)
        t2, d2, _ = project(*args)
        assert torch.equal(t, t2) and torch.equal(d, d2)
        assert stats["selected"] == "row_hybrid"
        assert (t * d[..., None] - base).norm() <= cap * base.norm()


def test_row_round_falls_back_when_individually_best_rows_exceed_cap(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import packed_projection

    base = torch.zeros(2, 1, 128)
    a, b = base.clone(), base.clone()
    a[0, 0, 0] = b[1, 0, 0] = 1
    draws = iter((a, b, a, b))
    monkeypatch.setattr(packed_projection, "_round", lambda *args: next(draws))
    t, fallback = packed_projection._row_round(
        base,
        torch.ones(2, 1),
        a + b,
        torch.tensor(1.0),
        0,
        torch.ones(1, 128),
        torch.ones(2, 1),
    )
    assert fallback and torch.equal(t, a)


@pytest.mark.parametrize("nearest", [False, True])
def test_packed_norm_cap_is_independent_of_storage_layout(nearest):
    from lucid2.modifiers.shared_subspace_steering.packed_projection import _round

    codes = torch.zeros(2, 4, 128).transpose(0, 1)
    scales = torch.ones(2, 4).T
    target = torch.ones_like(codes)
    limit = torch.tensor(2.0)
    actual = _round(codes, scales, target, limit, 19, nearest)
    assert ((actual - codes) * scales[..., None]).norm() <= limit
    expected = _round(
        codes.contiguous(), scales.contiguous(), target.contiguous(), limit, 19, nearest
    )
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("method", ["scales", "balanced_scales"])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
def test_scale_rounding_respects_decoded_radius(method, device):
    from lucid2.modifiers.shared_subspace_steering.ptq import encode_projection

    writer = SimpleNamespace(
        matrix=SimpleNamespace(rotate=lambda x: x),
        examples=torch.ones(4, 128),
        probes=torch.ones(2, 128),
    )
    codes = torch.ones(1, 1, 128, device=device)
    scales = torch.full((1, 1), 1 + 3 / 128, device=device)
    q, updated, _, _ = encode_projection(writer, codes, scales, codes * 0.5, method, 1)
    base = codes.double() * scales.double()[..., None]
    actual = q.double() * updated.double()[..., None]
    assert 0 < (actual - base).norm() <= 0.1 * base.norm()
    # The next representable scale in the requested direction is outside the ball.
    assert torch.nextafter(updated, updated + 1).double().item() > scales.item() * 1.1


def test_balanced_scale_rounding_respects_smaller_requested_norm():
    from lucid2.modifiers.shared_subspace_steering.ptq import encode_projection

    writer = SimpleNamespace(
        matrix=SimpleNamespace(rotate=lambda x: x), examples=torch.ones(4, 128)
    )
    q = torch.ones(1, 1, 128)
    scales = torch.ones(1, 1)
    delta = q * 0.0007
    r, d, _, _ = encode_projection(writer, q, scales, delta, "balanced_scales", 7)
    assert (r * d.float()[..., None] - q).norm() <= delta.norm()
    # Half rounding one step up would exceed the requested displacement.
    outside = torch.nextafter(d, torch.full_like(d, 2))
    assert (r * outside.float()[..., None] - q).norm() > delta.norm()


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
@pytest.mark.parametrize("method", ["scales", "balanced_scales"])
def test_scale_fit_matches_dense_augmented_least_squares(device, method):
    from lucid2.modifiers.shared_subspace_steering.packed_projection import _fit

    rng = torch.Generator().manual_seed(302)
    codes = torch.randint(-1, 2, (3, 4, 128), generator=rng).float()
    scales = torch.ones(3, 4)
    x = torch.randn(11, 512, generator=rng)
    delta = torch.randn(3, 512, generator=rng) * 0.012
    desired = delta @ x.T
    args = (codes, scales, codes, delta.reshape_as(codes), x, desired)
    fitted = _fit(
        *(t.to(device) for t in args), 0.1, torch.tensor(100.0, device=device), method
    )
    # Materialize the full operator from scale offsets to decoded weights.
    reference = []
    for i, q in enumerate(codes.double()):
        linear = torch.block_diag(*q.unbind()).T
        design = x.double() @ linear
        penalty = 0.1 * design.square().sum() / design.size(1)
        a = [design, penalty.sqrt() * torch.eye(4, dtype=torch.double)]
        b = [desired[i].double(), torch.zeros(4, dtype=torch.double)]
        if method == "balanced_scales":
            ratio = desired.double().norm() / delta.double().norm()
            a.append(ratio * linear)
            b.append(ratio * delta[i].double())
        reference.append(torch.linalg.lstsq(torch.cat(a), torch.cat(b)).solution)
    expected = torch.stack(reference)
    assert (expected[..., None] * codes).norm() < delta.norm()
    assert torch.equal(fitted.cpu(), (1 + expected).half())


def test_adaptive_step_matches_dense_weight_metric_line_search():
    from lucid2.modifiers.shared_subspace_steering.adaptive_ptq import fit_scales

    rng = torch.Generator().manual_seed(450)
    q = torch.randint(-1, 2, (2, 3, 128), generator=rng).float()
    q[:, 0, 6:] = 0
    s = torch.ones(2, 3)
    s[:, 2] = 0
    x = torch.randn(7, 384, generator=rng)
    goal = torch.randn(7, 2, generator=rng) * 0.1
    updated, _, gain = fit_scales(q, s, x, goal, x, goal, replay=1)
    expected = s.double()
    for i, codes in enumerate(q.double()):
        # Normalize the two visible block directions in weight space, leaving
        # the third block frozen. Minimize along the projected dense gradient.
        basis = torch.nn.functional.normalize(
            torch.block_diag(*codes.unbind())[:2], dim=1
        )
        gradient = goal[:, i].double() @ x.double()
        direction = gradient @ basis.T @ basis
        response = x.double() @ direction
        rate = torch.linalg.lstsq(response[:, None], goal[:, i].double()).solution
        expected[i, :2] += (direction @ basis.T) * rate / codes[:2].norm(dim=1)
    assert torch.equal(updated, expected.half())
    actual = ((updated.float() - s)[..., None] * q).flatten(1)
    residual = goal.double() - x.double() @ actual.double().T
    assert gain == pytest.approx(
        float(1 - residual.square().sum() / goal.double().square().sum()), abs=1e-6
    )


def test_packed_cutoff_keeps_exact_boundary_and_rejects_tiny_excess(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering.packed_projection import _round

    monkeypatch.setattr(torch, "randperm", lambda n, **kw: torch.arange(n))
    codes = torch.zeros(1, 3, 1)
    scales = torch.tensor([[1.0, 2**-13, 1.0]])
    args = codes, scales, scales[..., None], torch.tensor(1.0), 17, True
    assert _round(*args).flatten().tolist() == [1, 0, 0]
    larger = torch.nextafter(torch.tensor(1.0), torch.tensor(2.0))
    assert _round(codes, scales, scales[..., None], larger, 17, True).flatten().tolist() == [1, 1, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_packed_cuda_cutoff_replays_without_global_determinism():
    from lucid2.modifiers.shared_subspace_steering.packed_projection import _round

    generator = torch.Generator(device="cuda").manual_seed(41)
    scales = torch.rand(8192, 2, device="cuda", generator=generator).half().float()
    codes = torch.zeros(8192, 2, 128, device="cuda")
    target = scales[..., None].expand_as(codes)
    limit = target.norm() * 0.7
    args = codes, scales, target, limit, 42, True
    first = _round(*args)
    assert (first * scales[..., None]).double().norm() <= limit
    for _ in range(5):
        assert torch.equal(_round(*args), first)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU batched solve")
def test_wide_packed_scales_match_cpu_after_rounding():
    from lucid2.modifiers.shared_subspace_steering.packed_projection import _fit

    # Each group has exactly one active trit. Distinct rows and a partial
    # final batch expose ordering or truncation errors in batched solves.
    n, groups = 257, 136
    codes = torch.zeros(n, groups, 128)
    codes[:, :, 0] = 1.
    x = torch.zeros(groups, groups, 128)
    x[:, :, 0] = torch.eye(groups)
    scales = torch.ones(n, groups)
    goal = (torch.arange(n).float()[:, None] + torch.arange(groups)) / 4096

    def fit(device):
        q = codes.to(device)
        return _fit(q, scales.to(device), q, None, x.flatten(1).to(device),
                    goal.to(device), .1, torch.tensor(50., device=device), "scales").cpu()

    assert torch.equal(fit("cuda"), fit("cpu"))


def test_scale_solve_retries_only_hipblas_allocation_failure(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering.packed_projection import _solve_scales

    gram = torch.eye(3).repeat(7, 1, 1)
    rhs = torch.arange(21.).reshape(7, 3, 1)
    solve = torch.linalg.solve
    error = "HIPBLAS_STATUS_ALLOC_FAILED"

    def limited(a, b):
        if len(a) > 2:
            raise RuntimeError(error)
        return solve(a, b)

    monkeypatch.setattr(torch.linalg, "solve", limited)
    assert torch.equal(_solve_scales(gram, rhs), rhs.squeeze(-1))
    error = "unrelated solver error"
    with pytest.raises(RuntimeError, match=error):
        _solve_scales(gram, rhs)
