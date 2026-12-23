# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest

import pytest

torch = pytest.importorskip("torch")
from torch import nn

from lucid2.modifiers.shared_subspace_steering import ridge
from lucid2.modifiers.shared_subspace_steering import scan as lc


class Batch(dict):
    def to(self, device):
        return Batch({k: v.to(device) for k, v in self.items()})


class StubTok:
    def __init__(self, ids):
        self._ids = ids

    def __call__(self, texts, **kwargs):
        n = len(texts)
        return Batch(
            {
                "input_ids": self._ids[:n].clone(),
                "attention_mask": torch.ones_like(self._ids[:n]),
            }
        )


class ToyPostConv(nn.Module):
    """Linear writer -> depthwise causal conv -> residual add."""

    def __init__(self, d=16, k=4, bias=False):
        super().__init__()
        torch.manual_seed(7)
        self.embed = nn.Embedding(64, 32)
        self.writer = nn.Linear(32, d, bias=False)
        self.post = nn.Conv1d(d, d, kernel_size=k, groups=d, bias=bias, padding=k - 1)
        # causal: trim future padding
        self._k = k

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        x = self.embed(input_ids).float()
        y = self.writer(x)
        z = self.post(y.transpose(1, 2))[:, :, : y.shape[1]].transpose(1, 2)
        # residual add against the first 16 input dims
        return z + x[:, :, :16]


class ConvScanTests(unittest.TestCase):
    def _model(self, **kw):
        torch.manual_seed(0)
        m = ToyPostConv(**kw)
        m.eval()
        return m

    def test_probe_measures_last_real_token(self):
        model = self._model()
        ids = torch.randint(0, 64, (2, 13))
        # The untrimmed output length also equals the channel count.
        direction = torch.eye(16)[2]
        captured = []
        with model.post.register_forward_hook(
            lambda m, args, out: captured.append(out)
        ):
            model(ids)
        expected = captured[0][:, 2, ids.shape[1] - 1].norm().item()
        actual = lc.post_output_projection(
            model, model.post, direction, StubTok(ids), ["a", "b"]
        )
        self.assertAlmostEqual(actual, expected, places=6)

    def test_probe_failure_removes_all_hooks(self):
        model = self._model()
        tok = StubTok(torch.randint(0, 64, (2, 12)))
        calls = []

        def interrupt(m, args):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("interrupted")

        with (
            model.register_forward_pre_hook(interrupt),
            self.assertRaisesRegex(RuntimeError, "interrupted"),
        ):
            lc.probe_leak(
                model, model.writer, model.post, torch.eye(16)[0], tok, ["a", "b"]
            )
        self.assertFalse(model.writer._forward_hooks)
        self.assertFalse(model.post._forward_hooks)

    def test_dependent_taps_keep_later_independent_directions(self):
        direction = torch.ones(4) / 2
        taps = [[1.0] * 4, [1.0, 2.0, 3.0, 4.0]]
        span = ridge.build_leak_span(direction, [{"taps": taps}])
        target = direction * torch.tensor(taps[1])
        torch.testing.assert_close(span @ (span.T @ target), target)
        self.assertEqual(span.shape[1], 2)

    def test_keyword_norm_consumer(self):
        class KeywordNorm(ToyPostConv):
            def forward(self, input_ids, **kwargs):
                return self.post(input=self.writer(self.embed(input_ids)))

        model = KeywordNorm()
        model.post = nn.LayerNorm(16)
        tok = StubTok(torch.randint(0, 64, (2, 12)))
        specs, _ = lc.scan_post_ops(model, [model], {0: [model.writer]}, tok, ["a"])
        self.assertEqual(specs[0][0]["kind"], "norm")

    def test_detect_and_fix(self) -> None:
        m = self._model()
        r = torch.randn(16)
        r = r / r.norm()
        tok = StubTok(torch.randint(0, 64, (4, 12)))
        writers = {0: [m.writer]}
        specs, _post_mods = lc.scan_post_ops(m, [m], writers, tok, ["a", "b", "c", "d"])
        self.assertEqual(specs[0][0]["kind"], "depthwise_conv")
        self.assertEqual(len(specs[0][0]["taps"]), 4)
        # functional probe: plain s=1 removal still leaks through the conv
        ratio_plain = lc.probe_leak(m, m.writer, m.post, r, tok, ["a", "b"])
        self.assertGreater(ratio_plain, 0.10)
        # S-span fix kills it (verified by direct post-output projection;
        # the probe ratio is meaningless once S is removed, since plain
        # r-removal still leaks by design and the probe divides by ~0)
        S = ridge.build_leak_span(r, [specs[0][0]])
        self.assertGreaterEqual(S.shape[1], 2)  # Q + at least one tap copy
        W = m.writer.weight.detach().float()
        fixed = W - S @ (S.T @ W)
        m.writer.weight.data.copy_(fixed)
        self.assertLess(lc.post_output_projection(m, m.post, r, tok, ["a", "b"]), 1e-5)

    def test_clean_model_no_false_positive(self) -> None:
        class Plain(nn.Module):
            def __init__(self):
                super().__init__()
                torch.manual_seed(3)
                self.embed = nn.Embedding(64, 32)
                self.writer = nn.Linear(32, 16, bias=False)

            def forward(self, input_ids, attention_mask=None, use_cache=False):
                x = self.embed(input_ids).float()
                return self.writer(x) + x[:, :, :16]

        torch.manual_seed(1)
        m = Plain()
        m.eval()
        tok = StubTok(torch.randint(0, 64, (4, 12)))
        specs, _ = lc.scan_post_ops(m, [m], {0: [m.writer]}, tok, ["a", "b"])
        self.assertEqual(specs[0][0]["kind"], "clean")

    def test_scan_uses_current_checkpoint_taps(self):
        model = self._model()
        tokenizer = StubTok(torch.randint(0, 64, (2, 12)))

        def scan():
            specs, _ = lc.scan_post_ops(
                model, [model], {0: [model.writer]}, tokenizer, ["test"]
            )
            return torch.tensor(specs[0][0]["taps"])

        original = scan()
        with torch.no_grad():
            model.post.weight.add_(1)
        torch.testing.assert_close(scan(), original + 1)


def test_cached_norm_probe_matches_forward():
    torch.manual_seed(3)
    model = nn.Sequential(nn.Linear(8, 8), nn.RMSNorm(8)).bfloat16()
    model[1].weight.data.uniform_(0.2, 2.0)
    x = torch.randn(12, 3, 8).bfloat16()
    r = torch.nn.functional.normalize(torch.randn(8), dim=0)
    y = model[0](x)
    original = (model(x)[:, -1].float() @ r).norm()
    ablated = (y.float() - (y.float() @ r).unsqueeze(-1) * r).bfloat16()
    expected = (model[1](ablated)[:, -1].float() @ r).norm() / original
    actual = lc.probe_norm_outputs(model[1], y[:, -1], r)
    torch.testing.assert_close(torch.tensor(actual), expected)


def test_ridge_cache_matches_direct_formula_across_trials():
    torch.manual_seed(22)
    w = torch.randn(8, 12)
    good, bad = torch.randn(10, 12), torch.randn(7, 12)
    span = torch.eye(8)[:, :2]
    target = torch.eye(8)[3]
    stats = ridge.prepare_s_ridge(w, span, good, bad, target)
    for gamma, fraction, preserve in [(0.5, 0.25, 1.0), (0.6, 0.5, 0.7)]:
        mg, mb = good.square().mean(0), bad.square().mean(0)
        rho = mb / (mb + preserve * mg + 1e-8)
        strength = w[:2].norm(dim=0)
        ids = (mb.sqrt() * strength).topk(round(fraction * 12)).indices
        expected = w.clone()
        expected[:2] -= rho * w[:2]
        expected[3, ids] += gamma * rho[ids] * strength[ids]
        expected *= w.norm(dim=0) / expected.norm(dim=0)
        actual, _ = ridge.apply_prepared_ridge(w, stats, gamma, fraction, preserve)
        torch.testing.assert_close(actual, expected)


from types import SimpleNamespace as NS

from torch import nn

from lucid2.modifiers.shared_subspace_steering import properties as props
from lucid2.modifiers.shared_subspace_steering.engine import inventory


def test_mixed_properties():
    a, b, d, r = [nn.Linear(3, 2) for _ in range(4)]
    gate = nn.Linear(2, 1)
    layers = [
        NS(conv=NS(out_proj=a), mlp=NS(down_proj=d, shared_expert_gate=gate)),
        NS(self_attn=NS(o_proj=b)),
    ]
    model = NS(
        model=NS(config=NS(model_type="qwen4")),
        parallel_streams=True,
        get_layers=lambda: layers,
    )
    model.writers = {i: ws[0] for i, ws in inventory(layers).items()}
    assert model.writers == {0: a, 1: b}
    assert not props.parallel(model)
    assert props.feed_forward(layers[0], a).gate is None
    assert props.feed_forward(layers[1], b) is None
    layer = layers[1]
    layer.mlp = NS(
        shared_experts=NS(down_proj=d),
        shared_expert_gate=gate,
        routed_output=r,
        gate=nn.Linear(2, 3),
    )
    assert props.feed_forward(layer, b) == props.FeedForward(d, gate, r)
    layer.attn_hyper_connection = nn.Identity()
    with pytest.raises(ValueError, match="Mixed"):
        props.parallel(model)
    layer.mlp_hyper_connection = nn.Identity()
    layer.mlp_hyper_connection.input_mix_weight_up = nn.Identity()
    layer.mlp_hyper_connection.hc_norm = nn.RMSNorm(2)
    layer.mlp.routed_output = d
    with pytest.raises(ValueError, match="independent"):
        props.feed_forward(layer, b)


@pytest.mark.parametrize("method", ["translation", "covariance", "quantile"])
def test_distribution_targets(method):
    from lucid2.modifiers.shared_subspace_steering.geometry import transport_targets

    x = torch.tensor(
        [[1.0, 0.0], [2.0, 4.0], [3.0, -2.0], [5.0, 3.0]], dtype=torch.double
    )
    y = torch.tensor(
        [[6.0, 9.0], [2.0, 0.0], [4.0, 3.0], [5.0, 6.0]], dtype=torch.double
    )
    z = x + transport_targets(y, x, method)
    torch.testing.assert_close(z.mean(0), y.mean(0))
    if method == "translation":
        torch.testing.assert_close(z - z.mean(0), x - x.mean(0))
    elif method == "covariance":
        torch.testing.assert_close(z.T @ z, y.T @ y)
    else:
        torch.testing.assert_close(z.sort(0).values, y.sort(0).values)
        assert torch.equal(z.argsort(0), x.argsort(0))
    singular = torch.ones_like(x)
    out = transport_targets(y, singular, method)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out[0], out[-1])


def test_excess_transport_does_not_expand_low_variance_axes():
    from lucid2.modifiers.shared_subspace_steering.geometry import transport_targets

    x = torch.tensor([[2.0, 1.0], [2.0, -1.0], [-2.0, 1.0], [-2.0, -1.0]])
    y = x * torch.tensor([0.5, 2.0]) + 3
    z = x + transport_targets(y, x, "excess")
    torch.testing.assert_close(z[:, 0], y[:, 0])
    torch.testing.assert_close(z[:, 1], x[:, 1] + 3)
    torch.testing.assert_close(transport_targets(x, x, "excess"), torch.zeros_like(x))


from lucid2.modifiers.shared_subspace_steering.projection import (
    InputProjection,
    projected_fit,
)


def test_projection_preserves_span_and_rejects_full_rank():
    guard = torch.tensor([[1.0, 2.0, 0.0], [2.0, 4.0, 0.0]])
    project = InputProjection(guard)
    assert len(project.axes) == 1
    inputs = torch.eye(3)
    for extra in (None, inputs[:1]):
        y = torch.tensor([[0.0], [0.0], [1.0]])
        w = projected_fit(project, inputs[:2], inputs[2:], y, 0.1, extra)
        assert w[0, 2] > 0
        torch.testing.assert_close(guard @ w.T, torch.zeros(2, 1))
        torch.testing.assert_close(w, project(w))
    with pytest.raises(ValueError, match="No unprotected"):
        InputProjection(torch.eye(3))


def test_pointwise_norm_requires_token_local_shape():
    from lucid2.modifiers.shared_subspace_steering.scan import pointwise_norm

    class CustomRMSNorm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(4))
            self.variance_epsilon = 1e-6

        def forward(self, value):
            return value

    class GatedRMSNorm(CustomRMSNorm):
        def forward(self, value, gate):
            return value * gate

    class ResidualNorm(torch.nn.RMSNorm):
        def forward(self, value, residual=None):
            return super().forward(value)

    class VariadicRMSNorm(CustomRMSNorm):
        def forward(self, *inputs):
            return inputs[0] * inputs[1]

    assert not pointwise_norm(VariadicRMSNorm(), 4)
    assert not pointwise_norm(GatedRMSNorm(), 4)
    assert not pointwise_norm(ResidualNorm(4), 4)
    assert pointwise_norm(CustomRMSNorm(), 4)
    assert pointwise_norm(torch.nn.LayerNorm(4), 4)
    assert not pointwise_norm(torch.nn.LayerNorm([2, 4]), 4)
    assert not pointwise_norm(torch.nn.BatchNorm1d(4), 4)


def test_legacy_decoder_keeps_generation_cache(monkeypatch):
    pytest.importorskip("transformers")
    from lucid2.modifiers.shared_subspace_steering import custom_code

    class Legacy(torch.nn.Module):
        def forward(self, past_key_values=None, **kwargs):
            return (past_key_values or ()) + (1,)

    class Native(torch.nn.Module):
        def forward(self, cache=None, **kwargs):
            return cache

    monkeypatch.setattr(
        custom_code, "CausalLMOutputWithPast", NS(__dataclass_fields__={"cache": None})
    )
    model = Legacy()
    custom_code._adapt_generation_cache(model)
    cache = model()
    assert model(cache=cache) == (1, 1)
    assert model(past_key_values=cache) == (1, 1)
    with pytest.raises(ValueError, match="both"):
        model(cache=cache, past_key_values=cache)
    native = Native()
    custom_code._adapt_generation_cache(native)
    assert native(cache=cache) is cache


def test_joint_allocation_matches_primal_and_tracks_writer_changes():
    from lucid2.modifiers.shared_subspace_steering.streams import (
        allocation,
        stream_basis,
    )

    mix = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.1, 1.0]], dtype=torch.double)
    step = torch.tensor([1.0, 3.0, 2.0], dtype=torch.double)
    power = step.square() / step.square().mean() + 0.1
    primal = torch.linalg.solve(mix @ mix.T + 0.1 * torch.diag(1 / power), mix)
    torch.testing.assert_close(allocation(mix, step), primal)
    assert primal[1, 0] > primal[0, 0]
    batched = allocation(torch.stack([mix, mix]), torch.stack([step, step * 3]))
    torch.testing.assert_close(batched, primal.expand(2, -1, -1))
    assert torch.isfinite(allocation(mix * 0, step * 0)).all()
    contrast = torch.tensor(
        [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, -2.0, 0.0]]
    )
    axes = stream_basis(contrast, 4)
    assert axes.shape == (3, 2)
    torch.testing.assert_close(contrast @ axes @ axes.T, contrast)
    torch.testing.assert_close(axes.T @ axes, torch.eye(2))


def test_local_decoder_shared_batch_and_generation():
    from lucid2.modifiers.shared_subspace_steering.local import Local

    class Tokenizer:
        eos_token_id = 3
        pad_token_id = 0
        calls = 0

        def apply_chat_template(self, messages, **kw):
            assert not kw["enable_thinking"]
            return messages[-1]["content"]

        def __call__(self, texts, **kw):
            self.calls += 1
            return {"input_ids": torch.ones(len(texts), 2, dtype=torch.long)}

        def batch_decode(self, ids, **kw):
            return ["done"] * len(ids)

    class Decoder:
        device = "cpu"
        generation_config = NS(eos_token_id=3)

        def __call__(self, input_ids, **kw):
            return NS(logits=torch.ones(len(input_ids), 1, 4))

        def generate(self, input_ids, **kw):
            assert kw["eos_token_id"] in (3, [3, 0])
            return torch.nn.functional.pad(input_ids, (0, 1), value=3)

    local = Local(
        NS(batch_size=1),
        model_path="local",
        temperature=1,
        top_p=1,
        loader=lambda path: (Decoder(), Tokenizer()),
        max_tokens=1,
        template_options={"enable_thinking": False},
    )
    prompts = [NS(system="", user="a"), NS(system="", user="b")]
    assert local.get_logits_batched(prompts).shape == (2, 4)
    assert local.get_responses_batched(prompts) == ["done", "done"]
    assert local.lengths == [0, 0]  # Both draws ended immediately at EOS.
    assert local.draw(prompts[:1], 0, 1).tolist() == [[3]]
    assert local.tokenizer.calls == 2


@pytest.mark.parametrize(
    "layout", ["attn_hyper_connection", "attn_hc", "self_attn_raon_mhc"]
)
def test_stream_edit_and_rollback(layout):
    from lucid2.modifiers.shared_subspace_steering.engine import Session
    from lucid2.search.schedule import locations

    class Connection(nn.Module):
        def forward(self, x):
            mix = x.new_tensor([1.0, -1.0]).expand(*x.shape[:2], 2)
            if layout == "attn_hc":
                return mix, x
            if layout == "attn_hyper_connection":
                return x, x, mix
            return x, mix, x

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            setattr(self, layout, Connection())
            self.self_attn = nn.Module()
            self.self_attn.o_proj = nn.Linear(4, 4, bias=False)

        def forward(self, x):
            getattr(self, layout)(x)
            y = self.self_attn.o_proj(x)
            return torch.stack([y, -y], dim=2)

    raw = nn.Module()
    raw.config = NS(hc_count=2)
    raw.layers = nn.ModuleList([Block()])

    def logits(rows):
        x = torch.tensor([float(p.user) for p in rows]).view(-1, 1, 1)
        return raw.layers[0](x.expand(-1, 8, 4))

    local = NS(
        model=raw,
        settings=NS(system_prompt=""),
        get_layers=lambda: raw.layers,
        get_logits=logits,
        batch_size=3,
    )
    session = Session(local, ["1", "2"], ["5", "6"])
    plan = list(locations(session))
    (p,) = [p for p in plan if p["fit"] == "regression"]
    assert {p["fit"] for p in plan} == {"regression", "oblique", "principal"}
    w = raw.layers[0].self_attn.o_proj.weight
    stock = w.detach().clone()
    digest = session.apply(p)
    assert digest and not torch.equal(w, stock)
    session.restore()
    assert torch.equal(w, stock)
    local.batch = lambda rows: {"attention_mask": torch.ones(len(rows), 8)}
    guarded = Session(local, ["1", "2"], ["5", "6"])
    assert guarded.guards[0, 0][:, 0].tolist() == [1, 2, 5, 6]
    local.batch = lambda rows: {
        "attention_mask": torch.tensor([[int(r.user != "6")] + [1] * 7 for r in rows])
    }
    assert not Session(local, ["1", "2"], ["5", "6"]).guards
    local.settings.sparrow = True
    local.settings.reasoning_calibration = False
    local.batch = lambda rows: {
        "attention_mask": torch.ones(len(rows), 8),
        "input_ids": torch.tensor([int(r.user) for r in rows])[:, None].expand(-1, 8),
    }
    token_fit = Session(local, ["1", "2"], ["5", "6"])
    (p,) = [p for p in locations(token_fit) if p["fit"] == "sparrow"]
    assert token_fit.apply(p)
    assert token_fit.sparrow_stats["positions"] == 32
    token_fit.restore()
    assert torch.equal(w, stock)
    raw.config.hc_count = 3
    with pytest.raises(ValueError, match="stream count"):
        Session(local, ["1", "2"], ["5", "6"])
    assert all(not m._forward_hooks for m in raw.modules())


def test_scaled_displacement_matches_direct_reduced_rank_regression():
    from lucid2.modifiers.shared_subspace_steering.streams import StreamFit

    gen = torch.Generator().manual_seed(11)
    x = torch.randn(9, 2, 6, generator=gen, dtype=torch.double)
    x[:, :, 0] = 0
    y = torch.randn(5, 3, 4, generator=gen, dtype=torch.double)
    fit = StreamFit.__new__(StreamFit)
    fit.scaled = {}
    fit.displacements = y
    fit.fit_scaled_inputs(0, x, 4, 0.2)
    mix = torch.tensor([0.5, 1.0, -0.2], dtype=torch.double)
    flat = x.flatten(0, 1)
    rms = flat.square().mean(0).sqrt()
    rms = rms.clamp_min(0.1 * rms.square().mean().sqrt())
    target = x.new_zeros(18, 4)
    target[8::2] = mix @ y
    weights = torch.tensor([0.5 / 8] * 8 + [0.5 / 10] * 10, dtype=torch.double).sqrt()[
        :, None
    ]
    X = flat / rms * weights
    Y = target * weights
    reg = 0.2 * X.square().sum() / len(X)
    gram = X.T @ X + reg * torch.eye(6, dtype=X.dtype)
    b = torch.linalg.solve(gram, X.T @ Y)
    for rank in (1, 2, 4):
        v = torch.linalg.eigh(Y[:, :rank].T @ X @ b[:, :rank]).eigenvectors[:, -1:]
        expected = (b[:, :rank] @ v @ v.T / rms[:, None]).T
        actual = fit.displaced(0, NS(rank=rank, ridge=0.2), mix)
        torch.testing.assert_close(actual, expected.float())


@pytest.mark.parametrize(
    "mode", ["gate", "scaled_gate", "scaled_displacement", "displacement"]
)
def test_guard_fit_and_held_out_responses(mode):
    from lucid2.modifiers.shared_subspace_steering.streams import stream_coefficients

    x = torch.eye(6)[:4]
    guard = torch.eye(6)[[4, 5, 4, 5]]
    target = torch.tensor([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
    p = {"input_fit": mode, "ridge": 0.2, "preservation": "projected"}
    coeff = stream_coefficients(x, target, 2, p, guard)
    assert not (guard @ coeff.T).count_nonzero()
    assert not (x[:2] @ coeff.T).count_nonzero()
    assert (x[2:] @ coeff.T > 0).all()
    torch.testing.assert_close(coeff, stream_coefficients(x, target, 2, p, guard))


def test_stream_screen_compares_joint_writes_on_held_out_rows():
    from lucid2.modifiers.shared_subspace_steering.engine import Session

    session = Session.__new__(Session)
    session.good = session.bad = list(range(6))
    session.writers = {0: None, 1: None}
    session.g = {i: torch.zeros(6, 2, 3) for i in session.writers}
    session.b = {i: torch.ones(6, 2, 3) for i in session.writers}
    session.injection = {i: torch.ones(12, 2) for i in session.writers}
    x = torch.cat([torch.zeros(6, 3), torch.ones(6, 3)])
    session.x = {(0, 0): x.clone(), (1, 0): x.clone()}
    session.x[0, 0][-2:] *= -1
    session.windows = [(1, [0]), (1, [1])]
    session.screen()
    assert session.windows == [(1, [1]), (1, [0])]


def test_guard_does_not_expand_reference_span(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import projection, streams

    x = torch.eye(4)

    def protect(rows, coeff, basis):
        torch.testing.assert_close(rows, x[:2])
        return coeff, None

    monkeypatch.setattr(projection, "adaptive_protect", protect)
    streams.stream_coefficients(
        x,
        x,
        2,
        {"input_fit": "displacement", "ridge": 0.2, "preservation": "adaptive"},
        x,
    )


@pytest.mark.parametrize("orientation", ["projection", "contrast", "unsigned"])
def test_ridge_invariant_to_span_rotation_and_column_permutation(orientation):
    torch.manual_seed(15)
    w, g, b = torch.randn(8, 12), torch.randn(10, 12), torch.randn(7, 12)
    s = torch.eye(8)[:, :2]
    t = torch.eye(8)[3]

    def edit(span, perm):
        stats = ridge.prepare_s_ridge(
            w[:, perm],
            span,
            g[:, perm],
            b[:, perm],
            t,
            direction=s[:, 0],
            orientation=orientation,
            ranking="efficiency",
        )
        signs = {
            "unsigned": torch.ones(12),
            "projection": w[0].sign(),
            "contrast": (b.mean(0) - g.mean(0)).sign(),
        }
        torch.testing.assert_close(stats.orientation, signs[orientation][perm])
        actual, _ = ridge.apply_prepared_ridge(w[:, perm], stats, 0.55, 0.25, 0.7)
        return actual[:, perm.argsort()]

    result = edit(s, torch.arange(12))
    torch.testing.assert_close(result, edit(-s.flip(1), torch.randperm(12)))
    torch.testing.assert_close(result.norm(dim=0), w.norm(dim=0))


def test_zero_and_tiny_columns():
    weight = torch.eye(4)
    weight[:, 0] = 0
    weight[:, 1] *= 1e-10
    stats = ridge.prepare_s_ridge(
        weight, torch.eye(4), torch.zeros(4, 4), torch.eye(4), torch.ones(4)
    )
    result, _ = ridge.apply_prepared_ridge(weight, stats, 0.5, 1.0, 0.0)
    assert torch.isfinite(result).all()
    torch.testing.assert_close(
        result.norm(dim=0), weight.norm(dim=0), atol=1e-15, rtol=1e-5
    )


def test_single_token_filter():
    from lucid2.modifiers.shared_subspace_steering.targets import token_ids

    def tokenize(word, **kwargs):
        return {"input_ids": [1, 2] if word == "split" else [3]}

    assert token_ids(tokenize, ["split", "whole"], single_token_only=True) == [3]
    assert token_ids(tokenize, ["split", "whole"]) == [1, 3]


def test_dependent_gradient_constraints_leave_unrelated_axes_intact():
    from lucid2.modifiers.shared_subspace_steering.targets import (
        _joint_basis,
        harmlessness_basis,
        project_out_subspace,
    )

    x = torch.eye(4)
    samples = torch.stack([x[0], x[0], -x[0], -x[0]])[:, None]
    harmless = harmlessness_basis(samples, 3)[0].T
    basis = _joint_basis(x[0], harmless, "cpu")
    assert basis.shape == (4, 1)
    torch.testing.assert_close(
        project_out_subspace(x, basis), torch.diag(torch.tensor([0.0, 1.0, 1.0, 1.0]))
    )


@pytest.mark.parametrize("fused", [False, True])
def test_scan_distinguishes_token_local_and_fused_norm(monkeypatch, fused):
    class OptionalResidualNorm(nn.LayerNorm):
        def forward(self, x, residual=None):
            return super().forward(x if residual is None else x + residual)

    class Decoder(ToyPostConv):
        def forward(self, input_ids, **kwargs):
            return self.post(self.writer(self.embed(input_ids)))

    model = Decoder()
    model.post = (OptionalResidualNorm if fused else nn.LayerNorm)(16)
    tok = StubTok(torch.randint(0, 64, (2, 12)))
    monkeypatch.setattr(lc, "render_prefill_texts", lambda *args: ["", ""])
    direction = torch.nn.functional.normalize(torch.randn(16), dim=0)
    specs = lc.measure(
        model, [model], {0: [model.writer]}, tok, [], "", {1: direction}, {}
    )
    spec = specs[0][0]
    assert spec["kind"] == "norm" and spec["pointwise"] == (not fused)
    assert torch.isfinite(torch.tensor(spec["probed_ratio"]))
