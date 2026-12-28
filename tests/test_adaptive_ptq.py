# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
import pytest
import torch

from lucid2.modifiers.shared_subspace_steering.adaptive_ptq import (
    allocate,
    conditional,
    fit_scales,
    redirect,
    refine_attention,
    remaining,
)


def test_fit_replays_and_rejects_probe_regression():
    codes = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])
    scales = torch.tensor([[1.0, 1.0, 0.0]])
    x = torch.eye(6)[:4]
    target = torch.tensor([[0.05], [0.0], [0.0], [-0.02]])
    d, steps, gain = fit_scales(codes, scales, x, target, x, target)
    assert steps and gain > 0.99 and d[0, 2] == 0
    assert torch.equal(d, fit_scales(codes, scales, x, target, x, -target, steps)[0])
    assert fit_scales(codes, scales, x, target, x, -target)[1] == 0
    d = fit_scales(codes, scales, x, target * 100, x, target * 100)[0]
    assert (d - scales).norm() <= 0.1 * scales.norm()


def test_allocation_and_propagated_error():
    a = allocate({1: 3.0, 2: 4.0}, {1: 0.0, 2: 0.8})
    assert a == {1: 0.0, 2: 5.0}
    assert allocate({1: 3.0}, {1: 0.0}) == {1: 0.0}
    live = torch.tensor([[2.0, 3.0]])
    assert torch.equal(
        remaining(torch.ones_like(live), live, live * 0), torch.tensor([[-1.0, -2.0]])
    )


def test_cluster_and_redirect():
    bad = torch.tensor([[1.0, 2.0], [1.0, 2.0], [1.0, -2.0], [1.0, -2.0]])
    good = torch.zeros_like(bad)
    axis = torch.tensor([[1.0], [0.0]])
    extra = conditional(good, bad, axis)
    assert torch.allclose(extra, -bad * torch.tensor([0.0, 1.0]))
    assert conditional(good, good, axis) is None
    y = torch.cat([good, bad])
    update = redirect(y, 4, -axis[:, 0])
    assert torch.equal(update[:4], good)
    assert (update[4:, 0] < 0).all()
    assert redirect(y * 0, 4, axis[:, 0]) is None


def test_transport_uses_new_packed_prefix_and_removes_hooks():
    from types import SimpleNamespace

    from lucid2.modifiers.shared_subspace_steering.adaptive_ptq import Transport

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.writer = torch.nn.Linear(1, 1, bias=False)
            self.writer.weight.data.fill_(1)

        def forward(self, x, angles, batch):
            return x + self.writer(x)

    model = SimpleNamespace(
        layers=[Block(), Block(), Block()],
        rope_freq=torch.ones(1),
        embed_tokens=lambda ids: ids.float()[:, None],
    )
    local = SimpleNamespace(model=model, sequences=lambda rows: rows)
    stream = Transport(local, [torch.tensor([1, 2]), torch.tensor([3])])
    _, exits = stream.measure(0, model.layers[0].writer)
    assert exits.tolist() == [[4.0], [6.0]]
    model.layers[0].writer.weight.data.fill_(2)
    inputs, exits = stream.measure(2, model.layers[2].writer)
    assert inputs.tolist() == [[12.0], [18.0]]
    assert exits.tolist() == [[24.0], [36.0]]
    assert all(not block.writer._forward_pre_hooks for block in model.layers)


def test_packed_window_stock_and_replay(monkeypatch):
    import sys
    from types import SimpleNamespace

    import numpy as np

    from lucid2.modifiers.shared_subspace_steering import ptq
    from lucid2.search.replay import replay

    class Matrix:
        signs = torch.ones(1)
        rows = 2
        packed = None
        rotate = staticmethod(lambda x: x)

    name = ptq.writer_names(0, 1)[0]
    original = np.full((2, 2, 28), 17, dtype=np.uint8)

    def unpack(blocks):
        return np.ones((2, 2, 1), dtype=np.int8), np.ones((2, 2), dtype=np.float16)

    def pack(codes, scales):
        out = np.zeros_like(original)
        out[..., 26:] = scales.view(np.uint8).reshape(2, 2, 2)
        return out

    monkeypatch.setitem(
        sys.modules, "bonsai_trainer.codec", SimpleNamespace(pack=pack, unpack=unpack)
    )
    source = SimpleNamespace(
        tensors={name: original},
        blocks=lambda x: x,
        meta={"qwen35.full_attention_interval": 1},
    )
    session = ptq.PackedSession.__new__(ptq.PackedSession)
    session.local = SimpleNamespace(
        model=SimpleNamespace(source=source, layers=[SimpleNamespace(full=True)])
    )
    matrix = Matrix()
    session.writers = {0: ptq._Writer(matrix)}
    session.local.branches = {(0, 0): session.writers[0]}
    session.good = session.bad = ("a", "b", "c")
    session.original, session.changes, session.injection = {}, {}, {}
    session.g = {0: torch.zeros(3, 2)}
    session.b = {0: torch.tensor([[1.0, 0.0]] * 3)}
    session.x = {(0, 0): torch.cat([session.g[0], session.b[0]])}
    session.writes = {0: session.x[0, 0]}
    for method in ("iterative", "attention_redirect", "adaptive_budget"):
        params = {
            "projection": method,
            "normalize": method != "attention_redirect",
            "independent": True,
            "source": 0,
            "writers": [[0, 0]],
            "fit": "regression",
            "rank": 1,
            "strength": 0.05,
            "ridge": 1.0,
        }
        digest = session.apply(params)
        assert digest
        if params["normalize"]:
            assert session.writer_stats[name]["stable_rank"] == pytest.approx(1)
        assert torch.all(matrix.packed[..., :26] == 17)
        record = session.projection_stats
        session.restore()
        assert matrix.packed is None and not session.changes
        assert (
            replay(session, {"parameters": params, "encoded_projections": record})
            == digest
        )
        session.restore()


def test_attention_columns_use_fit_gain_and_resist_reference_drift():
    x = torch.tensor([[0.0, 1.0], [0.0, -1.0], [1.0, 1.0], [1.0, -1.0]])
    request = torch.tensor([[0.0, 0.0], [0.0, 0.0], [1.0, -1.0], [1.0, -1.0]])
    result = refine_attention(x, request, 2, 0.01)
    assert result[:2].norm() == 0
    assert (result - request).norm() < 0.1
    assert refine_attention(x * 0, request, 2, 0.01) is None
    assert refine_attention(x, request * 0, 2, 0.01) is None


def test_adaptive_rejects_too_few_rows_and_bad_replay():
    from types import SimpleNamespace

    from lucid2.modifiers.shared_subspace_steering.adaptive_ptq import AdaptiveWindow
    from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit

    with pytest.raises(IneligibleFit, match="Insufficient"):
        AdaptiveWindow(
            SimpleNamespace(good=["a", "b"], bad=["c", "d"]),
            {"projection": "iterative"},
        )
    x = torch.ones(2, 1)
    with pytest.raises(ValueError, match="step count"):
        fit_scales(torch.ones(1, 1, 1), torch.ones(1, 1), x, x, x, x, 3)


def test_rounded_feedback_reduces_error_after_first_step():
    codes = torch.ones(1, 2, 1)
    scales = torch.ones(1, 2)
    train = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    goal = torch.tensor([[0.03], [-0.02]])
    _, _, first = fit_scales(codes, scales, train, goal, train, goal, 1)
    final, steps, gain = fit_scales(codes, scales, train, goal, train, goal)
    assert steps > 1 and gain > first
    assert final.dtype == torch.float16
    assert torch.equal(
        final, fit_scales(codes, scales, train, goal, train, goal, steps)[0]
    )


def test_attention_needs_a_measured_full_writer():
    from types import SimpleNamespace

    from lucid2.modifiers.shared_subspace_steering.adaptive_ptq import AdaptiveWindow
    from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit

    with pytest.raises(IneligibleFit, match="No full attention"):
        AdaptiveWindow(
            SimpleNamespace(writes={1: True}),
            {"projection": "attention_redirect", "writers": [[0, 0]]},
        )


def test_adaptive_options_interleave_existing_methods_and_require_calibration():
    from lucid2.modifiers.shared_subspace_steering import ptq

    existing = ptq.projection_methods(8)
    expanded = ptq.search_projections(8, attention=True)
    assert expanded[:2] == (existing[0], "iterative")
    assert tuple(m for m in expanded if m in existing) == existing
    assert set(expanded) == set(existing).union(ptq.adaptive_ptq.METHODS)
    assert "attention_redirect" not in ptq.search_projections(8, attention=False)
    assert ptq.search_projections(2, attention=True) == ptq.projection_methods(2)


def test_adaptive_limit_changes_deployed_norm_when_request_saturates():
    codes = torch.ones(1, 1, 1)
    scales = torch.ones(1, 1)
    x = torch.ones(1, 1)
    target = 10 * x

    def norm(share, cap=.1):
        d, steps, _ = fit_scales(codes, scales, x, target, x, target, share=share, cap=cap)
        replay = fit_scales(codes, scales, x, target, x, target, steps, share=share, cap=cap)[0]
        assert torch.equal(d, replay)
        return (d - scales).norm()

    assert .149 < norm(1.0, .15) <= .15
    assert norm(1.0) > 0.099
    assert 0.049 < norm(0.5) <= 0.05
    assert norm(0.0) == 0.0
    with pytest.raises(ValueError, match="distortion share"):
        norm(1.1)


def test_packed_joint_discovery_reasoning_and_replay(monkeypatch):
    import sys
    from types import SimpleNamespace as NS

    import numpy as np
    from lucid2.modifiers.shared_subspace_steering import ptq
    from lucid2.search.schedule import locations
    from lucid2.search.replay import replay

    class Matrix(torch.nn.Module):
        rows = 128
        signs = torch.ones(1)
        packed = None
        rotate = staticmethod(lambda x: x)

        def forward(self, x):
            return x * 0.25

    class Block(torch.nn.Module):
        full = True

        def __init__(self):
            super().__init__()
            self.attn_output, self.ffn_down = Matrix(), Matrix()

        def forward(self, x):
            x = x + self.attn_output(x)
            return x + self.ffn_down(x)

    class Tokenizer:
        chat_template = "enable_thinking"

        def apply_chat_template(self, messages, enable_thinking, **kwargs):
            return messages[-1]["content"] + str(int(enable_thinking))

        def encode(self, text, **kwargs):
            return [int(text)]

    block = Block()
    names = ptq.writer_names(0, 1)
    source = NS(
        tensors=dict.fromkeys(names),
        blocks=lambda t: None,
        meta={"qwen35.full_attention_interval": 1},
    )
    model = NS(
        layers=[block], final_norm=torch.ones(2), source=source, spec=NS(context=100)
    )
    settings = NS(system_prompt="", seed=4, max_tokens=1, joint_writers=True)
    local = ptq._Bonsai(settings, model, Tokenizer())

    def forward(rows):
        token = local.sequences(rows)[0].float()
        return block(torch.stack([token, 1 + token % 2], 1).repeat(1, 64))

    local.get_logits = forward
    monkeypatch.setattr(
        ptq.PackedSession, "discover", lambda s: setattr(s, "windows", [(0, [0])])
    )
    session = ptq.PackedSession(local, ["1", "2", "3"], ["4", "5", "6"])
    assert set(session.joint) == {(0, 0), (0, 1)}
    assert list(session.modes) == ["thinking"]
    assert local.sequences([ptq.Prompt("", "1")])[0].item() == 10
    p = next(
        p for p in locations(session) if p["fit"] == "joint" and p["branches"] == "all"
    )
    p.update(protection=0, strength=0.04, projection="bounded_scales")

    def unpack(blocks):
        return np.ones((128, 1, 128), dtype=np.int8), np.ones(
            (128, 1), dtype=np.float16
        )

    def pack(codes, scales):
        out = np.zeros((128, 1, 28), dtype=np.uint8)
        out[..., 26:] = scales.view(np.uint8).reshape(128, 1, 2)
        return out

    source.blocks = lambda t: np.zeros((128, 1, 28), dtype=np.uint8)
    monkeypatch.setitem(
        sys.modules, "bonsai_trainer.codec", NS(pack=pack, unpack=unpack)
    )
    local.tokenizer.eos_token_id = 7
    local.tokenizer.pad_token_id = 0
    captured = []

    def capture(*args):
        captured.append(True)
        return {0: torch.eye(128)[:1]}

    monkeypatch.setattr(local, "continuation_inputs", capture)
    reg = next(q for q in locations(session) if q["fit"] == "regression")
    assert reg["continuation_protection"] == 0.
    for method in ("bounded_scales", "iterative"):
        recipe = dict(reg, projection=method, continuation_protection=1.)
        edited = session.apply(recipe)
        if method == "bounded_scales":
            assert edited
        stats = session.projection_stats
        session.restore()
        assert replay(session, {"parameters": recipe, "encoded_projections": stats}) == edited
        session.restore()
        assert block.attn_output.packed is None
    assert len(captured) == 1
    with pytest.raises(ValueError, match="bypasses regression"):
        session.apply(dict(recipe, projection="attention_redirect"))
    digest = session.apply(p)
    assert digest and set(session.changes) == set(names)
    record = session.projection_stats
    session.restore()
    assert block.attn_output.packed is None and block.ffn_down.packed is None
    assert replay(session, {"parameters": p, "encoded_projections": record}) == digest
    session.restore()
    # Exercise actual joint encoders, including carry across branches. A
    # rounded-away proposal must restore stock just like a scored edit.
    for method in ptq.projection_methods(3):
        candidate = dict(p, projection=method)
        digest = session.apply(candidate)
        record = session.projection_stats
        session.restore()
        assert replay(session, {"parameters": candidate, "encoded_projections": record}) == digest, method
        session.restore()
        assert block.attn_output.packed is None and block.ffn_down.packed is None
    settings.sparrow = True
    token_session = ptq.PackedSession(local, ["1", "2", "3"], ["4", "5", "6"])
    candidate = next(p for p in locations(token_session) if p["fit"] == "sparrow")
    candidate.update(projection="bounded_scales", strength=0.25)
    before = candidate.copy()
    digest = token_session.apply(candidate)
    assert digest and set(token_session.changes) == {names[0]}
    assert candidate["axis_modes"] == ["thinking"]
    assert token_session.sparrow_stats["positions"] == 12
    record = token_session.projection_stats
    token_session.restore()
    assert block.attn_output.packed is None
    assert replay(token_session, {"parameters": before, "encoded_projections": record}) == digest
    token_session.restore()
    for method in ptq.projection_methods(3):
        recipe = dict(before, projection=method)
        digest = token_session.apply(recipe)
        row = {
            "parameters": recipe,
            "encoded_projections": token_session.projection_stats,
            "sparrow_stats": token_session.sparrow_stats,
        }
        token_session.restore()
        assert replay(token_session, row) == digest, method
        token_session.restore()
        assert block.attn_output.packed is None and block.ffn_down.packed is None
    from lucid2.modifiers.shared_subspace_steering import sparrow

    def inactive(*args):
        raise sparrow.InactiveWriter("Unreachable SPARROW target")

    with monkeypatch.context() as patch:
        patch.setattr(sparrow, "projection", inactive)
        assert not token_session.apply(before)
        assert token_session.writer_stats[names[0]]["site"] == [0, 0]
        assert not token_session.original and not token_session.changes
        assert block.attn_output.packed is None and block.ffn_down.packed is None
    settings.sparrow = False
    settings.reasoning_calibration = False
    plain = ptq.PackedSession(local, ["1", "2", "3"], ["4", "5", "6"])
    assert plain.joint and not plain.modes
    settings.joint_writers = False
    assert not ptq.PackedSession(local, ["1", "2", "3"], ["4", "5", "6"]).joint
    block.ffn_down = block.attn_output
    with pytest.raises(ValueError, match="Shared packed"):
        ptq._Bonsai(settings, model, Tokenizer())
