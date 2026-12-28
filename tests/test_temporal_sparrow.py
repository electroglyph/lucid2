# SPDX-License-Identifier: Apache-2.0
import pytest

torch = pytest.importorskip("torch")
from lucid2.modifiers.shared_subspace_steering import sparrow, temporal
from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit
from test_sparrow import fixture, params


class Filter(torch.nn.Module):
    def __init__(self, nonlinear=False):
        super().__init__()
        self.conv1d = torch.nn.Conv1d(4, 4, 3, groups=4, padding=2, bias=False)
        self.nonlinear = nonlinear

    def forward(self, x):
        y = (x + self.conv1d(x.transpose(1, 2))[:, :, :x.size(1)].transpose(1, 2)) / 2
        return y.square() if self.nonlinear else y


def test_response_and_rejection():
    post = Filter()
    h = temporal.response(post)
    expected = post.conv1d.weight.detach()[:, 0].T.flip(0).clone()
    expected[0] += 1
    torch.testing.assert_close(h, expected / 2)
    with pytest.raises(IneligibleFit):
        temporal.response(Filter(True))


def loop_session(monkeypatch, *, passes=3, conv=True, nonlinear=False):
    from lucid2.modifiers.shared_subspace_steering import engine

    local = fixture(monkeypatch).local
    block = local.model[0]
    if conv:
        block.filter = Filter(nonlinear)
        block.forward = lambda x: x + block.filter(block.self_attn.o_proj(x))
    with torch.no_grad():
        local.model[1].self_attn.o_proj.weight.zero_()
        local.model[1].self_attn.o_proj.weight.diagonal().fill_(.05)

    def forward(x):
        state = block(x)
        for _ in range(passes - 1):
            state = block(x - .35 * state)
        return local.model[1](state)

    local.model.forward = forward

    def measure(*args):
        if conv:
            args[-1][0, 0] = block.filter
        return {0: {0: {"kind": "depthwise_conv" if conv else "clean"}}, 1: {0: {"kind": "clean"}}}

    monkeypatch.setattr(engine.scan, "measure", measure)
    return engine.Session(local, ["3", "4", "4"], ["6", "7", "8"])


@pytest.mark.parametrize("passes,conv", [(1, True), (3, False), (3, True)])
def test_temporal_replay(monkeypatch, tmp_path, passes, conv):
    from lucid2.search.replay import replay
    s = loop_session(monkeypatch, passes=passes, conv=conv)
    assert s.sparrow_sites == (0, 1)
    p = params(s)
    assert p["temporal"] == 1
    stock = {k: v.clone() for k, v in s.local.model.state_dict().items()}
    digest = s.apply(p)
    stats = s.sparrow_stats
    assert digest and {"site": [0, 0], "visits": passes, "taps": 3 if conv else 1} in stats["temporal_writers"]
    assert len(s.original) == 2
    s.save(tmp_path)
    deployed = torch.load(tmp_path / "state", weights_only=True)
    clone = loop_session(monkeypatch, passes=passes, conv=conv)
    clone.local.model.load_state_dict(deployed)
    assert all(torch.equal(v, clone.local.model.state_dict()[k]) for k, v in s.local.model.state_dict().items())
    s.restore()
    assert all(torch.equal(v, stock[k]) for k, v in s.local.model.state_dict().items())
    s.release_caches()
    assert replay(s, dict(parameters=p, sparrow_stats=stats)) == digest
    s.restore()


def test_invalid_filter_and_history_boundaries(monkeypatch):
    s = loop_session(monkeypatch, nonlinear=True)
    assert s.sparrow_sites == (1,)
    idx, valid = temporal.history_indices(torch.tensor([3, 5]), torch.tensor([[1, 1, 1], [1, 0, 1]]), 3)
    assert valid.tolist() == [[True, False, False], [True, False, True]]
    assert idx[1, 2] == 3


def test_signed_visits_and_changed_execution(monkeypatch):
    s = loop_session(monkeypatch, conv=False)
    writer = s.writers[0][0]
    with torch.no_grad():
        writer.weight.copy_(torch.eye(4) * .1)
    axis = torch.eye(4)[:1]
    plan = sparrow._plan(s)[0]
    def reach():
        return temporal._reach(s, 0, (0, 0), plan, axis, axis, torch.ones_like(axis))
    torch.testing.assert_close(reach(), torch.tensor([.385**2, -.385, 1.]), atol=.002, rtol=.002)
    s.local.model.forward = lambda x: s.local.model[1](s.local.model[0](x))
    with pytest.raises(IneligibleFit, match="visit"):
        reach()
    assert not any(m._forward_hooks for m in s.local.model.modules())


def test_temporal_card_and_strength_cache(monkeypatch):
    from lucid2.reporting.cards import _sparrow_lines

    s = loop_session(monkeypatch)
    p = params(s)
    s.apply(p)
    lines = _sparrow_lines(p, s.sparrow_stats)
    assert any("3 visits · 3 taps" in line for line in lines)
    assert not any("Temporal fitting" in line for line in _sparrow_lines(params(fixture(monkeypatch)), None))
    s.restore()
    calls = len(s.local.calls)
    s.apply(dict(p, strength=p["strength"] / 2))
    assert len(s.local.calls) == calls
    s.restore()


def test_pointer_discovery_is_local_and_name_independent(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import scan

    s = loop_session(monkeypatch)
    model = s.local.model
    forward = model.forward
    model.forward = lambda x, use_cache: forward(x)

    class Inputs(dict):
        def to(self, device):
            return self

    def discover():
        s.specs, consumers = scan.scan_post_ops(
            model, model, s.writers, lambda *a, **kw: Inputs(x=torch.randn(2, 6, 4)), ["fixture"]
        )
        s.sparrow_paths = temporal.discover(s, s.oblique_sites, consumers)
        return sparrow.sites(s, s.oblique_sites)

    assert discover() == (0, 1)
    model.name_or_path = "renamed"
    assert discover() == (0, 1)
    model[0].filter = Filter(nonlinear=True)
    assert discover() == (1,)


def test_feedback_matches_rounded_deployment(monkeypatch):
    s = loop_session(monkeypatch)
    w = s.writers[0][0].to(torch.bfloat16).weight
    axis = torch.nn.functional.normalize(torch.randn(1, 4))
    h = temporal.response(s.local.model[0].filter)
    z = torch.randn(24, len(h), 4)
    shift = torch.randn(len(z))
    p = dict(params(s), passes=2)
    axes, factors, residual, _ = temporal.backfit(
        s, shift, torch.zeros(len(z), dtype=torch.bool), lambda _: z, p,
        {0: (axis, h, torch.ones(1))}, axis, None,
    )
    a, b, _ = sparrow.projection((axes, factors, {}), 0, w, p["strength"])
    delta = torch.addmm(w.float(), a, b).to(w).float() - w.float()
    expected = shift[:, None] * axis - ((z @ delta.T) * h).sum(1) / p["strength"]
    torch.testing.assert_close(residual, expected)


def test_removing_last_temporal_path_switches_to_regular_fit(monkeypatch):
    from types import SimpleNamespace
    from lucid2.search.sparrow_refine import _subsets
    from lucid2.search.replay import replay

    s = loop_session(monkeypatch, passes=1, conv=True)
    s.sparrow_refinement = 2
    p = params(s)
    assert p["temporal"] == 1
    moves = list(_subsets(SimpleNamespace(user_attrs={"parameters": p}), s))
    for q in moves:
        assert bool(q.get("temporal")) == ([0, 0] in q["writers"])
        digest = s.apply(q)
        assert digest
        row = dict(parameters=q, sparrow_stats=s.sparrow_stats)
        s.restore()
        s.release_caches()
        assert replay(s, row) == digest
        s.restore()


def frozen_session(monkeypatch, root, *, encoded=False):
    from functools import partial
    from safetensors.torch import save_file
    from lucid2.modifiers.shared_subspace_steering import engine
    from lucid2.modifiers.shared_subspace_steering.nvfp4_codec import Codec

    local = loop_session(monkeypatch).local
    model = local.model.bfloat16()
    forward = model.forward
    model.forward = lambda x: forward(x.bfloat16())
    weights = {f"source.{i}": block.self_attn.o_proj.weight.detach() for i, block in enumerate(model)}
    if encoded:
        weights["source.1"] = weights["source.1"].to(torch.float8_e4m3fn)
        weights["1.self_attn.o_proj.weight_scale"] = torch.ones(4, 1)
        model[1].self_attn.o_proj.weight.detach().copy_(weights["source.1"])
    weights["experts"] = torch.arange(64, dtype=torch.uint8).reshape(2, 4, 8)
    save_file(weights, root / "model.safetensors")
    codec = model.s3_codec = Codec(root)
    for i, block in enumerate(model):
        name = f"{i}.self_attn.o_proj"
        codec.storage[name] = f"source.{i}"
        codec.formats[name] = "fp8" if encoded and i == 1 else "dense"
        block.self_attn.o_proj.s3_project = partial(codec.project, name)
    return engine.Session(local, ["3", "4", "4"], ["6", "7", "8"])


def test_temporal_frozen_banks(monkeypatch, tmp_path):
    from safetensors.torch import load_file
    from lucid2.search.schedule import scheduler
    from lucid2.search.replay import replay

    s = frozen_session(monkeypatch, tmp_path)
    assert (0, 0) in s.sparrow_paths
    assert s.sparrow_protocol == 10
    plan = scheduler(s, None, 888, sparrow_trials=300)
    assert plan.sparrow_trials == 300 and plan.plan_counts["sparrow"] > 0
    p = params(s)
    assert p["temporal"] == 1
    stock = load_file(tmp_path / "model.safetensors")
    digest = s.apply(p)
    assert digest and s.sparrow_stats["temporal_writers"]
    stats = s.sparrow_stats
    s.save(tmp_path / "export")
    saved = load_file(tmp_path / "export/model.safetensors")
    assert torch.equal(saved["experts"], stock["experts"])
    assert not torch.equal(saved["source.0"], stock["source.0"])
    for i in range(2):
        assert torch.equal(saved[f"source.{i}"], s.writers[i][0].weight)
    s.restore()
    assert not s.codec.edited
    assert all(torch.equal(stock[f"source.{i}"], s.writers[i][0].weight) for i in range(2))
    assert replay(s, dict(parameters=p, sparrow_stats=stats)) == digest
    s.restore()


def test_temporal_codec_excludes_encoded_neighbor(monkeypatch, tmp_path):
    s = frozen_session(monkeypatch, tmp_path, encoded=True)
    assert (0, 0) in s.sparrow_paths
    choices = list(sparrow.locations(s))
    assert any(p.get("temporal") for p in choices)
    assert not any(p.get("temporal") and [1, 0] in p["writers"] for p in choices)
    assert any(p["writers"] == [[1, 0]] for p in choices)


def test_temporal_codec_rechecks_binding_before_edit(monkeypatch, tmp_path):
    s = frozen_session(monkeypatch, tmp_path)
    p = params(s)
    s.codec.storage["0.self_attn.o_proj"] = "source.1"
    with pytest.raises(IneligibleFit, match="native"):
        s.apply(p)
    assert not s.original and not s.codec.edited


def test_temporal_feedback_prevents_false_strength_plateau(monkeypatch):
    from types import SimpleNamespace
    from lucid2.search.schedule import saturated_fit

    session = loop_session(monkeypatch)
    p = params(session)
    # Temporal backfitting always feeds the stored update into the residual.
    p.pop("clip_feedback")
    first = session.apply(p)
    stats = session.writer_stats
    session.restore()
    session.release_caches()
    higher = dict(p, strength=2 * p["strength"])
    assert session.apply(higher) != first
    assert all(w["clipped"] for row in (stats, session.writer_stats) for w in row.values())
    session.restore()
    prior = SimpleNamespace(user_attrs=dict(parameters=p, writer_stats=stats))
    assert not saturated_fit(higher, [prior])
