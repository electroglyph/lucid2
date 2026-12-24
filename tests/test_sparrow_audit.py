# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest
import test_sparrow as fixtures
from test_sparrow_transfer import Experts, Gated, Renamed

torch = pytest.importorskip("torch")
from torch import nn
from lucid2.modifiers.shared_subspace_steering import sparrow, temporal
from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit


@pytest.mark.parametrize("fault", ["permutation", "unused"])
def test_gate_requires_token_alignment_and_causal_scaling(monkeypatch, fault):
    def forward(self, x):
        y = self.shared_expert.down_proj(x)
        gate = self.shared_expert_gate(x).sigmoid()
        if fault == "permutation":
            return y.flip(1) * gate
        return y * .5

    monkeypatch.setattr(Experts, "forward", forward)
    monkeypatch.setattr(fixtures, "Block", Gated)
    if fault == "unused":
        init = Experts.__init__
        def zero(self):
            init(self)
            nn.init.zeros_(self.shared_expert_gate.weight)
        monkeypatch.setattr(Experts, "__init__", zero)
    s = fixtures.fixture(monkeypatch)
    assert not s.sparrow_gates
    assert not s.sparrow_ff_sites


def test_extra_gated_sites_do_not_change_base_search(monkeypatch):
    monkeypatch.setattr(fixtures, "Block", Renamed)
    old = fixtures.fixture(monkeypatch, enabled=False)
    new = fixtures.fixture(monkeypatch)
    assert new.sparrow_ff_sites
    assert new.joint.keys() == old.joint.keys()
    assert new.oblique_sites.keys() == old.oblique_sites.keys()
    assert new.principal_sites == old.principal_sites


@torch.no_grad()
def test_temporal_inactive_reference_writer_is_local():
    torch.manual_seed(42)
    s = NS(writers={i: [nn.Linear(4, 4)] for i in range(2)})
    z = torch.randn(2, 10, 1, 4)
    z[0, :4] = 0
    axis = torch.eye(4)[:1]
    paths = {i: (axis, torch.ones_like(axis), torch.ones(1)) for i in range(2)}
    p = dict(passes=2, reference_weight=1., strength=1., benign_null=.5, ridge=.01)
    _, factors, _, _ = temporal.backfit(s, torch.randn(10), torch.arange(10) < 4,
                                       z.__getitem__, p, paths, axis, None)
    assert set(factors) == {1}


def test_parallel_router_without_attention_dependency(monkeypatch):
    class Router(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.eye(4)[:3])

        def forward(self, x):
            logits = x @ self.weight.T
            return logits, logits.argmax(-1, keepdim=True)

    class Block(fixtures.Block):
        def __init__(self):
            super().__init__()
            self.select = Router()

        def forward(self, x):
            y = super().forward(x)
            logits, _ = self.select(x)
            return y + logits.mean(-1, keepdim=True)

    monkeypatch.setattr(fixtures, "Block", Block)
    s = fixtures.fixture(monkeypatch)
    assert not s.sparrow_routers


def test_router_parameter_replacement_fails_closed():
    from test_s3_memory import fused_session

    s = fused_session(False, sparrow=True)
    p = next(p for p in sparrow.locations(s) if p["writers"] == [[0, 0]])
    router = s.local.get_layers()[0].mlp.gate
    router.weight = nn.Parameter(torch.randn_like(router.weight))
    with pytest.raises(IneligibleFit, match="router"):
        s.apply(dict(p, protect_router=True))
    assert not s.original


def test_temporal_custom_linear_is_not_a_linear_weight_update():
    class Square(nn.Linear):
        def forward(self, x):
            return super().forward(x).square()
    s = NS(writers={0: [Square(4, 4)]}, injection=None, codec=None, x={(0, 0): None},
           specs={0: {0: {"kind": "clean"}}}, visits={(0, 0): torch.ones(1, 2, 4)})
    assert temporal.discover(s, {(0, 0)}, {}) == {}


def test_unverified_gate_does_not_hide_an_ordinary_writer(monkeypatch):
    class Dense(fixtures.Block):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(4, 4)
            self.mlp.aux = nn.Linear(4, 1)

        def forward(self, x):
            y = super().forward(x)
            return y + self.mlp.down_proj(y) + self.mlp.aux(y)

    monkeypatch.setattr(fixtures, "Block", Dense)
    s = fixtures.fixture(monkeypatch)
    assert not s.sparrow_gates
    assert s.sparrow_ff_sites == ((1, 1), (0, 1))


def test_replay_rejects_unscheduled_gated_temporal_fit(monkeypatch):
    monkeypatch.setattr(fixtures, "Block", Gated)
    s = fixtures.fixture(monkeypatch)
    p = next(p for p in sparrow.locations(s) if p.get("branches") == "mixed")
    s.sparrow_paths = {(i, j): None for i, j in p["writers"] if not j}
    assert not any(q["writers"] == p["writers"] for q in sparrow.locations(s))
    with pytest.raises(ValueError, match="SPARROW"):
        sparrow.validate(s, dict(p, temporal=1))


def test_fold_skips_memory_replaced_factors(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import fold

    s = fixtures.fixture(monkeypatch)
    fixtures.enable_token_forward(s, monkeypatch)
    s.refinement_pool = NS(prompts=["1", "2"])
    p = fixtures.params(s)
    s.apply(p)
    (i, j), other = p["writers"]
    w = s.writers[i][j].weight
    del s.factors[w]  # A recurrent read update replaces this factorization.
    args = (s, p, [True, True], [True, False], [[1], [2]])
    assert set(fold.fit(*args)) == {tuple(other)}
    s.factors.clear()
    with pytest.raises(IneligibleFit, match="independent"):
        fold.fit(*args)
    s.restore()


def test_fold_respects_protected_router(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import fold

    s = fixtures.fixture(monkeypatch)
    s.refinement_pool = NS(prompts=["1", "2"])
    s.sparrow_protocol = 9
    p = fixtures.params(s)
    s.apply(p)
    i, _ = p["writers"][0]
    layer = s.local.get_layers()[i]
    layer.router = nn.Linear(4, 1, bias=False)
    with torch.no_grad():
        layer.router.weight.copy_(torch.tensor([[1., 0., 0., 0.]]))
    s.sparrow_routers = {i: layer.router.weight}
    p = dict(p, protect_router=True)
    monkeypatch.setattr(fold, "generated_plan", lambda *a, **kw: ([], torch.arange(2), ""))
    monkeypatch.setattr(sparrow, "_capture", lambda session, plan, layer, keys, **kw: {
        "projection": torch.tensor([[1., 1., 0., 0.], [0., 0., 0., 0.]]),
        **{k: torch.ones(2, 4) for k in keys}})
    args = (s, p, [True, True], [True, False], [[1], [2]])
    axis, _ = fold.fit(*args)[i, 0]
    assert axis.norm() and torch.allclose(axis @ layer.router.weight.T, torch.zeros(1, 1), atol=1e-6)
    assert fold.fit(s, dict(p, protect_router=False), *args[2:])[i, 0][0][0, 0] > 0
    s.restore()


@pytest.mark.parametrize("gate", [0., .3])
def test_slide_rejects_nonfinite_projections(gate):
    with pytest.raises(IneligibleFit, match="Nonfinite"):
        sparrow.request(torch.tensor([float("nan"), 2.]), 0., 1., gate, slide=1.)


def test_auxiliary_input_change_invalidates_capture(monkeypatch, tmp_path):
    session = fixtures.fixture(monkeypatch)
    session.sparrow_cache = tmp_path
    p = fixtures.params(session)
    original = session.local.batch
    offset = 0

    def batch(rows):
        inputs = original(rows)
        inputs["position_ids"] = torch.full_like(inputs["input_ids"], offset)
        return inputs

    def forward(rows):
        inputs = batch(rows)
        ids = inputs["input_ids"].float() + inputs["position_ids"]
        return session.local.model(torch.stack((ids, ids.sin(), ids.square(), ids.cos()), -1))

    session.local.batch = batch
    session.local.get_logits = forward
    first = session.apply(p)
    session.restore()
    offset = 2
    second = session.apply(p)
    session.restore()
    session.sparrow_cache = None
    session.release_caches()
    fresh = session.apply(p)
    assert fresh != first and second == fresh
    session.restore()


def test_fold_protocol_survives_progress_without_completed_folds():
    import json

    from lucid2.search import audit

    report = dict(study="fixture", baseline={}, max_kld=.01, convergence={}, early_stop=False,
                  trials=[], metadata={"fold_version": 3, "private": "omitted"})
    data = audit.expand(json.loads(audit.encode(audit.payload(report))))
    assert data["architecture"] == {"fold_version": 3}


@pytest.mark.parametrize("progress", [False, True])
def test_reject_incompatible_fold_before_model_load(tmp_path, monkeypatch, progress):
    from lucid2.search import runner

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    monkeypatch.setattr(runner, "has_journal", lambda work: not progress)
    monkeypatch.setattr(runner, "ranking", lambda work: dict(study="fixture", metadata={"fold_version": 2}))
    recovery = dict(study="fixture", architecture={}) if progress else None
    with pytest.raises(ValueError, match="Incompatible SPARROW fold protocol"):
        runner.run_search(model, work_dir=tmp_path / "study", refinement_pool="fixture", recovery=recovery)


@pytest.mark.parametrize("change", ["stop", "length"])
def test_generated_cache_tracks_draw_settings(monkeypatch, tmp_path, change):
    from dataclasses import replace

    s = fixtures.fixture(monkeypatch)
    local = s.local
    fixtures.enable_token_forward(s, monkeypatch)
    local.tokenizer.eos_token_id = 99
    local.tokenizer.chat_template = "enable_thinking"
    local.template_options = {}
    local.model.generation_config = NS(eos_token_id=99)
    s.modes = {"thinking": {i: (s.g[i].mean(0), s.b[i].mean(0)) for i in s.g}}
    s.sparrow_cache = tmp_path
    draws = []

    def draw(rows, seed, length, *, sample, eos):
        draws.append(length)
        return torch.tensor([[2, 3, 99]] * len(rows))[:, :length]

    local.draw = draw
    p = dict(fixtures.params(s), rendering="think", gate=0.)
    first = s.apply(p)
    assert s.sparrow_stats["generated_positions"] == 12
    s.restore()
    assert s.apply(p) == first and len(draws) == 3
    s.restore()
    if change == "stop":
        local.model.generation_config.eos_token_id = 3
    else:
        local.settings = replace(local.settings, max_tokens=1)
    second = s.apply(p)
    positions = s.sparrow_stats["generated_positions"]
    s.restore()
    s.release_caches()
    s.sparrow_cache = None
    assert s.apply(p) == second != first
    assert s.sparrow_stats["generated_positions"] == positions == 6
    s.restore()


@pytest.mark.parametrize("gain", [0., -.5, float("nan"), float("inf")])
def test_fold_rejects_invalid_ancestor_before_generation(monkeypatch, gain):
    from lucid2.modifiers.shared_subspace_steering import fold

    s = fixtures.fixture(monkeypatch)
    s.refinement_pool = NS(prompts=["1", "2"])
    monkeypatch.setattr(fold, "answers", lambda *_: pytest.fail("generated for invalid fold"))
    spec = dict(fold=[dict(anchor_digest="parent", gain=gain)], anchor_digest="child", gain=.5)
    with pytest.raises(ValueError, match="fold"):
        s.apply(dict(fixtures.params(s), composition=spec))
    assert not s.original


def test_generated_capture_distinguishes_physical_padding(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering.sparrow_inputs import calibration_plan

    s = fixtures.fixture(monkeypatch)
    s.local.tokenizer.eos_token_id = 99
    s.local.draw = lambda rows, *a, **kw: torch.tensor([[2, 3]] * len(rows))
    s.local.tokenizer.pad_token_id = 0
    plan, _, logical, layout = calibration_plan(s, "think", 100)
    s.local.tokenizer.pad_token_id = 8
    other, _, same, changed = calibration_plan(s, "think", 100)
    assert not torch.equal(plan[0][0]["input_ids"], other[0][0]["input_ids"])
    assert logical == same and layout != changed
