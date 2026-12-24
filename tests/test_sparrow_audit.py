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
