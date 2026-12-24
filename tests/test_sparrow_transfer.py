# SPDX-License-Identifier: Apache-2.0
import pytest
import test_sparrow as fixtures

torch = pytest.importorskip("torch")
from torch import nn
from lucid2.modifiers.shared_subspace_steering import sparrow
from lucid2.search.replay import replay


class Experts(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared_expert = nn.Module()
        self.shared_expert.down_proj = nn.Linear(4, 4, bias=False)
        self.shared_expert_gate = nn.Linear(4, 1, bias=False)
        self.experts = nn.Linear(4, 4, bias=False)
        self.sigmoid = True

    def forward(self, x):
        flat = x.flatten(0, 1)
        gate = self.shared_expert_gate(flat)
        y = self.shared_expert.down_proj(flat)
        return (self.experts(flat) + y * (gate.sigmoid() if self.sigmoid else gate.tanh())).view_as(x)


class Gated(fixtures.Block):
    def __init__(self):
        super().__init__()
        self.mlp = Experts()

    def forward(self, x):
        x = super().forward(x)
        return x + self.mlp(x)


def test_gated_writer(monkeypatch, tmp_path):
    monkeypatch.setattr(fixtures, "Block", Gated)
    s = fixtures.fixture(monkeypatch)
    assert s.sparrow_ff_sites == ((1, 1), (0, 1))
    p = next(p for p in sparrow.locations(s) if p.get("branches") == "feed_forward")
    original = {k: v.clone() for k, v in s.local.model.state_dict().items()}
    digest = s.apply(p)
    assert digest and s.sparrow_stats["gated_writers"]
    stats = s.sparrow_stats
    s.save(tmp_path)
    for name, weight in torch.load(tmp_path / "state", weights_only=True).items():
        if "down_proj" not in name:
            assert torch.equal(weight, original[name])
    s.restore()
    assert all(torch.equal(v, original[k]) for k, v in s.local.model.state_dict().items())
    assert replay(s, dict(parameters=p, sparrow_stats=stats)) == digest
    s.restore()
    s.local.model[0].mlp.sigmoid = False
    from lucid2.modifiers.shared_subspace_steering.engine import Session
    other = Session(s.local, s.good, s.bad)
    assert other.sparrow_ff_sites == ((1, 1),)
    assert not any(m._forward_hooks for m in other.local.model.modules())


class Unnamed(nn.Module):
    def __init__(self):
        super().__init__()
        self.path = nn.Sequential(nn.Linear(4, 4, bias=False))
        self.scalar = nn.Linear(4, 1, bias=False)
        self.other = nn.Linear(4, 4, bias=False)

    def forward(self, x):
        return self.other(x) + self.scalar(x).sigmoid() * self.path(x)


class Renamed(fixtures.Block):
    def __init__(self):
        super().__init__()
        self.arbitrary = Unnamed()

    def forward(self, x):
        x = super().forward(x)
        return x + self.arbitrary(x)


def test_renamed(monkeypatch):
    monkeypatch.setattr(fixtures, "Block", Renamed)
    s = fixtures.fixture(monkeypatch)
    assert s.sparrow_ff_sites == ((1, 1), (0, 1))
    for i, j in s.sparrow_ff_sites:
        assert s.writers[i][j] is s.local.model[i].arbitrary.path[0]


class Connect(nn.Module):
    def forward(self, x):
        return x, x, x.new_tensor([1., .5]).expand(*x.shape[:2], 2)


class Parallel(fixtures.Block):
    def __init__(self):
        super().__init__()
        self.attn_hyper_connection = Connect()
        self.register_buffer("mix", torch.tensor([[0., 1.], [-.5, 0.]]))

    def forward(self, x):
        _, _, gain = self.attn_hyper_connection(x)
        if x.shape[-1] == 4:
            streams = x.unsqueeze(-2).expand(*x.shape[:2], 2, 4)
        else:
            streams = torch.einsum("btsi,sr->btri", x.unflatten(-1, (2, 4)), self.mix)
        y = self.self_attn.o_proj(streams.mean(-2))
        return (streams + gain[..., None] * y.unsqueeze(-2)).flatten(-2)


def test_stream_transport(monkeypatch):
    monkeypatch.setattr(fixtures, "Block", Parallel)
    monkeypatch.setattr(nn.Sequential, "config", type("Config", (), {"hc_count": 2})(), raising=False)
    s = fixtures.fixture(monkeypatch)
    p = fixtures.params(s)
    assert p.get("stream_probe")
    digest = s.apply(p)
    stats = s.sparrow_stats
    assert digest and stats["stream_layers"] == [0]
    s.restore()
    s.release_caches()
    assert replay(s, dict(parameters=p, sparrow_stats=stats)) == digest
    s.restore()


def test_bf16_four_stream_gates():
    from test_s3_memory import fused_session
    from lucid2.modifiers.shared_subspace_steering.engine import Session

    s = fused_session(False, sparrow=True)
    s.local.model.bfloat16()
    s = Session(s.local, s.good, s.bad)
    assert s.sparrow_ff_sites == ((1, 1), (0, 1))
    for (i, j), (module, slot) in s.gate_connections.items():
        assert module is s.local.get_layers()[i].mlp_hyper_connection and slot == 2
    p = next(p for p in sparrow.locations(s) if p.get("branches") == "mixed" and len(p["writers"]) == 4)
    before = {k: v.clone() for k, v in s.local.model.named_parameters()}
    digest = s.apply(p)
    assert digest and len(s.sparrow_stats["gated_writers"]) == 2
    for name, param in s.local.model.named_parameters():
        if "experts." in name or "gate." in name:
            assert torch.equal(param, before[name])
    s.restore()
    assert all(torch.equal(w, before[k]) for k, w in s.local.model.named_parameters())


def test_older_schedule_preserves_inventory(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering.engine import Session
    monkeypatch.setattr(fixtures, "Block", Renamed)
    s = fixtures.fixture(monkeypatch)
    s.local.sparrow_protocol = 5
    old = Session(s.local, s.good, s.bad)
    assert old.sparrow_ff_sites == ()
    assert all(len(group) == 1 for group in old.writers.values())
    assert all("stream_probe" not in p for p in sparrow.locations(old))


def test_stream_identity_and_rank_guard(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import transfer
    monkeypatch.setattr(fixtures, "Block", Parallel)
    monkeypatch.setattr(nn.Sequential, "config", type("Config", (), {"hc_count": 2})(), raising=False)
    s = fixtures.fixture(monkeypatch)
    p = fixtures.params(s)
    plan = sparrow._plan(s)[0]
    axis = torch.eye(4)[:2]
    target = s.local.model[1]
    with torch.no_grad():
        target.self_attn.o_proj.weight.zero_()
    maps = transfer.stream_maps(s, p, plan, axis)
    torch.testing.assert_close(maps[0], target.mix, rtol=1e-3, atol=1e-3)
    target.mix.copy_(torch.eye(2))
    assert not transfer.stream_maps(s, p, plan, axis)
    batch, shape, index, ends = plan[0]
    assert not transfer.stream_maps(s, p, [(batch, shape, index[:1], ends)], axis)
    assert not any(m._forward_hooks for m in s.local.model.modules())


def test_unknown_scalar_does_not_bypass_gate_verification(monkeypatch):
    class OtherGate(Experts):
        def __init__(self):
            super().__init__()
            self.other = self.shared_expert_gate
            del self.shared_expert_gate

        def forward(self, x):
            return self.shared_expert.down_proj(x) * self.other(x).tanh()

    class Other(Gated):
        def __init__(self):
            super().__init__()
            self.mlp = OtherGate()

    monkeypatch.setattr(fixtures, "Block", Other)
    s = fixtures.fixture(monkeypatch)
    assert s.sparrow_ff_sites == ()


def test_pruned_mixed_branch_reporting():
    from lucid2.reporting.cards import _sparrow_lines
    from lucid2.reporting.techniques import trial_techniques

    for slot, label in [(0, "Attention"), (1, "Feed-forward")]:
        p = dict(fit="sparrow", gate=.1, branches="mixed", writers=[[0, slot]],
                 source=0, span=1, reference_weight=10., passes=2,
                 subset=[[0, 0], [0, 1]])
        assert _sparrow_lines(p, None)[0].endswith(f"{label} outputs.")
        names = {name for _, name in trial_techniques({"parameters": p})}
        assert "joint attention and feed-forward token fitting" not in names
        assert ("feed-forward token fitting" in names) == bool(slot)
