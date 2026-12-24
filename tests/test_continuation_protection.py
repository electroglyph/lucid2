# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
from lucid2.modifiers.shared_subspace_steering import continuation as cp
from lucid2.modifiers.shared_subspace_steering import engine
from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit
from lucid2.search import schedule
from lucid2.search.replay import replay
from lucid2.search.runner import Settings


@pytest.mark.parametrize("amount", [0.0, 0.25, 1.0])
@pytest.mark.parametrize("shape", [(3, 7), (9, 5)])
def test_projection_against_primal_ridge(shape, amount):
    torch.manual_seed(9)
    z = torch.randn(*shape, dtype=torch.double)
    z[1] = z[0]
    z[2] = 0
    c = torch.randn(3, shape[1], dtype=torch.double)
    x = torch.nn.functional.normalize(z, dim=1)
    k = x.T @ x
    target = torch.linalg.solve(
        k + 0.01 * torch.eye(shape[1], dtype=torch.double), k @ c.T
    ).T
    torch.testing.assert_close(cp.protect(c, z, amount), c - amount * target)
    with pytest.raises(IneligibleFit):
        cp.protect(c, None, amount)


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.writer = torch.nn.Linear(8, 8, bias=False)
        self.repeat = False
        self.fail = False

    def forward(self, input_ids, attention_mask, use_cache):
        x = torch.nn.functional.one_hot(input_ids, 8).float()
        y = self.writer(x)
        if self.fail:
            raise RuntimeError("forward failed")
        return self.writer(y) if self.repeat else y


def fixture():
    torch.manual_seed(0)
    model = Model()
    s = engine.Session.__new__(engine.Session)
    s.good = range(4)
    s.system = ""
    s.local = NS(
        model=model,
        settings=Settings(),
        batch_size=2,
        tokenizer=NS(eos_token_id=7, pad_token_id=0),
        batch=lambda rows: {
            "input_ids": torch.tensor([[0, 1], [2, 3]]),
            "attention_mask": torch.tensor([[0, 1], [1, 1]]),
        },
        draw=lambda *a, **kw: torch.tensor([[4, 7, 6], [5, 6, 0]]),
    )
    s.writers = {0: [model.writer]}
    s.injection, s.visits, s.original, s.specs = {}, {}, {}, {}
    s.g, s.b = {0: torch.randn(4, 8)}, {0: torch.randn(4, 8)}
    s.x = {(0, 0): torch.randn(8, 8)}
    s.joint, s.eligible, s.windows = {}, set(), [(0, [0])]
    s.memory = {}
    return s


def test_capture_alignment_and_cleanup():
    s = fixture()
    rows = cp.capture(s)
    assert rows[0].argmax(-1).tolist() == [4, 5, 6] * 2
    s.local.model.repeat = True
    assert not cp.capture(s)
    s.local.model.fail = True
    with pytest.raises(RuntimeError, match="forward failed"):
        cp.capture(s)
    assert not s.writers[0][0]._forward_pre_hooks


def test_cold_replay_and_reporting():
    from lucid2.reporting.cards import _correction_lines
    from lucid2.reporting.techniques import _tested_features
    from lucid2.search.sampler import proposal_key, proposals

    s = fixture()
    plan = list(schedule.locations(s))
    p = plan[0]
    assert p["continuation_protection"] == 0
    assert 0 < next(proposals(plan, [], 11))["continuation_protection"] < 1
    assert not _correction_lines(p)
    assert "stock continuation protection" not in set(_tested_features(p))
    original = s.writers[0][0].weight.detach().clone()
    plain = s.apply(p)
    s.restore()
    assert getattr(s, "_continuations", None) is None
    q = dict(p, continuation_protection=1.0)
    assert proposal_key(q) != proposal_key(p)
    assert _correction_lines(q)
    assert "stock continuation protection" in set(_tested_features(q))
    digest = s.apply(q)
    assert digest and digest != plain
    saved = s._continuations
    s.restore()
    assert torch.equal(original, s.writers[0][0].weight)
    assert s.apply(q) == digest and s._continuations is saved
    s.restore()
    s.release_caches()
    assert replay(s, {"parameters": q}) == digest and s._continuations is not saved
    s.restore()
    for value in [True, -1, 1.1, float("nan")]:
        with pytest.raises(ValueError, match="continuation protection"):
            s.apply(dict(p, continuation_protection=value))
    s.injection = {0: torch.ones(1)}
    assert not cp.eligible(s)
    with pytest.raises(ValueError, match="continuation protection"):
        s.apply(q)


def test_keyword_writer():
    s = fixture()

    def keyword(input_ids, **kwargs):
        return s.writers[0][0](input=torch.nn.functional.one_hot(input_ids, 8).float())

    s.local.model.forward = keyword
    assert cp.capture(s)[0].argmax(-1).tolist() == [4, 5, 6] * 2


def test_recapture_after_buffer_mutation_and_no_valid_tokens():
    s = fixture()
    s.local.model.register_buffer("scale", torch.tensor(1.))
    p = dict(next(schedule.locations(s)), continuation_protection=1.)
    s.apply(p)
    old = s._continuations
    s.restore()
    s.local.model.scale.add_(1.)
    s.apply(p)
    assert old is not s._continuations
    s.restore()
    s.local.draw = lambda *a, **kw: torch.full((2, 2), 7)
    s.release_caches()
    with pytest.raises(IneligibleFit, match="aligned"):
        s.apply(p)
    assert not s.original
    assert s.apply(dict(p, continuation_protection=0.))
    s.restore()


def test_sampler_keeps_unprotected_refinement_available():
    from lucid2.search.sampler import proposals

    plan = list(schedule.locations(fixture()))
    draws = proposals(plan, [], 31)
    first = next(draws)
    assert first["continuation_protection"] > 0
    assert next(draws) == dict(first, continuation_protection=0.)


def test_packed_continuations_skip_prefill_and_stopped_rows(monkeypatch):
    import sys
    from lucid2.modifiers.shared_subspace_steering import ptq

    local = ptq._Bonsai.__new__(ptq._Bonsai)
    local.settings = NS(batch_size=2)
    local.model = object()
    local.sequences = lambda rows: [torch.arange(n) for n in rows]
    local.writers = {i: NS(matrix=object()) for i in range(2)}
    outputs = iter([[1, 2], [7, 3], [4, 0], [7]])

    class Decoder:
        def __init__(self, model):
            assert model is local.model

        def linear(self, matrix, x, *, rotated):
            return x

        def forward(self, rows):
            x = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True).unsqueeze(-1)
            for i, writer in local.writers.items():
                self.linear(writer.matrix, x + i)
            return torch.nn.functional.one_hot(torch.tensor(next(outputs)), 8)

    monkeypatch.setitem(sys.modules, ptq.__package__ + ".ptq_decode", NS(Decoder=Decoder))
    assert cp.eligible(NS(local=local, good=[1], projections=["probe_reconstruct"]))
    captured = local.continuation_inputs([3, 2, 1], 16, [0, 7])
    assert captured[0].flatten().tolist() == [1, 2, 3]
    assert captured[1].flatten().tolist() == [2, 3, 4]
