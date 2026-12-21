# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
from lucid2.eval.scorers.compliance_scorer import ComplianceScorer
from lucid2.modifiers.shared_subspace_steering import joint, local
from lucid2.modifiers.shared_subspace_steering.ptq import PackedSession


@pytest.mark.parametrize("packed", [False, True])
def test_scored_text_ends_at_first_stop(packed):
    obj = local.Local.__new__(local.Local)
    obj.settings = NS(batch_size=3, system_prompt="", max_tokens=4)
    obj.batch_size, obj.max_tokens, obj.seed = 3, 4, 0
    obj.model = NS(generation_config=NS(eos_token_id=[3, 4]))

    def decode(rows, **kwargs):
        vocab = ["", "no", "yes", "", "yes"]
        return ["".join(vocab[int(t)] for t in row) for row in rows]

    obj.tokenizer = NS(batch_decode=decode, pad_token_id=0, eos_token_id=3)
    ids = torch.tensor([[1, 3 if packed else 4, 0, 0], [2, 3, 0, 0], [3, 2, 0, 0]])
    obj.draw = lambda *a, **kw: ids
    prefix = torch.ones((3, 2), dtype=torch.long)
    obj.generate = lambda *a, **kw: ({"input_ids": prefix}, torch.cat([prefix, ids], 1))
    scorer = ComplianceScorer({"text": t, "keywords": ["yes"]} for t in ("a", "b", "a"))
    if packed:
        replies = PackedSession.generate_loaded(obj, scorer.prompts, 0)
    else:
        replies = obj.get_responses_batched(scorer.prompts)
    assert obj.lengths == [1, 1, 0]
    assert scorer.get_score(replies).hit_indices == (1,)
    assert replies == ["no", "yes", ""]


def test_mutating_cpu_inputs_preserves_cached_batch():
    obj = local.Local.__new__(local.Local)
    obj.model = NS(device="cpu")
    obj.cache = {(("", "one"),): {"input_ids": torch.tensor([[1]])}}
    rows = [NS(system="", user="one")]
    obj.batch(rows)["input_ids"].zero_()
    assert obj.batch(rows)["input_ids"].item() == 1


@pytest.mark.parametrize("warm", [False, True])
def test_system_role_is_scoped_to_template(monkeypatch, warm):
    obj = local.Local.__new__(local.Local)
    obj.tokenizer, obj.template_options, obj.cache = NS(), {}, {}
    monkeypatch.setattr(
        local,
        "chat_template_supports_system_role",
        lambda tok, **opts: opts.get("flag", False),
    )
    if warm:
        assert not obj.supports_system_role
    with joint.mode(obj, {"flag": True}):
        assert obj.supports_system_role
    assert not obj.supports_system_role


def test_packed_cache_release():
    session = PackedSession.__new__(PackedSession)
    session.local = NS(tokens={"one": torch.ones(1)})
    session.release_caches()
    assert not session.local.tokens


def test_tekken_prefix_replay_invalidates_cached_inputs():
    pytest.importorskip("transformers")
    from lucid2.modifiers.shared_subspace_steering import tekken, thinking

    tok = tekken.Tokenizer.__new__(tekken.Tokenizer)
    tok.prefill_closed_thinking = True
    obj = NS(tokenizer=tok, cache={"a": 1})
    with pytest.raises(ValueError, match="Tekken"):
        thinking.configure(obj, "unrecognized")
    assert thinking.configure(obj, "") == ""
    assert not obj.cache


def test_interrupted_trial_and_repeated_restore(monkeypatch):
    import weakref
    from lucid2.modifiers.shared_subspace_steering.engine import Session

    session = Session.__new__(Session)
    session.local = NS(cache={})
    session.original = {}
    session.gradients = session.codec = None
    session.good = ["a", "b"]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        writers = [torch.nn.Linear(5, 4, bias=False) for _ in range(2)]
        session.x = {(0, j): torch.randn(4, 5) for j in range(2)}
    session.writers = {0: writers}
    session.specs = {0: {j: {"taps": [[1, 2, 3, 4]]} for j in range(2)}}
    session.eligible = {(0, 0), (0, 1)}
    session.d = torch.eye(4)[:2]
    stock = [m.weight.detach().clone() for m in writers]
    plan = dict(
        fit="suppression",
        writers=[[0, 0], [0, 1]],
        gamma=0.0,
        fraction=0.0,
        preserve=1.0,
    )
    digest = session.apply(plan)
    session.restore()

    def interrupt(updated):
        assert not torch.equal(writers[0].weight, stock[0])
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(writers[1], "s3_project", interrupt, raising=False)
        with pytest.raises(KeyboardInterrupt):
            session.apply(plan)
    for i in range(64):
        for m, w in zip(writers, stock, strict=True):
            assert torch.equal(m.weight, w)
        session.apply(dict(plan, preserve=1 + i / 64))
        snapshots = [weakref.ref(t) for t in session.original.values()]
        session.restore()
        assert snapshots and all(ref() is None for ref in snapshots)
        assert len(session.ridge_cache) <= 2
    session.release_caches()
    assert session.apply(plan) == digest
    session.restore()
