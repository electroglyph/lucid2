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
    edited = [m.weight.detach().clone() for m in writers]
    with torch.no_grad(), pytest.raises(RuntimeError, match="nested"), session.stock():
        with session.stock():
            assert all(
                torch.equal(m.weight, v) for m, v in zip(writers, stock, strict=True)
            )
            raise RuntimeError("nested")
    assert all(torch.equal(m.weight, v) for m, v in zip(writers, edited, strict=True))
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


def test_mixed_stack_partial_support_and_shared_storage():
    from lucid2.modifiers.shared_subspace_steering.engine import inventory

    def block(name, output):
        layer = torch.nn.Module()
        sub = torch.nn.Module()
        setattr(layer, name, sub)
        setattr(sub, output, torch.nn.Linear(4, 4, bias=False))
        return layer

    layers = [
        block("self_attn", "o_proj"),
        torch.nn.Identity(),
        block("conv", "out_proj"),
    ]
    before = inventory(layers)
    assert set(before) == {0, 2}
    layers[2] = block("linear_attn", "out_proj")
    writer = layers[2].linear_attn.out_proj
    writer.weight = torch.nn.Parameter(torch.eye(4).T)
    assert inventory(layers) == {0: before[0], 2: [writer]}
    layers[1].register_buffer("frozen", writer.weight.detach()[1:2, :])
    with pytest.raises(ValueError, match="shared"):
        inventory(layers)
    del layers[1].frozen
    writer.weight = torch.nn.Parameter(torch.arange(10.0).as_strided((4, 4), (2, 1)))
    with pytest.raises(ValueError, match="shared|overlap"):
        inventory(layers)
    writer.weight = torch.nn.Parameter(torch.ones(1, 4).expand(4, 4))
    with pytest.raises(ValueError, match="shared|overlap"):
        inventory(layers)


def test_padding_order_thinking_and_kl_are_batch_independent():
    pytest.importorskip("optuna")
    from lucid2.search.study import first_token_monitor
    from lucid2.modifiers.shared_subspace_steering.engine import Prompt

    class Tokenizer:
        pad_token_id, eos_token_id = 0, 9

        def apply_chat_template(self, messages, **kw):
            return "|".join(m["content"] for m in messages) + "<think>"

        def __call__(self, texts, **kw):
            assert all(t.endswith("<think></think>\n") for t in texts)
            values = [s.split("|")[-1].split("<")[0] for s in texts]
            width = max(map(len, values))
            ids = torch.tensor(
                [[0] * (width - len(v)) + list(map(int, v)) for v in values]
            )
            return {"input_ids": ids, "attention_mask": ids.ne(0)}

        def batch_decode(self, rows, **kw):
            return ["".join(map(str, row)) for row in rows]

    class Model:
        device = "cpu"
        amount = 0.0
        generation_config = NS(eos_token_id=[8, 9])

        def __call__(self, input_ids, attention_mask, **kw):
            n = attention_mask.sum(-1)
            v = input_ids.sum(-1) / n * self.amount
            return NS(logits=torch.stack([v, -v], -1)[:, None])

        def generate(self, input_ids, max_new_tokens, **kw):
            tail = input_ids[:, -1:].repeat(1, 4)
            tail[:, 2] = 8
            return torch.cat([input_ids, tail[:, :max_new_tokens]], 1)

    texts = ("123", "8", "42", "123", "1")
    rows = [Prompt("sys", t) for t in texts]
    for size in (1, 2, 5):
        model = Model()
        obj = local.Local(
            NS(batch_size=size, system_prompt="sys"),
            model_path=None,
            loader=lambda path: (model, Tokenizer()),
            temperature=0.7,
            top_p=0.95,
            max_tokens=4,
            template_options={"enable_thinking": False},
        )
        monitor = first_token_monitor(obj, texts)
        model.amount = 0.25
        expected = (
            torch.tensor([2, 8, 3, 2, 1], dtype=torch.float64).mul(0.25).cosh().log()
        )
        assert monitor() == pytest.approx(expected.tolist())
        assert obj.get_responses_batched(rows) == ["33", "", "22", "33", "11"]
        assert obj.lengths == [2, 0, 2, 2, 2]
        obj.max_tokens = 1
        assert obj.get_responses_batched(rows) == ["3", "", "2", "3", "1"]
        model.amount = 0.0
        assert monitor() == pytest.approx([0] * 5)


def test_packed_companion_interrupt_restores_both_windows():
    session = PackedSession.__new__(PackedSession)
    session.writers = {0: [], 1: []}
    session.original, session.changes = {}, {}
    matrices = [torch.nn.Module(), torch.nn.Module()]
    stock = [torch.tensor([i], dtype=torch.uint8) for i in range(2)]
    for m, tensor in zip(matrices, stock, strict=True):
        m.packed = tensor

    def edit_window(p):
        i = p["writers"][0][0]
        m = matrices[i]
        session.original[m] = m.packed
        session.changes[str(i)] = m.packed = m.packed + 1
        if i:
            raise KeyboardInterrupt

    session._edit_window = edit_window
    with pytest.raises(KeyboardInterrupt):
        session.apply(
            dict(
                fit="regression",
                writers=[[0, 0]],
                companion=dict(fit="regression", writers=[[1, 0]]),
            )
        )
    assert not session.original and not session.changes
    assert all(
        m.packed is original for m, original in zip(matrices, stock, strict=True)
    )


@torch.no_grad()
def test_kernel_probe_is_private_and_dispatch_restores_on_error():
    from lucid2.modifiers.shared_subspace_steering.fast_decode import (
        accelerated,
        checked_convolution,
    )

    calls = []

    def update(x, state, w, bias=None, activation=None):
        state.copy_(torch.cat((state[..., 1:], x), -1))
        return state.sum(-1, keepdim=True)

    def kernel(*args):
        calls.append(1)
        return update(*args)

    owner = NS(update=update)
    x, state, w = torch.ones(1, 2, 1), torch.zeros(1, 2, 4), torch.ones(2, 4)
    replacement = checked_convolution(update, kernel)
    with (
        pytest.raises(KeyboardInterrupt),
        accelerated([((owner, "update"), replacement)]),
    ):
        for i in range(2):
            assert torch.equal(owner.update(x, state, w), x * (i + 1))
        raise KeyboardInterrupt
    assert len(calls) == 3 and owner.update is update
    assert torch.equal(state, torch.cat([torch.zeros_like(w[None, :, :2]), x, x], -1))


@pytest.mark.parametrize("kind", ["computed", "mismatched", "unmapped"])
def test_writer_requires_persistent_storage(kind):
    from lucid2.modifiers.shared_subspace_steering.engine import Session, inventory

    nn = torch.nn
    layer = nn.Module()
    layer.self_attn = nn.Module()
    writer = layer.self_attn.o_proj = nn.Linear(4, 4, bias=False)
    layer.self_attn.v_proj = nn.Linear(4, 4, bias=False)
    session = Session.__new__(Session)
    assert inventory([layer]) == {0: [writer]}
    assert session._memory_supported(layer.self_attn, set())
    if kind == "computed":

        class Scaled(nn.Module):
            def forward(self, w):
                return 2 * w

        nn.utils.parametrize.register_parametrization(writer, "weight", Scaled())
        with torch.no_grad():
            before = writer(torch.eye(4))
            writer.weight.zero_()
            assert torch.equal(writer(torch.eye(4)), before)
    elif kind == "mismatched":
        writer.weight = nn.Parameter(torch.ones(3, 4))
    else:
        writer.register_buffer("s3_storage", torch.zeros(16))

    supported = session._memory_supported(layer.self_attn, set())
    with pytest.raises(ValueError, match="writer"):
        inventory([layer])
    assert not supported


@pytest.mark.parametrize("setting", ["return_dict_in_generate", "num_return_sequences", "default"])
@pytest.mark.parametrize("sample", [False, True])
def test_draw_keeps_one_token_row_per_input(setting, sample):
    hf = pytest.importorskip("transformers")
    obj = local.Local.__new__(local.Local)
    obj.model = hf.GPT2LMHeadModel(hf.GPT2Config(
        vocab_size=16, n_layer=1, n_head=1, n_embd=8, n_positions=8,
        eos_token_id=15, pad_token_id=0, bos_token_id=1,
    )).eval()
    config = obj.model.generation_config
    if setting == "return_dict_in_generate":
        config.return_dict_in_generate = True
    elif setting == "num_return_sequences":
        config.do_sample = True
        config.num_return_sequences = 2
    saved = config.to_dict()
    obj.tokenizer = NS(pad_token_id=0, eos_token_id=15)
    obj.settings = NS(top_k=0)
    obj.temperature, obj.top_p = 0.7, 0.95
    ids = torch.tensor([[1, 2], [1, 2], [1, 3]])
    batch = hf.BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)})
    tokens = obj.draw(batch, 12, 1, sample=sample)
    assert tokens.shape == (3, 1)
    assert config.to_dict() == saved


@pytest.mark.parametrize("mask", [
    [[0, 1, 1], [1, 1, 0]], [[1, 1, 1], [1, 1, 1]],
    [[1, 2, 0], [1, 1, 1]], [[0, 0, 0], [1, 1, 1]], [[1, 1], [1, 1]],
])
def test_ptq_prefill_respects_encoded_attention_mask(monkeypatch, mask):
    import sys
    hf = pytest.importorskip("transformers")
    from lucid2.modifiers.shared_subspace_steering import ptq

    seen = []
    class Decoder:
        def __init__(self, model):
            pass

        def forward(self, rows):
            seen.extend(row.tolist() for row in rows)
            return torch.nn.functional.one_hot(torch.tensor([r[-1] for r in rows]), 10).float()

    monkeypatch.setitem(sys.modules, ptq.__package__ + ".ptq_decode", NS(Decoder=Decoder))
    obj = ptq._Bonsai.__new__(ptq._Bonsai)
    obj.model, obj.settings = NS(), NS()
    obj.tokenizer = NS(pad_token_id=0, eos_token_id=9)
    ids = torch.tensor([[6, 1, 2], [3, 4, 7]])
    mask = torch.tensor(mask)
    batch = hf.BatchEncoding({"input_ids": ids, "attention_mask": mask})
    opts = dict(max_new_tokens=1, do_sample=False, temperature=1., top_p=1.)
    if mask.shape != ids.shape or mask.max() > 1 or not mask.any(1).all():
        with pytest.raises(ValueError, match="mask"):
            obj.generate(batch, **opts)
        assert not seen
    else:
        inputs, output = obj.generate(batch, **opts)
        assert seen == [r[m.bool()].tolist() for r, m in zip(ids, mask)]
        assert torch.equal(inputs["input_ids"], ids)
        assert torch.equal(output[:, :-1], ids)
        assert output[:, -1].tolist() == [r[-1] for r in seen]


@pytest.mark.parametrize("view", ["writer", "codes"])
def test_storage_digest_uses_logical_tensor_bytes(view):
    from lucid2.modifiers.shared_subspace_steering.composition import storage_digest

    def digest(negative):
        model = torch.nn.Linear(3, 2, bias=False).requires_grad_(False)
        data = torch.arange(6.).view(2, 3)
        codes = torch.arange(4.).half()
        model.weight.data = (-data)._neg_view() if negative == "writer" else data
        edited = {"codes": (-codes)._neg_view() if negative == "codes" else codes}
        return storage_digest(NS(
            local=NS(model=model), original={model.weight: torch.zeros_like(data)},
            codec=NS(edited=edited),
        ))

    assert digest(view) == digest(None)
