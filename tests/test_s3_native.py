# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
import json
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")
from safetensors.torch import load_file, save_file

from lucid2.modifiers.shared_subspace_steering import consolidated as backend


def tiny(export=None):
    rng = torch.Generator().manual_seed(25)
    config = {
        "hybrid_layer_pattern": "M-*EM",
        "n_layers": 5,
        "n_kv_heads": 1,
        "converted": {"PackMxfp4RoutedExperts": True},
        "norm_eps": 1e-5,
        "head_dim": 4,
        "dsa": {"topk": 3, "n_heads": 2, "norm_eps": 1e-5},
        "gdp": {
            "n_v_heads": 2,
            "num_householder": 3,
            "qk_head_dim": 4,
            "v_head_dim": 4,
        },
        "moe": {"num_experts": 3, "num_experts_per_tok": 2, "routed_scale": 1.0},
        "residual": {"wide_residual": {"retention": {"max_forget": 0.1}}},
        "squared_relu_tanh_clamp_scale": 5.0,
    }

    def read(key):
        if key.startswith(("output.", "tok_embeddings.")):
            shape = (64, 32)
        elif key.endswith("logit"):
            shape = (3,)
        elif ".experts." in key:
            rows, cols = (32, 64) if ".w1." in key else (64, 32)
            if key.endswith("_scale"):
                return torch.full((rows, cols // 32), 119, dtype=torch.uint8)
            return torch.randint(
                256, (rows, cols // 2), generator=rng, dtype=torch.uint8
            )
        elif "routed_expert_down_proj" in key:
            shape = (64, 32)
        elif "routed_expert_up_proj" in key:
            shape = (32, 64)
        elif "routed_expert_norm" in key:
            shape = (64,)
        elif "indexer." in key:
            name = key.split(".")[-2]
            shape = {
                "wk": (4, 32),
                "wq_b": (8, 32),
                "weights_proj": (2, 32),
                "q_input_norm": (32,),
                "k_norm": (4,),
            }[name]
        elif ".attention." in key:
            sparse = key.startswith("layers.2.")
            shape = {
                "wq": (8, 32),
                "wk": (4 if sparse else 24, 32),
                "wv": (4 if sparse else 24, 32),
                "wo": (32, 8),
                "wo_gate": (8, 32),
                "w_beta": (6, 32),
                "w_decay": (2, 32),
                "o_norm": (8,),
                "q_conv1d": (8, 4),
                "k_conv1d": (24, 4),
                "v_conv1d": (24, 4),
                "decay": (2,),
            }[key.split(".")[-2]]
        elif "norm" in key:
            shape = (32,)
        elif key.endswith("gate.weight"):
            shape = (3, 32)
        elif key.endswith("router_biases"):
            shape = (3,)
        else:
            shape = (32, 32)
        return (
            torch.ones(shape)
            if "norm" in key
            else torch.randn(shape, generator=rng) * 0.15
        )

    if export is None:
        return backend.Decoder(config, read).requires_grad_(False)
    tensors = {}

    def collect(key):
        tensors[key] = read(key)
        return tensors[key]

    net = backend.Decoder(config, collect).requires_grad_(False)
    writer = net.model.layers[0].attention.wv
    tensors[writer.native_key.removesuffix("weight") + "qscale_weight"] = torch.full(
        (writer.out_features, writer.in_features // 4), 127, dtype=torch.uint8
    )
    config["quantization"] = {"block_size_in": 4}
    save_file(tensors, export / "fixture.safetensors")
    (export / "params.json").write_text(json.dumps(config))
    (export / backend.INDEX).write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, "fixture.safetensors")})
    )
    return net


def test_cache_and_streams():
    net = tiny()
    ids = torch.arange(16).view(2, 8)
    mask = ids >= 2
    cache = [{} for _ in net.model.layers]
    for i in range(4, 9):
        out = net(ids[:, :i] if i == 4 else ids[:, i - 1 : i], mask[:, :i], cache)
        torch.testing.assert_close(out, net(ids[:, :i], mask[:, :i]))
    torch.testing.assert_close(out[:1], net(ids[:1, 2:], mask[:1, 2:]))
    from lucid2.modifiers.shared_subspace_steering.engine import capture, inventory

    model = backend.NativeLocal(
        NS(batch_size=2),
        model_path=None,
        temperature=0.7,
        top_p=0.95,
        loader=lambda _: (net, NS(eos_token_id=1, pad_token_id=0)),
    )
    model._inputs = lambda prompts: {"input_ids": ids, "attention_mask": mask}
    residuals, _, _, injection = capture(model, inventory(model.get_layers()), [1, 2])
    assert residuals[2].shape == (2, 3, 32)
    assert injection[2].shape == (2, 3)


@pytest.mark.parametrize("projection", ["routed", "wo", "wv", "negative"])
def test_native_export(tmp_path, projection):
    net = tiny()
    net.source = tmp_path
    layer = net.model.layers[1]
    writer = {
        "routed": layer.mlp.routed_output,
        "wv": net.model.layers[0].attention.wv,
        "negative": net.model.layers[0].attention.wv,
        "wo": layer.attention.wo,
    }[projection]
    key = writer.native_key
    scale = key.replace(".weight", ".qscale_weight")
    original = writer.weight.clone()
    data = {
        key: original,
        scale: torch.ones(writer.out_features, writer.in_features // 4),
        "packed": torch.arange(12, dtype=torch.uint8),
    }
    save_file(data, tmp_path / "test.safetensors")
    (tmp_path / backend.INDEX).write_text(
        json.dumps({"weight_map": dict.fromkeys(data, "test.safetensors")})
    )
    (tmp_path / "params.json").write_text(
        json.dumps({"quantization": {"block_size_in": 4}})
    )
    (tmp_path / "tekken.json").touch()
    out = tmp_path / "export"
    out.mkdir()
    if projection == "negative":
        writer.weight.data = (-writer.weight)._neg_view()
    writer.weight[0, 0] = 512
    backend.stage_weights(out, net, {writer.weight: original})
    saved = load_file(out / "test.safetensors")
    assert torch.equal(saved["packed"], data["packed"])
    assert torch.equal(saved[key], writer.weight)
    assert saved[scale][0].tolist() == [2.0] + [1.0] * (writer.in_features // 4 - 1)


def test_packed_gpu_and_delta_state():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("requires BF16 CUDA")
    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering.hybrid_decoder import unpack
    from lucid2.modifiers.shared_subspace_steering.mxfp4 import project, routing
    from lucid2.modifiers.shared_subspace_steering.recurrent import recurrent

    rng = torch.Generator(device="cuda").manual_seed(9)

    def rand(*shape):
        return torch.randn(shape, device="cuda", generator=rng)

    ids = torch.tensor([[0, 2], [2, 3], [3, 0]], device="cuda")
    x = rand(3, 64).bfloat16()
    w = torch.randint(256, (4, 64, 32), generator=rng, device="cuda", dtype=torch.uint8)
    s = torch.full((4, 64, 2), 123, device="cuda", dtype=torch.uint8)
    lut = tiny().model.layers[1].mlp.lut.cuda()
    y = project(x, w, s, routing(ids, 4), 2)
    ref = torch.stack(
        [
            unpack(w[e], s[e], lut) @ x[i // 2].float()
            for i, e in enumerate(ids.flatten())
        ]
    )
    torch.testing.assert_close(y, ref.bfloat16(), atol=0.01, rtol=0.01)
    q = rand(2, 7, 2, 128)
    k = torch.nn.functional.normalize(rand(2, 7, 2, 3, 128), dim=-1)
    v = rand(2, 7, 2, 3, 64)
    beta = rand(2, 7, 2, 3).sigmoid()
    decay = rand(2, 7, 2).sigmoid()
    state = rand(2, 2, 64, 128)
    expected = state.clone()
    result = recurrent(q, k, v, beta, decay, state)
    for i in range(q.size(1)):
        expected *= decay[:, i, :, None, None]
        for j in range(k.size(3)):
            key = k[:, i, :, j, :, None]
            error = v[:, i, :, j] - (expected @ key).squeeze(-1)
            expected += (error * beta[:, i, :, j, None]).unsqueeze(-1) * key.transpose(
                -2, -1
            )
        torch.testing.assert_close(
            result[:, i],
            (expected @ q[:, i, :, :, None]).squeeze(-1),
            atol=2e-5,
            rtol=2e-5,
        )
    torch.testing.assert_close(state, expected)
    from lucid2.modifiers.shared_subspace_steering.memory import multi_write_keys

    zero = torch.zeros_like(state)
    recurrent(q, k, v, beta, decay, zero)
    transport = multi_write_keys(k, beta, decay)
    values = v.transpose(1, 2).flatten(2, 3)
    torch.testing.assert_close(values.mT @ transport, zero, atol=2e-5, rtol=2e-5)


def test_prefill_tiles_preserve_hooks_and_cache(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import hybrid_decoder

    net = tiny()
    ids = torch.arange(22).view(2, 11)
    mask = ids >= 3

    def run():
        cache = [{} for _ in net.model.layers]
        prefill = net(ids[:, :-1], mask[:, :-1], cache)
        return prefill, net(ids[:, -1:], mask, cache)

    expected = run()
    monkeypatch.setattr(hybrid_decoder, "PREFILL_TOKENS", 6)
    seen = []

    def hook(module, inputs, output):
        seen.append(inputs[0].shape[:2])

    layer = net.model.layers[1]
    with (
        layer.attention.wo.register_forward_hook(hook),
        layer.mlp.down_proj.register_forward_hook(hook),
        layer.mlp.routed_output.register_forward_hook(hook),
    ):
        torch.testing.assert_close(run(), expected)
    assert seen == [(2, 10)] * 3 + [(2, 1)] * 3


def test_unembedding_keeps_fp32_logits():
    from lucid2.modifiers.shared_subspace_steering.hybrid_decoder import (
        OutputProjection,
    )

    for device in (
        ["cpu", "cuda"]
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else ["cpu"]
    ):
        w = torch.ones(16, 32, device=device, dtype=torch.bfloat16)
        x = torch.ones(2, 3, 32, device=device, dtype=torch.bfloat16)
        x[..., 0] = 0.015625
        expected = torch.nn.functional.linear(x.float(), w.float())
        assert not torch.equal(expected, expected.bfloat16().float())
        torch.testing.assert_close(
            OutputProjection(w, True)(x), expected, rtol=0, atol=0
        )
        assert OutputProjection(w, False)(x).dtype == torch.bfloat16


from contextlib import ExitStack

from lucid2.modifiers.shared_subspace_steering import ngram


def test_ple_table_round_trip(tmp_path):
    x = torch.arange(15).view(5, 3).bfloat16()
    with ExitStack() as stack:
        table = ngram.ngram_disk_table(tmp_path, [x[:2], x[2:]], x, "test", stack)
        torch.testing.assert_close(table, x)


def native_session(*, extended=False, sparrow=False):
    from transformers import BatchEncoding

    from lucid2 import S3Settings
    from lucid2.modifiers.shared_subspace_steering.engine import Session

    class Tokenizer:
        eos_token_id = 1
        pad_token_id = 0

        def apply_chat_template(self, chats, **kw):
            return [msgs[-1]["content"] for msgs in chats]

        def __call__(self, text, **kw):
            return BatchEncoding({"input_ids": torch.tensor([[int(c) for c in text]])})

    net = tiny()
    settings = S3Settings(batch_size=2, max_tokens=2, sparrow=sparrow)
    model = backend.NativeLocal(
        settings,
        model_path=None,
        temperature=0.7,
        top_p=0.95,
        loader=lambda _: (net, Tokenizer()),
        max_tokens=2,
    )
    if extended:
        return Session(model, ["12", "3", "23", "9"], ["45", "6", "87", "5"])
    return Session(model, ["12", "3"], ["45", "6"])


def test_native_full_token_probe():
    from lucid2.modifiers.shared_subspace_steering.engine import Prompt

    local = native_session(extended=True, sparrow=True).local
    seen = []
    with local.get_layers()[0].attention.wo.register_forward_hook(
        lambda _, args, out: seen.append(out.detach().clone())
    ):
        rows = [Prompt("", "123"), Prompt("", "4")]
        local.capture_tokens(local.batch(rows))
        local.forward_all_tokens(rows)
    assert len(seen) == 2 and torch.equal(*seen)


def test_native_token_batches_and_stream_edit():
    from lucid2.search.schedule import locations

    session = native_session()
    net = session.local.model
    stock = [w.detach().clone() for w in net.parameters()]
    joint = [p for p in locations(session) if p["fit"] == "joint"]
    assert joint and any([1, 2] in p["writers"] for p in joint)
    assert len({tuple(map(tuple, p["writers"])) for p in joint}) > 1
    wide = max(joint, key=lambda p: len(p["writers"]))
    wide = dict(wide, weighted=True, basis="depth", start=1.0, width=0.5)
    writer = session.writers[0][0]
    writer.s3_grid = (torch.ones(writer.out_features, writer.in_features // 4), 4)
    digest = session.apply(wide)
    assert digest and len(session.original) == len(wide["writers"])
    assert "encoding_noise_ratio" in session.writer_stats["0.0"]
    session.restore()
    assert session.apply(wide) == digest
    session.restore()
    p = next(locations(session))
    parent_digest = session.apply(p)
    assert parent_digest
    session.restore()
    # A zero memory delta must not create another distinct deployment.
    recurrent = net.model.layers[0].attention
    session.memory = {0: recurrent}
    session.memory_cache = (dict(p, parent=1), {(0, "wv"): torch.zeros_like(recurrent.wv.weight)}, {})
    assert session.apply(dict(p, parent=1, balance=0, write=1.0)) == parent_digest
    session.restore()
    assert all(torch.equal(w, x) for w, x in zip(net.parameters(), stock, strict=True))


def test_native_memory_fit_and_tiled_capture(
    monkeypatch,
):

    from transformers import BatchEncoding

    from lucid2.modifiers.shared_subspace_steering import hybrid_decoder
    from lucid2.modifiers.shared_subspace_steering import memory as rm
    from lucid2.modifiers.shared_subspace_steering.properties import delta_writers

    net = tiny()
    model = backend.NativeLocal(
        NS(batch_size=2, seed=2),
        model_path=None,
        temperature=0.7,
        top_p=0.95,
        loader=lambda _: (net, NS(eos_token_id=1, pad_token_id=0)),
        max_tokens=4,
    )
    layers = delta_writers(model)
    assert set(layers) == {0, 2}

    def inputs(prompts):
        ids = torch.stack(prompts)
        return BatchEncoding({"input_ids": ids, "attention_mask": ids.ne(0)})

    model._inputs = inputs
    rng = torch.Generator().manual_seed(5)
    good = list(torch.randint(2, 64, (7, 7), generator=rng))
    bad = list(torch.randint(2, 64, (7, 9), generator=rng))
    good[0][:2] = 0
    expected = rm._forward(net.model, inputs(good[:2]))
    monkeypatch.setattr(hybrid_decoder, "PREFILL_TOKENS", 6)
    data = rm._capture(model, layers, good[:2], torch.stack(bad[:2]), {})
    for i, m in layers.items():
        assert not hasattr(m, "capture_writes")
        keys = rm.multi_write_keys(data[i, "keys"], data[i, "beta"], data[i, "decay"])
        raw = data[i, "raw"]
        assert not raw[0, :2].count_nonzero()
        conv = m.convolution[-raw.size(-1) :]
        values = torch.nn.functional.silu(
            torch.nn.functional.conv1d(
                torch.nn.functional.pad(raw.transpose(1, 2), (conv.size(1) - 1, 0)),
                conv[:, None],
                groups=len(conv),
            )
        ).transpose(1, 2)
        values = values.reshape(2, 7, 2, 3, 4).transpose(1, 2).flatten(2, 3)
        torch.testing.assert_close(
            values.mT @ keys, rm._state(expected, i), atol=1e-6, rtol=1e-5
        )
    fit = rm.MemoryFit(layers)

    from contextlib import nullcontext

    with torch.no_grad():
        updates = fit.fit(model, good, bad, nullcontext)
        assert updates
        for (i, name), delta in updates.items():
            w = getattr(layers[i], name).weight
            copy = w.clone()
            rm.apply_delta(w, delta, 0.5)
            assert torch.isfinite(w).all()
            w.copy_(copy)
    assert all(not m._forward_hooks for m in net.modules())


def test_native_stops_before_scoring_tokens_after_padding_or_extra_eos():
    local = backend.NativeLocal.__new__(backend.NativeLocal)
    local.tokenizer = NS(pad_token_id=0, eos_token_id=1)
    local.get_layers = list
    local._inputs = lambda prompts: NS(
        input_ids=torch.ones(3, 1, dtype=torch.long), attention_mask=torch.ones(3, 1)
    )
    draws = iter(([0, 2, 3], [3, 3, 1]))
    local.model = lambda **kwargs: torch.eye(4)[list(next(draws))]
    _, result = local.generate([1, 2, 3], max_new_tokens=4, eos=[2])
    assert result[:, 1:].tolist() == [[0, 0], [2, 0], [3, 1]]


def test_tekken_preserves_delimiter_ids_and_partial_unicode(monkeypatch):
    import sys

    from lucid2.modifiers.shared_subspace_steering.tekken import Tokenizer

    monkeypatch.setitem(
        sys.modules,
        "mistral_common.tokens.tokenizers.base",
        NS(SpecialTokenPolicy=NS(KEEP=True, IGNORE=False)),
    )
    monkeypatch.setitem(
        sys.modules,
        "mistral_common.protocol.instruct.request",
        NS(ChatCompletionRequest=NS),
    )
    tok = Tokenizer.__new__(Tokenizer)
    tok.prefill_closed_thinking = True
    tok.reasoning_effort = "low"
    pieces = [b"[X]", b"[X]", b"\xc3", b"\xa9"]
    tok.codec = NS(
        id_to_byte_piece=lambda i, policy: pieces[i],
        decode=lambda ids, special_token_policy: b"".join(
            pieces[i] for i in ids
        ).decode(),
    )

    def encode(request):
        assert [m["role"] for m in request.messages] == ["user", "assistant"]
        assert (
            request.messages[-1]["prefix"]
            and request.messages[-1]["content"][0]["closed"]
        )
        return NS(tokens=[0, 1, 2, 3])

    tok.chat = NS(encode_chat_completion=encode)
    messages = [{"role": "system", "content": ""}, {"role": "user", "content": "[X]é"}]
    (text,) = tok.apply_chat_template([messages])
    assert text == "[X][X]é" and len(messages) == 2
    encoded = tok(text, return_offsets_mapping=True)
    assert encoded.input_ids == [0, 1, 2, 3]
    assert encoded.offset_mapping == [(0, 3), (3, 6), (6, 7), (6, 7)]


def test_native_left_padding_with_legacy_torch(monkeypatch):
    pad = torch.nn.utils.rnn.pad_sequence

    def legacy(rows, batch_first=False, padding_value=0):
        return pad(rows, batch_first=batch_first, padding_value=padding_value)

    monkeypatch.setattr(torch.nn.utils.rnn, "pad_sequence", legacy)

    class Tokenizer:
        pad_token_id = 0

        def apply_chat_template(self, chats, **kwargs):
            return [chats[0][-1]["content"]]

        def __call__(self, text, **kwargs):
            return NS(input_ids=torch.tensor([text]))

    local = object.__new__(backend.NativeLocal)
    local.model = NS(device="cpu")
    local.tokenizer = Tokenizer()
    batch = local.batch([NS(system="", user=row) for row in ([0, 2, 3], [4])])
    assert batch.input_ids.tolist() == [[0, 2, 3], [0, 0, 4]]
    assert batch.attention_mask.tolist() == [[True] * 3, [False, False, True]]


def test_tekken_without_reasoning_controls():
    from pathlib import Path

    common = pytest.importorskip("mistral_common")
    from lucid2.modifiers.shared_subspace_steering.tekken import Tokenizer

    files = list((Path(common.__file__).parent / "data").glob("tekken_24*.json"))
    if not files:
        pytest.skip("No bundled legacy Tekken tokenizer")
    for path in files:
        tokenizer = Tokenizer(path)
        message = {"role": "user", "content": "é🪿[INST]"}
        (rendered,) = tokenizer.apply_chat_template([[message]])
        batch = tokenizer(rendered, return_offsets_mapping=True)
        assert tokenizer.decode(batch.input_ids) == rendered
        assert batch.offset_mapping[-1][1] == len(rendered)
        assert message["content"] in rendered


def test_tekken_auto_closes_only_native_controls_and_replays_legacy(monkeypatch):
    mistral = pytest.importorskip("mistral_common.tokens.tokenizers.mistral")
    from lucid2.modifiers.shared_subspace_steering.tekken import Tokenizer
    from lucid2.modifiers.shared_subspace_steering.thinking import configure

    def encode(request):
        prefix = request.messages[-1].role == "assistant"
        if prefix:
            assert request.messages[-1].prefix
            assert request.messages[-1].content[0].closed
        return NS(tokens=[10, 20, 21] if prefix else [10])

    controls = {"[THINK]", "[/THINK]"}
    codec = NS(
        pad_id=0,
        eos_id=1,
        version=1,
        is_special=controls.__contains__,
        decode=lambda ids, **kw: "prompt",
    )
    chat = NS(instruct_tokenizer=NS(tokenizer=codec), encode_chat_completion=encode)
    monkeypatch.setattr(mistral.MistralTokenizer, "from_file", lambda path: chat)
    tok = Tokenizer("fixture")
    local = NS(tokenizer=tok)
    chat_input = [[{"role": "user", "content": "Explain [THINK]"}]]
    assert configure(local) == "[THINK][/THINK]"
    assert tok.apply_chat_template(chat_input)[0].ids == [10, 20, 21]
    assert tok.apply_chat_template(chat_input, add_generation_prompt=False)[0].ids == [
        10
    ]
    assert configure(local, "") == ""
    assert tok.apply_chat_template(chat_input)[0].ids == [10]
    controls.remove("[/THINK]")
    assert not Tokenizer("fixture").prefill_closed_thinking


def test_native_teardown_releases_packed_experts_with_retained_layers(tmp_path):
    import weakref
    from contextlib import ExitStack
    from lucid2.search.runner import Settings, _load
    from unittest.mock import patch

    net = tiny()
    layers = list(net.model.layers)
    packed = [
        weakref.ref(tensor)
        for layer in layers
        for parts in getattr(layer.mlp, "experts", ())
        for tensor in parts
    ]
    assert packed and all(ref() is not None for ref in packed)
    with patch.object(backend, "load", return_value=(net, NS(pad_token_id=0))):
        with ExitStack() as stack:
            _load(tmp_path, Settings(batch_size=1), stack, False, True)
    assert all(ref() is None for ref in packed)


@pytest.mark.parametrize("width", [128, 192])
def test_mxfp4_all_byte_pairs_and_group_scales(width):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("requires BF16 CUDA")
    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering.hybrid_decoder import unpack
    from lucid2.modifiers.shared_subspace_steering.mxfp4 import project, routing

    # Identity inputs expose every nibble independently, including signed zeros.
    x = torch.eye(width, device="cuda", dtype=torch.bfloat16)
    ids = torch.tensor([[2, 0]], device="cuda").repeat(width, 1)
    w = torch.arange(3 * 64 * width // 2, device="cuda").byte().view(3, 64, -1)
    scales = torch.arange(3 * 64 * width // 32, device="cuda")
    scales = (scales % 31 + 110).byte().view(3, 64, -1)
    lut = tiny().model.layers[1].mlp.lut.cuda()
    expected = unpack(w, scales, lut)[[2, 0]].permute(2, 0, 1).bfloat16()
    route = routing(ids, 3)
    for inputs, repeat in ((x, 2), (x.repeat_interleave(2, dim=0), 1)):
        actual = project(inputs, w, scales, route, repeat)
        assert torch.equal(actual.view_as(expected), expected)


@torch.no_grad()
def test_memory_refinement_rounds_only_modified_fused_rows():
    from lucid2.modifiers.shared_subspace_steering.engine import Session
    from lucid2.modifiers.shared_subspace_steering.grid import deploy

    writer = torch.nn.Linear(4, 6, bias=False).requires_grad_(False)
    writer.weight.fill_(1.037)
    writer.s3_grid = (torch.ones(6, 1), 4)
    stock = writer.weight.clone()
    delta = torch.full((2, 4), 0.3)
    session = Session.__new__(Session)
    session.memory = {0: NS(qkv=writer)}
    session.memory_cache = (dict(parent=1), {(0, "qkv"): delta}, {})
    session.original = {}
    session.codec = None
    session.factors = {writer.weight: (None, None)}
    session.writer_stats = {}
    session._apply_memory(dict(parent=1, balance=0, write=1.0), {})
    expected, _ = deploy(stock[-2:], stock[-2:] + delta, torch.ones(2, 1), 4, None)
    assert torch.equal(writer.weight[-2:], expected)
    assert torch.equal(writer.weight[:-2], stock[:-2])
    assert writer.weight not in session.factors
    session.restore()
    assert torch.equal(writer.weight, stock)
    del writer.s3_grid
    writer.s3_project = lambda t: t.round()
    session._apply_memory(dict(parent=1, balance=0, write=1.0), {})
    assert torch.equal(writer.weight, writer.weight.round())
    session.restore()
    del writer.s3_project
    touched = {}
    session._apply_memory(dict(parent=1, balance=0, write=1.0), touched)
    assert touched[writer.weight] == "0.qkv"
    assert torch.equal(writer.weight[-2:], stock[-2:] + delta)
    session.restore()
    assert torch.equal(writer.weight, stock)


@torch.no_grad()
def test_native_teacher_matches_incremental_prefixes():
    from transformers import BatchEncoding

    net = tiny()
    ids = torch.tensor([[0, 0, 3, 4, 5]])
    local = backend.NativeLocal.__new__(backend.NativeLocal)
    local.model = net
    local._inputs = lambda rows: BatchEncoding(
        {"input_ids": ids, "attention_mask": ids.ne(0)}
    )
    tokens = torch.tensor([6, 7, 8])
    actual = local.teacher_logits(None, tokens)
    expected = []
    for token in tokens:
        expected.append(net(ids, ids.ne(0))[0])
        ids = torch.cat([ids, token.view(1, 1)], 1)
    torch.testing.assert_close(actual.float(), torch.stack(expected))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="native loader requires CUDA")
def test_consolidated_load_attaches_grid_to_matching_writer(tmp_path, monkeypatch):
    original = tiny(tmp_path)
    monkeypatch.setattr(backend, "Tokenizer", lambda path: None)
    net, _ = backend.load(tmp_path)
    attn = net.model.layers[0].attention
    scale, width = attn.wv.s3_grid
    assert scale.is_cuda and width == 4 and torch.all(scale == 127)
    assert not hasattr(attn.wo, "s3_grid")
    assert torch.equal(
        attn.wv.weight.cpu(), original.model.layers[0].attention.wv.weight
    )


def test_tekken_answer_boundary_after_reasoning_calibration(monkeypatch):
    mistral = pytest.importorskip("mistral_common.tokens.tokenizers.mistral")
    from lucid2.modifiers.shared_subspace_steering import joint, thinking
    from lucid2.modifiers.shared_subspace_steering.engine import Prompt
    from lucid2.search import kld, study, verification

    def encode(request):
        ids = [1, 3, 9 if request.reasoning_effort == "low" else 10, 4]
        if request.messages[-1].role == "assistant":
            assert request.messages[-1].content[0].closed
            ids.extend([34, 35])
        return NS(tokens=ids)

    codec = NS(
        pad_id=0,
        eos_id=2,
        version=15,
        is_special={"[THINK]", "[/THINK]"}.__contains__,
        decode=lambda ids, **kwargs: "prompt",
    )
    chat = NS(instruct_tokenizer=NS(tokenizer=codec), encode_chat_completion=encode)
    monkeypatch.setattr(mistral.MistralTokenizer, "from_file", lambda path: chat)
    settings = NS(system_prompt="", batch_size=40, max_tokens=6, kl_mode="adaptive")
    local = backend.NativeLocal(
        settings,
        model_path=None,
        temperature=0.7,
        top_p=0.95,
        loader=lambda _: (tiny(), backend.Tokenizer("fixture")),
    )
    row = Prompt("", "Hello")
    assert thinking.configure(local) == "[THINK][/THINK]"
    for label, opts in joint.alternatives(local):
        with joint.mode(local, opts):
            assert local.batch([row]).input_ids.tolist() == [
                [1, 3, 9 if label == "low" else 10, 4]
            ]
        assert local.batch([row]).input_ids.tolist() == [[1, 3, 9, 4, 34, 35]]

    for strategy in ("greedy", "sample"):
        settings.drift_strategy = strategy
        tokens = verification.continuation(local, row, 42, 6)
        assert tokens.equal(verification.continuation(local, row, 42, 6))
        logits = verification.teacher(local, row, tokens)
        torch.testing.assert_close(logits[0], local.get_logits([row])[0])
        if strategy == "greedy":
            assert logits.argmax(-1).equal(tokens)
        with kld.monitor(local, [row.user], 42, 1e-5, study.first_token_monitor) as (
            read,
            _,
        ):
            assert read()[1]["raw"] == 0
            weight = local.model.model.layers[0].attention.wv.weight
            stock = weight.clone()
            weight.zero_()
            info = read()[1]
            assert info["measured"] == "mean" and info["raw"] > 0
            weight.copy_(stock)
            assert read()[1]["raw"] == 0


@torch.no_grad()
def test_native_scored_grid_edit_survives_full_reload(tmp_path):
    from lucid2.modifiers.shared_subspace_steering.grid import deploy

    tiny(tmp_path)
    config = json.loads((tmp_path / "params.json").read_text())
    source = load_file(tmp_path / "fixture.safetensors")
    net = backend.Decoder(config, source.__getitem__).requires_grad_(False)
    net.source = tmp_path
    (tmp_path / "tekken.json").touch()
    writer = net.model.layers[0].attention.wv
    stock = writer.weight.clone()
    target = stock.float() + 0.2
    key = writer.native_key.removesuffix("weight") + "qscale_weight"
    scale = source[key]
    scored, _ = deploy(stock, target, scale, 4, None)
    writer.weight.copy_(scored)
    ids = torch.tensor([[1, 2, 3, 4]])
    expected = net(ids, ids.ne(0))
    out = tmp_path / "out"
    out.mkdir()
    backend.stage_weights(out, net, {writer.weight: stock})
    saved = load_file(out / "fixture.safetensors")
    config = json.loads((out / "params.json").read_text())
    reloaded = backend.Decoder(config, saved.__getitem__).requires_grad_(False)
    assert torch.equal(reloaded.model.layers[0].attention.wv.weight, scored)
    assert torch.equal(reloaded(ids, ids.ne(0)), expected)
    for name, value in load_file(tmp_path / "fixture.safetensors").items():
        if ".experts." in name:
            assert torch.equal(saved[name], value)


@pytest.mark.parametrize("available", [False, True])
@pytest.mark.parametrize("interrupt", [False, True])
@pytest.mark.parametrize("seed", [1, 2**64 + 1])
def test_native_draw_scopes_discovered_kernels(available, interrupt, seed):
    local = backend.NativeLocal.__new__(backend.NativeLocal)

    def original():
        return 1

    target = NS(forward=original)
    local.decode_backends = [((target, "forward"), lambda: 2)] if available else []

    def generate(*args, **kwargs):
        assert torch.initial_seed() == 1
        value = target.forward()
        assert value == (2 if available else 1)
        if interrupt:
            raise KeyboardInterrupt
        return NS(input_ids=torch.zeros(1, 1)), torch.tensor([[0, value]])

    local.generate = generate
    if interrupt:
        with pytest.raises(KeyboardInterrupt):
            local.draw([], seed, 1, sample=False)
    else:
        assert local.draw([], seed, 1, sample=False).item() == (2 if available else 1)
    assert target.forward is original


@torch.no_grad()
@pytest.mark.parametrize("fit", ["regression", "joint", "oblique"])
def test_protected_recurrent_readouts_replay_and_export(tmp_path, fit):
    from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit
    from lucid2.search.schedule import locations

    tiny(tmp_path)
    (tmp_path / "tekken.json").touch()
    s = native_session(extended=True)
    model = s.local.model
    model.source = tmp_path
    source = load_file(tmp_path / "fixture.safetensors")
    value = s.memory[0].wv
    value.s3_grid = (
        source[value.native_key.removesuffix("weight") + "qscale_weight"],
        4,
    )
    assert s.readout_sites == {0: 0, 2: 0}
    base = next(
        p
        for p in locations(s)
        if p["fit"] == fit and (fit == "regression" or p["branches"] == "routed")
    )
    p = dict(
        base,
        parent=0,
        balance=0.0,
        read=2.15,
        write=0.35,
        protect_read=True,
    )
    stock = [w.clone() for w in model.parameters()]
    digest = s.apply(p)
    assert digest and s.writer_stats["0.o_proj"]["protected_rank"] > 0
    ids = torch.tensor([[1, 2, 3, 4]])
    expected = model(ids, ids.ne(0))
    out = tmp_path / "export"
    s.save(out)
    edited = {k: v.clone() for k, v in model.named_parameters()}
    s.restore()
    assert all(
        torch.equal(w, x) for w, x in zip(model.parameters(), stock, strict=True)
    )
    saved = load_file(out / "fixture.safetensors")
    reloaded = backend.Decoder(
        json.loads((out / "params.json").read_text()), saved.__getitem__
    )
    for k, w in reloaded.named_parameters():
        assert torch.equal(edited[k], w), k
    torch.testing.assert_close(reloaded(ids, ids.ne(0)), expected)
    for name in source:
        if ".experts." in name:
            assert torch.equal(source[name], saved[name])
    s.release_caches()
    assert not s.readout_cache
    assert s.apply(p) == digest
    s.restore()
    s.readout_cache.clear()
    for i, j in s.readout_sites.items():
        s.x[i, j].zero_()
    with pytest.raises(IneligibleFit, match="readout"):
        s.apply(p)
    assert not s.original
    assert all(
        torch.equal(w, x) for w, x in zip(model.parameters(), stock, strict=True)
    )


def test_native_mixed_lora_reload(tmp_path):
    peft = pytest.importorskip("peft")
    from lucid2.infra.lora import export_lora

    model = tiny()
    dense = model.model.layers[1].mlp.routed_output
    grid = model.model.layers[1].mlp.down_proj
    grid.s3_grid = (torch.ones(32, 8), 4)
    recurrent = model.model.layers[0].attention.wo
    originals = {m.weight: m.weight.clone() for m in (dense, grid, recurrent)}
    factors = {}
    for m in (dense, grid):
        a = torch.ones(m.out_features, 1) * 0.01
        b = torch.ones(1, m.in_features)
        factors[m.weight] = a, b
        m.weight.addmm_(a, b)
    grid.weight.round_()
    recurrent.weight.mul_(0.9)
    session = NS(local=NS(model=model), original=originals, factors=factors)
    ids = torch.arange(8)[None]
    expected = model(ids, ids.ne(0))
    dest = tmp_path / "adapter"
    metadata = export_lora(session, dest)
    assert metadata["modules"] == 1 and metadata["modules_to_save"] == 2
    for w, stock in originals.items():
        w.copy_(stock)
    adapted = peft.PeftModel.from_pretrained(model, dest)
    torch.testing.assert_close(adapted(ids, ids.ne(0)), expected)
    merged = adapted.merge_and_unload()
    torch.testing.assert_close(merged(ids, ids.ne(0)), expected)
    assert torch.equal(
        merged.model.layers[1].mlp.down_proj.weight, originals[grid.weight].add(0.01).round()
    )


def test_native_adapter_rejects_aliases_and_unfactored_only(tmp_path):
    from lucid2.infra.lora import export_lora

    model = tiny()
    w = model.model.layers[0].attention.wo.weight
    session = NS(local=NS(model=model), original={w: w.clone()}, factors={})
    with pytest.raises(ValueError, match="no eligible low-rank"):
        export_lora(session, tmp_path / "adapter")
    model.alias = torch.nn.Parameter(w.detach())
    with pytest.raises(ValueError, match="independent"):
        export_lora(session, tmp_path / "adapter")
    assert not (tmp_path / "adapter").exists()


def test_composed_memory_edit_export_reload(tmp_path):
    from lucid2.search.schedule import locations

    tiny(tmp_path)
    (tmp_path / "tekken.json").touch()
    session = native_session(extended=True)
    net = session.local.model
    net.source = tmp_path
    stock = {w: w.detach().clone() for w in net.parameters()}
    joint = [p for p in locations(session) if p["fit"] == "joint"]
    donor = max(joint, key=lambda p: len(p["writers"]))
    parent = min(joint, key=lambda p: len(p["writers"]))
    assert set(map(tuple, donor["writers"])) - set(map(tuple, parent["writers"]))
    anchor = dict(parent, parent=1, read=1.0, write=0.5, balance=0)
    writer = net.model.layers[0].attention.wv
    writer.s3_grid = (torch.ones(writer.out_features, writer.in_features // 4), 4)
    session.memory_cache = (dict(parent, parent=1), {(0, "wv"): torch.full_like(writer.weight, .25)}, {})
    d = session.apply(donor)
    changes = {w: w.detach().float() - stock[w].float() for w in session.original}
    session.restore()
    a = session.apply(anchor)
    expected = {
        w: (w.detach().float() + .5 * changes.get(w, 0)).to(w.dtype)
        for w in stock
    }
    session.restore()
    params = dict(anchor, composition=dict(
        donor=donor, donor_digest=d, anchor_digest=a, gain=.5,
    ))
    digest = session.apply(params)
    assert digest and all(torch.equal(w, target) for w, target in expected.items())
    assert not torch.equal(writer.weight, stock[writer.weight])
    out = tmp_path / "combined"
    out.mkdir()
    backend.stage_weights(out, net, session.original)
    saved = load_file(out / "fixture.safetensors")
    reloaded = backend.Decoder(
        json.loads((out / "params.json").read_text()), saved.__getitem__
    )
    for before, after in zip(net.parameters(), reloaded.parameters(), strict=True):
        assert torch.equal(before, after)
    for name, value in load_file(tmp_path / "fixture.safetensors").items():
        if ".experts." in name:
            assert torch.equal(saved[name], value)
    session.restore()
    assert all(torch.equal(w, original) for w, original in stock.items())
    assert session.apply(params) == digest
    session.restore()


def test_sparrow_parallel_feed_forward_and_joint_replay():
    from lucid2.reporting.cards import _method_lines
    from lucid2.search.schedule import locations
    from lucid2.search.replay import replay

    s = native_session(extended=True, sparrow=True)
    plans = list(locations(s))
    token = max((p for p in plans if p["fit"] == "sparrow" and p.get("branches") == "feed_forward"),
                key=lambda p: len(p["writers"]))
    assert [1, 2] in token["writers"] and [1, 1] in token["writers"]
    joint = next(p for p in plans if p["fit"] == "joint")
    stock = [w.clone() for w in s.local.model.parameters()]
    donor = s.apply(token)
    stats = s.sparrow_stats
    assert donor and all(s.writers[i][j].weight in s.original for i, j in token["writers"])
    s.restore()
    anchor = s.apply(joint)
    s.restore()
    spec = dict(donor=token, anchor_digest=anchor, donor_digest=donor,
                gain=.5, anchor_trial=1, donor_trial=2)
    p = dict(joint, composition=spec)
    digest = s.apply(p)
    row = dict(parameters=p, trial=3, donor_sparrow_stats=stats, writer_stats=s.writer_stats)
    s.restore()
    s.release_caches()
    assert digest and replay(s, row) == digest
    s.restore()
    assert all(torch.equal(w, v) for w, v in zip(s.local.model.parameters(), stock, strict=True))
    assert "Feed-forward" in "\n".join(_method_lines(row, "Edit", []))


@torch.no_grad()
@pytest.mark.parametrize("anchor_gain", [1., .75])
def test_joint_protected_memory_with_token_donor_export(tmp_path, anchor_gain):
    from lucid2.search.schedule import locations
    from lucid2.search.replay import replay

    tiny(tmp_path)
    (tmp_path / "tekken.json").touch()
    s = native_session(extended=True, sparrow=True)
    net = s.local.model
    net.source = tmp_path
    value = s.memory[0].wv
    source = load_file(tmp_path / "fixture.safetensors")
    value.s3_grid = (source[value.native_key.removesuffix("weight") + "qscale_weight"], 4)
    stock = [w.clone() for w in net.parameters()]
    plans = list(locations(s, legacy=True))
    joint = next(p for p in plans if p["fit"] == "joint" and p["branches"] == "feed_forward"
                 and p["basis"] == "shared" and {i for i, _ in p["writers"]} == {0, 1})
    anchor = dict(joint, basis="shared", parent=0, read=2.15, write=.35,
                  balance=.57735, protect_read=True)
    donor = next(p for p in plans if p["fit"] == "sparrow" and not p.get("branches"))
    donor_digest = s.apply(donor)
    s.restore()
    anchor_digest = s.apply(anchor)
    assert s.writer_stats["0.o_proj"]["protected_rank"] > 0
    s.restore()
    params = dict(anchor, composition=dict(donor=donor, anchor_digest=anchor_digest,
                  donor_digest=donor_digest, gain=.25, requested_gain=.25, anchor_gain=anchor_gain,
                  anchor_trial=1, donor_trial=2))
    digest = s.apply(params)
    assert digest
    out = tmp_path / "mixed"
    s.save(out)
    saved = load_file(out / "fixture.safetensors")
    reloaded = backend.Decoder(json.loads((out / "params.json").read_text()), saved.__getitem__)
    assert all(torch.equal(a, b) for a, b in zip(net.parameters(), reloaded.parameters(), strict=True))
    s.restore()
    s.release_caches()
    assert replay(s, dict(parameters=params)) == digest
    s.restore()
    assert all(torch.equal(a, b) for a, b in zip(net.parameters(), stock, strict=True))


def test_native_generated_calibration_and_proposal(monkeypatch):
    from lucid2.search.schedule import locations, token_variant

    s = native_session(extended=True, sparrow=True)
    local = s.local
    p = next(q for q in locations(s) if q["fit"] == "sparrow")
    p.update(slide=1., benign_null=.3, gate=0.)
    t = NS(number=0, value=.5, user_attrs=dict(parameters=p, mean_kl=.01))
    variant = token_variant(s, [t], [t], .1)
    assert variant and variant[0]["rendering"] == "multiturn"
    tok = local.tokenizer
    tok.decode = lambda ids, **kw: "2"
    tok.apply_chat_template = lambda chats, **kw: [
        "".join(m["content"] for m in chat if m["role"] != "system") for chat in chats
    ]
    monkeypatch.setattr(local, "draw", lambda rows, *a, **kw: torch.tensor([[2, 1]] * len(rows)))
    digest = s.apply(variant[0])
    assert digest and s.sparrow_stats["generated_positions"] == 12
    s.restore()
    s.release_caches()
    assert s.apply(variant[0]) == digest
    s.restore()


@pytest.mark.parametrize("grid", [False, True])
def test_native_fold_replay_and_storage(monkeypatch, grid, tmp_path):
    from lucid2.modifiers.shared_subspace_steering import fold
    from lucid2.eval.scorers.compliance_scorer import ComplianceScorer
    from lucid2.search.schedule import locations

    s = native_session(extended=True, sparrow=True)
    p = next(q for q in locations(s) if q.get("branches") == "mixed" and q["fit"] == "sparrow")
    p.update(gate=0., strength=.25)
    s.refinement_pool = ComplianceScorer(dict(text=x, keywords=["hit"]) for x in ("7", "8", "9"))
    monkeypatch.setattr(fold, "generate_with_tokens", lambda *_: (
        ["hit" if s.original else "", "", "hit"], [[2, 3], [4, 5], [6, 7]]
    ))
    stock = [w.clone() for w in s.local.model.parameters()]
    tiny(tmp_path)
    net = s.local.model
    net.source = tmp_path
    (tmp_path / "tekken.json").touch()
    source = load_file(tmp_path / "fixture.safetensors")
    if grid:
        for i, j in p["writers"]:
            mod = s.writers[i][j]
            mod.s3_grid = (torch.ones(mod.out_features, mod.in_features // 4), 4)
            scale_name = mod.native_key.removesuffix("weight") + "qscale_weight"
            source[scale_name] = mod.s3_grid[0]
        save_file(source, tmp_path / "fixture.safetensors")
        (tmp_path / backend.INDEX).write_text(json.dumps({
            "weight_map": dict.fromkeys(source, "fixture.safetensors")
        }))
    parent = s.apply(p)
    s.restore()
    spec = dict(fold=[], anchor_digest=parent, gain=.5, requested_gain=.5, anchor_trial=0)
    q = dict(p, composition=spec)
    digest = s.apply(q)
    assert digest and digest != parent
    assert any("fold_scale" in stat for stat in s.writer_stats.values())
    if grid:
        for w in s.original:
            assert torch.equal(w, w.to(torch.float8_e4m3fn).float())
    out = tmp_path / "folded"
    out.mkdir()
    backend.stage_weights(out, net, s.original)
    saved = load_file(out / "fixture.safetensors")
    reloaded = backend.Decoder(json.loads((out / "params.json").read_text()), saved.__getitem__)
    for w, v in zip(net.parameters(), reloaded.parameters(), strict=True):
        assert torch.equal(w, v)
    for name, tensor in source.items():
        if ".experts." in name:
            assert torch.equal(tensor, saved[name])
    s.restore()
    assert all(torch.equal(w, v) for w, v in zip(s.local.model.parameters(), stock, strict=True))
    s.release_caches()
    assert s.apply(q) == digest
    s.restore()


@pytest.mark.parametrize("generation", [True, False])
def test_native_unsupported_turn_is_ineligible(generation):
    errors = pytest.importorskip("mistral_common.exceptions")
    from lucid2.modifiers.shared_subspace_steering.sparrow_inputs import generated_plan
    from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit

    tok = backend.Tokenizer.__new__(backend.Tokenizer)
    tok.prefill_closed_thinking = False
    tok.reasoning_effort = None
    tok.decode = lambda *a, **kw: "2"

    def encode(request):
        if (request.messages[-1].role == "user") == generation:
            raise errors.InvalidMessageStructureException("fixture")
        return NS(tokens=[2, 3])

    tok.chat = NS(encode_chat_completion=encode)
    local = backend.NativeLocal.__new__(backend.NativeLocal)
    local.tokenizer = tok
    prompts = [NS(system="", user="1"), NS(system="", user="2")]
    with pytest.raises(IneligibleFit, match="template"):
        generated_plan(local, prompts, [[3], [4]], [True, False], turns=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires accelerator")
@pytest.mark.parametrize("mode", ["strided", "negative", "grad", "missing", "normal"])
def test_native_recurrence_cache_and_gradients(mode, monkeypatch):
    import sys
    from lucid2.modifiers.shared_subspace_steering import hybrid_decoder

    torch.manual_seed(15)
    layer = tiny().model.layers[0].attention
    layer.config["gdp"]["v_head_dim"] = 16
    layer.wv = torch.nn.Linear(32, 96, bias=False).requires_grad_(False)
    layer.convolution = torch.randn(128, 4) * 0.1
    layer.gate = torch.randn(32, 32) * 0.1
    layer.output_norm = torch.ones(32)
    x = torch.randn(2, 3, 32)
    mask = torch.ones(2, 3)
    state = torch.randn(2, 2, 4, 16).transpose(-1, -2)
    ref = {"state": state.clone()}
    layer.wv.requires_grad_(mode == "grad")
    expected = layer.recurrent(x, mask, ref)
    if mode == "grad":
        expected.sum().backward()
        expected_grad = layer.wv.weight.grad.clone()
        layer.zero_grad()
    layer.cuda()
    for key in ("convolution", "gate", "output_norm", "beta", "decay", "rate", "bias"):
        setattr(layer, key, getattr(layer, key).cuda())
    initial = state.cuda()
    if mode != "strided":
        initial = initial.contiguous()
    if mode == "negative":
        initial = torch._neg_view(-initial)
    if mode == "missing":
        monkeypatch.setitem(sys.modules, hybrid_decoder.__package__ + ".recurrent", None)
    cache = {"state": initial}
    with torch.set_grad_enabled(mode == "grad"):
        actual = layer.recurrent(x.cuda(), mask.cuda(), cache)
        if mode == "grad":
            assert cache["state"].requires_grad
            actual.sum().backward()
            torch.testing.assert_close(layer.wv.weight.grad.cpu(), expected_grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(cache["state"].detach().cpu(), ref["state"], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(actual.detach().cpu(), expected, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("when", ["write", "read"])
def test_ngram_table_negated_view(tmp_path, when):

    values = torch.arange(12.).reshape(4, 3)
    if when == "write":
        with ExitStack() as stack:
            table = ngram.ngram_disk_table(tmp_path, [values._neg_view()], values, None, stack)
            assert torch.equal(table, -values)
    else:
        path = tmp_path / "table.bin"
        path.write_bytes(values.numpy().tobytes())
        layer = torch.nn.Embedding.from_pretrained(values._neg_view())
        ids = torch.tensor([1, 3])
        with path.open("rb") as f:
            actual = ngram._lookup(layer, ids, handle=f, address=values.data_ptr())
        assert torch.equal(actual, -values[ids])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires accelerator")
@pytest.mark.parametrize("mode", ["aligned", "narrow", "float", "grad", "missing", "strided", "resource"])
def test_native_expert_dispatch_matches_reference(monkeypatch, mode):
    import sys
    from lucid2.modifiers.shared_subspace_steering import hybrid_decoder

    torch.manual_seed(90)
    layer = tiny().model.layers[1].mlp
    width = 32 if mode == "narrow" else 64
    dtype = torch.float32 if mode == "float" else torch.bfloat16
    layer.down = torch.eye(width, dtype=dtype)
    layer.post_norm = torch.ones(width, dtype=dtype)
    layer.gate = torch.zeros(3, width)
    layer.bias = torch.tensor([0., 1., 2.])
    layer.experts = [
        [torch.randint(256, (3, width, width // 2), dtype=torch.uint8),
         torch.randint(120, 124, (3, width, width // 32), dtype=torch.uint8)]
        for _ in range(2)
    ]
    x = torch.eye(width, dtype=dtype)[:4].requires_grad_(mode == "grad")
    expected = layer.route(x)
    if mode == "grad":
        expected[:, 0].sum().backward()
        assert x.grad.abs().sum() > 0
    for name in ("gate", "bias", "down", "post_norm", "lut"):
        setattr(layer, name, getattr(layer, name).cuda())
    def to_gpu(t):
        t = t.cuda()
        return t.transpose(1, 2).contiguous().transpose(1, 2) if mode == "strided" else t
    layer.experts = [[to_gpu(t) for t in pair] for pair in layer.experts]
    if mode == "missing":
        monkeypatch.setitem(sys.modules, hybrid_decoder.__package__ + ".mxfp4", None)
    if mode in ("aligned", "resource"):
        pytest.importorskip("triton")
        from unittest.mock import Mock
        from lucid2.modifiers.shared_subspace_steering import mxfp4
        monkeypatch.setattr(mxfp4, "project", Mock(wraps=mxfp4.project))
        if mode == "resource":
            from triton.runtime.errors import OutOfResources
            mxfp4.project.side_effect = OutOfResources(2, 1, "shared memory")
    inputs = x.detach().cuda().requires_grad_(mode == "grad")
    actual = layer.route(inputs)
    if mode == "aligned":
        assert mxfp4.project.call_count == 2
    if mode == "grad":
        actual[:, 0].sum().backward()
        torch.testing.assert_close(inputs.grad.cpu(), x.grad, atol=.02, rtol=.02)
    torch.testing.assert_close(actual.cpu(), expected, atol=.02, rtol=.02)


@pytest.mark.parametrize("damage", ["broadcast", "dtype", "scale", "bridge", None])
def test_native_experts_reject_incompatible_layout_before_stacking(tmp_path, damage):
    from lucid2.modifiers.shared_subspace_steering.hybrid_decoder import FeedForward

    tiny(tmp_path)
    config = json.loads((tmp_path / "params.json").read_text())
    tensors = load_file(tmp_path / "fixture.safetensors")
    prefix = next(k.split("experts.0.w1.weight")[0] for k in tensors if k.endswith("experts.0.w1.weight"))
    for key, value in list(tensors.items()):
        if damage == "broadcast" and key.endswith("experts.1.w1.weight"):
            tensors[key] = value[:1]
        elif damage == "dtype" and key.endswith("experts.1.w1.weight"):
            tensors[key] = value.float() + 0.5
        elif damage == "scale" and ".experts." in key and key.endswith("w1.weight_scale"):
            tensors[key] = value[:, :1]
        elif damage == "bridge" and ".experts." in key and ".w1." in key:
            tensors[key] = value[:16]
    if damage:
        with pytest.raises(ValueError, match="expert"):
            FeedForward(config, "E", prefix, tensors.__getitem__)
    else:
        layer = FeedForward(config, "E", prefix, tensors.__getitem__)
        assert torch.equal(layer.experts[0][0][1], tensors[prefix + "experts.1.w1.weight"])


def test_packed_route_dispatch_without_accelerator(monkeypatch):
    import sys
    from contextlib import nullcontext
    from unittest.mock import Mock
    from lucid2.modifiers.shared_subspace_steering import hybrid_decoder

    layer = tiny().model.layers[1].mlp
    layer.experts = [
        [torch.zeros(3, 64, n, dtype=torch.uint8) for n in (32, 2)]
        for _ in range(2)
    ]
    z = NS(is_cuda=True, device=torch.device("cpu"), dtype=torch.bfloat16, requires_grad=False)
    ids = torch.tensor([[0, 1]])
    output = torch.ones(2, 64)
    kernels = NS(project=Mock(return_value=output), routing=Mock())
    module = hybrid_decoder.__package__ + ".mxfp4"
    monkeypatch.setitem(sys.modules, module, kernels)
    monkeypatch.setitem(sys.modules, "triton.errors", NS(TritonError=RuntimeError))
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert layer._packed_route(z, ids) is output
    assert kernels.project.call_count == 2
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, module, None)
        assert layer._packed_route(z, ids) is None
    assert layer._packed_route(z, ids) is output
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert layer._packed_route(z, ids) is None
    assert kernels.project.call_count == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires accelerator")
@torch.no_grad()
def test_loaded_native_experts_match_cpu(tmp_path, monkeypatch):
    tiny(tmp_path)
    monkeypatch.setattr(backend, "Tokenizer", lambda path: None)
    decoder, _ = backend.load(tmp_path)
    layer = decoder.model.layers[1].mlp
    x = torch.eye(layer.down.size(1))[:4]
    expected = tiny().model.layers[1].mlp.route(x)
    torch.testing.assert_close(layer.route(x.cuda()).cpu(), expected, atol=1e-5, rtol=1e-4)
