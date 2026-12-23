"""Rotated ternary archive and storage tests using synthetic weights only."""

import json

import pytest

torch = pytest.importorskip("torch")
save_file = pytest.importorskip("safetensors.torch").save_file

from lucid2.infra.weight_format import fingerprint


def test_ternary_layout(tmp_path):
    (tmp_path / "pack.json").write_text(
        json.dumps({"format": "glimmer-ternary-v2", "layers": 1})
    )
    for name in ("embedding", "head", "layer-00", "scales"):
        save_file({"x": torch.ones(2)}, tmp_path / f"{name}.st")
    original = fingerprint(tmp_path)
    save_file({"x": torch.ones(2).half()}, tmp_path / "scales.st")
    assert fingerprint(tmp_path) != original
    (tmp_path / "head.st").unlink()
    with pytest.raises(ValueError, match="shard"):
        fingerprint(tmp_path)


def _parts(n, k, bits=0):
    def data(*shape, high=256):
        return torch.randint(high, shape, dtype=torch.uint8)

    d = torch.linspace(0.25, 1.5, k).half()
    if bits:
        q = data(n, k * bits // 8)
        return {
            "q": q.char() if bits == 8 else q,
            "s": torch.full((n, k // 64), 0.001, dtype=torch.float16),
            "d": d,
        }
    return {
        "q": data((n * k + 4) // 5, high=243),
        "g": data(n, k // 64),
        "s": data(n, k // 128, high=60) + 98,
        "r": torch.full((n, 1), 0.02, dtype=torch.float16),
        "d": d,
    }


def test_exact_storage_and_projection():
    from lucid2.modifiers.shared_subspace_steering import ternary_codec as tc

    torch.manual_seed(93)
    parts = _parts(7, 1024)
    q, g, s, r, d = [parts[k] for k in "qgsrd"]
    w = tc.decode(q, g, s, r, d)
    stock = tc.fit(w, q, g, s, r, d)
    assert all(torch.equal(a, b) for a, b in zip(stock, (q, g, s), strict=True))
    target = w.float().clone()
    target[0].neg_()
    target[1].mul_(1.5)
    target[2, :128].zero_()
    update = tc.fit(target, q, g, s, r, d)
    actual = tc.decode(*update, r, d)
    assert torch.equal(actual[3:], w[3:])
    assert torch.equal(actual[0], -w[0])
    assert (actual - target).norm() < (w - target).norm() / 3
    assert all(not torch.equal(a, b) for a, b in zip(update, stock, strict=True))


def test_invalid_trits_or_layout_rejected():
    from lucid2.modifiers.shared_subspace_steering.ternary_linear import validate

    parts = _parts(2, 512)
    parts["q"][0] = 243
    with pytest.raises(ValueError, match="codes"):
        validate(parts, (2, 512), 0)
    parts["q"][0] = 0
    parts["s"] = parts["s"].half()
    with pytest.raises(ValueError, match="component"):
        validate(parts, (2, 512), 0)


@pytest.mark.parametrize("bits", [0, 4, 8])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm required")
def test_portable_decode(bits):
    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering import ternary_codec as tc
    from lucid2.modifiers.shared_subspace_steering import ternary_kernel as tk

    torch.manual_seed(42)
    parts = {k: v.cuda() for k, v in _parts(17, 1024, bits).items()}
    q, s, d = [parts[k] for k in "qsd"]
    offset = 0 if bits else 1024
    if bits:
        ref = tc.decode_table(q[1:], s[1:], d, bits)
        fast = tk.decode(q[1:], None, s[1:], None, d, 0, bits)
    else:
        g, r = parts["g"][1:], parts["r"][1:]
        ref = tc.decode(q, g, s[1:], r, d, offset)
        fast = tk.decode(q, g, s[1:], r, d, offset, 0)
    torch.testing.assert_close(fast, ref, atol=2e-6, rtol=0.008)


@pytest.fixture
def archive(tmp_path):
    pytest.importorskip("accelerate")
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "MuseGlimmerConfig"):
        pytest.skip("Transformers does not include the text decoder")
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    from lucid2.infra import ternary

    torch.manual_seed(10)
    root = tmp_path / "renamed"
    root.mkdir()
    cfg = transformers.MuseGlimmerConfig(
        text_config={
            "vocab_size": 32,
            "hidden_size": 512,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "pad_token_id": 0,
            "eos_token_id": 2,
            "bos_token_id": 1,
            "layer_types": ["sliding_attention", "full_attention"],
            "layer_rope_theta": [10000, 0],
        },
        vision_config={
            "num_hidden_layers": 1,
            "hidden_size": 64,
            "num_attention_heads": 2,
            "intermediate_size": 128,
        },
    )
    cfg.save_pretrained(root)
    tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"x": 0}, unk_token="x")),
        pad_token="x",
    )
    tok.save_pretrained(root)
    (root / "pack.json").write_text(
        json.dumps({"format": ternary.FORMAT, "layers": 2, "modality": "text"})
    )
    scales = {}
    layers = [{}, {}]
    for i, layer in enumerate(layers):
        for norm in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            scales[f"{i}.{norm}.weight"] = torch.ones(512, dtype=torch.bfloat16)
        for key in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "self_attn.gate_proj",
            "mlp.up_proj",
            "mlp.gate_proj",
            "mlp.down_proj",
        ):
            narrow = key in ("self_attn.k_proj", "self_attn.v_proj")
            parts = _parts(
                128 if narrow else 512, 512, (8 if i else 4) if narrow else 0
            )
            for k, v in parts.items():
                name = f"{key}.weight.{k}"
                if k in "ds":
                    scales[f"{i}.{name}"] = v
                else:
                    layer[name] = v
        save_file(layer, root / f"layer-{i:02}.st")
    save_file(scales, root / "scales.st")
    save_file(
        {
            "model.language_model.embed_tokens.weight." + k: v
            for k, v in _parts(32, 512, 3).items()
        },
        root / "embedding.st",
    )
    head = {"lm_head.weight." + k: v for k, v in _parts(32, 512, 4).items()}
    head["model.language_model.norm.weight"] = torch.ones(512, dtype=torch.bfloat16)
    save_file(head, root / "head.st")
    (root / "codec.py").write_text("raise RuntimeError('must never execute')\n")
    ternary.write_checksums(root)
    return root


def test_archive_identity_and_checksums(archive):
    from lucid2.search.runner import checkpoint_id

    original = checkpoint_id(archive)
    (archive / "README.md").write_text("edited")
    with (archive / "SHA256SUMS").open("a") as f:
        f.write("0" * 64 + "  README.md\n")
    assert checkpoint_id(archive) == original
    with (archive / "scales.st").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="checksum"):
        checkpoint_id(archive)


def test_tiny_archive_incremental_and_reload(archive, tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from lucid2.infra import compact, hub
    from lucid2.modifiers.shared_subspace_steering import engine, ternary_archive
    from lucid2.modifiers.shared_subspace_steering.composition import storage_digest
    from lucid2.modifiers.shared_subspace_steering.layout import resolve_stack
    from lucid2.search.runner import checkpoint_id

    model, _ = ternary_archive.load(archive, device="cpu")
    _, layers = resolve_stack(model)
    writers = engine.inventory(layers)
    assert [len(v) for v in writers.values()] == [2, 2]
    assert [layer.self_attn.v_proj.bits for layer in layers] == [4, 8]
    x = torch.randn(2, 4, 512, dtype=torch.bfloat16)
    decoder = model.model.language_model
    full = decoder(inputs_embeds=x, use_cache=False).last_hidden_state
    prev = decoder(inputs_embeds=x[:, :-1], use_cache=True)
    cache = getattr(prev, "cache", None) or prev.past_key_values
    step = decoder(inputs_embeds=x[:, -1:], cache=cache, use_cache=True)
    torch.testing.assert_close(
        full[:, -1:], step.last_hidden_state, atol=0.04, rtol=0.04
    )
    writer = writers[0][0]
    key = writer.s3_project.args[0]
    codec = model.s3_codec
    assert codec.stock_writer(key, writer)
    codec.record = True
    storage = writer.s3_storage
    original = storage.clone()
    target = -writer.weight
    session = engine.Session.__new__(engine.Session)
    session.local = SimpleNamespace(model=model)
    session.codec = codec
    session.original = {}

    def deploy():
        rounded = codec.project_refinement(writer, target)
        session.original[storage] = storage.clone()
        storage.copy_(writer.s3_deploy())
        assert torch.equal(writer.weight, rounded)
        return storage_digest(session)

    first = deploy()
    session.restore()
    assert not codec.edited and torch.equal(storage, original)
    assert deploy() == first
    stage = tmp_path / "export"
    session.save(stage)
    assert (archive / "layer-01.st").read_bytes() == (
        stage / "layer-01.st"
    ).read_bytes()
    assert checkpoint_id(archive) != checkpoint_id(stage)
    assert fingerprint(archive) == fingerprint(stage)
    edited, _ = ternary_archive.load(stage, device="cpu")
    assert torch.equal(edited.get_submodule(key).weight, writer.weight)
    row = {"checkpoint": checkpoint_id(archive)}
    compact.build(archive, stage, row, session)
    rebuilt = compact.apply_compact_edit(
        archive, stage / compact.NAME, tmp_path / "rebuilt"
    )
    assert checkpoint_id(rebuilt) == checkpoint_id(stage)
    api = Mock()
    api.list_repo_files.return_value = []

    def check_upload(folder_path, **kwargs):
        from pathlib import Path

        staged = Path(folder_path)
        assert checkpoint_id(staged) == checkpoint_id(stage)
        assert (staged / "codec.py").read_bytes() == (archive / "codec.py").read_bytes()
        assert "s3.json" not in {p.name for p in staged.iterdir()}

    api.upload_folder.side_effect = check_upload
    hub.push_model_to_hub(stage, "org/synthetic", source_model=archive, api=api)
    api.upload_folder.assert_called_once()


@pytest.mark.parametrize("bits", [0, 4, 8])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm required")
def test_rotated_linear_accelerated_and_fallback(bits, monkeypatch):
    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering.ternary_linear import RotatedLinear

    torch.manual_seed(44)
    width = 6656
    base = torch.nn.Linear(width, 37, bias=False, device="meta")
    parts = _parts(37, width, bits)
    monkeypatch.setenv("LUCID2_TRITON_DECODE", "1")
    linear = RotatedLinear(base, parts, "cuda")
    assert linear.backend
    monkeypatch.setenv("LUCID2_TRITON_DECODE", "0")
    reference = RotatedLinear(base, parts, "cuda")
    assert reference.backend is None
    for batch in [1, 2, 8]:
        x = torch.randn(batch, 1, width, dtype=torch.bfloat16, device="cuda")
        torch.testing.assert_close(
            linear(x).float(), reference(x).float(), rtol=0.01, atol=0.002
        )


def test_packed_regression_composition_and_failed_replay(archive):
    from types import SimpleNamespace

    from lucid2.modifiers.shared_subspace_steering import engine, ternary_archive
    from lucid2.search.replay import replay

    model, _ = ternary_archive.load(archive, device="cpu")
    s = engine.Session.__new__(engine.Session)
    s.local = SimpleNamespace(model=model)
    s.codec = model.s3_codec
    s.codec.record = True
    s.writers = engine.inventory(model.model.language_model.layers)
    s.original = {}
    s.injection = {}
    s.good = range(4)
    s.g = {0: torch.randn(4, 512)}
    s.b = {0: torch.randn(4, 512)}
    s.x = {(0, 0): torch.randn(8, 512)}
    storage = s.writers[0][0].s3_storage
    stock = storage.clone()
    a = {
        "fit": "regression",
        "source": 0,
        "strength": 1.0,
        "rank": 1,
        "ridge": 0.1,
        "writers": [[0, 0]],
        "storage_policy": "exact",
    }
    b = dict(a, strength=2.0)

    def apply(params):
        digest = s.apply(params)
        assert digest and not torch.equal(stock, storage)
        s.restore()
        assert not s.codec.edited and torch.equal(stock, storage)
        return digest

    params = dict(
        a,
        composition={
            "anchor_digest": apply(a),
            "donor": b,
            "donor_digest": apply(b),
            "gain": 0.5,
        },
    )
    digest = apply(params)
    assert replay(s, {"parameters": params}) == digest
    s.restore()
    params["composition"]["anchor_digest"] = "wrong"
    with pytest.raises(ValueError, match="anchor replay digest"):
        s.apply(params)
    assert torch.equal(stock, storage) and not s.codec.edited


def test_card_identifies_rotated_exports_only():
    from lucid2.reporting.cards import s3_card

    row = {
        "trial": 0,
        "parameters": {"fit": "regression"},
        "matches": 1,
        "draws": 2,
        "score": 0.5,
        "baseline": 0.25,
    }
    assert "glimmer-ternary-v2" not in s3_card(row, [])
    row["generation"] = {"ternary_decode": "cpu-torch-v1"}
    assert "glimmer-ternary-v2" in s3_card(row, [])


def test_dispatch_and_renaming(archive, monkeypatch):
    from contextlib import ExitStack

    from lucid2.modifiers.shared_subspace_steering import engine
    from lucid2.modifiers.shared_subspace_steering.ternary_linear import RotatedLinear
    from lucid2.search.runner import Settings, _load

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def bindings(path):
        with ExitStack() as stack:
            local = _load(path, Settings(), stack, False, False)
            model = local.model
            writers = engine.inventory(local.get_layers())
            names = {m: n for n, m in model.named_modules()}
            assert all(
                isinstance(m, RotatedLinear) for ws in writers.values() for m in ws
            )
            assert model.s3_codec.ternary_decode == "cpu-torch-v1"
            y = model.get_input_embeddings()(torch.arange(4).view(2, 2))
            assert y.shape == (2, 2, 512)
            out = model(inputs_embeds=y, use_cache=False)
            assert out.logits.shape == (2, 2, 32) and out.logits.isfinite().all()
            return [[names[m] for m in ws] for ws in writers.values()]

    first = bindings(archive)
    assert bindings(archive.rename(archive.parent / "another-name")) == first


def test_kernel_free_gradient():
    from lucid2.modifiers.shared_subspace_steering.ternary_linear import RotatedLinear

    w = RotatedLinear(
        torch.nn.Linear(512, 6, bias=False, device="meta"), _parts(6, 512), "cpu"
    )
    x = torch.randn(2, 512, dtype=torch.bfloat16, requires_grad=True)
    w(x).sum().backward()
    assert torch.equal(x.grad, torch.ones(2, 6, dtype=x.dtype) @ w.weight)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm required")
def test_packed_decoder_accelerator(archive):
    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering import ternary_archive

    model, _ = ternary_archive.load(archive, device="cuda")
    x = torch.randn(2, 4, 512, dtype=torch.bfloat16, device="cuda")
    reference = model(inputs_embeds=x, use_cache=False).logits
    cached = model(inputs_embeds=x[:, :3], use_cache=True)
    cache = getattr(cached, "cache", None) or cached.past_key_values
    result = model(inputs_embeds=x[:, 3:], cache=cache, use_cache=True)
    torch.testing.assert_close(result.logits, reference[:, -1:], atol=0.05, rtol=0.05)
    writer = model.model.language_model.layers[0].mlp.down_proj
    model.s3_codec.record = True
    target = writer.weight.neg()
    result = writer.s3_project(target)
    writer.s3_storage.copy_(writer.s3_deploy())
    assert torch.equal(result, writer.weight) and torch.equal(target, result)
