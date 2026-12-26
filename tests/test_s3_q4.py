# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from safetensors.torch import load_file, save_file

from lucid2.modifiers.shared_subspace_steering.q4_codec import expand_checkpoint


def test_glimmer_expands_all_formats_across_shards(tmp_path):
    config = {
        "model_type": "muse_glimmer",
        "quantization_config": {
            "quant_method": "fractional_q4",
            "bits": 4,
            "group_size": 256,
        },
        "vision_config": {"hidden_size": 32},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    scale = torch.tensor([[0.25, 0.125]], dtype=torch.float16)
    offset = torch.tensor([[-3.5, -1.5]], dtype=torch.float16)
    first = {
        "text.weight_packed": torch.full((1, 256), 0xE2, dtype=torch.uint8),
        "text.weight_scale": scale,
        "vision.weight_packed": torch.full((1, 32), 0xE2, dtype=torch.uint8),
        "vision.weight_min": offset,
        "value.weight": torch.arange(-32, 32, dtype=torch.int8).view(1, 64),
        "norm.weight": torch.ones(4, dtype=torch.bfloat16),
    }
    second = {
        "text.weight_offset": offset,
        "vision.weight_scale": scale,
        "value.weight_scale": scale.clone(),
    }
    index = {}
    for filename, data in (("a.safetensors", first), ("b.safetensors", second)):
        save_file(data, tmp_path / filename)
        index.update(dict.fromkeys(data, filename))
    manifest = "model.safetensors.index.json"
    (tmp_path / manifest).write_text(json.dumps({"weight_map": index}))
    out = tmp_path / "expanded"
    expand_checkpoint(tmp_path, out)
    expanded = json.loads((out / "config.json").read_text())
    assert expanded == {
        "model_type": "muse_glimmer",
        "vision_config": config["vision_config"],
    }
    meta = json.loads((out / manifest).read_text())
    tensors = load_file(out / meta["weight_map"]["text.weight"])
    assert set(tensors) == {
        "text.weight",
        "vision.weight",
        "value.weight",
        "norm.weight",
    }
    assert all(t.dtype == torch.bfloat16 for t in tensors.values())
    assert meta["metadata"]["total_size"] == sum(t.nbytes for t in tensors.values())
    q = torch.tensor([2, 14]).repeat(2, 1).float()
    assert torch.equal(
        tensors["text.weight"].view(2, 128, 2)[:, 0], (q + offset.T) * scale.T
    )
    assert torch.equal(
        tensors["vision.weight"].view(2, 16, 2)[:, 0], q * scale.T + offset.T
    )
    assert torch.equal(
        tensors["value.weight"].view(2, 32), first["value.weight"].view(2, 32) * scale.T
    )
    assert torch.equal(tensors["norm.weight"], first["norm.weight"])


def test_group_fit_keeps_zero_edits_and_recovers_small_shifts():
    from lucid2.modifiers.shared_subspace_steering.q4_codec import _fit_groups

    packed = torch.full((2, 256), 0xE2, dtype=torch.uint8)
    scale = torch.full((2, 2), 0.125, dtype=torch.float16)
    offset = torch.full_like(scale, -7.5)
    target = (torch.tensor([2.0, 14.0]).repeat(2, 256) - 7.5) * 0.125
    target[1, :256] += 0.03125
    fitted, codes, s, o = _fit_groups(target, packed, scale, offset)
    assert torch.equal(codes, packed)
    assert torch.equal(s, scale)
    assert torch.equal(o[0], offset[0])
    assert o[1, 0] == -7.25 and o[1, 1] == -7.5
    assert torch.equal(fitted, target)


def test_export_matches_s3_and_preserves_original_shards(tmp_path):
    from contextlib import ExitStack

    import pytest

    from lucid2.modifiers.shared_subspace_steering.q4_codec import PackedQ4, _expand

    for filename in (
        "config.json",
        "generation_config.json",
        "packed_quant_config.json",
        "qat_quantization_spec.json",
        "processor_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "chat_template.jinja",
        "LICENSE",
        "USAGE_POLICY.md",
    ):
        (tmp_path / filename).write_text(filename)
    tensors = {
        "text.weight_packed": torch.full((2, 128), 0xE2, dtype=torch.uint8),
        "text.weight_scale": torch.full((2, 1), 0.125, dtype=torch.float16),
        "text.weight_offset": torch.full((2, 1), -7.5, dtype=torch.float16),
        "vision.weight": torch.arange(32, dtype=torch.int8),
    }
    index = {}
    for i, (key, value) in enumerate(tensors.items()):
        index[key] = f"{i}.safetensors"
        save_file({key: value}, tmp_path / index[key])
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": index})
    )
    originals = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    compat = tmp_path / "tokenizer-compat" / "tokenizer.json"
    compat.parent.mkdir()
    compat.write_text("{}")
    (compat.parent / "private.txt").write_text("excluded")
    model = torch.nn.Module()
    model.text = torch.nn.Linear(256, 2, bias=False, dtype=torch.bfloat16)
    model.text.weight.data.copy_(_expand("text.weight", tensors.get, index))
    stock = model.text.weight.detach().clone()

    def apply():
        with torch.no_grad():
            model.text.weight.copy_(model.text.s3_project(stock.float() + 0.03125))

    with ExitStack() as stack:
        source = PackedQ4(tmp_path, model, stack)
        apply()
        scored = model.text.weight.detach().clone()
        assert not source.edited
        with torch.no_grad():
            model.text.weight.copy_(stock)
        source.record = True
        apply()
        assert torch.equal(scored, model.text.weight)
        out = tmp_path / "export"
        source.export(out, model, {model.text.weight: stock})
        assert (out / "tokenizer-compat/tokenizer.json").read_bytes() == compat.read_bytes()
        assert not (out / "tokenizer-compat/private.txt").exists()
        assert all(
            (tmp_path / name).read_bytes() == blob for name, blob in originals.items()
        )
        assert all(
            (out / name).read_bytes() == blob
            for name, blob in originals.items()
            if name != index["text.weight_offset"]
        )
        assert (out / index["text.weight_offset"]).read_bytes() != originals[
            index["text.weight_offset"]
        ]
        reloaded = {k: load_file(out / shard)[k] for k, shard in index.items()}
        assert torch.equal(_expand("text.weight", reloaded.get, index), scored)
        source.edited["text.weight_offset"].zero_()
        with pytest.raises(RuntimeError, match="differs from scored"):
            source.export(tmp_path / "broken", model, {model.text.weight: stock})


def test_archived_injection_cache_is_scoped_to_checkpoint(tmp_path, monkeypatch):
    import io
    import urllib.request

    from safetensors.torch import save

    from lucid2.modifiers.shared_subspace_steering.stream_archive import (
        injection_tensors,
    )

    data = {}
    for value, prefix in enumerate(("model", "other"), 1):
        url = f"https://example.invalid/{value}/"
        tensors = {
            f"{prefix}.layers.0.attn_hyper_connection.{key}.weight": torch.tensor(
                [value], dtype=torch.bfloat16
            )
            for key in ("hc_norm", "block_inject_weight")
        }
        tensors["aux.layers.0.attn_hyper_connection.hc_norm.weight"] = torch.zeros(1)
        data[url + "model.safetensors.index.json"] = json.dumps(
            {"weight_map": dict.fromkeys(tensors, "shard")}
        ).encode()
        data[url + "shard"] = save(tensors)

    def fetch(req, timeout):
        if isinstance(req, str):
            return io.BytesIO(data[req])
        raw = data[req.full_url]
        lo, hi = map(int, req.get_header("Range").removeprefix("bytes=").split("-"))
        reply = io.BytesIO(raw[lo : hi + 1])
        reply.headers = {"Content-Range": f"bytes {lo}-{hi}/{len(raw)}"}
        return reply

    monkeypatch.setattr(urllib.request, "urlopen", fetch)
    for value in (1, 2, 1):
        result = injection_tensors(f"https://example.invalid/{value}/", tmp_path, [0])
        assert [v.item() for v in result[0]] == [value, value]


def test_archive_rejects_mixed_decoder_prefixes_before_shard_access(
    tmp_path, monkeypatch
):
    from hashlib import sha256

    from lucid2.modifiers.shared_subspace_steering.stream_archive import (
        injection_tensors,
    )

    stock = "https://example.invalid/mixed/"
    cache = tmp_path / sha256(stock.encode()).hexdigest()
    cache.mkdir()
    keys = {
        "first.layers.0.attn_hyper_connection.hc_norm.weight": "shard",
        "second.layers.0.attn_hyper_connection.block_inject_weight.weight": "shard",
    }
    (cache / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": keys})
    )
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *args, **kwargs: pytest.fail("unexpected shard access"),
    )
    with pytest.raises(ValueError, match="one complete"):
        injection_tensors(stock, tmp_path, [0])


def test_fractional_checks_memory_from_shard_keys(tmp_path, monkeypatch):
    from contextlib import ExitStack

    pytest.importorskip("transformers")
    from lucid2.modifiers.shared_subspace_steering.q4_codec import load_fractional

    key = "layer.weight_packed"
    save_file(
        {key: torch.zeros((1, 128), dtype=torch.uint8)}, tmp_path / "a.safetensors"
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "a.safetensors"}})
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (127, 1024))
    with ExitStack() as stack, pytest.raises(ValueError, match="free GPU memory"):
        load_fractional(tmp_path, stack)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_packed_linear_and_input_gradient(device):
    from lucid2.modifiers.shared_subspace_steering.q4_linear import (
        FractionalLinear,
        FrozenGroupLinear,
    )

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    base = torch.nn.Linear(512, 4, bias=False, device="meta")
    codes = torch.arange(1024).byte().view(4, -1)
    scale = torch.linspace(0.01, 0.2, 8).half().view(4, 2)
    offset = torch.linspace(-9, -7, 8).half().view(4, 2)
    layer = FractionalLinear(base, [codes, scale, offset], device)
    q = torch.stack((codes % 16, codes // 16), -1).reshape(4, 2, 256)
    expected = (
        ((q.float() + offset.float()[..., None]) * scale.float()[..., None])
        .flatten(1)
        .bfloat16()
        .to(device)
    )
    assert torch.equal(expected, layer.weight)
    x = torch.ones((2, 512), device=device, dtype=torch.bfloat16, requires_grad=True)
    y = layer(x)
    assert torch.equal(y, x @ expected.T)
    y.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(y) @ expected)
    with pytest.raises(ValueError, match="linear layout"):
        FractionalLinear(base, [codes, scale, offset[:1]], device)
    s = scale.repeat(1, 8)
    affine = FrozenGroupLinear(base, codes, s, -s, device)
    symmetric = FrozenGroupLinear(base, q.view(4, 512).to(torch.int8), s, None, device)
    ref = q.view(4, 16, 32).float() * s[..., None]
    assert torch.equal(affine.weight.cpu(), (ref - s[..., None]).flatten(1).bfloat16())
    assert torch.equal(symmetric.weight.cpu(), ref.flatten(1).bfloat16())


def test_text_only_fractional_loader_and_replay(tmp_path, monkeypatch):
    from contextlib import ExitStack
    from types import SimpleNamespace

    hf = pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    from lucid2 import S3Settings
    from lucid2.modifiers.shared_subspace_steering.engine import inventory
    from lucid2.modifiers.shared_subspace_steering.q4_linear import FractionalLinear
    from lucid2.search.runner import _load

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        hf.AutoTokenizer,
        "from_pretrained",
        lambda *a, **kw: SimpleNamespace(pad_token_id=0),
    )
    cfg = hf.LlamaConfig(
        vocab_size=32,
        hidden_size=256,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        tie_word_embeddings=False,
    )
    dense = hf.LlamaForCausalLM(cfg).bfloat16().eval()
    cfg.quantization_config = {
        "quant_method": "fractional_q4",
        "bits": 4,
        "group_size": 256,
    }
    cfg.save_pretrained(tmp_path)
    tensors = {}
    for name, w in dense.named_parameters():
        if w.ndim == 1:
            tensors[name] = w.detach()
            continue
        n = w.shape[0]
        packed = torch.arange(n * 128).view(n, 128).byte()
        tensors[name + "_packed"] = packed
        tensors[name + "_scale"] = torch.full((n, 1), 0.0078125, dtype=torch.float16)
        tensors[name + "_offset"] = torch.full((n, 1), -7.5, dtype=torch.float16)
        w.data.copy_(
            (torch.stack((packed % 16, packed // 16), -1).flatten(1).float() - 7.5)
            / 128
        )
    save_file(tensors, tmp_path / "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, "model.safetensors")})
    )
    with ExitStack() as stack, torch.no_grad():
        local = _load(tmp_path, S3Settings(), stack, False, False)
        writer = inventory(local.get_layers())[0][0]
        assert isinstance(writer, FractionalLinear)
        x = torch.tensor([[1, 2, 3]])
        assert torch.equal(dense(x).logits, local.model(x).logits)
        codec = local.model.s3_codec
        codec.record = True
        stock = writer.s3_storage.clone()
        writer.s3_project(writer.weight)
        assert not codec.edited
        projected = writer.s3_project(writer.weight.float() + 0.01)
        writer.s3_storage.copy_(writer.s3_deploy())
        assert torch.equal(projected, writer.weight)
        assert not torch.equal(stock, writer.s3_storage)
        out = tmp_path / "export"
        codec.export(out, local.model, {writer.s3_storage: stock})
        reloaded = _load(out, S3Settings(), stack, False, False)
        assert torch.equal(local.model(x).logits, reloaded.model(x).logits)
        writer.s3_storage.copy_(stock)
        assert torch.equal(dense(x).logits, local.model(x).logits)


@pytest.mark.parametrize("fault", ["order", "recipe"])
def test_declared_layout_checked_before_loading_shards(tmp_path, fault):
    from contextlib import ExitStack

    pytest.importorskip("accelerate")
    pytest.importorskip("transformers")
    from lucid2.modifiers.shared_subspace_steering.q4_codec import load_fractional

    packing = {"language_model": {"packing_order": "low_nibble_even_col"}}
    if fault == "order":
        packing["language_model"]["packing_order"] = "high_nibble_even_col"
    else:
        packing["scheme_spec"] = "qat_quantization_spec.json (activations and KV cache)"
    (tmp_path / "packed_quant_config.json").write_text(json.dumps(packing))
    with ExitStack() as stack, pytest.raises(ValueError, match="packing_order|qat_quantization_spec"):
        load_fractional(tmp_path, stack)


@pytest.mark.parametrize("invalid", [0.0, -1.0, torch.inf, torch.nan])
def test_unsafe_fractional_grid_rejected(invalid):
    from lucid2.modifiers.shared_subspace_steering.q4_linear import FractionalLinear

    base = torch.nn.Linear(256, 2, bias=False)
    codes = torch.ones(2, 128, dtype=torch.uint8)
    scale = torch.ones(2, 1, dtype=torch.float16)
    offset = torch.full_like(scale, -7.5)
    scale[0, 0] = invalid
    with pytest.raises(ValueError, match="scale"):
        FractionalLinear(base, (codes, scale, offset), "cpu")
    if not torch.isfinite(torch.tensor(invalid)):
        offset[0, 0] = invalid
        with pytest.raises(ValueError, match="offset"):
            FractionalLinear(base, (codes, torch.ones_like(scale), offset), "cpu")
