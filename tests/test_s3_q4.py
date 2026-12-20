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
    save_file({key: torch.zeros((1, 128), dtype=torch.uint8)}, tmp_path / "a.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "a.safetensors"}})
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (511, 1024))
    with ExitStack() as stack, pytest.raises(ValueError, match="free GPU memory"):
        load_fractional(tmp_path, stack)
