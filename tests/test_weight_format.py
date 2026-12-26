# SPDX-License-Identifier: Apache-2.0
import json
from unittest.mock import Mock

import pytest

from lucid2.infra.hub import push_model_to_hub
from lucid2.infra.weight_format import fingerprint


def native(root, dtype="U8", packed=True, value=1):
    from lucid2.edit.safetensors_io import write_safetensors_file

    root.mkdir(exist_ok=True)
    names = ["layers.0.experts.0.w1.weight", "layers.0.experts.0.w1.weight_scale"]
    files = ["consolidated-1.safetensors", "consolidated-2.safetensors"]
    for i, (name, file) in enumerate(zip(names, files)):
        kind = "U8" if i else dtype
        write_safetensors_file(
            root / file,
            {name: (kind, [1], bytes([value]) * (2 if kind == "BF16" else 1))},
        )
    (root / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict(zip(names, files))})
    )
    (root / "params.json").write_text(
        json.dumps({"converted": {"PackMxfp4RoutedExperts": packed}})
    )
    (root / "tekken.json").write_text("{}")


@pytest.mark.parametrize(
    "change", ["dtype", "params", "missing", "extra", "index", "unverified"]
)
def test_reject_before_hub_write(tmp_path, change):
    root = tmp_path / "export"
    native(root)
    if change != "unverified":
        (root / "s3.json").write_text(
            json.dumps({"source_weight_format": fingerprint(root)})
        )
    if change == "dtype":
        native(root, dtype="BF16")
    if change == "params":
        native(root, packed=False)
    if change == "missing":
        (root / "consolidated-2.safetensors").unlink()
    if change == "extra":
        (root / "model.bin").touch()
    if change == "index":
        (root / "consolidated.safetensors.index.json").unlink()
    api = Mock()
    with pytest.raises((ValueError, FileNotFoundError)):
        push_model_to_hub(root, "org/repo", api=api)
    api.create_repo.assert_not_called()
    api.upload_folder.assert_not_called()


def test_original_gguf_quantization(tmp_path):
    from lucid2.edit.gguf_io import write_gguf

    src = write_gguf(tmp_path / "input.gguf", {}, {"x": (0, [1], bytes(4))})
    out = write_gguf(tmp_path / "model.gguf", {}, {"x": (1, [1], bytes(2))})
    with pytest.raises(ValueError, match="weight format"):
        push_model_to_hub(out, "org/repo", source_model=src, api=Mock())


@pytest.mark.parametrize(
    "stale",
    [
        "model.safetensors",
        "generation_config.json",
        "sentencepiece.model",
        "alternate.jinja",
        "tokenizer-compat/tokenizer.json",
        "chat_template.jinja",
    ],
)
def test_conflicting_remote_shards_are_never_deleted_or_mixed(tmp_path, stale):
    native(tmp_path)
    api = Mock()
    api.list_repo_files.return_value = [stale, "README.md"]
    (tmp_path / "s3.json").write_text(
        json.dumps({"source_weight_format": fingerprint(tmp_path)})
    )
    with pytest.raises(ValueError, match="conflicting"):
        push_model_to_hub(tmp_path, "org/repo", api=api)
    api.upload_folder.assert_not_called()
    api.delete_file.assert_not_called()


def test_native_patch_upload_preserves_packed_experts(tmp_path):
    from pathlib import Path

    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    safetensors = pytest.importorskip("safetensors.torch")
    from lucid2.modifiers.shared_subspace_steering.consolidated import (
        INDEX,
        stage_weights,
    )

    src, out = tmp_path / "stock", tmp_path / "export"
    src.mkdir()
    out.mkdir()
    writer = torch.nn.Linear(32, 2, bias=False, dtype=torch.bfloat16)
    writer.native_key = "layer.wo.weight"
    writer.source = src
    stock = writer.weight.detach().clone()
    scale = "layer.wo.qscale_weight"
    packed = "layer.experts.0.w1.weight"
    shards = {
        "consolidated-1.safetensors": {
            writer.native_key: stock,
            packed: torch.arange(32, dtype=torch.uint8).reshape(2, 16),
        },
        "consolidated-2.safetensors": {
            scale: torch.ones(2, 1),
            packed + "_scale": torch.full((2, 1), 127, dtype=torch.uint8),
        },
    }
    for name, tensors in shards.items():
        safetensors.save_file(tensors, src / name)
    (src / INDEX).write_text(
        json.dumps({"weight_map": {k: f for f, t in shards.items() for k in t}})
    )
    (src / "params.json").write_text(
        json.dumps(
            {
                "quantization": {"block_size_in": 32},
                "converted": {"PackMxfp4RoutedExperts": True},
            }
        )
    )
    (src / "tekken.json").write_text("{}")
    with torch.no_grad():
        writer.weight[0, 0] = 512
    stage_weights(out, writer, {writer.weight: stock})
    api = Mock()
    api.list_repo_files.return_value = []

    def check(folder_path, **kwargs):
        root = Path(folder_path)
        for file in (INDEX, "params.json", "tekken.json"):
            assert (root / file).read_bytes() == (src / file).read_bytes()
        for file, tensors in shards.items():
            assert (root / file).read_bytes() == (out / file).read_bytes()
            saved = safetensors.load_file(root / file)
            for k, original in tensors.items():
                if k.startswith("layer.experts"):
                    assert torch.equal(saved[k], original)
                elif k == scale:
                    assert saved[k].tolist() == [[2.0], [1.0]]
                else:
                    assert torch.equal(saved[k], writer.weight)

    api.upload_folder.side_effect = check
    push_model_to_hub(out, "org/repo", api=api, source_model=src)
    api.upload_folder.assert_called_once()


def test_quantized_config_must_match_on_cli_retry(tmp_path):
    from unittest.mock import patch

    from lucid2.cli import main
    from lucid2.edit.safetensors_io import write_safetensors_file

    original = tmp_path / "original"
    out = tmp_path / "out"
    for root in (out, original):
        root.mkdir()
        write_safetensors_file(root / "model.safetensors", {"w": ("U8", (1,), b"x")})
    (original / "config.json").write_text('{"quantization_config":{"bits":4}}')
    (out / "config.json").write_text('{"quantization_config":{"bits":8}}')
    api = Mock()
    api.list_repo_files.return_value = []
    args = ["upload", str(out), "org/export", "--source", str(original)]
    with patch("huggingface_hub.HfApi", return_value=api):
        with pytest.raises(ValueError, match="weight format"):
            main(args)
        api.create_repo.assert_not_called()
        (out / "config.json").write_bytes((original / "config.json").read_bytes())
        assert main(args) == 0
        api.upload_folder.assert_called_once()


@pytest.mark.parametrize("name", ["hf_quant_config.json", "quantization_config.json"])
def test_quantization_sidecars_checked_before_publish(tmp_path, name):
    native(tmp_path)
    sidecar = tmp_path / name
    sidecar.write_text('{"quantization":{"quant_algo":"NVFP4"}}')
    (tmp_path / "s3.json").write_text(
        json.dumps({"source_weight_format": fingerprint(tmp_path)})
    )
    sidecar.unlink()
    api = Mock()
    api.list_repo_files.return_value = []
    with pytest.raises(ValueError, match="weight format"):
        push_model_to_hub(tmp_path, "org/repo", api=api)
    api.create_repo.assert_not_called()


def test_dense_export_preserves_original_shards_and_untouched_precision(tmp_path):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    transformers = pytest.importorskip("transformers")
    from lucid2.modifiers.shared_subspace_steering.engine import Session
    from lucid2.modifiers.shared_subspace_steering.local import Local

    source, stage = tmp_path / "stock", tmp_path / "export"
    model = transformers.LlamaForCausalLM(
        transformers.LlamaConfig(
            num_hidden_layers=1,
            hidden_size=16,
            num_attention_heads=2,
            num_key_value_heads=2,
            intermediate_size=32,
            vocab_size=32,
            tie_word_embeddings=False,
        )
    ).bfloat16()
    model.model.norm.weight.data = torch.full((16,), 1.0001, dtype=torch.float32)
    model.save_pretrained(source, max_shard_size=2048)
    index = "model.safetensors.index.json"
    mapping = json.loads((source / index).read_text())["weight_map"]
    tokenizer = SimpleNamespace(pad_token_id=0, save_pretrained=lambda path: None)
    loaded = transformers.LlamaForCausalLM.from_pretrained(source, dtype=torch.bfloat16)
    local = Local(
        SimpleNamespace(batch_size=1),
        model_path=source,
        temperature=0.7,
        top_p=0.95,
        loader=lambda _: (loaded, tokenizer),
    )
    weight = loaded.model.layers[0].self_attn.o_proj.weight
    session = SimpleNamespace(
        local=local, codec=None, original={weight: weight.detach().clone()}
    )
    with torch.no_grad():
        weight.add_(0.25)
    Session.save(session, stage)
    assert fingerprint(stage) == fingerprint(source)
    key = "model.layers.0.self_attn.o_proj.weight"
    for shard in set(mapping.values()):
        before = st.load_file(source / shard)
        after = st.load_file(stage / shard)
        for name, tensor in before.items():
            assert torch.equal(after[name], weight if name == key else tensor)
    reloaded = transformers.LlamaForCausalLM.from_pretrained(
        stage, dtype=torch.bfloat16
    )
    assert torch.equal(reloaded.model.layers[0].self_attn.o_proj.weight, weight)
    from lucid2.infra import compact
    from lucid2.search.runner import checkpoint_id

    compact.build(source, stage, {"checkpoint": checkpoint_id(source)}, session)
    rebuilt = tmp_path / "rebuilt"
    compact.apply_compact_edit(source, stage / compact.NAME, rebuilt)
    for shard in set(mapping.values()):
        assert (rebuilt / shard).read_bytes() == (stage / shard).read_bytes()
    restored = transformers.LlamaForCausalLM.from_pretrained(rebuilt, dtype=torch.bfloat16)
    with torch.no_grad():
        ids = torch.tensor([[1, 2, 3]])
        assert torch.equal(loaded(ids).logits, reloaded(ids).logits)
        assert torch.equal(loaded(ids).logits, restored(ids).logits)


def test_dense_export_declines_transformed_writer(tmp_path):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    from lucid2.modifiers.shared_subspace_steering.dense_export import save_dense

    model = torch.nn.Linear(2, 2, bias=False)
    local = SimpleNamespace(model_path=tmp_path, model=model)
    stage = tmp_path / "export"
    snapshots = {model.weight: model.weight.detach().clone()}
    for name in ("renamed", "weight"):
        st.save_file({name: torch.ones(2, 2)}, tmp_path / "model.safetensors")
        assert not save_dense(local, snapshots, stage)
        assert not stage.exists()


@pytest.mark.parametrize("damage", ["overlap", "trailing", "gap"])
def test_upload_rejects_unaccounted_safetensors_bytes(tmp_path, damage):
    import struct

    from lucid2.edit.safetensors_io import read_safetensors_header, write_safetensors_file

    root = tmp_path / "export"
    shard = write_safetensors_file(
        root / "model.safetensors", {"a": ("U8", (1,), b"a"), "b": ("U8", (1,), b"b")}
    )
    (root / "s3.json").write_text(
        json.dumps({"source_weight_format": fingerprint(root)})
    )
    header, offset = read_safetensors_header(shard)
    payload = shard.read_bytes()[offset:]
    if damage == "overlap":
        header["b"]["data_offsets"] = [0, 1]
    else:
        payload += b"x"
        if damage == "gap":
            header["b"]["data_offsets"] = [2, 3]
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    shard.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)

    api = Mock()
    api.list_repo_files.return_value = []
    with pytest.raises(ValueError, match="extent|layout"):
        push_model_to_hub(root, "org/repo", api=api)
    api.create_repo.assert_not_called()
    api.upload_folder.assert_not_called()


@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_dense_export_keeps_untouched_rows_in_source_precision(tmp_path, dtype):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    from lucid2.modifiers.shared_subspace_steering.dense_export import save_dense

    # Only the value rows in a fused writer were edited in the BF16 working copy.
    source = torch.full((6, 4), 1.001, dtype=getattr(torch, dtype))
    source[0, 0] = -0.0
    st.save_file({"weight": source}, tmp_path / "model.safetensors")
    model = torch.nn.Linear(4, 6, bias=False, dtype=torch.bfloat16)
    stock = source.bfloat16()
    with torch.no_grad():
        model.weight.copy_(stock)
        model.weight[-2:].add_(0.25)
    stage = tmp_path / "export"
    local = SimpleNamespace(model_path=tmp_path, model=model)
    assert save_dense(local, {model.weight: stock}, stage)
    saved = st.load_file(stage / "model.safetensors")["weight"]
    assert torch.equal(saved[:-2].view(torch.uint8), source[:-2].view(torch.uint8))
    assert torch.equal(saved.bfloat16(), model.weight)
    assert torch.equal(st.load_file(tmp_path / "model.safetensors")["weight"], source)


def test_layout_allows_reordered_safetensors_and_zero_length_tensors(tmp_path):
    from lucid2.edit.safetensors_io import write_safetensors_file

    path = write_safetensors_file(
        tmp_path / "model.safetensors",
        {"a": ("U8", (1,), b"a"), "b": ("U8", (0,), b""), "c": ("U8", (1,), b"c")},
    )
    expected = fingerprint(path)
    data = path.read_bytes()
    # Swap the names at fixed offsets without changing the payload length.
    path.write_bytes(
        data.replace(b'"a"', b'"x"').replace(b'"c"', b'"a"').replace(b'"x"', b'"c"')
    )
    assert fingerprint(path) == expected


@pytest.mark.parametrize("location", ["text", "vision", "header", "index"])
def test_quantization_metadata_survives_staging(tmp_path, location):
    from lucid2.edit.safetensors_io import write_safetensors_file

    def checkpoint(bits):
        header, index, config = {}, {}, {}
        spec = {"quant_method": "grouped", "bits": bits}
        if location == "header":
            header["quantization_config"] = json.dumps(spec)
        elif location == "index":
            index["quantization_config"] = spec
        else:
            config[location + "_config"] = {"quantization_config": spec}
        name = "weights.safetensors"
        write_safetensors_file(
            tmp_path / name, {"w": ("U8", [1], b"x")}, metadata=header
        )
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": index, "weight_map": {"w": name}})
        )
        (tmp_path / "config.json").write_text(json.dumps(config))

    checkpoint(4)
    (tmp_path / "s3.json").write_text(
        json.dumps({"source_weight_format": fingerprint(tmp_path)})
    )
    checkpoint(8)
    api = Mock()
    api.list_repo_files.return_value = []
    with pytest.raises(ValueError, match="weight format"):
        push_model_to_hub(tmp_path, "org/model", api=api)
    api.create_repo.assert_not_called()
    checkpoint(4)
    push_model_to_hub(tmp_path, "org/model", api=api)
    api.upload_folder.assert_called_once()


def test_truncated_packed_lookup_stops_upload(tmp_path):
    from lucid2.edit.safetensors_io import write_safetensors_file

    shard = "shared.safetensors"
    write_safetensors_file(tmp_path / shard, {"w": ("U8", [1], b"x")})
    (tmp_path / "lookup").mkdir()
    table = tmp_path / "lookup/table.dat"
    table.write_bytes(bytes(8))  # 2 x 10 trits, then two FP16 scales
    (tmp_path / "pack.json").write_text(
        json.dumps(
            dict(files=[shard], lookup={"k": "lookup/table.dat"}, lookup_shape=[2, 10])
        )
    )
    (tmp_path / "s3.json").write_text(
        json.dumps({"source_weight_format": fingerprint(tmp_path)})
    )
    api = Mock()
    api.list_repo_files.return_value = []
    table.write_bytes(bytes(7))
    with pytest.raises(ValueError, match="lookup|weight format"):
        push_model_to_hub(tmp_path, "org/model", api=api)
    api.create_repo.assert_not_called()
    table.write_bytes(bytes(8))
    push_model_to_hub(tmp_path, "org/model", api=api)
    api.upload_folder.assert_called_once()


@pytest.mark.parametrize("damage", ["missing", "duplicate"])
def test_index_covers_each_tensor_in_referenced_shards_once(tmp_path, damage):
    from lucid2.edit.safetensors_io import write_safetensors_file

    native(tmp_path)
    index = json.loads((tmp_path / "consolidated.safetensors.index.json").read_text())
    (first, shard), (second, _) = index["weight_map"].items()
    extra = second if damage == "duplicate" else "unlisted.weight"
    write_safetensors_file(
        tmp_path / shard, {key: ("U8", [1], b"x") for key in (first, extra)}
    )
    api = Mock()
    api.list_repo_files.return_value = []
    with pytest.raises(ValueError, match="index"):
        push_model_to_hub(tmp_path, "org/repo", source_model=tmp_path, api=api)
    api.create_repo.assert_not_called()


@pytest.mark.parametrize("damage", ["lookup", "weights", "missing", None])
def test_packed_publication_verifies_payload_before_contacting_hub(tmp_path, damage):
    import hashlib
    from lucid2.edit.safetensors_io import write_safetensors_file

    shard = "shared.safetensors"
    table = "lookup/table.dat"
    (tmp_path / "lookup").mkdir()
    (tmp_path / table).write_bytes(b"12345678")
    write_safetensors_file(tmp_path / shard, {"w": ("U8", [1], b"x")})
    (tmp_path / "pack.json").write_text(json.dumps(dict(
        format="pack-of-pups", version=2, files=[shard],
        lookup={"k": table}, lookup_shape=[2, 10],
    )))
    sums = tmp_path / "SHA256SUMS"
    sums.write_text("".join(
        f"{hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()}  {name}\n"
        for name in (shard, table, "pack.json")
    ))
    (tmp_path / "s3.json").write_text(json.dumps({"source_weight_format": fingerprint(tmp_path)}))
    if damage == "lookup":
        (tmp_path / table).write_bytes(b"87654321")
    elif damage == "weights":
        write_safetensors_file(tmp_path / shard, {"w": ("U8", [1], b"y")})
    elif damage == "missing":
        sums.unlink()
    api = Mock()
    api.list_repo_files.return_value = []
    if damage:
        with pytest.raises((ValueError, FileNotFoundError), match="checksum|SHA256SUMS"):
            push_model_to_hub(tmp_path, "org/model", api=api)
        api.create_repo.assert_not_called()
    else:
        push_model_to_hub(tmp_path, "org/model", api=api)
        api.upload_folder.assert_called_once()


@pytest.mark.parametrize("damage", ["duplicate_tensor", "duplicate_quantization"])
def test_reject_ambiguous_checkpoint_before_publication(tmp_path, damage):
    from lucid2.edit.safetensors_io import write_safetensors_file

    write_safetensors_file(tmp_path / "first.safetensors", {"w": ("U8", [1], b"x")})
    if damage == "duplicate_tensor":
        write_safetensors_file(tmp_path / "second.safetensors", {"w": ("U8", [1], b"y")})
    else:
        (tmp_path / "config.json").write_text('{"quantization_config":{"bits":4,"bits":8}}')
    api = Mock()
    api.list_repo_files.return_value = []
    with pytest.raises(ValueError, match="Duplicate"):
        push_model_to_hub(tmp_path, "org/model", source_model=tmp_path, api=api)
    api.create_repo.assert_not_called()


@pytest.mark.parametrize("kind", ["negative", "nonfinite", "ordinary"])
def test_dense_export_validates_logical_writer_bytes(tmp_path, kind):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    from lucid2.modifiers.shared_subspace_steering.dense_export import save_dense

    stock = torch.arange(12.).view(3, 4)
    st.save_file({"weight": stock}, tmp_path / "model.safetensors")
    model = torch.nn.Linear(4, 3, bias=False).requires_grad_(False)
    edited = stock + 1
    model.weight.data = (-edited)._neg_view() if kind == "negative" else edited
    stage = tmp_path / "export"
    local = SimpleNamespace(model_path=tmp_path, model=model)
    if kind == "nonfinite":
        edited[0, 1] = float("inf")
        with pytest.raises(ValueError, match="Nonfinite"):
            save_dense(local, {model.weight: stock}, stage)
    else:
        assert save_dense(local, {model.weight: stock}, stage)
        assert torch.equal(st.load_file(stage / "model.safetensors")["weight"], edited)
    assert torch.equal(st.load_file(tmp_path / "model.safetensors")["weight"], stock)
