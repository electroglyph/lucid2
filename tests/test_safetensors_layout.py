# SPDX-License-Identifier: Apache-2.0
"""Small hand-built shards for the dependency-free safetensors I/O path."""

import io
import json
import struct
from unittest.mock import Mock

import pytest

from lucid2.edit.safetensors_io import (
    discover_weight_map,
    read_safetensors_header,
    read_tensor_bytes,
    write_safetensors_file,
)
from lucid2.infra.hub import push_model_to_hub
from lucid2.infra.weight_format import fingerprint


def _shard(path, header, payload=b"xy"):
    raw = header if isinstance(header, bytes) else json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)
    return path


@pytest.mark.parametrize(
    "dtype,shape",
    [
        ("U8", [1]),
        ("BF16", [2]),
        ("F4", [3]),
        ("F6_E3M2", [3]),
        ("U8", [-2, -1]),
        ("U8", [2.0]),
        ("U8", [True, 2]),
        ("U8", "2"),
        ("unknown", [2]),
    ],
)
def test_upload_rejects_bad_layout_even_with_matching_original(tmp_path, dtype, shape):
    _shard(
        tmp_path / "model.safetensors",
        {"w": {"dtype": dtype, "shape": shape, "data_offsets": [0, 2]}},
    )
    api = Mock()
    api.list_repo_files.return_value = []
    with pytest.raises(ValueError, match="shape|dtype|extent|layout"):
        push_model_to_hub(tmp_path, "org/repo", api=api, source_model=tmp_path)
    api.create_repo.assert_not_called()
    api.upload_folder.assert_not_called()


@pytest.mark.parametrize(
    "dtype,shape,length",
    [
        ("F4", (4,), 2),
        ("F6_E2M3", (4,), 3),
        ("C64", (2,), 16),
        ("BOOL", (), 1),
        ("F8_E8M0", (2, 0), 0),
    ],
)
def test_valid_bit_packed_empty_and_scalar_layouts(tmp_path, dtype, shape, length):
    path = write_safetensors_file(
        tmp_path / "model.safetensors", {"w": (dtype, shape, bytes(length))}
    )
    assert fingerprint(path)
    header, start = read_safetensors_header(path)
    with path.open("rb") as f:
        assert read_tensor_bytes(f, start, header["w"]) == bytes(length)


@pytest.mark.parametrize(
    "header",
    [
        b'{"w":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"w":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}',
        b'{"w":{"dtype":"F32","dtype":"U8","shape":[2],"data_offsets":[0,2]}}',
        b'{"w":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"__metadata__":{"format":false}}',
        b'{"w":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"other":false}',
        b'{"w":{"dtype":"U8","shape":[2]}}',
        b'{"w":{"dtype":"U8","shape":[2],"data_offsets":[false,2]}}',
        b'{"w":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"v":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}',
    ],
)
def test_reader_rejects_malformed_headers_before_editing(tmp_path, header):
    with pytest.raises(ValueError):
        read_safetensors_header(_shard(tmp_path / "model.safetensors", header))


@pytest.mark.parametrize(
    "body", [bytes(4), struct.pack("<Q", 12) + b"{}", struct.pack("<Q", 2**64 - 1)]
)
def test_header_length_checked_before_read(tmp_path, body):
    path = tmp_path / "model.safetensors"
    path.write_bytes(body)
    with pytest.raises(ValueError):
        read_safetensors_header(path)


def test_byte_range_read_rejects_short_data():
    with pytest.raises(ValueError, match="Truncated"):
        read_tensor_bytes(io.BytesIO(b"12"), 1, {"data_offsets": [0, 2]})


@pytest.mark.parametrize(
    "name,dtype,shape",
    [
        ("w", "F32", (1,)),
        ("w", "U8", (1.5,)),
        ("__metadata__", "U8", (2,)),
        ("w", "F4", (3,)),
    ],
)
def test_reject_invalid_writes_before_overwriting_file(tmp_path, name, dtype, shape):
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"keep")
    with pytest.raises(ValueError):
        write_safetensors_file(path, {name: (dtype, shape, b"xy")})
    assert path.read_bytes() == b"keep"


@pytest.mark.parametrize("damage", ["swapped", "absent", "duplicate", "empty"])
def test_fingerprint_verifies_the_index_against_shard_headers(tmp_path, damage):
    for name in ("a", "b"):
        write_safetensors_file(
            tmp_path / (name + ".safetensors"), {name: ("U8", (2,), b"xy")}
        )
    index = tmp_path / "model.safetensors.index.json"
    if damage == "duplicate":
        index.write_text(
            '{"weight_map":{"a":"b.safetensors","a":"a.safetensors","b":"b.safetensors"}}'
        )
    else:
        mapping = {
            "swapped": {"a": "b.safetensors", "b": "a.safetensors"},
            "absent": {"a": "a.safetensors", "c": "b.safetensors"},
            "empty": {},
        }[damage]
        index.write_text(json.dumps({"weight_map": mapping}))
    with pytest.raises(ValueError):
        fingerprint(tmp_path)


def test_discovery_rejects_ambiguous_unindexed_weights(tmp_path):
    for name in ("a", "b"):
        write_safetensors_file(
            tmp_path / (name + ".safetensors"), {"same": ("U8", (2,), b"xy")}
        )
    with pytest.raises(ValueError, match="Duplicate"):
        discover_weight_map(tmp_path)


@pytest.mark.parametrize("bad", ["../outside.safetensors", "/outside.safetensors"])
def test_discovery_rejects_out_of_tree_index_entries_before_editing(tmp_path, bad):
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"name": bad}})
    )
    with pytest.raises(ValueError, match="shard"):
        discover_weight_map(tmp_path)
