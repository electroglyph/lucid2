# SPDX-License-Identifier: Apache-2.0
"""Independent byte fixtures for GGUF storage and verification."""

import struct

import numpy as np
import pytest

from lucid2.edit import gguf_io as io


@pytest.mark.parametrize("optional", [False, True])
@pytest.mark.parametrize("bits", [1, 2])
def test_gguf_one_and_two_bit_blocks_do_not_share_an_id(
    tmp_path, monkeypatch, bits, optional
):
    if not optional:
        monkeypatch.setattr(io, "_gguf", None)
    kind, cols = (41, 128) if bits == 1 else (42, 64)
    codes = bytes(range(16))
    raw = b"".join(struct.pack("<e", d) + codes for d in (0.5, 2.0))
    path = io.write_gguf(tmp_path / "test.gguf", {}, {"weight": (kind, [cols, 2], raw)})
    header = io.read_gguf_header(path)
    info = header.tensors["weight"]
    assert info.qtype_name == f"Q{bits}_0"
    assert info.n_bytes == len(raw)
    assert io.read_gguf_tensor_raw(path, header, "weight") == raw


@pytest.mark.parametrize("configured", ["metadata", "argument"])
def test_gguf_writer_and_reader_agree_on_alignment(tmp_path, configured):
    kv = {"general.alignment": (4, 128)} if configured == "metadata" else {}
    options = {"alignment": 128} if configured == "argument" else {}
    tensors = {"x": (0, [1], b"ABCD"), "y": (1, [1], b"xy")}
    path = io.write_gguf(tmp_path / "aligned.gguf", kv, tensors, **options)
    hdr = io.read_gguf_header(path)
    assert hdr.alignment == 128 and hdr.data_start % 128 == 0
    for name, (_, _, raw) in tensors.items():
        assert hdr.tensors[name].offset % 128 == 0
        assert io.read_gguf_tensor_raw(path, hdr, name) == raw


@pytest.mark.parametrize(
    "damage", ["truncated", "overlap", "misaligned", "duplicate", "version"]
)
def test_gguf_layout_rejects_corrupt_shards_before_publication(tmp_path, damage):
    from lucid2.infra.weight_format import fingerprint

    tensors = {"aa": (0, [4], bytes(16)), "bb": (1, [2], bytes(4))}
    path = io.write_gguf(tmp_path / "model.gguf", {}, tensors)
    payload = bytearray(path.read_bytes())
    second = payload.index(b"bb")
    if damage == "truncated":
        payload.pop()
    elif damage == "duplicate":
        payload[second : second + 2] = b"aa"
    elif damage == "version":
        struct.pack_into("<I", payload, 4, 99)
    else:
        struct.pack_into(
            "<Q", payload, second + 2 + 4 + 8 + 4, 0 if damage == "overlap" else 17
        )
    path.write_bytes(payload)
    with pytest.raises(ValueError):
        fingerprint(path)


def test_gguf_cannot_return_partial_tensor_after_reading_header(tmp_path):
    path = io.write_gguf(tmp_path / "model.gguf", {}, {"w": (0, [4], bytes(16))})
    header = io.read_gguf_header(path)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Truncated"):
        io.read_gguf_tensor_raw(path, header, "w")


def test_gguf_truncated_and_conflicting_header_fields(tmp_path):
    path = tmp_path / "bad.gguf"
    with pytest.raises(ValueError, match="alignment"):
        io.write_gguf(path, {"general.alignment": (4, 64)}, {}, alignment=128)
    with pytest.raises(ValueError, match="alignment"):
        io.write_gguf(path, {}, {}, alignment=0)
    with pytest.raises(ValueError, match="length"):
        io.write_gguf(path, {}, {"short": (1, [8], bytes(14))})


def test_gguf_nested_block_boundaries_must_match_rows():
    with pytest.raises(ValueError, match="divisible"):
        io.tensor_nbytes([16, 2], 2)


@pytest.mark.parametrize("alignment", [0, 3])
def test_invalid_gguf_alignment_rejected_on_read(tmp_path, alignment):
    path = tmp_path / "bad.gguf"
    name = b"general.alignment"
    meta = struct.pack("<Q", len(name)) + name + struct.pack("<II", 4, alignment)
    path.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 1) + meta)
    with pytest.raises(ValueError, match="alignment"):
        io.read_gguf_header(path)


def test_gguf_metadata_reader_rejects_a_truncated_header(tmp_path):
    path = tmp_path / "short.gguf"
    path.write_bytes(b"GGUF" + bytes([3]))
    with pytest.raises(ValueError, match="Truncated"):
        io.read_gguf_header(path)


def test_ptq1_0_size_is_known_without_a_generic_dequantizer(monkeypatch):
    monkeypatch.setattr(io, "_gguf", None)
    assert io.tensor_nbytes([256, 3], 143) == 168


def test_gguf_skipped_metadata_still_checks_lengths(tmp_path):
    path = tmp_path / "model.gguf"
    # Array too large for metadata materialization, with its last byte missing.
    path.write_bytes(
        struct.pack("<4sIQQQ1sIIQ", b"GGUF", 3, 0, 1, 1, b"a", 9, 0, 257) + bytes(256)
    )
    with pytest.raises(ValueError, match="Truncated"):
        io.read_gguf_header(path)


def test_tensor_nbytes_accepts_numpy_dimensions():
    assert io.tensor_nbytes(np.array([32, 3]), 8) == 102


@pytest.mark.parametrize(
    "kind, width, length",
    [(9, 32, 36), (14, 256, 210), (26, 1, 4), (34, 256, 54), (43, 1, 1)],
)
def test_gguf_common_layout_sizes_without_optional_package(
    monkeypatch, kind, width, length
):
    monkeypatch.setattr(io, "_gguf", None)
    assert io.tensor_nbytes([width, 2], kind) == 2 * length


def test_q8_1_uses_ggml_two_half_header():
    assert io.tensor_nbytes([32], 9) == 36


def test_all_common_layouts_match_gguf_py():
    gguf = pytest.importorskip("gguf")
    checked = 0
    for kind, layout in gguf.GGML_QUANT_SIZES.items():
        # Older gguf-py releases count two full floats for Q8_1. GGML uses
        # two half floats, which the independent size test above covers.
        if kind in io.QUANT_SIZES and kind != io.GGMLType.Q8_1:
            assert io.QUANT_SIZES[kind] == layout, kind
            checked += 1
    assert checked >= 20
