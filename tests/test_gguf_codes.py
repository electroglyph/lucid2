# SPDX-License-Identifier: Apache-2.0
"""Independent byte fixtures for GGUF storage and patching."""

import struct

import numpy as np
import pytest

from lucid2.edit import gguf_io as io
from lucid2.edit.patch_gguf import CODEBOOKS, codebook_requant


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
    expected = []
    for byte in codes:
        for shift in range(0, 8, bits):
            n = (byte >> shift) & ((1 << bits) - 1)
            expected.append(2 * n - 1 if bits == 1 else n - 1)
    matrix = np.asarray(expected, dtype=np.float32)[None, :] * np.array([[0.5], [2.0]])
    path = io.write_gguf(tmp_path / "test.gguf", {}, {"weight": (kind, [cols, 2], raw)})
    header = io.read_gguf_header(path)
    info = header.tensors["weight"]
    assert info.qtype_name == f"Q{bits}_0"
    assert info.n_bytes == len(raw)
    assert io.read_gguf_tensor_raw(path, header, "weight") == raw
    np.testing.assert_array_equal(io.dequantize_gguf_tensor(raw, kind, info.ne), matrix)
    updated, *_ = codebook_requant(raw, kind, 1, 2, cols, np.eye(2, 1), 0.0)
    assert updated == raw


def test_iq4_xs_decoder_available_without_optional_gguf(monkeypatch):
    monkeypatch.setattr(io, "_gguf", None)
    # All 8 sub-blocks have scale (0b10_0001 - 32) * 0.5.
    raw = struct.pack("<eH", 0.5, 0xAAAA) + bytes([0x11]) * 4 + bytes([0xF0]) * 128
    values = io.dequantize_gguf_tensor(raw, 23, [256, 1])
    expected = np.tile([-63.5] * 16 + [56.5] * 16, 8)
    np.testing.assert_array_equal(values[0], expected)


@pytest.mark.parametrize(
    "kind,cols,raw",
    [
        (39, 32, bytes([127]) + bytes([0x88]) * 16),
        (40, 64, bytes([56]) * 4 + bytes([0x88]) * 32),
        (2, 32, bytes(2) + bytes(range(16))),
        (8, 32, bytes(2) + bytes(range(32))),
    ],
)
def test_noop_patch_preserves_signed_zeros_and_zero_scale_blocks(kind, cols, raw):
    out, *_ = codebook_requant(raw, kind, 1, 1, cols, np.ones((1, 1)), 0.0)
    assert out == raw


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


@pytest.mark.parametrize("kind,cols", [(41, 128), (42, 64)])
def test_low_bit_patch_changes_only_requested_row(kind, cols):
    first = struct.pack("<e", 1.0) + bytes(range(16))
    second = struct.pack("<e", 0.25) + bytes(range(15, -1, -1))
    coeff = 2.0 if kind == 41 else 1.0
    out, *_ = codebook_requant(first + second, kind, 1, 2, cols, np.eye(2, 1), coeff)
    expected = bytes(b ^ 255 for b in first[2:]) if kind == 41 else bytes([0x55]) * 16
    assert out == first[:2] + expected + second


def test_signed_zero_preserved_beside_a_nonzero_edit():
    first = bytes([127]) + bytes([0x22]) * 16
    second = bytes([127]) + bytes([0x88]) * 16
    out, *_ = codebook_requant(first + second, 39, 1, 2, 32, np.eye(2, 1), 1.0)
    assert out == bytes([127]) + bytes(16) + second


def test_gguf_truncated_and_conflicting_header_fields(tmp_path):
    path = tmp_path / "bad.gguf"
    with pytest.raises(ValueError, match="alignment"):
        io.write_gguf(path, {"general.alignment": (4, 64)}, {}, alignment=128)
    with pytest.raises(ValueError, match="alignment"):
        io.write_gguf(path, {}, {}, alignment=0)
    with pytest.raises(ValueError, match="length"):
        io.write_gguf(path, {}, {"short": (1, [8], bytes(14))})


def test_gguf_nested_block_boundaries_must_match_rows():
    raw = struct.pack("<e", 0.5) + bytes(16)
    with pytest.raises(ValueError, match="divisible"):
        io.dequantize_gguf_tensor(raw, 2, [16, 2])
    with pytest.raises(ValueError, match="divisible"):
        codebook_requant(raw, 2, 1, 2, 16, np.eye(2, 1), 0.0)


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
    with pytest.raises(NotImplementedError):
        io.dequantize_gguf_tensor(bytes(168), 143, [256, 3])


def _first_row_edit():
    from lucid2.edit.spec import EditSpec

    return EditSpec(np.eye(2, 1), np.ones((1, 1)), ["attn"])


@pytest.mark.parametrize("kind", [0, 1, 30, 8])
def test_gguf_patch_covers_all_four_dimensional_slices(tmp_path, kind):
    from lucid2.edit.patch_gguf import patch_gguf_shard
    from lucid2.edit.dtypes import f32_to_bf16_bytes

    name = "blk.0.attn_output.weight"
    values = np.broadcast_to(np.arange(1, 9, dtype=np.float32)[:, None], (8, 32))
    if kind == 8:
        raw = b"".join(struct.pack("<e", 1) + bytes([i]) * 32 for i in range(1, 9))
    elif kind == 30:
        raw = f32_to_bf16_bytes(values)
    else:
        raw = values.astype("<f4" if kind == 0 else "<f2").tobytes()
    ne = [32, 2, 2, 2]
    path = io.write_gguf(tmp_path / "model.gguf", {}, {name: (kind, ne, raw)})
    report = patch_gguf_shard(path, _first_row_edit())
    assert report.n_edited_tensors == 1
    updated = io.read_gguf_tensor_raw(path, io.read_gguf_header(path), name)
    actual = io.dequantize_gguf_tensor(updated, kind, ne)
    expected = values.copy()
    expected[::2] = 0
    np.testing.assert_array_equal(actual.reshape(8, 32), expected)


@pytest.mark.parametrize("dest", ["in-place", "existing", "new"])
def test_gguf_patch_failure_never_publishes_a_partial_shard(tmp_path, dest):
    from lucid2.edit.patch_gguf import patch_gguf_shard

    weights = {
        "blk.0.attn_output.weight": (0, [2, 2], np.ones((2, 2), dtype="<f4").tobytes()),
        "blk.0.ssm_out.weight": (0, [2, 3], np.ones((3, 2), dtype="<f4").tobytes()),
    }
    source = io.write_gguf(tmp_path / "model.gguf", {}, weights)
    output = None if dest == "in-place" else tmp_path / "patched.gguf"
    if dest == "existing":
        output.write_bytes(b"previous result")
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(ValueError, match="rows 3"):
        patch_gguf_shard(source, _first_row_edit(), output_path=output)
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before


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


@pytest.mark.parametrize("kind", sorted(set(CODEBOOKS) - {41, 42}))
def test_gguf_builtin_layouts_match_gguf_py(kind):
    gguf = pytest.importorskip("gguf")
    try:
        qtype = gguf.GGMLQuantizationType(kind)
    except ValueError:
        pytest.skip(f"gguf-py lacks type {kind}")
    cols, length = gguf.GGML_QUANT_SIZES[qtype]
    rng = np.random.default_rng(6677)
    raw = rng.integers(0, 256, (12, length), dtype=np.uint8)
    if kind == 39:
        raw[:, 0] = rng.integers(118, 135, 12)
    elif kind == 40:
        raw[:, :4] = rng.integers(2, 124, (12, 4))
    else:
        raw[:, :2] = np.array([1 / 16], dtype="<f2").view("u1")
        if kind == 12:
            raw[:, 2:4] = np.array([0.25], dtype="<f2").view("u1")
    try:
        expected = gguf.quants.dequantize(raw, qtype)
    except NotImplementedError:
        pytest.skip(f"gguf-py cannot decode {qtype.name}")
    actual = io.dequantize_gguf_tensor(raw.tobytes(), kind, [cols, 4, 3])
    np.testing.assert_array_equal(actual.reshape(12, cols), expected)
    updated, *_ = codebook_requant(raw.tobytes(), kind, 3, 4, cols, np.eye(4, 1), 0.0)
    assert updated == raw.tobytes()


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


@pytest.mark.parametrize(
    "ne,scale,reason", [([2], 1.0, "matrix"), ([2, 2], 4.0, "finite")]
)
def test_gguf_patch_rejects_invalid_projection_without_writing(
    tmp_path, ne, scale, reason
):
    from lucid2.edit.patch_gguf import patch_gguf_shard

    raw = np.full(ne, 32768, dtype="<f2").tobytes()
    path = io.write_gguf(
        tmp_path / "model.gguf", {}, {"blk.0.attn_output.weight": (1, ne, raw)}
    )
    original = path.read_bytes()
    edit = _first_row_edit()
    edit.scales[0, 0] = scale
    with pytest.raises(ValueError, match=reason):
        patch_gguf_shard(path, edit)
    assert path.read_bytes() == original


def test_gguf_codebook_rejects_nonfinite_projection_instead_of_saturating():
    raw = struct.pack("<e", 1) + bytes([1]) * 32
    with pytest.raises(ValueError, match="finite"):
        codebook_requant(raw, 8, 1, 1, 32, np.ones((1, 1)), float("nan"))


def test_gguf_patch_callback_failure_rolls_back(tmp_path):
    from lucid2.edit.patch_gguf import patch_gguf_shard

    weights = {
        "blk.0.attn_output.weight": (0, [2, 2], np.ones((2, 2), dtype="<f4").tobytes())
    }
    path = io.write_gguf(tmp_path / "model.gguf", {}, weights)
    original = path.read_bytes()

    def cancel(_):
        raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        patch_gguf_shard(path, _first_row_edit(), on_tensor=cancel)
    assert path.read_bytes() == original


@pytest.mark.parametrize("bad_target", [False, True])
def test_gguf_feedback_detects_nonfinite_projection_or_reconstruction(bad_target):
    from lucid2.edit.patch_gguf import feedback_requant

    class Quantizer:
        def quantize(self, matrix, kind, length):
            assert np.isfinite(matrix).all()
            return np.full(matrix.shape, np.nan, dtype="<f4").tobytes()

    with pytest.raises(ValueError, match="finite"):
        feedback_requant(
            np.ones((2, 2)),
            0,
            16,
            np.eye(2, 1),
            np.nan if bad_target else 1,
            Quantizer(),
        )
