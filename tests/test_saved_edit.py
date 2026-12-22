# SPDX-License-Identifier: Apache-2.0
"""Small numerical fixtures for legacy projection compilation and replay."""

import hashlib
import json

import numpy as np
import pytest

from lucid2.analysis.directions import DirectionSet
from lucid2.config import ComponentConfig, ModelConfig, ProjectConfig
from lucid2.edit.spec import EditSpec, build_edit_spec, project_weight_matrix
from lucid2.reporting.reproduce import build_reproduce_manifest
from lucid2.search.kernels import build_lora_scales_for_params


def _inputs():
    x = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 0]], dtype=np.float32
    )
    dirs = DirectionSet(
        {"chat": x},
        {"chat": x},
        {"chat": x},
        {"chat": np.linalg.norm(x, axis=1)},
        list("abcde"),
    )
    model = ModelConfig("fixture", "test", 2, 3, components=[ComponentConfig("attn")])
    return dirs, model


def _trial(tmp_path, k=1, strength=1.0):
    params = dict(k=k, attn_max=strength, attn_width=4.0, attn_peak=0.0, attn_min=1.0)
    path = tmp_path / "trials.jsonl"
    path.write_text(json.dumps(dict(trial=3, kernel="constant", params=params)) + "\n")
    return path


def _edit(**kwargs):
    return EditSpec(np.eye(3, 1), np.ones((2, 1)), ["attn"], **kwargs)


@pytest.mark.parametrize("kind", ["directions", "edit"])
@pytest.mark.parametrize("filename", ["artifact", "artifact.npz", "artifact.v1"])
def test_saving_returns_a_readable_path(tmp_path, kind, filename):
    item = _inputs()[0] if kind == "directions" else _edit()
    result = item.save(tmp_path / filename)
    assert result.is_file()
    loaded = type(item).load(result)
    if kind == "directions":
        np.testing.assert_array_equal(
            loaded.directions["chat"], item.directions["chat"]
        )
    else:
        assert loaded.fingerprint() == item.fingerprint()


def test_sparse_direction_archive_can_be_resaved_without_missing_arrays(tmp_path):
    first = tmp_path / "minimal.npz"
    np.savez(first, dir_chat=np.eye(3, dtype="f"))
    dirs = DirectionSet.load(first)
    saved = dirs.save(tmp_path / "saved.npz")
    result = DirectionSet.load(saved)
    np.testing.assert_array_equal(result.directions["chat"], np.eye(3))
    assert result.mean_pos == result.mean_neg == result.separation == {}


@pytest.mark.parametrize("array", ["Q", "G", "scales", "comps", "norm_preserving"])
def test_saved_fingerprint_checked_on_load_even_after_valid_npz_rewrite(
    tmp_path, array
):
    path = _edit(G=np.ones((2, 1, 3))).save(tmp_path / "edit.npz")
    with np.load(path) as z:
        items = dict(z)
    if array == "norm_preserving":
        meta = json.loads(str(items["lucid2_meta"]))
        meta[array] = True
        items["lucid2_meta"] = np.array(json.dumps(meta))
    elif array == "comps":
        items[array] = np.array(["mlp"])
    else:
        items[array].flat[0] += 0.25
    np.savez(path, **items)
    with pytest.raises(ValueError, match="fingerprint"):
        EditSpec.load(path)


def test_fingerprint_distinguishes_different_projection_shapes():
    # Both bases have unit columns. Their byte streams and scales coincide.
    q = np.eye(2, dtype=np.float32)
    global_basis = EditSpec(q, np.ones((2, 1)), ["attn"])
    local_basis = EditSpec(q.reshape(2, 2, 1), np.ones((2, 1)), ["attn"])
    assert global_basis.fingerprint() != local_basis.fingerprint()


@pytest.mark.parametrize("old_metadata", [True, False])
def test_old_edit_and_fingerprint_load_without_conversion(tmp_path, old_metadata):
    edit = _edit()
    old = hashlib.sha256(
        edit.Q.tobytes() + edit.scales.tobytes() + b"attn"
    ).hexdigest()[:16]
    payload = dict(Q=edit.Q, scales=edit.scales, comps=np.array(edit.comps))
    if old_metadata:
        payload["lucid2_meta"] = np.array(json.dumps({"fingerprint": old}))
    path = tmp_path / "old.npz"
    np.savez(path, **payload)
    restored = EditSpec.load(path)
    assert restored.fingerprint() == edit.fingerprint()
    np.testing.assert_array_equal(restored.basis_for(0, 0), edit.Q)


@pytest.mark.parametrize(
    "kind", ["bad_basis", "bad_gain", "bad_scale", "no_columns", "duplicates"]
)
def test_invalid_edits_fail_before_any_weight_change(kind):
    q = np.eye(3, 1)
    gains = np.ones((2, 1, 3))
    scales = np.ones((2, 1))
    comps = ["attn"]
    if kind == "bad_basis":
        q[1] = np.nan
    if kind == "bad_gain":
        gains[0, 0, 0] = np.nan
    if kind == "bad_scale":
        scales[0] = np.inf
    if kind == "no_columns":
        q = q[:, :0]
    if kind == "duplicates":
        comps *= 2
        gains = np.ones((2, 2, 3))
        scales = np.ones((2, 2))
    with pytest.raises(ValueError):
        EditSpec(q, scales, comps, G=gains)


@pytest.mark.parametrize("strength", [0.000003, 0.0000005, 0.642858, 1.00007])
def test_compiled_scales_match_deployed_adapter_payload(tmp_path, strength):
    dirs, model = _inputs()
    edit = build_edit_spec(
        dirs, "points:1c", _trial(tmp_path, strength=strength), 3, model
    )
    index = [dict(cand=0, layer=layer, comp="attn") for layer in range(2)]
    requests = build_lora_scales_for_params(index, edit.params, kernel_name=edit.kernel)
    deployed = np.zeros_like(edit.scales)
    for req in requests:
        deployed[req["id"], 0] = req["scale"]
    np.testing.assert_array_equal(edit.scales, deployed)


def test_compiled_projection_matches_explicit_adapter_columns(tmp_path):
    dirs, model = _inputs()
    edit = build_edit_spec(dirs, "points:1c,2c", _trial(tmp_path, k=2), 3, model)
    w = np.eye(3)
    basis = dirs.directions["chat"][[1, 2]].astype(np.float64)
    basis /= np.linalg.norm(basis, axis=1, keepdims=True)
    expected = w - sum(np.outer(r, r @ w) for r in basis)
    actual = project_weight_matrix(w, edit.basis_for(0, 0), edit.scales[0, 0])
    np.testing.assert_allclose(actual, expected, atol=1e-7)


def test_requested_gains_that_do_not_exist_are_not_silently_ignored(tmp_path):
    dirs, model = _inputs()
    with pytest.raises(FileNotFoundError):
        build_edit_spec(
            dirs,
            "points:1c",
            _trial(tmp_path),
            3,
            model,
            gains_npz=tmp_path / "missing.npz",
        )


def test_declared_gain_file_is_resolved_from_adapter_manifest(tmp_path):
    dirs, model = _inputs()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(dict(use_post_norm_gains=True, gains_file="scale.npz"))
    )
    opts = dict(adapters_manifest=manifest)
    with pytest.raises(FileNotFoundError):
        build_edit_spec(dirs, "points:1c", _trial(tmp_path), 3, model, **opts)
    gains = np.arange(6, dtype="f").reshape(2, 1, 3)
    np.savez(tmp_path / "scale.npz", G=gains, comps=["attn"])
    edit = build_edit_spec(dirs, "points:1c", _trial(tmp_path), 3, model, **opts)
    np.testing.assert_array_equal(edit.G, gains)


def test_adapter_manifest_prevents_reuse_of_stale_gains(tmp_path):
    dirs, model = _inputs()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(use_post_norm_gains=False, gains_file=None)))
    old = tmp_path / "gains.npz"
    np.savez(old, G=np.zeros((2, 1, 3)), comps=["attn"])
    edit = build_edit_spec(
        dirs,
        "points:1c",
        _trial(tmp_path),
        3,
        model,
        adapters_manifest=manifest,
        gains_npz=old,
    )
    assert edit.G is None


def test_reproduction_manifest_carries_the_selected_edit_settings():
    dirs, model = _inputs()
    cfg = ProjectConfig(model=model)
    cfg.search.kernel = "triangular"
    cfg.bake.norm_preserving = True
    edit = _edit(
        params={"k": 1, "attn_max": 0.75},
        kernel="gaussian",
        norm_preserving=False,
        layer_lo=1,
        layer_hi=2,
    )
    record = build_reproduce_manifest(cfg, edit, source_model="org/test")
    assert record["trial_params"] == edit.params
    assert record["bake"]["norm_preserving"] == edit.norm_preserving
    assert record["search"]["kernel"] == edit.kernel
    assert record["model"]["layer_lo"] == edit.layer_lo


def _isolate_replay(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import lucid2.auto as auto
    from lucid2.analysis import directions
    from lucid2.capture import base, hf_torch
    from lucid2.presets.tasks import TASKS
    from lucid2.edit.safetensors_io import write_safetensors_file

    dirs, model = _inputs()
    cfg = ProjectConfig(model=model)
    src = tmp_path / "source"
    w = np.arange(6, dtype=np.float32).reshape(3, 2)
    write_safetensors_file(
        src / "model.safetensors",
        {
            "model.layers.0.self_attn.o_proj.weight": ("F32", w.shape, w.tobytes()),
            "model.layers.1.self_attn.o_proj.weight": ("F32", w.shape, w.tobytes()),
        },
    )
    monkeypatch.setattr(auto, "build_auto_config", lambda *a, **kw: cfg)
    monkeypatch.setattr(
        auto, "_prepare_auto_prompts", lambda *a, **kw: tmp_path / "unused"
    )
    monkeypatch.setattr(auto, "detect_backend", lambda *a, **kw: "hf_torch")
    monkeypatch.setattr(
        TASKS, "get", lambda *a: SimpleNamespace(bad_prompts=None, good_prompts=None)
    )
    monkeypatch.setattr(base, "ActivationStore", lambda *a, **kw: object())
    monkeypatch.setattr(
        hf_torch.HFTorchCaptureBackend, "capture", lambda *a, **kw: None
    )
    monkeypatch.setattr(directions, "compute_directions", lambda *a, **kw: dirs)
    send = Mock()
    monkeypatch.setattr(auto, "push_model_to_hub", send)
    edit = build_edit_spec(dirs, "points:1c", _trial(tmp_path), 3, model)
    record = build_reproduce_manifest(
        cfg, edit, source_model=str(src), trial_params=edit.params
    )
    record["bake"]["norm_preserving"] = False
    record["search"]["kernel"] = "constant"
    return record, edit, send


def test_legacy_replay_constructs_the_edit_offline(tmp_path, monkeypatch):
    from lucid2.reporting.reproduce import reproduce_from_manifest

    record, edit, send = _isolate_replay(tmp_path, monkeypatch)
    path = tmp_path / "reproduce.json"
    path.write_text(json.dumps(record))
    out = reproduce_from_manifest(path, work_dir=tmp_path / "work")
    assert out.fingerprint_matched and out.edit_fingerprint == edit.fingerprint()
    send.assert_not_called()


@pytest.mark.parametrize("missing", [False, True])
def test_legacy_replay_blocks_mismatched_or_missing_fingerprint_before_hub(
    tmp_path, monkeypatch, missing
):
    from lucid2.reporting.reproduce import reproduce_from_manifest

    record, _, send = _isolate_replay(tmp_path, monkeypatch)
    if missing:
        del record["edit_fingerprint"]
    else:
        record["edit_fingerprint"] = "0123456789abcdef"
    path = tmp_path / "reproduce.json"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="fingerprint"):
        reproduce_from_manifest(
            path, work_dir=tmp_path / "work", push_to_hub="org/test"
        )
    send.assert_not_called()


def test_legacy_replay_ignores_gains_from_previous_work(tmp_path, monkeypatch):
    from lucid2.reporting.reproduce import reproduce_from_manifest

    record, edit, send = _isolate_replay(tmp_path, monkeypatch)
    path = tmp_path / "reproduce.json"
    path.write_text(json.dumps(record))
    stale = tmp_path / "work" / "adapters"
    stale.mkdir(parents=True)
    np.savez(stale / "gains.npz", G=np.zeros((2, 1, 3)), comps=["attn"])
    out = reproduce_from_manifest(path, work_dir=tmp_path / "work")
    assert out.fingerprint_matched
    assert EditSpec.load(tmp_path / "work" / "edit.npz").G is None


def test_manifest_defaults_to_the_running_package_version():
    from lucid2 import __version__

    _, model = _inputs()
    record = build_reproduce_manifest(
        ProjectConfig(model=model), _edit(), source_model="org/test"
    )
    assert record["lucid2_version"] == __version__


def test_archived_legacy_projection_still_replays_original_precision(
    tmp_path, monkeypatch
):
    from lucid2.reporting.reproduce import reproduce_from_manifest

    record, _, send = _isolate_replay(tmp_path, monkeypatch)
    record.pop("edit_fingerprint_version", None)
    record["directions"]["basis_spec"] = "points:1c,2c"
    record["trial_params"].update(k=2, attn_max=0.3876246)
    dirs, _ = _inputs()
    columns = dirs.directions["chat"][[1, 2]].T.astype(np.float64)
    columns /= np.linalg.norm(columns, axis=0)
    q, _ = np.linalg.qr(columns)
    scales = np.full((2, 1), 0.3876246, dtype=np.float32)
    record["edit_fingerprint"] = hashlib.sha256(
        q.astype(np.float32).tobytes() + scales.tobytes() + b"attn"
    ).hexdigest()[:16]
    path = tmp_path / "reproduce.json"
    path.write_text(json.dumps(record))
    out = reproduce_from_manifest(path, work_dir=tmp_path / "work")
    assert out.fingerprint_matched
    saved = EditSpec.load(tmp_path / "work" / "edit.npz")
    np.testing.assert_array_equal(saved.scales, scales)
    np.testing.assert_array_equal(saved.Q, q.astype(np.float32))


def test_legacy_edit_still_validates_its_recorded_fingerprint(tmp_path):
    edit = _edit()
    path = tmp_path / "old.npz"
    np.savez(
        path,
        Q=edit.Q,
        scales=edit.scales,
        comps=np.array(edit.comps),
        lucid2_meta=json.dumps({"fingerprint": "0123456789abcdef"}),
    )
    with pytest.raises(ValueError, match="fingerprint"):
        EditSpec.load(path)


def test_local_projection_uses_same_fallback_as_adapter_generation(tmp_path):
    from lucid2.analysis.basis import build_basis

    dirs, model = _inputs()
    model.n_layer = 3
    dirs.directions["chat"][3] = [1, 1, 0]
    spec = "local:1:0"
    reference = build_basis(dirs, spec)
    edit = build_edit_spec(dirs, spec, _trial(tmp_path), 3, model)
    np.testing.assert_allclose(
        edit.basis_for(2, 0), reference.basis_for_layer(2), atol=1e-7
    )


def test_missing_adapter_manifest_is_not_silently_ignored(tmp_path):
    dirs, model = _inputs()
    with pytest.raises(FileNotFoundError):
        build_edit_spec(
            dirs,
            "points:1c",
            _trial(tmp_path),
            3,
            model,
            adapters_manifest=tmp_path / "missing.json",
        )


@pytest.mark.parametrize("dest", ["same", "parent", "child", "unrelated"])
def test_bake_copy_does_not_delete_a_source_or_existing_files(
    tmp_path, monkeypatch, dest
):
    from lucid2.auto import _copy_checkpoint_for_bake
    import os

    root = tmp_path / "root"
    src = root / "stock"
    src.mkdir(parents=True)
    dst = {
        "same": src,
        "parent": root,
        "child": src / "baked",
        "unrelated": tmp_path / "other",
    }[dest]
    if dest == "unrelated":
        dst.mkdir()
        (dst / "keep").write_bytes(b"not an export")
    (src / "weights").write_bytes(b"stock")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    # Bound the old recursive copy on a nested destination.
    if dest == "child":
        walk = os.walk
        monkeypatch.setattr(os, "walk", lambda root: [next(walk(root))])
    with pytest.raises((ValueError, FileExistsError)):
        _copy_checkpoint_for_bake(src, dst, {"weights"})
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize(
    "target", ["nested/part.safetensors", "realignment-edit.npz", "reproduce.json"]
)
def test_bake_copy_breaks_links_for_all_files_updated_by_replay(tmp_path, target):
    from lucid2.auto import _copy_checkpoint_for_bake

    stock = tmp_path / "stock"
    stage = tmp_path / "stage"
    file = stock / target
    file.parent.mkdir(parents=True)
    file.write_bytes(b"original")
    _copy_checkpoint_for_bake(stock, stage, {"./nested/part.safetensors"})
    (stage / target).write_bytes(b"edited")
    assert file.read_bytes() == b"original"


def test_legacy_replay_with_explicit_source_as_output_leaves_source_alone(
    tmp_path, monkeypatch
):
    from lucid2.reporting.reproduce import reproduce_from_manifest

    record, _, send = _isolate_replay(tmp_path, monkeypatch)
    path = tmp_path / "reproduce.json"
    path.write_text(json.dumps(record))
    src = tmp_path / "source"
    original = (src / "model.safetensors").read_bytes()
    with pytest.raises((ValueError, FileExistsError)):
        reproduce_from_manifest(path, work_dir=tmp_path / "work", output=src)
    assert (src / "model.safetensors").read_bytes() == original


def test_matching_replay_bakes_copied_weights_and_calls_mock_hub_once(
    tmp_path, monkeypatch
):
    from lucid2.reporting.reproduce import reproduce_from_manifest
    from lucid2.edit.safetensors_io import read_safetensors_header, read_tensor_bytes

    record, edit, send = _isolate_replay(tmp_path, monkeypatch)
    path = tmp_path / "reproduce.json"
    path.write_text(json.dumps(record))
    src = tmp_path / "source" / "model.safetensors"
    original = src.read_bytes()
    out = tmp_path / "export"
    result = reproduce_from_manifest(
        path, work_dir=tmp_path / "work", output=out, push_to_hub="org/test"
    )
    assert result.fingerprint_matched
    send.assert_called_once()
    assert src.read_bytes() == original
    shard = out / "model.safetensors"
    header, offset = read_safetensors_header(shard)
    with shard.open("rb") as stream:
        for info in header.values():
            baked = np.frombuffer(
                read_tensor_bytes(stream, offset, info), dtype="f"
            ).reshape(3, 2)
            np.testing.assert_array_equal(baked, [[0, 0], [2, 3], [4, 5]])


def test_replay_bake_failure_leaves_no_partial_export(tmp_path, monkeypatch):
    from lucid2.reporting.reproduce import reproduce_from_manifest
    from lucid2.edit import bake

    record, _, send = _isolate_replay(tmp_path, monkeypatch)
    path = tmp_path / "reproduce.json"
    path.write_text(json.dumps(record))
    out = tmp_path / "edited"

    def abort(directory, *args, **kwargs):
        (directory / "model.safetensors").write_bytes(b"partial")
        raise ValueError("bad shape")

    monkeypatch.setattr(bake, "bake_safetensors", abort)
    with pytest.raises(ValueError, match="bad shape"):
        reproduce_from_manifest(
            path, work_dir=tmp_path / "work", output=out, push_to_hub="org/test"
        )
    assert not out.exists()
    send.assert_not_called()


@pytest.mark.parametrize("target", ["work_dir", "export_peft"])
def test_replay_never_uses_the_source_for_auxiliary_output(
    tmp_path, monkeypatch, target
):
    from lucid2.reporting.reproduce import reproduce_from_manifest

    record, _, send = _isolate_replay(tmp_path, monkeypatch)
    path = tmp_path / "reproduce.json"
    path.write_text(json.dumps(record))
    src = tmp_path / "source"
    options = {"work_dir": tmp_path / "work", target: src}
    with pytest.raises((ValueError, FileExistsError)):
        reproduce_from_manifest(path, **options)
    assert {p.name for p in src.iterdir()} == {"model.safetensors"}


def test_legacy_cli_does_not_attribute_edited_trial_to_hardware(
    tmp_path, monkeypatch, capsys
):
    from lucid2.cli import main

    record, _, _ = _isolate_replay(tmp_path, monkeypatch)
    record["trial_params"]["attn_max"] = 0.33
    path = tmp_path / "reproduce.json"
    path.write_text(json.dumps(record))
    main(["reproduce", str(path), "--work-dir", str(tmp_path / "work")])
    out = capsys.readouterr().out
    assert "Exact match:" in out and "no" in out
    assert "different hardware" not in out


def test_fingerprint_version_2_needs_a_fingerprint(tmp_path):
    edit = _edit()
    path = tmp_path / "edit.npz"
    np.savez(
        path,
        Q=edit.Q,
        scales=edit.scales,
        comps=np.array(edit.comps),
        lucid2_meta=json.dumps({"fingerprint_version": 2}),
    )
    with pytest.raises(ValueError, match="fingerprint"):
        EditSpec.load(path)


def test_new_manifest_with_gains_never_silently_replays_without_them(
    tmp_path, monkeypatch
):
    from lucid2.reporting.reproduce import reproduce_from_manifest

    record, _, send = _isolate_replay(tmp_path, monkeypatch)
    record["model"]["use_post_norm_gains"] = True
    path = tmp_path / "reproduce.json"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="gain"):
        reproduce_from_manifest(path, work_dir=tmp_path / "work")
