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
    for name in ("embedding", "head", "scales"):
        save_file({"x": torch.ones(2)}, tmp_path / f"{name}.st")
    save_file({"proj.weight." + k: v for k, v in _parts(5, 512).items()}, tmp_path / "layer-00.st")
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
    changed_g = g.clone()
    changed_g[3] ^= 0x55
    target[3] = tc.decode(q, changed_g, s, r, d)[3]
    update = tc.fit(target, q, g, s, r, d)
    actual = tc.decode(*update, r, d)
    assert torch.equal(actual[4:], w[4:])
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


@pytest.mark.parametrize("bits", [0, 3, 4, 8])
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
def archive(tmp_path, request):
    version = getattr(request, "param", 2)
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
        json.dumps({"format": f"glimmer-ternary-v{version}", "layers": 2, "modality": "text"})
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
                128 if narrow else 512, 512, (8 if i and version == 2 else 4) if narrow else 0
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
    entry = root / "alternate_mlx.py"
    entry.write_text("raise RuntimeError('must never execute')\n")
    (root / "private_mlx.py").write_text("unlisted")
    with (root / "SHA256SUMS").open("a") as sums:
        sums.write(f"{ternary.checksum(entry)}  {entry.name}\n")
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


@pytest.mark.parametrize("archive", [1, 2], indirect=True)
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
    fmt = json.loads((archive / "pack.json").read_text())["format"]
    assert model.s3_codec.storage_version == fmt + "-projection-v3"
    expected = [4, 4] if fmt == "glimmer-ternary-v1" else [4, 8]
    assert [layer.self_attn.v_proj.bits for layer in layers] == expected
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
        assert (staged / "alternate_mlx.py").is_file()
        assert not (staged / "private_mlx.py").exists()
        assert "s3.json" not in {p.name for p in staged.iterdir()}

    api.upload_folder.side_effect = check_upload
    hub.push_model_to_hub(stage, "org/synthetic", source_model=archive, api=api)
    api.upload_folder.assert_called_once()


@pytest.mark.parametrize("bits", [0, 3, 4, 8])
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


@pytest.mark.parametrize("anchor_gain", [1., .75])
def test_packed_regression_composition_and_failed_replay(archive, anchor_gain):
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

    limited = dict(a, center=0, strength=10.0)
    assert apply(limited) == apply(dict(limited, update_limit=0.4))
    assert len({apply(dict(limited, update_limit=c)) for c in (0.2, 0.4, 0.6)}) == 3
    for invalid in (0.1, 0.7, float("nan"), True):
        with pytest.raises(ValueError, match="update limit"):
            s.apply(dict(limited, update_limit=invalid))

    params = dict(
        a,
        composition={
            "anchor_digest": apply(a),
            "donor": b,
            "donor_digest": apply(b),
            "gain": 0.5,
        },
    )
    params["composition"]["anchor_gain"] = anchor_gain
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
    assert "rotated ternary" in s3_card(row, [])
    row["generation"]["ternary_format"] = "glimmer-ternary-v1"
    assert "glimmer-ternary-v1" in s3_card(row, [])
    assert "original `.st`" not in s3_card(row, [])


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


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_measured_ternary_fits(archive, tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm required")
    from types import SimpleNamespace

    from lucid2.infra.principal import attach
    from lucid2.modifiers.shared_subspace_steering import (
        engine,
        principal,
        ternary_archive,
    )
    from lucid2.search.schedule import locations, principal_trials
    from lucid2.search.stock_windows import GATE

    model, _ = ternary_archive.load(archive, device=device)
    s = engine.Session.__new__(engine.Session)
    s.local = SimpleNamespace(model=model)
    s.codec = model.s3_codec
    s.codec.record = True
    s.writers = engine.inventory(model.model.language_model.layers)
    s.original, s.injection = {}, {}
    s.visits = {}
    s.good = range(8)
    s.g = {0: torch.randn(8, 512)}
    s.b = {0: torch.randn(8, 512)}
    s.x = {(0, j): torch.randn(16, 512) for j in range(2)}
    from lucid2.modifiers.shared_subspace_steering.joint import active_paths

    decoder = model.model.language_model
    s.local.get_layers = lambda: decoder.layers
    s.local.get_logits = lambda x: decoder(inputs_embeds=x, use_cache=False)
    measured = active_paths(
        s.local, s.writers, torch.randn(2, 3, 512, device=device, dtype=torch.bfloat16)
    )
    assert set(measured) == {(i, j) for i in range(2) for j in range(2)}
    s.joint = s.oblique_sites = {k: measured[k] for k in s.x}
    s.joint_cache = {}
    s.eligible = set(s.x)
    s.specs = {
        0: {j: {"kind": "norm", "taps": [torch.randn(512).tolist()]} for j in range(2)}
    }
    s.d = torch.nn.functional.normalize(torch.randn(2, 512))
    s.gradients = {0: torch.randn(512)}
    s.principal_sites = principal.sites(s)
    s.stock_sites = principal.stock_sites(s)
    assert s.stock_sites == set(s.x)
    writers = [[0, 0], [0, 1]]
    stock = [m.s3_storage.clone() for m in s.writers[0]]

    def run(p):
        digest = s.apply(p)
        assert digest and len(s.original) == len(p["writers"])
        s.restore()
        assert all(
            torch.equal(w, m.s3_storage)
            for w, m in zip(stock, s.writers[0], strict=True)
        )
        assert s.apply(p) == digest
        s.restore()
        return digest

    for fit in ("suppression", "redirection"):
        run(
            {
                "fit": fit,
                "writers": writers,
                "gamma": float(fit == "redirection"),
                "fraction": 0.25,
                "preserve": 1.0,
            }
        )
    joint = {
        "fit": "joint",
        "source": 0,
        "writers": writers,
        "rank": 3,
        "strength": 1.0,
        "basis": "local",
        "modes": False,
        "weighted": True,
        "protection": 0.1,
    }
    run(dict(fit="principal", basis="stock", writers=writers, strength=1.0, **GATE))
    assert run(joint) != run(dict(joint, residual_fit=True))
    source = dict(joint, fit="oblique", covariance_ridge=0.1, healing=1.0)
    digest = run(source)
    assert s.principal_sites == set(s.x)
    s.windows = [(0, [0])]
    s.oblique = True
    s.modes = {}
    proposals = list(locations(s))
    assert {p["fit"] for p in proposals} == {
        "regression",
        "oblique",
        "joint",
        "suppression",
        "principal",
    }
    assert all(p["storage_policy"] == "exact" for p in proposals)
    for fit in ("joint", "oblique"):
        choices = [p for p in proposals if p["fit"] == fit]
        assert {p["residual_fit"] for p in choices} == {False, True}
        assert run(choices[0]) != run(dict(choices[0], residual_fit=False))
    assert run(source) == digest
    trial = SimpleNamespace(
        number=0,
        value=1.0,
        user_attrs={
            "parameters": source,
            "digest": digest,
            "writer_stats": s.writer_stats,
        },
    )
    (refit,) = principal_trials(s, [trial], 1)
    anchor = run(refit)
    from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit

    with pytest.raises(IneligibleFit, match="Unchanged"):
        s.apply(
            dict(
                refit,
                composition={
                    "anchor_digest": anchor,
                    "gain": 0.5,
                    "transfers": [{"move": [0, 1, "output", 0, 16, 0.0]}],
                },
            )
        )
    assert not s.original and not s.codec.edited
    run(
        dict(
            refit,
            composition={
                "anchor_digest": anchor,
                "gain": 0.5,
                "transfers": [{"move": [0, 1, "input", 0, 2, 0.5]}],
            },
        )
    )
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 1, "lora_alpha": 1})
    )
    name = s.writers[0][1].s3_project.args[0]
    save_file(
        {
            name + ".lora_B.weight": torch.randn(512, 1) * 0.01,
            name + ".lora_A.weight": torch.randn(1, 512),
        },
        adapter / "adapter_model.safetensors",
    )
    work = tmp_path / "study"
    key = attach(s, work, adapter)
    params = {
        "fit": "principal",
        "basis": "adapter",
        "writers": [[0, 1]],
        "strength": 1.0,
    }
    assert next(locations(s))["basis"] == "adapter"
    expected = run(params)
    s.principal_factors = {}
    attach(s, work, expected=key)
    assert run(params) == expected
    s.writers[0][1].s3_storage[0] ^= 1
    assert principal.sites(s) == {(0, 0)}


def test_rotated_attention_cycle(archive):
    from types import SimpleNamespace

    from lucid2.modifiers.shared_subspace_steering import engine, ternary_archive
    from lucid2.search.stock_windows import cycle_length

    model, _ = ternary_archive.load(archive, device="cpu")
    layers = list(model.model.language_model.layers) * 2
    writers = engine.inventory(layers[:2])
    session = SimpleNamespace(
        writers={i: writers[i % 2] for i in range(4)},
        principal_sites=set(),
        local=SimpleNamespace(get_layers=lambda: layers),
    )
    assert cycle_length(session) == 2
    layers[0].self_attn.sliding_window = None
    assert cycle_length(session) == 1


def test_ternary_rounding_improves_deployed_weights():
    from lucid2.modifiers.shared_subspace_steering import ternary_codec as tc

    torch.manual_seed(12)
    parts = _parts(32, 512)
    w = tc.decode(**parts)
    target = w.float() + 0.002 * torch.randn_like(w.float())
    actual = tc.decode(*tc.fit(target, **parts), parts["r"], parts["d"])
    assert not torch.equal(w, actual)
    assert ((target - actual).norm(dim=1) <= (target - w).norm(dim=1)).all()


@pytest.mark.parametrize(
    "files",
    [[], ["../a.st"], ["a.st", "a.st"], ["a.st", "b.safetensors"], ["code.py"], "a.st"],
)
def test_invalid_rotated_shards(files):
    from lucid2.infra import ternary

    with pytest.raises(ValueError, match="shard"):
        ternary.packed_files({"format": "renamed-archive", "layers": 1, "files": files})


def test_causal_rotated_archive(tmp_path):
    pytest.importorskip("accelerate")
    tf = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models

    from lucid2.infra import ternary
    from lucid2.modifiers.shared_subspace_steering import engine, ternary_archive

    torch.manual_seed(12)
    root = tmp_path / "alternate"
    root.mkdir()
    cfg = tf.LlamaConfig(
        vocab_size=32,
        hidden_size=512,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=8,
        num_key_value_heads=2,
        attention_bias=True,
        tie_word_embeddings=False,
    )
    cfg.save_pretrained(root)
    tf.PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"x": 0}, unk_token="x"))
    ).save_pretrained(root)
    with torch.device("meta"):
        skeleton = tf.AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
    shards = [{}, {}]
    for key, param in skeleton.named_parameters():
        if param.ndim == 1:
            shards[0][key] = torch.ones_like(param, device="cpu")
            continue
        bits = (
            3
            if key.endswith("embed_tokens.weight")
            else 4
            if key == "lm_head.weight"
            else 0
        )
        for part, value in _parts(*param.shape, bits).items():
            shards[int(part == "q")][key + "." + part] = value
    files = ["layer-data.safetensors", "codes.safetensors"]
    for shard, name in zip(shards, files, strict=True):
        save_file(shard, root / name)
    (root / "pack.json").write_text(
        json.dumps(
            {"format": "renamed-archive", "modality": "text", "layers": 1, "files": files}
        )
    )
    ternary.write_checksums(root)
    model, _ = ternary_archive.load(root, "cpu")
    writers = engine.inventory(model.model.layers)
    assert len(writers[0]) == 2
    embedding = model.get_input_embeddings()
    x = embedding(torch.arange(4)[None])
    assert torch.isfinite(model(inputs_embeds=x).logits).all()
    writer = model.model.layers[0].self_attn.o_proj
    assert writer.bias.eq(1).all()
    codec = model.s3_codec
    codec.record = True
    stock = writer.s3_storage.clone()
    target = writer.s3_project(-writer.weight)
    writer.s3_storage.copy_(writer.s3_deploy())
    dest = tmp_path / "export"
    codec.export(dest, model, {writer.s3_storage: stock})
    ternary.verify(dest)
    restored, _ = ternary_archive.load(dest, "cpu")
    assert torch.equal(restored.model.layers[0].self_attn.o_proj.weight, target)


def test_rotated_bindings_follow_each_block(archive):
    from safetensors.torch import load_file

    from lucid2.infra import ternary
    from lucid2.modifiers.shared_subspace_steering import ternary_archive

    original, _ = ternary_archive.load(archive, "cpu")
    # Replace a single packed output with an ordinary BF16 linear weight.
    key = "self_attn.o_proj.weight"
    layer = load_file(archive / "layer-01.st")
    scales = load_file(archive / "scales.st")
    for part in "qgr":
        layer.pop(f"{key}.{part}")
    for part in "ds":
        scales.pop(f"1.{key}.{part}")
    layer[key] = torch.eye(512, dtype=torch.bfloat16)
    save_file(layer, archive / "layer-01.st")
    save_file(scales, archive / "scales.st")
    ternary.write_checksums(archive)
    updated, _ = ternary_archive.load(archive, "cpu")
    removed = "model.language_model.layers.1.self_attn.o_proj"
    assert set(updated.s3_codec.modules) == set(original.s3_codec.modules) - {removed}
    assert type(updated.get_submodule(removed)) is torch.nn.Linear


@pytest.mark.parametrize("autocast", [False, True])
def test_rotated_gradient_preserves_small_terms_across_tiles(autocast):
    from lucid2.modifiers.shared_subspace_steering.ternary_linear import RotatedLinear

    # Three CPU tiles with identical decoded rows. The large contributions
    # cancel, leaving exactly one copy of the middle row.
    n = 12288
    parts = {
        "q": torch.full((n, 256), 0x88, dtype=torch.uint8),
        "s": torch.ones(n, 8, dtype=torch.float16),
        "d": torch.ones(512, dtype=torch.float16),
    }
    w = RotatedLinear(torch.nn.Linear(512, n, bias=False, device="meta"), parts, "cpu")
    x = torch.zeros(1, 512, dtype=torch.bfloat16, requires_grad=True)
    grad = torch.zeros(1, n, dtype=x.dtype)
    grad[0, 0], grad[0, 4096], grad[0, 8192] = 512, 1, -512
    out = w(x)
    with torch.autocast("cpu", enabled=autocast):
        out.backward(grad)
    row = w.weight[4096:4097]
    assert row.any() and torch.equal(x.grad, row)


@pytest.mark.parametrize("bits", [0, 3, 4, 8])
def test_rotated_cache_tracks_packed_inputs_and_restore(bits):
    from lucid2.modifiers.shared_subspace_steering.ternary_linear import (
        DecodedCache,
        RotatedLinear,
    )

    layer = RotatedLinear(
        torch.nn.Linear(512, 8, bias=False, device="meta"), _parts(8, 512, bits), "cpu"
    )
    x = torch.randn(8, 512, dtype=torch.bfloat16)
    expected = layer(x)
    size = 2 * 8 * 512
    cache = layer.cache = DecodedCache(x.device, size, 0)
    with torch.inference_mode():
        assert torch.equal(layer(x), expected)
    first = cache.entries[layer]
    assert torch.equal(layer(x), expected)
    assert cache.entries[layer] is first
    sources = (layer.q, layer.s) if bits else (layer.s3_storage, layer.r)
    for tensor in (*sources, layer.d):
        before = tensor.clone()
        tensor.zero_()
        changed = layer(x)
        assert torch.equal(changed, x @ layer.weight.T)
        assert not torch.equal(changed, expected)
        tensor.copy_(before)
        assert torch.equal(layer(x), expected)
    layer.to_empty(device="meta")
    assert not cache.entries


def test_rotated_cache_budget_cleanup_and_retry(monkeypatch):
    from types import SimpleNamespace as NS

    from lucid2.modifiers.shared_subspace_steering import engine
    from lucid2.modifiers.shared_subspace_steering import ternary_linear as tl
    from lucid2.search import audit

    def layer():
        return tl.RotatedLinear(
            torch.nn.Linear(512, 8, bias=False, device="meta"), _parts(8, 512), "cpu"
        )

    a, b = layer(), layer()
    x = torch.randn(8, 512, dtype=torch.bfloat16)
    size = 2 * 8 * 512
    cache = a.cache = b.cache = tl.DecodedCache(x.device, size, 0)
    session = engine.Session.__new__(engine.Session)
    session.local = NS(model=NS(_rotated_cache=cache.entries))
    expected = a(x)
    b(x)
    assert list(cache.entries) == [a]
    assert audit.caches(session)["model._rotated_cache"]["cpu_bytes"] == size
    session.release_caches()
    assert not cache.entries
    b(x)
    original = a.blocks
    attempts = []

    def fail_once(storage):
        attempts.append(1)
        if len(attempts) == 1:
            raise torch.OutOfMemoryError
        return original(storage)

    cache.limit *= 2
    monkeypatch.setattr(a, "blocks", fail_once)
    assert torch.equal(a(x), expected)
    assert len(attempts) == 2 and not cache.entries
    with torch.inference_mode():
        a.d = a.d.clone()
    assert torch.equal(a(x), expected)
    assert not cache.entries


@pytest.mark.parametrize("bits", [0, 3, 4, 8])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm required")
def test_rotated_two_vectors_match_independent_matvecs(bits):
    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering import ternary_kernel as tk

    parts = {k: v.cuda() for k, v in _parts(37, 6656, bits).items()}
    args = (*(parts.get(k) for k in "qgsrd"), bits)
    x = torch.randn(2, 1, 13312, device="cuda", dtype=torch.bfloat16)[..., ::2]
    separate = torch.cat([tk.matvec(row, *args) for row in x.split(1)])
    assert torch.equal(tk.matvec(x, *args), separate)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm required")
def test_rotated_archive_cache_dispatch(archive, monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import ternary_archive as ta

    monkeypatch.setenv("LUCID2_ROTATED_CACHE_GIB", "0")
    streaming, _ = ta.load(archive, "cuda")
    assert not hasattr(streaming, "_rotated_cache")
    if any(m.backend for m in streaming.s3_codec.modules.values()):
        expected = "rocm-triton-v3" if torch.version.hip else "cuda-triton-v3"
    else:
        expected = "rocm-torch-v2" if torch.version.hip else "cuda-torch-v2"
    assert streaming.s3_codec.ternary_decode == expected
    monkeypatch.setenv("LUCID2_ROTATED_CACHE_GIB", "0.0625")
    model, _ = ta.load(archive, "cuda")
    x = torch.randn(2, 4, 512, dtype=torch.bfloat16, device="cuda")
    with torch.inference_mode():
        expected = streaming(inputs_embeds=x, use_cache=False).logits
        actual = model(inputs_embeds=x, use_cache=False).logits
        assert torch.equal(actual, expected)
        entries = model._rotated_cache
        assert entries and sum(e[2] for e in entries.values()) <= 64 << 20
        writer = model.model.language_model.layers[0].mlp.down_proj
        before = writer(x)
        original = writer.s3_storage.clone()
        model.s3_codec.record = True
        writer.s3_project(-writer.weight)
        writer.s3_storage.copy_(writer.s3_deploy())
        assert torch.equal(writer(x), -before)
        writer.s3_storage.copy_(original)
        assert torch.equal(writer(x), before)
    model.to_empty(device="meta")
    assert not entries


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm required")
def test_rotated_large_ternary_offset():
    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering import ternary_kernel as tk

    # Keep both the requested bytes and the old wrapped addresses in bounds.
    offset = 2**31 - 512
    pad = offset // 5 + 4096
    if torch.cuda.mem_get_info()[0] < 3 * pad:
        pytest.skip("Insufficient memory for large-offset fixture")
    buf = torch.empty(2 * pad, dtype=torch.uint8, device="cuda")
    buf[:8192].zero_()
    buf[-8192:].fill_(242)
    g = torch.zeros(3, 8, dtype=torch.uint8, device="cuda")
    s = torch.full((3, 4), 128, dtype=torch.uint8, device="cuda")
    r = torch.ones(3, 1, dtype=torch.float16, device="cuda")
    d = torch.ones(512, dtype=torch.float16, device="cuda")
    actual = tk.decode(buf[pad:], g, s, r, d, offset, 0)
    expected = tk.decode(buf[-512:], g, s, r, d, offset % 5, 0)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("bits", [0, 3, 4, 8])
@pytest.mark.parametrize("view", ["negative", "strided"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm required")
def test_rotated_kernel_reads_logical_views(bits, view):
    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering import ternary_kernel as tk

    parts = _parts(17, 1024, bits)
    args = tuple(parts[k].cuda() if k in parts else None for k in "qgsrd")
    x = torch.randn(2, 1024, device="cuda", dtype=torch.bfloat16)
    if view == "negative":
        assert torch.equal(
            tk.matvec(torch._neg_view(x), *args, bits), -tk.matvec(x, *args, bits)
        )
    else:
        views = [
            torch.stack((t, torch.zeros_like(t)), -1)[..., 0] if t is not None else None
            for t in args
        ]
        assert torch.equal(tk.decode(*views, 0, bits), tk.decode(*args, 0, bits))
        assert torch.equal(tk.matvec(x, *views, bits), tk.matvec(x, *args, bits))


def test_rotated_cache_tracks_logical_negation():
    from lucid2.modifiers.shared_subspace_steering.ternary_linear import (
        DecodedCache,
        RotatedLinear,
    )

    layer = RotatedLinear(
        torch.nn.Linear(512, 8, bias=False, device="meta"), _parts(8, 512), "cpu"
    )
    x = torch.randn(8, 512, dtype=torch.bfloat16)
    layer.cache = DecodedCache(x.device, 8192, 0)
    expected = layer(x)
    layer.d = torch._neg_view(layer.d)
    assert torch.equal(layer(x), -expected)


def test_rotated_cpu_reference_keeps_fp32_rotation_under_autocast():
    from lucid2.modifiers.shared_subspace_steering.ternary_codec import rotate

    x = torch.arange(512).float().view(1, -1)
    expected = rotate(x)
    with torch.autocast("cpu"):
        actual = rotate(x)
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm required")
def test_rotated_batched_precision():
    from lucid2.modifiers.shared_subspace_steering.ternary_linear import RotatedLinear

    torch.manual_seed(17)
    layer = RotatedLinear(
        torch.nn.Linear(6656, 256, bias=False, device="meta"),
        _parts(256, 6656, 4),
        "cuda",
    )
    w = layer.weight.double()
    x = torch.randn(2, 4, 6656, device="cuda", dtype=torch.bfloat16)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        actual = layer(x)
    ref = (x.double() @ w.T).bfloat16()
    assert (actual.double() - ref).norm() / ref.double().norm() < 0.0005

    # A single tile used to bypass FP32 accumulation on the backward path.
    layer = RotatedLinear(
        torch.nn.Linear(6656, 4096, bias=False, device="meta"),
        _parts(4096, 6656),
        "cuda",
    )
    grad = torch.randn(2, 4096, device="cuda", dtype=torch.bfloat16)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        actual = layer.multiply(grad, transpose=True)
    ref = (grad.double() @ layer.weight.double()).bfloat16()
    assert (actual.double() - ref).norm() / ref.double().norm() < 0.0005


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm required")
@pytest.mark.parametrize("bits", [3, 4, 8])
def test_rotated_embedding_accelerated_and_fallback(monkeypatch, bits):
    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering.ternary_linear import RotatedEmbedding

    torch.manual_seed(73)
    base = torch.nn.Embedding(37, 6656, device="meta")
    parts = _parts(37, 6656, bits)
    parts["s"].uniform_(0, 1)
    ids = torch.tensor([[36, 1], [0, 36], [7, 19]], device="cuda").T
    monkeypatch.setenv("LUCID2_TRITON_DECODE", "1")
    fast = RotatedEmbedding(base, parts, "cuda")
    monkeypatch.setenv("LUCID2_TRITON_DECODE", "0")
    reference = RotatedEmbedding(base, parts, "cuda")
    assert fast.backend and reference.backend is None
    assert torch.equal(fast(ids), reference(ids))
    assert fast(ids[:, :0]).shape == (2, 0, 6656)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm required")
def test_rotated_decode_every_ternary_byte():
    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering import ternary_codec as tc
    from lucid2.modifiers.shared_subspace_steering import ternary_kernel as tk

    # Unit scales isolate extraction of all five digits, including tile boundaries.
    parts = _parts(5, 512)
    parts["q"] = (torch.arange(512) % 243).byte()
    parts["s"].fill_(128)
    parts["r"].fill_(1)
    args = tuple(parts[k].cuda() for k in "qgsrd")
    assert torch.equal(tk.decode(*args, 0, 0), tc.decode(*args))


@pytest.mark.parametrize("bits", [3, 4, 8])
def test_rotated_tables_follow_storage(bits):
    from lucid2.modifiers.shared_subspace_steering.ternary_linear import (
        RotatedEmbedding,
        RotatedLinear,
    )

    parts = _parts(7, 1024, bits)
    base = torch.nn.Embedding(7, 1024, device="meta")
    embedding = RotatedEmbedding(base, parts, "cpu")
    assert embedding(torch.empty(2, 0, dtype=torch.long)).shape == (2, 0, 1024)
    linear = RotatedLinear(torch.nn.Linear(1024, 7, bias=False, device="meta"), parts, "cpu")
    assert embedding.bits == linear.bits == bits
    assert torch.equal(embedding(torch.arange(7)), linear.weight)
    parts["q"] = parts["q"][:, :-1].contiguous()
    with pytest.raises(ValueError):
        RotatedEmbedding(base, parts, "cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm required")
def test_rotated_kernel_rejects_unsupported_bits():
    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering import ternary_kernel as tk

    # A full byte per weight keeps the previous unintended INT8 read in bounds.
    parts = _parts(5, 512, 8)
    args = tuple(parts[k].cuda() if k in parts else None for k in "qgsrd")
    with pytest.raises(ValueError):
        tk.decode(*args, 0, 2)
    with pytest.raises(ValueError):
        tk.matvec(torch.ones(1, 512, device="cuda", dtype=torch.bfloat16), *args, 2)


@pytest.mark.parametrize("role,bits", [("embedding", 4), ("head", 3), ("embedding", 8)])
def test_rotated_archive_table_roles(archive, role, bits):
    from safetensors.torch import load_file
    from lucid2.infra import ternary
    from lucid2.modifiers.shared_subspace_steering import ternary_archive

    path = archive / f"{role}.st"
    values = load_file(path)
    name = next(k for k in values if k.endswith(".weight.q"))
    values[name] = _parts(32, 512, bits)["q"]
    save_file(values, path)
    ternary.write_checksums(archive)
    if bits == 8:
        model, _ = ternary_archive.load(archive, device="cpu")
        assert model.get_input_embeddings().bits == 8
    else:
        with pytest.raises(ValueError, match="Unsupported archive"):
            ternary_archive.load(archive, device="cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm required")
def test_rotated_kernel_rejects_incomplete_tiles():
    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering import ternary_kernel as tk

    parts = _parts(1, 1024, 3)
    args = tuple(parts[k].cuda() if k in parts else None for k in "qgsr")
    with pytest.raises(ValueError):
        tk.decode(*args, parts["d"][:576].cuda(), 0, 3)
    with pytest.raises(ValueError):
        tk.matvec(torch.ones(1, 1025, device="cuda"), *args, parts["d"].cuda(), 3)


@pytest.mark.parametrize("fit", ["sparrow", "regression"])
def test_rotated_sparrow_deployment(archive, monkeypatch, tmp_path, fit):
    from types import SimpleNamespace as NS
    from lucid2.modifiers.shared_subspace_steering import engine, ternary_archive
    from lucid2.search.runner import Settings
    from lucid2.search.schedule import locations

    torch.manual_seed(232)
    model, _ = ternary_archive.load(archive, "cpu")
    layers = model.model.language_model.layers
    features = torch.randn(6, 3, 512, dtype=torch.bfloat16)
    def batch(rows):
        ids = torch.tensor([int(r.user) for r in rows])[:, None].expand(-1, 3)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def run(rows):
        x = features[batch(rows)["input_ids"][:, 0]]
        return model(inputs_embeds=x, use_cache=False).logits

    local = NS(model=model, get_layers=lambda: layers, batch=batch, get_logits=run,
               tokenizer=NS(), settings=Settings(sparrow=True, reasoning_calibration=False), batch_size=3)
    monkeypatch.setattr(engine.scan, "measure", lambda *a: {})
    s = engine.Session(local, ["0", "1", "2"], ["3", "4", "5"])
    if fit == "regression":
        local.tokenizer = NS(eos_token_id=7, pad_token_id=0)
        local.draw = lambda rows, *a, **kw: torch.tensor([[1, 2, 3]] * len(rows))
    p = next(p for p in locations(s) if p["fit"] == fit)
    if fit == "regression":
        p = dict(p, continuation_protection=1.0)
    assert p["storage_policy"] == "exact"
    writer = s.writers[p["writers"][0][0]][0]
    stock = writer.s3_storage.clone()
    digest = s.apply(p)
    assert digest
    expected = writer.s3_storage.clone()
    assert not torch.equal(expected, stock)
    s.save(tmp_path / fit)
    s.restore()
    assert torch.equal(writer.s3_storage, stock)
    assert s.apply(p) == digest
    s.restore()
    restored, _ = ternary_archive.load(tmp_path / fit, "cpu")
    loaded = restored.model.language_model.layers[p["writers"][0][0]]
    assert torch.equal(loaded.self_attn.o_proj.s3_storage, expected)


def test_rotated_archive_ignores_label(archive):
    from lucid2.infra import ternary
    from lucid2.modifiers.shared_subspace_steering import ternary_archive
    from safetensors.torch import load_file

    manifest = archive / "pack.json"
    meta = json.loads(manifest.read_text())
    meta["format"] = "unrelated-label"
    manifest.write_text(json.dumps(meta))
    ternary.write_checksums(archive)
    assert ternary.supports(archive)
    model, _ = ternary_archive.load(archive, "cpu")
    assert model.s3_codec.ternary_format == meta["format"]
    assert len(model.s3_codec.modules) == 12
    for shard in archive.glob("layer-*.st"):
        parts = load_file(shard)
        save_file({k: v for k, v in parts.items() if not k.endswith(".g")}, shard)
    assert not ternary.supports(archive)
    with pytest.raises(ValueError, match="rotated"):
        ternary_archive.load(archive, "cpu")


@pytest.mark.parametrize("width", [512, 3584, 6656, 19968, 512 * 1024])
def test_rotated_batch_tiles_align_within_workspace(width):
    from lucid2.modifiers.shared_subspace_steering import ternary_linear as tl

    step = tl._tile_rows(width, True)
    assert 0 < step * width <= 32 << 20
    if step >= 128:
        assert step % 128 == 0
        assert (step + 128) * width > 32 << 20
    assert tl._tile_rows(width, False) == (2 << 20) // width


def test_rotated_optional_backend_dispatch(monkeypatch):
    import sys
    from types import SimpleNamespace

    from lucid2.modifiers import shared_subspace_steering as s3
    from lucid2.modifiers.shared_subspace_steering import ternary_linear as tl

    backend = object()
    triton = SimpleNamespace(has_triton=lambda: True)
    monkeypatch.setitem(sys.modules, "torch.utils._triton", triton)
    monkeypatch.setattr(s3, "ternary_kernel", backend, raising=False)
    monkeypatch.setenv("LUCID2_TRITON_DECODE", "1")
    tl._accelerator.cache_clear()
    try:
        assert tl._backend("cpu") is None
        assert tl._backend("cuda") is backend
        monkeypatch.setenv("LUCID2_TRITON_DECODE", "0")
        assert tl._backend("cuda") is None
        monkeypatch.setenv("LUCID2_TRITON_DECODE", "1")
        triton.has_triton = lambda: False
        tl._accelerator.cache_clear()
        assert tl._backend("cuda") is None
    finally:
        tl._accelerator.cache_clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm required")
@pytest.mark.parametrize("bits", [0, 4, 8])
def test_rotated_dynamic_batches_and_tail(bits, monkeypatch):
    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering import ternary_linear as tl

    monkeypatch.setenv("LUCID2_TRITON_DECODE", "1")
    monkeypatch.setattr(tl, "_tile_rows", lambda width, accelerated: 128)
    layer = tl.RotatedLinear(
        torch.nn.Linear(512, 263, bias=False, device="meta"), _parts(263, 512, bits), "cuda"
    )
    blocks = list(layer.blocks(getattr(layer, "s3_storage", None)))
    stores = []
    store = layer.backend.store_product

    def record(part, bias, output, start):
        stores.append((start, part.size(-1)))
        store(part, bias, output, start)

    monkeypatch.setattr(layer.backend, "store_product", record)
    for rows in (0, 3, 7, 32, 33, 160, 177):
        stores.clear()
        x = torch.randn(rows, 1, 1024, device="cuda", dtype=torch.bfloat16)[..., ::2]
        expected = torch.cat([tl._fp32_product(x, w.T).bfloat16() for _, w in blocks], -1)
        assert torch.equal(layer(x), expected)
        assert stores == [(0, 128), (128, 128), (256, 7)]
    part = torch.randn(3, 7, device="cuda")
    bias = torch.randn(14, device="cuda")[::2]
    out = torch.zeros(3, 10, dtype=torch.bfloat16, device="cuda")
    layer.backend.store_product(part, bias, out, 1)
    assert torch.equal(out[:, 1:8], (part + bias).bfloat16())
    assert not out[:, [0, 8, 9]].count_nonzero()
    with pytest.raises(ValueError, match="destination"):
        layer.backend.store_product(part, bias, out, 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm required")
def test_rotated_aligned_cache_and_backward(monkeypatch):
    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering import ternary_linear as tl

    monkeypatch.setenv("LUCID2_TRITON_DECODE", "1")
    width = 6656
    step = tl._tile_rows(width, True)
    n = step + 7
    layer = tl.RotatedLinear(
        torch.nn.Linear(width, n, bias=False, device="meta"), _parts(n, width), "cuda"
    )
    layer.bias = torch.nn.Parameter(
        torch.randn(n, device="cuda", dtype=torch.bfloat16), requires_grad=False
    )
    x = torch.randn(3, 5, width, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        expected = layer(x)
        layer.cache = tl.DecodedCache(x.device, 2 * width * n, 0)
        assert torch.equal(layer(x), expected)
        tiles = layer.cache.entries[layer][1]
        assert [w.size(0) for _, w in tiles] == [step, 7]
        reference = torch.cat(
            [(tl._fp32_product(x, w.T) + layer.bias[rows]).bfloat16() for rows, w in tiles],
            dim=-1,
        )
        assert torch.equal(expected, reference)

    x.requires_grad_()
    grad = torch.randn_like(expected)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = layer(x)
        assert torch.equal(out, expected)
        out.backward(grad)
    dx = sum(tl._fp32_product(grad[..., rows], w) for rows, w in tiles)
    assert torch.equal(x.grad, dx.bfloat16())
    assert layer.cache.entries[layer][1] is tiles
