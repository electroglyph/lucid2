# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from lucid2.modifiers.shared_subspace_steering.packed_moe import requantize, trits


def test_ternary_subranges():
    data = torch.arange(243, dtype=torch.uint8)
    expected = torch.tensor(
        [byte // 3**i % 3 - 1 for byte in range(243) for i in range(5)]
    )
    for start in range(5):
        assert torch.equal(trits(data, start, 1204), expected[start : start + 1204])


def test_requantize_only_modified_groups():
    codes = torch.arange(16, dtype=torch.uint8)
    scales = torch.tensor([0.1, 0.2], dtype=torch.float16)
    weight = ((codes.float().view(2, 8) - 127) * scales.float()[:, None]).bfloat16()
    weight[1].zero_()
    weight[1, 1] = 1
    q, s = requantize(weight, codes, scales)
    assert torch.equal(q[:8], codes[:8])
    assert s[0] == scales[0]
    assert torch.equal(((q[8:].float() - 127) * s[1]).bfloat16(), weight[1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_expert_decode():
    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering.packed_decode import decode
    from lucid2.modifiers.shared_subspace_steering.packed_moe import ExpertWeights

    weights = ExpertWeights.__new__(ExpertWeights)
    weights.sign = torch.arange(512, device="cuda").float() % 2 * 2 - 1
    weights.levels = torch.tensor([-0.5, -0.1, 0.3, 0.8], device="cuda")
    used = torch.arange(5, device="cuda").float().clamp_min_(1).sqrt()
    steps = (1 + weights.levels[:, None] / used).clamp_(0.125, 2)
    data = (torch.arange(1024, device="cuda") % 243).byte()
    scales = torch.linspace(0.01, 0.1, 20, device="cuda").half()
    ratio = torch.arange(320, device="cuda").byte()
    for start in range(0, 5120, 1024):
        expected = weights._unpack(data, scales, ratio, start, 1024, 512)
        actual = decode(data, scales, ratio, steps, weights.sign, start, 1024)
        assert torch.equal(actual, expected.flatten())


def test_projected_groups_export_without_second_rounding(tmp_path):
    from safetensors import safe_open
    from safetensors.torch import save_file

    from lucid2.modifiers.shared_subspace_steering.packed_moe import (
        PackedMoE,
        unpack_groups,
    )

    path = tmp_path / "shared.safetensors"
    save_file(
        {
            "w.q": torch.full((256,), 127, dtype=torch.uint8),
            "w.s": torch.ones(2, dtype=torch.float16),
        },
        path,
    )
    pack = PackedMoE.__new__(PackedMoE)
    f = safe_open(path, framework="pt")
    pack.where = {"w.q": [f], "w.s": [f]}
    pack.projected = {}
    target = torch.linspace(-0.3, 0.6, 256).reshape(2, 128)
    scored = pack.project("w", target)
    assert pack.export_groups("w", scored) is pack.projected["w"]
    assert torch.equal(unpack_groups(*pack.export_groups("w", scored)), scored)
    other = pack.export_groups("w", -scored)
    assert unpack_groups(*other)[0, 0] > 0


def test_retained_archive_releases_expert_storage_on_exit():
    from contextlib import ExitStack

    from lucid2.modifiers.shared_subspace_steering.packed_moe import (
        ExpertWeights,
        release_archive,
    )

    model = torch.nn.Module()
    model.down_proj = object.__new__(ExpertWeights)
    model.down_proj.parts = [(1, torch.ones(3))]
    model.gate_up_proj = torch.nn.Linear(3, 3)
    with pytest.raises(RuntimeError), ExitStack() as stack:
        stack.callback(release_archive, model)
        raise RuntimeError("interrupted search")
    assert not model.down_proj.parts
    assert model.gate_up_proj.weight.numel() == 9


def test_closed_archive_drops_shared_parameters_and_buffers():
    from lucid2.modifiers.shared_subspace_steering.packed_moe import release_archive

    model = torch.nn.Linear(5, 3)
    model.register_buffer("rotation", torch.eye(5))
    release_archive(model)
    assert model.weight.is_meta and model.rotation.is_meta


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_routed_packed_experts(monkeypatch):
    from types import SimpleNamespace

    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering.packed_decode import decode
    from lucid2.modifiers.shared_subspace_steering.packed_moe import (
        ExpertWeights,
        can_fuse,
        fused_forward,
        single_token_forward,
    )

    if torch.cuda.get_device_capability()[0] < 8 or torch.version.hip:
        pytest.skip("Requires native CUDA BF16")
    monkeypatch.delenv("LUCID2_TRITON_EXPERTS", raising=False)
    gen = torch.Generator(device="cuda").manual_seed(42)

    def rand(n):
        return torch.rand(n, device="cuda", generator=gen)

    def packed(rows):
        w = object.__new__(ExpertWeights)
        w.shape = (7, rows, 256)
        w.sign = rand(256).round() * 2 - 1
        w.rotation = torch.ones(1, 1)
        while w.rotation.size(0) < 128:
            w.rotation = torch.kron(w.rotation, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
        w.rotation = w.rotation.cuda() / 128**0.5
        w.decode = decode
        w.steps = rand(20).view(4, 5) + 0.5
        w.parts = []
        for end, count in [(4, 4), (7, 3)]:
            size = count * rows * 256
            w.parts.append(
                (
                    end,
                    (rand((size + 4) // 5) * 243).byte(),
                    (rand(size // 256) * 0.1).half(),
                    (rand(size // 16) * 256).byte(),
                )
            )
        return w

    m = SimpleNamespace(
        gate_up_proj=packed(512),
        down_proj=packed(256),
        num_experts=7,
        act_fn=torch.nn.SiLU(),
        forward=lambda *_: None,
    )
    assert can_fuse(m)
    fast = fused_forward(m)
    eager = single_token_forward(m)
    ids = torch.tensor([[6, 1], [1, 1], [7, 4], [7, 7]], device="cuda")
    x = rand((4, 256)).bfloat16()
    weights = rand((4, 2)).bfloat16()
    with torch.enable_grad():
        assert fast(x, ids, weights) is None
    with torch.inference_mode():
        ref = torch.cat(
            [
                eager(a[None], b[None], c[None])
                for a, b, c in zip(x, ids, weights, strict=True)
            ]
        )
        for n in (1, 4):
            y = fast(x[:n], ids[:n], weights[:n])
            assert (ref[:n].float() - y.float()).norm() < 0.015 * ref[:n].float().norm()
        assert not y[-1].any()
        assert fast(x.float(), ids, weights) is None
    monkeypatch.setenv("LUCID2_TRITON_EXPERTS", "0")
    assert not can_fuse(m)


@pytest.mark.parametrize("crossover", [False, True])
def test_packed_archive_reload_reproduces_projection(tmp_path, crossover):
    import json
    from safetensors.torch import save_file
    from lucid2.modifiers.shared_subspace_steering.packed_moe import PackedMoE

    files = ["shared.safetensors", "experts.safetensors"]
    meta = dict(
        format="pack-of-pups",
        version=2,
        files=files,
        signs={},
        levels=[0.0],
        shapes={"weight": [2, 128]},
        weight_map={"weight": files[0]},
        experts=dict(scale_group=256, step_group=4, steps="2-bit", rotation_block=4),
    )
    (tmp_path / "pack.json").write_text(json.dumps(meta))
    save_file(
        {
            "weight.q": torch.full(
                (256,), 128 if crossover else 127, dtype=torch.uint8
            ),
            "weight.s": torch.ones(2, dtype=torch.float16),
        },
        tmp_path / files[0],
    )
    save_file({"bank": torch.arange(128, dtype=torch.uint8)}, tmp_path / files[1])
    (tmp_path / "SHA256SUMS").write_text(
        "".join(f"unused  {n}\n" for n in [*files, "pack.json"])
    )
    pack = PackedMoE(tmp_path, "cpu")
    model = torch.nn.Linear(128, 2, bias=False, dtype=torch.bfloat16)
    if crossover:
        from functools import partial
        from types import SimpleNamespace as NS
        from lucid2.modifiers.shared_subspace_steering import principal
        from lucid2.modifiers.shared_subspace_steering.engine import Session
        from lucid2.search.schedule import principal_locations

        model.requires_grad_(False)
        model.weight.copy_(pack.shared("weight"))
        model.s3_project = partial(pack.project, "weight")
        model.s3_combined = True
        s = Session.__new__(Session)
        s.local = NS(model=model)
        s.writers = {0: [model]}
        s.original, s.visits, s.injection, s.codec = {}, {}, {}, None
        s.oblique_sites = {(0, 0): 1.0}
        rng = torch.Generator().manual_seed(3)
        s.x = {(0, 0): torch.randn(16, 128, generator=rng)}
        s.g = {0: torch.zeros(8, 2)}
        s.b = {0: torch.ones(8, 2)}
        s.windows = [(0, [0])]
        s.principal_sites = principal.sites(s)
        s.stock_sites = principal.stock_sites(s)
        assert s.stock_sites == {(0, 0)}
        p = next(principal_locations(s))
        digest = s.apply(p)
        s.restore()
        p["composition"] = dict(
            anchor_digest=digest,
            gain=0.5,
            transfers=[dict(move=[0, 0, "output", 0, 1, 0.65])],
        )
        assert s.apply(p)
        scored = model.weight.clone()
    else:
        scored = pack.project("weight", torch.linspace(-1.0, 2.0, 256).view(2, 128))
        with torch.no_grad():
            model.weight.copy_(scored)
    out = tmp_path / "out"
    pack.save(model, out)
    assert (out / files[1]).read_bytes() == (tmp_path / files[1]).read_bytes()
    assert torch.equal(PackedMoE(out, "cpu").shared("weight"), scored)
