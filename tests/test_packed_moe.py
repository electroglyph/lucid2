# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
from contextlib import nullcontext
from types import SimpleNamespace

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


@pytest.mark.parametrize(
    "hip, major, bf16, expected",
    [
        (True, 0, True, True),
        (True, 0, False, False),
        (False, 8, True, True),
        (False, 7, True, False),
    ],
)
def test_packed_dispatch_without_gpu(monkeypatch, hip, major, bf16, expected):
    from lucid2.modifiers.shared_subspace_steering.packed_moe import can_fuse

    monkeypatch.delenv("LUCID2_TRITON_EXPERTS", raising=False)
    monkeypatch.setattr(torch.version, "hip", "mock" if hip else None)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (major, 0))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: bf16)
    sign = SimpleNamespace(
        is_cuda=True,
        device=torch.device("cpu"),
        shape=(256,),
        is_contiguous=lambda: True,
    )

    def packed(rows):
        return SimpleNamespace(
            shape=(2, rows, 256),
            sign=sign,
            rotation=torch.eye(128),
            steps=torch.ones(4, 5),
            decode=lambda: None,
            parts=[
                (
                    2,
                    torch.zeros(1, dtype=torch.uint8),
                    torch.ones(1),
                    torch.zeros(1, dtype=torch.uint8),
                )
            ],
        )

    experts = SimpleNamespace(
        gate_up_proj=packed(512), down_proj=packed(256), num_experts=2
    )
    assert can_fuse(experts) is expected
    experts.down_proj.decode = None
    assert not can_fuse(experts)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU required")
@pytest.mark.parametrize(
    "width, inner, index_dtype",
    [(256, 256, torch.int64), (512, 1024, torch.int32), (2048, 512, torch.int64)],
)
def test_routed_packed_experts(monkeypatch, width, inner, index_dtype):
    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering.packed_decode import decode
    from lucid2.modifiers.shared_subspace_steering.packed_moe import (
        ExpertWeights,
        can_fuse,
        fused_forward,
        single_token_forward,
    )

    if not torch.cuda.is_bf16_supported() or (
        not torch.version.hip and torch.cuda.get_device_capability()[0] < 8
    ):
        pytest.skip("Requires BF16 support")
    monkeypatch.delenv("LUCID2_TRITON_EXPERTS", raising=False)
    gen = torch.Generator(device="cuda").manual_seed(42)

    def rand(n):
        return torch.rand(n, device="cuda", generator=gen)

    def packed(rows, k):
        w = object.__new__(ExpertWeights)
        w.shape = (7, rows, k)
        w.sign = rand(k).round() * 2 - 1
        w.rotation = torch.ones(1, 1)
        while w.rotation.size(0) < 128:
            w.rotation = torch.kron(w.rotation, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
        w.rotation = w.rotation.cuda() / 128**0.5
        w.decode = decode
        w.levels = torch.tensor([-0.5, -0.1, 0.3, 0.8], device="cuda")
        used = torch.arange(5, device="cuda").float().clamp_min_(1).sqrt()
        w.steps = (1 + w.levels[:, None] / used).clamp_(0.125, 2)
        w.parts = []
        for end, count in [(4, 4), (7, 3)]:
            size = count * rows * k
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
        gate_up_proj=packed(2 * inner, width),
        down_proj=packed(width, inner),
        num_experts=7,
        act_fn=torch.nn.SiLU(),
        forward=lambda *_: None,
    )
    assert can_fuse(m)
    fast = fused_forward(m)
    eager = single_token_forward(m)
    ids = torch.tensor([[6, 1, 7, 7], [1, 1, 4, 7]], device="cuda", dtype=index_dtype).T
    x = rand((4, width * 2)).bfloat16()[:, ::2]
    weights = rand((4, 4)).bfloat16()[:, ::2]
    with torch.enable_grad():
        assert fast(x, ids, weights) is None
    # Use the independent PyTorch unpacker and dense rotation for the reference.
    with torch.inference_mode(), monkeypatch.context() as patch:
        patch.setattr(m.gate_up_proj, "decode", None)
        patch.setattr(m.down_proj, "decode", None)
        ref = torch.cat(
            [
                eager(a[None], b[None], c[None])
                for a, b, c in zip(x, ids, weights, strict=True)
            ]
        )
    with torch.inference_mode():
        for n in (1, 4):
            y = fast(x[:n], ids[:n], weights[:n])
            assert (ref[:n].float() - y.float()).norm() < 0.015 * ref[:n].float().norm()
        assert not y[-1].any()
        assert fast(x.float(), ids, weights) is None
    monkeypatch.setenv("LUCID2_TRITON_EXPERTS", "0")
    assert not can_fuse(m)


@pytest.mark.parametrize("crossover", [False, True, "attenuate"])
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
    (tmp_path / "README.md").write_text("original")
    (tmp_path / "SHA256SUMS").write_text(
        "".join(f"unused  {n}\n" for n in [*files, "pack.json", "README.md"])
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
        if crossover == "attenuate":
            donor = dict(p, strength=.65)
            donor.pop("composition")
            donor_digest = s.apply(donor)
            s.restore()
            p["composition"] = dict(anchor_digest=digest, donor=donor, donor_digest=donor_digest,
                                    anchor_gain=.75, gain=.5)
        deployed = s.apply(p)
        assert deployed
        scored = model.weight.clone()
        s.restore()
        assert torch.equal(model.weight, pack.shared("weight"))
        assert s.apply(p) == deployed
    else:
        scored = pack.project("weight", torch.linspace(-1.0, 2.0, 256).view(2, 128))
        with torch.no_grad():
            model.weight.copy_(scored)
    out = tmp_path / "out"
    pack.save(model, out)
    from lucid2.search.runner import packed_identity

    (out / "README.md").write_text("new model card")
    assert packed_identity(out)
    assert (out / files[1]).read_bytes() == (tmp_path / files[1]).read_bytes()
    assert torch.equal(PackedMoE(out, "cpu").shared("weight"), scored)


@pytest.mark.parametrize("damage", [None, "sign", "levels", "alignment", "trits", "ratio", "scale"])
def test_packed_expert_layout_checked_before_decode(damage):
    from lucid2.modifiers.shared_subspace_steering.packed_moe import ExpertWeights

    width = 128
    rows = 1 if damage == "alignment" else 2
    count = 2 * rows * width
    tensors = {
        "bank.shape": torch.tensor([rows * 2, width]),
        "bank.trits": torch.zeros((count + 4) // 5, dtype=torch.uint8),
        "bank.ratio": torch.zeros(count // 16, dtype=torch.uint8),
        "bank.scale": torch.ones(count // 256),
    }
    if damage in ("trits", "ratio", "scale"):
        key = "bank." + damage
        tensors[key] = tensors[key].short()
    shard = SimpleNamespace(get_tensor=tensors.__getitem__)
    archive = SimpleNamespace(
        meta={"expert_shapes": {"bank": [2, rows, width]}},
        signs={width: torch.ones(1 if damage == "sign" else width)},
        rotation=torch.eye(4),
        levels=torch.zeros((2, 2) if damage == "levels" else (4,)),
        where={"bank.trits": [shard], "bank.ratio": [shard]},
        device="cpu",
    )
    if damage:
        with pytest.raises(ValueError, match="expert"):
            ExpertWeights(archive, "bank")
    else:
        bank = ExpertWeights(archive, "bank")
        for index in (0, 1):
            assert torch.equal(bank[index], -torch.ones(rows, width))
