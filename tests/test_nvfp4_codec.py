# SPDX-License-Identifier: Apache-2.0
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from lucid2.modifiers.shared_subspace_steering import nvfp4_codec as fp4


def test_fp4_layout_and_round_trip():
    grid = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ]
    )
    codes = torch.tensor(
        [[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]], dtype=torch.uint8
    )
    assert torch.equal(fp4.unpack(codes)[0], grid)
    assert torch.equal(fp4.pack(grid[None]), codes)
    with pytest.raises(ValueError):
        fp4.units(codes, torch.ones(1, 2), torch.ones(1), True)


@pytest.mark.parametrize("style", ["compressed", "modelopt"])
@pytest.mark.parametrize("sharded", [False, True])
def test_mixed_roundtrip(tmp_path, style, sharded):
    import json

    from safetensors.torch import save_file

    from lucid2.infra.weight_format import fingerprint

    src = tmp_path / "renamed"
    src.mkdir()
    out = tmp_path / "merged"
    packed = "proj.weight_packed" if style == "compressed" else "proj.weight"
    global_key = (
        "proj.weight_global_scale" if style == "compressed" else "proj.weight_scale_2"
    )
    fp8 = torch.float8_e4m3fn
    state = {
        packed: torch.full((2, 8), 0x22, dtype=torch.uint8),
        "proj.weight_scale": torch.tensor([[2.0], [0.0]]).to(fp8),
        global_key: torch.tensor([4.0]),
        "other.weight": torch.ones(1, 16).to(fp8),
        "other.weight_scale": torch.tensor([[0.5]]),
        "dense.weight": torch.ones(2, 2, dtype=torch.float16),
    }
    if sharded:
        mapping = {k: f"shards/part-{i % 2}.safetensors" for i, k in enumerate(state)}
        (src / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": mapping})
        )
        (src / "shards").mkdir()
        for f in set(mapping.values()):
            save_file({k: v for k, v in state.items() if mapping[k] == f}, src / f)
    else:
        save_file(state, src / "model.safetensors")
    (src / "config.json").write_text("{}")
    assert fp4.supported({}, src)
    codec = fp4.Codec(src)
    weights = codec.state({})
    expected = 0.5 if style == "compressed" else 8.0
    assert weights["proj.weight"][0].eq(expected).all()
    assert weights["proj.weight"][1].eq(0).all()
    assert weights["other.weight"].eq(0.5).all()
    codec.record = True
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(16, 2, bias=False, dtype=torch.bfloat16)
    original = weights["proj.weight"]
    updated = codec.project("proj", original * 2)
    assert torch.equal(updated, original * 2)
    assert codec.edited[packed][1].eq(0x22).all()
    with torch.no_grad():
        model.proj.weight.copy_(updated)
    codec.export(out, model, {model.proj.weight: original})
    assert fingerprint(out) == fingerprint(src)
    saved = fp4.Codec(out)
    assert torch.equal(saved.state({})["proj.weight"], updated)
    for k, value in state.items():
        assert torch.equal(codec.get(k).view(torch.uint8), value.view(torch.uint8))
        if k != packed:
            assert torch.equal(saved.get(k).view(torch.uint8), value.view(torch.uint8))
    assert torch.equal(
        codec.project("other", torch.full((1, 16), 1.1)),
        torch.full((1, 16), 1.125, dtype=torch.bfloat16),
    )
    codec.edited.clear()
    with pytest.raises(ValueError, match="Incomplete"):
        codec.export(tmp_path / "bad", model, {model.proj.weight: original})


def test_embedding_and_rounding():
    raw = torch.tensor([[0, 127, 128, 129, 255, 0, 0, 0]], dtype=torch.uint8)
    dense = fp4.unpack_integer(
        raw.view(torch.int32), torch.tensor([[0.5]]), torch.tensor([1, 5])
    )
    assert dense.tolist() == [[-64.0, -0.5, 0.0, 0.5, 63.5]]
    x = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 10.0])
    assert fp4.unpack(fp4.pack(x)).tolist() == [0, 1, 1, 2, 2, 4, 4, 6]


def test_native_matmul_contract_and_restoration(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import nvfp4_linear as linear

    def unblocked(z):
        return z.view(1, 2, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(128, 8).float()

    def mm(a, b, sa, sb):
        x = fp4.unpack(a) * unblocked(sa)[: len(a)].repeat_interleave(16, 1)
        w = fp4.unpack(b) * unblocked(sb)[: len(b)].repeat_interleave(16, 1)
        return (x @ w.T).bfloat16()

    monkeypatch.setattr(linear, "matmul", mm)
    codes = torch.full((16, 64), 0x22, dtype=torch.uint8)
    scales = torch.ones(16, 8).to(torch.float8_e4m3fn)
    layer = torch.nn.Linear(128, 16, bias=False, dtype=torch.bfloat16)
    edits = {}
    m = linear.PackedLinear(
        layer,
        "w",
        edits,
        codes,
        scales,
        torch.tensor(0.5),
        torch.tensor(0.25),
        False,
        True,
    )
    x = torch.full((1, 3, 128), 1.5, dtype=torch.bfloat16)
    out = m(x)
    assert out.shape == (1, 3, 16) and out.eq(96).all()
    edits["w"] = torch.zeros_like(codes)
    assert m(x).eq(0).all()
    edits.clear()
    assert torch.equal(m(x), out)
    m.native = False
    assert torch.equal(m(x), out)
    assert not linear.kernel_available(torch.device("cpu"))


def test_stacked_expert_scales(tmp_path):
    from safetensors.torch import save_file

    codes = torch.full((3, 2, 8), 0x22, dtype=torch.uint8)
    scales = torch.full((3, 2, 1), 2.0).to(torch.float8_e4m3fn)
    factors = torch.tensor([1.0, 2.0, 4.0])
    save_file(
        {
            "experts.weight": codes,
            "experts.weight_scale": scales.view(torch.uint8),
            "experts.weight_scale_2": factors,
        },
        tmp_path / "model.safetensors",
    )
    codec = fp4.Codec(tmp_path)
    w = codec.state({})["experts.weight"]
    assert w.shape == (3, 2, 16)
    assert w[:, 0, 0].tolist() == [2.0, 4.0, 8.0]
    assert fp4.units(codes, scales, factors, True)[:, 0, 0].tolist() == [2.0, 1.0, 0.5]
    with pytest.raises(ValueError, match="frozen"):
        codec.project("experts", w)
    with pytest.raises(ValueError, match="global scale"):
        fp4.units(codes, scales, factors[:2], True)


@pytest.mark.parametrize("kind", ["compressed", "modelopt"])
def test_projection_preserves_untouched_negative_zero_codes(tmp_path, kind):
    from functools import partial
    from safetensors.torch import save_file

    packed = "proj.weight_packed" if kind == "compressed" else "proj.weight"
    outer = (
        "proj.weight_global_scale" if kind == "compressed" else "proj.weight_scale_2"
    )
    save_file(
        {
            packed: torch.full((2, 8), 0x88, dtype=torch.uint8),
            "proj.weight_scale": torch.ones(2, 1).to(torch.float8_e4m3fn),
            outer: torch.ones(1),
        },
        tmp_path / "model.safetensors",
    )
    codec = fp4.Codec(tmp_path)
    module = torch.nn.Linear(16, 2, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        module.weight.copy_(codec.state({})["proj.weight"])
    module.s3_project = partial(codec.project, "proj")
    codec.record = True
    delta = torch.zeros_like(module.weight)
    delta[0, 0] = 1.0
    target = module.weight.float() + delta
    codec.project_refinement(module, target, policy="anchor")
    assert codec.edited[packed][0, 0] == 2  # Earlier composition recipe.
    codec.edited.clear()
    codec.project_refinement(module, target, policy="exact")
    expected = codec.get(packed).clone()
    expected[0, 0] = 0x82
    assert torch.equal(codec.edited[packed], expected)
