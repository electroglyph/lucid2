# SPDX-License-Identifier: Apache-2.0
import pytest

torch = pytest.importorskip("torch")
from lucid2.modifiers.shared_subspace_steering.expert_banks import Bank


@pytest.mark.parametrize("fp4", [True, False])
@pytest.mark.parametrize("interleaved", [True, False])
def test_bank(fp4, interleaved):
    torch.manual_seed(3)
    shape = (3, 128, 64)
    if fp4:
        bank = Bank(
            torch.randint(256, (3, 128, 32), dtype=torch.uint8),
            torch.ones(3, 128, 4).to(torch.float8_e4m3fn),
            torch.arange(1, 4),
            torch.tensor(8),
            interleaved=interleaved,
        )
    else:
        bank = Bank(
            torch.randn(shape).to(torch.float8_e4m3fn),
            torch.randint(125, 129, (3, 128, 2), dtype=torch.uint8),
            interleaved=interleaved,
        )
    assert bank[1].shape == (128, 64)
    if not torch.cuda.is_available():
        pytest.skip("GPU projection")
    from lucid2.modifiers.shared_subspace_steering.expert_banks import _Projection
    from lucid2.modifiers.shared_subspace_steering.mxfp4 import routing

    ids = torch.randint(3, (58,), device="cuda")
    x = torch.randn(58, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    bank.cuda()
    y = _Projection.apply(x, bank, routing(ids, 3))
    ref = torch.stack([x[i] @ bank[e].T for i, e in enumerate(ids.tolist())])
    torch.testing.assert_close(y, ref)
    grad = torch.randn_like(y)
    torch.testing.assert_close(
        torch.autograd.grad(y, x, grad)[0], torch.autograd.grad(ref, x, grad)[0]
    )


def test_exact_nibble_order_scales_and_invalid_layout():
    codes = torch.full((1, 2, 8), 0xA7, dtype=torch.uint8)
    scales = torch.full((1, 2, 1), 2.0).to(torch.float8_e4m3fn)
    bank = Bank(codes, scales, torch.tensor([1.0]), torch.tensor(4.0))
    assert bank[0][0].tolist() == [3.0, -0.5] * 8
    with pytest.raises(ValueError, match="scales"):
        Bank(codes, scales, torch.tensor([1.0]), torch.tensor(0.0))
    fp8 = torch.ones(1, 2, 32).to(torch.float8_e4m3fn)
    bank = Bank(fp8, torch.tensor([[[126], [129]]], dtype=torch.uint8))
    assert bank[0][:, 0].tolist() == [0.5, 4.0]
    with pytest.raises(ValueError, match="MXFP8"):
        Bank(fp8, scales)


@pytest.mark.parametrize("fp4", [True, False])
def test_packed_routing_matches_native_transformers(fp4):
    native = pytest.importorskip(
        "transformers.models.inkling2_loop.modeling_inkling2_loop"
    )
    from transformers.core_model_loading import (
        Inkling2LoopDequantizeExperts,
        Interleave,
    )

    from lucid2.modifiers.shared_subspace_steering.expert_banks import FrozenExperts

    torch.manual_seed(31)
    config = native.Inkling2LoopTextConfig(
        n_routed_experts=3, hidden_size=128, moe_intermediate_size=64
    )
    config._experts_implementation = "eager"
    dense = native.Inkling2LoopExperts(config).bfloat16()
    banks = []
    for param, paired in [(dense.gate_up_proj, True), (dense.down_proj, False)]:
        e, n, k = param.shape
        if fp4:
            parts = [
                torch.randint(256, (e, n, k // 2), dtype=torch.uint8),
                torch.rand(e, n, k // 16).to(torch.float8_e4m3fn),
                torch.arange(1, e + 1),
                torch.tensor(64),
            ]
        else:
            parts = [
                torch.randn(e, n, k).to(torch.float8_e4m3fn),
                torch.randint(122, 125, (e, n, k // 32), dtype=torch.uint8),
            ]
        banks.append(Bank(*parts, interleaved=paired))
        keys = list("wsad")
        result = Inkling2LoopDequantizeExperts().convert(
            dict(zip(keys, parts)), keys, ["p"]
        )
        if paired:
            result = Interleave(dim=1).convert(result, ["p"], ["p"])
        param.data.copy_(result["p"])
    packed = FrozenExperts(dense, *banks)
    ids = torch.tensor([[0, 1], [2, 1], [1, 0], [3, 0]])
    weights = torch.randn_like(ids, dtype=torch.float).softmax(-1)
    x = torch.randn(4, 128, dtype=torch.bfloat16)
    torch.testing.assert_close(
        packed(x, ids, weights), dense(x, ids, weights), rtol=0, atol=0
    )
    if torch.cuda.is_available():
        args = [v.cuda() for v in (x, ids, weights)]
        torch.testing.assert_close(packed.cuda()(*args), dense.cuda()(*args))


def test_mapped_writer_export_preserves_auxiliary_weights(tmp_path):
    import json

    from safetensors.torch import save_file

    from lucid2.infra.hub import _stage
    from lucid2.infra.weight_format import verify_staged
    from lucid2.modifiers.shared_subspace_steering.nvfp4_codec import Codec

    src, out, stage = (tmp_path / name for name in ("src", "out", "stage"))
    src.mkdir()
    stage.mkdir()
    writer = "decoder.0.attn.wo_ud.weight"
    original = torch.ones(4, 4, dtype=torch.bfloat16)
    shard = "shard.safetensors"
    save_file({writer: original}, src / shard)
    (src / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {writer: shard}})
    )
    save_file({"extra": torch.ones(4)}, src / "mtp.safetensors")
    (src / "tiktoken").mkdir()
    (src / "tiktoken/tokenizer.model").write_bytes(b"fixture")
    codec = Codec(src)
    codec.storage["proj"] = writer
    codec.formats["proj"] = "dense"
    codec.record = True
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        model.proj.weight.copy_(codec.project("proj", original * 2))
    codec.export(out, model, {model.proj.weight: original})
    _stage(out, stage, False)
    verify_staged(out, stage, src)
    assert torch.equal(Codec(stage).get(writer), original * 2)
    for name in ("mtp.safetensors", "tiktoken/tokenizer.model"):
        assert (stage / name).read_bytes() == (src / name).read_bytes()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU projection")
@torch.no_grad()
def test_packed_nibble_pairs_with_distinct_scales():
    from lucid2.modifiers.shared_subspace_steering.bank_kernel import project
    from lucid2.modifiers.shared_subspace_steering.mxfp4 import routing

    codes = torch.arange(64 * 64).byte().view(1, 64, 64)
    scales = torch.arange(1, 9).expand(1, 64, 8).to(torch.float8_e4m3fn)
    bank = Bank(
        codes, scales, torch.tensor([3.0]), torch.tensor(8), interleaved=True
    ).cuda()
    route = routing(torch.zeros(128, device="cuda", dtype=torch.long), 1)
    x = torch.eye(128, device="cuda", dtype=torch.bfloat16)
    assert project(x, bank, route, False).equal(bank[0].T)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU projection")
@torch.no_grad()
def test_mxfp8_all_finite_codes_and_block_exponents():
    from lucid2.modifiers.shared_subspace_steering.bank_kernel import project
    from lucid2.modifiers.shared_subspace_steering.mxfp4 import routing

    codes = torch.arange(64 * 128).byte().view(1, 64, 128)
    codes[(codes & 127) == 127] = 0
    exponents = torch.tensor([120, 126, 127, 132], dtype=torch.uint8).expand(1, 64, 4)
    bank = Bank(codes.view(torch.float8_e4m3fn), exponents).cuda()
    route = routing(torch.zeros(128, device="cuda", dtype=torch.long), 1)
    x = torch.eye(128, device="cuda", dtype=torch.bfloat16)
    assert project(x, bank, route, False).equal(bank[0].T)
