# SPDX-License-Identifier: Apache-2.0

import pytest

torch = pytest.importorskip("torch")
from lucid2.modifiers.shared_subspace_steering.q4_linear import FractionalLinear


def linear(rows):
    base = torch.nn.Linear(256, rows, bias=False)
    codes = torch.randint(
        256, (rows, 128), generator=torch.Generator().manual_seed(62), dtype=torch.uint8
    )
    scale = torch.full((rows, 1), 0.0625, dtype=torch.float16)
    return FractionalLinear(base, (codes, scale, torch.full_like(scale, -7.5)), "cpu")


def fixture():
    model = torch.nn.Module()
    model.renamed = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
    for i, block in enumerate(model.renamed):
        attn = block.self_attn = torch.nn.Module()
        attn.layer_idx = i
        attn.head_dim = 32
        attn.is_local_attention = not i
        attn.q_proj = linear(128)
        attn.k_proj = linear(64)
        attn.v_proj = linear(64)
        attn.qk_norm = torch.nn.Identity()
    model.lm_head = linear(8)
    model.aux = torch.nn.Linear(256, 1, bias=False)
    spec = {
        "activations": {
            "format": "int8",
            "granularity": "dynamic_per_token",
            "symmetry": "symmetric",
            "scale_dtype": "float16",
            "rounding": "rtne",
            "clamp_range": [-127, 127],
            "quantized_modules": ["self_attn.{q_proj,k_proj,v_proj} inputs", "lm_head input"],
        },
        "kv_cache": {
            "format": "fractional_q4",
            "bits": 4,
            "group_size": 32,
            "layer_indices": [1],
            "axis": "head_dim (per token, per KV head)",
            "placement": "post qk_norm for K; post v_proj for V",
        },
    }
    return model, spec


def test_runtime_quantizes_only_declared_sites_and_preserves_capture():
    from lucid2.modifiers.shared_subspace_steering.q4_runtime import install

    model, spec = fixture()
    install(model, spec)
    x = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0], [127.0, 1.5, 2.5, -1.5], [254.0, 1.0, 3.0, -5.0]]
    ).repeat(1, 64)
    expected = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0], [127.0, 2.0, 2.0, -2.0], [254.0, 0.0, 4.0, -4.0]]
    ).repeat(1, 64)
    seen = []
    with model.lm_head.register_forward_pre_hook(lambda _, args: seen.append(args[0])):
        model.lm_head(x.bfloat16())
    assert torch.equal(seen[0], expected)
    assert not model.aux._forward_pre_hooks
    local, global_ = (layer.self_attn for layer in model.renamed)
    kv = torch.arange(32.0).repeat(1, 2, 3, 1).bfloat16()
    kv[:, 1] = -5
    kv[:, :, 0] = 0
    q = kv.repeat(1, 2, 1, 1)
    assert torch.equal(local.qk_norm(kv), kv)
    assert torch.equal(global_.qk_norm(q), q)
    keys = global_.qk_norm(kv)
    assert torch.equal(keys[:, :, 0], kv[:, :, 0])
    assert torch.equal(keys[:, 1], kv[:, 1])
    assert keys[0, 0, 1].unique().numel() == 16
    assert torch.equal(torch.cat([global_.qk_norm(t) for t in kv.split(1, 2)], 2), keys)
    v = torch.randn(2, 3, 256, generator=torch.Generator().manual_seed(71)).bfloat16()
    raw = local.v_proj(v)
    assert torch.equal(
        global_.v_proj(v),
        global_.qk_norm(raw.view(2, 3, 2, 32).transpose(1, 2)).transpose(1, 2).reshape_as(raw),
    )
    assert not torch.equal(global_.v_proj(v), raw)
    assert torch.equal(global_.k_proj(v), local.k_proj(v))


@pytest.mark.parametrize("invalid", ["groups", "layers", "layout", "range", "modules"])
def test_unsupported_runtime_rejected_before_hooking(invalid):
    from lucid2.modifiers.shared_subspace_steering.q4_runtime import install

    model, spec = fixture()
    if invalid == "groups":
        spec["kv_cache"]["group_size"] = 17
    elif invalid == "layers":
        spec["kv_cache"]["layer_indices"] = [0]
    elif invalid == "layout":
        model.renamed[1].self_attn.q_proj = linear(64)
    elif invalid == "range":
        spec["activations"]["clamp_range"] = [-128, 127]
    else:
        spec["activations"]["quantized_modules"].append("absent input")
    with pytest.raises(ValueError):
        install(model, spec)
    assert not any(m._forward_pre_hooks or m._forward_hooks for m in model.modules())


def test_runtime_follows_recipe_across_renames_and_alternate_layout():
    from lucid2.modifiers.shared_subspace_steering.q4_runtime import install

    model, spec = fixture()
    model.decoder = model.renamed
    del model.renamed
    layer = model.decoder[1].self_attn
    layer.q_proj = linear(64)
    layer.k_norm = torch.nn.Identity()
    spec["kv_cache"].update(placement="post k_norm for K; post v_proj for V", group_size=16)
    install(model, spec)
    assert not layer.qk_norm._forward_hooks and layer.k_norm._forward_hooks
    assert all(m._forward_pre_hooks for m in model.modules() if isinstance(m, FractionalLinear))
    x = torch.arange(32.0).repeat(1, 2, 1, 1)
    x[..., 16:] = -15
    y = layer.k_norm(x)
    assert torch.equal(y, x)
    assert torch.equal(y, layer.k_norm(x))
    assert not model.decoder[0].self_attn.v_proj._forward_hooks


@pytest.mark.parametrize(
    "fault", ["shared_norm", "shared_value", "misplaced", "incomplete", "bad_heads"]
)
def test_runtime_rejects_ambiguous_quantization_sites(fault):
    from lucid2.modifiers.shared_subspace_steering.q4_runtime import install

    model, spec = fixture()
    local, full = (block.self_attn for block in model.renamed)
    if fault == "shared_norm":
        local.qk_norm = full.qk_norm
    elif fault == "shared_value":
        local.v_proj = full.v_proj
    elif fault == "misplaced":
        spec["activations"]["quantized_modules"][-1] = "lm_head output"
    elif fault == "incomplete":
        local.k_proj = torch.nn.Linear(256, 64)
    else:
        full.q_proj = linear(96)
    with pytest.raises(ValueError):
        install(model, spec)
    assert not any(m._forward_pre_hooks or m._forward_hooks for m in model.modules())


def test_quantized_input_keyword_and_linear_gradient():
    from lucid2.modifiers.shared_subspace_steering.q4_runtime import install

    model, spec = fixture()
    install(model, spec)
    x = torch.randn(2, 256, dtype=torch.bfloat16, requires_grad=True)
    assert torch.equal(model.lm_head(input=x), model.lm_head(x))
    model.lm_head(input=x).sum().backward()
    assert torch.equal(x.grad, torch.ones(2, 8, dtype=x.dtype) @ model.lm_head.weight)


@pytest.mark.parametrize("value", [None, [], "lm_head inputs"])
def test_invalid_activation_recipe_fails_cleanly(value):
    from lucid2.modifiers.shared_subspace_steering.q4_runtime import install

    model, spec = fixture()
    spec["activations"]["quantized_modules"] = value
    with pytest.raises(ValueError, match="activation"):
        install(model, spec)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_fractional_negative_grid_views(device):
    from lucid2.modifiers.shared_subspace_steering.q4_linear import decode

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires accelerator")
    source = linear(8)
    codes, scale, offset = (v.to(device) for v in source.parts())
    parts = codes, torch._neg_view(-scale), torch._neg_view(-offset)
    assert torch.equal(decode(*parts).cpu(), source.weight)
    assert torch.equal(FractionalLinear(source, parts, device).weight.cpu(), source.weight)
