# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
from torch import nn

from lucid2.modifiers.shared_subspace_steering.memory import _solve, transport
from lucid2.modifiers.shared_subspace_steering.properties import delta_writers


def layer():
    return NS(
        _core=lambda: None,
        v_proj=nn.Linear(6, 4),
        o_proj=nn.Linear(4, 6),
        v_conv1d=NS(weight=nn.Parameter(torch.ones(4, 3))),
        b_proj=nn.Linear(6, 2),
        rda_w_proj=nn.Linear(6, 2),
    )


def test_delta_layout():
    a = layer()
    b = layer()
    del b.rda_w_proj
    m = NS(
        batch=lambda: None,
        get_layers=lambda: [NS(self_attn=b), NS(), NS(linear_attn=a)],
    )
    assert delta_writers(m) == {2: a}
    a.v_conv1d.weight = nn.Parameter(torch.ones(4, 1, 3))
    assert not delta_writers(m)


def test_transport_matches_serial_recurrence():
    torch.manual_seed(2)
    k = torch.nn.functional.normalize(torch.randn(4, 2, 5, 2), dim=-1)
    v = torch.randn_like(k)
    decay = torch.rand_like(k)
    erase, write = torch.rand(2, 4, 2, 5, 1)
    state = torch.zeros(4, 2, 2, 2)
    for i in range(5):
        key = k[:, :, i, :, None]
        state = state * decay[:, :, i, None, :]
        state = (
            state
            + (
                write[:, :, i, :, None] * v[:, :, i, :, None]
                - erase[:, :, i, :, None] * (state @ key)
            )
            @ key.mT
        )
    keys = transport(k, decay, erase, write)
    torch.testing.assert_close(v.mT @ keys, state)
    with torch.inference_mode():
        w = _solve(
            keys,
            torch.randn(4, 5, 6),
            torch.randn(4, 3),
            torch.randn(4, 5, 4),
            state.mean(0),
        )
        assert w.shape == (4, 6) and w.isfinite().all() and w.norm() > 0


def test_cost_allocation_conserves_each_projection_budget():
    from lucid2.modifiers.shared_subspace_steering.memory import allocation

    costs = {
        (i, name): cost
        for name in ("o_proj", "v_proj")
        for i, cost in enumerate((0.01, 0.1, 1.0))
    }
    assert not allocation(costs, 0)
    factors = allocation(costs, 1)
    for name in ("o_proj", "v_proj"):
        assert factors[0, name] > factors[1, name] > factors[2, name]
        assert sum(factors[i, name] ** 2 for i in range(3)) == pytest.approx(3)


@pytest.mark.parametrize("multimodal", [False, True])
@torch.no_grad()
def test_fused_delta_cache_and_weight_round_trip(tmp_path, multimodal):

    from lucid2.modifiers.shared_subspace_steering import memory as rm

    qwen = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    torch.manual_seed(19)
    cfg = qwen.Qwen4MoeTextConfig(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=6,
        linear_conv_kernel_dim=3,
        layer_types=["linear_attention", "indexed_attention"],
        hc_count=4,
        hc_lowrank=8,
        ple_layer_ids=[],
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        indexer_head_dim=16,
        indexer_num_heads=2,
        pad_token_id=0,
    )
    cfg._attn_implementation = "eager"
    if multimodal:
        full = qwen.Qwen4MoeConfig(
            text_config=cfg.to_dict(),
            vision_config={
                "depth": 1,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_heads": 2,
                "out_hidden_size": 32,
            },
        )
        full._attn_implementation = "eager"
        model = qwen.Qwen4MoeForConditionalGeneration(full).eval()
    else:
        model = qwen.Qwen4MoeForCausalLM(cfg).eval()

    def batch(prompts):
        ids = torch.stack(prompts)
        return {"input_ids": ids, "attention_mask": ids.ne(0).long()}

    def generate(prompts, **kw):
        assert kw["max_new_tokens"] == 250
        inputs = batch(prompts)
        return inputs, model.generate(**inputs, pad_token_id=0, **kw)

    wrapper = NS(
        batch=batch,
        model=model,
        generate=generate,
        get_layers=lambda: getattr(model.model, "language_model", model.model).layers,
        tokenizer=NS(eos_token_id=2, pad_token_id=0),
    )
    layers = delta_writers(wrapper)
    assert list(layers) == [0]
    m = layers[0]
    good = list(torch.randint(1, 120, (7, 7)))
    bad = list(torch.randint(1, 120, (7, 9)))
    good[0][:2] = 0
    data = rm._capture(wrapper, layers, good[:2], torch.stack(bad[:2]), {})
    raw, conv, keys = rm._fused_inputs(
        m, *(data[0, key] for key in ("in_proj_qkv", "in_proj_a", "in_proj_b"))
    )
    values = torch.nn.functional.silu(
        torch.nn.functional.conv1d(
            torch.nn.functional.pad(raw.transpose(1, 2), (2, 0)),
            conv[:, None],
            groups=24,
        )
    ).reshape(2, 4, 6, -1)
    expected = rm._state(rm._forward(model.model, batch(good[:2])), 0)
    torch.testing.assert_close(keys.mT @ values.mT, expected, atol=1e-7, rtol=1e-4)
    from contextlib import nullcontext

    wrapper.batch_size = 2
    wrapper.settings = NS(seed=1)
    fit = rm.MemoryFit(layers)
    updates = fit.fit(wrapper, good, bad, nullcontext)
    for (i, name), delta in updates.items():
        w = getattr(layers[i], name).weight
        assert delta.shape[1] == w.shape[1] and torch.isfinite(delta).all()
        snapshot = w.clone()
        rm.apply_delta(w, delta, 1.0)
        assert torch.equal(w[: -len(delta)], snapshot[: -len(delta)])
        w.copy_(snapshot)
        assert torch.equal(w, snapshot)


def test_memory_draw_respects_generation_stops():
    from lucid2.modifiers.shared_subspace_steering.memory import _draw

    def draw(prompts, seed, length, *, eos):
        assert eos == [7, 8, 2, 0]
        return torch.tensor([[3, 8, 4]])

    wrapper = NS(
        tokenizer=NS(eos_token_id=2, pad_token_id=0),
        model=NS(model=nn.Identity(), generation_config=NS(eos_token_id=[7, 8, 2])),
        draw=draw,
        max_tokens=3,
    )
    assert _draw(wrapper, ["test"], {}, 1).tolist() == [[3, 8, 4]]
