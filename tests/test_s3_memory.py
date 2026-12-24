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


def fused_wrapper(multimodal):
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
        assert kw["max_new_tokens"] == 4
        inputs = batch(prompts)
        return inputs, model.generate(**inputs, pad_token_id=0, **kw)

    wrapper = NS(
        batch=batch,
        model=model,
        generate=generate,
        get_layers=lambda: getattr(model.model, "language_model", model.model).layers,
        tokenizer=NS(eos_token_id=2, pad_token_id=0),
    )
    return wrapper


@pytest.mark.parametrize("multimodal", [False, True])
@torch.no_grad()
def test_fused_delta_cache_and_weight_round_trip(tmp_path, multimodal):

    from lucid2.modifiers.shared_subspace_steering import memory as rm

    wrapper = fused_wrapper(multimodal)
    model = wrapper.model
    batch = wrapper.batch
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
        assert length == 3
        assert eos == [7, 8, 2, 0]
        return torch.tensor([[3, 8, 4]])

    wrapper = NS(
        tokenizer=NS(eos_token_id=2, pad_token_id=0),
        model=NS(model=nn.Identity(), generation_config=NS(eos_token_id=[7, 8, 2])),
        draw=draw,
        max_tokens=3,
    )
    assert _draw(wrapper, ["test"], {}, 1).tolist() == [[3, 8, 4]]


@torch.no_grad()
def test_codec_stock_suspends_native_code_overrides():
    from lucid2.modifiers.shared_subspace_steering.engine import Session

    session = Session.__new__(Session)
    edits = {"w": torch.tensor([2])}
    session.codec = NS(edited=edits)
    w = torch.tensor([2.0])
    session.original = {w: torch.tensor([1.0])}
    with pytest.raises(KeyboardInterrupt), session.stock():
        assert w.item() == 1 and not edits
        raise KeyboardInterrupt
    assert edits["w"].item() == 2 and w.item() == 2


@pytest.mark.parametrize("format", ["nvfp4", "q4"])
@torch.no_grad()
def test_codec_memory_roundtrip(tmp_path, format):
    import json
    from contextlib import ExitStack
    from functools import partial
    from safetensors.torch import save_file, load_file
    from lucid2.modifiers.shared_subspace_steering.engine import Session
    from lucid2.modifiers.shared_subspace_steering.nvfp4_codec import Codec
    from lucid2.modifiers.shared_subspace_steering.q4_codec import PackedQ4
    from lucid2.modifiers.shared_subspace_steering.q4_linear import FractionalLinear

    root = tmp_path / "src"
    root.mkdir()
    (root / "config.json").write_text("{}")
    model = nn.Module()
    state = {}
    names = ("out_proj", "in_proj_qkv")
    for name in names:
        setattr(model, name, nn.Linear(256, 4, bias=False, dtype=torch.bfloat16))
        state[name + ".weight_packed"] = torch.full((4, 128), 0x22, dtype=torch.uint8)
        if format == "nvfp4":
            state[name + ".weight_packed"][0].fill_(0x88)
            state[name + ".weight_scale"] = torch.ones(4, 16).to(torch.float8_e4m3fn)
            state[name + ".weight_global_scale"] = torch.ones(1)
        else:
            state[name + ".weight_scale"] = torch.ones(4, 1).half()
            state[name + ".weight_offset"] = torch.zeros(4, 1).half()
    save_file(state, root / "model.safetensors")
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(state, "model.safetensors")})
    )
    with ExitStack() as stack:
        if format == "nvfp4":
            codec = Codec(root)
            model.load_state_dict(codec.state({}))
        else:
            codec = PackedQ4(root, model, stack)
            for name in names:
                parts = [
                    state[name + ".weight_" + k] for k in ("packed", "scale", "offset")
                ]
                linear = FractionalLinear(getattr(model, name), parts, "cpu")
                linear.s3_deploy = partial(codec.deploy, name, "cpu")
                setattr(model, name, linear)
        session = Session.__new__(Session)
        session.codec = codec
        codec.record = True
        session.memory = {0: model}
        session.original, session.factors = {}, {}
        session.memory_cache = (dict(parent=0), {(0, names[1]): torch.ones(2, 256)}, {})
        stock = model.in_proj_qkv.weight.clone()
        for name in names:
            getattr(model, name).s3_project = partial(codec.project, name)
        storage = getattr(model.in_proj_qkv, "s3_storage", model.in_proj_qkv.weight)
        assert session._memory_supported(model, set())
        assert not session._memory_supported(model, {id(storage)})
        session._apply_memory(dict(parent=0, balance=0, write=1, read=0), {})
        deployed = model.in_proj_qkv.weight.clone()
        assert torch.equal(stock[:2], deployed[:2]) and not torch.equal(stock, deployed)
        out = tmp_path / "out"
        codec.export(out, model, session.original)
        saved = load_file(out / "model.safetensors")
        for key, value in state.items():
            if value.ndim == 2:
                length = 2 if key.startswith("in_proj") else 4
                assert torch.equal(
                    saved[key][:length].view(torch.uint8),
                    value[:length].view(torch.uint8),
                )
        if format == "nvfp4":
            actual = Codec(out).state({})["in_proj_qkv.weight"]
        else:
            parts = [
                saved["in_proj_qkv.weight_" + k] for k in ("packed", "scale", "offset")
            ]
            actual = FractionalLinear(model.in_proj_qkv, parts, "cpu").weight
        assert torch.equal(actual, deployed)
        session.restore()
        assert torch.equal(model.in_proj_qkv.weight, stock) and not codec.edited
        touched = {}
        recipe = dict(parent=0, balance=0, write=1, read=0)
        session._apply_memory(recipe, touched)
        session._apply_memory(dict(recipe, write=-1), touched)
        assert not session.original and not touched and not codec.edited
        assert torch.equal(model.in_proj_qkv.weight, stock)
        # Read protection must run before either codec rounds its input.
        session.readout_sites = {0: 0}
        session.writers = {0: [model.out_proj]}
        session.visits = {}
        session.good = range(3)
        session.x = {(0, 0): torch.eye(256)[:6]}
        session.writer_stats = {}
        before = model.out_proj.weight.clone()
        session.memory_cache = (
            dict(parent=1),
            {(0, "out_proj"): torch.ones_like(before).float()},
            {},
        )
        params = {
            "parent": 1,
            "read": 2.0,
            "write": 0.0,
            "balance": 0.0,
            "protect_read": True,
        }
        encode = codec.project_refinement

        def check_projected(module, target, **kwargs):
            assert module is model.out_proj
            assert torch.equal(target[:, :3], before[:, :3])
            assert torch.equal(target[:, 3:], before[:, 3:] + 2)
            return encode(module, target, **kwargs)

        codec.project_refinement = check_projected
        session._apply_memory(params, {})
        assert session.writer_stats["0.out_proj"]["protected_rank"] == 3
        assert not torch.equal(before, model.out_proj.weight)
        assert torch.equal(model.in_proj_qkv.weight, stock)
        session.restore()
        assert torch.equal(before, model.out_proj.weight) and not codec.edited
        del model.out_proj.s3_project
        assert not session._memory_supported(model, set())


def test_replacing_memory_parent_releases_previous_delta_before_fit(monkeypatch):
    import weakref

    from lucid2.modifiers.shared_subspace_steering.engine import Session
    from lucid2.modifiers.shared_subspace_steering.memory import MemoryFit

    session = Session.__new__(Session)
    session.memory = {}
    session.local = None
    session.good = session.bad = []
    session.memory_cache = (dict(parent=1), {(0, "wv"): torch.ones(32)}, {})
    previous = weakref.ref(session.memory_cache[1][0, "wv"])

    def fit(self, *args):
        assert previous() is None
        return {}

    monkeypatch.setattr(MemoryFit, "fit", fit)
    session._apply_memory({"parent": 2, "balance": 0}, {})
    assert session.memory_cache[0] == {"parent": 2}


def fused_session(multimodal, *, sparrow=False, reasoning=False):
    from lucid2 import S3Settings
    from lucid2.modifiers.shared_subspace_steering.engine import Session

    wrapper = fused_wrapper(multimodal)
    wrapper.batch_size = 2
    wrapper.settings = S3Settings(batch_size=2, max_tokens=4, sparrow=sparrow)
    wrapper.batch = lambda rows: {
        "input_ids": torch.stack([r.user for r in rows]),
        "attention_mask": torch.ones(len(rows), 6, dtype=torch.long),
    }
    if reasoning:
        wrapper.tokenizer.chat_template = "enable_thinking"
        wrapper.template_options = {"enable_thinking": False}
        direct = wrapper.batch

        def batch(rows):
            result = direct(rows)
            if wrapper.template_options["enable_thinking"]:
                result["input_ids"][:, 1] += 1
            return result

        wrapper.batch = batch
    wrapper.get_logits = lambda rows: wrapper.model(
        **wrapper.batch(rows), use_cache=False
    ).logits[:, -1]
    wrapper.draw = lambda rows, *a, **kw: torch.tensor([[4, 5, 6, 7]] * len(rows))
    rows = list(torch.randint(3, 120, (8, 6)))
    return Session(wrapper, rows[:4], rows[4:])


def test_protected_readout_uses_reference_visits_and_preserves_value_fit():
    from lucid2.modifiers.shared_subspace_steering.engine import Session
    from lucid2.modifiers.shared_subspace_steering.memory import readout_sites
    from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit

    m = layer()
    session = Session.__new__(Session)
    session.memory = {0: m}
    session.good = range(2)
    session.bad = range(1)
    session.codec = None
    session.original = {}
    session.factors = {}
    session.writer_stats = {}
    # The final visit alone misses coordinate 0. The target alone uses coordinate 2.
    rows = torch.eye(4)[[0, 1, 0, 1, 2, 2]].reshape(3, 2, 4)
    session.visits = {(0, 1): rows}
    session.x = {(0, 1): rows[:, -1]}
    session.writers = {0: [nn.Linear(4, 6), m.o_proj]}
    session.readout_sites = readout_sites(session)
    assert session.readout_sites == {0: 1}
    session.writers[0][1] = nn.Linear(4, 6)
    assert not readout_sites(session)
    session.writers[0][1] = m.o_proj
    read, write = m.o_proj.weight, m.v_proj.weight
    before = read.detach().clone()
    value = write.detach().clone()
    updates = {
        (0, "o_proj"): torch.ones_like(read),
        (0, "v_proj"): torch.ones_like(write),
    }
    session.memory_cache = (dict(parent=1), updates, {})
    params = {
        "parent": 1,
        "read": 2.0,
        "write": 0.25,
        "protect_read": True,
        "balance": 0.0,
    }
    with torch.no_grad():
        session._apply_memory(params, {})
        torch.testing.assert_close(read[:, :2], before[:, :2])
        torch.testing.assert_close(read[:, 2:], before[:, 2:] + 2.0)
        torch.testing.assert_close(write, value + 0.25)
        assert session.writer_stats["0.o_proj"]["protected_rank"] == 2
        session.restore()
        assert torch.equal(read, before) and torch.equal(write, value)
        session._apply_memory(dict(params, protect_read=False), {})
        torch.testing.assert_close(read, before + 2.0)
        session.restore()
        session.readout_sites = {}
        with pytest.raises(IneligibleFit, match="readout"):
            session._apply_memory(params, {})
    assert not session.original


def test_memory_draw_only_generates_consumed_steps():
    from lucid2.modifiers.shared_subspace_steering.memory import _draw

    def draw(prompts, seed, length, **kw):
        assert length == 4
        return torch.ones(len(prompts), length, dtype=torch.long)

    wrapper = NS(
        model=NS(model=nn.Identity()),
        max_tokens=250,
        draw=draw,
        tokenizer=NS(eos_token_id=2, pad_token_id=0),
    )
    assert _draw(wrapper, ["test"], {}, 1).shape == (1, 4)
    assert wrapper.max_tokens == 250


def test_short_memory_draw_keeps_forced_end_out_of_the_consumed_prefix():
    from lucid2.modifiers.shared_subspace_steering.memory import _draw

    def draw(prompts, seed, length, **kw):
        tokens = torch.ones(len(prompts), length, dtype=torch.long)
        tokens[:, -1] = 2  # A forced final token depends on the requested length.
        return tokens

    config = NS(forced_eos_token_id=2)
    wrapper = NS(
        model=NS(model=nn.Identity(), generation_config=config),
        max_tokens=250,
        draw=draw,
        tokenizer=NS(eos_token_id=2, pad_token_id=0),
    )
    expected = draw(["test"], 1, 250)[:, :4]
    assert torch.equal(_draw(wrapper, ["test"], {}, 1)[:, :4], expected)
    config.num_beams = 2
    assert _draw(wrapper, ["test"], {}, 1).shape == (1, 250)


@torch.no_grad()
def test_protection_skips_only_unusable_readouts():
    from lucid2.modifiers.shared_subspace_steering.engine import Session
    from lucid2.modifiers.shared_subspace_steering.memory import readout_sites
    from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit

    s = Session.__new__(Session)
    s.memory = {i: layer() for i in range(4)}
    s.writers = {i: [m.o_proj] for i, m in s.memory.items()}
    s.good = s.bad = range(4)
    s.visits = {}
    s.x = {
        (0, 0): torch.ones(8, 4),
        (1, 0): torch.eye(4).repeat(2, 1),  # full span
        (2, 0): torch.ones(8, 3),  # wrong width
        (3, 0): torch.full((8, 4), float("nan")),
    }
    s.readout_sites = readout_sites(s)
    assert 2 not in s.readout_sites
    s.original = {}
    s.writer_stats = {}
    s.factors = {}
    s.codec = None
    params = {"read": 1.0, "write": 0.0, "protect_read": True}
    updates = {(i, "o_proj"): torch.eye(6, 4) for i in s.memory}
    s._deploy_memory(params, {}, updates, {})
    w = s.memory[0].o_proj.weight
    assert list(s.original) == [w]
    delta = w - s.original[w]
    assert torch.count_nonzero(delta)
    torch.testing.assert_close(
        s.x[0, 0][:4] @ delta.T, torch.zeros(4, 6), rtol=0, atol=1e-6
    )
    assert all(s.writer_stats[f"{i}.o_proj"]["skipped"] for i in (1, 2, 3))
    s.restore()
    # Replacing one projection invalidates only that binding.
    s.memory[0].o_proj = nn.Linear(4, 6)
    with pytest.raises(IneligibleFit, match="readout"):
        s._deploy_memory(params, {}, updates, {})
    assert not s.original


@pytest.mark.parametrize("multimodal", [False, True])
@torch.no_grad()
@pytest.mark.parametrize("fit", ["regression", "joint", "oblique", "principal"])
@pytest.mark.parametrize("alpha", [0.0, 0.6])
def test_protected_fused_readout_preserves_query_and_key_rows(multimodal, fit, alpha):
    from lucid2.search import audit
    from lucid2.search.schedule import locations

    session = fused_session(multimodal)
    assert session.readout_sites == {0: 0}
    m = session.memory[0]
    fused = m.in_proj_qkv.weight
    stock = fused.clone()
    width = m.num_v_heads * m.head_v_dim
    if fit == "principal":
        from lucid2.search.balance import Observation
        from lucid2.search.schedule import memory_candidate

        assert (0, 0) in session.principal_sites
        a, b = m.out_proj.weight.shape
        session.principal_factors = {(0, 0): (torch.eye(a, 1), torch.eye(1, b))}
        base = next(locations(session))
        trial = Observation(1, dict(parameters=base, mean_kl=.02), .9, .2)
        assert memory_candidate([trial], max_kld=.1)["parent"] == 1
    params = dict(
        next(p for p in locations(session) if p["fit"] == fit),
        parent=1,
        protect_read=True,
        input_protection=alpha,
        read=2.0,
        write=0.25,
        balance=0.0,
    )
    digest = session.apply(params)
    assert digest and session.writer_stats["0.out_proj"]["protected_rank"] > 0
    assert audit.caches(session)["readout_cache"]["tensors"] == 1
    assert torch.equal(stock[:-width], fused[:-width])
    assert not torch.equal(stock[-width:], fused[-width:])
    session.restore()
    assert torch.equal(fused, stock)
    assert session.apply(params) == digest
    session.restore()


@torch.no_grad()
@pytest.mark.parametrize("rotated", [False, True])
def test_null_readout_cannot_be_counted_as_protected_write(rotated):
    from lucid2.modifiers.shared_subspace_steering.engine import Session
    from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit

    s = Session.__new__(Session)
    m = layer()
    s.memory = {0: m}
    s.writers = {0: [m.o_proj]}
    s.readout_sites = {0: 0}
    s.good = range(1)
    s.x = {(0, 0): torch.eye(4)}
    s.visits, s.original, s.writer_stats, s.factors, s.codec = {}, {}, {}, {}, None
    delta = torch.zeros_like(m.o_proj.weight)
    delta[:, 0] = 1.0
    if rotated:
        s.x[0, 0][0] = torch.arange(1., 5.)
        delta[:] = s.x[0, 0][0]
    before = m.o_proj.weight.clone()
    with pytest.raises(IneligibleFit, match="readout"):
        s._deploy_memory(
            {
                "read": 1.0,
                "write": 0.0,
                "protect_read": True,
            },
            {},
            {(0, "o_proj"): delta},
            {},
        )
    s.restore()
    assert torch.equal(before, m.o_proj.weight)
    # A value write alone cannot count as a protected readout.
    stock = m.v_proj.weight.clone()
    updates = {(0, "o_proj"): delta, (0, "v_proj"): torch.ones_like(stock)}
    with pytest.raises(IneligibleFit, match="readout"):
        s._deploy_memory({"read": 1.0, "write": 1.0, "protect_read": True}, {}, updates, {})
    s.restore()
    assert torch.equal(m.v_proj.weight, stock)


def test_large_balance_preserves_finite_unit_rms():
    from lucid2.modifiers.shared_subspace_steering.memory import allocation

    gains = allocation({(0, "read"): 1.0, (1, "read"): 2.0}, 4096.0)
    assert sum(v * v for v in gains.values()) == pytest.approx(2.0)


def test_memory_factorization_retries_same_ridge_in_double(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering.memory import _write_cholesky
    from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit

    cholesky = torch.linalg.cholesky

    def fail_single(gram):
        if gram.dtype == torch.float32:
            raise torch.linalg.LinAlgError("factorization failed")
        return cholesky(gram)

    monkeypatch.setattr(torch.linalg, "cholesky", fail_single)
    x = torch.tensor([[1.0, 2.0], [2.0, 4.0]])
    factor = _write_cholesky(x)
    assert factor.dtype == x.dtype
    torch.testing.assert_close(factor @ factor.T, x.T @ x + 1.25 * torch.eye(2))
    with pytest.raises(IneligibleFit, match="Nonfinite"):
        _write_cholesky(x * float("nan"))


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("prior", [False, True])
@torch.no_grad()
def test_mixed_dense_memory_preserves_unmodified_full_precision(tmp_path, dtype, prior):
    from functools import partial
    from safetensors.torch import load_file, save_file
    from lucid2.modifiers.shared_subspace_steering.engine import Session
    from lucid2.modifiers.shared_subspace_steering.nvfp4_codec import Codec

    stock = torch.full((4, 16), 1.0009765625, dtype=dtype)
    key = "o_proj.weight"
    save_file(
        {
            key: stock,
            "packed.weight_packed": torch.full((1, 8), 0x22, dtype=torch.uint8),
            "packed.weight_scale": torch.ones(1, 1).to(torch.float8_e4m3fn),
            "packed.weight_global_scale": torch.ones(1),
        },
        tmp_path / "model.safetensors",
    )
    model = nn.Module()
    layer = model.o_proj = nn.Linear(16, 4, bias=False, dtype=torch.bfloat16)
    codec = Codec(tmp_path)
    layer.weight.copy_(codec.state({})[key])
    layer.s3_project = partial(codec.project, "o_proj")
    codec.record = True
    session = Session.__new__(Session)
    session.codec, session.memory = codec, {0: model}
    session.original, session.factors, session.writer_stats = {}, {}, {}
    before = stock
    touched = {}
    if prior:
        before = stock + 0.25
        session.original[layer.weight] = layer.weight.clone()
        layer.weight.copy_(layer.s3_project(before))
        touched[layer.weight] = "0.0"
    delta = torch.zeros(4, 16)
    delta[:, 5] = 0.5
    params = dict(read=1.0, write=0.0)
    session._deploy_memory(params, touched, {(0, "o_proj"): delta}, {})
    codec.export(tmp_path / "out", model, session.original)
    saved = load_file(tmp_path / "out" / "model.safetensors")[key]
    assert torch.equal(saved[delta == 0], before[delta == 0])
    assert torch.equal(saved.bfloat16(), layer.weight)
    session.restore()
    assert torch.equal(layer.weight, stock.bfloat16()) and not codec.edited


def test_native_digest_orders_recurrent_and_residual_writers_consistently():
    from itertools import permutations

    from lucid2.modifiers.shared_subspace_steering.engine import deployed_digest

    names = ["2.1", "10.0", "3.o_proj", "3.v_proj"]
    writers = [(torch.tensor([i + 1.0]), name) for i, name in enumerate(names)]
    stock = {w: torch.zeros_like(w) for w, _ in writers}
    expected = deployed_digest(dict(writers), stock)
    for order in permutations(writers):
        deployed = []
        assert deployed_digest(dict(order), stock, deployed=deployed) == expected
        assert deployed == names


def test_memory_cache_follows_parent_recipe_and_reuses_gain_changes(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering.engine import Session
    from lucid2.modifiers.shared_subspace_steering.memory import MemoryFit

    session = Session.__new__(Session)
    session.memory, session.memory_cache = {}, None
    session.good = session.bad = []
    session.local = None
    calls = []

    def fit(self, *args):
        calls.append(1)
        return {}

    monkeypatch.setattr(MemoryFit, "fit", fit)
    p = dict(parent=3, balance=0, read=1.0, write=0.0, strength=1.0, writers=[[0, 0]])
    session._apply_memory(p, {})
    session._apply_memory(dict(p, read=0.5, write=0.1, balance=1), {})
    assert len(calls) == 1
    p["strength"] = 0.5
    session._apply_memory(p, {})
    assert len(calls) == 2
    p["writers"][0][0] = 1
    session._apply_memory(p, {})
    assert len(calls) == 3


@pytest.mark.parametrize("repeated", [False, True])
def test_readout_cache_tracks_reference_rows(repeated):
    from lucid2.modifiers.shared_subspace_steering.engine import Session
    from lucid2.modifiers.shared_subspace_steering.memory import protect_readout

    session = Session.__new__(Session)
    m = layer()
    session.memory, session.writers = {0: m}, {0: [m.o_proj]}
    session.good, session.readout_sites = range(1), {0: 0}
    rows = torch.eye(4)
    session.x, session.visits = {(0, 0): rows}, {}
    if repeated:
        session.visits[0, 0] = rows[:, None, :].repeat(1, 2, 1)
        rows = session.visits[0, 0]
    delta = torch.ones_like(m.o_proj.weight)
    first, _ = protect_readout(session, 0, delta)
    rows[0].copy_(rows[1])
    second, _ = protect_readout(session, 0, delta)
    session.readout_cache.clear()
    fresh, _ = protect_readout(session, 0, delta)
    assert not torch.equal(first, fresh)
    assert torch.equal(second, fresh)


@pytest.mark.parametrize("broken", ["binding", "convolution", "ambiguous"])
def test_delta_discovery_only_accepts_layouts_used_by_capture_and_write(broken):
    value = nn.Linear(6, 8)
    multi = NS(
        recurrent_value=value,
        wv=value,
        o_proj=nn.Linear(4, 6),
        convolution=torch.ones(16, 3),
    )
    separate = layer()
    model = NS(
        batch=lambda: None,
        get_layers=lambda: [NS(self_attn=multi), NS(linear_attn=separate)],
    )
    assert delta_writers(model) == {0: multi, 1: separate}
    if broken == "ambiguous":
        separate.in_proj_qkv = nn.Linear(6, 4)
        assert delta_writers(model) == {0: multi}
    else:
        if broken == "binding":
            multi.recurrent_value = nn.Linear(6, 8)
        else:
            multi.convolution = torch.ones(4, 3)
        assert delta_writers(model) == {1: separate}


@pytest.mark.parametrize("invalid", [None, 2.5, -2])
def test_incomplete_fused_head_metadata_keeps_other_layers_available(invalid):
    fused = fused_wrapper(False)
    module = next(iter(delta_writers(fused).values()))
    module.num_v_heads = invalid
    separate = layer()
    model = NS(
        batch=lambda: None,
        get_layers=lambda: [NS(linear_attn=module), NS(self_attn=separate)],
    )
    assert delta_writers(model) == {1: separate}


@pytest.mark.parametrize("multimodal", [False, True])
@pytest.mark.parametrize("reasoning", [False, True])
@torch.no_grad()
def test_sparrow_mixed_attention_replay(multimodal, reasoning, tmp_path):
    from lucid2.modifiers.shared_subspace_steering import sparrow
    from lucid2.reporting.cards import _method_lines
    from lucid2.reporting.techniques import trial_techniques
    from lucid2.search.replay import replay
    from lucid2.search.schedule import locations

    s = fused_session(multimodal, sparrow=True, reasoning=reasoning)
    assert s.sparrow_sites == (0, 1)
    assert s.sparrow_ff_sites == ((1, 1), (0, 1))
    model = s.local.model
    stock = {name: w.clone() for name, w in model.named_parameters()}
    windows = [p for p in locations(s) if p["fit"] == "sparrow"]
    for sites in ([[0, 0]], [[1, 0], [0, 0]], [[1, 0]]):
        p = next(p for p in windows if p["writers"] == sites)
        digest = s.apply(p)
        assert digest
        assert s.sparrow_stats["positions"] == (96 if reasoning else 48)
        assert p.get("axis_modes", []) == (["thinking"] if reasoning else [])
        changed = {id(w) for name, w in model.named_parameters() if not torch.equal(w, stock[name])}
        assert changed == {id(s.writers[i][j].weight) for i, j in sites}
        if len(sites) == 2:
            model.save_pretrained(tmp_path)
            clone = type(model).from_pretrained(tmp_path, attn_implementation="eager").eval()
            ids = torch.stack(s.good[:2])
            full = model(input_ids=ids, use_cache=False).logits[:, -1]
            torch.testing.assert_close(clone(input_ids=ids, use_cache=False).logits[:, -1], full)
            cache = clone(input_ids=ids[:, :-1], use_cache=True).past_key_values
            step = clone(input_ids=ids[:, -1:], cache=cache, use_cache=True)
            torch.testing.assert_close(step.logits[:, -1], full, atol=1e-5, rtol=1e-4)
        row = dict(trial=0, parameters=p, sparrow_stats=s.sparrow_stats)
        linear = [0, 0] in sites
        card = "\n".join(_method_lines(row, "Edit", []))
        assert ("Linear attention" in card) == linear
        assert ("Shared calibration axis" in card) == reasoning
        assert (("Additional techniques", "linear attention output fitting") in set(trial_techniques(row))) == linear
        s.restore()
        s.release_caches()
        assert replay(s, row) == digest
        s.restore()
        assert all(torch.equal(w, stock[name]) for name, w in model.named_parameters())
    # The same two-layer window only selected full attention in older journals.
    legacy = dict(next(p for p in windows if len(p["writers"]) == 2), writers=[[1, 0]], passes=1)
    legacy.pop("clip_feedback")
    legacy.pop("stream_probe", None)
    assert replay(s, {"parameters": legacy})
    s.restore()
    model.config.model_type = "renamed"
    assert sparrow.sites(s) == (0, 1)
    block = s.local.get_layers()[0]
    block.conv = block.linear_attn
    del block.linear_attn
    assert sparrow.sites(s) == (1,)
    block.linear_attn = block.conv
    del block.conv
    s.visits[0, 0] = torch.empty(1)
    assert sparrow.sites(s) == (1,)
    del s.visits[0, 0]
    del s.oblique_sites[0, 0]
    assert sparrow.sites(s) == (1,)


def test_sparrow_memory_replay_preserves_fused_keys_and_queries(tmp_path):
    from lucid2.search.replay import replay
    from lucid2.search.schedule import locations

    s = fused_session(False, sparrow=True)
    p = next(p for p in locations(s) if p["fit"] == "sparrow" and len(p["writers"]) == 2)
    p = dict(p, parent=1, protect_read=True, read=2., write=.25, balance=0.)
    m = s.memory[0]
    stock = m.in_proj_qkv.weight.clone()
    width = m.num_v_heads * m.head_v_dim
    digest = s.apply(p)
    assert digest and s.writer_stats["0.out_proj"]["protected_rank"] > 0
    assert torch.equal(stock[:-width], m.in_proj_qkv.weight[:-width])
    assert not torch.equal(stock[-width:], m.in_proj_qkv.weight[-width:])
    row = dict(parameters=p, sparrow_stats=s.sparrow_stats)
    model = s.local.model
    model.save_pretrained(tmp_path)
    clone = type(model).from_pretrained(tmp_path, attn_implementation="eager").eval()
    ids = torch.stack(s.good[:2])
    full = model(input_ids=ids, use_cache=False).logits[:, -1]
    cache = clone(input_ids=ids[:, :-1], use_cache=True).past_key_values
    step = clone(input_ids=ids[:, -1:], cache=cache, use_cache=True)
    torch.testing.assert_close(step.logits[:, -1], full, atol=1e-5, rtol=1e-4)
    s.restore()
    s.release_caches()
    assert replay(s, row) == digest
    s.restore()
    assert torch.equal(stock, m.in_proj_qkv.weight)
