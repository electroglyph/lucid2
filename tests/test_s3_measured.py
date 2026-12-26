import os
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("inline", [False, True])
def test_compat_template(tmp_path, monkeypatch, inline):
    import transformers

    from lucid2.modifiers.shared_subspace_steering.local import load_text

    (tmp_path / "config.json").write_text("{}")
    compat = tmp_path / "tokenizer-compat"
    compat.mkdir()
    if inline:
        (compat / "tokenizer_config.json").write_text('{"chat_template":"chat"}')
    else:
        (compat / "chat_template.jinja").write_text("chat")

    def load(path, **kwargs):
        return SimpleNamespace(eval=lambda: SimpleNamespace(config={}, modules=list))

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", load)
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda path, **kw: SimpleNamespace(chat_template=path == compat),
    )
    assert load_text(tmp_path)[1].chat_template


def test_concentrated_writers_keep_improving_strength_at_fixed_rank():
    from lucid2.search.sampler import space_for
    from lucid2.search.schedule import locations, scheduler

    session = SimpleNamespace(
        windows=[(1, (1, 2))],
        eligible=set(),
        memory=None,
        measured_regression=True,
        apply=lambda p: str(p["strength"]),
    )
    assert 1 in space_for("regression", 1)["rank"].choices
    history = []
    study = SimpleNamespace(get_trials=lambda **kw: history)
    params = next(locations(session))
    attrs = {"digest": "initial", "cursor": 1}
    for number, score in enumerate((0.2, 0.35)):
        attrs.update(
            parameters=params,
            writer_stats={
                "1.0": {"stable_rank": 1.1},
                "2.0": {"stable_rank": 1.2},
            },
        )
        history.append(
            SimpleNamespace(
                number=number,
                state=SimpleNamespace(name="COMPLETE"),
                values=(score, 0.01),
                user_attrs=attrs,
            )
        )
        attrs = {}
        trial = SimpleNamespace(
            number=number + 1, study=study, set_user_attr=attrs.__setitem__
        )
        proposed = scheduler(session, None, 42)(trial)
        assert proposed["strength"] > params["strength"]
        assert proposed == dict(params, strength=proposed["strength"])
        assert attrs["strength_parent"] == number
        params = proposed


def test_secondary_generalization_and_cost():
    from lucid2.modifiers.shared_subspace_steering.geometry import (
        IneligibleFit,
        balanced_amounts,
        fit_coefficients,
        secondary_gains,
        writer_geometry,
    )

    x = torch.ones(8, 1)
    targets = torch.stack([x[:, 0], x[:, 0], torch.tensor([1.0, -1.0] * 4)], dim=1)
    gain = secondary_gains(
        x, targets, 4, lambda x, y, n, rows: fit_coefficients(x, y, n, 0.1)
    )
    torch.testing.assert_close(gain, torch.tensor([1.0, 1.0, 0.0]))
    with pytest.raises(IneligibleFit):
        secondary_gains(x, targets, 1, None)
    stats = {
        i: writer_geometry(
            torch.eye(2),
            torch.diag(torch.tensor([i * 1.0, 0.0])),
            torch.eye(2),
            torch.eye(2),
            torch.eye(2),
        )
        for i in (1, 2)
    }
    assert stats[1]["stable_rank"] == pytest.approx(1.0)
    amounts = balanced_amounts({1: 1.0, 2: 1.0}, stats)
    assert amounts[1] == pytest.approx(2 * amounts[2])
    assert sum(v * v for v in amounts.values()) == pytest.approx(2.0)
    with pytest.raises(IneligibleFit):
        balanced_amounts(
            {1: 1.0}, {1: {"relative_displacement": 0.0, "relative_update": 1.0}}
        )


@pytest.mark.parametrize("streams", [False, True])
@pytest.mark.parametrize("encoded", [False, True])
def test_measured_replay(streams, encoded):
    from lucid2.modifiers.shared_subspace_steering.engine import Session

    torch.manual_seed(17)
    session = Session.__new__(Session)
    session.injection = {}
    session.original = {}
    session.codec = None
    session.good = range(6)
    session.g = {i: torch.randn(6, 4) for i in range(2)}
    session.b = {i: torch.randn(6, 4) for i in range(2)}
    session.x = {(i, 0): torch.randn(12, 5) for i in range(2)}
    session.writers = {i: [torch.nn.Linear(5, 4, bias=False)] for i in range(2)}
    if encoded:
        session.local = SimpleNamespace(
            model=torch.nn.ModuleList([ws[0] for ws in session.writers.values()])
        )
        session.codec = SimpleNamespace(edited={})
        for group in session.writers.values():
            group[0].s3_project = lambda w: w.bfloat16().float()
    stock = [v[0].weight.detach().clone() for v in session.writers.values()]
    p = {
        "source": 0,
        "fit": "regression",
        "writers": [[0, 0], [1, 0]],
        "center": 0,
        "edge": 1.0,
        "decay": 1.0,
        "rank": 2,
        "ridge": 1.0,
        "strength": 1.0,
        "normalize": True,
        "independent": True,
    }
    if streams:
        session.injection = {i: torch.randn(12, 3) for i in range(2)}
        session.retention = None
        session.g = {i: torch.randn(6, 3, 4) for i in range(2)}
        session.b = {i: torch.randn(6, 3, 4) for i in range(2)}
        session.guards = {key: torch.randn_like(x) for key, x in session.x.items()}
        p.update(guard=True, input_fit="displacement", preservation="balanced")
    if encoded:
        with pytest.raises(ValueError, match="storage projection"):
            session.apply(p)
        assert not session.original and not session.codec.edited
        session.codec.project_refinement = lambda writer, target: writer.s3_project(target)
    a = session.apply(p)
    assert a and all("stable_rank" in v for v in session.writer_stats.values())
    session.restore()
    assert all(
        torch.equal(session.writers[i][0].weight, w) for i, w in enumerate(stock)
    )
    assert a == session.apply(p)
    session.restore()

    if streams and not encoded:
        session.guards[0, 0].normal_()
        warm = session.apply(p)
        session.restore()
        session._fit_versions = {}
        assert session.apply(p) == warm
        session.restore()


def test_kernel_fallback():
    from lucid2.modifiers.shared_subspace_steering.fast_decode import dispatch

    def unsupported(*args):
        return None

    wrapped = dispatch(lambda *a, **kw: "reference", unsupported)
    assert wrapped(1, 2, 3, 4, 5, 6, True, True) == "reference"
    wrapped = dispatch(lambda *a, **kw: "reference", lambda *a: "accelerated")
    assert wrapped(1, 2, 3, 4, 5, 6, True, True) == "accelerated"
    assert wrapped(1, 2, 3, 4, 5, 6, False, True) == "reference"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize(
    "batch,keys,values,dtype,steps",
    [
        (8, 16, 32, torch.bfloat16, 250),
        (1, 16, 32, torch.bfloat16, 16),
        (2, 2, 4, torch.float16, 16),
        (3, 4, 4, torch.float32, 16),
    ],
)
@torch.no_grad()
def test_cached_delta_steps(batch, keys, values, dtype, steps):
    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering.delta_kernel import decode

    # Transformers can redirect its torch reference to installed FLA kernels.
    def reference(q, k, v, g, beta, state):
        def normalize(x):
            x = x[:, 0].repeat_interleave(values // keys, dim=1).float()
            return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)

        query = normalize(q) / (q.size(-1) ** 0.5)
        key = normalize(k).unsqueeze(-1)
        state = state * g[:, 0, :, None, None].exp()
        error = v[:, 0].float() - (state * key).sum(-2)
        state = state + key * (error * beta[:, 0, :, None].float()).unsqueeze(-2)
        return (state * query.unsqueeze(-1)).sum(-2).unsqueeze(1).to(q.dtype), state

    torch.manual_seed(43)
    state = torch.randn(batch, values, 128, 128, device="cuda")
    expected = state.clone()
    for step in range(steps):
        packed = torch.randn(
            batch, 1, 2 * keys + values, 128, device="cuda", dtype=dtype
        )
        q, k, v = packed.split([keys, keys, values], dim=2)
        g = -torch.rand(batch, 1, values, device="cuda")
        b = torch.randn_like(g, dtype=dtype).sigmoid()
        assert decode(q, k, v, g, b, None) is None
        old = state.clone()
        out, new = decode(q, k, v, g, b, state)
        assert torch.equal(state, old)
        state = new
        ref, expected = reference(q, k, v, g, b, expected)
        assert torch.equal(state.view(torch.int32), expected.view(torch.int32)), step
        assert torch.equal(out.view(torch.uint8), ref.view(torch.uint8)), step


def test_streaming_loader_cleanup(tmp_path, monkeypatch):
    core = pytest.importorskip("transformers.core_model_loading")
    from concurrent.futures import ThreadPoolExecutor

    from lucid2.modifiers.shared_subspace_steering.ngram import (
        load_sharded,
        split_table,
    )

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("HF_DEACTIVATE_ASYNC_LOAD", raising=False)
    index = tmp_path / "model.safetensors.index.json"
    assert not split_table(tmp_path)
    index.write_text('{"weight_map":{"layers.1.ngram_embedding.shard_0.weight":"a"}}')
    assert split_table(tmp_path)
    original = core.Concatenate.convert
    x = torch.arange(16).view(8, 2)

    def load(path, **kw):
        assert core.is_env_variable_true("HF_DEACTIVATE_ASYNC_LOAD")
        with ThreadPoolExecutor(1) as pool:
            assert not pool.submit(
                core.is_env_variable_true, "HF_DEACTIVATE_ASYNC_LOAD"
            ).result()
        op = core.Concatenate(dim=0, num_shards_attribute="split_ngram_parts")
        table = op.convert({"x": [x[:4], x[4:]]}, ["x"], ["w"])["w"]
        if kw.get("fail"):
            raise ValueError("aborted")
        return table

    loader = SimpleNamespace(from_pretrained=load)
    assert torch.equal(x, load_sharded(loader, tmp_path, {}))
    with pytest.raises(ValueError, match="aborted"):
        load_sharded(loader, tmp_path, {"fail": True})
    assert core.Concatenate.convert is original
    assert not list(tmp_path.rglob("*.partial"))


def test_default_decode_dispatch(monkeypatch):
    import sys
    from lucid2.modifiers.shared_subspace_steering import fast_decode, properties

    def forward():
        pass

    layer = SimpleNamespace(head_k_dim=128, head_v_dim=128, forward=forward)
    model = SimpleNamespace(modules=lambda: [layer])
    monkeypatch.setattr(properties, "fused_delta_writer", lambda layer: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.delenv("LUCID2_TRITON_DECODE", raising=False)
    module = sys.modules[__name__]
    key = "torch_recurrent_gated_delta_rule"

    def reference(
        query,
        key,
        value,
        g,
        beta,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=False,
        **kwargs,
    ):
        return "reference"

    monkeypatch.setattr(module, key, reference, raising=False)
    import torch.utils._triton as support

    monkeypatch.setattr(support, "has_triton", lambda: True)
    assert not fast_decode.backends(SimpleNamespace())

    # A positive capability probe alone does not guarantee importable kernels.
    package = properties.__package__
    monkeypatch.setitem(sys.modules, f"{package}.delta_kernel", None)
    assert not fast_decode.backends(model)
    assert getattr(module, key) is reference

    # Stub the entire optional import boundary, including modules that this
    # particular layer never calls. The release environment has no Triton.
    def unsupported(*args):
        return None

    kernels = {
        "gated_norm": SimpleNamespace(),
        "group_norm": SimpleNamespace(),
        "row_norm": SimpleNamespace(),
        "capped_gate": SimpleNamespace(),
        "head_clip": SimpleNamespace(),
        "grouped_experts": SimpleNamespace(),
        "stream_mix": SimpleNamespace(),
        "conv_step": SimpleNamespace(
            float_prefill=unsupported, matches_prefill=unsupported,
            step=unsupported, float_step=unsupported, matches_update=unsupported
        ),
        "delta_kernel": SimpleNamespace(decode=lambda *args: "kernel"),
        "gated_delta": SimpleNamespace(decode=unsupported, prefill=unsupported),
        "sparse_mask": SimpleNamespace(mask=unsupported),
        "sparse_selection": SimpleNamespace(select=unsupported),
    }
    for name, stub in kernels.items():
        monkeypatch.setitem(sys.modules, f"{package}.{name}", stub)
        monkeypatch.setattr(sys.modules[package], name, stub, raising=False)

    def changed(
        query,
        key,
        value,
        g,
        beta,
        initial_state=None,
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
        **kwargs,
    ):
        return output_final_state

    monkeypatch.setattr(module, key, changed)
    with fast_decode.accelerated(fast_decode.backends(model)):
        assert getattr(module, key)(1, 2, 3, 4, 5) is True
    monkeypatch.setattr(module, key, reference)
    targets = fast_decode.backends(model)
    assert targets
    with fast_decode.accelerated(targets):
        assert getattr(module, key)(1, 2, 3, 4, 5, 6, True, True) == "kernel"
        assert getattr(module, key)(1, 2, 3, 4, 5, 6, False, True) == "reference"
    assert getattr(module, key) is reference
    with monkeypatch.context() as patch:
        patch.setattr(fast_decode, "flash_kernels", lambda device: ("test", None, reference))
        patch.setattr(fast_decode, "flash_step", lambda fn, *args: "flash")
        targets = fast_decode.backends(model)
        assert dict(targets)[module, key].fla_version == "test"
        with fast_decode.accelerated(targets):
            assert getattr(module, key)(1, 2, 3, 4, 5, 6, True, True) == "flash"
        assert getattr(module, key) is reference
    monkeypatch.setenv("LUCID2_TRITON_DECODE", "0")
    assert not fast_decode.backends(model)
    monkeypatch.delenv("LUCID2_TRITON_DECODE")
    monkeypatch.setattr(support, "has_triton", lambda: False)
    assert not fast_decode.backends(model)


def test_kernel_dispatch_respects_different_argument_defaults():
    from lucid2.modifiers.shared_subspace_steering.fast_decode import compatible

    def original(scores, include_tail=False):
        return scores if not include_tail else scores + 1

    def kernel(scores, include_tail=True):
        return scores if not include_tail else scores + 1

    assert not compatible(original, kernel)
    assert not compatible(torch.add, kernel)


def test_forward_probe_cannot_override_different_defaults():
    from lucid2.modifiers.shared_subspace_steering.fast_decode import check_forward

    class Layer(torch.nn.Module):
        def forward(self, x, factor=2):
            return x * factor

    def kernel(layer, x, factor=1):
        return x * factor

    layer = Layer()
    targets = {}
    x = torch.ones(2)
    check_forward(targets, layer, (x, 3), kernel)
    selected = targets.get((layer, "forward"), layer.forward)
    assert torch.equal(selected(x), layer(x))


@pytest.mark.parametrize(
    "geometry", ["translation", "quantile", "excess", "covariance"]
)
def test_stream_transport_preserves_stream_identity(geometry):
    from lucid2.modifiers.shared_subspace_steering.geometry import transport_targets
    from lucid2.modifiers.shared_subspace_steering.streams import stream_targets

    rng = torch.Generator().manual_seed(12)
    good = torch.randn(5, 2, 4, generator=rng)
    bad = torch.randn(7, 2, 4, generator=rng)
    mix = torch.tensor([[1.0, 0.0]]).expand(12, -1)
    basis, targets = stream_targets(
        {0: good}, {0: bad}, {0: mix}, 0, [0], 2, geometry=geometry
    )
    expected = transport_targets(good[:, 0] @ basis, bad[:, 0] @ basis, geometry)
    torch.testing.assert_close(targets[0][5:], expected * (1.1 / 1.2))
    assert not targets[0][:5].count_nonzero()


@pytest.mark.skipif(not hasattr(os, "preadv"), reason="requires positional reads")
def test_sharded_embedding_reads_only_requested_rows(tmp_path, monkeypatch):
    core = pytest.importorskip("transformers.core_model_loading")
    from lucid2.modifiers.shared_subspace_steering.ngram import load_sharded

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    weights = torch.arange(32 * 128).reshape(32, 128).bfloat16()

    def load(path, **kwargs):
        op = core.Concatenate(dim=0, num_shards_attribute="split_ngram_parts")
        table = op.convert({"x": list(weights.chunk(2))}, ["x"], ["w"])["w"]
        return torch.nn.Embedding.from_pretrained(table)

    layer = load_sharded(SimpleNamespace(from_pretrained=load), tmp_path, {}).eval()
    assert not list(tmp_path.rglob("*.partial"))
    ids = torch.tensor([[31, 0, 3], [2, 2, 3]]).T
    calls = []
    original = os.preadv

    def read(fd, buffers, offset):
        calls.append(offset)
        return original(fd, buffers, offset)

    monkeypatch.setattr(os, "preadv", read)
    assert torch.equal(layer(ids), weights[ids])
    assert set(calls) == {i * 256 for i in (0, 2, 3, 31)}
    assert torch.equal(layer(ids.int()), weights[ids])
    assert layer(ids[:0]).shape == (0, 2, 128)
    with pytest.raises(IndexError):
        layer(torch.tensor([-1]))
    with pytest.raises(IndexError):
        layer(torch.tensor([32]))
    layer.weight[2].zero_()
    assert not layer(torch.tensor([2])).any()
    layer.weight = torch.nn.Parameter(weights.clone())
    assert torch.equal(layer(ids), weights[ids])


@pytest.mark.skipif(not hasattr(os, "preadv"), reason="requires positional reads")
def test_sharded_embedding_actual_transformers_reload(tmp_path, monkeypatch):
    hf = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    from safetensors.torch import load_file
    from lucid2.modifiers.shared_subspace_steering.ngram import load_sharded

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    config = hf.Qwen4MoeTextConfig(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=6,
        layer_types=["linear_attention"],
        hc_count=4,
        hc_lowrank=8,
        ple_layer_ids=[1],
        ple_embed_dim=32,
        ngram_vocab_size_base=101,
        split_ngram_parts=2,
        eos_token_id=2,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        indexer_head_dim=16,
        indexer_num_heads=2,
        pad_token_id=0,
    )
    model = hf.Qwen4MoeForCausalLM(config).bfloat16().eval()
    model.save_pretrained(tmp_path)
    stock = load_file(tmp_path / "model.safetensors")
    keys = [k for k in stock if "ngram_embedding.shard_" in k]
    assert len(keys) == 2
    ids = torch.tensor([[0, 1, 3, 77]])
    expected = model.model.layers[0].ple.ple_embedding.ngram_embedding(ids)
    options = dict(device_map="cpu", dtype=torch.bfloat16, use_kernels=False)
    for source in (tmp_path, tmp_path / "export"):
        loaded = load_sharded(hf.Qwen4MoeForCausalLM, source, options)
        layer = loaded.model.layers[0].ple.ple_embedding.ngram_embedding
        assert "forward" in vars(layer)
        with torch.inference_mode():
            assert torch.equal(layer(ids), expected)
        if source == tmp_path:
            loaded.save_pretrained(tmp_path / "export")
            exported = load_file(tmp_path / "export/model.safetensors")
            for key in keys:
                assert torch.equal(
                    stock[key].view(torch.uint8), exported[key].view(torch.uint8)
                )


def test_sequential_stream_fit(monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import engine

    s = engine.Session.__new__(engine.Session)
    s.original, s.codec, s.retention = {}, None, None
    s.sequential = True
    s.good, s.bad = [""] * 2, [""] * 2
    s.system, s.local = "", None
    s.writers = {i: [torch.nn.Linear(1, 1, bias=False)] for i in range(2)}
    s.injection = {i: torch.ones(4, 1) for i in range(2)}
    s.x = {(i, 0): torch.tensor([[0.0], [0.0], [1.0], [1.0]]) for i in range(2)}
    s.g = {i: torch.ones(2, 1, 1) for i in range(2)}
    s.b = {i: torch.zeros(2, 1, 1) for i in range(2)}
    p = {
        "fit": "regression",
        "source": 1,
        "writers": [[0, 0], [1, 0]],
        "sequential": True,
        "rank": 1,
        "strength": 2.0,
        "ridge": 1.0,
        "preservation": "balanced",
    }
    stock = [s.writers[i][0].weight.detach().clone() for i in range(2)]

    displacement = 1.0

    def live(*args, **kw):
        assert not torch.equal(stock[0], s.writers[0][0].weight)
        # Earlier writes reverse the next input and close half the requested gap.
        return (
            {1: torch.full((4, 1, 1), displacement)},
            {(1, 0): -s.x[1, 0]},
            {},
            {1: torch.ones(4, 1)},
        )

    monkeypatch.setattr(engine, "capture", live)
    digest = s.apply(p)
    assert s.writers[1][0].weight < stock[1]
    assert s.writer_stats["1.0"]["remaining_fraction"] == pytest.approx(0.5)
    s.restore()
    assert s.apply(p) == digest
    s.restore()
    with pytest.raises(ValueError, match="sequential"):
        s.apply(dict(p, writers=p["writers"][::-1]))
    displacement = 2.0
    assert s.apply(p)
    assert torch.equal(s.writers[1][0].weight, stock[1])
    s.restore()

    def fail(*args, **kwargs):
        raise RuntimeError("capture failed")

    monkeypatch.setattr(engine, "capture", fail)
    with pytest.raises(RuntimeError, match="capture failed"):
        s.apply(p)
    assert not s.original
    assert all(torch.equal(s.writers[i][0].weight, w) for i, w in enumerate(stock))


def test_sequential_proposals_require_capability_and_multiple_writers():
    from lucid2.search.sampler import proposals

    def draws(size, enabled):
        plan = [
            {
                "fit": "regression",
                "source": 1,
                "location": 0,
                "rank": 1,
                "writers": [[i, 0] for i in range(size)],
            }
        ]
        return list(
            proposals(plan, [], 19, parallel=True, measured=True, sequential=enabled)
        )

    assert {p["sequential"] for p in draws(2, True)} == {False, True}
    assert all("sequential" not in p for p in draws(1, True) + draws(2, False))


@pytest.mark.parametrize("options", [{"use_cache": True}, {}])
def test_recurrent_fallback_preserves_beta_keyword(options):
    from lucid2.modifiers.shared_subspace_steering.fast_decode import dispatch

    # A Transformers wrapper can forward to a kernel with extra decay slots.
    def backend(q, k, v, g=None, gk=None, gv=None, beta=None, **kwargs):
        return g, gk, gv, beta

    run = dispatch(backend, lambda *args: None)
    assert run(
        1, 2, 3, g=4, beta=5, initial_state=6,
        output_final_state=True, use_qk_l2norm_in_kernel=True, **options,
    ) == (4, None, None, 5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@torch.no_grad()
@pytest.mark.parametrize("dtype,width,values", [
    ("bfloat16", 64, 128), ("float16", 32, 48), ("bfloat16", 128, 64)
])
def test_flash_delta_cache(dtype, width, values):
    pytest.importorskip("fla.ops.gated_delta_rule")
    from lucid2.modifiers.shared_subspace_steering import fast_decode as fast

    kernels = fast.flash_kernels(torch.device("cuda"))
    if not kernels:
        pytest.skip("requires compatible CUDA or ROCm with FLA")
    _, chunk, step = kernels
    def unexpected(*args, **kwargs):
        pytest.fail("unexpected fallback")

    prefill = fast.dispatch_prefill(unexpected, unexpected, chunk)
    decode = fast.dispatch(
        lambda *a, **kw: pytest.fail("fallback"),
        lambda *args: fast.flash_step(step, *args),
    )
    torch.manual_seed(41)
    state = None
    for n, run, fn in [(65, prefill, chunk), (1, decode, step)]:
        q, k = torch.randn(2, 2, n, 2, width, device="cuda", dtype=getattr(torch, dtype))
        v = torch.randn(2, n, 4, values, device="cuda", dtype=q.dtype)
        g = -torch.rand(2, n, 4, device="cuda")
        beta = torch.rand_like(g).to(q)
        opts = dict(initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True)
        old = None if state is None else state.clone()
        expected, cache = fn(q, k, v, g=g, beta=beta, **opts)
        out, new = run(q, k, v, g, beta, **opts)
        views = (torch._neg_view(-x) for x in (q, k, v, g, beta))
        initial = None if state is None else torch._neg_view(-state)
        actual, updated = run(*views, **dict(opts, initial_state=initial))
        assert torch.equal(actual, out) and torch.equal(updated, new)
        if old is not None:
            assert torch.equal(state, old)
        assert new.shape == (2, 4, width, values) and new.dtype == torch.float32
        assert torch.equal(new, cache) and torch.equal(out, expected)

        # Independent FP32 recurrence checks grouped heads and cache orientation.
        ref = torch.zeros_like(new) if old is None else old
        outputs = []
        q, k = [
            (x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt()).repeat_interleave(2, 2)
            for x in (q.float(), k.float())
        ]
        for i in range(n):
            ref = ref * g[:, i, :, None, None].exp()
            key = k[:, i, :, :, None]
            error = v[:, i].float() - (ref * key).sum(-2)
            ref = ref + key * (error * beta[:, i, :, None]).unsqueeze(-2)
            outputs.append((ref * q[:, i, :, :, None]).sum(-2) / width**0.5)
        for actual, target in ((new, ref), (out.float(), torch.stack(outputs, 1))):
            assert (actual - target).norm() < 0.01 * target.norm()
        state = new


def test_optional_flash_import(monkeypatch):
    import sys
    from types import SimpleNamespace
    from lucid2.modifiers.shared_subspace_steering.fast_decode import flash_kernels

    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 0))
    device = torch.device("cuda")
    monkeypatch.setitem(sys.modules, "fla", None)
    assert not flash_kernels(device)
    monkeypatch.setitem(sys.modules, "fla", SimpleNamespace(__version__="test"))

    def kernel(q, k, v, g, beta, initial_state, output_final_state,
               use_qk_l2norm_in_kernel, state_v_first):
        pass

    ops = SimpleNamespace(chunk_gated_delta_rule=kernel,
                          fused_recurrent_gated_delta_rule=lambda q, k, v: None)
    monkeypatch.setitem(sys.modules, "fla.ops.gated_delta_rule", ops)
    assert not flash_kernels(device)
    ops.fused_recurrent_gated_delta_rule = kernel
    assert flash_kernels(device) == ("test", kernel, kernel)

    # HIP exposes CUDA-style device APIs, but CUDA architecture numbers
    # do not describe its kernel support.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (7, 0))
    assert not flash_kernels(device)
    monkeypatch.setattr(torch.version, "hip", "test")
    backend = SimpleNamespace(IS_AMD=False)
    monkeypatch.setitem(sys.modules, "fla.utils", backend)
    assert not flash_kernels(device)
    backend.IS_AMD = True
    assert flash_kernels(device) == ("test", kernel, kernel)
    assert not flash_kernels(torch.device("cpu"))
