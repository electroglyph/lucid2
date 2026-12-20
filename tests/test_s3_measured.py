from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


def test_compat_template(tmp_path, monkeypatch):
    import transformers

    from lucid2.modifiers.shared_subspace_steering.local import load_text

    (tmp_path / "config.json").write_text("{}")
    compat = tmp_path / "tokenizer-compat"
    compat.mkdir()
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


def test_rank_probe():
    from lucid2.search.schedule import rank_probe

    p = {"fit": "regression", "rank": 4, "writers": [[1, 0]], "strength": 1.0}
    stats = {"1.0": {"stable_rank": 1.1}}
    trial = SimpleNamespace(
        value=0.5, number=0, user_attrs={"parameters": p, "writer_stats": stats}
    )
    assert rank_probe([trial]) == dict(p, rank=1)
    other = SimpleNamespace(
        number=1, value=0.4, user_attrs={"parameters": dict(p, rank=1)}
    )
    assert rank_probe([trial, other]) is None
    losing = SimpleNamespace(
        number=2, value=0.6, user_attrs={"parameters": dict(p, rank=2)}
    )
    assert rank_probe([trial, losing]) is None
    stats["1.0"]["stable_rank"] = 3.0
    assert rank_probe([trial]) is None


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
def test_measured_replay(streams):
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
    a = session.apply(p)
    assert a and all("stable_rank" in v for v in session.writer_stats.values())
    session.restore()
    assert all(
        torch.equal(session.writers[i][0].weight, w) for i, w in enumerate(stock)
    )
    assert a == session.apply(p)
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

    reference = pytest.importorskip(
        "transformers.models.qwen4_moe.modeling_qwen4_moe"
    ).torch_recurrent_gated_delta_rule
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
        ref, expected = reference(
            q,
            k,
            v,
            g,
            b,
            initial_state=expected,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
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
    monkeypatch.setattr(module, key, lambda *a, **kw: "reference", raising=False)
    monkeypatch.setitem(
        sys.modules,
        properties.__package__ + ".delta_kernel",
        SimpleNamespace(decode=lambda *a: "kernel"),
    )
    import torch.utils._triton as support

    monkeypatch.setattr(support, "has_triton", lambda: True)
    assert not fast_decode.backends(SimpleNamespace())
    with fast_decode.accelerated(fast_decode.backends(model)):
        assert getattr(module, key)(1, 2, 3, 4, 5, 6, True, True) == "kernel"
    assert getattr(module, key)() == "reference"
    monkeypatch.setenv("LUCID2_TRITON_DECODE", "0")
    assert not fast_decode.backends(model)
    monkeypatch.delenv("LUCID2_TRITON_DECODE")
    monkeypatch.setattr(support, "has_triton", lambda: False)
    assert not fast_decode.backends(model)
