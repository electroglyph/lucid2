from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
from lucid2.infra.lora import export_lora


def test_unsupported_edit(tmp_path):
    with pytest.raises(ValueError, match="factorization"):
        export_lora(NS(), tmp_path / "lora")


def test_peft_reload(tmp_path):
    peft = pytest.importorskip("peft")
    from transformers import LlamaConfig, LlamaForCausalLM

    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
        )
    ).eval()
    s = NS(local=NS(model=model), original={}, factors={})
    with torch.no_grad():
        for rank, layer in enumerate(model.model.layers, 1):
            w = layer.self_attn.o_proj.weight
            s.original[w] = w.clone()
            a, b = torch.randn(16, rank) * 0.01, torch.randn(rank, 16) * 0.01
            s.factors[w] = (a, b)
            w.addmm_(a, b)
        ids = torch.arange(8)[None]
        expected = model(ids).logits
        dest = tmp_path / "lora"
        assert export_lora(s, dest) == {"rank": 2, "modules": 2}
        for w, orig in s.original.items():
            w.copy_(orig)
        adapter = peft.PeftModel.from_pretrained(model, dest)
        torch.testing.assert_close(adapter(ids).logits, expected)
        torch.testing.assert_close(adapter.merge_and_unload()(ids).logits, expected)


def test_dense_writer_with_frozen_experts(tmp_path):
    model = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False))
    model[0].s3_project = lambda x: x
    w = model[0].weight
    a, b = torch.ones(4, 1), torch.ones(1, 4)
    session = NS(
        local=NS(model=model),
        codec=NS(formats={"0": "packed"}),
        factors={w: (a, b)},
        original={w: w.detach().clone()},
    )
    with torch.no_grad():
        w.addmm_(a, b)
    with pytest.raises(ValueError, match="unencoded"):
        export_lora(session, tmp_path / "adapter")
    session.codec.formats["0"] = "dense"
    assert export_lora(session, tmp_path / "adapter")["rank"] == 1


def test_adapter_requires_matching_weights_and_factors(tmp_path):
    model = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False))
    w = model[0].weight
    s = NS(
        local=NS(model=torch.nn.Identity()),
        original={w: w.detach().clone()},
        factors={w: (torch.ones(2, 1), torch.ones(1, 2))},
    )
    dest = tmp_path / "bad"
    with pytest.raises(ValueError, match="map every"):
        export_lora(s, dest)
    s.local.model = model
    with pytest.raises(ValueError, match="tolerance"):
        export_lora(s, dest)
    s.factors[w] = (torch.ones(2, 1), torch.ones(2, 2))
    with pytest.raises(ValueError, match="dimensions"):
        export_lora(s, dest)
    assert not dest.exists()


def _adapter_case(*, native=False):
    model = torch.nn.Sequential(torch.nn.Linear(3, 2, bias=False))
    storage = torch.zeros(12)
    w = model[0].weight = torch.nn.Parameter(storage[:6].view(2, 3))
    if native:
        model.s3_native_adapter = True
        model[0].native_key = "layers.0.output.weight"
    a = torch.tensor([[1.0], [0.0]])
    b = torch.tensor([[0.5, 0.0, 0.0]])
    session = NS(
        local=NS(model=model),
        original={w: w.detach().clone()},
        factors={w: (a, b)},
    )
    with torch.no_grad():
        w.addmm_(a, b)
    return session, storage, w


@pytest.mark.parametrize("native,buffer", [(False, False), (False, True), (True, True)])
def test_adapter_rejects_overlapping_parameter_and_buffer_views(
    tmp_path, native, buffer
):
    session, storage, w = _adapter_case(native=native)
    model = session.local.model
    alias = storage[1:7]
    if buffer:
        model.register_buffer("alias", alias)
    else:
        model.alias = torch.nn.Parameter(alias)
    dest = tmp_path / "adapter"
    with pytest.raises(ValueError, match="independent"):
        export_lora(session, dest)
    assert not dest.exists()


def test_native_adapter_accepts_disjoint_views_of_one_storage(tmp_path):
    session, storage, w = _adapter_case(native=True)
    session.local.model.other = torch.nn.Parameter(storage[6:])
    dest = tmp_path / "adapter"
    assert export_lora(session, dest)["modules"] == 1
    assert torch.equal(storage[6:], torch.zeros(6))


@pytest.mark.parametrize(
    "error", ["zero_rank", "wrong_rank", "nonfinite", "broadcast", "overflow"]
)
def test_invalid_adapter_never_creates_an_artifact(tmp_path, error):
    session, storage, w = _adapter_case()
    if error == "nonfinite":
        storage[0] = float("inf")
    elif error == "broadcast":
        session.original[w] = torch.zeros(1, 3)
    elif error == "overflow":
        session.original[w].fill_(3e38)
        storage.fill_(3e38)
        session.factors[w] = torch.full((2, 1), 2e38), torch.full((1, 3), 2.0)
    elif error == "zero_rank":
        storage.zero_()
        session.factors[w] = torch.empty(2, 0), torch.empty(0, 3)
    else:
        session.factors[w] = torch.ones(2), torch.ones(1, 3)
    dest = tmp_path / "adapter"
    with pytest.raises(ValueError, match="Nonfinite|dimensions|rank|tolerance"):
        export_lora(session, dest)
    assert not dest.exists()


def test_lora_skips_frozen_weight_properties(tmp_path):
    session, _, _ = _adapter_case()

    class FrozenProjection(torch.nn.Module):
        @property
        def weight(self):
            raise AssertionError("decoded an unrelated inference-only projection")

    session.local.model.frozen = FrozenProjection()
    assert export_lora(session, tmp_path / "adapter")["modules"] == 1


def test_adapter_rejects_overlapping_rows(tmp_path):
    model = torch.nn.Sequential(torch.nn.Linear(3, 2, bias=False))
    w = model[0].weight = torch.nn.Parameter(torch.ones(1, 3).expand(2, 3))
    session = NS(
        local=NS(model=model),
        original={w: torch.zeros_like(w)},
        factors={w: (torch.ones(2, 1), torch.ones(1, 3))},
    )
    with pytest.raises(ValueError, match="independent"):
        export_lora(session, tmp_path / "bad")
