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
        assert export_lora(s, dest) == dict(rank=2, modules=2)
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
