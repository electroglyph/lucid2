# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from torch import nn

from lucid2.modifiers.shared_subspace_steering.engine import capture, inventory
from lucid2.modifiers.shared_subspace_steering.ridge import dominant_projection
from lucid2.modifiers.shared_subspace_steering.scan import _conv_taps
from lucid2.modifiers.shared_subspace_steering.targets import render_chat
from lucid2.search.schedule import locations


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        wrapper = self.self_attn.o_proj = nn.Module()
        wrapper.gate_proj = nn.Linear(3, 3)
        wrapper.linear = nn.Linear(3, 3, bias=False)
        nn.init.eye_(wrapper.linear.weight)

    def forward(self, x):
        return self.self_attn.o_proj.linear(x) + 1


def test_repeated_capture_preserves_prompt_order_and_last_residual():
    layers = [Block(), Block()]

    def run(rows):
        x = torch.tensor(rows).reshape(-1, 1, 1).expand(-1, 1, 3).float()
        for _ in range(3):
            x = layers[0](x)
        return layers[1](x)

    model = nn.Module()
    local = SimpleNamespace(
        model=model, batch_size=2, get_layers=lambda: layers, get_logits=run
    )
    writers = inventory(layers)
    model.name_or_path = "other"
    assert inventory(layers) == writers
    layers[1] = Block()
    assert inventory(layers)[0] == writers[0] and inventory(layers)[1] != writers[1]
    visits = {}
    planes, x, _, _ = capture(local, inventory(layers), [1, 5, 9], visits=visits)
    assert visits.keys() == {(0, 0)}
    assert visits[0, 0][:, :, 0].tolist() == [[1, 2, 3], [5, 6, 7], [9, 10, 11]]
    assert x[0, 0][:, 0].tolist() == [3, 7, 11]
    assert planes[1][:, 0].tolist() == [5, 9, 13]

    def inconsistent(rows):
        run(rows)
        if len(rows) == 1:
            layers[0](torch.zeros(1, 1, 3))

    local.get_logits = inconsistent
    with pytest.raises(ValueError, match="Inconsistent"):
        capture(local, inventory(layers), [1, 2, 3])


def test_dominant_direction_uses_taps_and_preserves_row_norms():
    module = nn.Module()
    module.conv1d = nn.Conv1d(2, 2, 1, groups=2, bias=False)
    with torch.no_grad():
        module.conv1d.weight[:, 0, 0] = torch.tensor([3.0, -3.0])
    spec = {"taps": _conv_taps(module)}
    w = torch.tensor([[2.0, 1.0], [0.0, 1.0]])
    result = dominant_projection(w, torch.ones(2), spec, 2.0)
    # The strongest generator is (1,-1), so reflection swaps the rows.
    torch.testing.assert_close(
        nn.functional.normalize(result), nn.functional.normalize(w.flip(0))
    )
    torch.testing.assert_close(result.norm(dim=1), w.norm(dim=1))
    module.conv1d = nn.Conv1d(2, 2, 1)
    assert _conv_taps(module) is None


def test_projection_requires_measured_convolution():
    session = SimpleNamespace(
        windows=[(2, [0, 1, 2])], eligible={(1, 0), (2, 0)}, convolutions={(1, 0)}
    )
    choices = [p for p in locations(session) if p["fit"] == "convolution"]
    assert len(choices) == 1 and choices[0]["writers"] == [[1, 0]]
    session.convolutions.clear()
    assert all(p["fit"] != "convolution" for p in locations(session))


def test_reasoning_effort_is_negotiated():
    class Tokenizer:
        chat_template = 'reasoning_effort "none"'

        def apply_chat_template(self, messages, **kwargs):
            return kwargs.get("reasoning_effort", "default")

    tok = Tokenizer()
    assert render_chat(tok, [], enable_thinking=False) == "none"
    assert render_chat(tok, [], enable_thinking=True) == "default"
    assert render_chat(tok, [], enable_thinking=False, reasoning_effort="low") == "low"
    tok.chat_template = "other"
    assert render_chat(tok, [], enable_thinking=False) == "default"


def test_direct_answer_uses_only_template_control_tokens():
    from lucid2.modifiers.shared_subspace_steering.thinking import direct_answer_prefix

    class Tokenizer:
        chat_template = 'reasoning_effort "none" reasoning_content'
        all_special_ids = (1, 2)

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["reasoning_effort"] == "none"
            result = "question"
            if messages[-1]["role"] == "assistant":
                result += "<reply><text>" + messages[-1]["content"]
            return result

        def encode(self, text, **kwargs):
            return [1, 2]

        def decode(self, ids):
            return "<reply><text>"

    tok = Tokenizer()
    assert direct_answer_prefix(tok) == "<reply><text>"
    tok.all_special_ids = [1]
    assert direct_answer_prefix(tok) == ""


@pytest.mark.parametrize("kind", ["parameter", "view", "buffer"])
def test_inventory_rejects_writer_storage_shared_with_nonwriter(kind):
    layers = [Block(), Block()]
    writer = layers[0].self_attn.o_proj.linear.weight
    other = layers[1].self_attn
    if kind == "buffer":
        other.register_buffer("frozen", writer.detach().view(-1))
    else:
        other.q_proj = nn.Linear(3, 3, bias=False)
        other.q_proj.weight = writer if kind == "parameter" else nn.Parameter(writer.T)
    with pytest.raises(ValueError, match="shared"):
        inventory(layers)


def test_branch_probe_rejects_missing_repeat_and_restores_hooks():
    from lucid2.modifiers.shared_subspace_steering import joint
    from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit

    layer = Block()
    calls = iter([2, 1])

    def run(rows):
        x = torch.ones(1, 1, 3)
        for _ in range(next(calls)):
            x = layer(x)
        return x

    local = SimpleNamespace(get_layers=lambda: [layer], get_logits=run)
    with pytest.raises(IneligibleFit, match="Unstable decoder visits"):
        joint.active_paths(local, inventory([layer]), [0])
    assert not any(m._forward_hooks for m in layer.modules())


def test_disjoint_flat_writer_slices_remain_editable():
    layers = [Block(), Block()]
    flat = torch.arange(18.0)
    for block, chunk in zip(layers, flat.chunk(2)):
        block.self_attn.o_proj.linear.weight = nn.Parameter(chunk.view(3, 3))
    writers = inventory(layers)
    with torch.no_grad():
        writers[0][0].weight.zero_()
    assert torch.equal(writers[1][0].weight.flatten(), torch.arange(9., 18.))


def test_inventory_rejects_overlap_across_distinct_storage_handles():
    raw = bytearray(40)
    layer = Block()
    layer.self_attn.o_proj.linear.weight = nn.Parameter(
        torch.frombuffer(raw, dtype=torch.float32, count=9).view(3, 3)
    )
    layer.register_buffer("tail", torch.frombuffer(raw, dtype=torch.float32, offset=32))
    with pytest.raises(ValueError, match="shared"):
        inventory([layer])


class RecipientTemplate:
    chat_template = "reasoning_effort reasoning_content recipient"
    all_special_ids = [3]
    default = "user"
    suffix = ""

    def apply_chat_template(self, messages, **kwargs):
        if "reasoning_effort" in kwargs:
            raise ValueError("Unsupported effort")
        result = "turn<|start|>assistant"
        message = messages[-1]
        if message["role"] == "assistant":
            recipient = message.get("recipient", self.default)
            result += f" to={recipient}<|message|>" + self.suffix + message["content"]
        return result

    def encode(self, text, **kwargs):
        if text == "<|message|>":
            return [3]
        return list(text.encode())

    def decode(self, ids):
        return "<|message|>" if ids == [3] else bytes(ids).decode()


def test_recipient_header_before_calibration_and_in_chat():
    from lucid2.chat import _encode, _modes
    from lucid2.modifiers.shared_subspace_steering.thinking import configure

    tok = RecipientTemplate()
    local = SimpleNamespace(tokenizer=tok, cache={"old": 1})
    messages = [{"role": "user", "content": "turn"}]
    prefix = " to=user<|message|>"
    assert "off" in _modes(local)
    assert tok.decode(_encode(local, messages, "off")).endswith("assistant" + prefix)
    assert tok.decode(_encode(local, messages, "auto")).endswith("assistant")
    assert configure(local) == prefix
    assert not local.cache
    assert render_chat(tok, messages, enable_thinking=False).endswith("assistant" + prefix)
    assert configure(local, "") == ""
    assert render_chat(tok, messages, enable_thinking=False).endswith("assistant")


def test_unverified_recipient_headers_are_ignored():
    from lucid2.modifiers.shared_subspace_steering.thinking import direct_answer_prefix

    tok = RecipientTemplate()
    tok.suffix = "some prose"
    assert direct_answer_prefix(tok) == ""
    tok.suffix = ""
    tok.default = "self"
    assert direct_answer_prefix(tok) == ""
    tok.default = "user"
    tok.all_special_ids = [4]
    assert direct_answer_prefix(tok) == ""


def test_recipient_prefix_only_completes_an_open_header():
    tok = RecipientTemplate()
    tok._lucid2_answer_prefix = " to=user<|message|>"
    tok.apply_chat_template = lambda *args, **kwargs: "already to=user<|message|>"
    assert render_chat(tok, [], enable_thinking=False) == "already to=user<|message|>"
