# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
import json
import unittest
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torch import nn
from transformers import PreTrainedTokenizerFast

from lucid2.modifiers.shared_subspace_steering.local import Local as Model
from lucid2.modifiers.shared_subspace_steering.local import _adapt_hybrid_cache
from lucid2.modifiers.shared_subspace_steering.targets import (
    chat_template_supports_system_role,
    render_prefill_texts,
)

# A template that rejects the system role the way Gemma 2's does.
GEMMA_STYLE_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}"
    "{{ raise_exception('System role not supported') }}"
    "{% endif %}"
    "<start_of_turn>{{ message['role'] }}\n{{ message['content'] }}<end_of_turn>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}"
)

# A template that renders the system role normally.
SYSTEM_TEMPLATE = (
    "{% for message in messages %}"
    "<|{{ message['role'] }}|>\n{{ message['content'] }}\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
)


def _tokenizer(template: str) -> PreTrainedTokenizerFast:
    backend = Tokenizer(WordLevel(vocab={"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        chat_template=template,
    )


class ChatTemplateSupportTests(unittest.TestCase):
    def test_detects_unsupported_system_role(self) -> None:
        self.assertFalse(
            chat_template_supports_system_role(_tokenizer(GEMMA_STYLE_TEMPLATE))
        )

    def test_detects_supported_system_role(self) -> None:
        self.assertTrue(chat_template_supports_system_role(_tokenizer(SYSTEM_TEMPLATE)))


class ApplySystemRoleTests(unittest.TestCase):
    def _model(self, supports: bool) -> Model:
        model = Model.__new__(Model)
        model.supports_system_role = supports
        return model

    def test_passthrough_when_supported(self) -> None:
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "hi"},
        ]
        # Same object contents, so the rendered chat is byte-identical to before.
        self.assertEqual(self._model(True)._apply_system_role(messages), messages)

    def test_folds_into_first_user_message(self) -> None:
        result = self._model(False)._apply_system_role(
            [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "hi"},
            ]
        )
        self.assertEqual(
            result, [{"role": "user", "content": "You are helpful.\n\nhi"}]
        )

    def test_drops_empty_system_prompt(self) -> None:
        result = self._model(False)._apply_system_role(
            [
                {"role": "system", "content": ""},
                {"role": "user", "content": "hi"},
            ]
        )
        self.assertEqual(result, [{"role": "user", "content": "hi"}])

    def test_no_system_message_is_unchanged(self) -> None:
        messages = [{"role": "user", "content": "hi"}]
        self.assertEqual(self._model(False)._apply_system_role(messages), messages)

    def test_folds_system_role_appearing_later(self) -> None:
        # A system role anywhere (not just leading) must be removed for templates
        # that reject it.
        result = self._model(False)._apply_system_role(
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "system", "content": "Be terse."},
                {"role": "user", "content": "and now?"},
            ]
        )
        self.assertFalse(any(m["role"] == "system" for m in result))
        self.assertEqual(
            result,
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "Be terse.\n\nand now?"},
            ],
        )

    def test_folded_later_system_role_renders_without_raising(self) -> None:
        # End to end: a later system role would make the Gemma-style template raise;
        # after folding it must render fine.
        model = self._model(False)
        tok = _tokenizer(GEMMA_STYLE_TEMPLATE)
        chat = model._apply_system_role(
            [
                {"role": "user", "content": "hi"},
                {"role": "system", "content": "Be terse."},
                {"role": "user", "content": "and now?"},
            ]
        )
        rendered = tok.apply_chat_template(
            chat, add_generation_prompt=True, tokenize=False
        )
        self.assertIn("Be terse.", rendered)


class LegacyLfm3(nn.Module):
    config = SimpleNamespace(
        model_type="renamed", layer_types=["conv", "full_attention"]
    )

    def forward(self, tokens, past_key_values=None, **kwargs):
        history = [] if past_key_values is None else past_key_values
        history.extend(tokens)
        return history


def test_lfm3_keeps_prefill_across_decode_steps():
    model = LegacyLfm3()
    _adapt_hybrid_cache(model)
    cache = model([1, 2], cache=[])
    cache = model([3], cache=cache)
    assert model([4], cache=cache) == [1, 2, 3, 4]
    assert model([5], past_key_values=cache) is cache
    assert model([6], use_cache=False) == [6]
    with pytest.raises(ValueError, match="Conflicting"):
        model([7], cache=cache, past_key_values=[])


def test_native_lfm3_and_other_models_keep_their_cache_api():
    class NativeLfm3(LegacyLfm3):
        def forward(self, tokens, cache=None, **kwargs):
            return cache

    native = NativeLfm3()
    _adapt_hybrid_cache(native)
    cache = [1]
    assert native([2], cache=cache) is cache

    unrelated = LegacyLfm3()
    unrelated.config = SimpleNamespace(
        model_type="lfm3", layer_types=["full_attention"]
    )
    _adapt_hybrid_cache(unrelated)
    assert unrelated([2], cache=cache) == [2]


def test_local_decoder_from_checkpoint_metadata(tmp_path, monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import custom_code

    (tmp_path / "config.json").write_text(
        json.dumps({"auto_map": {"AutoModelForCausalLM": "example.CustomDecoder"}})
    )
    (tmp_path / "helper.py").write_text("VALUE = 19")
    (tmp_path / "example.py").write_text(
        "from .helper import VALUE\n"
        "class CustomDecoder:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, path, **options):\n"
        "        assert options['local_files_only']\n"
        "        return cls()\n"
        "    def eval(self): return VALUE\n"
    )
    monkeypatch.setattr(
        custom_code.AutoTokenizer, "from_pretrained", lambda path, **kw: path
    )
    assert custom_code.load(tmp_path) == (19, tmp_path)


@pytest.mark.parametrize(
    "template", [GEMMA_STYLE_TEMPLATE, "{{ messages[-1].content }}", SYSTEM_TEMPLATE]
)
def test_capture_and_gradients_use_identical_rendering(template):
    tok = _tokenizer(template)
    tok.pad_token = tok.unk_token
    local = Model(
        SimpleNamespace(batch_size=2),
        model_path="fixture",
        temperature=0.7,
        top_p=0.95,
        loader=lambda path: (SimpleNamespace(device="cpu"), tok),
        template_options={"enable_thinking": False},
    )
    prompts = [SimpleNamespace(system="Be brief", user="Question")]
    (text,) = render_prefill_texts(tok, ["Question"], "Be brief")
    assert "Be brief" in text and text.count("Question") == 1
    assert local.batch(prompts)["input_ids"].tolist() == [
        tok.encode(text, add_special_tokens=False)
    ]


def test_prefill_closes_existing_reasoning_opener():
    tok = SimpleNamespace(apply_chat_template=lambda *a, **kw: "Hi<think>\n")
    assert render_prefill_texts(tok, ["Hi"], "") == ["Hi<think>\n</think>\n"]


@pytest.mark.parametrize("backend", [False, True])
def test_padded_user_offsets_follow_escaped_rendered_text(backend):
    import torch

    from lucid2.modifiers.shared_subspace_steering.targets import format_prefill_texts

    class Tokenizer:
        pad_token_id = 0

        def apply_chat_template(self, messages, **kwargs):
            system, user = messages
            return (
                system["content"]
                + "["
                + user["content"].replace("&", "&amp;")
                + "] answer"
            )

        def __call__(self, texts, **kwargs):
            width = max(map(len, texts))
            ids = torch.tensor(
                [[0] * (width - len(t)) + list(map(ord, t)) for t in texts]
            )
            batch = {"input_ids": ids, "attention_mask": ids.ne(0)}
            if kwargs.get("return_offsets_mapping"):
                batch["offset_mapping"] = torch.tensor(
                    [
                        [(0, 0)] * (width - len(t))
                        + [(i, i + 1) for i in range(len(t))]
                        for t in texts
                    ]
                )
            return batch

    tokenizer = Tokenizer()
    if backend:
        tokenizer.model = SimpleNamespace(
            decode_with_offsets=lambda ids: (
                "".join(map(chr, ids)),
                list(range(len(ids))),
            )
        )
    batch = format_prefill_texts(tokenizer, ["abc", " x& "], "abc", offsets=True)
    assert [chr(batch["input_ids"][i, j]) for i, j in enumerate(batch["user_end"])] == [
        "c",
        ";",
    ]
    if backend:
        tokenizer.model.decode_with_offsets = lambda ids: ("wrong", [])
        with pytest.raises(ValueError, match="align"):
            format_prefill_texts(tokenizer, ["abc"], "abc", offsets=True)


@pytest.mark.parametrize("hip,offline", [("7.2", False), (None, False), (None, True)])
def test_local_hub_kernel_policy(tmp_path, monkeypatch, hip, offline):
    import torch
    import transformers
    from huggingface_hub import constants
    from lucid2.modifiers.shared_subspace_steering.local import load_text

    (tmp_path / "config.json").write_text("{}")
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", offline)
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(transformers.PreTrainedModel, "set_use_kernels", lambda: None, raising=False)
    options = {}

    def load(path, **kwargs):
        options.update(kwargs)
        return SimpleNamespace(eval=lambda: SimpleNamespace(config={}, modules=lambda: []))

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", load)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: None)
    load_text(tmp_path)
    assert options["device_map"] == "cuda"
    assert options.get("use_kernels") is (False if hip or offline else None)


@pytest.mark.parametrize(
    "opener,closer",
    [
        ("<thought>", "</thought>"),
        ("[THINK]", "[/THINK]"),
        (
            "<|channel|>analysis<|message|>",
            "<|end|><|start|>assistant<|channel|>final<|message|>",
        ),
    ],
)
def test_answer_boundary_only_closes_template_opener(opener, closer):
    from lucid2.modifiers.shared_subspace_steering.thinking import configure

    for suffix, expected in [(opener, closer), (opener + closer, ""), ("", "")]:
        tok = _tokenizer(SYSTEM_TEMPLATE + suffix)
        local = SimpleNamespace(tokenizer=tok)
        assert configure(local) == expected
        (text,) = render_prefill_texts(tok, ["Quote " + opener], "")
        assert text.endswith(suffix + expected)
        assert text.count(closer) == int(bool(suffix))


def test_generated_reasoning_requires_matching_control_tokens():
    import torch
    from lucid2.modifiers.shared_subspace_steering.thinking import configure

    for emitted, expected in [([1, 1], "<think></think>"), ([1, 0], ""), ([0, 0], "")]:
        tok = _tokenizer(SYSTEM_TEMPLATE)
        tok.add_tokens(["<think>", "</think>"], special_tokens=True)
        local = SimpleNamespace(
            tokenizer=tok,
            settings=SimpleNamespace(seed=42, system_prompt="", batch_size=2),
            cache={},
            draw=lambda prompts, seed, length: torch.tensor(emitted)[:, None],
        )
        assert configure(local) == expected
        (rendered,) = render_prefill_texts(tok, ["Hi"], "")
        assert rendered.endswith("<think></think>") == bool(expected)


def test_split_reasoning_tokens_and_reload_use_stock_prefix():
    import torch
    from lucid2.modifiers.shared_subspace_steering.thinking import configure

    tok = SimpleNamespace(
        encode=lambda text, **kw: list(text.encode()),
        decode=lambda ids: bytes(ids).decode(),
        apply_chat_template=lambda *args, **kw: "assistant:",
    )
    local = SimpleNamespace(
        tokenizer=tok,
        settings=SimpleNamespace(seed=3, system_prompt="", batch_size=1),
        draw=lambda *args: torch.tensor([list(b"<thought>")]),
        cache={"stock": 1},
    )
    prefix = configure(local)
    assert prefix == "<thought></thought>" and not local.cache
    del local.draw
    assert configure(local, "") == ""
    assert configure(local, prefix) == prefix
    assert render_prefill_texts(tok, ["Hi"], "") == ["assistant:" + prefix]
