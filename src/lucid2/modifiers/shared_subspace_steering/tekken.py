# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Tekken chat templates and token conversion for native models."""

import shutil
from pathlib import Path

import torch
from transformers import BatchEncoding


class _Rendered(str):
    """Preserve control-token identities even if user text contains a delimiter."""


class Tokenizer:
    def __init__(self, path, *, prefill_closed_thinking=None):
        from mistral_common.exceptions import InvalidRequestException
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

        self.path = path
        self.chat = MistralTokenizer.from_file(str(path))
        self.codec = self.chat.instruct_tokenizer.tokenizer
        self.pad_token_id = self.codec.pad_id
        self.eos_token_id = self.codec.eos_id
        # Resolve the template before recording the study identity.
        self.reasoning_effort = "low"
        probe = [{"role": "user", "content": "Hello"}]
        try:
            self.chat.encode_chat_completion(
                ChatCompletionRequest(messages=probe, reasoning_effort="low")
            )
        except InvalidRequestException as exc:
            if "reasoning_effort" not in str(exc):
                raise
            self.reasoning_effort = None
        self.chat_template = (
            f"tekken/{self.codec.version}/{self.reasoning_effort or 'default'}"
        )
        if prefill_closed_thinking is None:
            prefill_closed_thinking = all(
                self.codec.is_special(token) for token in ("[THINK]", "[/THINK]")
            )
        self.prefill_closed_thinking = prefill_closed_thinking
        if prefill_closed_thinking:
            self.chat_template += "/closed-thinking"

    def apply_chat_template(self, chats, **kwargs):
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        from mistral_common.exceptions import MistralCommonException

        results = []
        for messages in chats:
            messages = [m for m in messages if m["role"] != "system" or m["content"]]
            if self.prefill_closed_thinking and kwargs.get(
                "add_generation_prompt", True
            ):
                # Literal delimiters are ordinary text. Tekken encodes a structured
                # assistant prefix with the native boundaries and no trailing EOS.
                messages.append(
                    {
                        "role": "assistant",
                        "prefix": True,
                        "content": [
                            {"type": "thinking", "thinking": "", "closed": True}
                        ],
                    }
                )
            try:
                request = ChatCompletionRequest(
                    messages=messages, reasoning_effort=self.reasoning_effort
                )
                ids = self.chat.encode_chat_completion(request).tokens
            except MistralCommonException as exc:
                if any(m["role"] == "assistant" and not m.get("prefix") for m in messages):
                    raise ValueError("Unsupported assistant history") from exc
                raise
            text = _Rendered(self.decode(ids))
            text.ids = ids
            results.append(text)
        return results

    def __call__(
        self, text, *, return_tensors=None, return_offsets_mapping=False, **kwargs
    ):
        ids = (
            text.ids
            if isinstance(text, _Rendered)
            else self.codec.encode(text, bos=False, eos=False)
        )
        values = {"input_ids": ids}
        if return_offsets_mapping:
            from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

            pieces = [
                self.codec.id_to_byte_piece(i, SpecialTokenPolicy.KEEP) for i in ids
            ]
            data = b"".join(pieces)
            if data.decode() != text:
                raise ValueError("Tekken control tokens changed during alignment")
            # Partial UTF-8 characters belong to every overlapping token.
            offsets = []
            pos = 0
            for piece in pieces:
                end = pos + len(piece)
                offsets.append(
                    (
                        len(data[:pos].decode(errors="ignore")),
                        len(text) - len(data[end:].decode(errors="ignore")),
                    )
                )
                pos = end
            values["offset_mapping"] = offsets
        return BatchEncoding(
            values, tensor_type=return_tensors, prepend_batch_axis=bool(return_tensors)
        )

    def decode(self, tokens, skip_special_tokens=False, **kwargs):
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

        if torch.is_tensor(tokens):
            tokens = tokens.tolist()
        policy = (
            SpecialTokenPolicy.IGNORE
            if skip_special_tokens
            else SpecialTokenPolicy.KEEP
        )
        return self.codec.decode(tokens, special_token_policy=policy)

    def batch_decode(self, rows, **kwargs):
        return [self.decode(row, **kwargs) for row in rows]

    def get_vocab(self):
        return {
            self.codec.id_to_byte_piece(i): i
            for i in range(self.codec.n_words)
            if not self.codec.is_special(i)
        }

    def save_pretrained(self, directory):
        shutil.copyfile(self.path, Path(directory) / "tekken.json")
