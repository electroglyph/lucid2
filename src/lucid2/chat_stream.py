# SPDX-License-Identifier: Apache-2.0
"""Incremental terminal output for a single chat turn."""

import codecs

from lucid2.modifiers.shared_subspace_steering.thinking import BLOCKS


def _decoder(tok):
    backend = getattr(tok, "backend_tokenizer", None)
    if backend is not None:
        from tokenizers.decoders import DecodeStream

        stream = DecodeStream(skip_special_tokens=False)
        return lambda token: stream.step(backend, token) or ""

    codec = getattr(tok, "codec", None)
    if hasattr(codec, "id_to_byte_piece"):
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

        utf8 = codecs.getincrementaldecoder("utf-8")("replace")
        return lambda token: utf8.decode(
            codec.id_to_byte_piece(token, SpecialTokenPolicy.KEEP)
        )

    pending = []

    def decode(token):
        pending.append(token)
        try:
            text = tok.decode(pending, skip_special_tokens=False)
        except UnicodeDecodeError:
            return ""
        if text.endswith("\ufffd"):
            return ""
        pending.clear()
        return text

    return decode


class ReplyStream:
    """Hold incomplete channel delimiters and emit only visible text."""

    def __init__(self, tok, ids, stops, show, on_text):
        self.decode = _decoder(tok)
        self.stops = stops
        self.show = show
        self.on_text = on_text
        self.generated = 0
        self.pending = ""
        self.printed = 0
        self.space = ""
        self.channel = None
        self.special = set(getattr(tok, "all_special_ids", ()))
        prompt = tok.decode(ids, skip_special_tokens=False).rstrip()
        self.atem = prompt.endswith("<|start|>assistant") and "to=self<|message|>" in (
            tok.chat_template or ""
        )
        self.prefix = next((pair for pair in BLOCKS if prompt.endswith(pair[0])), None)
        self.state = "header" if self.atem else "start"

    def put(self, value):
        # Transformers sends the entire prompt first, then one ID per row.
        if value.ndim == 2 or self.state == "done":
            return
        token = value.item()
        if token in self.stops:
            self.state = "done"
            return
        self.generated += 1
        text = self.decode(token)
        if self.state == "plain" and token in self.special:
            return
        self.pending += text
        self._drain(token in self.special)

    def end(self):
        # Flush any incomplete final chunk against the authoritative batch decode.
        pass

    def details(self, elapsed):
        n = self.generated
        if not n:
            return " | processing prompt"
        return f" | {n} tokens | {n / elapsed:.1f} tokens/s"

    def _drain(self, special):
        while self.pending:
            if self.state == "start":
                self.pending = self.pending.lstrip()
                pairs = (self.prefix,) if self.prefix else BLOCKS
                if any(
                    start.startswith(self.pending) and start != self.pending
                    for start, _ in pairs
                ):
                    return
                pair = self.prefix or next(
                    (p for p in pairs if self.pending.startswith(p[0])), None
                )
                if pair:
                    self.pending = self.pending.removeprefix(pair[0])
                    self.state, self.close = "Thinking", pair[1]
                else:
                    self.state = "plain"
                    if special:
                        self.pending = ""
                continue
            if self.state == "header":
                header, sep, rest = self.pending.partition("<|message|>")
                if not sep:
                    return
                recipient = header.removeprefix("<|start|>assistant").strip()
                self.state = {"to=self": "Thinking", "to=user": "Assistant"}.get(
                    recipient, "skip"
                )
                self.close = "<|eom|>"
                self.pending = rest
                continue
            if self.state == "plain" or (self.state == "Assistant" and not self.atem):
                self._write("Assistant", self.pending)
                self.pending = ""
                return
            text, sep, rest = self.pending.partition(self.close)
            if not sep:
                # A marker can span any number of tokens.
                size = min(len(text), len(self.close) - 1)
                while size and not self.close.startswith(text[-size:]):
                    size -= 1
                text, rest = text[: len(text) - size], text[len(text) - size :]
            if self.state == "Assistant" or (self.state == "Thinking" and self.show):
                self._write(self.state, text)
            self.pending = rest
            if not sep:
                return
            if self.atem and self.state == "Assistant":
                self.state = "done"
                return
            self.state = "header" if self.atem else "Assistant"
            if self.atem and self.channel == "Thinking":
                self.space = "\n"

    def _write(self, channel, text):
        if channel != self.channel:
            text = text.lstrip()
            if not text:
                return
            self.on_text()
            if self.channel:
                print()
            print(f"{channel}> ", end="")
            self.channel, self.printed, self.space = channel, 0, ""
        text = self.space + text
        body = text.rstrip()
        self.space = text[len(body) :]
        if body:
            print(body, end="", flush=True)
            self.printed += len(body)

    def finish(self, thinking, answer):
        for channel, text in (
            ("Thinking", thinking if self.show else ""),
            ("Assistant", answer),
        ):
            if not text or (channel == "Thinking" and self.channel == "Assistant"):
                continue
            self.space = ""
            if self.channel == channel:
                text = text[self.printed :]
            self._write(channel, text)

    def newline(self):
        if self.channel:
            print(flush=True)
