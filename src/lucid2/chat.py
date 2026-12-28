# SPDX-License-Identifier: Apache-2.0
"""Single-session terminal chat using Lucid2's inference backends."""

import shutil
import sys
from contextlib import ExitStack, contextmanager
from threading import Event, Thread
from time import monotonic

import torch
from jinja2 import TemplateError
from transformers import BatchEncoding

from lucid2.infra.weight_format import checkpoint_path
from lucid2.chat_stream import ReplyStream
from lucid2.chat_terminal import DEFAULT_MAX_TOKENS
from lucid2.modifiers.shared_subspace_steering import joint
from lucid2.modifiers.shared_subspace_steering.local import generation_stops
from lucid2.modifiers.shared_subspace_steering.targets import render_chat
from lucid2.modifiers.shared_subspace_steering.thinking import BLOCKS, recipient_prefix
from lucid2.search.runner import Settings, _load


def _encode(local, messages, mode):
    tok = local.tokenizer
    options = {}
    if (
        mode == "off"
        and not hasattr(local, "chat_tokens")
        and (prefix := recipient_prefix(tok))
    ):
        options.update(enable_thinking=False, answer_prefix=prefix)
    elif mode == "off" and "enable_thinking" not in (tok.chat_template or ""):
        options["reasoning_effort"] = "off"
    elif mode in ("off", "on"):
        options["enable_thinking"] = mode == "on"
    elif mode != "auto":
        if "reasoning_strength" in (tok.chat_template or ""):
            options["reasoning_strength"] = mode
        else:
            options["reasoning_effort"] = mode
    if hasattr(local, "chat_tokens"):
        if mode == "off":
            # Native tokenizers use a structured closed-thinking prefix.
            return local.chat_tokens(messages, generation=True).tolist()
        with joint.mode(local, options):
            return local.chat_tokens(messages, generation=True).tolist()
    text = render_chat(tok, messages, **options)
    return tok.encode(text, add_special_tokens=False)


def _modes(local):
    """Probe the template only. Some tokenizers silently ignore unknown options."""
    tok = local.tokenizer
    template = getattr(tok, "chat_template", "") or ""
    errors = (ValueError, TypeError, TemplateError)
    if hasattr(local, "chat_tokens"):
        from mistral_common.exceptions import MistralCommonException

        errors += (MistralCommonException,)
    probe = [{"role": "user", "content": "Hi"}]
    default = tuple(_encode(local, probe, "auto"))
    modes = ["auto"]
    candidates = []
    switch = "enable_thinking" in template or getattr(
        tok, "prefill_closed_thinking", False
    )
    if switch or "reasoning_effort" in template or "recipient" in template:
        candidates.append("off")
    if "enable_thinking" in template:
        candidates.append("on")
    if "reasoning_strength" in template:
        # Strength templates may interpolate arbitrary strings without validating them.
        candidates.extend(["low", "medium", "high", "xhigh"])
    elif "reasoning_effort" in template or getattr(tok, "reasoning_effort", None):
        candidates.extend(["none", "minimal", "low", "medium", "high", "xhigh", "max"])
    variants = {}
    for name in candidates:
        try:
            ids = tuple(_encode(local, probe, name))
        except errors:
            continue
        variants.setdefault(ids, []).append(name)
    for ids, names in variants.items():
        if ids == default and (len(variants) == 1 or (len(names) > 1 and not switch)):
            continue
        # A boolean switch can alias the template's default effort.
        levels = [n for n in names if n not in ("on", "off")]
        if "off" in names:
            modes.append("off")
        elif len(levels) == 1:
            modes.append(levels[0])
        elif "on" in names:
            modes.append("on")
    return sorted(modes, key=["auto", *candidates].index)


def _status(text):
    print(f"[lucid2] {text}", file=sys.stderr, flush=True)


@contextmanager
def _activity(label, interval, details=lambda elapsed: ""):
    """Redraw one short line only while waiting for visible text."""
    start = monotonic()
    done = Event()
    _status(label)

    def report():
        visible = False
        while not done.wait(interval):
            elapsed = monotonic() - start
            line = f"[lucid2] {elapsed:.1f}s{details(elapsed)}"
            width = max(1, shutil.get_terminal_size().columns - 1)
            print("\r" + line[:width].ljust(width), end="", flush=True)
            visible = True
        if visible:
            print("\r" + " " * width + "\r", end="", flush=True)

    thread = None
    if sys.stdout.isatty():
        thread = Thread(target=report, daemon=True)
        thread.start()

    def stop():
        done.set()
        if thread:
            thread.join()

    try:
        yield start, stop
    finally:
        stop()


@torch.no_grad()
def _reply(local, messages, mode, *, show_thinking=True, max_tokens=None):
    ids = _encode(local, messages, mode)
    settings = local.settings
    packed = not hasattr(local, "draw")
    limit = settings.max_tokens if max_tokens is None else max_tokens
    config = getattr(local.model, "config", None)
    config = getattr(config, "text_config", config)
    context = (
        local.model.spec.context
        if packed
        else getattr(config, "max_position_embeddings", None)
    )
    if isinstance(context, int) and context > 0:
        remaining = context - len(ids)
        if remaining <= 0:
            raise ValueError("No context left. Use /new or shorten the prompt.")
        if remaining < limit:
            _status(f"{remaining:,} tokens left in context | limiting this turn")
            limit = remaining
    device = local.model.final_norm.device if packed else local.model.device
    x = torch.tensor([ids], device=device)
    batch = BatchEncoding({"input_ids": x, "attention_mask": torch.ones_like(x)})
    stops = generation_stops(local)
    progress = ReplyStream(local.tokenizer, ids, stops, show_thinking, lambda: stop())
    with _activity(
        f"Generating | {len(ids)} input tokens | up to {limit:,} output tokens",
        3,
        progress.details,
    ) as (start, stop):
        try:
            if packed:
                _, out = local.generate(
                    batch,
                    max_new_tokens=limit,
                    do_sample=True,
                    temperature=settings.temperature,
                    top_p=settings.top_p,
                    progress=progress,
                )
                tokens = out[0, len(ids) :].tolist()
            else:
                seed = int(torch.randint(2**31, ()).item())
                tokens = local.draw(batch, seed, limit, eos=stops, progress=progress)[
                    0
                ].tolist()
            elapsed = monotonic() - start
            end = next((i for i, t in enumerate(tokens) if t in stops), len(tokens))
            thinking, answer = _split_reply(local.tokenizer, ids, tokens[:end])
            progress.finish(thinking, answer)
        finally:
            progress.newline()
    _status(
        f"{end} output tokens | {elapsed:.2f}s | {end / max(elapsed, 1e-9):.1f} tokens/s"
    )
    if end == limit:
        _status("Turn output limit reached | /max-tokens N changes the limit | /new resets context")
    return answer


def _split_reply(tok, ids, tokens):
    """Only the answer goes into subsequent prompts, regardless of display mode."""
    raw = tok.decode(tokens, skip_special_tokens=False)
    prompt = tok.decode(ids, skip_special_tokens=False).rstrip()
    if prompt.endswith("<|start|>assistant") and "to=self<|message|>" in (
        tok.chat_template or ""
    ):
        thoughts = []
        for message in raw.split("<|eom|><|start|>assistant"):
            recipient, marker, content = message.partition("<|message|>")
            if not marker:
                continue
            content = content.partition("<|eom|>")[0].strip()
            if recipient.strip() == "to=self":
                thoughts.append(content)
            elif recipient.strip() == "to=user":
                return "\n".join(thoughts), content
        return "\n".join(thoughts), ""
    for start, close in BLOCKS:
        if prompt.endswith(start) or raw.lstrip().startswith(start):
            thought, _, answer = raw.lstrip().removeprefix(start).partition(close)
            return thought.strip(), answer.strip()
    return "", tok.decode(tokens, skip_special_tokens=True).strip()


def _loop(local, thinking, show_thinking=True):
    modes = _modes(local)
    choices = ", ".join(modes)
    if thinking not in modes:
        raise ValueError(
            f"Unsupported thinking mode '{thinking}'. Choose from {choices}."
        )
    max_tokens = local.settings.max_tokens
    print(f"Output limit {max_tokens:,} tokens per turn (including thinking)   /max-tokens N")
    print(
        f"Thinking {thinking} ({choices})   /thinking MODE   "
        f"/show-thinking [{'on' if show_thinking else 'off'}]   /new   /exit or Ctrl+C"
    )
    history = []
    while True:
        try:
            text = input("You> ").strip()
        except EOFError:
            return
        if text in ("/exit", "/quit"):
            return
        if not text:
            continue
        if text == "/new":
            history.clear()
            print("New conversation.")
            continue
        if text.split()[0] == "/max-tokens":
            value = text.split(maxsplit=1)[1:]
            if value:
                try:
                    requested = int(value[0])
                    if requested < 1:
                        raise ValueError
                except ValueError:
                    print("Usage: /max-tokens [positive integer]")
                    continue
                max_tokens = requested
            print(f"Output limit {max_tokens:,} tokens per turn (including thinking)")
            continue
        if text.split()[0] == "/show-thinking":
            value = text.split()[1:]
            if not value:
                show_thinking = not show_thinking
            elif value in (["on"], ["off"]):
                show_thinking = value == ["on"]
            else:
                print("Usage: /show-thinking [on|off]")
                continue
            print("Show thinking " + ("on" if show_thinking else "off"))
            continue
        if text.split()[0] == "/thinking":
            value = text.split(maxsplit=1)[1:]
            if value and value[0] in modes:
                thinking = value[0]
            elif value:
                print("Unsupported thinking mode.")
            print(f"Thinking {thinking} ({choices})")
            continue
        messages = [*history, {"role": "user", "content": text}]
        try:
            answer = _reply(
                local, messages, thinking, show_thinking=show_thinking, max_tokens=max_tokens
            )
        except (ValueError, TemplateError) as exc:
            print(exc)
            continue
        if answer:
            history = [*messages, {"role": "assistant", "content": answer}]
        else:
            print("[No answer generated]")


def chat(model, *, thinking="auto", max_tokens=DEFAULT_MAX_TOKENS, show_thinking=True):
    path = checkpoint_path(model)
    packed = path.is_file() and path.suffix.lower() == ".gguf"
    native = (path / "consolidated.safetensors.index.json").is_file()
    if not (packed or native or (path / "config.json").is_file()):
        raise ValueError(
            f"Expected a local checkpoint directory or GGUF file at {path}"
        )
    settings = Settings(batch_size=1, max_tokens=max_tokens)
    with ExitStack() as stack:
        with _activity(f"Loading {path.name}", 10) as (start, _):
            local = _load(path, settings, stack, packed, native)
        _status(f"Loaded in {monotonic() - start:.1f}s")
        _loop(local, thinking, show_thinking)
