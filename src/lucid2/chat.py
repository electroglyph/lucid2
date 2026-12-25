# SPDX-License-Identifier: Apache-2.0
"""Single-session terminal chat using Lucid2's inference backends."""

from contextlib import ExitStack
from pathlib import Path

import torch
from jinja2 import TemplateError
from transformers import BatchEncoding

from lucid2.modifiers.shared_subspace_steering import joint
from lucid2.modifiers.shared_subspace_steering.local import generation_stops
from lucid2.modifiers.shared_subspace_steering.targets import render_chat
from lucid2.modifiers.shared_subspace_steering.thinking import BLOCKS
from lucid2.search.runner import Settings, _load


def _encode(local, messages, mode):
    tok = local.tokenizer
    options = {}
    if mode == "off" and "enable_thinking" not in (tok.chat_template or ""):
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
    if switch or "reasoning_effort" in template:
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


@torch.no_grad()
def _reply(local, messages, mode):
    ids = _encode(local, messages, mode)
    settings = local.settings
    packed = not hasattr(local, "draw")
    if packed and len(ids) + settings.max_tokens > local.model.spec.context:
        raise ValueError("Bonsai context full. Use /clear or lower --max-tokens.")
    device = local.model.final_norm.device if packed else local.model.device
    x = torch.tensor([ids], device=device)
    batch = BatchEncoding({"input_ids": x, "attention_mask": torch.ones_like(x)})
    stops = generation_stops(local)
    if packed:
        _, out = local.generate(
            batch,
            max_new_tokens=settings.max_tokens,
            do_sample=True,
            temperature=settings.temperature,
            top_p=settings.top_p,
        )
        tokens = out[0, len(ids) :].tolist()
    else:
        seed = int(torch.randint(2**31, ()).item())
        tokens = local.draw(batch, seed, settings.max_tokens, eos=stops)[0].tolist()
    end = next((i for i, t in enumerate(tokens) if t in stops), len(tokens))
    tokens = tokens[:end]
    tok = local.tokenizer
    # Keep completed answers separate from reasoning in subsequent turns.
    raw = tok.decode(tokens, skip_special_tokens=False)
    prompt = tok.decode(ids, skip_special_tokens=False).rstrip()
    if prompt.endswith("<|start|>assistant") and "to=self<|message|>" in (
        tok.chat_template or ""
    ):
        # ATEM messages route private reasoning and tool calls to other recipients.
        for message in raw.split("<|eom|><|start|>assistant"):
            recipient, marker, content = message.partition("<|message|>")
            if marker and recipient.strip() == "to=user":
                return content.partition("<|eom|>")[0].strip()
        return ""
    for start, close in BLOCKS:
        if prompt.endswith(start) or raw.lstrip().startswith(start):
            return raw.partition(close)[2].strip()
    return tok.decode(tokens, skip_special_tokens=True).strip()


def _loop(local, thinking):
    modes = _modes(local)
    choices = ", ".join(modes)
    if thinking not in modes:
        raise ValueError(
            f"Unsupported thinking mode '{thinking}'. Choose from {choices}."
        )
    print(f"Thinking {thinking} ({choices})   /thinking MODE   /clear   /exit")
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
        if text == "/clear":
            history.clear()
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
        print("Assistant> ", end="", flush=True)
        try:
            answer = _reply(local, messages, thinking)
        except (ValueError, TemplateError) as exc:
            print(exc)
            continue
        if answer:
            print(answer)
            history = [*messages, {"role": "assistant", "content": answer}]
        else:
            print("[No answer generated]")


def chat(model, *, thinking="auto", max_tokens=1024):
    path = Path(model).expanduser().resolve()
    packed = path.is_file() and path.suffix.lower() == ".gguf"
    native = (path / "consolidated.safetensors.index.json").is_file()
    if not (packed or native or (path / "config.json").is_file()):
        raise ValueError(
            f"Expected a local checkpoint directory or GGUF file at {path}"
        )
    settings = Settings(batch_size=1, max_tokens=max_tokens)
    with ExitStack() as stack:
        local = _load(path, settings, stack, packed, native)
        _loop(local, thinking)
