# SPDX-License-Identifier: Apache-2.0
"""Resolve the assistant answer boundary once, before calibration."""

import torch

from . import USER_RECIPIENT

# Recognized control pairs from electroglyph's ternary chat handling.
BLOCKS = (
    ("<think>", "</think>"),
    ("<thought>", "</thought>"),
    ("[THINK]", "[/THINK]"),
    (
        "<|channel|>analysis<|message|>",
        "<|end|><|start|>assistant<|channel|>final<|message|>",
    ),
)


def recipient_prefix(tok):
    """Verify that an unfinished assistant header routes ordinary replies to the user."""
    from jinja2 import TemplateError

    from .targets import _chat

    template = getattr(tok, "chat_template", None)
    if not isinstance(template, str) or "recipient" not in template:
        return ""
    delimiter = "<|message|>"
    try:
        ids = tok.encode(delimiter, add_special_tokens=False)
        if (
            len(ids) != 1
            or ids[0] not in tok.all_special_ids
            or tok.decode(ids) != delimiter
        ):
            return ""
        user = [{"role": "user", "content": "LUCID2_USER_TURN"}]
        opts = {"tokenize": False, "enable_thinking": False}
        base = _chat(tok, user, add_generation_prompt=True, **opts)
        if not base.endswith("<|start|>assistant"):
            return ""
        marker = "LUCID2_ANSWER_BOUNDARY"
        for recipient in (None, "self", "user"):
            answer = {"role": "assistant", "content": marker}
            if recipient:
                answer["recipient"] = recipient
            full = _chat(tok, [*user, answer], add_generation_prompt=False, **opts)
            header = f" to={recipient or 'user'}{delimiter}"
            if not full.startswith(base + header + marker):
                return ""
        return USER_RECIPIENT
    except (AttributeError, TemplateError, ValueError, TypeError, KeyError, IndexError):
        return ""


def direct_answer_prefix(tok):
    """Recover a missing assistant text header without pre-filling any prose."""
    from jinja2 import TemplateError

    from .targets import _chat, supports_no_effort

    if prefix := recipient_prefix(tok):
        return prefix
    if not supports_no_effort(tok) or "reasoning_content" not in tok.chat_template:
        return ""
    special = getattr(tok, "all_special_ids", ())
    if not special:
        return ""
    user = [{"role": "user", "content": "Hi"}]
    marker = "LUCID2_ANSWER_BOUNDARY"
    answer = [*user, {"role": "assistant", "content": marker}]
    try:
        opts = {"tokenize": False, "enable_thinking": False}
        base = _chat(tok, user, add_generation_prompt=True, **opts)
        full = _chat(tok, answer, add_generation_prompt=False, **opts)
        before, sep, _ = full.partition(marker)
        if not sep or not before.startswith(base):
            return ""
        prefix = before[len(base) :]
        ids = tok.encode(prefix, add_special_tokens=False)
        if ids and set(ids).issubset(special) and tok.decode(ids) == prefix:
            return prefix
    except (TemplateError, ValueError, TypeError, KeyError, IndexError):
        pass
    return ""


@torch.no_grad()
def detect(local):
    from .engine import Prompt
    from .targets import render_prefill_texts

    tok = local.tokenizer
    probes = ["Name a color.", "What is two plus three?"]
    # Never interpret delimiters in user data or the user's system message.
    text = render_prefill_texts(tok, probes[:1], "")[0].rstrip()
    for start, end in BLOCKS:
        if text.endswith(end):
            return ""
        if text.endswith(start):
            return end

    # Some templates leave the opener to the model. Match raw token IDs
    # before special-token stripping. Never copy common prose into a prompt.
    if not hasattr(tok, "encode") or not hasattr(tok, "decode"):
        return ""
    prefix = direct_answer_prefix(tok)
    if prefix:
        return prefix
    candidates = {}
    for start, end in BLOCKS:
        ids = tok.encode(start, add_special_tokens=False)
        if ids and tok.decode(ids) == start:
            closing = tok.encode(end, add_special_tokens=False)
            if closing and tok.decode(closing) == end:
                candidates[tuple(ids)] = start + end
    if not candidates:
        return ""
    width = max(map(len, candidates))
    batch = local.settings.batch_size
    rows = [Prompt(local.settings.system_prompt, user) for user in probes]
    replies = []
    for i in range(0, len(rows), batch):
        part = rows[i : i + batch]
        if hasattr(local, "draw"):
            ids = local.draw(part, local.settings.seed + i, width)
        else:
            inputs, output = local.generate(
                part, max_new_tokens=width, do_sample=False, temperature=1.0, top_p=1.0
            )
            ids = output[:, inputs["input_ids"].shape[1] :]
        replies.extend(ids.tolist())
    for ids, prefix in candidates.items():
        if all(tuple(row[: len(ids)]) == ids for row in replies):
            return prefix
    return ""


def configure(local, recorded=None):
    """Reuse the exact stock prefix for replay and reloading edited weights."""
    from .tekken import Tokenizer

    tok = local.tokenizer
    if isinstance(tok, Tokenizer):
        current = "[THINK][/THINK]" if tok.prefill_closed_thinking else ""
        if recorded is None or recorded == current:
            return current
        if recorded != "":
            raise ValueError("Recorded Tekken thinking controls unavailable")
        tok.prefill_closed_thinking = False
        prefix = ""
    else:
        prefix = detect(local) if recorded is None else recorded
        if prefix == getattr(tok, "_lucid2_answer_prefix", ""):
            return prefix
        tok._lucid2_answer_prefix = prefix
    for name in ("cache", "tokens"):
        if hasattr(local, name):
            getattr(local, name).clear()
    return prefix
