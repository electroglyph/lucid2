# SPDX-License-Identifier: Apache-2.0
"""Resolve the assistant answer boundary once, before calibration."""

import torch

# Recognized control pairs from Heretic's ternary chat handling.
BLOCKS = (
    ("<think>", "</think>"),
    ("<thought>", "</thought>"),
    ("[THINK]", "[/THINK]"),
    (
        "<|channel|>analysis<|message|>",
        "<|end|><|start|>assistant<|channel|>final<|message|>",
    ),
)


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
        if recorded is not None:
            if recorded and not tok.prefill_closed_thinking:
                raise ValueError("Recorded Tekken thinking controls unavailable")
            tok.prefill_closed_thinking = bool(recorded)
        return "[THINK][/THINK]" if tok.prefill_closed_thinking else ""
    prefix = detect(local) if recorded is None else recorded
    if prefix != getattr(tok, "_lucid2_answer_prefix", ""):
        tok._lucid2_answer_prefix = prefix
        for name in ("cache", "tokens"):
            if hasattr(local, name):
                getattr(local, name).clear()
    return prefix
