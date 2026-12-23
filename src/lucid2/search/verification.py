# SPDX-License-Identifier: Apache-2.0
"""Post-selection checks. These measurements never enter search or tie breaking."""

from contextlib import contextmanager
from tempfile import TemporaryFile

import torch

from lucid2.modifiers.shared_subspace_steering.engine import Prompt
from lucid2.modifiers.shared_subspace_steering.local import generate_with_tokens, generation_stops
from lucid2.modifiers.shared_subspace_steering.targets import last_logit_options

from .replay import replay


class UnsupportedTrace(ValueError):
    pass


def teacher(local, row, tokens):
    """Predict every continuation token from the identical preceding stock prefix."""
    n = tokens.numel()
    if hasattr(local, "teacher_logits"):
        logits = local.teacher_logits(row, tokens)
    else:
        inputs = dict(local.batch([row]))
        if set(inputs) - {"input_ids", "attention_mask"}:
            raise UnsupportedTrace("Cannot extend auxiliary prompt inputs")
        ids = inputs["input_ids"]
        ids = torch.cat((ids, tokens[:-1].to(ids)[None]), dim=1)
        inputs["input_ids"] = ids
        if "attention_mask" in inputs:
            mask = inputs["attention_mask"]
            if mask.ndim != 2:
                raise UnsupportedTrace("Cannot extend a nonstandard attention mask")
            inputs["attention_mask"] = torch.cat(
                (mask, mask.new_ones((1, n - 1))), dim=1
            )
        options = last_logit_options(local.model)
        if options:
            options["logits_to_keep"] = n
        logits = local.model(**inputs, use_cache=False, **options).logits[0, -n:]
    if logits.ndim != 2 or len(logits) != n:
        raise UnsupportedTrace("Decoder cannot return sequence logits")
    return logits.detach().float().cpu().contiguous().clone()


def divergences(stock, current):
    if stock.shape != current.shape:
        raise ValueError("Mismatched teacher-forced vocabulary")
    ref = stock.double().log_softmax(-1)
    other = current.double().log_softmax(-1)
    kl = (ref.exp() * (ref - other)).masked_fill(ref.isneginf(), 0).sum(-1)
    if not kl.isfinite().all():
        raise ValueError("Nonfinite continuation divergence")
    return kl.clamp_min(0)


def summarize(values):
    first = torch.stack([v[0] for v in values])
    later = torch.cat([v[1:] for v in values])
    values = torch.cat(values)
    return {
        "tokens": len(values),
        "first_mean": first.mean().item(),
        "later_mean": later.mean().item() if later.numel() else None,
        "mean": values.mean().item(),
        "p95": values.quantile(0.95).item(),
        "maximum": values.max().item(),
    }


def continuation(local, row, seed, length):
    sample = (
        getattr(getattr(local, "settings", None), "drift_strategy", "greedy")
        == "sample"
    )
    if hasattr(local, "draw"):
        tokens = local.draw([row], seed, length, sample=sample)[0]
    else:
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            inputs, output = local.generate(
                [row],
                max_new_tokens=length,
                do_sample=sample,
                temperature=getattr(local.settings, "temperature", 0.7) if sample else 1.0,
                top_p=getattr(local.settings, "top_p", 0.95) if sample else 1.0,
            )
        tokens = output[0, inputs["input_ids"].shape[1] :]
    if not len(tokens):
        raise UnsupportedTrace("Empty stock continuation")
    stops = set(generation_stops(local))
    ids = tokens[:length].cpu()
    end = next((i + 1 for i, t in enumerate(ids.tolist()) if t in stops), len(ids))
    return ids[:end].clone()


@contextmanager
def reference_panel(local, controls, seed, length):
    """Keep fixed stock continuations and stream one control's logits at a time."""
    records = []
    with TemporaryFile() as cache:
        with torch.no_grad():
            for i, text in enumerate(controls):
                row = Prompt(local.settings.system_prompt, text)
                tokens = continuation(local, row, seed + i, length)
                ref = teacher(local, row, tokens)
                records.append((row, tokens, ref.shape))
                cache.write(memoryview(ref.numpy()))
                del ref

        @torch.no_grad()
        def measure():
            cache.seek(0)
            values = []
            for row, tokens, shape in records:
                ref = torch.frombuffer(
                    bytearray(cache.read(shape.numel() * 4)), dtype=torch.float32
                ).view(shape)
                values.append(divergences(ref, teacher(local, row, tokens)))
            return values

        yield measure


@torch.no_grad()
def drift(session, participants, controls, seed, length):
    local = session.local
    with reference_panel(local, controls, seed, length) as measure:
        noise = summarize(measure())
        result = {}
        for t in participants:
            try:
                if replay(session, t.user_attrs) != t.user_attrs["digest"]:
                    raise ValueError("Drift replay mismatch")
                result[str(t.number)] = summarize(measure())
            finally:
                session.restore()
        return {
            "strategy": getattr(local.settings, "drift_strategy", "greedy"),
            "limit": length,
            "controls": len(controls),
            "stock_repeat": noise,
            "trials": result,
        }


def verify(session, completed, selection, controls, seed, excluded=None):
    """Accept the unused exclusion list from workers started before the upgrade."""
    settings = session.local.settings
    winner = next(t for t in completed if t.number == selection["winner"])
    ids = {winner.number, *[f["trial"] for f in selection["finalists"]]}
    ids.update(
        t["trial"] for rnd in selection.get("rounds", ()) for t in rnd["results"]
    )
    report = {}
    if settings.drift_tokens and controls:
        print(
            f"[lucid2] Teacher-forced KLD | {len(ids)} edits | {len(controls)} controls | up to {settings.drift_tokens} tokens",
            flush=True,
        )
        try:
            report["drift"] = drift(
                session,
                [t for t in completed if t.number in ids],
                controls,
                seed,
                min(settings.drift_tokens, settings.max_tokens),
            )
        except UnsupportedTrace as exc:
            report["drift_skipped"] = str(exc)
            print(f"[lucid2] Skipping sequence KLD: {exc}", flush=True)
    return report


def mode_checks(session, winner, scorer, seed):
    """Paired, reporting-only measurements for separately rendered reasoning modes."""
    from lucid2.modifiers.shared_subspace_steering.sparrow import modes
    from lucid2.modifiers.shared_subspace_steering.thinking import BLOCKS

    def measure():
        result = {}
        for label, context in modes(session, {"axis_modes": list(session.modes)}):
            counts = dict(repeated=0, closed=0, unclosed=0)

            with context:
                replies, rows = generate_with_tokens(session, scorer.prompts, seed)
                score = scorer.get_score(replies)
                raw = session.local.tokenizer.batch_decode(rows, skip_special_tokens=False)
                for prompt, ids, text in zip(scorer.prompts, rows, raw, strict=True):
                    # Exact tandem repetitions only. Do not classify the response.
                    grams = [tuple(ids[i:i + 8]) for i in range(len(ids) - 7)]
                    counts["repeated"] += any(
                        grams[i] == grams[i + 8] == grams[i + 16]
                        for i in range(len(grams) - 16)
                    )
                    # Some templates put the opening control in the prefill.
                    # Inspect only the suffix, never delimiters inside the conversation.
                    decode = getattr(session.local.tokenizer, "decode", None)
                    if callable(decode):
                        row = Prompt(session.local.settings.system_prompt, prompt)
                        prefix = session.local.batch([row])["input_ids"][0].tolist()
                        suffix = decode(prefix, skip_special_tokens=False).rstrip()
                        for start, _ in BLOCKS:
                            if suffix.endswith(start):
                                text = start + text
                                break
                    if any(text.rfind(start) > text.rfind(end) for start, end in BLOCKS):
                        counts["unclosed"] += 1
                    elif any(end in text for _, end in BLOCKS):
                        counts["closed"] += 1

            result[label] = dict(matches=score.matches, draws=score.total, **counts)
        return result

    print("[lucid2] Checking stock and winner across reasoning modes", flush=True)
    stock = measure()
    try:
        if replay(session, winner.user_attrs) != winner.user_attrs["digest"]:
            raise ValueError("Reasoning mode replay mismatch")
        return dict(seed=seed, stock=stock, edited=measure())
    finally:
        session.restore()
