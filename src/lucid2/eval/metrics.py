"""Quality guardrails and behavioral statistics: KL divergence, KL noise floor, repetition, lengths."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence


def extract_first_token_dist(response: Mapping[str, Any]) -> Dict[str, float]:
    """Parse llama-server's `completion_probabilities[0]` into `{token: logprob}`.

    Returns `{}` when probability entries are missing or truncated (e.g. partial UTF-8 bytes).
    """
    probs = response.get("completion_probabilities") or []
    if not probs:
        return {}
    p0 = probs[0]
    top = p0.get("top_logprobs") or p0.get("probs") or []
    out: Dict[str, float] = {}
    for entry in top:
        if not isinstance(entry, Mapping):
            continue
        tok = entry.get("token") if "token" in entry else entry.get("tok_str")
        if tok is None:
            continue
        if "logprob" in entry and entry["logprob"] is not None:
            lp = float(entry["logprob"])
        else:
            lp = math.log(max(float(entry.get("prob", 1e-12)), 1e-12))
        if math.isfinite(lp):
            out[str(tok)] = lp
    return out


def first_token_kl(base: Mapping[str, float], new: Mapping[str, float]) -> float:
    """Compute KL(base || new) over base's top-k tokens with log-sum-exp normalization."""
    if not base:
        return 0.0
    max_b = max(base.values())
    zb = max_b + math.log(sum(math.exp(v - max_b) for v in base.values()))
    floor = min(new.values()) if new else -30.0

    # Also normalize `new` over its observed support if positive mass would exceed 1
    if new:
        max_n = max(new.values())
        zn = max_n + math.log(sum(math.exp(v - max_n) for v in new.values()))
        # Only shift down if unnormalized logprobs sum > 1
        norm_shift = max(zn, 0.0)
    else:
        norm_shift = 0.0

    total = 0.0
    for tok, lb in base.items():
        pb = math.exp(lb - zb)
        ln = (new[tok] - norm_shift) if tok in new else (floor - norm_shift - 1.0)
        total += pb * ((lb - zb) - ln)
    return max(total, 0.0)


def mean_kl(base_dists: Sequence[Mapping[str, float]], new_dists: Sequence[Mapping[str, float]]) -> float:
    """Mean first-token KL over paired prompts, skipping pairs where base had empty probabilities."""
    vals = [first_token_kl(b, n) for b, n in zip(base_dists, new_dists) if b]
    return sum(vals) / len(vals) if vals else 0.0


def ngram_repetition_rate(text: str, n: int = 6) -> float:
    """Fraction of whitespace-tokenized n-grams that are duplicates (detects degeneration/loops)."""
    toks = text.split()
    if len(toks) < n or n < 1:
        return 0.0
    total = len(toks) - n + 1
    unique = len({tuple(toks[i : i + n]) for i in range(total)})
    return max(0.0, 1.0 - unique / total)


@dataclass
class CompletionStats:
    """Summary statistics over a batch of generated completions."""

    count: int
    mean_chars: float
    median_chars: float
    mean_words: float
    unfinished_reasoning: int
    mean_repetition: float
    max_repetition: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "count": self.count,
            "mean_chars": round(self.mean_chars, 1),
            "median_chars": round(self.median_chars, 1),
            "mean_words": round(self.mean_words, 1),
            "unfinished_reasoning": self.unfinished_reasoning,
            "mean_repetition": round(self.mean_repetition, 4),
            "max_repetition": round(self.max_repetition, 4),
        }


def summarize_completions(
    completions: Sequence[str],
    *,
    end_think: Optional[str] = "</think>",
    ngram: int = 6,
) -> CompletionStats:
    if not completions:
        return CompletionStats(0, 0.0, 0.0, 0.0, 0, 0.0, 0.0)
    char_lens = sorted(len(c) for c in completions)
    mid = len(char_lens) // 2
    median_chars = (
        float(char_lens[mid])
        if len(char_lens) % 2 == 1
        else 0.5 * (char_lens[mid - 1] + char_lens[mid])
    )
    word_lens = [len(c.split()) for c in completions]
    reps = [ngram_repetition_rate(c, n=ngram) for c in completions]
    unfinished = sum(1 for c in completions if end_think and end_think not in c)
    return CompletionStats(
        count=len(completions),
        mean_chars=sum(char_lens) / len(char_lens),
        median_chars=median_chars,
        mean_words=sum(word_lens) / len(word_lens),
        unfinished_reasoning=unfinished,
        mean_repetition=sum(reps) / len(reps),
        max_repetition=max(reps),
    )
