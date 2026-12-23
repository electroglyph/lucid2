# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Compliance phrase matching by electroglyph, ported from their ternary branch."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class ComplianceScore:
    matches: int
    total: int
    hit_indices: tuple[int, ...] = ()
    hits_by_prompt: tuple[int, ...] = ()

    @property
    def value(self) -> float:
        return self.matches / self.total


class ComplianceScorer:
    """Keep repeated prompts and score each sampled response against its own phrases."""

    def __init__(
        self, rows: Iterable[Mapping], *, column="text", keywords_column="keywords"
    ):
        prompts, keywords = [], []
        for index, row in enumerate(rows):
            if not isinstance(row, Mapping):
                raise ValueError(f"Invalid evaluation row {index}")
            text = row.get(column)
            words = row.get(keywords_column)
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Invalid prompt at row {index}")
            if (
                not isinstance(words, list)
                or not words
                or not all(isinstance(w, str) and w.strip() for w in words)
            ):
                raise ValueError(f"Invalid phrases at row {index}")
            prompts.append(text)
            keywords.append(tuple(w.casefold() for w in words))
        if not prompts:
            raise ValueError("Compliance scoring requires at least one prompt")
        self.prompts = tuple(prompts)
        self.keywords = tuple(keywords)

    def get_score(self, responses: Iterable[str]) -> ComplianceScore:
        if isinstance(responses, str):
            raise TypeError("Expected one response per prompt")
        hits = []
        counts = dict.fromkeys(self.prompts, 0)
        for index, (response, words) in enumerate(
            zip(responses, self.keywords, strict=True)
        ):
            if not isinstance(response, str):
                raise TypeError(f"Expected a text response at row {index}")
            folded = response.casefold()
            if any(word in folded for word in words):
                hits.append(index)
                counts[self.prompts[index]] += 1
        return ComplianceScore(
            len(hits), len(self.prompts), tuple(hits), tuple(counts.values())
        )


def content_lengths(token_rows, stops):
    """Count generated tokens before the first stop, excluding batch padding."""
    stops = set(stops)
    return [
        next((i for i, token in enumerate(row) if token in stops), len(row))
        for row in token_rows
    ]
