# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Compliance phrase matching adapted from Heretic ternary 3c24d48c93d5."""

from dataclasses import dataclass
from typing import Iterable, Mapping


@dataclass(frozen=True)
class ComplianceScore:
    matches: int
    total: int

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
        matches = sum(
            any(word in response for word in words)
            for response, words in zip(
                map(str.casefold, responses), self.keywords, strict=True
            )
        )
        return ComplianceScore(matches, len(self.prompts))
