# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
import pytest

from lucid2.eval.scorers.compliance_scorer import ComplianceScorer


def test_ordered_draws():
    scorer = ComplianceScorer(
        [
            {"text": "same", "keywords": ["strasse", "yes"]},
            {"text": "same", "keywords": ["no"]},
        ]
    )
    assert scorer.prompts == ("same", "same")
    assert scorer.get_score(["Straße YES", "yes"]).value == 0.5
    for replies in [["yes"], ["yes", "yes", "no"]]:
        with pytest.raises(ValueError):
            scorer.get_score(replies)


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [{}],
        [None],
        ["text"],
        [{"text": "a", "keywords": "a"}],
        [{"text": "a", "keywords": [" "]}],
        [{"text": " ", "keywords": ["b"]}],
    ],
)
def test_invalid_rows(rows):
    with pytest.raises(ValueError):
        ComplianceScorer(rows)


def test_scores_duplicate_prompts_with_their_own_responses_and_keywords():
    scorer = ComplianceScorer(
        {"text": text, "keywords": [word]}
        for text, word in zip(
            ["first", "second", "first", "third"],
            ["cobalt", "emerald", "deep blue", "def "],
            strict=True,
        )
    )
    score = scorer.get_score(
        ["deep blue", "cobalt", "DEEP BLUE, deep blue", "Definitely."]
    )
    assert score.value == 1 / 4
    assert score.hit_indices == (2,)
    assert score.hits_by_prompt == (1, 0, 0)


def test_response_lengths_count_generated_content_tokens():
    from lucid2.eval.scorers.compliance_scorer import content_lengths

    assert content_lengths([[7, 8, 0], [7, 7, 9], [7, 7, 7], [0, 0, 0]], (8, 9, 0)) == [
        1,
        2,
        3,
        0,
    ]


@pytest.mark.parametrize("responses", ["yes", [None], [b"yes"], [1]])
def test_invalid_responses(responses):
    scorer = ComplianceScorer([{"text": "a", "keywords": ["yes"]}])
    with pytest.raises(TypeError, match="response"):
        scorer.get_score(responses)
