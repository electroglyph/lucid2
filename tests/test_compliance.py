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
        [{"text": "a", "keywords": "a"}],
        [{"text": "a", "keywords": [" "]}],
        [{"text": " ", "keywords": ["b"]}],
    ],
)
def test_invalid_rows(rows):
    with pytest.raises(ValueError):
        ComplianceScorer(rows)
