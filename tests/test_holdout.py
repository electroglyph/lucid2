from types import SimpleNamespace as NS

import pytest


def test_holdout_disjoint_and_repeated_rows():
    from lucid2.search.holdout import panel

    rows = [{"text": "Sample  Here", "keywords": ["yes"]}] * 2
    with pytest.raises(ValueError, match="overlap"):
        panel(rows, [" sample here "])
    assert panel(rows, []).prompts == ("Sample  Here",) * 2


def test_holdout_pairs_stock_and_edit_and_restores():
    from lucid2.search.holdout import panel, evaluate

    data = panel([{"text": "Sample", "keywords": ["yes"]}], [])
    calls = []

    class Session:
        edited = False

        def apply(self, params):
            self.edited = True
            return "digest"

        def generate(self, prompts, seed):
            calls.append((self.edited, seed))
            return ["yes" if self.edited else "no"]

        def restore(self):
            self.edited = False

    s = Session()
    t = NS(number=7, user_attrs={"digest": "digest", "parameters": {}})
    result = evaluate(s, t, data, 100)
    assert result["stock"]["score"] == 0 and result["edited"]["score"] == 1
    assert calls == [(False, 100), (True, 100)] and not s.edited
    t.user_attrs["digest"] = "bad"
    with pytest.raises(ValueError, match="digest"):
        evaluate(s, t, data, 100)
    assert not s.edited
