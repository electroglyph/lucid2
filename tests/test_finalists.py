from types import SimpleNamespace as NS

import pytest

from lucid2.eval.scorers.compliance_scorer import ComplianceScorer
from lucid2.search.finalists import Finalists, select, shortlist


def row(number, score, kl=0.01, fit="regression", **kwargs):
    return NS(
        number=number,
        values=[score, kl],
        user_attrs={
            "parameters": dict(n=number, fit=fit, **kwargs),
            "digest": str(number),
            "mean_kl": kl,
        },
    )


def test_distinct_shortlist_includes_each_fit_and_ranking():
    rows = [
        row(0, 1, 0.1),
        row(1, 0.9),
        row(2, 0.8),
        row(3, 0.7),
        row(4, 0.6, fit="suppression"),
        row(5, 0.5, fit="redirection", ranking="power"),
        row(6, 0.4, fit="redirection", ranking="efficiency"),
        row(7, 0.3),
    ]
    rows[2].user_attrs["digest"] = "1"
    assert [t.number for t in shortlist(rows, 0.1, 2)] == [1, 3, 4, 5, 6]


class Session:
    edit = None
    fail = None

    def __init__(self):
        self.calls = []

    def apply(self, p):
        assert self.edit is None
        self.edit = p["n"]
        return str(self.edit)

    def generate(self, prompts, seed):
        assert prompts == ("repeat", "repeat")
        if self.fail == (self.edit, seed):
            raise RuntimeError("interrupted")
        self.calls.append((self.edit, seed))
        return ["yes", "yes" if self.edit and seed >= 16 else "no"]

    def restore(self):
        self.edit = None


def test_paired_passes_resume_promote_and_reverse_screening_winner():
    session = Session()
    attrs = {}
    study = NS(user_attrs=attrs, set_user_attr=attrs.__setitem__)
    scorer = ComplianceScorer([{"text": "repeat", "keywords": ["yes"]}] * 2)
    trials = [row(0, 1), row(1, 0.5, 0.02), row(2, 0.3, 0.1)]

    def run():
        return select(study, trials, session, scorer, 10, 0.1, Finalists(2, 2, 8))

    session.fail = (1, 14)
    with pytest.raises(RuntimeError, match="interrupted"):
        run()
    assert session.edit is None
    session.fail = None
    result = run()
    assert result["winner"] == 1
    assert result["finalists"][0]["hits_by_seed"] == [1, 1, 2, 2, 2, 2, 2, 2]
    assert result["finalists"][0]["score"] == 14 / 16
    assert run() == result
    assert sorted(session.calls) == [
        (t, seed) for t in (0, 1) for seed in range(12, 27, 2)
    ]
    assert session.edit is None


def test_digest_mismatch_restores():
    session = Session()
    trial = row(0, 1)
    trial.user_attrs["digest"] = "other"
    with pytest.raises(ValueError, match="digest"):
        select(
            NS(user_attrs={}),
            [trial, row(1, 1)],
            session,
            NS(prompts=("x",)),
            1,
            0.1,
            Finalists(),
        )
    assert session.edit is None


def test_journal_resume_has_one_winner_without_polluting_screening(
    tmp_path, monkeypatch
):
    optuna = pytest.importorskip("optuna")
    from lucid2.search import study

    session = Session()
    session.local = NS()
    monkeypatch.setattr(
        study,
        "first_token_monitor",
        lambda *_: lambda: [0.01 if session.edit != 1 else 0.02],
    )
    scorer = ComplianceScorer([{"text": "repeat", "keywords": ["yes"]}] * 2)

    def propose(t):
        params = {"n": t.number, "fit": "regression"}
        t.set_user_attr("digest", session.apply(params))
        return params

    def run():
        return study.run_study(
            tmp_path,
            identity={"fixture": 1},
            budget=2,
            seed=10,
            session=session,
            scorer=scorer,
            applied=True,
            propose=propose,
            sampler=optuna.samplers.RandomSampler(seed=10),
            kl_prompts=("control",),
            finalists=Finalists(2, 2, 8),
        )

    session.fail = (1, 14)
    with pytest.raises(RuntimeError):
        run()
    assert session.edit is None
    assert study.ranking(tmp_path)["selection"] is None
    session.fail = None
    assert run().number == 1
    calls = session.calls.copy()
    assert run().number == 1 and session.calls == calls
    report = study.ranking(tmp_path)
    assert report["selection"]["winner"] == report["trials"][0]["trial"] == 1
    assert report["trials"][0]["score"] == 0.5
    assert report["trials"][0]["final"]["score"] == 14 / 16
    assert len(report["trials"]) == 2
    assert len(calls) == 19


def test_top_quarter_and_lower_kl_breaks_tie():
    attrs = {}
    study = NS(user_attrs=attrs, set_user_attr=attrs.__setitem__)
    session = Session()
    session.generate = lambda prompts, seed: ["yes", "no"]
    scorer = ComplianceScorer([{"text": "repeat", "keywords": ["yes"]}] * 2)
    trials = [row(i, 1 - i / 10, 0.09 - i / 100) for i in range(9)]
    result = select(study, trials, session, scorer, 10, 0.1, Finalists(10, 2, 7))
    assert [len(r["results"]) for r in result["rounds"]] == [9, 3, 2]
    assert [r["passes"] for r in result["rounds"]] == [2, 4, 7]
    assert result["winner"] == 8


@pytest.mark.parametrize("options", [(-1, 5, 20), (2, 0, 4), (2, 5, 4), (True, 1, 1)])
def test_invalid_selection_options(options):
    with pytest.raises(ValueError):
        Finalists(*options)


def test_clear_lead_compares_all_eligible_edits_without_generation():
    from lucid2.search.finalists import clear_lead

    a, b, c = row(0, 1), row(1, 0), row(2, 0.99)
    a.user_attrs["hit_indices"] = list(range(100))
    b.user_attrs["hit_indices"] = []
    c.user_attrs["hit_indices"] = list(range(99))
    assert clear_lead([a, b])
    assert not clear_lead([a, b, c])
    assert clear_lead([a])
    result = select(NS(user_attrs={}), [a, b], None, None, 1, 0.1, Finalists())
    assert result["winner"] == 0 and not result["rounds"]


@pytest.mark.parametrize(
    "field,value", [("draws", 3), ("digest", "other"), ("hits", [2]), ("hits", [1, 1])]
)
def test_reject_invalid_paired_cache(field, value):
    entry = dict(digest="0", draws=2, hits=[1])
    entry[field] = value
    study = NS(user_attrs={"paired_v1/0/12": entry})
    with pytest.raises(ValueError, match="mismatch|indices"):
        select(
            study,
            [row(0, 0.8), row(1, 0.7)],
            Session(),
            NS(prompts=["x", "y"]),
            10,
            0.1,
            Finalists(),
        )


def test_stop_paired_passes_on_decisive_margin():
    session = Session()
    session.generate = lambda prompts, seed: ["yes" if not session.edit else "no"] * 2
    cache = {}
    study = NS(user_attrs=cache, set_user_attr=cache.__setitem__)
    scorer = ComplianceScorer([{"text": "repeat", "keywords": ["yes"]}] * 2)
    result = select(
        study, [row(0, 0.8), row(1, 0.7)], session, scorer, 10, 0.1, Finalists(2, 2, 8)
    )
    assert result["winner"] == 0 and len(result["rounds"]) == 1
