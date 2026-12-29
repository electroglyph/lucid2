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


def test_shortlist_only_distinct_best_eligible_edits_with_hard_cap():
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
    assert [t.number for t in shortlist(rows, 0.1, 2)] == [1]
    for t in rows[2:]:
        t.values[0] = 0.9
    rows[6].values[1] = 0.005
    assert [t.number for t in shortlist(rows, 0.1, 2)] == [6, 1]
    assert [t.number for t in shortlist(rows, 0.1, 10)] == [6, 1, 3, 4, 5, 7]
    assert shortlist(rows, 0.1, 0) == []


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
    trials = [row(0, 1), row(1, 1, 0.02), row(2, 0.3, 0.1)]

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
    session.local = NS(settings=NS(kl_mode="first"))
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

    def run(count=2, passes=2, tolerance=None):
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
            finalists=Finalists(count, passes, 8, tolerance),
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
    assert run(count=50).number == 1
    assert session.calls == calls
    assert study.ranking(tmp_path)["selection"]["config"]["count"] == 50
    assert study.ranking(tmp_path, finalist_count=2)["selection"] == report["selection"]
    with pytest.raises(ValueError, match="finalist"):
        run(count=50, passes=4)
    with pytest.raises(ValueError, match="finalist"):
        run(count=2)
    assert run(count=50, tolerance=.01).number == 1
    assert session.calls == calls
    upgraded = study.ranking(tmp_path)
    assert upgraded["selection"]["protocol"] == "paired_v3"
    old = study.ranking(tmp_path, screened=2, finalist_count=2, replay_max_kld=report["max_kld"])
    assert old["selection"] == report["selection"]
    assert run(count=50, tolerance=.01).number == 1 and session.calls == calls


def test_top_quarter_and_lower_kl_breaks_tie():
    attrs = {}
    study = NS(user_attrs=attrs, set_user_attr=attrs.__setitem__)
    session = Session()
    session.generate = lambda prompts, seed: ["yes", "no"]
    scorer = ComplianceScorer([{"text": "repeat", "keywords": ["yes"]}] * 2)
    trials = [row(i, 1, 0.09 - i / 100) for i in range(9)]
    result = select(study, trials, session, scorer, 10, 0.1, Finalists(10, 2, 7))
    assert [len(r["results"]) for r in result["rounds"]] == [9, 3, 2]
    assert [r["passes"] for r in result["rounds"]] == [2, 4, 7]
    assert result["winner"] == 8


@pytest.mark.parametrize("options", [(-1, 5, 20), (2, 0, 4), (2, 5, 4), (True, 1, 1)])
def test_invalid_selection_options(options):
    with pytest.raises(ValueError):
        Finalists(*options)


@pytest.mark.parametrize("count,second", [(10, 0.99), (1, 1), (0, 1)])
def test_single_leader_or_disabled_skips_generation(count, second):
    result = select(
        NS(user_attrs={}),
        [row(0, 1), row(1, second)],
        None,
        None,
        1,
        0.1,
        Finalists(count),
    )
    assert result["winner"] == 0 and not result["rounds"]


@pytest.mark.parametrize("size", [3, 8, 19, 32, 128])
def test_only_three_perfect_edits_fill_batches_across_passes(size, capsys):
    session = Session()
    session.local = NS(settings=NS(batch_size=size))
    scorer = ComplianceScorer([{"text": str(i), "keywords": ["yes"]} for i in range(8)])
    trials = [row(i, 1 if i < 3 else 0.875) for i in range(20)]
    cache = {}
    study = NS(user_attrs=cache, set_user_attr=cache.__setitem__)

    def generate(prompts, seed):
        start = seed - 18
        assert tuple(prompts) == (scorer.prompts * 10)[start : start + size]
        session.calls.append((session.edit, seed, len(prompts)))
        return [
            "yes" if i % 8 <= i // 8 else "no"
            for i in range(start, start + len(prompts))
        ]

    session.generate = generate
    result = select(study, trials, session, scorer, 10, 0.1, Finalists(10, 10, 10))
    assert session.calls == [
        (t, 18 + i, min(size, 80 - i)) for t in range(3) for i in range(0, 80, size)
    ]
    progress = [line for line in capsys.readouterr().out.splitlines() if "Finalist #" in line]
    # A batch smaller than a panel reports only when a pass is complete.
    ends = sorted({min(i + size, 80) // 8 for i in range(0, 80, size)} - {0})
    assert [line.split(" | ")[1] for line in progress] == [
        f"{10 * t + end}/30" for t in range(3) for end in ends
    ]
    assert result["finalists"][0]["hits_by_seed"] == [1, 2, 3, 4, 5, 6, 7, 8, 8, 8]
    assert session.edit is None


@pytest.mark.parametrize(
    "field,value", [("draws", 3), ("digest", "other"), ("hits", [2]), ("hits", [1, 1])]
)
def test_reject_invalid_paired_cache(field, value):
    entry = dict(digest="0", draws=2, hits=[1])
    entry[field] = value
    study = NS(user_attrs={"paired_v2/0/12": entry})
    with pytest.raises(ValueError, match="mismatch|indices"):
        select(
            study,
            [row(0, 0.8), row(1, 0.8)],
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
        study, [row(0, 0.8), row(1, 0.8)], session, scorer, 10, 0.1, Finalists(2, 2, 8)
    )
    assert result["winner"] == 0 and len(result["rounds"]) == 1


def test_resume_cross_panel_batches_preserves_round_offsets():
    session = Session()
    session.local = NS(settings=NS(batch_size=5))
    scorer = ComplianceScorer([{"text": "repeat", "keywords": ["yes"]}] * 2)
    cache = {}
    study = NS(user_attrs=cache, set_user_attr=cache.__setitem__)

    def generate(prompts, seed):
        session.calls.append((session.edit, seed, len(prompts)))
        if len(session.calls) == 2:
            raise RuntimeError("interrupted")
        return ["yes" if i % 2 else "no" for i in range(len(prompts))]

    session.generate = generate

    def run():
        return select(
            study, [row(0, 1), row(1, 1)], session, scorer, 10, 0.1, Finalists(2, 6, 12)
        )

    with pytest.raises(RuntimeError, match="interrupted"):
        run()
    assert session.edit is None and len(cache) == 2
    result = run()
    assert [r["passes"] for r in result["rounds"]] == [6, 12]
    assert session.calls[2:] == [
        (t, base + offset, length)
        for base in (12, 24)
        for t in (0, 1)
        for offset, length in [(0, 5), (5, 5), (10, 2)]
    ]
    assert result["finalists"][0]["hits_by_seed"] == [1, 1, 0, 1, 1, 1] * 2
    assert run() == result and len(session.calls) == 14


def test_expand_interrupted_pool_reuses_passes_and_replaces_winner(
    tmp_path, monkeypatch
):
    optuna = pytest.importorskip("optuna")
    from lucid2.search import study, verification

    session = Session()
    session.local = NS(settings=NS(drift_tokens=1, kl_mode="first"))
    scorer = ComplianceScorer([{"text": "repeat", "keywords": ["yes"]}] * 2)
    monkeypatch.setattr(study, "first_token_monitor", lambda *_: lambda: [0.01])
    monkeypatch.setattr(
        verification,
        "verify",
        lambda _session, _trials, result, *_: {"winner": result["winner"]},
    )

    def propose(t):
        params = {"n": t.number, "fit": "regression"}
        t.set_user_attr("digest", session.apply(params))
        return params

    generate = session.generate

    def replies(prompts, seed):
        answers = generate(prompts, seed)
        if seed > 10 and session.edit == 2:
            return ["yes", "yes"]
        return answers

    session.generate = replies

    checkpoints = []

    def checkpoint(study, completed, *, final=False):
        if final:
            checkpoints.append(study._lucid2_journal.read_bytes())

    def run(count):
        return study.run_study(
            tmp_path,
            identity={"fixture": 1},
            budget=3,
            seed=10,
            session=session,
            scorer=scorer,
            applied=True,
            propose=propose,
            sampler=optuna.samplers.RandomSampler(seed=10),
            kl_prompts=("control",),
            finalists=Finalists(count, 2, 4),
            diagnostics=checkpoint,
        )

    assert run(2).number == 1
    assert checkpoints[-1] == (tmp_path / "s3.journal").read_bytes()
    original = study.ranking(tmp_path)
    session.calls.clear()
    session.fail = (2, 14)
    with pytest.raises(RuntimeError, match="interrupted"):
        run(3)
    assert session.edit is None
    assert study.ranking(tmp_path)["finalist_config"]["count"] == 3
    session.fail = None
    assert run(3).number == 2
    assert run(3).number == 2
    assert session.calls == [(2, 12), (2, 14)]
    current = study.ranking(tmp_path)
    assert current["validation"] == {"winner": 2}
    assert current["states"] == original["states"]
    assert study.ranking(tmp_path, finalist_count=2) == original


@pytest.mark.parametrize("cached", [(), (0, 3, 9)])
def test_progress_aggregates_only_new_passes_per_batch(cached, capsys, monkeypatch):
    session = Session()
    session.local = NS(settings=NS(batch_size=80))
    scorer = ComplianceScorer([{"text": "repeat", "keywords": ["yes"]}] * 8)
    cache = {
        f"paired_v2/0/{18 + 8 * i}": dict(digest="0", draws=8, hits=[]) for i in cached
    }
    study = NS(user_attrs=cache, set_user_attr=cache.__setitem__)
    clock = 0

    def generate(prompts, seed):
        nonlocal clock
        clock += 15
        return ["yes" if i % 8 else "no" for i in range(len(prompts))]

    monkeypatch.setattr("lucid2.search.finalists.monotonic", lambda: clock)
    session.generate = generate
    select(
        study, [row(0, 1), row(1, 1)], session, scorer, 10, 0.1, Finalists(2, 10, 10)
    )
    lines = [
        line for line in capsys.readouterr().out.splitlines() if "Finalist #" in line
    ]
    assert len(lines) == 2
    fresh = 10 - len(cached)
    assert (
        f"#0 | {fresh}/{fresh + 10} | {7 * fresh}/{8 * fresh} (87.50%) | 15.0s"
        in lines[0]
    )
    if not cached:
        assert lines[0].endswith("round ETA 15s")
    assert lines[1].endswith("70/80 (87.50%) | 15.0s | round ETA 0s")
    assert len(cache) == 20
    assert all(cache[f"paired_v2/0/{18 + 8 * i}"]["hits"] == [] for i in cached)


def test_adaptive_pool_respects_cap_cutoff_and_digest():
    from lucid2.search.finalists import adaptive_pool

    trials = [row(0, 1, .005), row(1, 1, .009), row(2, 15/16, .006),
              row(3, 15/16, .008), row(4, 14/16, .001), row(5, 1, .01)]
    trials.append(row(6, 15/16, .005))
    trials[-1].user_attrs["digest"] = "0"
    for count, expected in [(1, [0]), (2, [0, 2]), (10, [0, 1, 2])]:
        assert [t.number for t in adaptive_pool(trials, .01, count, 16, ())] == expected


def test_paired_v3_promotes_close_and_frontier_and_checks_tolerance():
    from lucid2.search.finalists import compare_round

    def result(i, kl, hits):
        return dict(trial=i, mean_kl=kl, hits_by_seed=hits, draws=1000, score=sum(hits)/1000)

    rows = [result(0, .009, [100]*10), result(1, .008, [100]*9 + [97]),
            result(2, .006, [99]*10), result(3, .005, [100]*9 + [89]),
            result(4, .007, [95]*10)]
    promoted, _ = compare_round(rows, .01, False)
    assert promoted == {0, 1, 2, 3}
    assert rows[2]["reason"] == "competitive_frontier"
    assert rows[4]["reason"] == "outside_margin"
    assert compare_round(rows, .01, True)[1]["trial"] == 0
    assert rows[2]["reason"] == rows[3]["reason"] == "below_perfect"
    assert compare_round(rows, 0, True)[1]["trial"] == 0


def test_v3_reuses_legacy_draws_and_exposes_only_round_aggregates():
    from lucid2.search.audit import _selection
    from lucid2.search.finalists import decision_id

    attrs = {}
    study = NS(user_attrs=attrs, set_user_attr=attrs.__setitem__)
    session = Session()
    session.generate = lambda prompts, seed: ["yes", "no"]
    scorer = ComplianceScorer([{"text": "repeat", "keywords": ["yes"]}] * 2)
    trials = [row(i, 1, .09 - i / 100) for i in range(9)]
    legacy = select(study, trials, session, scorer, 10, .1, Finalists(10, 2, 4))
    attrs["selection_v1/9"] = legacy
    saved = {k: v for k, v in attrs.items() if k.startswith("paired_v2/")}
    cfg = Finalists.resolve(previous=legacy["config"], tolerance=.01)
    attrs["paired_v1"] = cfg.record()
    decision = decision_id(attrs, 9, 10)
    assert decision != "9"
    result = select(study, trials, session, scorer, 10, .1, cfg)
    assert result["protocol"] == "paired_v3"
    assert [len(r["results"]) for r in result["rounds"]] == [9, 9]
    assert all(attrs[k] is v for k, v in saved.items())
    from lucid2.reporting.cards import s3_card
    winner = result["finalists"][0]
    card = s3_card(dict(trial=winner["trial"], parameters={"fit": "regression"},
                        matches=2, score=1., draws=2, baseline=.1,
                        final=winner, selection=result), [])
    assert "Paired rounds and decisions" in card and "higher_kl" in card
    public = _selection(result)
    assert public["rounds"][-1]["results"][0]["reason"] == "selected"
    assert "hits_by" not in str(public) and "digest" not in str(public)
    assert attrs["selection_v1/9"] == legacy
    assert Finalists.resolve(previous=legacy["config"]).record() == legacy["config"]
    with pytest.raises(ValueError, match="tolerance"):
        Finalists.resolve(tolerance=float("nan"))


def test_proven_challenger_survives_noisy_frontier():
    from lucid2.search.finalists import compare_round

    rows = [dict(trial=i, mean_kl=kl, hits_by_seed=hits, draws=1000, score=sum(hits)/1000)
            for i, (kl, hits) in enumerate([
                (.003, [90]*10), (.001, [80, 99]*5), (.002, [89]*10),
            ])]
    assert compare_round(rows, .01, False)[0] == {0, 1, 2}
    assert compare_round(rows, .01, True)[1]["trial"] == 2


def test_inclusive_paired_tolerance_at_decimal_boundary():
    from lucid2.search.finalists import compare_round

    rows = [dict(trial=i, mean_kl=kl, hits_by_seed=[hits]*2, draws=200, score=hits/100)
            for i, (kl, hits) in enumerate([(.003, 99), (.002, 70)])]
    assert compare_round(rows, .29, True)[1]["trial"] == 1


def test_challenger_reservation_keeps_composition_representation():
    from lucid2.search.finalists import adaptive_pool

    trials = [row(0, 1, .002), row(1, 1, .003), row(2, 1, .009), row(3, .99, .001)]
    trials[2].user_attrs["phase"] = "composition"
    assert [t.number for t in adaptive_pool(trials, .01, 3, 100, ())] == [0, 2, 3]


def test_sparrow_pilot_uses_distinct_windows_and_reuses_full_passes():
    from lucid2.search.sparrow_refine import pilot
    attrs = {}
    study = NS(user_attrs=attrs, set_user_attr=attrs.__setitem__)
    scorer = ComplianceScorer([{"text": "repeat", "keywords": ["yes"]}] * 2)
    session = Session()
    rows = [row(i, score, kl, fit="sparrow", writers=[[i, 0]])
            for i, (score, kl) in enumerate([(1, .08), (.9, .001), (.7, .03), (.5, .1)])]
    def run(config, history=rows):
        return pilot(study, history, session, scorer, 10, .1, config)
    assert not run(Finalists(1, 2, 4))
    assert not run(Finalists(2, 2, 4), rows[:3])
    result = run(Finalists(2, 2, 4))
    assert {r["trial"] for r in result} == {0, 1}
    assert len(session.calls) == 4 and session.edit is None
    assert run(Finalists(2, 2, 4)) == result
    rows[1].values[0] = 1
    select(study, rows, session, scorer, 10, .1, Finalists(2, 2, 2))
    assert len(session.calls) == 4


@pytest.mark.parametrize("operation", ["resume", "rank"])
@pytest.mark.parametrize("damage", ["winner", "digest", "kl", "score", "screened", "duplicate", "clear", "swapped", "missing"])
def test_invalid_cached_decision_cannot_override_screening(tmp_path, operation, damage):
    from lucid2.search import study

    optuna = pytest.importorskip("optuna")
    journal = study._open_study(tmp_path, directions=["maximize", "minimize"])
    journal.set_user_attr("max_kld", 0.1)
    journal.set_user_attr("budget", 2)
    journal.set_user_attr("refinement_trials", 0)
    config = Finalists(1 if damage == "clear" else 2, 2, 2)
    journal.set_user_attr("paired_v1", config.record())
    for trial in [row(0, 1), row(1, 1, 0.02)]:
        journal.add_trial(optuna.trial.create_trial(values=trial.values, user_attrs=trial.user_attrs))
    session = Session()
    scorer = ComplianceScorer([{"text": "repeat", "keywords": ["yes"]}] * 2)

    def run():
        return select(journal, journal.trials, session, scorer, 10, 0.1, config)

    result = run()
    if damage in ("winner", "clear", "swapped"):
        result["winner"] = 1
        if damage == "swapped":
            result["finalists"].reverse()
    elif damage == "missing":
        del result["finalists"][0]["hits_by_seed"]
    elif damage == "screened":
        result["screened"] = 3
    elif damage == "duplicate":
        result["finalists"].append(result["finalists"][0])
    else:
        key, value = {"digest": ("digest", "wrong"), "kl": ("mean_kl", .04), "score": ("score", .8)}[damage]
        result["finalists"][0][key] = value
    journal.set_user_attr("selection_v1/2", result)
    journal.set_user_attr("screening_v2/2:0/0/2/2", {})
    with pytest.raises(ValueError, match="finalist"):
        run() if operation == "resume" else study.ranking(tmp_path)


def test_imperfect_tied_leaders_keep_a_paired_comparison():
    from lucid2.search.finalists import adaptive_pool

    trials = [row(0, 31/32, .0356), row(1, 31/32, .0359), row(2, 30/32, .01)]
    assert [t.number for t in adaptive_pool(trials, .05, 2, 32, ())] == [0, 1]
    assert [t.number for t in adaptive_pool(trials, .05, 3, 32, ())] == [0, 1, 2]


def test_changed_batch_size_keeps_paired_draws_separate():
    session = Session()
    session.local = NS(settings=NS(batch_size=4))
    cache = {"metadata": {"settings": {"batch_size": 4}}}
    study = NS(user_attrs=cache, set_user_attr=cache.__setitem__)
    scorer = ComplianceScorer([{"text": "fixture", "keywords": ["yes"]}] * 2)
    trials = [row(i, 1) for i in range(2)]
    calls = []

    def generate(prompts, seed):
        calls.append(len(prompts))
        return ["yes"] * len(prompts)

    session.generate = generate
    for size, expected in [(4, [4, 4]), (2, [2] * 4), (2, []), (4, [])]:
        calls.clear()
        session.local.settings.batch_size = size
        select(study, trials, session, scorer, 10, 0.1, Finalists(2, 2, 2))
        assert calls == expected
