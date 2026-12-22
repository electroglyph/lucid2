# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest

from lucid2.search.composition import pairs
from lucid2.search.finalists import Finalists, shortlist


def row(n, writers, score, kl, **kw):
    return NS(
        number=n,
        values=(score, kl),
        user_attrs={
            "digest": str(n),
            "parameters": dict(fit="joint", writers=writers, **kw),
        },
    )


def test_rank_by_descendants_and_new_sites():
    base = [[0, 0], [1, 0]]
    donor = [[1, 0], [2, 1]]
    trials = [
        row(0, base, 0.5, 0.03),
        row(1, base, 1, 0.046, parent=0),
        row(2, donor, 0.375, 0.02),
        row(3, donor, 1, 0.067, parent=2),
        row(4, base, 1, 0.01),
        row(5, [[2, 2]], 1, 0.08),
    ]
    results = [
        {"trial": i, "matches": h} for i, h in [(1, 77), (3, 78), (4, 78), (5, 76)]
    ]

    def first():
        return tuple(t.number for t in next(pairs(trials, results, 0.1)))

    assert first() == (1, 2)
    results[1]["matches"] = 70
    assert first() == (1, 5)
    assert not list(pairs(trials, [], 0.1))


def test_tied_composition_gets_paired_slot():
    rows = [row(i, [[i, 0]], 1, 0.01 * (i + 1)) for i in range(4)]
    rows[-1].user_attrs["phase"] = "composition"
    assert [t.number for t in shortlist(rows, 0.1, 2)] == [0, 3]
    assert [t.number for t in shortlist(rows, 0.1, 1)] == [0]
    rows[-1].values = (0.9, 0.01)
    assert [t.number for t in shortlist(rows, 0.1, 2)] == [0, 1]


def test_overlap_restore_and_replay(tmp_path):
    torch = pytest.importorskip("torch")
    from lucid2.modifiers.shared_subspace_steering.engine import Session
    from lucid2.search.replay import replay

    class Edit(Session):
        def __init__(self):
            self.local = NS(
                model=torch.nn.ParameterList(
                    [
                        torch.nn.Parameter(torch.ones(2, 2, dtype=torch.bfloat16))
                        for _ in range(3)
                    ]
                )
            )
            self.original = {}
            self.codec = None

        def apply(self, p):
            if "composition" in p:
                return super().apply(p)
            assert not self.original
            self.writer_stats = {}
            self.factors = {}
            for i in p["sites"]:
                w = self.local.model[i]
                self.original[w] = w.clone()
                w.add_(p["shift"])
                self.factors[w] = True
            return str(p["shift"])

    spec = {
        "anchor_digest": "2",
        "donor_digest": "4",
        "gain": 0.5,
        "donor": {"sites": [1, 2], "shift": 4},
    }
    params = {"sites": [0, 1], "shift": 2, "composition": spec}
    session = Edit()
    weights = session.local.model
    digest = session.apply(params)
    assert [w[0, 0].item() for w in weights] == [3, 5, 3]
    assert list(session.factors) == [weights[0]]
    torch.save(weights.state_dict(), tmp_path / "combined.pt")
    session.restore()
    assert all((w == 1).all() for w in weights)
    assert replay(session, {"parameters": params}) == digest
    saved = torch.load(tmp_path / "combined.pt", weights_only=True)
    assert all(torch.equal(w, saved[k]) for k, w in weights.state_dict().items())
    session.restore()
    for key in ("anchor_digest", "donor_digest"):
        with pytest.raises(ValueError, match="digest mismatch"):
            session.apply(dict(params, composition=dict(spec, **{key: "bad"})))
        assert not session.original and all((w == 1).all() for w in weights)
    session.codec = object()
    assert not session.supports_composition
    with pytest.raises(ValueError, match="Invalid additive"):
        session.apply(params)


def test_independent_budget_and_backtracking(tmp_path, monkeypatch):
    optuna = pytest.importorskip("optuna")
    pytest.importorskip("torch")
    from lucid2.eval.scorers.compliance_scorer import ComplianceScorer
    from lucid2.search import study

    class Session:
        supports_composition = True
        local = NS()

        def __init__(self):
            self.writer_stats = {}

        edit = None
        calls = 0

        def apply(self, p):
            assert self.edit is None
            c = p.get("composition")
            self.edit = (p["i"], c["donor_trial"], c["gain"]) if c else (p["i"],)
            return str(self.edit)

        def restore(self):
            self.edit = None

        def generate(self, prompts, seed):
            self.calls += 1
            return [
                "yes" if self.edit and (seed == 42 or len(self.edit) > 1) else "no"
            ] * len(prompts)

        def kl(self):
            if not self.edit:
                return [0.0]
            return [0.01 if len(self.edit) == 1 else 0.15 * self.edit[-1]]

    session = Session()
    monkeypatch.setattr(study, "first_token_monitor", lambda *_: session.kl)

    def propose(t):
        p = {
            "i": t.number,
            "fit": "regression",
            "writers": [[t.number, 0]],
            "location": t.number,
        }
        t.set_user_attr("digest", session.apply(p))
        return p

    def run(budget, extra):
        return study.run_study(
            tmp_path,
            identity={"fixture": 1},
            budget=budget,
            refinement_trials=extra,
            seed=42,
            applied=True,
            session=session,
            scorer=ComplianceScorer([{"text": "fixture", "keywords": ["yes"]}]),
            sampler=optuna.samplers.RandomSampler(seed=42),
            propose=propose,
            kl_prompts=("control",),
            finalists=Finalists(2, 2, 2),
        )

    assert run(2, 0).number == 0
    assert run(2, 1).number == 2
    report = study.ranking(tmp_path)
    top = report["trials"][0]
    assert report["refinement_attempts"] == 1
    assert [p["gain"] for p in top["composition_probes"]] == [1, 0.5]
    assert top["mean_kl"] == 0.075
    calls = session.calls
    assert run(2, 1).number == 2 and calls == session.calls
    run(3, 1)
    run(3, 2)
    report = study.ranking(tmp_path)
    assert len(report["trials"]) == 5
    assert report["refinement_attempts"] == 2
    assert report["budget"] == 3 and report["refinement_trials"] == 2
    assert session.edit is None
    with pytest.raises(ValueError, match="increase"):
        run(3, 1)
    with pytest.raises(ValueError, match="nonnegative"):
        run(3, -1)


def test_pilot_preserves_diverse_parents_and_supported_pairs():
    from lucid2.search.composition import pilot_pool

    trials = [row(i, [[0, 0]], 1, 0.001 * i, basis="stock") for i in range(1, 31)]
    trials.extend(
        [
            row(31, [[1, 1]], 1, 0.05, basis="shared", parent=41),
            row(32, [[1, 2]], 1, 0.06, basis="local", parent=42),
            row(33, [[1, 2]], 1, 0.065, basis="local", parent=42),
            row(34, [[2, 2]], 1, 0.07, basis="local", parent=43),
        ]
    )
    pool = pilot_pool(trials, 0.1, 6)
    assert {t.number for t in pool} == {1, 2, 3, 31, 32, 34}
    evidence = [
        {"trial": t.number, "matches": 77 if t.number in (31, 34) else 65} for t in pool
    ]
    for j, parent in enumerate([42, 43]):
        t = row(
            51 + j,
            [[1, 1]],
            1,
            0.08 + j * 0.01,
            composition={"anchor_trial": 31, "donor_trial": parent},
        )
        t.user_attrs["phase"] = "composition"
        trials.append(t)
    assert [t.number for t in shortlist(trials, 0.1, 2, evidence=evidence)] == [31, 52]
