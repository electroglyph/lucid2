# SPDX-License-Identifier: Apache-2.0
"""Check the optimizer benchmark itself and keep inexpensive known-answer cases in CI."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("optuna")

from check_optimizer import Landscape, benchmark, compare, equivalent, hypervolume


def test_frontier_counts_overlap_once():
    assert hypervolume([(1, 0.4), (0.4, 1.0), (0.2, 0.2), (0.4, 1.0)]) == pytest.approx(
        0.64
    )


def test_grid_covers_traps_clipping_and_unavailable_fits():
    needle = Landscape("needle", 19)
    assert sum(v.matches == 32 for v in needle.truth.values()) == 1
    clipping = Landscape("clipping", 19)
    assert len(clipping.domain) < len(needle.domain)
    missing = Landscape("unavailable", 19)
    assert {k[0] for k in missing.domain} == {"regression", "suppression"}
    assert all(missing.key(p) == k for k, p in missing.domain.items())


def test_flat_exact_optimum_and_earliest_tie(tmp_path):
    row = next(benchmark(tmp_path, "ties", 3, [6], 4, "optimizer"))
    assert row["trial"] == 0
    assert row["longest_stall"] == row["trials_since_gain"] == 5
    assert [r["trial"] for r in row["trace"]] == list(range(6))
    assert row["selection_regret"] == 0 and row["frontier_coverage"] == 1


def test_known_optimum_reached_with_exhaustive_reference(tmp_path):
    n = len(Landscape("clipping", 2).domain)
    row = next(benchmark(tmp_path, "clipping", 2, [n], 2, "uniform"))
    assert row["distinct"] == n
    assert row["search_regret"] == pytest.approx(0)
    assert row["selection_regret"] == pytest.approx(0)
    assert row["frontier_coverage"] == pytest.approx(1)


@pytest.mark.parametrize("startup", [None, 0, 3])
def test_paired_resume_and_regression_comparison(tmp_path, startup):
    first, last = benchmark(
        tmp_path / "split", "decoy", 19, [4, 8], startup, "optimizer"
    )
    full = next(benchmark(tmp_path / "full", "decoy", 19, [8], startup, "optimizer"))
    count = startup
    if count is None:
        count = sum(t["phase"] == "startup" for t in last["trace"])
        assert 0 < count < 8
    other = next(
        benchmark(tmp_path / "uniform", "decoy", 19, [8], startup, "uniform", count)
    )
    assert equivalent(last, full)
    assert last["deployments"][:count] == other["deployments"][:count]
    assert last["search_regret"] <= first["search_regret"]
    assert compare([last], [full])[0]["selection_delta"] == 0
    with pytest.raises(ValueError, match="cases"):
        compare([last], [first])
    with pytest.raises(ValueError, match="landscapes"):
        compare([last], [dict(full, domain_id="other")])
    if not count:
        return
    with pytest.raises(ValueError, match="startup deployments"):
        compare([last], [dict(full, deployments=list(reversed(full["deployments"])))])


def test_search_leaves_a_misleading_startup_winner(tmp_path):
    start, end = benchmark(tmp_path, "decoy", 12, [4, 13], 4, "optimizer")
    assert start["trial"] == 0
    assert start["trace"][0]["parameters"]["source"] == 0
    later = end["trace"][4:]
    assert any(
        r["parameters"]["source"] == 0 and r["score"] < start["score"] for r in later
    )
    assert any(r["parameters"]["source"] >= 4 for r in later)
    assert len({r["parameters"]["source"] for r in later}) > 1


def test_over_limit_best_refined_into_feasible_edit(tmp_path):
    from check_optimizer import (
        ComplianceScorer,
        S3Sampler,
        run_study,
        scheduler,
        ranking,
    )

    class Boundary(Landscape):
        strength = None

        def apply(self, p):
            self.strength = p["strength"]
            return super().apply(p)

        def logits(self, batch):
            import math
            import torch

            kl = 0 if self.current is None else 0.2 * self.strength**2
            x = math.acosh(math.exp(kl))
            return torch.tensor([[-x, x]] * len(batch), dtype=torch.float64)

        def generate(self, prompts, seed):
            return ["hit" if self.current is not None else "miss"] * len(prompts)

    def probe(path, budgets):
        model = Boundary("tradeoff", 12)
        for budget in budgets:
            winner = run_study(
                path,
                identity={"fixture": "boundary"},
                budget=budget,
                seed=12,
                scorer=ComplianceScorer([{"text": "one", "keywords": ["hit"]}]),
                session=model,
                sampler=S3Sampler(seed=12, n_startup_trials=1),
                propose=scheduler(model, 1, 12, max_kld=0.1),
                applied=True,
                kl_prompts=("control",),
                max_kld=0.1,
            )
        rows = sorted(ranking(path)["trials"], key=lambda row: row["trial"])
        assert rows[0]["mean_kl"] > 0.1 > rows[1]["mean_kl"]
        assert rows[0]["parameters"]["writers"] == rows[1]["parameters"]["writers"]
        assert winner.number == 1
        return [r["digest"] for r in rows]

    assert probe(tmp_path / "full", [2]) == probe(tmp_path / "resume", [1, 2])


def test_boundary_search_revisits_distinct_windows_after_resume(tmp_path):
    """Synthetic compliance saturates while KL increases quadratically."""
    from math import exp
    from check_optimizer import (
        ComplianceScorer,
        DRAWS,
        LEVELS,
        Result,
        S3Sampler,
        ranking,
        run_study,
        scheduler,
    )

    class Saturating(Landscape):
        def outcome(self, key, seed):
            _, source, writers, level = key
            error = abs(source - self.target) + abs(len(writers) - self.optimal_width)
            strength = LEVELS[level]
            kl = 0.15 * (1 + 0.15 * error) * strength**2
            hits = round((1 - exp(-3 * strength)) * max(1, 30 - 3 * error))
            return Result(hits, kl, hits)

    def probe(path, budgets):
        for budget in budgets:
            model = Saturating("boundary", 55)
            winner = run_study(
                path,
                identity={"fixture": "saturating"},
                budget=budget,
                seed=55,
                scorer=ComplianceScorer(
                    {"text": str(i), "keywords": ["hit"]} for i in range(DRAWS)
                ),
                session=model,
                sampler=S3Sampler(seed=55, n_startup_trials=0),
                propose=scheduler(model, None, 55, max_kld=0.1),
                applied=True,
                kl_prompts=("control",),
                max_kld=0.1,
            )
        rows = {r["trial"]: r for r in ranking(path)["trials"]}
        assert winner is not None and rows[winner.number]["eligible"]
        assert len({r["digest"] for r in rows.values()}) == 12
        recovered = []
        for r in rows.values():
            parent = rows.get(r.get("strength_parent"))
            if parent and not parent["eligible"] and r["eligible"]:
                p = parent["parameters"]
                assert dict(r["parameters"], strength=p["strength"]) == p
                assert r["parameters"]["strength"] < p["strength"]
                recovered.append(p["source"])
        assert recovered
        return [
            (r["digest"], r.get("strength_parent"))
            for r in sorted(rows.values(), key=lambda r: r["trial"])
        ]

    assert probe(tmp_path / "full", [12]) == probe(tmp_path / "split", [6, 12])
