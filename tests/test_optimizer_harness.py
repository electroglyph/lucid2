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
