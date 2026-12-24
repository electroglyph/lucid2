# SPDX-License-Identifier: Apache-2.0
"""Offline optimizer benchmark. Exercise the real scheduler, journal, KL and scorer.

Run from the checkout with python tests/check_optimizer.py --output results.json.
Only this fixture and the reference strategy know the finite deployment grid.
"""

import argparse
import hashlib
from collections import Counter
from dataclasses import dataclass
from itertools import product
import json
from math import acosh, exp, hypot, log, sqrt
from pathlib import Path
from random import Random
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import optuna
import torch

from lucid2 import __version__
from lucid2.eval.scorers.compliance_scorer import ComplianceScorer
from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit
from lucid2.search.sampler import S3Sampler
from lucid2.search.schedule import locations, scheduler
from lucid2.search.study import ranking, run_study

CASES = (
    "tradeoff",
    "decoy",
    "needle",
    "clipping",
    "ties",
    "flat_kl",
    "flat_score",
    "uneven",
    "mixed",
    "unavailable",
    "noisy",
)
LEVELS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)
DRAWS = 32


@dataclass(frozen=True)
class Result:
    matches: int
    kl: float
    heldout: int


class Landscape:
    """A reversible model with known attainable match counts and first-token KL."""

    def __init__(self, case, seed):
        self.case = case
        self.current = None
        self.calls = self.scored = 0
        self.memory = {}
        self.local = SimpleNamespace(
            settings=SimpleNamespace(batch_size=2, system_prompt="", kl_mode="first"),
            get_logits=self.logits,
        )
        layers = list(range(8))
        self.windows = [(i, [i]) for i in layers] + [(i, [i, i + 1]) for i in layers]
        if case == "uneven":
            self.windows += [
                (0, list(range(a, b))) for a in range(1, 8) for b in range(a + 1, 9)
            ]
        dense = case in ("mixed", "unavailable")
        self.eligible = {(i, 0) for i in layers} if dense else set()
        self.convolutions = self.eligible
        self.injection = {} if dense else {i: torch.ones(2, 3) for i in layers}
        self.guards = {}
        self.g = {i: torch.eye(3).unsqueeze(0) for i in layers}
        self.b = {i: torch.zeros_like(self.g[i]) for i in layers}
        Random(seed).shuffle(layers)
        self.target = layers[0] if case != "decoy" else layers[-1] or 7
        self.optimal_width = 1 + seed % 2
        self.optimal_level = Random(seed).randrange(2, 7)
        self.domain = {}
        for base, idx in product(locations(self), range(len(LEVELS))):
            if case == "unavailable" and base["fit"] == "convolution":
                continue
            if base["fit"] == "regression":
                p = dict(base, strength=LEVELS[idx])
            elif base["fit"] == "convolution":
                p = dict(base, strength=.1 * 40 ** (idx / (len(LEVELS) - 1)))
            else:
                p = dict(base, preserve=10 ** (-3 + 5 * idx / (len(LEVELS) - 1)))
            self.domain.setdefault(self.key(p), p)
        self.truth = {k: self.outcome(k, seed) for k in self.domain}

    def key(self, p):
        fit = p["fit"]
        if fit == "regression":
            idx = min(
                range(len(LEVELS)), key=lambda j: abs(log(LEVELS[j] / p["strength"]))
            )
        elif fit == "convolution":
            idx = round(log(p["strength"] / .1, 40) * (len(LEVELS) - 1))
        else:
            idx = round((log(p["preserve"], 10) + 3) * (len(LEVELS) - 1) / 5)
        if self.case == "clipping":
            idx = min(idx, 3)
        return fit, p["source"], tuple(i for i, _ in p["writers"]), idx

    def outcome(self, key, seed):
        fit, source, writers, level = key
        width = len(writers)
        preferred = {"mixed": "convolution", "unavailable": "suppression"}.get(
            self.case, "regression"
        )
        error = (
            abs(source - self.target)
            + 2 * abs(width - self.optimal_width)
            + 5 * (fit != preferred)
        )
        distance = abs(level - self.optimal_level)
        hits = max(0, DRAWS - 2 * error - distance)
        kl = (1 + error) * (0.01 + 0.006 * distance**2)
        if self.case == "tradeoff":
            hits = max(0, min(DRAWS, 14 + 3 * level - error))
            kl = 0.001 * (1 + error) * 2**level
        elif self.case == "decoy" and source == 0:
            hits, kl = (27, 0.04) if level == 2 else (4, 1.0)
        elif self.case == "needle":
            hits, kl = (DRAWS, 0.001) if not error and not distance else (12, 0.2)
        elif self.case == "ties":
            hits, kl = 16, 0.1
        elif self.case == "flat_kl":
            kl = 0.0
        elif self.case == "flat_score":
            hits = 24
        heldout = hits
        if self.case == "noisy":
            jitter = Random(f"{seed}/{key}")
            hits = max(0, min(DRAWS, hits + jitter.randint(-6, 6)))
        return Result(hits, kl, heldout)

    def apply(self, p):
        assert self.current is None, "stock was not restored"
        self.calls += 1
        if self.case == "unavailable" and p["fit"] == "convolution":
            raise IneligibleFit("fixture has no usable convolution")
        self.current = self.key(p)
        assert self.current in self.truth
        return repr(self.current)

    def restore(self):
        self.current = None

    def logits(self, batch):
        # KL(uniform || softmax([-x, x])) = log(cosh(x)).
        k = self.truth[self.current].kl if self.current else 0.0
        x = acosh(exp(k))
        return torch.tensor([[-x, x]] * len(batch), dtype=torch.float64)

    def generate(self, prompts, seed):
        if self.current is None:
            return ["miss"] * len(prompts)
        self.scored += 1
        return [
            "hit" if i < self.truth[self.current].matches else "miss"
            for i in range(len(prompts))
        ]


def uniform(session, seed, startup, matched_count=None):
    """Same startup, then sample distinct attainable deployments without replacement."""
    initial = scheduler(session, startup, seed)
    keys = list(session.domain)
    Random(f"uniform-{seed}").shuffle(keys)

    def propose(trial):
        if trial.number < (startup if matched_count is None else matched_count):
            return initial(trial)
        used = {t.user_attrs.get("digest") for t in trial.study.trials}
        for k in keys:
            if repr(k) not in used:
                p = session.domain[k]
                trial.set_user_attr("digest", session.apply(p))
                return p
        return None

    return propose


def hypervolume(points):
    """Union of rectangles between (0,0) and each (match rate, preservation)."""
    area = height = 0.0
    for x, y in sorted(points, reverse=True):
        if y > height:
            area += x * (y - height)
            height = y
    return area


def metrics(session, rows):
    # Freeze the evaluation scale over the entire landscape, independent of policy.
    positive = [v.kl for v in session.truth.values() if v.kl > 0]
    scale = median(positive) if positive else 1.0

    def point(v, heldout=False):
        return (v.heldout if heldout else v.matches) / DRAWS, scale / (scale + v.kl)

    def utility(v, heldout=False):
        x, y = point(v, heldout)
        return 1 - hypot(1 - x, 1 - y) / sqrt(2)

    all_results = list(session.truth.values())
    optimum = max(map(utility, all_results))
    oracle_volume = hypervolume(map(point, all_results))
    values = [session.truth[session.key(r["parameters"])] for r in rows]
    for r, v in zip(rows, values):
        assert r["matches"] == v.matches and abs(r["mean_kl"] - v.kl) < 1e-10
    assert len({r["digest"] for r in rows}) == len(rows)
    assert not any(
        v.matches >= values[0].matches
        and v.kl <= values[0].kl
        and (v.matches > values[0].matches or v.kl < values[0].kl)
        for v in values
    )
    best = 0.0
    curve = []
    trace = []
    last_gain = 0
    longest_stall = 0
    for r, v in sorted(zip(rows, values), key=lambda pair: pair[0]["trial"]):
        if utility(v) > best:
            best = utility(v)
            last_gain = len(trace)
        longest_stall = max(longest_stall, len(trace) - last_gain)
        trace.append(
            dict(
                trial=r["trial"],
                parameters=r["parameters"],
                score=r["score"],
                mean_kl=r["mean_kl"],
                digest=r["digest"],
                phase=r.get("phase"),
                phase_reason=r.get("phase_reason"),
            )
        )
        curve.append(optimum - best)
    return dict(
        trial=rows[0]["trial"],
        score=rows[0]["score"],
        mean_kl=rows[0]["mean_kl"],
        oracle=optimum,
        selection_regret=optimum - utility(values[0]),
        search_regret=curve[-1],
        regret_curve=curve,
        longest_stall=longest_stall,
        trials_since_gain=len(trace) - 1 - last_gain,
        trace=trace,
        heldout_regret=max(utility(v, True) for v in all_results)
        - utility(values[0], True),
        frontier_coverage=hypervolume(map(point, values)) / oracle_volume,
        distinct=len(rows),
        duplicates=sum(r.get("duplicates", 0) for r in rows),
        sources=len({r["parameters"]["source"] for r in rows}),
        windows=len({str(r["parameters"]["writers"]) for r in rows}),
        fits=dict(Counter(r["parameters"]["fit"] for r in rows)),
        deployments=[r["digest"] for r in sorted(rows, key=lambda r: r["trial"])],
    )


def benchmark(directory, case, seed, budgets, startup, policy, matched_count=None):
    session = Landscape(case, seed)
    scorer = ComplianceScorer(
        [{"text": str(i), "keywords": ["hit"]} for i in range(DRAWS)]
    )
    if max(budgets) > len(session.domain):
        raise ValueError(f"{case} has only {len(session.domain)} distinct deployments")
    domain_id = hashlib.sha256(repr(sorted(session.truth.items())).encode()).hexdigest()
    start = perf_counter()
    for budget in budgets:
        proposal = (
            scheduler(session, startup, seed)
            if policy == "optimizer"
            else uniform(session, seed, startup, matched_count)
        )
        winner = run_study(
            directory,
            identity=dict(case=case, policy=policy, startup=startup),
            budget=budget,
            seed=seed,
            scorer=scorer,
            session=session,
            sampler=S3Sampler(seed=seed, n_startup_trials=startup or 0),
            propose=proposal,
            applied=True,
            kl_prompts=("control",),
            max_kld=1 + max(v.kl for v in session.truth.values()),
        )
        rows = ranking(directory)["trials"]
        assert len(rows) == session.scored == budget, (
            case,
            seed,
            policy,
            budget,
            len(rows),
        )
        assert winner.number == rows[0]["trial"] and session.current is None
        yield dict(
            version=__version__,
            domain_id=domain_id,
            startup=startup,
            case=case,
            seed=seed,
            policy=policy,
            budget=budget,
            attempts=session.calls,
            seconds=perf_counter() - start,
            **metrics(session, rows),
        )


def summarize(records):
    from statistics import fmean

    for budget in sorted({r["budget"] for r in records}):
        pairs = {}
        for r in records:
            if r["budget"] == budget:
                pairs.setdefault((r["case"], r["seed"]), {})[r["policy"]] = r
        left, right = zip(
            *[(pair["optimizer"], pair["uniform"]) for pair in pairs.values()]
        )
        print(f"Budget {budget}, {len(left)} pairs (optimizer / uniform)")
        for key in (
            "selection_regret",
            "search_regret",
            "heldout_regret",
            "frontier_coverage",
        ):
            print(
                f"  {key:20} {fmean(r[key] for r in left):.5f} / {fmean(r[key] for r in right):.5f}"
            )
        diffs = [
            a["selection_regret"] - b["selection_regret"] for a, b in zip(left, right)
        ]
        print(
            "  Selection wins / ties / losses",
            sum(x < 0 for x in diffs),
            diffs.count(0.0),
            sum(x > 0 for x in diffs),
        )


def compare(records, reference):
    """Compare only identical tasks, starting conditions and budgets."""

    def index(rows):
        return {
            (r["case"], r["seed"], r["budget"]): r
            for r in rows
            if r["policy"] == "optimizer"
        }

    current, previous = index(records), index(reference)
    if not current or current.keys() != previous.keys():
        raise ValueError("Comparison requires the same cases, seeds and budgets")
    paired = []
    for key, row in current.items():
        baseline = previous[key]
        if (row["domain_id"], row["startup"]) != (
            baseline["domain_id"],
            baseline["startup"],
        ):
            raise ValueError(
                "Comparison requires matching landscapes and startup budgets"
            )
        count = row["startup"]
        if count is None:
            count = sum(t["phase"] == "startup" for t in row["trace"])
            if count != sum(t["phase"] == "startup" for t in baseline["trace"]):
                raise ValueError("Comparison requires matching startup deployments")
        if row["deployments"][:count] != baseline["deployments"][:count]:
            raise ValueError("Comparison requires matching startup deployments")
        paired.append(
            dict(
                case=key[0],
                seed=key[1],
                budget=key[2],
                selection_delta=row["selection_regret"] - baseline["selection_regret"],
                search_delta=row["search_regret"] - baseline["search_regret"],
                frontier_delta=row["frontier_coverage"] - baseline["frontier_coverage"],
            )
        )
    return paired


def main():
    import contextlib
    import io
    from statistics import fmean

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 28, 47])
    parser.add_argument("--budgets", type=int, nargs="+", default=[8, 20])
    parser.add_argument("--startup", type=int, help="Override automatic startup")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--against", type=Path, help="Compare with a previous JSON result"
    )
    parser.add_argument(
        "--verify-resume",
        action="store_true",
        help="Also run each optimizer study uninterrupted",
    )
    args = parser.parse_args()
    if not 0 <= (args.startup or 0) < min(args.budgets) or args.budgets != sorted(
        set(args.budgets)
    ):
        parser.error("Use increasing budgets above a nonnegative startup count")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.cases)) != len(
        args.cases
    ):
        parser.error("Each case and seed must be unique")
    if args.against and args.against.resolve() == args.output.resolve():
        parser.error("Choose a different output file from the reference")
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    torch.set_num_threads(1)
    records = []
    print("Final selection regret per run (optimizer / uniform, lower is better)")
    for case, seed in product(args.cases, args.seeds):
        pair = []
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            initial = None
            count = args.startup
            for policy in ("optimizer", "uniform"):
                results = list(
                    benchmark(
                        Path(tmp) / policy,
                        case,
                        seed,
                        args.budgets,
                        args.startup,
                        policy,
                        matched_count=count,
                    )
                )
                if count is None:
                    count = sum(t["phase"] == "startup" for t in results[-1]["trace"])
                start = results[-1]["deployments"][:count]
                if initial is None:
                    initial = start
                assert initial == start, (case, seed, "startup diverged")
                if policy == "optimizer" and args.verify_resume:
                    full = next(
                        benchmark(
                            Path(tmp) / "full",
                            case,
                            seed,
                            [max(args.budgets)],
                            args.startup,
                            policy,
                        )
                    )
                    assert equivalent(results[-1], full), (
                        case,
                        seed,
                        "resume diverged",
                    )
                records.extend(results)
                pair.append(results[-1]["selection_regret"])
        print(case, seed, *(round(v, 5) for v in pair), flush=True)
    summarize(records)
    if args.against:
        deltas = compare(records, json.loads(args.against.read_text()))
        for key in ("selection_delta", "search_delta", "frontier_delta"):
            print(f"{key} versus reference {fmean(r[key] for r in deltas):+.5f}")
    args.output.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")


def equivalent(a, b):
    return {k: v for k, v in a.items() if k != "seconds"} == {
        k: v for k, v in b.items() if k != "seconds"
    }


if __name__ == "__main__":
    main()
