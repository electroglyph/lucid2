# SPDX-License-Identifier: Apache-2.0
"""Position-aware, noise-measured KL screening on fixed stock controls."""

from contextlib import ExitStack, contextmanager
from math import isfinite, sqrt
from statistics import fmean, stdev

# Deployment gains are applied in float32, down to its smallest subnormal.
MIN_GAIN = 2.0**-149


def deployment_history(history, limit):
    """Share exact deployed weights and rejected KL probes across search budgets."""
    seen, misses = set(), {}
    for trial in history:
        state = trial.state.name
        if state not in ("COMPLETE", "PRUNED"):
            continue
        attrs = trial.user_attrs
        if state == "COMPLETE" and attrs.get("digest"):
            seen.add(attrs["digest"])
        if limit is None:
            continue
        for field in ("strength_probes", "readout_probes", "gate_probes", "composition_probes"):
            for probe in attrs.get(field, ()):
                digest = probe.get("digest")
                if not digest:
                    continue
                if field == "composition_probes":
                    seen.add(digest)
                if "mean_kl" in probe and not probe["mean_kl"] < limit:
                    misses[digest] = probe["mean_kl"]
                    seen.add(digest)
    return seen, misses


def same_deployment(session, params, digest):
    """Check a smaller gain without running inference or leaving a live edit."""
    from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit

    try:
        return session.apply(params) == digest
    except IneligibleFit:
        return False
    finally:
        session.restore()


def retry_scale(probes, scale, same_at):
    """Advance across a rounding plateau only while its digest still matches."""
    digest = probes[-1].get("digest")
    if not digest:
        return scale
    repeats = 0
    for previous in reversed(probes[:-1]):
        if previous.get("digest") != digest:
            break
        repeats += 1
    if repeats >= 2:
        # A blind jump can overshoot the only usable gain and land on stock.
        jump = scale ** (repeats**2)
        if same_at(jump, digest):
            return jump * scale
    return scale


MODES = ("first", "mean", "weighted", "adaptive")
STRATEGIES = ("greedy", "sample")
DEFAULTS = {
    "kl_mode": "mean",
    "kl_tokens": 16,
    "kl_first_weight": 0.25,
    "kl_rechecks": 1,
    "drift_strategy": "greedy",
}


def policy(settings):
    options = {k: getattr(settings, k, v) for k, v in DEFAULTS.items()}
    if options["kl_mode"] not in MODES or options["drift_strategy"] not in STRATEGIES:
        raise ValueError("Unknown KL mode or drift strategy")
    n, retries, w = (
        options["kl_tokens"],
        options["kl_rechecks"],
        options["kl_first_weight"],
    )
    if type(n) is not int or n < 1 or type(retries) is not int or retries < 0:
        raise ValueError("KL tokens must be positive and rechecks nonnegative integers")
    if type(w) not in (int, float) or not isfinite(w) or not 0 <= w <= 1:
        raise ValueError("KL first-token weight must be in [0, 1]")
    options["kl_first_weight"] = float(w)
    return options


def standard_error(values):
    return stdev(values) / sqrt(len(values)) if len(values) > 1 else None


def aggregate(rows, weight):
    """Equal weight per control, including duplicate prompts and early EOS."""
    return [
        float(row[0])
        if len(row) == 1
        else float((row[0] * weight + row[1:].sum()) / (weight + len(row) - 1))
        for row in rows
    ]


def noise_band(floor):
    return floor["mean"] + (floor["prompt_se"] or 0.0)


def measure_panel(read, floor, limit, rechecks):
    """Repeat near the boundary. Only unadjusted measurements determine eligibility."""
    passes = [read()]
    raw = fmean(passes[0])
    band = noise_band(floor)
    if band > 0 and abs(raw - limit) <= band:
        passes.extend(read() for _ in range(rechecks))
    values = [fmean(column) for column in zip(*passes, strict=True)]
    raw = fmean(values)
    means = [fmean(row) for row in passes]
    return values, {
        "raw": raw,
        "noise_floor": floor["mean"],
        "noise_prompt_se": floor["prompt_se"],
        "pass_means": means,
        "excess": max(0.0, raw - floor["mean"]),
        "prompt_se": standard_error(values),
        "repeat_se": standard_error(means),
        "passes": len(passes),
    }


@contextmanager
def monitor(local, controls, seed, limit, first_token_monitor):
    settings = getattr(local, "settings", None)
    options = policy(settings)
    mode = options["kl_mode"]
    readers = {}
    with ExitStack() as stack:
        if mode in ("first", "adaptive"):
            readers["first"] = first_token_monitor(local, controls)
        if mode != "first":
            from .verification import reference_panel

            length = min(options["kl_tokens"], settings.max_tokens)
            panel = stack.enter_context(reference_panel(local, controls, seed, length))
            weight = options["kl_first_weight"] if mode == "weighted" else 1.0
            readers["weighted" if mode == "weighted" else "mean"] = lambda: aggregate(
                panel(), weight
            )
        floors = {}
        for name, read in readers.items():
            stock = read()
            floors[name] = {"mean": fmean(stock), "prompt_se": standard_error(stock)}
            print(
                f"[lucid2] Stock repeat KL ({name}) {floors[name]['mean']:.6g} nats",
                flush=True,
            )

        def measure():
            selected = "first" if mode == "adaptive" else mode

            def run(name):
                return measure_panel(
                    readers[name], floors[name], limit, options["kl_rechecks"]
                )

            values, info = run(selected)
            if mode == "adaptive":
                floor = floors["first"]
                if info["raw"] >= limit - noise_band(floor):
                    first = info
                    selected = "mean"
                    values, info = run(selected)
                    info["first"] = first
            info.update(mode=mode, measured=selected)
            if selected != "first":
                info.update(
                    tokens=length,
                    first_weight=weight,
                    strategy=options["drift_strategy"],
                )
            return values, info

        yield measure, floors
