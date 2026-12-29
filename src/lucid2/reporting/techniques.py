# SPDX-License-Identifier: Apache-2.0
"""Shared technique labels for model cards and diagnostic reports."""

from collections import Counter, defaultdict

from ..modifiers.shared_subspace_steering import DEFAULT_UPDATE_LIMIT


def _healing(params):
    """Additional off-axis coefficient in shared_subspace_steering.oblique.fit."""
    if params["fit"] != "oblique" or "healing" not in params:
        return None
    return (1 - params.get("input_protection", 0.0)) * params["healing"]


def _changed(stat):
    return not stat.get("skipped") and stat.get("deployed_relative_norm") != 0


def _donor_row(row):
    # Apply the same final deployment mask to both component recipes.
    composition = row.get("writer_stats", {}).get("composition", {})
    return {
        "parameters": row["parameters"]["composition"]["donor"],
        "sparrow_stats": row.get("donor_sparrow_stats", {}),
        "writer_stats": {"composition": composition},
    }


def _recorded_projections(row):
    stats = row.get("writer_stats", {})
    deployed = stats.get("composition", {}).get("writers")
    encoded = row.get("encoded_projections") or row.get("parameters", {}).get("_encoded_projections", {})
    for name, item in encoded.items():
        if deployed is not None and name not in deployed:
            continue
        if not _changed(stats.get(name, {})):
            continue
        if isinstance(item, dict):
            item = item["method"] + " (" + item["variant"] + ")"
        yield item.replace("_", " ")


def _sparrow_branches(p):
    """Describe the retained sites even when the parent window was mixed."""
    if p.get("subset") and p.get("branches") == "mixed":
        slots = {bool(j) for _, j in p["writers"]}
        if len(slots) == 1:
            return "feed_forward" if True in slots else "attention"
    return p.get("branches")


def _reported_window(p):
    """Include implicit startup settings used by the actual fit."""
    if p["fit"] == "regression" and p.get("projection") != "attention_redirect":
        return {"geometry": "centroid", "preservation": "balanced", **p}
    if p["fit"] == "redirection":
        return {"orientation": "contrast", "ranking": "power", **p}
    return p


def _projection_name(params, packed):
    method = params.get("projection", "stochastic" if packed else "")
    return method.replace("_", " ")


def _principal_source(params):
    if params["basis"] == "stock":
        return "stock writer calibration"
    if params["basis"] == "adapter":
        return "supplied LoRA"
    return f"{params['template']['fit']} trial"


def _stock_settings(p, active=None):
    """An omission can retain the parent's settings after losing a branch."""
    if "writers" not in p:
        return p
    writers = {
        (i, j) for i, j in p["writers"] if active is None or f"{i}.{j}" in active
    }
    settings = p.copy()
    settings["reused_writers"] = [w for w in p.get("reused_writers", ()) if tuple(w) in writers]
    if not any(j for _, j in writers):
        settings.pop("branch_gain", None)
    feed_forward = p.get("periodic_branch") == "feed_forward"
    if not any(bool(j) == feed_forward for _, j in writers):
        settings.pop("modulation", None)
    settings["moves"] = [m for m in p.get("moves", ()) if tuple(m[:2]) in writers]
    return settings


def _stock_features(p):
    """Name the refinements enabled on the selected writers."""
    if p.get("reused_writers"):
        yield "all visits of reused writers"
    if p.get("subset"):
        yield "writer omission"
    if p.get("output_mix"):
        yield "residual contrast blending"
    if p.get("modulation", 1) != 1:
        branch = (
            "feed-forward"
            if p.get("periodic_branch") == "feed_forward"
            else "attention"
        )
        yield f"periodic {branch} gains"
    if p.get("branch_gain", 1) != 1:
        yield "relative feed-forward gain"
    moves = set()
    for _, _, side, start, stop, amount in p.get("moves", ()):
        if amount:
            kind = "coordinate" if stop - start == 1 else "block"
            moves.add(f"{side} {kind} adjustment")
    yield from sorted(moves)


def _tested_features(p):
    """Report only techniques enabled for the screened window."""
    fit = p["fit"]
    if p.get("companion"):
        yield "paired regression windows"
    if "parent" in p:
        yield "memory refinement"
        if p.get("protect_read"):
            yield "readout protection"
        if p.get("balance"):
            yield "reference drift weighting"
    if p.get("projection") == "attention_redirect":
        return
    if p.get("input_protection"):
        yield "input protection"
    if fit == "principal" and p.get("basis") == "stock":
        if "column_fraction" in p:
            yield "sparse gate fitting"
        yield from _stock_features(_stock_settings(p))
    if fit == "sparrow":
        yield "token-level backfitting"
        if p.get("answer_boundary"):
            yield "SPARROW answer boundary"
            if p.get("clip_feedback"):
                yield "SPARROW unmasked boundary feedback"
        if "window_limit" in p:
            yield "SPARROW shared norm budget"
            if p.get("layer_axes"):
                yield "SPARROW layer residual directions"
        if p.get("subset"):
            yield "SPARROW writer omission"
        if p.get("attention_group"):
            yield ("recurrent attention subset" if p["attention_group"] == "recurrent"
                   else "remaining attention subset")
        branches = _sparrow_branches(p)
        if branches == "feed_forward":
            yield "feed-forward token fitting"
        if branches == "mixed":
            yield "joint attention and feed-forward token fitting"
        if p.get("benign_null"):
            yield "reference subspace protection"
        if p.get("slide"):
            yield "constant SPARROW displacement"
        if p.get("gain_aware"):
            yield "SPARROW output gain compensation"
        if p.get("rendering") == "think":
            yield "generated reasoning calibration"
        if p.get("rendering") == "multiturn":
            yield "multi-turn calibration"
        if p.get("clip_feedback"):
            yield "clipping-aware backfitting"
        if p["gate"] > 0:
            yield "SPARROW gating"
    if fit in ("suppression", "redirection"):
        yield "column norm restoration"
    if fit == "convolution":
        yield "row norm restoration"
    if fit == "regression":
        if p.get("continuation_protection"):
            yield "stock continuation protection"
        if p.get("update_limit", DEFAULT_UPDATE_LIMIT) != DEFAULT_UPDATE_LIMIT:
            yield "adjusted regression update limit"
        for key, label in (
            ("sequential", "sequential regression"),
            ("guard", "stream guard"),
            ("local_fraction", "local energy allocation"),
            ("normalize", "writer effect balancing"),
        ):
            if p.get(key):
                yield label
        if p.get("independent") and p.get("rank", 2) > 1:
            yield "independent direction gains"
        if p.get("decay", 1) != 1 or p.get("edge", 1) != 1:
            yield "layer strength tapering"
    if fit in ("joint", "oblique"):
        if p.get("residual_fit"):
            yield "residual ridge correction"
        if p.get("modes"):
            yield "additional calibration modes"
        if p.get("weighted"):
            yield "measured branch weighting"
        if p.get("attenuation"):
            yield "visit attenuation"
        if p.get("protection"):
            yield "reference PCA"
        if _healing(p):
            yield "oblique healing"


def trial_techniques(trial):
    """Count a choice once even if both windows of a trial use it."""
    p = trial.get("parameters", {})
    if not p.get("fit"):
        return
    for key, label in (
        ("strength_parent", "strength refinement"),
        ("protection_parent", "input protection refinement"),
        ("endpoint_parent", "full protection comparison"),
    ):
        if trial.get(key) is not None:
            yield "Refinements", label
    if trial.get("phase_reason") == "pass_compare":
        yield "Refinements", "matched SPARROW pass comparison"
    if trial.get("direction_probe"):
        yield "Refinements", "principal direction probe"
    if trial.get("composition_probes"):
        yield "Refinements", "composition gain screening"
    stats = trial.get("sparrow_stats", {})
    if stats.get("encoded_feedback"):
        yield "Additional techniques", "decoded writer feedback"
    if stats.get("post_norm_writers"):
        yield "Additional techniques", "post-normalization feedback"
    if any(_changed(v) and v.get("q4_corrected_columns") for v in trial.get("writer_stats", {}).values()):
        yield "Additional techniques", "direction-aware fractional Q4 rounding"
    if any(_changed(v) and v.get("q4_refit_groups") for v in trial.get("writer_stats", {}).values()):
        yield "Additional techniques", "fractional Q4 grid refitting"
    if stats.get("router_layers"):
        yield "Additional techniques", "router-protected attention"
    if stats.get("gated_writers"):
        yield "Additional techniques", "gated shared output fitting"
    if stats.get("stream_layers"):
        yield "Additional techniques", "measured stream propagation"
    temporal = stats.get("temporal_writers", ())
    if any(item["visits"] > 1 for item in temporal):
        yield "Additional techniques", "repeated writer fitting"
    if any(item["taps"] > 1 for item in temporal):
        yield "Additional techniques", "causal filter fitting"
    if trial.get("sparrow_stats", {}).get("linear_attention_writers"):
        yield "Additional techniques", "linear attention output fitting"
    if trial.get("sparrow_stats", {}).get("normalized_writers"):
        yield "Additional techniques", "token-local normalization"
    if p.get("fit") == "sparrow" and p.get("passes", 1) > 1:
        yield "Refinements", "second backfitting pass"
    if trial.get("packed_action") == "writers":
        yield "Refinements", "packed writer selection"
    elif trial.get("packed_action") == "limit":
        yield "Refinements", "packed displacement comparison"
    elif trial.get("packed_action") == "tune":
        yield "Refinements", "packed strength tuning"
    elif trial.get("packed_action") == "combine":
        yield "Refinements", "packed window combination"
    elif trial.get("packed_action") == "source":
        yield "Additional techniques", "packed source comparison"
    elif trial.get("packed_action") == "expand":
        yield "Additional techniques", "packed window expansion"
    elif trial.get("packed_action") == "projection":
        yield "Additional techniques", "packed projection comparison"
    if p.get("regression_modes"):
        yield "Additional techniques", "pooled reasoning regression"
    if p.get("axis_modes"):
        yield "Additional techniques", "SPARROW shared reasoning axis"
    if "fold" in p.get("composition", {}):
        yield "Refinements", "ComplianceScorer answer folding"
    elif p.get("composition", {}).get("probe"):
        yield "Additional techniques", "principal block probe"
    elif "transfers" in p.get("composition", {}):
        yield "Additional techniques", "principal move crossover"
    elif "composition" in p:
        yield "Additional techniques", "additive composition"
        if "requested_gain" in p["composition"]:
            yield "Refinements", "SPARROW additive refinement"
            donor = p["composition"]["donor"]
            if (p["fit"] == donor["fit"] == "sparrow" and "gate" in p and "gate" in donor
                    and bool(p["gate"]) != bool(donor["gate"])):
                yield "Refinements", "gated and ungated SPARROW composition"
            if "anchor_gain" in p["composition"]:
                yield "Refinements", "KL-guided SPARROW pairing"
            if p["composition"].get("partial_overlap"):
                yield "Refinements", "early SPARROW pairing on partially overlapping writers"
            if p["composition"].get("disjoint"):
                yield "Refinements", "early SPARROW pairing on disjoint writers"
            if {p["fit"], p["composition"]["donor"]["fit"]} == {"sparrow", "joint"}:
                yield "Refinements", "joint and SPARROW composition"
        yield from trial_techniques(_donor_row(trial))
    fit = p["fit"]
    if fit in ("joint", "oblique") and p.get("basis"):
        yield f"{fit.capitalize()} bases", p["basis"]
    if fit == "principal" and p.get("basis"):
        yield "Principal sources", _principal_source(p)
    companion = p.get("companion")
    packed = bool(companion or trial.get("encoded_projections") or p.get("_encoded_projections"))
    for window in (p, companion):
        if not window:
            continue
        window = _reported_window(window)
        method = _projection_name(window, packed)
        if method:
            yield "Packed projections", method
        for feature in _tested_features(window):
            yield "Additional techniques", feature
        if window.get("projection") == "attention_redirect":
            continue
        for key, label in (
            ("geometry", "Regression targets"),
            ("preservation", "Regression preservation"),
            ("input_fit", "Stream input fits"),
            ("branches", "Writer groups"),
            ("orientation", "Redirection orientations"),
            ("ranking", "Redirection rankings"),
        ):
            if key in window:
                yield label, window[key].replace("_", " ")
    for name in _recorded_projections(trial):
        yield "Recorded writer projections", name
    if trial.get("strength_probes"):
        yield "Additional techniques", "KL strength screening"
    if trial.get("readout_probes"):
        yield "Additional techniques", "KL readout screening"


def technique_counts(trials):
    counts = defaultdict(Counter)
    for trial in trials:
        for group, name in sorted(set(trial_techniques(trial))):
            counts[group][name] += 1
    return {group: dict(values) for group, values in counts.items()}
