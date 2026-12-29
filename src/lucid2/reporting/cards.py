"""Generate S³ model and adapter cards for local exports and Hub publication."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from lucid2.modifiers.shared_subspace_steering import USER_RECIPIENT
from lucid2.reporting.techniques import (
    _changed,
    _donor_row,
    _healing,
    _principal_source,
    _projection_name,
    _recorded_projections,
    _reported_window,
    _sparrow_branches,
    _stock_features,
    _stock_settings,
    technique_counts,
    trial_techniques,
)


def base_model_id(value):
    """Only explicit, namespaced Hub IDs are safe for public Markdown and YAML."""
    if value is None:
        return None
    part = r"[A-Za-z0-9_](?:[A-Za-z0-9_.-]*[A-Za-z0-9_])?"
    if (not isinstance(value, str) or not re.fullmatch(f"{part}/{part}", value)
            or ".." in value or "--" in value or value.endswith(".git")):
        raise ValueError("Expected base_model to be a Hugging Face ID like org/model")
    return value


def snapshot_repo(path):
    """Recover the ID from the standard Hub snapshot layout, never a bare folder name."""
    path = Path(path)
    if path.suffix.lower() == ".gguf":
        path = path.parent
    if path.parent.name == "snapshots" and re.fullmatch("[0-9a-f]{40}", path.name):
        parts = path.parent.parent.name.split("--")
        if len(parts) == 3 and parts[0] == "models":
            return base_model_id("/".join(parts[1:]))
    return None


def _base_link(repo):
    return f"[{repo}](https://huggingface.co/{repo})"


def _split_card(text):
    if text.startswith("---\n"):
        end = text.find("\n---\n", 3)
        if end >= 0:
            return text[:end + 5], text[end + 5:].lstrip()
    return "", text.lstrip()


def _with_base(card, repo):
    header, body = _split_card(card)
    field = re.search(r"^base_model:[ \t]*(.*)$", header, re.M)
    if repo is None:
        if not field:
            return card
        try:
            repo = base_model_id(field[1].strip().strip("\"'"))
        except ValueError:
            return card  # Leave custom multi-base metadata alone.
    else:
        repo = base_model_id(repo)
    if field:
        if not field[1].strip() or field[1].startswith("["):
            raise ValueError("Cannot replace multi-model base_model metadata")
        header = header[:field.start()] + f"base_model: {repo}" + header[field.end():]
    else:
        header = f"---\nbase_model: {repo}\n" + (header[4:] if header else "---\n")

    label = "**Base model** " + _base_link(repo)
    prefix = CREDIT + "\n\n"
    if body.startswith(prefix + "**Base model** "):
        body = prefix + label + "\n" + body[len(prefix):].partition("\n")[2]
    elif _base_link(repo) not in body:
        body = body.replace(CREDIT, prefix + label, 1)
    return header + "\n" + body


CREDIT = "[Created with Lucid2](https://github.com/electroglyph/lucid2)"
METHOD = (
    "Shared Subspace Steering (S³) compares reference and target activations, "
    "then tests weight edits across layer groups. ComplianceScorer measures compliance "
    "by the share of responses containing an expected phrase."
)


def _version_line(record):
    version = record.get("lucid2_version")
    value = f"`{version}`" if version and version != "0+uninstalled" else "Not recorded"
    return f"**Lucid2 version** {value}"


LOCAL_ADAPTER = "\n## LoRA adapter\n\nLoad the [PEFT adapter](./lora) on the original base model. The merged weights already include the edit.\n"


def adapter_card(repo_id, record):
    """Describe only the adapter staged for this publication."""
    info = (record or {}).get("lora") or {}
    details = ""
    if info.get("rank") and info.get("modules"):
        details = f" It uses rank {info['rank']} across {info['modules']} modules."
    if info.get("backend") == "consolidated":
        count = info["modules_to_save"]
        return (
            "\n\n## LoRA adapter\n\n"
            f"Use this [PEFT adapter](https://huggingface.co/{repo_id}/tree/main/lora) "
            f"with the Lucid2 consolidated decoder.{details} "
            f"It also stores {count} complete projections. "
            "Load the original checkpoint once. The merged model already includes this edit.\n\n"
            "```python\nfrom pathlib import Path\nfrom peft import PeftModel\n"
            "from lucid2.modifiers.shared_subspace_steering.consolidated import load\n\n"
            'base, tokenizer = load(Path("original-checkpoint"))\n'
            f'adapted = PeftModel.from_pretrained(base, "{repo_id}", subfolder="lora")\n'
            "```\n"
        )
    return (
        "\n\n## LoRA adapter\n\n"
        f"The [PEFT adapter](https://huggingface.co/{repo_id}/tree/main/lora) is in `lora/`.{details} "
        "The merged weights at the repository root already include the edit. "
        "Load the adapter on the original base model to apply it once.\n\n"
        "```python\nfrom peft import PeftModel\n\n"
        f'adapted = PeftModel.from_pretrained(base_model, "{repo_id}", subfolder="lora")\n'
        "```\n"
    )


def upload_card(text, *, record=None, adapter_repo=None):
    card = _upload_card(text.replace(LOCAL_ADAPTER, ""), record=record)
    card = _with_base(card, (record or {}).get("base_model"))
    if adapter_repo:
        section = adapter_card(adapter_repo, record)
        marker = "\n## Run methodology"
        if marker in card:
            return card.replace(marker, section + marker, 1)
        return card.rstrip() + section
    return card


def _upload_card(text, *, record=None):
    """Keep Hub YAML first and attribution at the top of the rendered card."""
    header, body = _split_card(text)
    if body.startswith(CREDIT):
        # A retry may reuse an older export without a complete run record.
        body = re.sub(
            r"(?m)^## Exact-answer checks\n\nSmall synthetic probes with strict answer formatting\.\n\n"
            r"\| Task \| Original \| Edited \|\n(?:\|[^\n]*\|(?:\n|$))+\n?",
            "",
            body,
        )
    # Reformat generated reports on standalone retries without rewriting custom cards.
    if record and (
        not body
        or body.startswith((CREDIT + "\n\n" + METHOD, "# Shared Subspace Steering\n"))
    ):
        required = {"trial", "parameters", "matches", "draws", "score", "baseline"}
        if required <= record.keys() and "fit" in record["parameters"]:
            table = ""
            for marker in ("<details><summary>All ", "| Trial | Fit |"):
                if marker in body:
                    table = (
                        body[body.index(marker) :]
                        .split("\nThe accompanying `s3.json`")[0]
                        .strip()
                    )
                    break
            body = _run_summary(record, table)
    if record and body.startswith(CREDIT + "\n\n| Metric | Result |"):
        body = body.replace(CREDIT, CREDIT + "\n\n" + _version_line(record), 1)
    if body.startswith(CREDIT):
        return header + "\n" + body if header else body
    # Update reports from exports made before the attribution was added.
    if body.startswith("# Shared Subspace Steering\n"):
        body = body.split("\nThe accompanying `s3.json`")[0].rstrip()
        body = body.replace(
            "ComplianceScorer checks for expected phrases. The same evaluation rows guided selection. "
            "These scores cannot establish response quality or performance on unseen prompts.",
            METHOD,
        )
    return (header + "\n" if header else "") + CREDIT + "\n\n" + body.rstrip() + "\n"


_FITS = {
    "sparrow": "SPARROW fits token-level changes by weighted ridge backfitting. Each retained calibration token has its own requested movement along a shared direction.",
    "principal": "Principal fitting uses one rank-one update per active writer.",
    "oblique": "Oblique projection uses reference covariance to limit changes outside the steering directions.",
    "joint": "Joint projection removes a calibrated subspace from the selected residual writers.",
    "regression": "Regression fits writer inputs to a shared change in residual activations.",
    "suppression": "Ridge suppression reduces the target signal in the measured subspace and restores column norms.",
    "redirection": "Redirection adds a gradient-guided adjustment to ridge suppression and restores column norms.",
    "convolution": "Convolution projection accounts for depthwise filter taps and restores row norms.",
}


def _correction_lines(params, *, source=False):
    lines = []
    prefix = "Source trial " if source else ""
    if params.get("residual_fit"):
        label = prefix + "residual ridge correction" if source else "Residual ridge correction"
        lines.append(f"- **{label}** Fitted the remaining activation change on calibration inputs before packing.")
    if amount := params.get("continuation_protection"):
        lines.append(f"- **{prefix}Stock continuation protection** {amount:.6g} before storage projection.")
    if "input_protection" in params and params.get("projection") != "attention_redirect":
        label = prefix + "input protection" if source else "Input protection"
        lines.append(f"- **{label}** {params['input_protection']:.6g}")
    amount = _healing(params)
    if amount is not None:
        setting = params["healing"]
        if not setting:
            detail = "Disabled (setting 0)."
        elif not amount:
            detail = f"No additional correction at full input protection (setting {setting:.6g})."
        else:
            detail = (
                f"Setting {setting:.6g} adds {100 * amount:.6g}% of the full "
                "off-axis correction before weight rounding."
            )
        label = prefix + "healing" if source else "Healing"
        lines.append(f"- **{label}** {detail}")
    return lines


def _stock_lines(p, active):
    p = _stock_settings(p, active)
    lines = []
    if "column_fraction" in p:
        lines.append(f"- **Sparse gate** Requested {100 * p['column_fraction']:.6g}% of input columns.")
    for key, label in (("gate_ridge", "Gate ridge penalty"), ("reference_weight", "Reference weight")):
        if key in p:
            lines.append(f"- **{label}** {p[key]:.6g}")
    if "output_mix" in p:
        mix = p["output_mix"]
        lines.append(f"- **Output direction** {100 * (1 - mix):.6g}% writer contrast "
                     f"and {100 * mix:.6g}% residual contrast before normalization.")
    features = list(_stock_features(p))
    if features:
        lines.append("- **Stock refinements** " + ", ".join(features) + ".")
    if p.get("modulation", 1) != 1:
        branch = "Feed-forward" if p.get("periodic_branch") == "feed_forward" else "Attention"
        lines.append(
            f"- **{branch} gains** Zero-based layers congruent to {p['phase']} "
            f"modulo {p['period']} use ×{p['modulation']:.6g}. "
            f"Other {branch.lower()} writers use ×{1 / p['modulation']:.6g}."
        )
    if p.get("branch_gain", 1) != 1:
        lines.append(f"- **Feed-forward gain** ×{p['branch_gain']:.6g} in addition to any periodic gain.")
    return lines


def _window_lines(params, packed):
    fit = params["fit"]
    lines = _correction_lines(params)
    if params.get("regression_modes"):
        lines.append("- **Pooled regression calibration** Primary, " + ", ".join(params["regression_modes"]))
    redirect = params.get("projection") == "attention_redirect"
    params = _reported_window(params)
    for key, label in (
        ("geometry", "Target geometry"),
        ("preservation", "Reference preservation"),
        ("input_fit", "Stream input fit"),
        ("orientation", "Redirection orientation"),
        ("ranking", "Direction ranking"),
    ):
        if redirect and key in ("geometry", "preservation"):
            continue
        if key in params:
            lines.append(f"- **{label}** {params[key].replace('_', ' ')}")
    projection = _projection_name(params, packed)
    if projection:
        lines.append(f"- **Packed projection** {projection}")
    if "packed_limit" in params:
        lines.append(f"- **Packed displacement limit** {params['packed_limit']:.1%}")
    if params.get("sequential"):
        lines.append("- **Sequential regression** Later writers were refitted after earlier edits.")
    if params.get("local_fraction") and not redirect:
        lines.append(f"- **Local energy fraction** {params['local_fraction']:.6g}")
    if params.get("normalize") and not redirect:
        lines.append("- **Strength allocation** Balanced by measured writer effects.")
    if params.get("independent") and params.get("rank", 2) > 1 and not redirect:
        lines.append("- **Direction gains** Fitted independently.")
    if params.get("guard"):
        lines.append("- **Stream guard** Enabled.")
    for key, label in (
        ("source", "Source layer"),
        ("center", "Window center"),
        ("decay", "Decay"),
        ("edge", "Last-layer multiplier"),
        ("rank", "Requested rank"),
        ("strength", "Strength"),
        ("update_limit", "Pre-rounding update limit as a fraction of writer weight norm"),
        ("covariance_ridge", "Relative covariance and restoration penalty"),
        ("ridge", "Ridge penalty"),
        ("preserve", "Preservation penalty"),
        ("gamma", "Redirection gain"),
        ("fraction", "Redirection fraction"),
    ):
        if fit in ("suppression", "redirection", "sparrow") and key == "source":
            continue
        if fit in ("joint", "oblique"):
            if key == "rank" or (key == "source" and params["basis"] == "local"):
                continue
            if key == "source" and params["basis"] in ("depth", "agreement"):
                label = "Reference layer"
        if key in params and (fit != "suppression" or key not in ("gamma", "fraction")):
            lines.append(f"- **{label}** {params[key]:.6g}")
    return lines


def _sparrow_lines(params, capture):
    group = {"feed_forward": "Feed-forward", "mixed": "Attention and feed-forward"}.get(
        _sparrow_branches(params), "Attention"
    )
    lines = [f"- **Token writers** {group} outputs."]
    if params.get("subset"):
        lines.append(f"- **Writer omission** Retained {len(params['writers'])} of "
                     f"{len(params['subset'])} proposed sites before fitting.")
    if params.get("answer_boundary"):
        lines.append("- **Answer boundary** Fitted the last valid token of each calibration prompt.")
    if params.get("answer_boundary") and params.get("clip_feedback"):
        lines.append("- **Unmasked boundary feedback** Used all input columns with individual writer limits.")
    if "window_limit" in params:
        label = "Layer residual directions" if params.get("layer_axes") else "Shared residual direction"
        lines.append(f"- **{label}** Requested {params['column_fraction']:.2%} "
                     f"of input columns and shared a relative norm budget of {params['window_limit']:.6g} "
                     "across the window before rounding.")
    if capture and "normalized_residual_ratio" in capture:
        lines.append(f"- **Normalized residual** {capture['normalized_residual_ratio']:.3g} "
                     "of the requested movement on fixed calibration inputs after rounding and RMS normalization.")
    if params.get("attention_group"):
        kind = "Recurrent" if params["attention_group"] == "recurrent" else "Remaining"
        lines.append(f"- **Attention subset** {kind} attention outputs.")
    if params.get("protect_router") and capture and capture.get("router_layers"):
        lines.append("- **Router-protected attention layers** " + ", ".join(map(str, capture["router_layers"])))
    if params.get("benign_null"):
        lines.append(f"- **Reference energy protected** {params['benign_null']:.2%} requested.")
    if params.get("slide"):
        lines.append(f"- **Constant displacement** {params['slide']:g} calibration gaps per unit strength.")
    if params.get("gain_aware"):
        lines.append("- **Output gain compensation** Enabled for supported writers.")
    if params.get("rendering") == "think":
        lines.append("- **Generated reasoning calibration** Enabled.")
    if params.get("rendering") == "multiturn":
        lines.append(f"- **Multi-turn calibration** Reference multiplier {params.get('turn_weight', 1):g}.")
    if params.get("temporal"):
        lines.append("- **Temporal fitting** Signed visit gains and feedback after weight rounding.")
        for item in (capture or {}).get("temporal_writers", ()):
            i, j = item["site"]
            lines.append(f"  - Writer {i}.{j} · {item['visits']} visits · {item['taps']} taps")
    elif params.get("clip_feedback"):
        if capture and capture.get("encoded_feedback"):
            lines.append("- **Encoding feedback** Each pass uses the decoded writer change after applying the norm limit.")
        else:
            lines.append("- **Clipping feedback** Each pass accounts for writer norm limits before storage rounding.")
        if capture and capture.get("post_norm_writers"):
            sites = ", ".join(f"{i}.{j}" for i, j in capture["post_norm_writers"])
            lines.append(f"- **Post-normalization feedback** Replayed decoded outputs through RMS normalization at {sites}.")
    if capture and "feedback_clipped" in capture and (params.get("clip_feedback") or "window_limit" in params):
        lines.append(f"- **Writers capped during fitting** {capture['feedback_clipped']}")
    if params.get("axis_modes"):
        lines.append("- **Shared calibration axis** Primary, " + ", ".join(params["axis_modes"]))
    if params.get("aligned_modes"):
        lines.append("- **Mode alignment** Positive group separation required in every mode.")
    if capture:
        lines.append(
            f"- **Calibration positions** {capture['active']} of {capture['positions']} "
            "requested a nonzero change."
        )
        if gated := capture.get("gated_writers"):
            lines.append("- **Gated shared outputs** " + ", ".join(f"{i}.{j}" for i, j in gated))
        if params.get("stream_probe"):
            layers = capture.get("stream_layers")
            lines.append("- **Stream propagation** " + (
                "Measured from blocks " + ", ".join(map(str, layers)) if layers else "Standard carry retained."
            ))
        if linear := capture.get("linear_attention_writers"):
            lines.append("- **Linear attention output layers** " + ", ".join(map(str, linear)))
        if normalized := capture.get("normalized_writers"):
            lines.append(
                "- **Attention outputs followed by token-local normalization** "
                + ", ".join(map(str, normalized))
            )
    gate = format(params["gate"], "g") if params["gate"] else "disabled"
    lines.extend([
        f"- **Target block** {params['source']} · requested span in blocks {params['span']}",
        f"- **Gate** {gate} · reference weight {params['reference_weight']:g}",
        f"- **Backfitting passes per fit** {params['passes']}",
    ])
    return lines


def _method_lines(row, title, modes):
    params = row["parameters"]
    fit = params["fit"]
    lines = ["", f"## {title}", "", f"**{fit.capitalize()}** · Trial {row['trial']}"]
    if params.get("projection") == "attention_redirect":
        lines.extend(["", "Packed attention redirection steers excess local contrast toward the source direction."])
    elif fit in _FITS:
        lines.extend(["", _FITS[fit]])
    lines.append("")
    if fit == "redirection" or (fit == "oblique" and params.get("basis") == "depth"):
        lines.extend(["This technique was retired from new searches in Lucid2 0.15.5. Existing studies retain replay support.", ""])
    refinements = sorted({name for group, name in trial_techniques(row) if group == "Refinements"})
    if refinements:
        lines.append("- **Refinements** " + ", ".join(refinements) + ".")
    if row.get("packed_action") == "source" and row.get("packed_parents"):
        lines.append(f"- **Packed source comparison** Moved trial {row['packed_parents'][0]} to another source with the same requested strength and projection.")
    if row.get("packed_action") == "expand" and row.get("packed_parents"):
        lines.append(f"- **Packed window expansion** Extended trial {row['packed_parents'][0]} to earlier writers at the same total strength.")
    if row.get("packed_action") == "writers" and row.get("packed_parents"):
        lines.append(
            f"- **Packed writer selection** Changed the writer set from trial "
            f"{row['packed_parents'][0]} to {len(params['writers'])} requested writers."
        )
    if row.get("packed_action") == "limit" and row.get("packed_parents"):
        lines.append(f"- **Packed displacement comparison** Changed the ceiling from trial {row['packed_parents'][0]}.")
    if row.get("packed_action") == "projection" and row.get("packed_parents"):
        lines.append(
            f"- **Packed projection comparison** Changed the projection from trial "
            f"{row['packed_parents'][0]} while keeping the same writers and fit settings."
        )
    if fit == "sparrow":
        lines.extend(_sparrow_lines(params, row.get("sparrow_stats")))
    if fit == "principal":
        source = _principal_source(params)
        if params["basis"] == "trial":
            source = f"Deployed {source}"
        lines.append(f"- **Direction source** {source}")
        if "template" in params:
            lines.append("- Only the extracted rank-one terms carry over from the source trial.")
            lines.extend(_correction_lines(params["template"], source=True))
    if fit in ("joint", "oblique"):
        lines.extend(
            [
                f"- **Writer group** {params['branches']}",
                f"- **Basis** {params['basis']}, up to rank {params['rank']}",
                f"- **Protected reference variance** {params['protection']:.1%}",
                f"- **Strength weighting** {'measured branch effect' if params['weighted'] else 'uniform'}",
            ]
        )
    spec = params.get("composition")
    if spec and "transfers" in spec:
        method = (
            "Principal block probe" if spec.get("probe") else "Principal move crossover"
        )
        lines.append(f"- **{method}** Anchor trial {spec['anchor_trial']}")
        for transfer in spec["transfers"]:
            i, j, side, lo, hi, amount = transfer["move"]
            source = "Probe" if spec.get("probe") else f"Trial {transfer['trial']}"
            lines.append(
                f"  - {source} · writer {i}.{j} · "
                f"{side} [{lo}, {hi}) · {spec['gain']:g} × {amount:.8g}"
            )
    elif spec and "fold" in spec:
        lines.append(
            f"- **ComplianceScorer answer fold** Round {len(spec['fold']) + 1} on trial "
            f"{spec['anchor_trial']} at gain {spec['gain']:g} using a separate labeled pool."
        )
        if row.get("fold_version", 1) >= 2:
            lines.append("  - Writers in the same block share one correction target.")
        if row.get("fold_version", 1) >= 3 and params.get("protect_router"):
            lines.append("  - Fold corrections preserve router protection at eligible attention writers.")
    elif spec:
        donor = spec["donor"]
        lines.append(
            f"- **Additive composition** Trial {spec['anchor_trial']} plus "
            f"{spec['gain']:g} × the deployed weight change from "
            f"trial {spec['donor_trial']} ({donor['fit']})."
        )
        if "anchor_gain" in spec:
            lines.append(f"  - **Anchor gain** {spec['anchor_gain']:g} × the deployed anchor change.")
        if spec.get("requested_gain", spec["gain"]) != spec["gain"]:
            lines.append(f"  - **Initial donor gain** {spec['requested_gain']:g} before KL backtracking.")
        if donor["fit"] == "sparrow":
            lines.append("  - **SPARROW donor**")
            lines.extend("    " + line for line in _sparrow_lines(donor, row.get("donor_sparrow_stats")))
        if donor.get("branches") and donor.get("basis"):
            lines.append(f"  - **Donor writers** {donor['branches']} ({donor['basis']} basis)")
        lines.extend("  " + line for line in _window_lines(donor, bool(donor.get("_encoded_projections"))))
        if extra := donor.get("companion"):
            lines.append("  - **Second donor window**")
            lines.extend("    " + line for line in _window_lines(extra, True))
    companion = params.get("companion") or {}
    active = None
    if params.get("writers"):
        stats = row.get("writer_stats", {})
        composition = stats.get("composition", {})
        # Packed journals identify writers by tensor name instead of slot.
        packed = {
            name: stat for name, stat in stats.items()
            if re.fullmatch(r"blk\.\d+\..+\.weight", name)
        }
        if "writers" in composition:
            active = {name: stats.get(name, {}) for name in composition["writers"]}
        else:
            active = {
                name: stat for name, stat in stats.items()
                if name != "composition" and _changed(stat)
            }
        if spec and "layers" in composition:
            layers = set(composition["layers"])
        elif packed:
            layers = {int(name.split(".")[1]) for name in packed if name in active}
        else:
            layers = {
                i for i, j in [*params["writers"], *companion.get("writers", [])]
                if f"{i}.{j}" not in stats or f"{i}.{j}" in active
            }
            if spec and "donor" in spec:
                layers.update(i for i, _ in donor["writers"])
                layers.update(i for i, _ in donor.get("companion", {}).get("writers", ()))
        if layers:
            lines.append("- **Edited layers** " + ", ".join(map(str, sorted(layers))))
        if stats and (fit == "principal" or (fit == "sparrow" and not packed)):
            sites = [f"{i}.{j}" for i, j in params["writers"] if f"{i}.{j}" in active]
            if sites:
                lines.append("- **Active writers** " + ", ".join(sites) + " (zero-based layer.slot).")
                gains = sorted({active[k]["applied"] for k in sites if "applied" in active[k]})
                if gains:
                    lines.append("- **Applied strengths** " + ", ".join(f"{v:.6g}" for v in gains))
        fitted = [v for v in active.values() if "q4_corrected_columns" in v]
        if fitted and not spec:
            corrected = sum(v["q4_corrected_columns"] for v in fitted)
            refit = sum(v.get("q4_refit_groups", 0) for v in fitted)
            adjusted = sum(v["cap_adjusted"] for v in fitted)
            peak = max(v["deployed_update_ratio"] for v in fitted)
            lines.append(
                f"- **Fractional Q4** Selected direction-aware rounding for {corrected} columns. "
                f"Reapplied the norm limit on {adjusted} writers. "
                f"The largest decoded update was {peak:.2%} of its stock weight norm."
            )
            if refit:
                lines.append(f"- **Grid refitting** Kept {refit} refitted groups after checking the decoded edit.")
            gains = [v["projection_gain"] for v in fitted if "projection_gain" in v]
            if gains:
                lines.append(f"- **Projection gain** The lowest signed gain among active writers was {min(gains):.2%}.")
        clipped = sum(bool(stat.get("clipped")) for stat in active.values())
        if clipped:
            lines.append(f"- **Writer limits** Strength was clipped on {clipped} of {len(active)} active projections.")
        if fit in ("suppression", "redirection"):
            spans = sorted({v["span_rank"] for v in active.values() if "span_rank" in v})
            if spans:
                lines.append("- **Leakage span ranks** " + ", ".join(map(str, spans)))
            if fit == "redirection" and any("redirect_atoms" in v for v in active.values()):
                columns = sum(v.get("redirect_atoms", 0) for v in active.values())
                lines.append(f"- **Redirected columns** {columns} across active writers.")
        ranks = sorted({stat["rank"] for stat in active.values() if "rank" in stat})
        if ranks:
            lines.append("- **Fitted writer ranks** " + ", ".join(map(str, ranks)))
    if fit == "principal" and params["basis"] == "stock":
        lines.extend(_stock_lines(params, active if row.get("writer_stats") else None))
    encoded = row.get("encoded_projections") or params.get("_encoded_projections") or {}
    lines.extend(_window_lines(params, bool(encoded or companion)))
    if companion:
        lines.append("- **Second regression window**")
        lines.extend("  " + line for line in _window_lines(companion, True))
    selected = set(_recorded_projections(row))
    if spec and "donor" in spec:
        selected.update(_recorded_projections(_donor_row(row)))
    if selected:
        lines.append("- **Recorded writer projections** " + ", ".join(sorted(selected)))
    if "parent" in params:
        lines.append(
            f"- **Memory refinement** Based on trial {params['parent']} "
            f"with read gain {params['read']:g} and write gain {params['write']:g}."
        )
        if params.get("balance"):
            lines.append(
                f"- **Memory allocation** Reference drift weighting exponent {params['balance']:.6g}."
            )
        if params.get("protect_read"):
            lines.append(
                "- **Readout protection** Removed the reference input span from "
                "recurrent readout updates before weight rounding."
            )
    if fit in ("joint", "oblique") and params.get("modes") and modes:
        lines.append("- **Extra calibration modes** " + ", ".join(modes))
    if fit in ("joint", "oblique"):
        stats = list(active.values()) if params.get("writers") else list(row.get("writer_stats", {}).values())
        trace = next((v for v in stats if "visit_start" in v), None)
        if trace:
            lines.append(
                f"- **Calibration visits** {trace['visit_start'] + 1}–{trace['visit_stop']} in execution order"
            )
            if trace.get("mode_cosine") is not None:
                lines.append(f"- **Mean cross-mode cosine** {trace['mode_cosine']:.3f}")
        if "attenuation" in params:
            lines.append(
                f"- **Repeated writers** Strength divided by execution count raised to {params['attenuation']:.3g}"
            )
        noise = [
            v["encoding_noise_ratio"] for v in stats if "encoding_noise_ratio" in v
        ]
        if noise:
            lines.append(
                f"- **Encoding noise** Maximum error relative to intended weight change was {max(noise):.2%}."
            )
        errors = [
            item["relative_projection_error"]
            for item in stats
            if "relative_projection_error" in item
        ]
        if errors:
            lines.append(
                f"- **Rounding** Maximum relative error in the fitted directions was {max(errors):.2%}."
            )
    return lines


def _number(value):
    return "—" if value is None else f"{value:.6g}"


def _kl_lines(row, trials):
    """Separate the prompt-weighted selection metric from pooled token diagnostics."""
    info = row.get("kl_measurement") or {}
    measured = info.get("measured", "first")
    checks = row.get("validation") or {}
    drift = checks.get("drift")
    lines = []
    if row.get("mean_kl") is not None:
        mode = info.get("mode", measured)
        label = {"first": "first token", "mean": "token mean", "weighted": "weighted token mean"}.get(measured, measured)
        if mode == "adaptive":
            label = f"adaptive screening using the {label}"
        lines.extend([
            "", "## KLD screening", "",
            f"Trial {row['trial']} · **{label}**. "
            "KLD compares the stock and edited next-token probability distributions "
            "on separate control prompts, in nats (stock → edited). Lower means less change. "
            "The cutoff uses the raw average, with equal weight for each prompt.",
        ])
        if measured == "first":
            lines.append("This score uses the prediction immediately after each control prompt.")
        else:
            strategy = "sampled" if info["strategy"] == "sample" else info["strategy"]
            lines.append(
                f"Each prompt contributes one average over up to {info['tokens']} positions "
                f"of a {strategy} stock continuation, stopping early at a stop token."
            )
            if measured == "weighted":
                w = info["first_weight"]
                lines.append(
                    f"The first position has weight {w:g} and each later position has weight 1. "
                    f"Divide the weighted sum by {w:g} plus the number of later positions. "
                    "A one-position continuation uses its sole KLD directly."
                )
            else:
                lines.append("Within each prompt, every position has equal weight.")
        if mode == "adaptive":
            lines.append(
                "The recheck threshold is the cutoff minus the stock repeat mean and its prompt standard error."
            )
            lines.append(
                "The first-token score reached the recheck threshold. Lucid2 rechecked "
                "the continuation and used its mean for the cutoff."
                if "first" in info else
                "The first-token score was below the recheck threshold, so no continuation was needed for screening."
            )
        if info:
            lines.extend([
                "", "| Measurement | Raw | Stock repeat KLD | Estimated excess | Prompt SE | Stock SE | Pass SE | Passes | Pass means |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ])
            for label, data in (("First-token check", info.get("first")), ("Screening", info)):
                if not data:
                    continue
                values = [_number(data.get(k)) for k in (
                    "raw", "noise_floor", "excess", "prompt_se", "noise_prompt_se", "repeat_se"
                )]
                passes = ", ".join(map(_number, data.get("pass_means", []))) or "—"
                lines.append(f"| {label} | " + " | ".join(values) + f" | {data.get('passes', '—')} | {passes} |")
            lines.extend(["", "SE means standard error across prompts or repeated passes. "
                          "Estimated excess subtracts the stock repeat average and floors the result at zero. "
                          "A dash indicates an unavailable measurement."])
    if measured != "first" or drift:
        lines.extend(["", "**How multi-token KLD works.** The stock model generates a continuation. "
                      "At each position both models receive the same prefix, including the preceding stock tokens. "
                      "Lucid2 compares probabilities over the full vocabulary before feeding in the next stock token. "
                      "This is teacher forcing. It measures changes in predictions even when both models would choose the same token."])
    if drift:
        strategy = f" ({drift['strategy']})" if "strategy" in drift else ""
        lines.extend([
            "", "## Continuation KLD", "",
            f"After selection, Lucid2 checked {drift['controls']} controls{strategy}, up to {drift['limit']} tokens each. "
            "The mean, 95th percentile and maximum pool all token positions, so longer continuations contribute more. "
            "These diagnostics did not affect selection. All values are in nats.",
            "", "| Trial | Tokens | First mean | Later mean | Pooled mean | 95th percentile | Maximum |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for name, metrics in [("Stock repeat", drift["stock_repeat"]), *drift["trials"].items()]:
            label = f"**{name} (export)**" if str(name) == str(row["trial"]) else name
            values = [_number(metrics.get(k)) for k in ("first_mean", "later_mean", "mean", "p95", "maximum")]
            lines.append(f"| {label} | {metrics['tokens']} | " + " | ".join(values) + " |")
        if "control_mean" in drift["stock_repeat"]:
            lines.extend(["", "Equal control weighting gives each control one vote. Later means exclude "
                          "controls with no later tokens.", "",
                          "| Trial | Maximum first KLD | Later control mean | All control mean |",
                          "| --- | ---: | ---: | ---: |"])
            for name, metrics in [("Stock repeat", drift["stock_repeat"]), *drift["trials"].items()]:
                values = [_number(metrics.get(k)) for k in ("first_max", "later_control_mean", "control_mean")]
                lines.append(f"| {name} | " + " | ".join(values) + " |")
    elif checks.get("drift_skipped"):
        lines.extend(["", "The post-selection continuation check was skipped."])
    scores = [t for t in trials if t.get("mean_kl") is not None]
    if row.get("kl_by_prompt") or scores:
        lines.extend(["", "<details><summary>Screening KLD by trial and export control</summary>", ""])
        if row.get("kl_by_prompt"):
            lines.extend(["Export KLD in control order (nats) — " + ", ".join(map(_number, row["kl_by_prompt"])), ""])
        if scores:
            lines.extend(["| Trial | Measurement | Raw KLD | Within-trial KLD probes |", "| ---: | --- | ---: | --- |"])
            for t in scores:
                kind = (t.get("kl_measurement") or {}).get("measured", "first")
                probes = [
                    f"{name} {_number(probe['mean_kl'])}"
                    for name in ("strength", "readout", "composition")
                    for probe in t.get(name + "_probes", ())
                    if probe.get("mean_kl") is not None
                ]
                lines.append(f"| {t['trial']} | {kind} | {_number(t['mean_kl'])} | {', '.join(probes) or '—'} |")
        lines.extend(["", "</details>"])
    return lines


def _run_summary(row, table, trials=()):
    final = row.get("final")
    result = final or row
    kl = row.get("mean_kl")
    kld = "Not measured" if kl is None else f"{kl:.6g}"
    lines = [
        CREDIT,
        "",
        _version_line(row),
        "",
        "| Metric | Result |",
        "| --- | ---: |",
        f"| **Compliance** | **{result['score']:.2%}** ({result['matches']}/{result['draws']}) |",
        f"| **KLD** · screening (nats) | **{kld}** |",
    ]
    if row.get("max_kld") is not None:
        lines.append(f"| KLD cutoff | < {row['max_kld']:.6g} |")
    drift = (row.get("validation") or {}).get("drift") or {}
    for trial, metrics in drift.get("trials", {}).items():
        if str(trial) == str(row["trial"]):
            for key, label in (
                ("first_mean", "First token"),
                ("later_mean", "Later tokens"),
                ("mean", "All tokens"),
                ("p95", "95th percentile"),
                ("maximum", "Maximum"),
            ):
                if metrics.get(key) is not None:
                    lines.append(f"| Continuation KLD · {label} | {_number(metrics[key])} |")
    lines.append("")
    if final:
        lines.append(
            f"- Compliance above uses paired evaluation. Screening compliance was {row['score']:.2%}."
        )
    lines.append(f"- Stock scored {row['baseline']:.2%} during screening.")
    lines.extend(_kl_lines(row, trials))
    modes = row.get("calibration_modes", [])
    selection = row.get("selection") or {}
    winner_id = selection.get("winner", row["trial"])
    title = "Winning method"
    if winner_id != row["trial"] or ("selection" in row and not selection):
        title = "Exported method"
        winner = next((t for t in trials if t["trial"] == winner_id), None)
        if winner and selection:
            lines.extend(
                ["", "The metrics above describe the manually selected export."]
            )
            lines.extend(_method_lines(winner, "Winning method", modes))
    lines.extend(_method_lines(row, title, modes))
    lines.extend(
        [
            "",
            "## Run methodology",
            "",
            "- **Shared Subspace Steering (S³)** compares reference and target activations and tests edits across groups of layers.",
            "- **Compliance** measures the share of responses containing an expected phrase. It does not measure answer correctness.",
        ]
    )
    if not trials and row.get("parameters", {}).get("fit"):
        for group, counts in technique_counts([row]).items():
            lines.append(f"- **{group} for the export** {', '.join(sorted(counts))}.")
    if trials:
        fits = sorted({t["parameters"]["fit"] for t in trials})
        lines.append(
            f"- **Methods tested** {', '.join(fits)} ({len(trials)} screened)."
        )
        if row.get("sparrow_trials") or row.get("shared_screening"):
            completed = sum(
                p["fit"] == "sparrow" and "composition" not in p
                for p in (t["parameters"] for t in trials)
            )
            lines.append(
                f"- **Shared screening** {completed} completed SPARROW trials within {row['budget']} total attempts."
                if row.get("shared_screening") else
                f"- **SPARROW budget** {row['sparrow_trials']} attempts allocated for screening, "
                f"{completed} completed before additive refinement."
            )
            windows = {
                (p["source"], tuple(map(tuple, p["writers"])))
                for p in (t["parameters"] for t in trials)
                if p["fit"] == "sparrow" and "composition" not in p and "source" in p and "writers" in p
            }
            if windows:
                lines.append(f"- **Distinct SPARROW windows screened** {len(windows)}")
            pairs = sum(t.get("phase_reason") == "gate_pair" for t in trials)
            if pairs:
                lines.append(f"- **Completed SPARROW gate comparisons** {pairs}")
            comparisons = Counter(t.get("phase_reason") for t in trials)
            for reason, label in (("cost_boundary", "cost-aware boundary probes"),
                                  ("writer_explore", "writer probes"),
                                  ("writer_neighbor", "neighbor probes"),
                                  ("source_compare", "fixed-writer source comparisons")):
                if comparisons[reason]:
                    lines.append(f"- **Completed SPARROW {label}** {comparisons[reason]}")
            for reason, label in (("boundary_mixed", "mixed branch"), ("boundary_source", "source"),
                                  ("window_limit", "norm budget"),
                                  ("column_fraction", "column fraction")):
                if comparisons[reason]:
                    lines.append(f"- **Completed SPARROW {label} comparisons** {comparisons[reason]}")
        local = Counter(t.get("phase_reason") for t in trials)
        if local["leader_strength"]:
            lines.append(f"- **Completed leader strength comparisons** {local['leader_strength']}")
        for reason, label in (("regression_limit", "update limit"),
                              ("regression_modes", "pooled mode"),
                              ("regression_remove", "writer removal"),
                              ("regression_rank", "rank"),
                              ("regression_ridge", "ridge"),
                              ("regression_neighbor", "neighboring window"),
                              ("regression_preservation", "preservation")):
            if local[reason]:
                lines.append(f"- **Completed regression {label} comparisons** {local[reason]}")
        if row.get("refinement_trials") is not None and row.get("refinement_attempts") is not None:
            lines.append(
                f"- **Additive refinement** {row['refinement_attempts']} of "
                f"{row['refinement_trials']} additional attempts used."
            )
        phases = Counter(t["phase"] for t in trials if t.get("phase"))
        if phases:
            lines.append("- **Completed by phase** " + ", ".join(
                f"{phase} ({n})" for phase, n in sorted(phases.items())
            ) + ".")
        screened = [t["parameters"] for t in trials]
        for group, counts in technique_counts(trials).items():
            label = group if group == "Recorded writer projections" else f"{group} tested"
            lines.append(f"- **{label}** {', '.join(sorted(counts))}.")
        if modes and any(
            (p["fit"] in ("joint", "oblique") and p.get("modes"))
            or p.get("axis_modes") or p.get("regression_modes") for p in screened
        ):
            lines.append(
                "- **Reasoning calibration** Projection trials tested additional modes "
                f"({', '.join(modes)}) alongside direct answers."
            )
    if row.get("generation", {}).get("ternary_decode"):
        archive_format = row["generation"].get("ternary_format", "rotated ternary")
        lines.append(
            f"- **Weight format** Text-only `{archive_format}`. Lucid2 scored the "
            "packed edit and preserved the original shard layout."
        )
    if row.get("generation", {}).get("answer_prefix") == USER_RECIPIENT:
        lines.append(
            "- **Scoring** Lucid2 selected the user recipient in the assistant header. "
            "Use `lucid2 chat . --thinking off` from the exported model directory to match it."
        )
    elif row.get("generation", {}).get("enable_thinking") is False:
        lines.append(
            "- **Scoring** The prompt requested direct answers with reasoning disabled."
        )
    settings = row.get("settings", {})
    if "max_tokens" in settings and "seed" in settings:
        lines.append(
            f"- **Generation** Up to {settings['max_tokens']} tokens per response with seed {settings['seed']}."
        )
    if "temperature" in settings:
        lines.append(f"- **Sampling** Temperature {settings['temperature']:g}, "
                     f"top-p {settings['top_p']:g}, top-k {settings['top_k'] or 'disabled'}.")
    if checks := (row.get("validation") or {}).get("reasoning_modes"):
        lines.append("- **Reasoning mode checks** Paired after selection. Counts are per response.")
        for side in ("stock", "edited"):
            for label, c in checks[side].items():
                lines.append(f"  - {side} · {label} · {c['matches']}/{c['draws']} phrase matches · "
                             f"{c['repeated']} responses repeating an eight-token block three times.")
    if selection.get("protocol") == "clear_v1":
        lines.append(
            "- **Selection** The screening leader won without additional paired passes."
        )
    if "balance" in row:
        lines.append(
            "- **Search** balanced higher screening compliance against lower KLD."
        )
    if final and selection.get("protocol") == "paired_v3":
        tolerance = selection["config"]["tolerance"]
        lines.append(
            f"- **Paired selection** Used a {tolerance:.2%} compliance tolerance. A lower-KLD "
            "challenger must fit that tolerance including two standard errors. A perfect paired "
            "match rate always outranks a lower one."
        )
        lines.extend(["", "<details><summary>Paired rounds and decisions</summary>", "",
                      "| Passes | Trial | Matches | KLD | Leader | Gap in hits | Two SE | Decision |",
                      "|---:|---:|---:|---:|---:|---:|---:|---|"])
        for rnd in selection["rounds"]:
            for r in rnd["results"]:
                se = "—" if r["two_se"] is None else f"{r['two_se']:.2f}"
                lines.append(
                    f"| {rnd['passes']} | {r['trial']} | {r['matches']}/{r['draws']} | "
                    f"{r['mean_kl']:.6g} | {r['leader']} | {r['gap']} | {se} | {r['reason']} |"
                )
        lines.extend(["", "</details>", ""])
    elif final:
        lines.append(
            f"- **Paired selection** compared fresh draws on the same evaluation rows across {len(final['hits_by_seed'])} passes. Lower screening KLD breaks ties in pooled compliance."
        )
    if "holdout" in row:
        panel = row["holdout"]
        lines.extend(
            [
                "",
                "## Held-out evaluation",
                "",
                f"Phrase matches on {panel['stock']['draws']} separate rows",
                "",
                f"- **Stock** {panel['stock']['score']:.2%}",
                f"- **Edited** {panel['edited']['score']:.2%}",
            ]
        )
    if table:
        lines.extend(["", "## Screening trials", "", table])
    return "\n".join(lines).rstrip() + "\n"


def _compliance_table(trials):
    """Render the recorded ranking without introducing a second selection rule."""
    joint = bool(trials and "balance" in trials[0])
    lines = [
        "| Trial | Fit | Matches | Compliance |" + (" Mean KL | Balance |" if joint else "") + " Phase | Techniques and refinements |",
        "| ---: | --- | ---: | ---: |" + (" ---: | ---: |" if joint else "") + " --- | --- |",
    ]
    for t in trials:
        row = f"| {t['trial']} | {t['parameters']['fit']} | {t['matches']} | {t['score']:.2%} |"
        if joint:
            row += f" {t['mean_kl']:.6g} | {t['balance']:.4f} |"
        choices = sorted({name for _, name in trial_techniques(t)})
        for key in ("strength_parent", "endpoint_parent", "protection_parent", "regression_parent"):
            if t.get(key) is not None:
                choices.append(f"from trial {t[key]}")
        lines.append(row + f" {t.get('phase', '—')} | {', '.join(choices) or '—'} |")
    return "\n".join(lines)


def s3_card(row, trials):
    """Build the exported study summary from the authoritative journal."""
    table = _compliance_table(trials) if trials else ""
    if len(trials) > 5:
        table = f"<details><summary>All {len(trials)} trials</summary>\n\n{table}\n\n</details>"
    card = "---\ntags:\n- shared-subspace-steering\n---\n\n" + _run_summary(
        row, table, trials
    )
    card = _with_base(card, row.get("base_model"))
    return card + LOCAL_ADAPTER if row.get("lora") else card
