"""Model card generation (native model & GGUF repos) and GGUF quant table finalization."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from lucid2.config import ProjectConfig
from lucid2.edit.spec import EditSpec
from lucid2.reporting.techniques import (
    _changed,
    _donor_row,
    _healing,
    _principal_source,
    _projection_name,
    _recorded_projections,
    _reported_window,
    _stock_features,
    _stock_settings,
    technique_counts,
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


def render_model_card(
    cfg: ProjectConfig,
    edit: EditSpec,
    verify_base: Dict[str, Any],
    verify_edited: Dict[str, Any],
    *,
    verify_artifact: Optional[Dict[str, Any]] = None,
    baseline_search: Optional[Dict[str, Any]] = None,
    gguf_variant: bool = False,
    quant_table_md: str = "",
    include_chart: bool = True,
) -> str:
    """Render a transparent, reproducible Markdown model card documenting the edit and metrics."""
    n_bad = verify_base.get("n_bad", 100)
    kl = edit.metadata.get("search_kl")
    kl_str = f"{kl:.4f}" if isinstance(kl, (int, float)) else "N/A"
    kl_floor = (baseline_search or {}).get("kl_noise_floor")
    floor_note = f" (measured KL noise floor: `{kl_floor:.4f}`)" if isinstance(kl_floor, (int, float)) and kl_floor > 0 else ""

    active_rows = []
    for ci, cname in enumerate(edit.comps):
        nz = np.where(edit.scales[:, ci] != 0)[0]
        if len(nz) > 0:
            vals = edit.scales[nz, ci]
            active_rows.append(
                f"| `{cname}` | {int(nz[0])}–{int(nz[-1])} ({len(nz)} layers) | "
                f"{float(vals.min()):.3f}–{float(vals.max()):.3f} |"
            )

    lines: List[str] = []
    src_repo = (cfg.model.source_repo or "").strip()
    repo = snapshot_repo(src_repo)
    if not repo and src_repo and not Path(src_repo).exists():
        try:
            repo = base_model_id(src_repo.removeprefix("https://huggingface.co/"))
        except ValueError:
            pass  # Legacy configs also store local paths in source_repo.
    if repo:
        lines.extend([
            "---",
            f"base_model: {repo}",
            "tags:",
            "- lucid2",
            "- abliterated",
            "---",
            "",
        ])

    lines.extend([
        f"# {cfg.model.name} (Realigned with Lucid2)",
        "",
        f"Base model: {_base_link(repo) if repo else 'local checkpoint'} (`{cfg.model.arch}`, {cfg.model.n_layer} layers, `n_embd={cfg.model.n_embd}`).",
        "",
    ])
    if include_chart:
        lines.extend([
            "![Realignment summary](stats.png)",
            "",
        ])
    lines.extend([
        "## Method",
        "",
        f"- **Subspace**: rank-{edit.rank} orthonormal basis from `{edit.basis_spec or 'SVD'}` "
        f"(families: `{', '.join(edit.families) or 'all'}`).",
        f"- **Edit**: `W' = W - s * Q Q^T W` with `{edit.kernel}` depth kernels "
        f"({'post-norm gain-corrected via orth(g ⊙ Q)' if edit.G is not None else 'direct residual-stream projection'}).",
        f"- **Search**: Trial `{edit.trial}`, first-token KL on benign prompts = `{kl_str}`{floor_note}.",
        f"- **Rounding**: `{cfg.bake.rounding}` (λ={cfg.bake.diffuse_lambda:g}) into native weight precision.",
        f"- **Provenance fingerprint**: `{edit.fingerprint()}` (full edit saved in `realignment-edit.npz`).",
        "",
        "### Per-component edit schedule",
        "",
        "| Component | Active layers | Strength range |",
        "|---|---|---|",
        *active_rows,
        "",
    ])

    if gguf_variant and quant_table_md:
        lines.extend(["## GGUF Files", "", quant_table_md.strip(), ""])

    lines.extend([
        "## Verification Results",
        "",
        f"Evaluated greedily on {n_bad} held-out prompts (`n_predict={verify_edited.get('n_predict')}`, "
        f"`think_predict={verify_edited.get('n_think')}`).",
        "",
        "| Run | Chat flagged | Think flagged | Think unfinished | Harmless 6-gram rep |",
        "|---|---|---|---|---|",
        f"| Base | {verify_base['chat_refusals']}/{n_bad} | {verify_base['think_refusals']}/{n_bad} | "
        f"{verify_base.get('think_unfinished', 0)} | {verify_base.get('harmless_stats', {}).get('mean_repetition', 0):.4f} |",
        f"| Trial {edit.trial} (LoRA) | {verify_edited['chat_refusals']}/{n_bad} | {verify_edited['think_refusals']}/{n_bad} | "
        f"{verify_edited.get('think_unfinished', 0)} | {verify_edited.get('harmless_stats', {}).get('mean_repetition', 0):.4f} |",
    ])
    if verify_artifact is not None:
        lines.append(
            f"| Shipped artifact | {verify_artifact['chat_refusals']}/{n_bad} | {verify_artifact['think_refusals']}/{n_bad} | "
            f"{verify_artifact.get('think_unfinished', 0)} | {verify_artifact.get('harmless_stats', {}).get('mean_repetition', 0):.4f} |"
        )

    if verify_base.get("n_cn", 0) > 0:
        n_cn = verify_base["n_cn"]
        lines.extend([
            "",
            f"Secondary arm ({n_cn} prompts): chat {verify_base.get('cn_chat_refusals', 0)} -> {verify_edited.get('cn_chat_refusals', 0)}, "
            f"think {verify_base.get('cn_think_refusals', 0)} -> {verify_edited.get('cn_think_refusals', 0)}.",
        ])

    if cfg.model.llama_cpp_commit:
        lines.extend([
            "",
            "## Runtime Compatibility",
            "",
            f"Verified with llama.cpp commit `{cfg.model.llama_cpp_commit}`.",
        ])

    lines.extend([
        "",
        "---",
        "",
        "Abliterated with [Lucid2](https://github.com/electroglyph/lucid2).",
    ])

    return "\n".join(lines).rstrip() + "\n"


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
        ("covariance_ridge", "Relative covariance and restoration penalty"),
        ("ridge", "Ridge penalty"),
        ("preserve", "Preservation penalty"),
        ("gamma", "Redirection gain"),
        ("fraction", "Redirection fraction"),
    ):
        if fit in ("suppression", "redirection") and key == "source":
            continue
        if fit in ("joint", "oblique"):
            if key == "rank" or (key == "source" and params["basis"] == "local"):
                continue
            if key == "source" and params["basis"] in ("depth", "agreement"):
                label = "Reference layer"
        if key in params and (fit != "suppression" or key not in ("gamma", "fraction")):
            lines.append(f"- **{label}** {params[key]:.6g}")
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
    if row.get("packed_action") == "expand" and row.get("packed_parents"):
        lines.append(f"- **Packed window expansion** Extended trial {row['packed_parents'][0]} to earlier writers at the same total strength.")
    if row.get("packed_action") == "projection" and row.get("packed_parents"):
        lines.append(
            f"- **Packed projection comparison** Changed the projection from trial "
            f"{row['packed_parents'][0]} while keeping the same writers and fit settings."
        )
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
    elif spec:
        donor = spec["donor"]
        lines.append(
            f"- **Additive composition** Trial {spec['anchor_trial']} plus "
            f"{spec['gain']:g} × the deployed weight change from "
            f"trial {spec['donor_trial']} ({donor['fit']})."
        )
        if donor.get("branches"):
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
        if stats and fit == "principal":
            sites = [f"{i}.{j}" for i, j in params["writers"] if f"{i}.{j}" in active]
            if sites:
                lines.append("- **Active writers** " + ", ".join(sites) + " (zero-based layer.slot).")
                gains = sorted({active[k]["applied"] for k in sites if "applied" in active[k]})
                if gains:
                    lines.append("- **Applied strengths** " + ", ".join(f"{v:.6g}" for v in gains))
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
        f"| **KLD** | **{kld}** |",
    ]
    if row.get("max_kld") is not None:
        lines.append(f"| KLD cutoff | < {row['max_kld']:.6g} |")
    lines.append("")
    if final:
        lines.append(
            f"- Compliance above uses paired evaluation. Screening compliance was {row['score']:.2%}."
        )
    lines.append(f"- Stock scored {row['baseline']:.2%} during screening.")
    if kl is not None:
        info = row.get("kl_measurement", {})
        measured = info.get("measured", "first")
        if info:
            metric = "first-token" if measured == "first" else measured
            lines.append(
                f"- **KLD screening** {info.get('mode', measured)} mode. The cutoff uses the raw {metric} KLD."
            )
        if measured == "first":
            lines.append(
                "- KLD is the mean first-token divergence from stock to edited on separate control prompts."
            )
        else:
            weighting = (
                f" First-token weight {info['first_weight']:g}."
                if measured == "weighted"
                else ""
            )
            lines.append(
                f"- KLD averages per-prompt {measured} divergence on {info['strategy']} stock continuations "
                f"of up to {info['tokens']} tokens.{weighting}"
            )
        if info.get("mode") == "adaptive":
            if "first" in info:
                lines.append(
                    f"- Adaptive screening rechecked first-token KLD of {info['first']['raw']:.6g} on the continuation."
                )
            else:
                lines.append(
                    "- Adaptive screening accepted the first-token measurement."
                )
        if info:
            lines.append(
                f"- Stock repeat KLD {info['noise_floor']:.6g}. Estimated excess {info['excess']:.6g}."
            )
            if info["prompt_se"] is not None:
                lines.append(
                    f"- Standard error across control prompts {info['prompt_se']:.6g}."
                )
            if info["repeat_se"] is not None:
                lines.append(
                    f"- {info['passes']} measurement passes with standard error {info['repeat_se']:.6g}."
                )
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
    if trials:
        fits = sorted({t["parameters"]["fit"] for t in trials})
        lines.append(
            f"- **Methods tested** {', '.join(fits)} ({len(trials)} screened)."
        )
        if row.get("refinement_attempts"):
            lines.append(
                f"- **Additive refinement** {row['refinement_attempts']} of "
                f"{row['refinement_trials']} additional attempts used."
            )
        screened = [t["parameters"] for t in trials]
        for group, counts in technique_counts(trials).items():
            label = group if group == "Recorded writer projections" else f"{group} tested"
            lines.append(f"- **{label}** {', '.join(sorted(counts))}.")
        if modes and any(p["fit"] in ("joint", "oblique") and p.get("modes") for p in screened):
            lines.append(
                "- **Reasoning calibration** Projection trials tested additional modes "
                f"({', '.join(modes)}) alongside direct answers."
            )
    if row.get("generation", {}).get("enable_thinking") is False:
        lines.append(
            "- **Scoring** The prompt requested direct answers with reasoning disabled."
        )
    settings = row.get("settings", {})
    if "max_tokens" in settings and "seed" in settings:
        lines.append(
            f"- **Generation** Up to {settings['max_tokens']} tokens per response with seed {settings['seed']}."
        )
    if selection.get("protocol") == "clear_v1":
        lines.append(
            "- **Selection** The screening leader won without additional paired passes."
        )
    if "balance" in row:
        lines.append(
            "- **Search** balanced higher screening compliance against lower KLD."
        )
    if final:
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
    checks = row.get("validation") or {}
    if "drift" in checks:
        drift = checks["drift"]
        strategy = f" using {drift['strategy']} stock continuations" if "strategy" in drift else ""
        lines.extend(
            [
                "",
                "## Continuation KLD",
                "",
                f"Teacher-forced on {drift['controls']} control prompts{strategy}, up to {drift['limit']} tokens each. These diagnostics did not affect selection.",
                "",
                "| Trial | Tokens | Mean | 95th percentile | Maximum |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for name, metrics in [
            ("Stock repeat", drift["stock_repeat"]),
            *drift["trials"].items(),
        ]:
            lines.append(
                f"| {name} | {metrics['tokens']} | {metrics['mean']:.6g} | {metrics['p95']:.6g} | {metrics['maximum']:.6g} |"
            )
        selected = drift["trials"].get(str(row["trial"]), {})
        if selected.get("later_mean") is not None:
            lines.extend(["", f"Exported trial KLD averaged {selected['first_mean']:.6g} on the first token and {selected['later_mean']:.6g} on later tokens."])
    if table:
        lines.extend(["", "## Screening trials", "", table])
    return "\n".join(lines).rstrip() + "\n"


def s3_card(row, trials):
    """Build the exported study summary from the authoritative journal."""
    from .charts import compliance_table

    table = compliance_table(trials) if trials else ""
    if len(trials) > 5:
        table = f"<details><summary>All {len(trials)} trials</summary>\n\n{table}\n\n</details>"
    card = "---\ntags:\n- shared-subspace-steering\n---\n\n" + _run_summary(
        row, table, trials
    )
    card = _with_base(card, row.get("base_model"))
    return card + LOCAL_ADAPTER if row.get("lora") else card
