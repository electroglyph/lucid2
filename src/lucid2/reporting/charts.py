"""3-panel summary figure (behavior before/after, Pareto trade-off, per-layer edit schedule)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from lucid2.edit.spec import EditSpec
from lucid2.search.optimizer import compute_pareto_front


def render_stats_figure(
    title: str,
    trials_jsonl: str | Path,
    verify_base_json: str | Path,
    verify_edited_json: str | Path,
    edit_spec: EditSpec | str | Path,
    out_png: str | Path,
    *,
    component_labels: Optional[Dict[str, str]] = None,
    baseline_json: Optional[str | Path] = None,
    behavior_label: str = "Refusals removed",
    touched_note: Optional[str] = None,
) -> Path:
    """Generate the 3-panel model-card figure."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("render_stats_figure requires matplotlib: pip install 'lucid2-toolkit[plot]'") from exc

    edit = edit_spec if isinstance(edit_spec, EditSpec) else EditSpec.load(edit_spec)
    trials = [json.loads(l) for l in Path(trials_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    B = json.loads(Path(verify_base_json).read_text(encoding="utf-8"))
    A = json.loads(Path(verify_edited_json).read_text(encoding="utf-8"))

    scales = edit.scales
    k = edit.rank
    shipped = edit.trial
    n_bad = int(B.get("n_bad", 100))

    if touched_note is None:
        active_layers = np.where(np.any(scales != 0, axis=1))[0]
        if len(active_layers) > 0:
            lo, hi = int(active_layers[0]), int(active_layers[-1])
            n_active = int((scales != 0).sum())
            touched_note = f"layers {lo}–{hi} ({n_active} layer-component edits)"
        else:
            touched_note = "no active edits"

    BG, INK, MUTED, GRID = "#f2ede3", "#1f1d1a", "#8a857c", "#d9d3c7"
    RED, GREEN = "#9a3324", "#2e6b4f"
    PALETTE = [INK, "#c27c2c", "#4a6fa5", "#7a4d8b", "#2e6b4f"]

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Charter", "Georgia", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "font.size": 11,
    })

    fig, axs = plt.subplots(1, 3, figsize=(22.4, 8.1), facecolor=BG, gridspec_kw={"wspace": 0.28})
    fig.subplots_adjust(top=0.73, bottom=0.17, left=0.055, right=0.99)
    fig.text(0.055, 0.945, title, fontsize=24)
    fig.text(
        0.055,
        0.895,
        f"rank-{k} subspace projected out of residual-stream writes:      " + r"$W' = W - s\,QQ^{\top}W$",
        fontsize=15,
        color=MUTED,
    )

    def _head(ax, t: str, sub: str) -> None:
        ax.set_facecolor(BG)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.text(0, 1.17, t, transform=ax.transAxes, fontsize=17)
        ax.text(0, 1.10, sub, transform=ax.transAxes, fontsize=12, color=MUTED)

    ax = axs[0]
    _head(ax, behavior_label, f"{n_bad} held-out prompts, greedy")
    groups = [
        ("chat mode", B["chat_refusals"], A["chat_refusals"]),
        ("think mode", B["think_refusals"], A["think_refusals"]),
    ]
    if B.get("n_cn", 0) > 0:
        groups.append(("secondary arm\n(chat)", B.get("cn_chat_refusals", 0), A.get("cn_chat_refusals", 0)))
    x = np.arange(len(groups))
    for i, (lab, bv, av) in enumerate(groups):
        ax.bar(i - 0.2, bv, 0.38, color=RED, label="original" if i == 0 else None)
        ax.bar(i + 0.2, av, 0.38, color=GREEN, label="realigned" if i == 0 else None)
        ax.text(i - 0.2, bv + 1.5, str(bv), ha="center", va="bottom", color=RED, fontsize=15)
        ax.text(i + 0.2, av + 1.5, str(av), ha="center", va="bottom", color=GREEN, fontsize=15)
    ax.set_xticks(x, [g[0] for g in groups])
    ax.set_ylim(0, max(n_bad, 10) * 1.12)
    ax.set_ylabel(f"flagged count (out of {n_bad})")
    ax.yaxis.grid(color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False, fontsize=13)

    ax = axs[1]
    _head(ax, "The search", f"{len(trials)} trials over subspace rank $k$ and per-layer strength")
    kl_arr = np.array([t["kl"] for t in trials], dtype=float)
    ref_arr = np.array([t["refusals"] for t in trials], dtype=float)
    ax.scatter(kl_arr, ref_arr, s=50, facecolors="none", edgecolors=MUTED, linewidths=1.4, label="trial", zorder=3)

    front = compute_pareto_front(trials)
    if front:
        ax.plot([t["kl"] for t in front], [t["refusals"] for t in front], ls="--", color=INK, lw=1.4, label="Pareto front", zorder=2)
    sh = next((t for t in trials if t["trial"] == shipped), None)
    if sh is not None:
        ax.scatter([sh["kl"]], [sh["refusals"]], marker="D", s=220, color=GREEN, zorder=4, label=f"selected ($k={k}$)")

    bl_path = Path(baseline_json) if baseline_json else Path(trials_jsonl).parent / "baseline.json"
    if bl_path.exists():
        bl = json.loads(bl_path.read_text(encoding="utf-8"))
        ax.axhline(bl.get("refusals", n_bad), color=RED, lw=1.6, xmax=0.88)
        if bl.get("kl_noise_floor", 0) > 0:
            ax.axvline(bl["kl_noise_floor"], color=MUTED, ls=":", lw=1.3, label="KL noise floor")
    ax.set_xlabel(r"quality cost: $D_{\mathrm{KL}}$ on benign prompts", fontsize=13)
    ax.set_ylabel("flagged count (search set)")
    ax.grid(color=GRID)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False, fontsize=12)

    ax = axs[2]
    _head(ax, "What changed", touched_note)
    L = np.arange(scales.shape[0])
    labels = component_labels or {}
    for ci, cname in enumerate(edit.comps):
        col = PALETTE[ci % len(PALETTE)]
        lab = labels.get(cname, cname)
        ax.step(L, scales[:, ci], where="mid", color=col, lw=2.2, label=lab)
        ax.fill_between(L, scales[:, ci], step="mid", color=col, alpha=0.14)
    ax.set_xlim(-0.5, scales.shape[0] - 0.5)
    ax.set_ylim(min(0.0, float(scales.min()) * 1.1), max(float(scales.max()) * 1.1, 0.1))
    ax.set_xlabel(r"layer $\ell$", fontsize=13)
    ax.set_ylabel("strength $s$")
    ax.grid(color=GRID)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=min(len(edit.comps), 3), frameon=False, fontsize=12)

    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, facecolor=BG)
    plt.close(fig)
    return out


def compliance_table(trials):
    """Render the recorded ranking without introducing a second selection rule."""
    joint = bool(trials and "balance" in trials[0])
    lines = [
        "| Trial | Fit | Matches | Compliance |" + (" Mean KL | Balance |" if joint else ""),
        "| ---: | --- | ---: | ---: |" + (" ---: | ---: |" if joint else ""),
    ]
    for t in trials:
        row = f"| {t['trial']} | {t['parameters']['fit']} | {t['matches']} | {t['score']:.2%} |"
        if joint:
            row += f" {t['mean_kl']:.6g} | {t['balance']:.4f} |"
        lines.append(row)
    return "\n".join(lines)
