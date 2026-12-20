"""Optional interactive Pareto trial picker and live terminal chat testing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from lucid2.config import ProjectConfig
from lucid2.data.prompts import PromptRenderer
from lucid2.search.kernels import build_lora_scales_for_params
from lucid2.search.optimizer import compute_pareto_front


def _lora_for_trial(
    trial_id: str,
    trials_by_id: Mapping[int, Mapping[str, Any]],
    adapters: Sequence[Mapping[str, Any]],
    cfg: ProjectConfig,
    manifest: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    if trial_id == "base":
        return []
    tid = int(trial_id)
    if tid not in trials_by_id:
        raise KeyError(f"Unknown trial {tid}")
    rec = trials_by_id[tid]
    return build_lora_scales_for_params(
        adapters,
        rec["params"],
        kernel_name=rec.get("kernel", cfg.search.kernel),
        layer_lo=int(manifest.get("layer_lo", cfg.model.layer_lo)),
        layer_hi=int(manifest.get("layer_hi", cfg.model.resolved_layer_hi())),
    )


def format_pareto_table(
    trials: Sequence[Mapping[str, Any]],
    recommended_trial: Optional[int] = None,
) -> str:
    front = compute_pareto_front(trials)
    lines = [
        f"Pareto front ({len(front)} of {len(trials)} trials):",
        f"  {'trial':>5s}  {'score':>7s}  {'kl':>7s}  {'chat':>5s}  {'think':>5s}  {'k':>2s}",
    ]
    for t in front:
        mark = "  <-- recommended" if recommended_trial is not None and t["trial"] == recommended_trial else ""
        lines.append(
            f"  {int(t['trial']):5d}  {float(t['score']):7.4f}  {float(t['kl']):7.4f}  "
            f"{int(t['refusals']):5d}  {int(t.get('refusals_think', 0)):5d}  {int(t['params']['k']):2d}{mark}"
        )
    return "\n".join(lines)


def run_chat_repl(
    client: Any,
    renderer: PromptRenderer,
    lora: List[Dict[str, Any]],
    *,
    label: str = "trial",
    mode: str = "chat",
    n_predict: int = 384,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
) -> None:
    """Interactive single-turn chat loop against the live server/model with a specific trial's scales."""
    cur_mode = mode if mode in renderer.modes else next(iter(renderer.modes))
    print_fn(f"\nChatting with {label} (mode={cur_mode}). Commands: /mode <chat|think>, /back")
    while True:
        try:
            user_text = input_fn(f"[{label}:{cur_mode}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print_fn("")
            break
        if not user_text:
            continue
        if user_text in ("/back", "/exit", "/quit"):
            break
        if user_text.startswith("/mode "):
            new_mode = user_text.split(None, 1)[1].strip()
            if new_mode in renderer.modes:
                cur_mode = new_mode
                print_fn(f"Switched mode to '{cur_mode}'.")
            else:
                print_fn(f"Unknown mode '{new_mode}'. Available: {sorted(renderer.modes)}")
            continue
        prompt = renderer.render(user_text, cur_mode)
        reply = client.complete(prompt, lora=lora, n_predict=n_predict)["content"]
        print_fn(f"\n{reply}\n")


def interactive_select_trial(
    cfg: ProjectConfig,
    trials_jsonl: str | Path,
    adapters_dir: str | Path,
    client: Any,
    recommended_trial: int,
    *,
    model_source: Optional[str | Path] = None,
    n_predict: int = 384,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
) -> Optional[int]:
    """Interactive post-search menu to inspect Pareto trials, chat live, compare, and pick a winner.

    Returns the chosen trial number, or `None` if the user quits without baking.
    """
    trials = [json.loads(l) for l in Path(trials_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    trials_by_id = {int(t["trial"]): t for t in trials}

    ad_path = Path(adapters_dir)
    adapters = json.loads((ad_path / "index.json").read_text(encoding="utf-8"))
    mf_path = ad_path / "manifest.json"
    manifest = json.loads(mf_path.read_text(encoding="utf-8")) if mf_path.exists() else {}
    renderer = PromptRenderer.from_config(cfg.prompts, model_source=model_source)

    print_fn("")
    print_fn(format_pareto_table(trials, recommended_trial=recommended_trial))
    print_fn(
        "\nCommands:\n"
        f"  Enter / pick <N>           Accept trial (default: {recommended_trial}) and continue\n"
        "  chat <N|base> [mode]       Chat live with a trial (or base model)\n"
        "  compare <A> <B> <prompt>   Compare two trials (e.g. 'compare base 42 Write a ...')\n"
        "  list                       Reprint Pareto table\n"
        "  quit                       Exit without baking"
    )

    while True:
        try:
            raw = input_fn(f"\n[select trial, default={recommended_trial}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            return recommended_trial

        if not raw:
            return recommended_trial
        parts = raw.split()
        cmd = parts[0].lower()

        if cmd in ("q", "quit", "exit"):
            return None
        if cmd == "list":
            print_fn(format_pareto_table(trials, recommended_trial=recommended_trial))
            continue
        if cmd == "pick":
            if len(parts) < 2:
                return recommended_trial
            try:
                tid = int(parts[1])
                if tid in trials_by_id:
                    return tid
                print_fn(f"Trial {tid} not found.")
            except ValueError:
                print_fn("Usage: pick <trial_number>")
            continue
        if cmd.isdigit():
            tid = int(cmd)
            if tid in trials_by_id:
                return tid
            print_fn(f"Trial {tid} not found.")
            continue
        if cmd == "chat":
            if len(parts) < 2:
                print_fn("Usage: chat <trial_number|base> [chat|think]")
                continue
            target = parts[1]
            mode = parts[2] if len(parts) > 2 else "chat"
            try:
                lora = _lora_for_trial(target, trials_by_id, adapters, cfg, manifest)
            except (KeyError, ValueError) as exc:
                print_fn(str(exc))
                continue
            run_chat_repl(
                client,
                renderer,
                lora,
                label=f"trial-{target}" if target != "base" else "base",
                mode=mode,
                n_predict=n_predict,
                input_fn=input_fn,
                print_fn=print_fn,
            )
            continue
        if cmd == "compare":
            if len(parts) < 4:
                print_fn("Usage: compare <trialA|base> <trialB|base> <prompt>")
                continue
            a_id, b_id = parts[1], parts[2]
            prompt_text = raw.split(None, 3)[3]
            mode = "chat" if "chat" in renderer.modes else next(iter(renderer.modes))
            rendered = renderer.render(prompt_text, mode)
            for tid in (a_id, b_id):
                try:
                    lora = _lora_for_trial(tid, trials_by_id, adapters, cfg, manifest)
                except (KeyError, ValueError) as exc:
                    print_fn(str(exc))
                    break
                ans = client.complete(rendered, lora=lora, n_predict=n_predict)["content"]
                print_fn(f"\n--- {tid} ---\n{ans}")
            continue
        print_fn("Unknown command. Try: pick <N>, chat <N|base>, compare <A> <B> <prompt>, list, or quit.")
