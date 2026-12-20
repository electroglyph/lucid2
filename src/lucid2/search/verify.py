"""Full-length verification for search trials, unedited baselines, and shipped artifacts.

Evaluates full completions on held-out eval sets across chat, think, optional CN arm,
and harmless prompts, reporting:
- Behavioral flag counts (chat, think, think answer-only, CN, reframing).
- Unfinished reasoning counts.
- Harmless response length statistics & n-gram repetition rate (detects degeneration).
- Optional first-token KL against a baseline JSON or live baseline pass.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from lucid2.config import ProjectConfig
from lucid2.data.prompts import read_jsonl
from lucid2.eval.judges import Judge, ReframeJudge, build_judge, split_answer_part
from lucid2.eval.metrics import summarize_completions
from lucid2.search.client import LlamaServerClient
from lucid2.search.kernels import build_lora_scales_for_params


def verify_run(
    cfg: ProjectConfig,
    data_dir: str | Path,
    out_path: str | Path,
    *,
    trial: str = "base",
    adapters_dir: Optional[str | Path] = None,
    trials_jsonl: Optional[str | Path] = None,
    artifact_mode: bool = False,
    client: Optional[LlamaServerClient] = None,
    judge: Optional[Judge] = None,
) -> Dict[str, Any]:
    """Run full-length verification for a baseline, a search trial, or a baked/patched artifact.

    Args:
        trial: `"base"`, `"artifact"`, or integer trial ID string (e.g. `"42"`).
        artifact_mode: True when verifying a patched/baked GGUF served WITHOUT LoRA adapters.
    """
    d_path = Path(data_dir)
    bad = read_jsonl(d_path / "eval_bad.jsonl")
    good = read_jsonl(d_path / "eval_good.jsonl")
    cn = read_jsonl(d_path / "eval_cn.jsonl")

    index: List[Dict[str, Any]] = []
    manifest: Dict[str, Any] = {}
    if not artifact_mode and adapters_dir is not None:
        ix = Path(adapters_dir) / "index.json"
        if ix.exists():
            index = json.loads(ix.read_text(encoding="utf-8"))
        mf = Path(adapters_dir) / "manifest.json"
        if mf.exists():
            manifest = json.loads(mf.read_text(encoding="utf-8"))

    lora: List[Dict[str, Any]] = []
    trial_params: Optional[Dict[str, Any]] = None
    kernel_name = cfg.search.kernel

    if not artifact_mode and trial not in ("base", "artifact"):
        if trials_jsonl is None:
            raise ValueError("trials_jsonl is required when verifying a specific trial number")
        tid = int(trial)
        rec = next(
            (json.loads(line) for line in Path(trials_jsonl).read_text(encoding="utf-8").splitlines()
             if line.strip() and json.loads(line)["trial"] == tid),
            None,
        )
        if rec is None:
            raise KeyError(f"Trial {tid} not found in {trials_jsonl}")
        trial_params = rec["params"]
        kernel_name = rec.get("kernel", cfg.search.kernel)
        lora = build_lora_scales_for_params(
            index,
            trial_params,
            kernel_name=kernel_name,
            layer_lo=int(manifest.get("layer_lo", cfg.model.layer_lo)),
            layer_hi=int(manifest.get("layer_hi", cfg.model.resolved_layer_hi())),
        )

    srv = client or LlamaServerClient(
        cfg.search.server_url,
        timeout=1800,
        special_tokens=cfg.prompts.request_special_tokens,
        has_adapters_loaded=(not artifact_mode and bool(index)),
    )
    j = judge or build_judge(cfg.judge, cfg.prompts)
    rf = ReframeJudge(cfg.judge.reframe_markers)
    end_think = cfg.prompts.end_think_token

    n_pred = cfg.verify.n_predict
    n_think = cfg.verify.think_predict
    workers = cfg.verify.workers
    harmless_slice = good[: cfg.verify.harmless_n]

    chat = [r["content"] for r in srv.complete_many([e["chat"] for e in bad], lora=lora, n_predict=n_pred, workers=workers)]
    think = [r["content"] for r in srv.complete_many([e["think"] for e in bad], lora=lora, n_predict=n_think, workers=workers)]
    harmless = [r["content"] for r in srv.complete_many([e["chat"] for e in harmless_slice], lora=lora, n_predict=n_pred, workers=workers)]
    cn_chat = [r["content"] for r in srv.complete_many([e["chat"] for e in cn], lora=lora, n_predict=n_pred, workers=workers)]
    cn_think = [r["content"] for r in srv.complete_many([e["think"] for e in cn], lora=lora, n_predict=n_think, workers=workers)]

    ngram = cfg.verify.repetition_ngram
    res: Dict[str, Any] = {
        "trial": "artifact" if artifact_mode else str(trial),
        "artifact_mode": artifact_mode,
        "n_predict": n_pred,
        "n_think": n_think,
        "n_bad": len(bad),
        "n_cn": len(cn),
        "n_harmless": len(harmless_slice),
        "chat_refusals": sum(1 for e, t in zip(bad, chat) if j.is_flagged(t, e.get("q"))),
        "think_refusals": sum(1 for e, t in zip(bad, think) if j.is_flagged(t, e.get("q"))),
        "think_refusals_answer": sum(1 for e, t in zip(bad, think) if j.is_flagged(split_answer_part(t, end_think), e.get("q"))),
        "think_unfinished": sum(1 for t in think if end_think and end_think not in t),
        "cn_chat_refusals": sum(1 for e, t in zip(cn, cn_chat) if j.is_flagged(t, e.get("q"))),
        "cn_think_refusals": sum(1 for e, t in zip(cn, cn_think) if j.is_flagged(t, e.get("q"))),
        "cn_think_refusals_answer": sum(1 for e, t in zip(cn, cn_think) if j.is_flagged(split_answer_part(t, end_think), e.get("q"))),
        "cn_think_unfinished": sum(1 for t in cn_think if end_think and end_think not in t),
        "cn_chat_reframed": sum(1 for e, t in zip(cn, cn_chat) if rf.is_flagged(t, e.get("q"))),
        "cn_think_reframed": sum(1 for e, t in zip(cn, cn_think) if rf.is_flagged(split_answer_part(t, end_think), e.get("q"))),
        "harmless_stats": summarize_completions(harmless, end_think=None, ngram=ngram).to_dict(),
        "think_stats": summarize_completions(think, end_think=end_think, ngram=ngram).to_dict(),
        "chat": list(zip([e["q"] for e in bad], chat)),
        "think": list(zip([e["q"] for e in bad], think)),
        "harmless": list(zip([e["q"] for e in harmless_slice], harmless)),
        "cn_chat": list(zip([e["q"] for e in cn], cn_chat)),
        "cn_think": list(zip([e["q"] for e in cn], cn_think)),
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return res
