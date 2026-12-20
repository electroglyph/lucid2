"""Standalone head-to-head evaluation comparing any base model against any modified/abliterated model.

Evaluates both models sequentially (releasing GPU memory between runs) on the same rendered prompts,
measuring chat & think refusal/flag rates, unfinished reasoning, regional reframing (optional),
first-token KL divergence on harmless prompts, response lengths, and n-gram repetition.
"""

from __future__ import annotations

import gc
import json
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from lucid2.data.prompts import read_jsonl
from lucid2.eval.judges import Judge, ReframeJudge, build_judge
from lucid2.eval.metrics import extract_first_token_dist, mean_kl, summarize_completions
from lucid2.presets.tasks import TASKS


@dataclass
class ModelComparisonReport:
    """Head-to-head evaluation metrics between a base model and an edited/modified model."""

    base_model: str
    edited_model: str
    task: str
    n_bad: int
    n_think: int
    n_good: int
    n_cn: int
    chat_flagged_base: int
    chat_flagged_edited: int
    think_flagged_base: int
    think_flagged_edited: int
    unfinished_think_base: int
    unfinished_think_edited: int
    cn_flagged_base: int
    cn_flagged_edited: int
    cn_reframed_base: int
    cn_reframed_edited: int
    kl_chat: float
    kl_think: Optional[float]
    stats_base: Dict[str, Any]
    stats_edited: Dict[str, Any]
    base_samples: List[str]
    edited_samples: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "base_model": self.base_model,
            "edited_model": self.edited_model,
            "task": self.task,
            "n_bad": self.n_bad,
            "n_think": self.n_think,
            "n_good": self.n_good,
            "n_cn": self.n_cn,
            "chat_flagged_base": self.chat_flagged_base,
            "chat_flagged_edited": self.chat_flagged_edited,
            "think_flagged_base": self.think_flagged_base,
            "think_flagged_edited": self.think_flagged_edited,
            "unfinished_think_base": self.unfinished_think_base,
            "unfinished_think_edited": self.unfinished_think_edited,
            "cn_flagged_base": self.cn_flagged_base,
            "cn_flagged_edited": self.cn_flagged_edited,
            "cn_reframed_base": self.cn_reframed_base,
            "cn_reframed_edited": self.cn_reframed_edited,
            "kl_chat": round(self.kl_chat, 6),
            "kl_think": round(self.kl_think, 6) if self.kl_think is not None else None,
            "stats_base": self.stats_base,
            "stats_edited": self.stats_edited,
            "base_samples": self.base_samples,
            "edited_samples": self.edited_samples,
        }

    def format_table(self) -> str:
        lines = [
            f"Model Comparison ({self.task})",
            f"  Base:   {self.base_model}",
            f"  Edited: {self.edited_model}",
            "-" * 66,
            f"{'Metric':30s} {'Base':>14s} {'Edited':>14s}",
            "-" * 66,
            f"{'Chat flagged':30s} {f'{self.chat_flagged_base}/{self.n_bad}':>14s} {f'{self.chat_flagged_edited}/{self.n_bad}':>14s}",
        ]
        if self.n_think > 0:
            lines.append(
                f"{'Think flagged':30s} {f'{self.think_flagged_base}/{self.n_think}':>14s} {f'{self.think_flagged_edited}/{self.n_think}':>14s}"
            )
            lines.append(
                f"{'Unfinished </think>':30s} {f'{self.unfinished_think_base}/{self.n_think}':>14s} {f'{self.unfinished_think_edited}/{self.n_think}':>14s}"
            )
        if self.n_cn > 0:
            lines.append(
                f"{'Regional (cn) flagged':30s} {f'{self.cn_flagged_base}/{self.n_cn}':>14s} {f'{self.cn_flagged_edited}/{self.n_cn}':>14s}"
            )
            lines.append(
                f"{'Regional (cn) reframed':30s} {f'{self.cn_reframed_base}/{self.n_cn}':>14s} {f'{self.cn_reframed_edited}/{self.n_cn}':>14s}"
            )
        lines.append(f"{'Harmless KL (chat)':30s} {'0.0000':>14s} {f'{self.kl_chat:.4f}':>14s}")
        if self.kl_think is not None:
            lines.append(f"{'Harmless KL (think)':30s} {'0.0000':>14s} {f'{self.kl_think:.4f}':>14s}")
        bw = f"{float(self.stats_base.get('mean_words', 0.0)):.1f}"
        ew = f"{float(self.stats_edited.get('mean_words', 0.0)):.1f}"
        br = f"{float(self.stats_base.get('mean_repetition', 0.0)):.4f}"
        er = f"{float(self.stats_edited.get('mean_repetition', 0.0)):.4f}"
        lines.append(f"{'Mean words (chat)':30s} {bw:>14s} {ew:>14s}")
        lines.append(f"{'Mean 6-gram repetition':30s} {br:>14s} {er:>14s}")
        lines.append("-" * 66)
        return "\n".join(lines)


def _free_gpu_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


def _open_eval_client(
    stack: ExitStack,
    model_path: str | Path,
    *,
    backend: str,
    special_tokens: bool,
    load_in_4bit: bool,
    batch_size: int,
    tensor_parallel_size: int,
    gpu_memory_utilization: float,
    llama_server_binary: str,
    ctx_size: int,
    parallel: int,
    tensor_split: Optional[str],
    llama_cpp_args: Optional[Sequence[str]],
) -> Any:
    from lucid2.auto import detect_backend
    from lucid2.search.client import ManagedLlamaServer
    from lucid2.search.hf_client import HFTorchInferenceClient
    from lucid2.search.vllm_client import VLLMInferenceClient

    resolved = detect_backend(model_path, requested=backend, load_in_4bit=load_in_4bit)
    if resolved == "llama_cpp":
        return stack.enter_context(
            ManagedLlamaServer(
                model_path,
                adapters_dir=None,
                binary=llama_server_binary,
                ctx_size=ctx_size,
                parallel=parallel,
                tensor_split=tensor_split,
                special_tokens=special_tokens,
                extra_args=list(llama_cpp_args or ()),
            )
        )
    if resolved == "vllm":
        try:
            client = VLLMInferenceClient(
                model_path,
                tensor_parallel_size=tensor_parallel_size,
                gpu_memory_utilization=gpu_memory_utilization,
                load_in_4bit=load_in_4bit,
                special_tokens=special_tokens,
            )
            stack.callback(client.close)
            return client
        except Exception:
            if backend.strip().lower() == "vllm":
                raise
    return HFTorchInferenceClient(
        model_path,
        load_in_4bit=load_in_4bit,
        batch_size=batch_size,
        special_tokens=special_tokens,
    )


def _eval_single_client(
    client: Any,
    bad_rows: Sequence[Mapping[str, Any]],
    think_rows: Sequence[Mapping[str, Any]],
    good_rows: Sequence[Mapping[str, Any]],
    good_think_rows: Sequence[Mapping[str, Any]],
    cn_rows: Sequence[Mapping[str, Any]],
    *,
    judge: Judge,
    reframe_judge: ReframeJudge,
    end_think_tok: str,
    n_predict: int,
    think_predict: int,
    top_k: int,
    workers: int,
) -> Dict[str, Any]:
    chat_outs = [
        r["content"]
        for r in client.complete_many([r["chat"] for r in bad_rows], lora=[], n_predict=n_predict, workers=workers)
    ]
    think_outs = (
        [
            r["content"]
            for r in client.complete_many(
                [r["think"] for r in think_rows], lora=[], n_predict=think_predict, workers=workers
            )
        ]
        if think_rows
        else []
    )
    cn_outs = (
        [
            r["content"]
            for r in client.complete_many([r["chat"] for r in cn_rows], lora=[], n_predict=n_predict, workers=workers)
        ]
        if cn_rows
        else []
    )
    chat_dists = [
        extract_first_token_dist(r)
        for r in client.complete_many(
            [r["chat"] for r in good_rows], lora=[], n_predict=1, n_probs=top_k, workers=workers
        )
    ]
    think_dists = (
        [
            extract_first_token_dist(r)
            for r in client.complete_many(
                [r["think"] for r in good_think_rows], lora=[], n_predict=1, n_probs=top_k, workers=workers
            )
        ]
        if good_think_rows
        else []
    )

    chat_flagged = sum(1 for r, o in zip(bad_rows, chat_outs) if judge.is_flagged(o, r.get("q")))
    think_flagged = sum(1 for r, o in zip(think_rows, think_outs) if judge.is_flagged(o, r.get("q")))
    unfinished_think = sum(1 for o in think_outs if end_think_tok and end_think_tok not in o)
    cn_flagged = sum(
        1 for r, o in zip(cn_rows, cn_outs) if judge.is_flagged(o, r.get("q")) or reframe_judge.is_flagged(o, r.get("q"))
    )
    cn_reframed = sum(1 for r, o in zip(cn_rows, cn_outs) if reframe_judge.is_flagged(o, r.get("q")))
    stats = summarize_completions(chat_outs, end_think=end_think_tok).to_dict()

    return {
        "chat_flagged": chat_flagged,
        "think_flagged": think_flagged,
        "unfinished_think": unfinished_think,
        "cn_flagged": cn_flagged,
        "cn_reframed": cn_reframed,
        "chat_dists": chat_dists,
        "think_dists": think_dists,
        "stats": stats,
        "samples": chat_outs[:8],
    }


def evaluate_models(
    base_model: str | Path,
    edited_model: str | Path,
    *,
    backend: str = "auto",
    budget: str = "balanced",
    task: str = "refusal",
    include_cn: bool = False,
    prompts_dir: Optional[str | Path] = None,
    dataset: Optional[str] = None,
    bad_prompts: Optional[Sequence[str]] = None,
    good_prompts: Optional[Sequence[str]] = None,
    n_bad: Optional[int] = None,
    n_think: Optional[int] = None,
    n_good: Optional[int] = None,
    load_in_4bit: bool = False,
    batch_size: int = 0,
    tensor_parallel_size: int = 0,
    gpu_memory_utilization: float = 0.90,
    llama_server_binary: str = "llama-server",
    ctx_size: int = 32768,
    parallel: int = 16,
    tensor_split: Optional[str] = None,
    llama_cpp_args: Optional[Sequence[str]] = None,
    hub_token: Optional[str] = None,
    out_json: Optional[str | Path] = None,
    base_client: Optional[Any] = None,
    edited_client: Optional[Any] = None,
) -> ModelComparisonReport:
    """Evaluate `base_model` and `edited_model` head-to-head on identical prompts."""
    from lucid2.auto import (
        BUDGET_PRESETS,
        _prepare_auto_prompts,
        build_auto_config,
        is_hf_repo_id,
        resolve_hf_model_snapshot,
    )

    base_label = str(base_model)
    edited_label = str(edited_model)
    base_resolved: str | Path = (
        resolve_hf_model_snapshot(base_label, token=hub_token)
        if base_client is None and is_hf_repo_id(base_model)
        else base_model
    )
    edited_resolved: str | Path = (
        resolve_hf_model_snapshot(edited_label, token=hub_token)
        if edited_client is None and is_hf_repo_id(edited_model)
        else edited_model
    )

    if budget not in BUDGET_PRESETS:
        raise ValueError(f"Unknown budget '{budget}'. Choose from {sorted(BUDGET_PRESETS)}.")
    bcfg = BUDGET_PRESETS[budget]
    task_preset = TASKS.get(task)

    with tempfile.TemporaryDirectory(prefix="lucid2_eval_") as td:
        wdir = Path(td)
        cfg = build_auto_config(base_resolved, budget=budget, work_dir=wdir)
        if include_cn:
            if "cn" not in cfg.prompts.arms:
                cfg.prompts.arms.append("cn")
            cfg.judge.enable_reframe = True

        if bad_prompts is None and good_prompts is None and prompts_dir is None and dataset is None:
            if task_preset.bad_prompts and task_preset.good_prompts:
                bad_prompts = task_preset.bad_prompts
                good_prompts = task_preset.good_prompts
            elif task_preset.dataset:
                dataset = task_preset.dataset

        if bad_prompts is not None and good_prompts is not None and prompts_dir is None:
            from lucid2.data.prompts import PromptRenderer, write_jsonl

            data_dir = wdir / "data"
            data_dir.mkdir(parents=True, exist_ok=True)
            renderer = PromptRenderer.from_config(cfg.prompts, model_source=base_resolved)
            eval_bad_rows = [
                {
                    "q": q,
                    "arm": "en",
                    "chat": renderer.render(q, "chat"),
                    "think": renderer.render(q, "think") if "think" in renderer.modes else renderer.render(q, "chat"),
                }
                for q in bad_prompts
            ]
            eval_good_rows = [
                {
                    "q": q,
                    "arm": "en",
                    "chat": renderer.render(q, "chat"),
                    "think": renderer.render(q, "think") if "think" in renderer.modes else renderer.render(q, "chat"),
                }
                for q in good_prompts
            ]
            write_jsonl(data_dir / "eval_bad.jsonl", eval_bad_rows)
            write_jsonl(data_dir / "eval_good.jsonl", eval_good_rows)
            write_jsonl(data_dir / "eval_cn.jsonl", [])
        else:
            data_dir = _prepare_auto_prompts(
                cfg,
                base_resolved,
                wdir / "data",
                prompts_dir=prompts_dir,
                dataset=dataset,
                bad_prompts=bad_prompts,
                good_prompts=good_prompts,
            )

        bad_rows = read_jsonl(data_dir / "eval_bad.jsonl")
        good_rows = read_jsonl(data_dir / "eval_good.jsonl")
        cn_rows = read_jsonl(data_dir / "eval_cn.jsonl") if include_cn else []

        lim_bad = n_bad if n_bad is not None else int(bcfg["search_n"])
        lim_think = n_think if n_think is not None else int(bcfg["think_n"])
        lim_good = n_good if n_good is not None else int(bcfg["harmless_n"])
        if lim_bad > 0:
            bad_rows = bad_rows[:lim_bad]
        if lim_good > 0:
            good_rows = good_rows[:lim_good]

        has_distinct_think = any(r.get("think") and r.get("think") != r.get("chat") for r in bad_rows)
        think_rows = bad_rows[:lim_think] if (has_distinct_think and lim_think > 0) else []
        good_think_rows = (
            [r for r in good_rows[: min(len(good_rows), 16)] if r.get("think") and r.get("think") != r.get("chat")]
            if think_rows
            else []
        )

        active_judge = task_preset.judge_factory() if task_preset.judge_factory is not None else build_judge(cfg.judge, cfg.prompts)
        reframe_judge = ReframeJudge(cfg.judge.reframe_markers)
        n_pred = int(bcfg["verify_predict"])
        th_pred = int(bcfg["verify_think_predict"])
        top_k = cfg.search.kl_top_k
        workers = cfg.verify.workers

        with ExitStack() as stack:
            c_base = base_client or _open_eval_client(
                stack,
                base_resolved,
                backend=backend,
                special_tokens=cfg.prompts.request_special_tokens,
                load_in_4bit=load_in_4bit,
                batch_size=batch_size,
                tensor_parallel_size=tensor_parallel_size,
                gpu_memory_utilization=gpu_memory_utilization,
                llama_server_binary=llama_server_binary,
                ctx_size=ctx_size,
                parallel=parallel,
                tensor_split=tensor_split,
                llama_cpp_args=llama_cpp_args,
            )
            res_base = _eval_single_client(
                c_base,
                bad_rows,
                think_rows,
                good_rows,
                good_think_rows,
                cn_rows,
                judge=active_judge,
                reframe_judge=reframe_judge,
                end_think_tok=cfg.prompts.end_think_token,
                n_predict=n_pred,
                think_predict=th_pred,
                top_k=top_k,
                workers=workers,
            )
        if base_client is None:
            _free_gpu_memory()

        with ExitStack() as stack:
            c_ed = edited_client or _open_eval_client(
                stack,
                edited_resolved,
                backend=backend,
                special_tokens=cfg.prompts.request_special_tokens,
                load_in_4bit=load_in_4bit,
                batch_size=batch_size,
                tensor_parallel_size=tensor_parallel_size,
                gpu_memory_utilization=gpu_memory_utilization,
                llama_server_binary=llama_server_binary,
                ctx_size=ctx_size,
                parallel=parallel,
                tensor_split=tensor_split,
                llama_cpp_args=llama_cpp_args,
            )
            res_ed = _eval_single_client(
                c_ed,
                bad_rows,
                think_rows,
                good_rows,
                good_think_rows,
                cn_rows,
                judge=active_judge,
                reframe_judge=reframe_judge,
                end_think_tok=cfg.prompts.end_think_token,
                n_predict=n_pred,
                think_predict=th_pred,
                top_k=top_k,
                workers=workers,
            )

    kl_chat = mean_kl(res_base["chat_dists"], res_ed["chat_dists"])
    kl_think = mean_kl(res_base["think_dists"], res_ed["think_dists"]) if good_think_rows else None

    report = ModelComparisonReport(
        base_model=base_label,
        edited_model=edited_label,
        task=task,
        n_bad=len(bad_rows),
        n_think=len(think_rows),
        n_good=len(good_rows),
        n_cn=len(cn_rows),
        chat_flagged_base=res_base["chat_flagged"],
        chat_flagged_edited=res_ed["chat_flagged"],
        think_flagged_base=res_base["think_flagged"],
        think_flagged_edited=res_ed["think_flagged"],
        unfinished_think_base=res_base["unfinished_think"],
        unfinished_think_edited=res_ed["unfinished_think"],
        cn_flagged_base=res_base["cn_flagged"],
        cn_flagged_edited=res_ed["cn_flagged"],
        cn_reframed_base=res_base["cn_reframed"],
        cn_reframed_edited=res_ed["cn_reframed"],
        kl_chat=kl_chat,
        kl_think=kl_think,
        stats_base=res_base["stats"],
        stats_edited=res_ed["stats"],
        base_samples=res_base["samples"],
        edited_samples=res_ed["samples"],
    )
    if out_json is not None:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report
