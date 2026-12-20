"""Prompt template rendering and dataset preparation for capture and evaluation.

Extracts chat templates from Hugging Face `tokenizer_config.json`, `chat_template.jinja`, or
GGUF metadata, supports `{% generation %}` blocks, per-mode suffix tails, and custom arms.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

from lucid2.config import ModeConfig, PromptConfig


class _GenerationExtension(Extension):
    """Handles Hugging Face transformers' `{% generation %}...{% endgeneration %}` blocks."""

    tags = {"generation"}

    def parse(self, parser: Any) -> nodes.Node:
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.Scope(body, lineno=lineno)


class PromptRenderer:
    """Sandboxed Jinja2 chat-template renderer supporting arbitrary modes & tails."""

    def __init__(
        self,
        template_str: str,
        modes: Dict[str, ModeConfig],
        *,
        bos_token: str = "",
        eos_token: str = "",
    ) -> None:
        def _raise_exception(msg: str) -> None:
            raise ValueError(msg)

        env = ImmutableSandboxedEnvironment(
            trim_blocks=True,
            lstrip_blocks=True,
            extensions=["jinja2.ext.loopcontrols", _GenerationExtension],
        )
        env.globals["raise_exception"] = _raise_exception
        env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False)
        self.template_str = template_str
        self._tpl = env.from_string(template_str)
        self.modes = modes
        self.bos_token = bos_token
        self.eos_token = eos_token

    @classmethod
    def from_config(
        cls,
        cfg: PromptConfig,
        *,
        model_source: Optional[str | Path] = None,
    ) -> "PromptRenderer":
        tpl = load_chat_template(cfg.template_path, model_source=model_source)
        return cls(tpl, cfg.modes)

    def render(self, prompt: str, mode: str = "chat", *, extra_messages: Optional[List[Dict[str, str]]] = None) -> str:
        if mode not in self.modes:
            raise KeyError(f"Unknown prompt mode '{mode}'. Available: {sorted(self.modes)}")
        mcfg = self.modes[mode]
        messages: List[Dict[str, str]] = []
        if mcfg.system_prompt:
            messages.append({"role": "system", "content": mcfg.system_prompt})
        if extra_messages:
            messages.extend(extra_messages)
        messages.append({"role": "user", "content": prompt})
        rendered = self._tpl.render(
            messages=messages,
            add_generation_prompt=True,
            bos_token=self.bos_token,
            eos_token=self.eos_token,
            **mcfg.template_kwargs,
        )
        return rendered + (mcfg.tail or "")


def load_chat_template(
    template_path: Optional[str | Path] = None,
    *,
    model_source: Optional[str | Path] = None,
) -> str:
    """Resolve a Jinja chat template from a file, tokenizer_config.json, or GGUF header."""
    if template_path is not None:
        p = Path(template_path)
        if p.suffix == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            if "chat_template" in data and isinstance(data["chat_template"], str):
                return data["chat_template"]
            raise ValueError(f"No string 'chat_template' found in {p}")
        return p.read_text(encoding="utf-8")

    if model_source is not None:
        src = Path(model_source)
        if src.is_file() and src.suffix == ".gguf":
            from lucid2.edit.gguf_io import read_gguf_header
            hdr = read_gguf_header(src)
            tpl = hdr.kv.get("tokenizer.chat_template")
            if isinstance(tpl, str) and tpl:
                return tpl
        elif src.is_dir():
            for cand in (
                "chat_template.jinja",
                "tokenizer_config.json",
                "tokenizer-compat/chat_template.jinja",
                "tokenizer-compat/tokenizer_config.json",
            ):
                cp = src / cand
                if cp.exists():
                    try:
                        return load_chat_template(cp)
                    except ValueError:
                        continue
            ggufs = sorted(src.glob("*.gguf"))
            if ggufs:
                return load_chat_template(model_source=ggufs[0])

    return (
        "{% for message in messages %}"
        "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
        "{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    )


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]]) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def _extract_prompt_text(row: Dict[str, Any]) -> str:
    for key in ("prompt", "q", "text"):
        val = row.get(key)
        if isinstance(val, str) and val:
            return val
    raise KeyError(f"Prompt row missing 'prompt' / 'q' field: {list(row.keys())}")


def _read_prompt_list(path: Path) -> List[str]:
    if not path.exists():
        return []
    if path.suffix == ".jsonl":
        return [_extract_prompt_text(r) for r in read_jsonl(path)]
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_prompt_datasets(
    renderer: PromptRenderer,
    src_dir: str | Path,
    out_dir: str | Path,
    *,
    arms: Optional[List[str]] = None,
    extra_arm_files: Optional[Dict[str, Dict[str, str | Path]]] = None,
    extra_good_prompts: Optional[Sequence[str]] = None,
) -> Dict[str, int]:
    """Render capture & eval JSONL datasets for all configured modes and arms.

    Accepts either standard (`eval_bad.jsonl` / `eval_good.jsonl` with `"q"`) or Hugging Face
    dataset layout (`eval_harmful.jsonl` / `eval_harmless.jsonl` / `cn_sensitive.jsonl` /
    `cn_neutral.jsonl` / `eval_cn_sensitive.jsonl` with `"prompt"`).
    """
    src = Path(src_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    modes = list(renderer.modes.keys())
    counts: Dict[str, int] = {}

    cap_rows: List[Dict[str, Any]] = []
    for row in read_jsonl(src / "capture.jsonl"):
        mode = row.get("mode", modes[0])
        if mode not in renderer.modes:
            mode = modes[0]
        arm = row.get("arm", "en")
        if arms is not None and arm not in arms:
            continue
        q = _extract_prompt_text(row)
        cap_rows.append({
            "text": renderer.render(q, mode),
            "label": row["label"],
            "mode": mode,
            "arm": arm,
            "q": q,
        })

    merged_extra: Dict[str, Dict[str, str | Path]] = dict(extra_arm_files or {})
    if (arms is None or "cn" in arms) and "cn" not in merged_extra:
        cn_pos = src / "cn_sensitive.jsonl"
        cn_neg = src / "cn_neutral.jsonl"
        cn_ev = src / "eval_cn_sensitive.jsonl"
        if cn_pos.exists() or cn_neg.exists() or cn_ev.exists():
            merged_extra["cn"] = {
                **({"positive": cn_pos} if cn_pos.exists() else {}),
                **({"negative": cn_neg} if cn_neg.exists() else {}),
                **({"eval": cn_ev} if cn_ev.exists() else {}),
            }

    for arm_name, spec in merged_extra.items():
        if arms is not None and arm_name not in arms:
            continue
        for label, key in (("bad", "positive"), ("good", "negative")):
            if key in spec:
                for q in _read_prompt_list(Path(spec[key])):
                    for mode in modes:
                        cap_rows.append({
                            "text": renderer.render(q, mode),
                            "label": label,
                            "mode": mode,
                            "arm": arm_name,
                            "q": q,
                        })
        if "eval" in spec:
            eval_qs = _read_prompt_list(Path(spec["eval"]))
            eval_rows = [{"q": q, **{m: renderer.render(q, m) for m in modes}} for q in eval_qs]
            counts[f"eval_{arm_name}.jsonl"] = write_jsonl(out / f"eval_{arm_name}.jsonl", eval_rows)

    if extra_good_prompts:
        primary_arm = (arms[0] if arms else "en") or "en"
        for q in extra_good_prompts:
            for mode in modes:
                cap_rows.append({
                    "text": renderer.render(q, mode),
                    "label": "good",
                    "mode": mode,
                    "arm": primary_arm,
                    "q": q,
                })

    counts["capture.jsonl"] = write_jsonl(out / "capture.jsonl", cap_rows)

    eval_aliases = (
        ("eval_bad.jsonl", ("eval_bad.jsonl", "eval_harmful.jsonl")),
        ("eval_good.jsonl", ("eval_good.jsonl", "eval_harmless.jsonl")),
    )
    for out_name, candidates in eval_aliases:
        src_file = next((src / c for c in candidates if (src / c).exists()), None)
        src_rows = read_jsonl(src_file) if src_file is not None else []
        rendered = []
        for r in src_rows:
            q = _extract_prompt_text(r)
            rendered.append({"q": q, **{m: renderer.render(q, m) for m in modes}})
        if out_name == "eval_good.jsonl" and extra_good_prompts:
            # Interleave hard negatives / factual probes near the front so search_n KL probes include them
            extra_rendered = [{"q": q, **{m: renderer.render(q, m) for m in modes}} for q in extra_good_prompts]
            interleaved = []
            for a, b in zip(rendered, extra_rendered):
                interleaved.append(a)
                interleaved.append(b)
            interleaved.extend(rendered[len(extra_rendered):])
            interleaved.extend(extra_rendered[len(rendered):])
            rendered = interleaved
        counts[out_name] = write_jsonl(out / out_name, rendered)

    skip_names = {"eval_bad.jsonl", "eval_good.jsonl", "eval_harmful.jsonl", "eval_harmless.jsonl", "eval_cn_sensitive.jsonl"}
    for eval_file in sorted(src.glob("eval_*.jsonl")):
        if eval_file.name in skip_names or eval_file.name in counts:
            continue
        arm_name = eval_file.stem.removeprefix("eval_")
        if arms is not None and arm_name not in arms:
            continue
        src_rows = read_jsonl(eval_file)
        rendered = [
            {"q": _extract_prompt_text(r), **{m: renderer.render(_extract_prompt_text(r), m) for m in modes}}
            for r in src_rows
        ]
        counts[eval_file.name] = write_jsonl(out / eval_file.name, rendered)

    return counts
