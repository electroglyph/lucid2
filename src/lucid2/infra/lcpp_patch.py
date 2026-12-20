"""Declarative llama.cpp model graph auditor and source patcher.

Checks `src/models/<arch>.cpp` for pre-FFN capture hooks (`ffn_inp` / `hc_ffn_pre`) and
raw `ggml_mul_mat` calls on residual writers that would silently bypass LoRA adapters.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class PatchOp:
    file_rel: str
    old: str
    new: str
    description: str = ""


@dataclass
class GraphAuditResult:
    arch_file: str
    has_capture_hook: bool
    capture_hooks_found: List[str]
    has_lora_attn_routing: bool
    has_lora_ffn_routing: bool
    raw_wo_mul_mat_lines: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.has_capture_hook and not self.raw_wo_mul_mat_lines


KNOWN_PATCHES: Dict[str, List[PatchOp]] = {
    "qwen4exp": [
        PatchOp(
            "src/models/qwen4exp.cpp",
            "        ggml_tensor * cur = attn_mix.cur;\n",
            '        ggml_tensor * cur = attn_mix.cur;\n        cb(cur, "hc_attn_pre", il);\n',
            "Expose pre-attention hyper-connection stream for capture",
        ),
        PatchOp(
            "src/models/qwen4exp.cpp",
            "        cur = ffn_mix.cur;\n",
            '        cur = ffn_mix.cur;\n        cb(cur, "hc_ffn_pre", il);\n',
            "Expose pre-FFN hyper-connection stream for capture",
        ),
    ],
    "glm5-next": [
        PatchOp(
            "src/models/glm5-next.cpp",
            "cur   = ggml_mul_mat(ctx0, layer.wo, gated);",
            "cur   = build_lora_mm(layer.wo, gated);",
            "Route KDA attention output through build_lora_mm so LoRA adapters apply",
        ),
        PatchOp(
            "src/models/glm5-next.cpp",
            "out = ggml_mul_mat(ctx0, layer.wo, out);",
            "out = build_lora_mm(layer.wo, out);",
            "Route DSA attention output through build_lora_mm so LoRA adapters apply",
        ),
    ],
    "bailingmoe3": [
        PatchOp(
            "src/models/bailingmoe3.cpp",
            "        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);\n"
            "        cur = build_norm(ffn_inp, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);",
            "        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);\n"
            '        cb(ffn_inp, "ffn_inp", il);\n'
            "        cur = build_norm(ffn_inp, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);",
            "Expose ffn_inp capture hook on bailingmoe3",
        ),
    ],
    "hy_v4_flash": [
        PatchOp(
            "src/models/hy-v4-flash.cpp",
            "        cur = build_norm(ffn_hc.cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);\n",
            '        cb(ffn_hc.cur, "ffn_inp", il);\n'
            "        cur = build_norm(ffn_hc.cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);\n",
            "Expose collapsed hyper-connection FFN input stream as ffn_inp",
        ),
    ],
}


KNOWN_PATCHES["qwen38-flash-next"] = KNOWN_PATCHES["qwen4exp"]
KNOWN_PATCHES["qwen4-moe"] = KNOWN_PATCHES["qwen4exp"]
KNOWN_PATCHES["qwen4_moe"] = KNOWN_PATCHES["qwen4exp"]
KNOWN_PATCHES["qwen4"] = KNOWN_PATCHES["qwen4exp"]


def audit_llama_cpp_arch(arch_cpp_path: str | Path) -> GraphAuditResult:
    """Static audit of a llama.cpp `src/models/<arch>.cpp` file for capture hooks and LoRA routing."""
    p = Path(arch_cpp_path)
    src = p.read_text(encoding="utf-8")

    hook_names = re.findall(
        r'cb\s*\([^,]+,\s*"(ffn_inp|hc_ffn_pre|attn_residual|hc_attn_pre|l_out)"',
        src,
    )
    has_ffn_hook = any(h in ("ffn_inp", "hc_ffn_pre", "attn_residual") for h in hook_names)

    has_lora_attn = bool(
        re.search(r"\b(build_attn|build_lora_mm\s*\(\s*layer\.(?:wo|ssm_out))", src)
    )
    has_lora_ffn = bool(
        re.search(r"\b(build_ffn|build_moe_ffn|build_lora_mm\s*\(\s*layer\.ffn_)", src)
    )

    raw_wo_lines = [
        line.strip()
        for line in src.splitlines()
        if re.search(r"ggml_mul_mat\s*\([^,]+,\s*layer\.(?:wo|ssm_out|ffn_down|ffn_routed_up)\b", line)
    ]

    warnings: List[str] = []
    if not has_ffn_hook:
        warnings.append(
            f"No pre-FFN capture hook (ffn_inp / hc_ffn_pre / attn_residual) found in {p.name}. "
            "Add cb(ffn_inp, \"ffn_inp\", il) or pass --capture-odd-prefix to llama-ablate-capture."
        )
    if raw_wo_lines:
        warnings.append(
            f"Found {len(raw_wo_lines)} raw ggml_mul_mat call(s) on residual writer weights in {p.name}: "
            "LoRA adapters will be silently ignored unless routed through build_lora_mm()."
        )
    if not has_lora_attn:
        warnings.append(f"Could not confirm attention output LoRA routing in {p.name}.")
    if not has_lora_ffn:
        warnings.append(f"Could not confirm FFN/MoE LoRA routing in {p.name}.")

    return GraphAuditResult(
        arch_file=str(p),
        has_capture_hook=has_ffn_hook,
        capture_hooks_found=sorted(set(hook_names)),
        has_lora_attn_routing=has_lora_attn,
        has_lora_ffn_routing=has_lora_ffn,
        raw_wo_mul_mat_lines=raw_wo_lines,
        warnings=warnings,
    )


def apply_llama_cpp_patches(
    llama_cpp_root: str | Path,
    arch: str,
    *,
    extra_patches: Optional[List[PatchOp]] = None,
    dry_run: bool = False,
) -> List[str]:
    """Apply declarative source patches for `arch` idempotently to a llama.cpp checkout."""
    root = Path(llama_cpp_root)
    ops = list(KNOWN_PATCHES.get(arch, [])) + list(extra_patches or [])
    applied: List[str] = []

    for op in ops:
        target = root / op.file_rel
        if not target.exists():
            raise FileNotFoundError(f"Expected llama.cpp file not found: {target}")
        src = target.read_text(encoding="utf-8")
        if op.new in src:
            applied.append(f"already applied: {op.file_rel} ({op.description})")
            continue
        count = src.count(op.old)
        if count != 1:
            raise RuntimeError(
                f"Patch mismatch in {op.file_rel} ({op.description}): expected 1 match, found {count}"
            )
        if not dry_run:
            target.write_text(src.replace(op.old, op.new, 1), encoding="utf-8")
        applied.append(f"{'would patch' if dry_run else 'patched'}: {op.file_rel} ({op.description})")
    return applied
