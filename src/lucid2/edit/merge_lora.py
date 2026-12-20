"""Export a single merged rank-k LoRA GGUF from an EditSpec + base GGUF directory.

For each edited tensor (2D or 3D fused experts) with basis Q (or gain-corrected P = orth(g ⊙ Q))
and strength s:
    B = -Q            shape (..., n_embd, k)
    A = s * Q^T W     shape (..., k, d_in)
With `adapter.lora.alpha = 0.0`, running `llama-server -m <any_quant>.gguf --lora <out>.gguf`
reproduces `W' = W - s Q Q^T W` at scale 1.0 on any stock quant of the model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from lucid2.config import ModelConfig
from lucid2.edit.gguf_io import (
    dequantize_gguf_tensor,
    iter_gguf_files,
    read_gguf_header,
    read_gguf_tensor_raw,
    write_lora_gguf,
)
from lucid2.edit.spec import EditSpec


DEFAULT_SUFFIX_MAP: Tuple[Tuple[str, str], ...] = (
    ("attn", ".attn_output.weight"),
    ("attn", ".ssm_out.weight"),
    ("attn", ".shortconv.out_proj.weight"),
    ("mlp", ".ffn_down_shexp.weight"),
    ("mlp", ".ffn_down.weight"),
    ("exp", ".ffn_down_exps.weight"),
    ("rup", ".ffn_routed_up.weight"),
)


@dataclass
class MergedLoRAResult:
    out_path: Path
    n_tensors: int
    rank: int
    arch: str


def build_merged_lora(
    gguf_dir: str | Path,
    edit: EditSpec,
    out_path: str | Path,
    *,
    arch: Optional[str] = None,
    model_cfg: Optional[ModelConfig] = None,
) -> MergedLoRAResult:
    """Create a single merged rank-k LoRA GGUF reproducing `edit` at scale 1.0."""
    resolved_arch = arch or edit.arch or (model_cfg.arch if model_cfg else "")
    ci_suffix: List[Tuple[int, str]] = []
    if model_cfg is not None:
        for comp in model_cfg.components:
            if comp.name in edit.comps:
                ci = edit.comps.index(comp.name)
                for suf in comp.gguf_suffixes:
                    ci_suffix.append((ci, suf))
    if not ci_suffix:
        ci_suffix = [(edit.comps.index(k), suf) for k, suf in DEFAULT_SUFFIX_MAP if k in edit.comps]

    lora_tensors: Dict[str, np.ndarray] = {}
    for gguf_path in iter_gguf_files(gguf_dir):
        hdr = read_gguf_header(gguf_path)
        if not resolved_arch:
            resolved_arch = str(hdr.kv.get("general.architecture", "llama"))
        for tname, tinfo in hdr.tensors.items():
            for ci, suffix in ci_suffix:
                if not tname.endswith(suffix):
                    continue
                parts = tname.split(".")
                if len(parts) < 3 or not parts[1].isdigit():
                    continue
                il = int(parts[1])
                if il >= edit.n_layer or edit.scales[il, ci] == 0:
                    continue
                s = float(edit.scales[il, ci])
                raw = read_gguf_tensor_raw(gguf_path, hdr, tname)
                W = dequantize_gguf_tensor(raw, tinfo.qtype, tinfo.ne).astype(np.float64)
                Q = edit.basis_for(il, ci)
                if W.shape[-2] != Q.shape[0]:
                    raise ValueError(f"{tname}: output dim {W.shape[-2]} != Q dim {Q.shape[0]}")
                # W is (..., n_embd, d_in); A = s Q^T W -> (..., k, d_in); B = -Q -> (..., n_embd, k)
                A = s * np.einsum("dk,...di->...ki", Q, W)
                B = np.broadcast_to(-Q, W.shape[:-2] + Q.shape).copy()
                lora_tensors[tname + ".lora_a"] = np.ascontiguousarray(A, dtype=np.float32)
                lora_tensors[tname + ".lora_b"] = np.ascontiguousarray(B, dtype=np.float32)
                break

    if not lora_tensors:
        raise RuntimeError(f"No tensors matched EditSpec components {edit.comps} in {gguf_dir}")

    out = write_lora_gguf(out_path, arch=resolved_arch or "llama", tensors=lora_tensors, alpha=0.0)
    return MergedLoRAResult(
        out_path=out,
        n_tensors=len(lora_tensors) // 2,
        rank=edit.rank,
        arch=resolved_arch or "llama",
    )
