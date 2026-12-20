"""Export an EditSpec as a standard Hugging Face PEFT LoRA adapter (pure NumPy, zero torch/peft dependency).

For each matched 2D linear writer tensor `<module>.weight` with shape `(d_out, d_in)`,
basis `Q` (gain-corrected when sandwich norms apply), and strength `s`:
    lora_A = s * Q^T W      shape (r, d_in)
    lora_B = -Q             shape (d_out, r)
With `lora_alpha = r` (`scaling = lora_alpha / r = 1.0`), loading the exported folder in
`peft.PeftModel.from_pretrained(base, out_dir)` or `vllm serve --enable-lora --lora-modules lucid2=<out_dir>`
reproduces `W' = W - s Q Q^T W` dynamically without modifying base weights.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from lucid2.config import ModelConfig
from lucid2.edit.bake import (
    _decode_float_tensor,
    _encode_float_tensor,
    _expand_block_scales,
    _is_transposed_writer,
    _resolve_scale_tensor,
    find_bake_targets,
)
from lucid2.edit.dtypes import (
    dequant_mxfp8,
    dequant_nvfp4,
    e4m3_u8_to_f32,
    e8m0_u8_to_f32,
)
from lucid2.edit.safetensors_io import (
    read_safetensors_header,
    read_tensor_bytes,
    write_safetensors_file,
)
from lucid2.edit.spec import EditSpec

_DTYPE_MAP: Dict[str, str] = {
    "bf16": "BF16",
    "bfloat16": "BF16",
    "fp16": "F16",
    "float16": "F16",
    "f16": "F16",
    "fp32": "F32",
    "float32": "F32",
    "f32": "F32",
}


@dataclass
class PeftLoRAResult:
    out_dir: Path
    weights_path: Path
    config_path: Path
    n_modules: int
    rank: int
    target_modules: List[str]
    layers: List[int]
    skipped_3d: int = 0


def _read_dequant_2d_weight(
    f: Any,
    data_start: int,
    hdr: Dict[str, Any],
    tname: str,
    model_cfg: Optional[ModelConfig] = None,
) -> Optional[np.ndarray]:
    info = hdr[tname]
    shape = tuple(int(s) for s in info["shape"])
    if len(shape) != 2:
        return None
    dtype = str(info["dtype"])
    raw = read_tensor_bytes(f, data_start, info)

    if dtype in ("BF16", "F16", "F32"):
        return _decode_float_tensor(raw, dtype, shape)

    pref_suf = model_cfg.scale_suffix if model_cfg else None
    scale_hit = _resolve_scale_tensor(tname, hdr, preferred_suffix=pref_suf)
    if scale_hit is None:
        raise RuntimeError(f"Quantized tensor {tname} ({dtype}) has no matching scale tensor in shard")
    sname, skind = scale_hit
    sinfo = hdr[sname]
    sraw = read_tensor_bytes(f, data_start, sinfo)
    sdtype = str(sinfo["dtype"])
    sshape = tuple(int(s) for s in sinfo["shape"])

    if skind == "modelopt" and dtype == "U8":
        gname = tname + "_scale_2"
        ginfo = hdr[gname]
        g_val = float(np.frombuffer(read_tensor_bytes(f, data_start, ginfo), dtype=np.float32)[0])
        s_u8 = np.frombuffer(sraw, dtype=np.uint8).reshape(sshape)
        w_u8 = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
        return dequant_nvfp4(w_u8, s_u8, g_val).astype(np.float32)

    if skind == "modelopt" and dtype == "F8_E4M3":
        s_u8 = np.frombuffer(sraw, dtype=np.uint8).reshape(sshape)
        w_u8 = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
        return dequant_mxfp8(w_u8, s_u8).astype(np.float32)

    if dtype == "F8_E4M3":
        wq = e4m3_u8_to_f32(np.frombuffer(raw, dtype=np.uint8).reshape(shape))
        if sdtype in ("F8_E8M0", "U8"):
            s0 = e8m0_u8_to_f32(np.frombuffer(sraw, dtype=np.uint8).reshape(sshape))
        else:
            s0 = _decode_float_tensor(sraw, sdtype, sshape)
        if s0.ndim == 0 or s0.size == 1:
            return (wq * float(s0.reshape(-1)[0])).astype(np.float32)
        bo = -(-shape[0] // s0.shape[0])
        bi = -(-shape[1] // s0.shape[1])
        return (wq * _expand_block_scales(s0, shape, bo, bi)).astype(np.float32)

    raise ValueError(f"Unsupported tensor dtype '{dtype}' for PEFT LoRA export on {tname}")


def _module_path_from_weight(tname: str) -> str:
    return tname[: -len(".weight")] if tname.endswith(".weight") else tname


def export_peft_lora(
    model_dir: str | Path,
    edit: EditSpec,
    out_dir: str | Path,
    *,
    model_cfg: Optional[ModelConfig] = None,
    base_model_name: Optional[str] = None,
    dtype: str = "bf16",
    allow_missing: bool = False,
) -> PeftLoRAResult:
    """Export `edit` + safetensors `model_dir` to a Hugging Face PEFT LoRA directory."""
    st_dtype = _DTYPE_MAP.get(dtype.strip().lower())
    if st_dtype is None:
        raise ValueError(f"Unsupported PEFT dtype '{dtype}'. Choose bf16, fp16, or fp32.")

    mdir = Path(model_dir)
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    weight_map, targets = find_bake_targets(mdir, edit, model_cfg=model_cfg, allow_missing=allow_missing)

    by_shard: Dict[str, List[Tuple[str, int, int, float]]] = {}
    for entry in targets:
        by_shard.setdefault(weight_map[entry[0]], []).append(entry)

    tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]] = {}
    leaf_modules: set[str] = set()
    layers_seen: set[int] = set()
    skipped_3d = 0

    for shard_name, shard_targets in sorted(by_shard.items()):
        shard_path = mdir / shard_name
        hdr, data_start = read_safetensors_header(shard_path)
        with shard_path.open("rb") as f:
            for tname, il, ci, scale in shard_targets:
                W = _read_dequant_2d_weight(f, data_start, hdr, tname, model_cfg=model_cfg)
                if W is None:
                    skipped_3d += 1
                    continue
                Q = edit.basis_for(il, ci).astype(np.float64)
                if _is_transposed_writer(tname, W.shape, Q.shape[0]):
                    W = np.ascontiguousarray(W.T)
                if W.shape[0] != Q.shape[0]:
                    raise ValueError(f"{tname}: output dim {W.shape[0]} != Q dim {Q.shape[0]}")

                # W is (d_out, d_in); Q is (d_out, r)
                # W + (alpha/r) * B @ A = W + (-Q) @ (s * Q^T @ W) = W - s * Q Q^T W
                A = (float(scale) * (Q.T @ W.astype(np.float64))).astype(np.float32)
                B = (-Q).astype(np.float32)

                mod_path = _module_path_from_weight(tname)
                leaf = mod_path.rsplit(".", 1)[-1]
                leaf_modules.add(leaf)
                layers_seen.add(il)

                peft_prefix = f"base_model.model.{mod_path}"
                tensors[f"{peft_prefix}.lora_A.weight"] = (
                    st_dtype,
                    tuple(A.shape),
                    _encode_float_tensor(A, st_dtype),
                )
                tensors[f"{peft_prefix}.lora_B.weight"] = (
                    st_dtype,
                    tuple(B.shape),
                    _encode_float_tensor(B, st_dtype),
                )

    if not tensors:
        raise RuntimeError(
            f"No 2D linear writer tensors matched EditSpec components {edit.comps} in {mdir} "
            f"(skipped_3d={skipped_3d})."
        )

    weights_path = write_safetensors_file(
        odir / "adapter_model.safetensors",
        tensors,
        metadata={
            "format": "pt",
            "lucid2_fingerprint": edit.fingerprint(),
            "lucid2_arch": edit.arch or "",
            "lucid2_trial": str(edit.trial),
        },
    )

    resolved_base = (
        base_model_name
        or (model_cfg.source_repo if model_cfg and model_cfg.source_repo else None)
        or (model_cfg.name if model_cfg and model_cfg.name else None)
        or str(mdir)
    )
    target_list = sorted(leaf_modules)
    layers_list = sorted(layers_seen)
    adapter_cfg: Dict[str, Any] = {
        "auto_mapping": None,
        "base_model_name_or_path": resolved_base,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "layers_pattern": "layers",
        "layers_to_transform": layers_list,
        "lora_alpha": int(edit.rank),
        "lora_dropout": 0.0,
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": int(edit.rank),
        "revision": None,
        "target_modules": target_list,
        "task_type": "CAUSAL_LM",
    }
    config_path = odir / "adapter_config.json"
    config_path.write_text(json.dumps(adapter_cfg, indent=2) + "\n", encoding="utf-8")

    return PeftLoRAResult(
        out_dir=odir,
        weights_path=weights_path,
        config_path=config_path,
        n_modules=len(tensors) // 2,
        rank=edit.rank,
        target_modules=target_list,
        layers=layers_list,
        skipped_3d=skipped_3d,
    )
