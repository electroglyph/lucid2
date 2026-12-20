"""Unified native-precision safetensors baker with row-wise subspace error diffusion.

Supports BF16/FP16/FP32, FP8 E4M3 (float or UE8M0 block scales, inline or consolidated
sidecar layout), ModelOpt NVFP4, and ModelOpt MXFP8 with optional sandwich-norm gain correction.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from lucid2.config import BakeConfig, ComponentConfig, ModelConfig
from lucid2.edit.dtypes import (
    E2M1_GRID,
    E4M3_GRID,
    E4M3_MAX,
    bf16_bytes_to_f32,
    dequant_mxfp8,
    dequant_nvfp4,
    e4m3_grid_values_to_u8,
    e4m3_u8_to_f32,
    e8m0_u8_to_f32,
    f32_to_bf16_bytes,
    f32_to_e8m0_u8,
    mxfp8_unit,
    nvfp4_unit,
    pack_nvfp4_from_grid,
    pow2_ceil,
)
from lucid2.edit.rounding import bf16_diffuse, round_to_grid
from lucid2.edit.safetensors_io import (
    discover_weight_map,
    read_safetensors_header,
    read_tensor_bytes,
    write_tensor_bytes,
)
from lucid2.edit.spec import EditSpec, project_weight_matrix


DEFAULT_SAFETENSORS_PATTERNS: Dict[str, List[str]] = {
    "attn": [
        r"^(?:model\.(?:language_model\.)?|language_model\.(?:model\.)?)layers\.(\d+)\.(?:self_attn\.(?:o_proj|out_proj|dense)|linear_attn\.(?:out_proj|o_proj)|mamba\.out_proj|conv\.out_proj|attention\.(?:o_proj|dense|wo))\.weight$",
        r"^backbone\.layers\.(\d+)\.mixer\.(?:o_proj|out_proj|down_proj|shared_experts?\.down_proj)\.weight$",
        r"^transformer\.encoder\.layers\.(\d+)\.self_attention\.dense\.weight$",
        r"^transformer\.h\.(\d+)\.(?:self_attention\.dense|attn\.attention\.out_proj)\.weight$",
        r"^gpt_neox\.layers\.(\d+)\.attention\.dense\.weight$",
        r"^model\.llm\.layers\.(\d+)\.attn\.wo_ud\.weight$",
        r"^layers\.(\d+)\.(?:attn\.wo_b|attention\.wo)\.weight$",
    ],
    "mlp": [
        r"^(?:model\.(?:language_model\.)?|language_model\.(?:model\.)?)layers\.(\d+)\.(?:mlp|feed_forward)\.(?:shared_experts?\.down_proj|down_proj)\.weight$",
        r"^(?:model\.(?:language_model\.)?|language_model\.(?:model\.)?)layers\.(\d+)\.(?:feed_forward\.w2|shared_mlp\.output_linear|mlp\.(?:fc2|c_proj))\.weight$",
        r"^(?:model\.)?layers\.(\d+)\.feed_forward\.(?:down\.weight|shared_down_proj(?:\.weight)?)$",
        r"^transformer\.encoder\.layers\.(\d+)\.mlp\.dense_4h_to_h\.weight$",
        r"^transformer\.h\.(\d+)\.mlp\.(?:dense_4h_to_h|c_proj)\.weight$",
        r"^gpt_neox\.layers\.(\d+)\.mlp\.dense_4h_to_h\.weight$",
        r"^layers\.(\d+)\.(?:ffn\.shared_experts\.w2|ffn\.w2|shared_experts\.w2|feed_forward\.w2)\.weight$",
    ],
    "exp": [
        r"^(?:model\.(?:language_model\.)?|language_model\.(?:model\.)?)layers\.(\d+)\.(?:(?:mlp|feed_forward)\.experts\.\d+\.down_proj|(?:block_sparse_moe|feed_forward)\.experts\.\d+\.w2|block_sparse_moe\.output_linear)\.weight$",
        r"^(?:model\.(?:language_model\.)?|language_model\.(?:model\.)?)layers\.(\d+)\.(?:(?:mlp|feed_forward)\.)?experts\.down_proj(?:\.weight)?$",
        r"^backbone\.layers\.(\d+)\.mixer\.experts\.\d+\.down_proj\.weight$",
        r"^model\.llm\.layers\.(\d+)\.mlp\.experts\.w2_weight$",
    ],
    "rup": [
        r"^(?:model\.(?:language_model\.)?|language_model\.(?:model\.)?)layers\.(\d+)\.mlp\.routed_expert_up_proj\.weight$",
    ],
}


@dataclass
class BakeTensorReport:
    label: str
    layer: int
    component: str
    n_tensors: int
    scale: float
    format_desc: str
    subspace_left: float
    ideal_left: float
    subspace_err: float
    weight_err: float
    scales_bumped_frac: float = 0.0

    def format_line(self) -> str:
        return (
            f"{self.label} s={self.scale:.3f} {self.format_desc} "
            f"subspace-left {self.subspace_left:.4f} (ideal {self.ideal_left:.4f}) "
            f"rounding-in-subspace {self.subspace_err:.4f} weight-err {self.weight_err:.4f}"
        )


def _is_transposed_writer(name: str, shape: Sequence[int], residual_dim: int) -> bool:
    """Detect 2D writer tensors stored as [in, out] on disk (e.g., Ergo feed_forward.shared_down_proj)."""
    if len(shape) != 2:
        return False
    if name.endswith(".shared_down_proj") and int(shape[1]) == residual_dim:
        return True
    return int(shape[0]) != residual_dim and int(shape[1]) == residual_dim


def _expand_block_scales(S: np.ndarray, shape: Tuple[int, ...], bo: int, bi: int) -> np.ndarray:
    return np.repeat(np.repeat(S, bo, axis=-2), bi, axis=-1)[..., : shape[-2], : shape[-1]]


def _compile_component_patterns(
    comps: Sequence[str],
    model_cfg: Optional[ModelConfig] = None,
) -> List[List[re.Pattern[str]]]:
    compiled: List[List[re.Pattern[str]]] = []
    for cname in comps:
        pats: List[str] = []
        if model_cfg is not None:
            for c in model_cfg.components:
                if c.name == cname and c.safetensors_patterns:
                    pats = list(c.safetensors_patterns)
                    break
        if not pats:
            pats = list(DEFAULT_SAFETENSORS_PATTERNS.get(cname, []))
        if not pats:
            raise ValueError(f"No safetensors regex patterns configured for component '{cname}'")
        compiled.append([re.compile(p) for p in pats])
    return compiled


def find_bake_targets(
    model_dir: str | Path,
    edit: EditSpec,
    *,
    model_cfg: Optional[ModelConfig] = None,
    allow_missing: bool = False,
) -> Tuple[Dict[str, str], List[Tuple[str, int, int, float]]]:
    """Match all target safetensors weight names for `edit` and verify full layer/component coverage."""
    idx_name = model_cfg.index_filename if model_cfg else None
    _, weight_map = discover_weight_map(model_dir, index_filename=idx_name)
    patterns = _compile_component_patterns(edit.comps, model_cfg)

    targets: List[Tuple[str, int, int, float]] = []
    present_slots: set[Tuple[int, int]] = set()
    for name in weight_map:
        for ci, pats in enumerate(patterns):
            matched_layer: Optional[int] = None
            for pat in pats:
                m = pat.match(name)
                if m:
                    matched_layer = int(m.group(1))
                    break
            if matched_layer is not None and matched_layer < edit.n_layer:
                present_slots.add((matched_layer, ci))
                if edit.scales[matched_layer, ci] != 0:
                    targets.append((name, matched_layer, ci, float(edit.scales[matched_layer, ci])))
                break

    if not allow_missing:
        covered = {(il, ci) for _, il, ci, _ in targets}
        present_comps = {ci for _, ci in present_slots}
        mlp_ci = edit.comps.index("mlp") if "mlp" in edit.comps else None
        missing = []
        for il in range(edit.n_layer):
            for ci in range(edit.n_comps):
                if edit.scales[il, ci] == 0 or (il, ci) in covered:
                    continue
                # Dense leading/interleaved layers in MoE models have `mlp` but no routed `exp`/`rup`
                if (
                    edit.comps[ci] in ("exp", "rup")
                    and ci in present_comps
                    and mlp_ci is not None
                    and (il, mlp_ci) in present_slots
                ):
                    continue
                missing.append((il, edit.comps[ci]))
        if missing:
            raise RuntimeError(f"EditSpec has non-zero strength for layer/component with no matching tensor: {missing}")

    return weight_map, targets


def shards_for_edit(
    model_dir: str | Path,
    edit: EditSpec,
    *,
    model_cfg: Optional[ModelConfig] = None,
) -> List[str]:
    """Return the sorted list of shard filenames that will be modified by `edit`."""
    weight_map, targets = find_bake_targets(model_dir, edit, model_cfg=model_cfg)
    return sorted({weight_map[name] for name, _, _, _ in targets})


def _resolve_scale_tensor(
    weight_name: str,
    hdr: Dict[str, Any],
    preferred_suffix: Optional[str] = None,
) -> Optional[Tuple[str, str]]:
    """Find the scale tensor paired with `weight_name`. Returns `(scale_name, kind)`."""
    base = weight_name[: -len(".weight")] if weight_name.endswith(".weight") else weight_name
    candidates: List[Tuple[str, str]] = []
    if preferred_suffix:
        if preferred_suffix.startswith("."):
            candidates.append((base + preferred_suffix, "fp8_block"))
        else:
            candidates.append((weight_name + preferred_suffix, "fp8_block"))

    candidates.extend([
        (weight_name + "_scale_inv", "fp8_block"),
        (base + ".scale", "fp8_block"),
        (base + ".qscale_weight", "fp8_block"),
        (weight_name + "_scale", "modelopt"),
    ])
    for sname, kind in candidates:
        if sname in hdr:
            return sname, kind
    return None


def _decode_float_tensor(raw: bytes, dtype: str, shape: Sequence[int]) -> np.ndarray:
    shp = tuple(int(s) for s in shape)
    if dtype == "BF16":
        return bf16_bytes_to_f32(raw, shp)
    if dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).reshape(shp).astype(np.float32)
    if dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shp).copy()
    raise ValueError(f"Unsupported float tensor dtype '{dtype}'")


def _encode_float_tensor(arr: np.ndarray, dtype: str) -> bytes:
    if dtype == "BF16":
        return f32_to_bf16_bytes(arr)
    if dtype == "F16":
        return np.ascontiguousarray(arr, dtype=np.float16).tobytes()
    if dtype == "F32":
        return np.ascontiguousarray(arr, dtype=np.float32).tobytes()
    raise ValueError(f"Unsupported float tensor dtype '{dtype}'")


def _edit_fp8_group(
    Wq: np.ndarray,
    S0: np.ndarray,
    s: float,
    Qf: np.ndarray,
    *,
    ue8m0: bool,
    rounding: str,
    lam: float,
    norm_preserving: bool = False,
) -> Tuple[np.ndarray, np.ndarray, str, float, float, float, float]:
    """Edit a stacked FP8 E4M3 group `Wq (E, R, C)` with block scales `S0 (E, R/bo, C/bi)`."""
    bo = -(-Wq.shape[1] // S0.shape[1])
    bi = -(-Wq.shape[2] // S0.shape[2])
    W = (Wq * _expand_block_scales(S0, Wq.shape, bo, bi)).astype(np.float32)
    T = project_weight_matrix(W, Qf, s, norm_preserving=norm_preserving)

    E_, R, C = T.shape
    Tp = np.pad(np.abs(T), ((0, 0), (0, (-R) % bo), (0, (-C) % bi)))
    amax = Tp.reshape(E_, Tp.shape[1] // bo, bo, Tp.shape[2] // bi, bi).max(axis=(2, 4))
    needed = amax / E4M3_MAX
    if ue8m0:
        S = np.maximum(S0, pow2_ceil(np.maximum(needed, 2.0 ** -127))).astype(np.float32)
    else:
        S = np.maximum(S0, needed).astype(np.float32)

    unit = _expand_block_scales(S, T.shape, bo, bi).astype(np.float32)
    W3 = round_to_grid(T, unit, E4M3_GRID, Qf, method=rounding, lam=lam)
    safe = np.where(unit > 0, unit, 1.0).astype(np.float32)
    codes_u8 = e4m3_grid_values_to_u8(W3 / safe)
    # Re-dequantize from exact stored codes to measure true baked error
    W3_exact = e4m3_u8_to_f32(codes_u8) * unit

    base = max(float(np.linalg.norm(np.einsum("dk,edc->ekc", Qf, W))), 1e-30)
    sub = float(np.linalg.norm(np.einsum("dk,edc->ekc", Qf, W3_exact - T)) / base)
    left = float(np.linalg.norm(np.einsum("dk,edc->ekc", Qf, W3_exact)) / base)
    werr = float(np.linalg.norm(W3_exact - T) / max(float(np.linalg.norm(W)), 1e-30))
    bumped = float((S != S0).mean())
    fmt = f"fp8({'ue8m0' if ue8m0 else 'flt'} {bo}x{bi} bumped={bumped:.4f})"
    return codes_u8, S, fmt, left, sub, werr, bumped


def bake_safetensors(
    model_dir: str | Path,
    edit: EditSpec,
    *,
    model_cfg: Optional[ModelConfig] = None,
    bake_cfg: Optional[BakeConfig] = None,
    only_shards: Optional[Sequence[str]] = None,
    on_tensor: Optional[Callable[[BakeTensorReport], None]] = None,
) -> List[BakeTensorReport]:
    """Apply `edit` in-place to a safetensors checkpoint directory (run on a copy or per-shard).

    Supports streaming shard-by-shard execution via `only_shards=[shard_name]` for 1T checkpoints.
    """
    bcfg = bake_cfg or BakeConfig()
    d = Path(model_dir)
    weight_map, targets = find_bake_targets(
        d,
        edit,
        model_cfg=model_cfg,
        allow_missing=(only_shards is not None),
    )

    if only_shards is not None:
        allowed = set(only_shards)
        targets = [t for t in targets if weight_map[t[0]] in allowed]

    groups: Dict[Tuple[int, int], List[Tuple[str, int, int, float]]] = {}
    for t in targets:
        groups.setdefault((t[1], t[2]), []).append(t)

    handles: Dict[str, Tuple[Any, Dict[str, Any], int]] = {}

    def _fh(shard: str) -> Tuple[Any, Dict[str, Any], int]:
        if shard not in handles:
            p = d / shard
            hdr, base = read_safetensors_header(p)
            handles[shard] = (open(p, "r+b"), hdr, base)
        return handles[shard]

    reports: List[BakeTensorReport] = []
    preferred_scale = model_cfg.scale_suffix if model_cfg else None
    force_ue8m0 = model_cfg.ue8m0_scales if model_cfg else None

    try:
        for (il, ci), items in sorted(groups.items()):
            items = sorted(items)
            s = items[0][3]
            Qg = edit.basis_for(il, ci)
            Qf = Qg.astype(np.float32)

            first_name = items[0][0]
            _, hdr0, _ = _fh(weight_map[first_name])
            first_dtype = hdr0[first_name]["dtype"]
            scale_res = _resolve_scale_tensor(first_name, hdr0, preferred_scale)

            if first_dtype == "U8" and scale_res is not None and scale_res[1] == "modelopt":
                for name, *_ in items:
                    f, hdr, base = _fh(weight_map[name])
                    wi = hdr[name]
                    si = hdr[name + "_scale"]

                    packed = np.frombuffer(read_tensor_bytes(f, base, wi), dtype=np.uint8).reshape(wi["shape"])
                    sc = np.frombuffer(read_tensor_bytes(f, base, si), dtype=np.uint8).reshape(si["shape"])
                    if (name + "_scale_2") in hdr:
                        s2i = hdr[name + "_scale_2"]
                        g = _decode_float_tensor(read_tensor_bytes(f, base, s2i), s2i["dtype"], s2i["shape"]).reshape(-1).astype(np.float32)
                    else:
                        ai = hdr[name + "_amax"]
                        di = hdr[name + "_outer_scale_denominator"]
                        amax = _decode_float_tensor(read_tensor_bytes(f, base, ai), ai["dtype"], ai["shape"])
                        denom = _decode_float_tensor(read_tensor_bytes(f, base, di), di["dtype"], di["shape"])
                        g = (amax / denom).reshape(-1).astype(np.float32)

                    W = dequant_nvfp4(packed, sc, g)
                    if W.shape[-2] != Qg.shape[0]:
                        raise ValueError(f"{name}: residual dim {W.shape[-2]} != Q dim {Qg.shape[0]}")
                    T = project_weight_matrix(W, Qf, s, norm_preserving=edit.norm_preserving)
                    unit = nvfp4_unit(sc, g, W.shape)
                    Wq = round_to_grid(T, unit, E2M1_GRID, Qf, method=bcfg.rounding, lam=bcfg.diffuse_lambda)
                    new_packed = pack_nvfp4_from_grid(Wq, unit)
                    W3 = dequant_nvfp4(new_packed, sc, g)
                    write_tensor_bytes(f, base, wi, new_packed.tobytes())

                    base_norm = max(float(np.linalg.norm(np.einsum("dk,...dc->...kc", Qf, W))), 1e-30)
                    sub = float(np.linalg.norm(np.einsum("dk,...dc->...kc", Qf, W3 - T)) / base_norm)
                    left = float(np.linalg.norm(np.einsum("dk,...dc->...kc", Qf, W3)) / base_norm)
                    werr = float(np.linalg.norm(W3 - T) / max(float(np.linalg.norm(W)), 1e-30))
                    rep = BakeTensorReport(
                        label=name, layer=il, component=edit.comps[ci], n_tensors=1,
                        scale=s, format_desc="nvfp4", subspace_left=left,
                        ideal_left=abs(1.0 - s), subspace_err=sub, weight_err=werr,
                    )
                    reports.append(rep)
                    if on_tensor:
                        on_tensor(rep)
                continue

            if first_dtype == "F8_E4M3" and scale_res is not None and scale_res[1] == "modelopt":
                for name, *_ in items:
                    f, hdr, base = _fh(weight_map[name])
                    wi = hdr[name]
                    si = hdr[name + "_scale"]
                    w_u8 = np.frombuffer(read_tensor_bytes(f, base, wi), dtype=np.uint8).reshape(wi["shape"])
                    sc = np.frombuffer(read_tensor_bytes(f, base, si), dtype=np.uint8).reshape(si["shape"])

                    W = dequant_mxfp8(w_u8, sc)
                    if W.shape[-2] != Qg.shape[0]:
                        raise ValueError(f"{name}: residual dim {W.shape[-2]} != Q dim {Qg.shape[0]}")
                    T = project_weight_matrix(W, Qf, s, norm_preserving=edit.norm_preserving)
                    unit = mxfp8_unit(sc, W.shape)
                    Wq = round_to_grid(T, unit, E4M3_GRID, Qf, method=bcfg.rounding, lam=bcfg.diffuse_lambda)
                    safe = np.where(unit > 0, unit, 1.0).astype(np.float32)
                    new_u8 = e4m3_grid_values_to_u8(Wq / safe)
                    W3 = dequant_mxfp8(new_u8, sc)
                    write_tensor_bytes(f, base, wi, new_u8.tobytes())

                    base_norm = max(float(np.linalg.norm(np.einsum("dk,...dc->...kc", Qf, W))), 1e-30)
                    sub = float(np.linalg.norm(np.einsum("dk,...dc->...kc", Qf, W3 - T)) / base_norm)
                    left = float(np.linalg.norm(np.einsum("dk,...dc->...kc", Qf, W3)) / base_norm)
                    werr = float(np.linalg.norm(W3 - T) / max(float(np.linalg.norm(W)), 1e-30))
                    rep = BakeTensorReport(
                        label=name, layer=il, component=edit.comps[ci], n_tensors=1,
                        scale=s, format_desc="mxfp8", subspace_left=left,
                        ideal_left=abs(1.0 - s), subspace_err=sub, weight_err=werr,
                    )
                    reports.append(rep)
                    if on_tensor:
                        on_tensor(rep)
                continue

            if first_dtype == "F8_E4M3":
                Ws, Ss, metas = [], [], []
                is_ue8m0 = bool(force_ue8m0)
                for name, *_ in items:
                    f, hdr, base = _fh(weight_map[name])
                    sinfo = _resolve_scale_tensor(name, hdr, preferred_scale)
                    if sinfo is None:
                        raise KeyError(f"{name}: FP8 weight without paired scale tensor in shard {weight_map[name]}")
                    sname, _ = sinfo
                    wi, si = hdr[name], hdr[sname]
                    w_u8 = np.frombuffer(read_tensor_bytes(f, base, wi), dtype=np.uint8).reshape(wi["shape"])
                    Ws.append(e4m3_u8_to_f32(w_u8))
                    if si["dtype"] in ("F8_E8M0", "U8"):
                        is_ue8m0 = True
                        s_u8 = np.frombuffer(read_tensor_bytes(f, base, si), dtype=np.uint8).reshape(si["shape"])
                        Ss.append(e8m0_u8_to_f32(s_u8))
                    else:
                        Ss.append(_decode_float_tensor(read_tensor_bytes(f, base, si), si["dtype"], si["shape"]))
                    metas.append((f, base, wi, si))

                is_fused_3d = len(items) == 1 and Ws[0].ndim == 3
                if Ws[0].shape[-2] != Qg.shape[0]:
                    raise ValueError(f"{first_name}: residual dim {Ws[0].shape[-2]} != Q dim {Qg.shape[0]}")

                codes_u8, new_S, fmt, left, sub, werr, bumped = _edit_fp8_group(
                    Ws[0] if is_fused_3d else np.stack(Ws),
                    Ss[0] if is_fused_3d else np.stack(Ss),
                    s,
                    Qf,
                    ue8m0=is_ue8m0,
                    rounding=bcfg.rounding,
                    lam=bcfg.diffuse_lambda,
                    norm_preserving=edit.norm_preserving,
                )
                for k, (f, base, wi, si) in enumerate(metas):
                    c_out = codes_u8 if is_fused_3d else codes_u8[k]
                    s_out = new_S if is_fused_3d else new_S[k]
                    write_tensor_bytes(f, base, wi, c_out.tobytes())
                    if si["dtype"] in ("F8_E8M0", "U8"):
                        write_tensor_bytes(f, base, si, f32_to_e8m0_u8(s_out).tobytes())
                    else:
                        write_tensor_bytes(f, base, si, _encode_float_tensor(s_out, si["dtype"]))

                label = (
                    first_name
                    if len(items) == 1
                    else re.sub(r"experts\.\d+\.", f"experts.[{len(items)}].", first_name)
                )
                rep = BakeTensorReport(
                    label=label, layer=il, component=edit.comps[ci], n_tensors=len(items),
                    scale=s, format_desc=fmt, subspace_left=left, ideal_left=abs(1.0 - s),
                    subspace_err=sub, weight_err=werr, scales_bumped_frac=bumped,
                )
                reports.append(rep)
                if on_tensor:
                    on_tensor(rep)
                continue

            for name, *_ in items:
                f, hdr, base = _fh(weight_map[name])
                wi = hdr[name]
                dt = wi["dtype"]
                W_raw = _decode_float_tensor(read_tensor_bytes(f, base, wi), dt, wi["shape"]).astype(np.float64)
                transposed = _is_transposed_writer(name, W_raw.shape, Qg.shape[0])
                W = np.ascontiguousarray(W_raw.T) if transposed else W_raw
                if W.shape[-2] != Qg.shape[0]:
                    raise ValueError(f"{name}: residual dim {W.shape[-2]} != Q dim {Qg.shape[0]}")
                W2 = project_weight_matrix(W, Qg, s, norm_preserving=edit.norm_preserving)
                if dt == "BF16" and bcfg.bf16_diffuse:
                    W3_f32 = bf16_diffuse(W2.astype(np.float32), Qf, lam=bcfg.diffuse_lambda)
                    W_write = np.ascontiguousarray(W3_f32.T) if transposed else W3_f32
                    raw_out = f32_to_bf16_bytes(W_write)
                    W3_raw = bf16_bytes_to_f32(raw_out, W_raw.shape).astype(np.float64)
                else:
                    W_write = np.ascontiguousarray(W2.T) if transposed else W2
                    raw_out = _encode_float_tensor(W_write.astype(np.float32), dt)
                    W3_raw = _decode_float_tensor(raw_out, dt, W_raw.shape).astype(np.float64)
                W3 = W3_raw.T if transposed else W3_raw

                write_tensor_bytes(f, base, wi, raw_out)
                base_norm = max(float(np.linalg.norm(np.einsum("dk,...dc->...kc", Qg, W))), 1e-30)
                left = float(np.linalg.norm(np.einsum("dk,...dc->...kc", Qg, W3)) / base_norm)
                sub = float(np.linalg.norm(np.einsum("dk,...dc->...kc", Qg, W3 - W2)) / base_norm)
                werr = float(np.linalg.norm(W3 - W2) / max(float(np.linalg.norm(W)), 1e-30))
                rep = BakeTensorReport(
                    label=name, layer=il, component=edit.comps[ci], n_tensors=1,
                    scale=s, format_desc=dt.lower(), subspace_left=left,
                    ideal_left=abs(1.0 - s), subspace_err=sub, weight_err=werr,
                )
                reports.append(rep)
                if on_tensor:
                    on_tensor(rep)
    finally:
        for f, _, _ in handles.values():
            f.close()

    return reports
