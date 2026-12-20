"""Build rank-1 directional-ablation LoRA adapters for llama-server search.

For candidate unit direction r and residual writer weight W (output dim = n_embd):
    B = -r        shape (..., n_embd, 1)
    A = r^T W     shape (..., 1, d_in)
With `adapter.lora.alpha = 0.0`, request-time scale `s` realizes `W' = W - s r r^T W`
without weight rewrites. Supports 2D weights, 3D fused experts, and post-norm gain correction.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from lucid2.analysis.basis import BasisResult, build_basis, gain_corrected_basis
from lucid2.analysis.directions import DirectionSet
from lucid2.config import ComponentConfig, ModelConfig
from lucid2.edit.gguf_io import (
    dequantize_gguf_tensor,
    iter_gguf_files,
    read_gguf_header,
    read_gguf_tensor_raw,
    write_lora_gguf,
)


@dataclass
class AdapterBuildResult:
    out_dir: Path
    index_path: Path
    gains_path: Optional[Path]
    n_adapters: int
    n_tensors: int
    comps: List[str]
    rank: int
    basis_spec: str


def build_rank1_adapters(
    gguf_dir: str | Path,
    dirs: DirectionSet,
    basis_spec: str,
    out_dir: str | Path,
    model_cfg: ModelConfig,
) -> AdapterBuildResult:
    """Generate one rank-1 LoRA GGUF per (candidate, layer, component) plus a self-describing index.json."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    basis_res: BasisResult = build_basis(dirs, basis_spec)
    C0 = basis_res.basis.astype(np.float64)  # (n_embd, K)
    n_embd, K = C0.shape

    layer_lo = model_cfg.layer_lo
    layer_hi = model_cfg.resolved_layer_hi()
    comps = model_cfg.components
    comp_names = [c.name for c in comps]

    # Discover target writer tensors & optional post-norm gain vectors from GGUF headers
    targets: Dict[str, Tuple[Path, ComponentConfig, int]] = {}
    gains_map: Dict[Tuple[int, str], np.ndarray] = {}

    for gguf_path in iter_gguf_files(gguf_dir):
        hdr = read_gguf_header(gguf_path)
        for tname, tinfo in hdr.tensors.items():
            if not tname.startswith("blk."):
                continue
            parts = tname.split(".")
            if len(parts) < 3 or not parts[1].isdigit():
                continue
            il = int(parts[1])
            for comp in comps:
                if any(tname.endswith(suf) for suf in comp.gguf_suffixes) and layer_lo <= il < layer_hi:
                    targets[tname] = (gguf_path, comp, il)
                if (
                    model_cfg.use_post_norm_gains
                    and comp.post_norm_gguf_suffix
                    and tname.endswith(comp.post_norm_gguf_suffix)
                    and il < model_cfg.n_layer
                ):
                    raw = read_gguf_tensor_raw(gguf_path, hdr, tname)
                    g = dequantize_gguf_tensor(raw, tinfo.qtype, tinfo.ne).astype(np.float64).ravel()
                    gains_map[(il, comp.name)] = g

    if not targets:
        raise RuntimeError(
            f"No target writer tensors matched in {gguf_dir} for components {comp_names} "
            f"in layer range [{layer_lo}, {layer_hi})"
        )

    gains_path: Optional[Path] = None
    G: Optional[np.ndarray] = None
    if model_cfg.use_post_norm_gains:
        G = np.ones((model_cfg.n_layer, len(comps), n_embd), dtype=np.float64)
        for (il, cname), g in gains_map.items():
            if il < model_cfg.n_layer:
                G[il, comp_names.index(cname)] = g
        gains_path = out / "gains.npz"
        np.savez(gains_path, G=G, comps=np.array(comp_names))

    index_entries: List[Dict[str, Any]] = []
    sorted_names = sorted(targets, key=lambda n: (int(n.split(".")[1]), n))
    header_cache: Dict[Path, Any] = {}

    for tname in sorted_names:
        gguf_path, comp, il = targets[tname]
        if gguf_path not in header_cache:
            header_cache[gguf_path] = read_gguf_header(gguf_path)
        hdr = header_cache[gguf_path]
        tinfo = hdr.tensors[tname]
        raw = read_gguf_tensor_raw(gguf_path, hdr, tname)
        W = dequantize_gguf_tensor(raw, tinfo.qtype, tinfo.ne).astype(np.float32)  # (..., n_embd, d_in)
        if W.shape[-2] != n_embd:
            raise ValueError(f"Tensor {tname} output dim {W.shape[-2]} != basis n_embd {n_embd}")

        base_name = tname[: -len(".weight")] if tname.endswith(".weight") else tname
        C_layer = basis_res.basis_for_layer(il).astype(np.float64)
        if G is not None:
            Cl = gain_corrected_basis(C_layer, G[il, comp_names.index(comp.name)])
        else:
            Cl = C_layer

        for ci in range(K):
            rv = Cl[:, ci].astype(np.float32)
            # W is (..., n_embd, d_in); A = r^T W -> (..., 1, d_in); B = -r -> (..., n_embd, 1)
            A = (W.swapaxes(-1, -2) @ rv)[..., None, :]
            B = np.broadcast_to(-rv[:, None], W.shape[:-1] + (1,)).copy()
            fn = f"c{ci}_l{il}_{comp.name}.gguf"
            write_lora_gguf(
                out / fn,
                arch=model_cfg.arch,
                tensors={
                    f"{base_name}.weight.lora_a": np.ascontiguousarray(A, dtype=np.float32),
                    f"{base_name}.weight.lora_b": np.ascontiguousarray(B, dtype=np.float32),
                },
                alpha=0.0,
            )
            index_entries.append({
                "id": len(index_entries),
                "file": fn,
                "cand": ci,
                "point": basis_res.candidate_names[ci],
                "layer": il,
                "comp": comp.name,
                "tensor": tname,
            })

    # Write both the list-compatible `index.json` and rich `manifest.json`
    index_path = out / "index.json"
    index_path.write_text(json.dumps(index_entries, indent=1) + "\n", encoding="utf-8")

    manifest = {
        "arch": model_cfg.arch,
        "basis_spec": basis_spec,
        "n_layer": model_cfg.n_layer,
        "n_embd": n_embd,
        "layer_lo": layer_lo,
        "layer_hi": layer_hi,
        "comps": comp_names,
        "rank": K,
        "use_post_norm_gains": model_cfg.use_post_norm_gains,
        "gains_file": gains_path.name if gains_path else None,
        "n_adapters": len(index_entries),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return AdapterBuildResult(
        out_dir=out,
        index_path=index_path,
        gains_path=gains_path,
        n_adapters=len(index_entries),
        n_tensors=len(sorted_names),
        comps=comp_names,
        rank=K,
        basis_spec=basis_spec,
    )
