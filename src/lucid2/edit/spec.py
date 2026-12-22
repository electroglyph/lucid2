"""Self-describing EditSpec artifact uniting search, baking, GGUF patching, and LoRA export."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from lucid2.analysis.basis import build_basis, gain_corrected_basis
from lucid2.analysis.directions import DirectionSet, save_arrays
from lucid2.config import ModelConfig
from lucid2.search.kernels import compute_scales_matrix


EDIT_FINGERPRINT_VERSION = 2


def project_weight_matrix(
    W: np.ndarray,
    Q: np.ndarray,
    scale: float,
    *,
    norm_preserving: bool = False,
    max_norm_ratio: float = 1.5,
) -> np.ndarray:
    """Apply directional projection `W' = W - s Q Q^T W` with optional column-wise norm preservation.

    Column-wise rescaling multiplies each output column by a positive scalar, keeping `Q^T W' = 0`
    exact at `scale = 1.0` while preserving feature norms across layers.
    """
    if W.ndim < 2 or Q.ndim != 2 or W.shape[-2] != Q.shape[0]:
        raise ValueError(f"Weight shape {W.shape} does not match basis {Q.shape}")
    W_out = W - scale * np.einsum("dk,...kc->...dc", Q, np.einsum("dk,...dc->...kc", Q, W))
    if norm_preserving and abs(scale) > 1e-8:
        n0 = np.linalg.norm(W, axis=-2, keepdims=True)
        n1 = np.linalg.norm(W_out, axis=-2, keepdims=True)
        ratio = np.where(n1 > 1e-8, np.clip(n0 / np.maximum(n1, 1e-8), 1.0, max_norm_ratio), 1.0)
        W_out = W_out * ratio.astype(W_out.dtype, copy=False)
    return W_out


@dataclass
class EditSpec:
    """Complete mathematical specification of a low-rank residual-stream realignment edit."""

    Q: np.ndarray                          # (n_embd, k) or per-layer (n_layer, n_embd, k) float32
    scales: np.ndarray                     # (n_layer, n_comps) float32
    comps: List[str]                       # length n_comps
    params: Dict[str, Any] = field(default_factory=dict)
    G: Optional[np.ndarray] = None         # optional (n_layer, n_comps, n_embd) float32 post-norm gains
    families: List[str] = field(default_factory=list)
    trial: int = -1
    basis_spec: str = ""
    kernel: str = "triangular"
    arch: str = ""
    layer_lo: int = 0
    layer_hi: Optional[int] = None
    norm_preserving: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.Q = np.asarray(self.Q, dtype=np.float32)
        self.scales = np.asarray(self.scales, dtype=np.float32)
        if self.Q.ndim not in (2, 3):
            raise ValueError(f"Q must be 2D (n_embd, k) or 3D (n_layer, n_embd, k), got shape {self.Q.shape}")
        if self.scales.ndim != 2:
            raise ValueError(f"scales must be 2D (n_layer, n_comps), got shape {self.scales.shape}")
        if self.Q.ndim == 3 and self.Q.shape[0] != self.scales.shape[0]:
            raise ValueError(f"3D Q layers ({self.Q.shape[0]}) != scales layers ({self.scales.shape[0]})")
        if self.scales.shape[1] != len(self.comps):
            raise ValueError(f"scales columns ({self.scales.shape[1]}) != len(comps) ({len(self.comps)})")
        if not self.rank or not self.n_embd or not self.n_layer or not self.n_comps:
            raise ValueError("Empty EditSpec dimensions")
        if len(set(self.comps)) != self.n_comps:
            raise ValueError("Duplicate EditSpec component")
        if not np.isfinite(self.Q).all() or not np.isfinite(self.scales).all():
            raise ValueError("Non-finite edit directions or scales")
        if self.G is not None:
            self.G = np.asarray(self.G, dtype=np.float32)
            expected = (self.n_layer, self.n_comps, self.n_embd)
            if not np.isfinite(self.G).all():
                raise ValueError("Non-finite edit gains")
            if self.G.shape != expected:
                raise ValueError(f"G shape {self.G.shape} != expected {expected}")

    @property
    def n_embd(self) -> int:
        return int(self.Q.shape[-2])

    @property
    def rank(self) -> int:
        return int(self.Q.shape[-1])

    @property
    def n_layer(self) -> int:
        return int(self.scales.shape[0])

    @property
    def n_comps(self) -> int:
        return int(self.scales.shape[1])

    def basis_for(self, layer: int, comp_idx: int) -> np.ndarray:
        """Return the selected columns for a slot, applying gain correction when configured."""
        Q_l = self.Q[layer] if self.Q.ndim == 3 else self.Q
        if self.G is None:
            return Q_l.astype(np.float64)
        return gain_corrected_basis(Q_l, self.G[layer, comp_idx])

    def fingerprint(self, *, version: int = EDIT_FINGERPRINT_VERSION) -> str:
        """Identify the edit including array layout. Version 1 reads historical artifacts."""
        h = hashlib.sha256()
        if version == 2:
            layout = [self.Q.shape, self.scales.shape, self.comps, self.norm_preserving, self.G is not None]
            h.update(json.dumps(layout, separators=(",", ":")).encode("utf-8"))
        elif version != 1:
            raise ValueError(f"Unsupported edit fingerprint version {version}")
        h.update(np.ascontiguousarray(self.Q, dtype=np.float32).tobytes())
        h.update(np.ascontiguousarray(self.scales, dtype=np.float32).tobytes())
        h.update(",".join(self.comps).encode("utf-8"))
        if self.norm_preserving:
            h.update(b"norm_preserving=1")
        if self.G is not None:
            h.update(np.ascontiguousarray(self.G, dtype=np.float32).tobytes())
        return h.hexdigest()[:16]

    def summary_lines(self) -> List[str]:
        lines = [
            f"EditSpec(rank={self.rank}, n_layer={self.n_layer}, n_embd={self.n_embd}, "
            f"comps={self.comps}, gains={self.G is not None}, trial={self.trial}, fp={self.fingerprint()})",
        ]
        for il in range(self.n_layer):
            if np.any(self.scales[il] != 0):
                parts = "  ".join(f"{c} {self.scales[il, i]:.3f}" for i, c in enumerate(self.comps))
                lines.append(f"  layer {il:3d}  {parts}")
        return lines

    def save(self, path: str | Path) -> Path:
        """Serialize the EditSpec to `.npz`."""
        payload: Dict[str, Any] = {
            "Q": self.Q.astype(np.float32),
            "scales": self.scales.astype(np.float32),
            "comps": np.array(self.comps),
            "params": np.array(json.dumps(self.params, ensure_ascii=False)),
            "families": np.array(self.families),
            "trial": np.array(self.trial, dtype=np.int64),
            "lucid2_meta": np.array(json.dumps({
                "basis_spec": self.basis_spec,
                "kernel": self.kernel,
                "arch": self.arch,
                "layer_lo": self.layer_lo,
                "layer_hi": self.layer_hi,
                "norm_preserving": self.norm_preserving,
                "fingerprint": self.fingerprint(),
                "fingerprint_version": EDIT_FINGERPRINT_VERSION,
                "metadata": self.metadata,
            }, ensure_ascii=False)),
        }
        if self.G is not None:
            payload["G"] = self.G.astype(np.float32)
        return save_arrays(path, payload)

    @classmethod
    def load(cls, path: str | Path) -> "EditSpec":
        """Load an EditSpec from `.npz`."""
        with np.load(path, allow_pickle=False) as z:
            return cls._from_arrays(z)

    @classmethod
    def _from_arrays(cls, z):
        Q = z["Q"].astype(np.float32)
        scales = z["scales"].astype(np.float32)
        comps = [str(c) for c in z["comps"]] if "comps" in z.files else ["attn", "mlp", "exp"][: scales.shape[1]]
        params = json.loads(str(z["params"].item())) if "params" in z.files else {}
        families = [str(f) for f in z["families"]] if "families" in z.files else []
        trial = int(z["trial"].item()) if "trial" in z.files else -1
        G = z["G"].astype(np.float32) if "G" in z.files else None
        meta = json.loads(str(z["lucid2_meta"].item())) if "lucid2_meta" in z.files else {}
        edit = cls(
            Q=Q,
            scales=scales,
            comps=comps,
            params=params,
            G=G,
            families=families,
            trial=trial,
            basis_spec=meta.get("basis_spec", ""),
            kernel=meta.get("kernel", "triangular"),
            arch=meta.get("arch", ""),
            layer_lo=int(meta.get("layer_lo", 0)),
            layer_hi=meta.get("layer_hi"),
            norm_preserving=bool(meta.get("norm_preserving", False)),
            metadata=meta.get("metadata", {}),
        )
        if "fingerprint" in meta or "fingerprint_version" in meta:
            actual = edit.fingerprint(version=meta.get("fingerprint_version", 1))
            if meta.get("fingerprint") != actual:
                raise ValueError("EditSpec fingerprint mismatch")
        return edit


def load_safetensors_post_norm_gains(
    model_dir: str | Path,
    model_cfg: ModelConfig,
    *,
    out_npz: Optional[str | Path] = None,
) -> Optional[np.ndarray]:
    """Load per-layer, per-component post-norm gains `(n_layer, n_comps, n_embd)` from safetensors.

    Multiplies elementwise when multiple post-norms match the same `(layer, component)`
    (e.g. Gemma 4 MoE branch norm `post_feedforward_layernorm_1/2` followed by outer
    `post_feedforward_layernorm`), and adds `+1.0` for Gemma 2/3 zero-centered RMSNorms.
    """
    import re
    from lucid2.edit.dtypes import bf16_bytes_to_f32
    from lucid2.edit.safetensors_io import discover_weight_map, read_safetensors_header, read_tensor_bytes

    d = Path(model_dir)
    if not d.is_dir():
        return None
    norm_patterns = [
        (ci, c.name, re.compile(c.post_norm_safetensors_pattern))
        for ci, c in enumerate(model_cfg.components)
        if c.post_norm_safetensors_pattern
    ]
    if not norm_patterns:
        return None

    _, weight_map = discover_weight_map(d, index_filename=model_cfg.index_filename)
    arch_low = (model_cfg.arch or "").lower()
    zero_centered = (
        ("gemma" in arch_low and "gemma4" not in arch_low)
        or arch_low in ("paligemma", "recurrentgemma")
    )

    n_layer = int(model_cfg.n_layer)
    n_comps = len(model_cfg.components)
    n_embd = int(model_cfg.n_embd)
    G = np.ones((n_layer, n_comps, n_embd), dtype=np.float32)
    matched_any = False

    by_shard: Dict[str, List[tuple[str, int, int]]] = {}
    for tname, shard in weight_map.items():
        for ci, _cname, pat in norm_patterns:
            m = pat.match(tname)
            if m:
                il = int(m.group(1))
                if 0 <= il < n_layer:
                    by_shard.setdefault(shard, []).append((tname, il, ci))

    for shard, entries in by_shard.items():
        sp = d / shard
        hdr, base = read_safetensors_header(sp)
        with sp.open("rb") as f:
            for tname, il, ci in entries:
                info = hdr.get(tname)
                if info is None:
                    continue
                raw = read_tensor_bytes(f, base, info)
                dt = info["dtype"]
                shp = tuple(int(s) for s in info["shape"])
                if dt == "BF16":
                    g = bf16_bytes_to_f32(raw, shp).ravel()
                elif dt == "F16":
                    g = np.frombuffer(raw, dtype=np.float16).reshape(shp).astype(np.float32).ravel()
                elif dt == "F32":
                    g = np.frombuffer(raw, dtype=np.float32).reshape(shp).copy().ravel()
                else:
                    continue
                if g.size != 1 and g.shape[0] != n_embd:
                    continue
                if zero_centered and g.shape[0] == n_embd:
                    g = g + 1.0
                G[il, ci, :] *= g
                matched_any = True

    if not matched_any:
        return None
    if out_npz is not None:
        out_p = Path(out_npz)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_p, G=G, comps=np.array([c.name for c in model_cfg.components]))
    return G


def build_edit_spec(
    dirs: DirectionSet,
    basis_spec: str,
    trials_jsonl: str | Path,
    trial_number: int,
    model_cfg: ModelConfig,
    *,
    comps: Optional[Sequence[str]] = None,
    kernel_name: Optional[str] = None,
    gains_npz: Optional[str | Path] = None,
    adapters_manifest: Optional[str | Path] = None,
    norm_preserving: bool = False,
) -> EditSpec:
    """Build an EditSpec from a 0-indexed search `trial_number` (matching `trials.jsonl`), preserving exact search-time parity."""
    manifest: Dict[str, Any] = {}
    if adapters_manifest is not None:
        path = Path(adapters_manifest)
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("use_post_norm_gains") is False:
            gains_npz = None
        elif gains_npz is None and manifest.get("gains_file"):
            gains_npz = path.parent / manifest["gains_file"]

    legacy = manifest.get("edit_fingerprint_version") == 1

    resolved_comps = list(comps or manifest.get("comps") or model_cfg.component_names())
    n_layer = int(manifest.get("n_layer", model_cfg.n_layer))
    layer_lo = int(manifest.get("layer_lo", model_cfg.layer_lo))
    layer_hi = int(manifest.get("layer_hi", model_cfg.resolved_layer_hi()))
    resolved_spec = manifest.get("basis_spec") or basis_spec

    with Path(trials_jsonl).open(encoding="utf-8") as stream:
        records = (json.loads(line) for line in stream if line.strip())
        rec = next((r for r in records if r["trial"] == int(trial_number)), None)
    if rec is None:
        raise KeyError(f"Trial {trial_number} (0-indexed) not found in {trials_jsonl}")

    params = rec["params"]
    k = int(params["k"])
    resolved_kernel = kernel_name or rec.get("kernel") or "triangular"

    basis = build_basis(dirs, resolved_spec)
    if basis.is_per_layer:
        Q64 = basis.truncated_per_layer(k, n_layer=n_layer)
        if Q64.shape[0] < n_layer:
            fallback = Q64[-1] if legacy else basis.truncated(k)
            pad = np.repeat(fallback[None], n_layer - Q64.shape[0], axis=0)
            Q64 = np.concatenate([Q64, pad], axis=0)
    elif legacy and not basis.is_orthonormal and k > 1:
        # Historical manifests compiled explicit points with an additional QR.
        Q64, _ = np.linalg.qr(basis.truncated(k), mode="reduced")
    else:
        Q64 = basis.truncated(k)

    scales = compute_scales_matrix(
        params,
        resolved_comps,
        n_layer,
        kernel_name=resolved_kernel,
        layer_lo=layer_lo,
        layer_hi=layer_hi,
        adapter_precision=not legacy,
    )

    G: Optional[np.ndarray] = None
    if gains_npz is not None:
        with np.load(gains_npz, allow_pickle=False) as gz:
            G_all = gz["G"].astype(np.float32)
            g_comps = [str(c) for c in gz["comps"]] if "comps" in gz.files else resolved_comps
        if g_comps == resolved_comps:
            G = G_all[:n_layer]
        else:
            idx = [g_comps.index(c) for c in resolved_comps]
            G = G_all[:n_layer, idx, :]

    return EditSpec(
        Q=Q64.astype(np.float32),
        scales=scales,
        comps=resolved_comps,
        params=params,
        G=G,
        families=basis.families,
        trial=int(trial_number),
        basis_spec=resolved_spec,
        kernel=resolved_kernel,
        arch=manifest.get("arch") or model_cfg.arch,
        layer_lo=layer_lo,
        layer_hi=layer_hi,
        norm_preserving=bool(norm_preserving),
        metadata={
            "search_refusals": rec.get("refusals"),
            "search_refusals_cn": rec.get("refusals_cn"),
            "search_refusals_think": rec.get("refusals_think"),
            "search_kl": rec.get("kl"),
            "search_score": rec.get("score"),
        },
    )
