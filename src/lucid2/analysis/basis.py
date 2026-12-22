"""Subspace basis construction, singular spectrum diagnostics, and post-norm gain correction.

Supports:
- `auto`: automatically selects active layer range, stride, families, and rank from separation scores.
- `svd:K:lo-hi[/step][:fam1,fam2]`: top-K right singular vectors over capture points lo..hi.
- `svd:auto(thresh):lo-hi[/step][:fam1,fam2]`: smallest rank K capturing `thresh` cumulative energy.
- `points:36,37c,40t` (or bare `36,37c`): explicit per-point candidate directions.
- Sandwich-norm gain correction: `P = orth(g ⊙ Q)` via QR so `g ⊙ (W' x)` stays orthogonal to `Q`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from lucid2.analysis.directions import DirectionSet


@dataclass
class BasisResult:
    """Orthonormal (or explicit) candidate basis built from a DirectionSet."""

    spec: str
    basis: np.ndarray               # (n_embd, K) float64 global fallback / summary basis
    candidate_names: List[str]
    families: List[str]
    singular_energy: Optional[np.ndarray] = None  # fraction of energy per singular vector
    n_source_rows: int = 0
    is_orthonormal: bool = True
    per_layer_basis: Optional[np.ndarray] = None  # optional (n_layer, n_embd, K) float64

    @property
    def rank(self) -> int:
        return int(self.basis.shape[1])

    @property
    def n_embd(self) -> int:
        return int(self.basis.shape[0])

    @property
    def is_per_layer(self) -> bool:
        return self.per_layer_basis is not None

    def basis_for_layer(self, layer: int) -> np.ndarray:
        """Return `(n_embd, K)` basis for `layer` (layer-local if available, else global)."""
        if self.per_layer_basis is not None and 0 <= layer < self.per_layer_basis.shape[0]:
            return self.per_layer_basis[layer]
        return self.basis

    def truncated(self, k: int) -> np.ndarray:
        if k < 1 or k > self.rank:
            raise ValueError(f"Requested rank k={k} outside [1, {self.rank}]")
        return self.basis[:, :k]

    def truncated_per_layer(self, k: int, n_layer: Optional[int] = None) -> np.ndarray:
        """Return `(n_layer, n_embd, k)` if layer-local, else `(n_embd, k)`."""
        if k < 1 or k > self.rank:
            raise ValueError(f"Requested rank k={k} outside [1, {self.rank}]")
        if self.per_layer_basis is None:
            return self.basis[:, :k]
        L = self.per_layer_basis.shape[0] if n_layer is None else min(int(n_layer), self.per_layer_basis.shape[0])
        return self.per_layer_basis[:L, :, :k]

    def summary_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "spec": self.spec,
            "rank": self.rank,
            "n_embd": self.n_embd,
            "families": self.families,
            "rows": self.n_source_rows,
            "is_orthonormal": self.is_orthonormal,
            "is_per_layer": self.is_per_layer,
        }
        if self.singular_energy is not None:
            e = self.singular_energy[:8]
            out["energy"] = [round(float(x), 4) for x in e]
            out["cum_energy"] = [round(float(x), 4) for x in np.cumsum(e)]
        return out


def build_basis(dirs: DirectionSet, spec: str) -> BasisResult:
    """Construct a candidate direction matrix `(n_embd, K)` (or per-layer `(L, n_embd, K)`) from a DirectionSet.

    Supports:
    - `local[:K[:win][:fams]]`: layer-local orthonormal subspace per layer (default window=1).
    - `auto`: automatically selects an SVD spec from separation scores and singular spectrum.
    - `svd:K:lo-hi[/step][:fams]`: global top-K right singular vectors.
    - `points:36,37c,40t`: explicit per-point candidate directions.
    """
    spec = spec.strip()
    if spec.lower() == "auto":
        spec = auto_basis_spec(dirs)
    if spec.lower() == "local" or spec.lower().startswith("local:"):
        return _build_local_basis(dirs, spec)
    if spec.startswith("svd:"):
        return _build_svd_basis(dirs, spec)
    raw = spec[len("points:"):] if spec.startswith("points:") else spec
    return _build_points_basis(dirs, spec, raw)


def _measured_svd(rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Keep only right singular vectors supported by the measured row span."""
    _, singular, vectors = np.linalg.svd(rows, full_matrices=False)
    if not len(singular) or singular[0] == 0:
        raise ValueError("No nonzero direction vectors available")
    threshold = np.finfo(singular.dtype).eps * max(rows.shape) * singular[0]
    rank = int(np.count_nonzero(singular > threshold))
    power = singular[:rank] ** 2
    return power / power.sum(), vectors[:rank]


def _direction_rows(dirs, families, points):
    rows = np.concatenate([dirs.directions[f][points] for f in families]).astype(np.float64)
    rows = rows[np.isfinite(rows).all(axis=1)]
    norms = np.linalg.norm(rows, axis=1)
    valid = norms > 1e-12
    if not valid.any():
        raise ValueError("No finite nonzero direction vectors found for selected points")
    return rows[valid] / norms[valid, None]


def _energy_rank(energy, threshold):
    if not 0 < threshold <= 1:
        raise ValueError(f"Energy threshold must be in (0, 1], got {threshold}")
    return min(len(energy), int(np.searchsorted(np.cumsum(energy), threshold)) + 1)


def auto_basis_spec(
    dirs: DirectionSet,
    *,
    max_k: int = 4,
    energy_threshold: float = 0.85,
    min_sep_fraction: float = 0.35,
) -> str:
    """Automatically choose `svd:K:lo-hi[/step]:families` from separation scores and spectrum."""
    fams = [f for f in ("chat", "think", "cn") if f in dirs.directions]
    if not fams:
        fams = [dirs.families[0]]

    if max_k < 1:
        raise ValueError("max_k must be positive")
    combined = np.full(dirs.n_points, -np.inf, dtype=np.float64)
    available = np.zeros(dirs.n_points, dtype=bool)
    for family in fams:
        valid = dirs.valid_points(family)
        available |= valid
        if family in dirs.separation:
            scores = dirs.separation[family]
            combined = np.maximum(combined, np.where(valid & np.isfinite(scores), scores, -np.inf))

    # Skip the embedding and infer both the stride and its starting parity.
    valid_pts = np.flatnonzero(np.isfinite(combined[1:])) + 1
    if len(valid_pts):
        peak = float(combined[valid_pts].max())
        cutoff = peak * min_sep_fraction if peak > 0 else -np.inf
        strong = valid_pts[combined[valid_pts] >= cutoff]
        if not len(strong):
            strong = valid_pts
    else:
        strong = valid_pts = np.flatnonzero(available[1:]) + 1
        if not len(strong):
            raise ValueError("No finite nonzero direction vectors after the embedding")
    lo, hi = int(strong[0]), int(strong[-1])
    step = 2 if np.all(valid_pts % 2 == valid_pts[0] % 2) else 1
    rows = _direction_rows(dirs, fams, slice(lo, hi + 1, step))
    energy, _ = _measured_svd(rows)
    k = _energy_rank(energy, energy_threshold)
    if "chat" in fams and "think" in fams:
        cos = dirs.cosine("chat", "think")[valid_pts]
        finite = cos[np.isfinite(cos)]
        if len(finite) and float(np.median(finite)) < 0.7:
            k = max(k, 2)
    k = min(k, max_k, len(energy))

    rng_str = f"{lo}-{hi}/{step}" if step > 1 else f"{lo}-{hi}"
    return f"svd:{k}:{rng_str}:{','.join(fams)}"


def _build_local_basis(dirs: DirectionSet, spec: str) -> BasisResult:
    """Build a layer-local orthonormal basis `(n_layer, n_embd, K)` so each layer erases only its own refusal subspace."""
    parts = spec.split(":")
    fams_default = [
        f for f in dirs.directions
        if f in ("chat", "think", "cn") or f.endswith("_chat") or f.endswith("_think")
    ] or [dirs.families[0]]

    K: Optional[int] = None
    win = 1
    fams = list(fams_default)
    if len(parts) >= 2 and parts[1].strip():
        K = int(parts[1].strip())
    if len(parts) >= 3 and parts[2].strip():
        win = max(0, int(parts[2].strip()))
    if len(parts) >= 4 and parts[3].strip():
        fams = [f.strip() for f in parts[3].split(",") if f.strip()]
    for f in fams:
        if f not in dirs.directions:
            raise KeyError(f"Family '{f}' in spec '{spec}' not in DirectionSet {dirs.families}")

    n_layer = max(1, dirs.n_points // 2)
    n_embd = dirs.n_embd
    if K is None:
        K = 2 if len(fams) >= 2 else 1
    K = max(1, min(K, n_embd))

    # Measured global directions supply any rank missing from local windows.
    stacked = _direction_rows(dirs, fams, slice(1, 2 * n_layer, 2))
    g_energy, g_vt = _measured_svd(stacked)
    K = min(K, g_vt.shape[0])
    global_Q = g_vt[:K].T.copy()  # (n_embd, K)

    per_layer = np.zeros((n_layer, n_embd, K), dtype=np.float64)
    total_rows = 0

    for il in range(n_layer):
        loc_rows = []
        for j in range(max(0, il - win), min(n_layer, il + win + 1)):
            dist_w = 1.0 / (1.0 + abs(j - il))
            pt_ffn = 2 * j + 1
            for f in fams:
                if pt_ffn < dirs.n_points:
                    v = dirs.directions[f][pt_ffn].astype(np.float64)
                    if np.isfinite(v).all():
                        nrm = float(np.linalg.norm(v))
                        if nrm > 1e-12:
                            sep = float(dirs.separation[f][pt_ffn]) if f in dirs.separation else 1.0
                            sw = max(sep, 0.1) if np.isfinite(sep) else 0.1
                            loc_rows.append((v / nrm) * (dist_w * sw))
        total_rows += len(loc_rows)

        cols: List[np.ndarray] = []
        if loc_rows:
            _, vt = _measured_svd(np.stack(loc_rows))
            cols.extend(vt[:K])

        # Pad remaining columns with Gram-Schmidt against global_Q so every layer has exact rank K
        for c_idx in range(K):
            if len(cols) >= K:
                break
            cand = global_Q[:, c_idx].copy()
            for existing in cols:
                cand = cand - float(np.dot(cand, existing)) * existing
            nrm = float(np.linalg.norm(cand))
            if nrm > 1e-8:
                cols.append(cand / nrm)

        # Deterministic sign alignment with global reference
        Q_l = np.stack(cols[:K], axis=1)
        Q_l, R_l = np.linalg.qr(Q_l, mode="reduced")
        signs = np.where(np.diag(R_l) < 0, -1.0, 1.0)
        Q_l = Q_l * signs[None, :]
        for c_idx in range(K):
            if float(np.dot(Q_l[:, c_idx], global_Q[:, c_idx])) < 0:
                Q_l[:, c_idx] = -Q_l[:, c_idx]
        per_layer[il] = Q_l

    canonical = f"local:{K}:{win}:{','.join(fams)}"
    return BasisResult(
        spec=canonical,
        basis=global_Q,
        candidate_names=[f"local{j}" for j in range(K)],
        families=fams,
        singular_energy=g_energy,
        n_source_rows=total_rows,
        is_orthonormal=True,
        per_layer_basis=per_layer,
    )


def _build_svd_basis(dirs: DirectionSet, spec: str) -> BasisResult:
    parts = spec.split(":")
    if len(parts) < 3:
        raise ValueError(f"Invalid SVD basis spec '{spec}'. Expected 'svd:<K|auto(t)>:<lo>-<hi>[/<step>][:<fams>]'")

    k_token, rng_token = parts[1], parts[2]
    if len(parts) > 3 and parts[3]:
        fams = [f.strip() for f in parts[3].split(",") if f.strip()]
    else:
        default_fams = [f for f in ("chat", "think") if f in dirs.directions]
        fams = default_fams or [dirs.families[0]]

    for f in fams:
        if f not in dirs.directions:
            raise KeyError(f"Family '{f}' in spec '{spec}' not in DirectionSet {dirs.families}")

    rng_parts = rng_token.split("/")
    lo, hi = map(int, rng_parts[0].split("-"))
    step = int(rng_parts[1]) if len(rng_parts) > 1 else 1
    if lo < 0 or hi < lo or step < 1:
        raise ValueError(f"Invalid point range '{rng_token}' in spec '{spec}'")

    rows = _direction_rows(dirs, fams, slice(lo, hi + 1, step))
    energy, Vt = _measured_svd(rows)

    if k_token.startswith("auto(") and k_token.endswith(")"):
        K = _energy_rank(energy, float(k_token[5:-1]))
    else:
        K = int(k_token)
        if not 1 <= K <= len(energy):
            raise ValueError(f"Requested K={K} outside measured direction rank 1..{len(energy)}")

    basis = Vt[:K].T.copy()  # (n_embd, K), orthonormal columns
    return BasisResult(
        spec=spec,
        basis=basis,
        candidate_names=[f"svd{j}" for j in range(K)],
        families=fams,
        singular_energy=energy,
        n_source_rows=int(rows.shape[0]),
        is_orthonormal=True,
    )


def _build_points_basis(dirs: DirectionSet, full_spec: str, raw: str) -> BasisResult:
    suf_map = {"c": "chat", "t": "think", "n": "cn"}
    points = [p.strip() for p in raw.split(",") if p.strip()]
    vecs: List[np.ndarray] = []
    fams_used: List[str] = []
    for tok in points:
        default = "all" if "all" in dirs.directions else dirs.families[0]
        fam = suf_map.get(tok[-1], default)
        if fam not in dirs.directions:
            raise ValueError(f"Missing direction family {fam} for point {tok}")
        idx = int(tok[:-1] if tok[-1] in suf_map else tok)
        if not 0 <= idx < dirs.n_points:
            raise ValueError(f"Invalid capture point {tok}")
        vecs.append(_direction_rows(dirs, [fam], slice(idx, idx + 1))[0])
        if fam not in fams_used:
            fams_used.append(fam)
    basis = np.stack(vecs, axis=1)
    return BasisResult(
        spec=full_spec,
        basis=basis,
        candidate_names=points,
        families=fams_used,
        singular_energy=None,
        n_source_rows=len(vecs),
        is_orthonormal=(len(vecs) == 1),
    )


def gain_corrected_basis(Q: np.ndarray, gain: Optional[np.ndarray]) -> np.ndarray:
    """Compute sandwich-norm gain-corrected orthonormal basis P = orth(g ⊙ Q).

    If a writer's output passes through RMSNorm(x) * g before entering the residual stream,
    removing P from W gives W' = W - s P P^T W. For s = 1, P^T W' = 0; since g ⊙ Q lies in
    span(P), we have Q^T (g ⊙ W'x) = (g ⊙ Q)^T (W'x) = 0 (up to scalar RMS normalization).
    """
    Q64 = np.asarray(Q, dtype=np.float64)
    if gain is None:
        return Q64
    g64 = np.asarray(gain, dtype=np.float64).reshape(-1, 1)
    if g64.shape[0] != Q64.shape[0]:
        raise ValueError(f"Gain length {g64.shape[0]} does not match Q dim {Q64.shape[0]}")
    scaled = g64 * Q64
    if not np.isfinite(scaled).all():
        raise ValueError("Non-finite gain-corrected directions")
    P, R = np.linalg.qr(scaled, mode="reduced")
    # Every prefix is a possible edit. If a gain removes a candidate, a
    # completion column from QR would suppress an unrelated direction.
    tol = np.finfo(scaled.dtype).eps * max(scaled.shape) * np.linalg.norm(scaled, axis=0)
    diag = np.diag(R)
    if len(diag) == scaled.shape[1] and np.all(np.abs(diag) > tol):
        return P * np.where(diag < 0, -1.0, 1.0)

    # Keep the candidate positions and make dependent columns exact no-ops.
    result = np.zeros_like(scaled)
    for i, column in enumerate(scaled.T):
        previous = result[:, :i]
        residual = column - previous @ (previous.T @ column)
        residual -= previous @ (previous.T @ residual)
        norm = np.linalg.norm(residual)
        if norm > tol[i]:
            result[:, i] = residual / norm
    return result


def direction_stats_summary(
    dirs: DirectionSet,
    spec: str,
    top_k_points: int = 3,
) -> Dict[str, Any]:
    """Produce a structured JSON summary of singular spectrum + best separation points."""
    basis = build_basis(dirs, spec)
    out = basis.summary_dict()
    out["best"] = {
        fam: [[name, round(val, 2)] for _, name, val in dirs.best_points(fam, top_k=top_k_points)]
        for fam in dirs.families
    }
    return out
