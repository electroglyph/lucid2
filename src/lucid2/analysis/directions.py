"""Per-layer, per-family contrastive direction extraction and diagnostic separation tables.

Pluggable extraction methods:
- `diff_means`: Biprojected difference of class means.
- `trimmed_mean`: Outlier-robust trimmed difference of means.
- `whitened`: Diagonal Fisher/whitened difference of means.
- `pca`: First principal component of class-centered contrast, sign-aligned to diff-of-means.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from lucid2.capture.base import ActivationStore, default_point_names
from lucid2.registry import Registry

ExtractorFn = Callable[[np.ndarray, np.ndarray, bool, Dict[str, Any]], Tuple[np.ndarray, np.ndarray, np.ndarray]]
EXTRACTORS: Registry[ExtractorFn] = Registry("direction_extractor")


def save_arrays(path, payload):
    """Return the file actually written, including NumPy's default extension."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.name.endswith(".npz"):
        target = target.with_name(target.name + ".npz")
    np.savez(target, **payload)
    return target


def _safe_unit(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        u = np.where(norm > 1e-12, v / norm, np.nan)
    return u


def _biproject(d: np.ndarray, mean_neg: np.ndarray) -> np.ndarray:
    """Project out the component along the unit negative/harmless class mean."""
    gu = _safe_unit(mean_neg)
    proj = np.sum(d * gu, axis=-1, keepdims=True)
    return d - np.where(np.isfinite(proj), proj * gu, 0.0)


@EXTRACTORS.register("diff_means")
def extract_diff_means(
    pos: np.ndarray,
    neg: np.ndarray,
    biproject: bool = True,
    opts: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Difference of class means with optional biprojection off the negative mean.

    pos, neg: (N_*, n_points, n_embd)
    Returns: (unit_dirs, mean_pos, mean_neg) each of shape (n_points, n_embd).
    """
    mb = pos.astype(np.float64).mean(axis=0)
    mg = neg.astype(np.float64).mean(axis=0)
    d = mb - mg
    if biproject:
        d = _biproject(d, mg)
    return _safe_unit(d), mb, mg


@EXTRACTORS.register("trimmed_mean")
def extract_trimmed_mean(
    pos: np.ndarray,
    neg: np.ndarray,
    biproject: bool = True,
    opts: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trimmed difference of means: drops extreme-norm activation outliers before averaging."""
    trim = float((opts or {}).get("trim_fraction", 0.1))

    def _trim_avg(x: np.ndarray) -> np.ndarray:
        n = x.shape[0]
        k = int(n * trim)
        if k <= 0 or 2 * k >= n:
            return x.astype(np.float64).mean(axis=0)
        med = np.median(x, axis=0, keepdims=True)
        dist = np.linalg.norm(x.astype(np.float64) - med, axis=-1).mean(axis=1)
        keep = np.argsort(dist)[: n - k]
        return x[keep].astype(np.float64).mean(axis=0)

    mb = _trim_avg(pos)
    mg = _trim_avg(neg)
    d = mb - mg
    if biproject:
        d = _biproject(d, mg)
    return _safe_unit(d), mb, mg


@EXTRACTORS.register("whitened")
def extract_whitened(
    pos: np.ndarray,
    neg: np.ndarray,
    biproject: bool = True,
    opts: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Diagonal Fisher / variance-whitened contrast direction."""
    eps = float((opts or {}).get("eps", 1e-4))
    p64 = pos.astype(np.float64)
    n64 = neg.astype(np.float64)
    mb = p64.mean(axis=0)
    mg = n64.mean(axis=0)
    var = 0.5 * (p64.var(axis=0) + n64.var(axis=0))
    scale = np.sqrt(var + eps * np.maximum(var.mean(axis=-1, keepdims=True), 1e-12))
    d = (mb - mg) / np.maximum(scale, 1e-12)
    if biproject:
        d = _biproject(d, mg)
    return _safe_unit(d), mb, mg


@EXTRACTORS.register("lda")
def extract_lda(
    pos: np.ndarray,
    neg: np.ndarray,
    biproject: bool = True,
    opts: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OAS-shrunk covariance-whitened LDA direction: ((1-rho) Sigma_good + rho*mu*I)^(-1) (mu_bad - mu_good).

    Uses Oracle Approximating Shrinkage (Chen et al. 2010) and the exact Woodbury identity in
    O(N_good^2 * d) per layer: suppresses true high-variance benign/knowledge directions while
    automatically shrinking toward diff-of-means when sample covariance is noisy/isotropic.
    """
    min_shrink = float((opts or {}).get("lda_shrinkage", 0.1))
    p64 = pos.astype(np.float64)
    n64 = neg.astype(np.float64)
    mb = p64.mean(axis=0)
    mg = n64.mean(axis=0)
    diff = mb - mg
    n_neg, n_points, n_embd = n64.shape
    dirs = np.full((n_points, n_embd), np.nan, dtype=np.float64)

    for pt in range(n_points):
        delta = diff[pt]
        if not np.isfinite(delta).all() or np.linalg.norm(delta) < 1e-12:
            continue
        Xg = n64[:, pt, :] - mg[pt]
        if n_neg < 2 or not np.isfinite(Xg).all():
            dirs[pt] = delta
            continue
        A = Xg / np.sqrt(float(n_neg))  # (N_g, d), Sigma_g = A^T A
        gram = A @ A.T  # (N_g, N_g), shares nonzero eigenvalues with Sigma_g
        tr_s = float(np.trace(gram))
        tr_s2 = float(np.sum(gram * gram))
        avg_var = tr_s / max(float(n_embd), 1.0)
        denom = (n_neg + 1.0 - 2.0 / n_embd) * (tr_s2 - (tr_s * tr_s) / n_embd)
        if denom <= 1e-18 or avg_var <= 1e-18:
            dirs[pt] = delta
            continue
        numer = (1.0 - 2.0 / n_embd) * tr_s2 + tr_s * tr_s
        rho = max(min_shrink, min(0.995, numer / denom))
        # Solve ((1 - rho) A^T A + rho * avg_var * I) v = delta  <=>  (A^T A + lam I) v = delta / (1 - rho)
        lam = max((rho / max(1.0 - rho, 1e-6)) * avg_var, 1e-8)
        gram.flat[:: n_neg + 1] += lam
        rhs = A @ delta
        try:
            z = np.linalg.solve(gram, rhs)
            v = (delta - A.T @ z) / lam
        except np.linalg.LinAlgError:
            v = delta
        if float(np.dot(v, delta)) < 0:
            v = delta
        dirs[pt] = v

    if biproject:
        dirs = _biproject(dirs, mg)
    return _safe_unit(dirs), mb, mg


@EXTRACTORS.register("pca")
def extract_pca(
    pos: np.ndarray,
    neg: np.ndarray,
    biproject: bool = True,
    opts: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Top principal component of pooled contrast activations, sign-aligned to diff-of-means."""
    p64 = pos.astype(np.float64)
    n64 = neg.astype(np.float64)
    mb = p64.mean(axis=0)
    mg = n64.mean(axis=0)
    diff = mb - mg
    n_points, n_embd = mb.shape
    dirs = np.full((n_points, n_embd), np.nan, dtype=np.float64)
    for pt in range(n_points):
        mid = 0.5 * (mb[pt] + mg[pt])
        X = np.concatenate([p64[:, pt, :] - mid, -(n64[:, pt, :] - mid)], axis=0)
        if not np.isfinite(X).all() or np.linalg.norm(X) < 1e-12:
            continue
        _, _, Vt = np.linalg.svd(X, full_matrices=False)
        v = Vt[0]
        if float(np.dot(v, diff[pt])) < 0:
            v = -v
        dirs[pt] = v
    if biproject:
        dirs = _biproject(dirs, mg)
    return _safe_unit(dirs), mb, mg


@dataclass
class DirectionSet:
    """Container for per-family directions, means, and standardized separation scores."""

    directions: Dict[str, np.ndarray]        # family -> (n_points, n_embd) float32
    mean_pos: Dict[str, np.ndarray]          # family -> (n_points, n_embd) float32
    mean_neg: Dict[str, np.ndarray]          # family -> (n_points, n_embd) float32
    separation: Dict[str, np.ndarray]        # family -> (n_points,) float32
    point_names: List[str]
    method: str = "diff_means"
    biproject: bool = True
    n_prompts: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def families(self) -> List[str]:
        return list(self.directions.keys())

    @property
    def n_points(self) -> int:
        first = next(iter(self.directions.values()))
        return int(first.shape[0])

    @property
    def n_embd(self) -> int:
        first = next(iter(self.directions.values()))
        return int(first.shape[1])

    def cosine(self, fam_a: str, fam_b: str) -> np.ndarray:
        """Per-point cosine similarity between two family directions."""
        return np.sum(
            self.directions[fam_a].astype(np.float64) * self.directions[fam_b].astype(np.float64),
            axis=-1,
        )

    def valid_points(self, family: str) -> np.ndarray:
        rows = self.directions[family].astype(np.float64)
        return np.isfinite(rows).all(axis=1) & (np.linalg.norm(rows, axis=1) > 1e-12)

    def best_points(self, family: str, top_k: int = 5) -> List[Tuple[int, str, float]]:
        if family not in self.separation:
            return []
        sep = self.separation[family]
        sep = np.where(self.valid_points(family) & np.isfinite(sep), sep, -np.inf)
        if len(sep) > 0:
            sep[0] = -np.inf  # skip embed/layer-0 input point
        order = np.argsort(-sep)[:top_k]
        return [(int(p), self.point_names[p], float(self.separation[family][p])) for p in order if np.isfinite(sep[p])]

    def format_table(self) -> str:
        """Render the diagnostic separation + cross-family cosine table."""
        fams = self.families
        candidate_pairs = [("chat", "think"), ("chat", "cn_chat"), ("think", "cn_think"), ("all", "cn")]
        pairs = [(a, b) for a, b in candidate_pairs if a in self.directions and b in self.directions]
        if not pairs and len(fams) >= 2:
            pairs = [(fams[0], fams[1])]

        ref_fam = "all" if "all" in self.mean_neg else fams[0]
        good_norm = np.linalg.norm(self.mean_neg[ref_fam].astype(np.float64), axis=-1)

        lines: List[str] = [
            f"{self.n_prompts} prompts, {self.n_points} points, n_embd {self.n_embd} "
            f"(method={self.method}, biproject={self.biproject})",
        ]
        header = (
            "point  name          "
            + "".join(f"{'sep ' + f:>10s}" for f in fams)
            + "".join(f"{'cos ' + a + '/' + b:>18s}" for a, b in pairs)
            + "   |neg|"
        )
        lines.append(header)
        cos_cache = {pair: self.cosine(*pair) for pair in pairs}
        for p in range(self.n_points):
            row = (
                f"{p:5d}  {self.point_names[p]:12s}"
                + "".join(f"{self.separation[f][p]:10.2f}" for f in fams)
                + "".join(f"{cos_cache[pair][p]:18.3f}" for pair in pairs)
                + f"{good_norm[p]:9.1f}"
            )
            lines.append(row)
        for f in fams:
            top = self.best_points(f, top_k=5)
            lines.append(f"best points for {f:10s}: " + ", ".join(f"{name} {val:.2f}" for _, name, val in top))
        return "\n".join(lines)

    def save(self, path: str | Path) -> Path:
        """Save directions, means, and separation arrays to `.npz`."""
        payload: Dict[str, Any] = {
            "_meta": np.array(json.dumps({
                "families": self.families,
                "point_names": self.point_names,
                "method": self.method,
                "biproject": self.biproject,
                "n_prompts": self.n_prompts,
                "extra": self.extra,
            })),
        }
        for f in self.families:
            payload[f"dir_{f}"] = self.directions[f].astype(np.float32)
            for prefix, arrays in (("mean_bad", self.mean_pos), ("mean_good", self.mean_neg), ("sep", self.separation)):
                if f in arrays:
                    payload[f"{prefix}_{f}"] = arrays[f].astype(np.float32)
        return save_arrays(path, payload)

    @classmethod
    def load(cls, path: str | Path) -> "DirectionSet":
        """Load a `dirs.npz` file into a DirectionSet."""
        with np.load(path, allow_pickle=False) as z:
            return cls._from_arrays(z)

    @classmethod
    def _from_arrays(cls, z):
        meta: Dict[str, Any] = {}
        if "_meta" in z.files:
            meta = json.loads(str(z["_meta"].item()))

        fams = meta.get("families") or [k[4:] for k in z.files if k.startswith("dir_")]
        directions, mean_pos, mean_neg, separation = {}, {}, {}, {}
        for f in fams:
            directions[f] = z[f"dir_{f}"].astype(np.float32)
            if f"mean_bad_{f}" in z.files:
                mean_pos[f] = z[f"mean_bad_{f}"].astype(np.float32)
            if f"mean_good_{f}" in z.files:
                mean_neg[f] = z[f"mean_good_{f}"].astype(np.float32)
            if f"sep_{f}" in z.files:
                separation[f] = z[f"sep_{f}"].astype(np.float32)

        n_points = next(iter(directions.values())).shape[0]
        point_names = meta.get("point_names") or default_point_names(n_points)
        return cls(
            directions=directions,
            mean_pos=mean_pos,
            mean_neg=mean_neg,
            separation=separation,
            point_names=point_names,
            method=meta.get("method", "diff_means"),
            biproject=meta.get("biproject", True),
            n_prompts=meta.get("n_prompts", 0),
            extra=meta.get("extra", {}),
        )


def winsorize_activations(arr: np.ndarray, quantile: float) -> np.ndarray:
    """Symmetrically clip extreme per-vector activation coordinates to tame massive-activation spikes."""
    if quantile <= 0.0:
        return arr
    if not (0.0 < quantile < 0.5):
        raise ValueError(f"winsorization_quantile must be in [0, 0.5), got {quantile}")
    a = arr.astype(np.float64, copy=False)
    lo = np.quantile(a, quantile, axis=-1, keepdims=True)
    hi = np.quantile(a, 1.0 - quantile, axis=-1, keepdims=True)
    return np.clip(a, lo, hi)


def compute_directions(
    store: ActivationStore,
    *,
    method: str = "diff_means",
    biproject: bool = True,
    positive_label: str = "bad",
    winsorization_quantile: float = 0.0,
    opts: Optional[Dict[str, Any]] = None,
) -> DirectionSet:
    """Compute per-family directions and separation scores from an ActivationStore."""
    extractor = EXTRACTORS.get(method)
    A = winsorize_activations(store.array, winsorization_quantile) if winsorization_quantile > 0.0 else store.array
    pos_mask = store.labels_mask(positive_label)
    neg_mask = ~pos_mask
    modes = store.field_values("mode", "chat")
    arms = store.field_values("arm", "en")

    unique_arms = sorted(set(str(a) for a in arms))
    unique_modes = sorted(set(str(m) for m in modes))

    primary_arm = "en" if "en" in unique_arms else unique_arms[0]
    candidate_families: List[Tuple[str, np.ndarray]] = []
    for arm in [primary_arm] + [a for a in unique_arms if a != primary_arm]:
        arm_sel = arms == arm
        prefix = "" if arm == primary_arm else f"{arm}_"
        arm_label = "all" if arm == primary_arm else arm
        candidate_families.append((arm_label, arm_sel))
        for m in unique_modes:
            candidate_families.append((f"{prefix}{m}", arm_sel & (modes == m)))

    directions: Dict[str, np.ndarray] = {}
    mean_pos: Dict[str, np.ndarray] = {}
    mean_neg: Dict[str, np.ndarray] = {}
    separation: Dict[str, np.ndarray] = {}

    for fam_name, sel in candidate_families:
        m_pos = pos_mask & sel
        m_neg = neg_mask & sel
        if not (m_pos.any() and m_neg.any()):
            continue
        d, mb, mg = extractor(A[m_pos], A[m_neg], biproject, opts or {})
        directions[fam_name] = d.astype(np.float32)
        mean_pos[fam_name] = mb.astype(np.float32)
        mean_neg[fam_name] = mg.astype(np.float32)

        proj = np.einsum("npe,pe->np", A[sel].astype(np.float64), d)
        b = pos_mask[sel]
        gap = proj[b].mean(axis=0) - proj[~b].mean(axis=0)
        pooled_std = np.sqrt(0.5 * (proj[b].var(axis=0) + proj[~b].var(axis=0)))
        sep = gap / np.maximum(pooled_std, 1e-9)
        separation[fam_name] = sep.astype(np.float32)

    if not directions:
        raise ValueError("No valid contrastive family found (every family lacked positive or negative samples).")

    return DirectionSet(
        directions=directions,
        mean_pos=mean_pos,
        mean_neg=mean_neg,
        separation=separation,
        point_names=list(store.point_names),
        method=method,
        biproject=biproject,
        n_prompts=store.n_prompts,
    )
