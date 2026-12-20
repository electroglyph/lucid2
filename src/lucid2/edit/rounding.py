"""Quantization rounding engines with deterministic row-wise subspace error diffusion.

Low-rank directional edits are often smaller than half a quantization step in FP8/FP4/k-quants,
causing plain round-to-nearest to snap most of the edit back. Row-wise error diffusion picks
floor or ceil per weight along the residual dimension to cancel accumulated error along Q.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def diffuse_grid(
    target: np.ndarray,
    unit: np.ndarray,
    grid: np.ndarray,
    Q: np.ndarray,
    *,
    lam: float = 100.0,
    offset: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Row-wise subspace error diffusion onto an arbitrary sorted 1D code grid.

    Args:
        target: `(E, R, C)` or `(R, C)` float32 target weights, where `R = n_embd` (residual dim).
        unit: same shape as `target`, per-element scale factor.
        grid: sorted 1D float32 array of representable code values.
        Q: `(R, k)` orthonormal basis.
        lam: penalty weight on accumulated rounding error along Q (default 100.0).
        offset: optional affine per-element offset (same shape as `target`, e.g. for Q4_K).

    Returns:
        Grid-snapped float32 tensor (in dequantized value space: `grid_code * unit + offset`).
    """
    squeeze = target.ndim == 2
    T = target[None, ...] if squeeze else target
    U = unit[None, ...] if squeeze else unit
    O = (offset[None, ...] if squeeze else offset) if offset is not None else None

    T = np.asarray(T, dtype=np.float32)
    U = np.asarray(U, dtype=np.float32)
    G = np.asarray(grid, dtype=np.float32)
    Qf = np.asarray(Q, dtype=np.float32)

    E_, R, C = T.shape
    k = Qf.shape[1]
    safe = np.where(U != 0, U, 1.0).astype(np.float32)
    e = np.zeros((k, E_, C), dtype=np.float32)
    out = np.empty_like(T)

    for i in range(R):
        t_i = T[:, i]
        u_i = U[:, i]
        o_i = O[:, i] if O is not None else 0.0
        x = (t_i - o_i) / safe[:, i]
        j = np.clip(np.searchsorted(G, x), 1, len(G) - 1)
        lo = G[j - 1] * u_i + o_i
        hi = G[j] * u_i + o_i
        dlo = lo - t_i
        dhi = hi - t_i
        q = Qf[i][:, None, None]
        clo = dlo * dlo + lam * np.sum((e + q * dlo) ** 2, axis=0)
        chi = dhi * dhi + lam * np.sum((e + q * dhi) ** 2, axis=0)
        v = np.where(chi < clo, hi, lo)
        v = np.where(u_i != 0, v, o_i if O is not None else np.zeros_like(v))
        out[:, i] = v
        e += q * (v - t_i)

    return out[0] if squeeze else out


def bf16_diffuse(target: np.ndarray, Q: np.ndarray, *, lam: float = 100.0) -> np.ndarray:
    """Row-wise subspace error diffusion between neighboring exact BF16 values.

    Args:
        target: `(R, C)` or `(E, R, C)` float32 targets.
        Q: `(R, k)` orthonormal basis.

    Returns:
        float32 array whose entries are exact BF16 values.
    """
    squeeze = target.ndim == 2
    T = np.ascontiguousarray(target[None, ...] if squeeze else target, dtype=np.float32)
    Qf = np.asarray(Q, dtype=np.float32)
    E_, R, C = T.shape
    k = Qf.shape[1]
    e = np.zeros((k, E_, C), dtype=np.float32)
    out = np.empty_like(T)

    mask = np.uint32(0xFFFF0000)
    step = np.uint32(0x00010000)

    for i in range(R):
        x = np.ascontiguousarray(T[:, i], dtype=np.float32)
        xu = x.view(np.uint32)
        trunc = xu & mask
        tz = trunc.view(np.float32)                 # neighbor toward zero
        aw = (trunc + step).view(np.float32)        # neighbor away from zero
        aw = np.where(tz == x, tz, aw)
        lo = np.minimum(tz, aw)
        hi = np.maximum(tz, aw)
        dlo = lo - x
        dhi = hi - x
        q = Qf[i][:, None, None]
        clo = dlo * dlo + lam * np.sum((e + q * dlo) ** 2, axis=0)
        chi = dhi * dhi + lam * np.sum((e + q * dhi) ** 2, axis=0)
        v = np.where(chi < clo, hi, lo)
        out[:, i] = v
        e += q * (v - x)

    return out[0] if squeeze else out


def stochastic_grid(
    target: np.ndarray,
    unit: np.ndarray,
    grid: np.ndarray,
    *,
    seed: int = 0,
    offset: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Unbiased stochastic rounding onto a sorted 1D grid (dequantized value space)."""
    T = np.asarray(target, dtype=np.float32)
    U = np.asarray(unit, dtype=np.float32)
    G = np.asarray(grid, dtype=np.float32)
    O = np.asarray(offset, dtype=np.float32) if offset is not None else 0.0
    safe = np.where(U != 0, U, 1.0).astype(np.float32)
    x = np.clip((T - O) / safe, float(G[0]), float(G[-1]))
    j = np.clip(np.searchsorted(G, x, side="right") - 1, 0, len(G) - 2)
    lo, hi = G[j], G[j + 1]
    span = np.maximum(hi - lo, 1e-30)
    prob = (x - lo) / span
    rng = np.random.default_rng(seed)
    chosen = np.where(rng.random(x.shape) < prob, hi, lo)
    val = chosen * U + O
    return np.where(U != 0, val, O if offset is not None else np.zeros_like(val)).astype(np.float32)


def nearest_grid(
    target: np.ndarray,
    unit: np.ndarray,
    grid: np.ndarray,
    *,
    offset: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Standard round-to-nearest onto a sorted 1D grid (dequantized value space)."""
    T = np.asarray(target, dtype=np.float32)
    U = np.asarray(unit, dtype=np.float32)
    G = np.asarray(grid, dtype=np.float32)
    O = np.asarray(offset, dtype=np.float32) if offset is not None else 0.0
    safe = np.where(U != 0, U, 1.0).astype(np.float32)
    x = (T - O) / safe
    j = np.clip(np.searchsorted(G, x), 1, len(G) - 1)
    lo, hi = G[j - 1], G[j]
    chosen = np.where(np.abs(x - lo) <= np.abs(hi - x), lo, hi)
    val = chosen * U + O
    return np.where(U != 0, val, O if offset is not None else np.zeros_like(val)).astype(np.float32)


def round_to_grid(
    target: np.ndarray,
    unit: np.ndarray,
    grid: np.ndarray,
    Q: np.ndarray,
    *,
    method: str = "diffuse",
    lam: float = 100.0,
    seed: int = 0,
    offset: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Unified dispatcher for grid rounding (`diffuse` | `stochastic` | `rtn`)."""
    if method == "diffuse":
        return diffuse_grid(target, unit, grid, Q, lam=lam, offset=offset)
    if method == "stochastic":
        return stochastic_grid(target, unit, grid, seed=seed, offset=offset)
    if method in ("rtn", "nearest"):
        return nearest_grid(target, unit, grid, offset=offset)
    raise ValueError(f"Unknown rounding method '{method}'. Expected 'diffuse', 'stochastic', or 'rtn'.")
