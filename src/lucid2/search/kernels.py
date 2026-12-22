"""Extensible per-layer ablation/steering depth kernels.

Centralizes kernel evaluation so search, verify, and make_edit always produce identical
per-layer, per-component strength schedules.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from lucid2.registry import Registry

KernelFn = Callable[[int, float, float, float, float], float]
KERNELS: Registry[KernelFn] = Registry("depth_kernel")


@KERNELS.register("triangular")
def triangular_kernel(il: int, max_w: float, peak: float, width: float, min_frac: float) -> float:
    """Clamped triangular depth kernel over [peak - width, peak + width]."""
    if width <= 0:
        return max_w if il == round(peak) else 0.0
    d = abs(il - peak)
    if d > width:
        return 0.0
    return float(max_w - (d / width) * max_w * (1.0 - min_frac))


@KERNELS.register("trapezoid")
def trapezoid_kernel(il: int, max_w: float, peak: float, width: float, min_frac: float) -> float:
    """Flat plateau of half-width 0.4*width followed by linear taper to width."""
    if width <= 0:
        return max_w if il == round(peak) else 0.0
    d = abs(il - peak)
    if d > width:
        return 0.0
    plateau = 0.4 * width
    if d <= plateau:
        return float(max_w)
    t = (d - plateau) / max(width - plateau, 1e-9)
    return float(max_w - t * max_w * (1.0 - min_frac))


@KERNELS.register("gaussian")
def gaussian_kernel(il: int, max_w: float, peak: float, width: float, min_frac: float) -> float:
    """Smooth Gaussian bell curve truncated at 2.5*width (sigma = width / 2)."""
    if width <= 0:
        return max_w if il == round(peak) else 0.0
    d = abs(il - peak)
    if d > 2.5 * width:
        return 0.0
    sigma = max(width * 0.5, 1e-6)
    g = math.exp(-0.5 * (d / sigma) ** 2)
    return float(max_w * (min_frac + (1.0 - min_frac) * g))


@KERNELS.register("cosine")
def cosine_kernel(il: int, max_w: float, peak: float, width: float, min_frac: float) -> float:
    """Raised-cosine smooth taper over [peak - width, peak + width]."""
    if width <= 0:
        return max_w if il == round(peak) else 0.0
    d = abs(il - peak)
    if d > width:
        return 0.0
    c = 0.5 * (1.0 + math.cos(math.pi * d / width))
    return float(max_w * (min_frac + (1.0 - min_frac) * c))


@KERNELS.register("constant")
def constant_kernel(il: int, max_w: float, peak: float, width: float, min_frac: float) -> float:
    """Boxcar constant strength over [peak - width, peak + width]."""
    return float(max_w) if abs(il - peak) <= max(width, 0.0) else 0.0


def _adapter_scale(value: float) -> float:
    """Legacy adapter requests serialize strengths to four decimal places."""
    return round(value, 4) if abs(value) > 1e-6 else 0.0


def _component_args(params, comp):
    return tuple(float(params[f"{comp}_{field}"]) for field in ("max", "peak", "width", "min"))


def compute_scales_matrix(
    params: Mapping[str, Any],
    comps: Sequence[str],
    n_layer: int,
    *,
    kernel_name: str = "triangular",
    layer_lo: int = 0,
    layer_hi: Optional[int] = None,
    adapter_precision: bool = False,
) -> np.ndarray:
    """Evaluate a trial's parameter dict into a `(n_layer, len(comps))` float32 scales array."""
    kfn = KERNELS.get(kernel_name)
    hi = n_layer if layer_hi is None else min(layer_hi, n_layer)
    scales = np.zeros((n_layer, len(comps)), dtype=np.float32)
    for ci, comp in enumerate(comps):
        args = _component_args(params, comp)
        for il in range(max(0, layer_lo), hi):
            value = kfn(il, *args)
            scales[il, ci] = _adapter_scale(value) if adapter_precision else value
    return scales


def build_lora_scales_for_params(
    adapters: Sequence[Mapping[str, Any]],
    params: Mapping[str, Any],
    *,
    kernel_name: str = "triangular",
    layer_lo: int = 0,
    layer_hi: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Convert trial parameters and adapter index entries into llama-server `lora` payload."""
    kfn = KERNELS.get(kernel_name)
    k = int(params["k"])
    lora: List[Dict[str, Any]] = []
    for i, entry in enumerate(adapters):
        if int(entry["cand"]) >= k:
            continue
        il = int(entry["layer"])
        if il < layer_lo or (layer_hi is not None and il >= layer_hi):
            continue
        c = str(entry["comp"])
        s = _adapter_scale(kfn(il, *_component_args(params, c)))
        if s:
            lora.append({"id": int(entry.get("id", i)), "scale": s})
    return lora
