"""Byte-balanced multi-GPU layer tensor-split planner for unequal MoE/hybrid GGUFs.

Reads exact per-layer tensor byte totals from GGUF headers (without loading weights)
and finds the contiguous partition minimizing peak per-GPU memory, outputting llama.cpp's
`-ts` argument directly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from lucid2.edit.gguf_io import iter_gguf_files, read_gguf_header


@dataclass
class SplitPlan:
    n_layer: int
    n_gpu: int
    layer_bytes: List[int]
    non_layer_bytes: int
    layers_per_gpu: List[int]
    bytes_per_gpu: List[int]
    cap_gib: float

    @property
    def max_gpu_gib(self) -> float:
        return max(self.bytes_per_gpu) / (1 << 30) if self.bytes_per_gpu else 0.0

    @property
    def fits(self) -> bool:
        return self.max_gpu_gib <= self.cap_gib

    @property
    def ts_arg(self) -> str:
        return ",".join(str(c) for c in self.layers_per_gpu)

    def format_report(self) -> str:
        gib = 1 << 30
        lines = [
            f"{self.n_layer} layers, {sum(self.layer_bytes) / gib:.1f} GiB in layers + "
            f"{self.non_layer_bytes / gib:.2f} GiB non-layer",
            f"layers/device: {self.layers_per_gpu}",
            f"GiB/device:    {[round(b / gib, 2) for b in self.bytes_per_gpu]}",
            f"largest device: {self.max_gpu_gib:.2f} GiB (cap {self.cap_gib:.1f} GiB) -> "
            f"{'FITS' if self.fits else 'DOES NOT FIT'}",
            f"TS={self.ts_arg}",
        ]
        return "\n".join(lines)


def plan_tensor_split(gguf_path: str | Path, n_gpu: int, *, cap_gib: float = 79.2) -> SplitPlan:
    """Compute optimal contiguous layer-to-GPU split from GGUF header sizes."""
    if n_gpu < 1:
        raise ValueError(f"n_gpu must be >= 1, got {n_gpu}")

    layers: Dict[int, int] = {}
    extra = 0
    for fp in iter_gguf_files(gguf_path):
        hdr = read_gguf_header(fp)
        for name, info in hdr.tensors.items():
            nb = info.n_bytes
            m = re.match(r"^blk\.(\d+)\.", name)
            if m:
                il = int(m.group(1))
                layers[il] = layers.get(il, 0) + nb
            else:
                extra += nb

    if not layers:
        raise ValueError(f"No blk.<il>.* tensors found in {gguf_path}")

    n_layer = max(layers) + 1
    sizes = [layers.get(i, 0) for i in range(n_layer)]

    def _pack(limit: float) -> Optional[List[List[int]]]:
        groups: List[List[int]] = []
        cur: List[int] = []
        cur_sum = 0
        for s in sizes:
            if cur and cur_sum + s > limit:
                groups.append(cur)
                cur = []
                cur_sum = 0
            cur.append(s)
            cur_sum += s
        groups.append(cur)
        return groups if len(groups) <= n_gpu else None

    lo = float(max(sizes))
    hi = float(sum(sizes))
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _pack(mid) is not None:
            hi = mid
        else:
            lo = mid

    groups = _pack(hi) or [sizes]
    counts = [len(g) for g in groups] + [0] * (n_gpu - len(groups))
    b_per = [sum(g) for g in groups] + [0] * (n_gpu - len(groups))
    return SplitPlan(
        n_layer=n_layer,
        n_gpu=n_gpu,
        layer_bytes=sizes,
        non_layer_bytes=extra,
        layers_per_gpu=counts,
        bytes_per_gpu=b_per,
        cap_gib=cap_gib,
    )
