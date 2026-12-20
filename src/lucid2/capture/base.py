"""Abstract capture backend and memory-mapped activation store."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from lucid2.registry import Registry


@dataclass
class ActivationMeta:
    """Sidecar metadata describing a raw float32 activation capture file."""

    n_prompts: int
    n_points: int
    n_embd: int
    point_names: List[str]
    backend: str = "llama_cpp"
    model_path: str = ""

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.write_text(json.dumps(self.__dict__, indent=2) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "ActivationMeta":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


class ActivationStore:
    """Memory-mapped float32 activation store with shape (n_prompts, n_points, n_embd)."""

    def __init__(self, acts_path: str | Path, prompts_path: str | Path, n_embd: Optional[int] = None) -> None:
        self.acts_path = Path(acts_path)
        self.prompts_path = Path(prompts_path)
        self.meta_rows: List[Dict[str, Any]] = [
            json.loads(line)
            for line in self.prompts_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.n_prompts = len(self.meta_rows)

        sidecar = self.acts_path.with_suffix(self.acts_path.suffix + ".meta.json")
        self.sidecar: Optional[ActivationMeta] = ActivationMeta.load(sidecar) if sidecar.exists() else None

        if n_embd is None:
            if self.sidecar is not None:
                n_embd = self.sidecar.n_embd
            else:
                raise ValueError(
                    "n_embd is required when no activation .meta.json sidecar exists alongside "
                    f"{self.acts_path}"
                )
        self.n_embd = int(n_embd)

        raw = np.memmap(self.acts_path, dtype=np.float32, mode="r")
        denom = self.n_prompts * self.n_embd
        if denom == 0 or raw.size % denom != 0:
            raise ValueError(
                f"Activation file size ({raw.size} floats) is not divisible by "
                f"n_prompts ({self.n_prompts}) * n_embd ({self.n_embd})"
            )
        self.n_points = raw.size // denom
        self.array: np.ndarray = raw.reshape(self.n_prompts, self.n_points, self.n_embd)

        if self.sidecar is not None and len(self.sidecar.point_names) == self.n_points:
            self.point_names = list(self.sidecar.point_names)
        else:
            self.point_names = default_point_names(self.n_points)

    def labels_mask(self, positive_label: str = "bad") -> np.ndarray:
        return np.array([m.get("label") == positive_label for m in self.meta_rows], dtype=bool)

    def field_values(self, key: str, default: str = "") -> np.ndarray:
        return np.array([m.get(key, default) for m in self.meta_rows], dtype=object)


def default_point_names(n_points: int) -> List[str]:
    """Standard capture point naming: 2*il = attn_in-il, 2*il+1 = ffn_in-il, final = unused."""
    names = [f"{k}-{il}" for il in range(n_points // 2) for k in ("attn_in", "ffn_in")]
    if len(names) < n_points:
        names.append("unused")
    return names[:n_points]


class CaptureBackend(ABC):
    """Abstract interface for residual-stream activation capture backends."""

    @abstractmethod
    def capture(
        self,
        model_path: str | Path,
        prompts_jsonl: str | Path,
        out_acts_path: str | Path,
        **kwargs: Any,
    ) -> ActivationMeta:
        """Run forward passes on prompts_jsonl and write float32 activations to out_acts_path."""


CAPTURE_BACKENDS: Registry[type[CaptureBackend]] = Registry("capture_backend")
