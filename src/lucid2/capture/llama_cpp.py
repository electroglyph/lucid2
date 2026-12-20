"""llama.cpp capture backend driving `llama-ablate-capture`.

Bundles the enhanced C++ source (`ablate-capture.cpp` + `CMakeLists.txt`) which supports
both all built-in architecture hook names (hc_attn_pre, hc_ffn_pre, attn_residual, ffn_inp,
l_out) AND runtime `--capture-even-prefix` / `--capture-odd-prefix` overrides so new
architectures rarely require editing C++.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any, List, Optional

from lucid2.capture.base import CAPTURE_BACKENDS, ActivationMeta, CaptureBackend, default_point_names


CPP_DIR = Path(__file__).parent / "cpp"


def export_cpp_sources(dest_dir: str | Path) -> Path:
    """Copy the bundled `ablate-capture` C++ tool sources into a llama.cpp examples directory."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    for src in CPP_DIR.iterdir():
        if src.is_file():
            shutil.copy2(src, dest / src.name)
    return dest


@CAPTURE_BACKENDS.register("llama_cpp")
class LlamaCppCaptureBackend(CaptureBackend):
    """Runs `llama-ablate-capture` on a local GGUF model."""

    def __init__(
        self,
        binary: str | Path = "llama-ablate-capture",
        *,
        n_gpu_layers: int = 999,
        ctx_size: int = 4096,
        split_mode: str = "layer",
        tensor_split: Optional[str] = None,
        extra_args: Optional[List[str]] = None,
    ) -> None:
        self.binary = str(binary)
        self.n_gpu_layers = n_gpu_layers
        self.ctx_size = ctx_size
        self.split_mode = split_mode
        self.tensor_split = tensor_split
        self.extra_args = list(extra_args or [])

    def build_command(
        self,
        model_path: str | Path,
        prompts_jsonl: str | Path,
        out_acts_path: str | Path,
        *,
        even_prefix: Optional[str] = None,
        odd_prefix: Optional[str] = None,
    ) -> List[str]:
        cmd = [
            self.binary,
            "-m", str(model_path),
            "-ngl", str(self.n_gpu_layers),
            "-c", str(self.ctx_size),
            "-sm", self.split_mode,
            "--capture-in", str(prompts_jsonl),
            "--capture-out", str(out_acts_path),
        ]
        if self.tensor_split:
            cmd.extend(["-ts", self.tensor_split])
        if even_prefix:
            cmd.extend(["--capture-even-prefix", even_prefix])
        if odd_prefix:
            cmd.extend(["--capture-odd-prefix", odd_prefix])
        cmd.extend(self.extra_args)
        return cmd

    def capture(
        self,
        model_path: str | Path,
        prompts_jsonl: str | Path,
        out_acts_path: str | Path,
        **kwargs: Any,
    ) -> ActivationMeta:
        from lucid2.data.prompts import read_jsonl
        from lucid2.presets.models import inspect_gguf

        out_path = Path(out_acts_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = self.build_command(
            model_path,
            prompts_jsonl,
            out_path,
            even_prefix=kwargs.get("even_prefix"),
            odd_prefix=kwargs.get("odd_prefix"),
        )
        subprocess.run(cmd, check=True)

        info = inspect_gguf(model_path)
        n_prompts = len(read_jsonl(prompts_jsonl))
        n_points = 2 * info.n_layer + 1
        meta = ActivationMeta(
            n_prompts=n_prompts,
            n_points=n_points,
            n_embd=info.n_embd,
            point_names=default_point_names(n_points),
            backend="llama_cpp",
            model_path=str(model_path),
        )
        meta.save(out_path.with_suffix(out_path.suffix + ".meta.json"))
        return meta
