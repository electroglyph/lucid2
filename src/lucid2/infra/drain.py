"""Streaming shard uploader & truncator for 1T-class model conversion on bounded disks.

Watches an output directory while `convert_hf_to_gguf.py --remote` writes split GGUF shards,
uploads each finished shard to a Hugging Face repo, and truncates it in-place (preserving
open file descriptors while freeing disk blocks).
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Dict, Set


def drain_shards(
    out_dir: str | Path,
    repo_id: str,
    path_prefix: str,
    *,
    header_threshold_bytes: int = 1 << 30,
    poll_interval_sec: float = 30.0,
    max_retries: int = 6,
) -> int:
    """Upload & truncate completed `.gguf` shards until `.done` marker appears and all finish."""
    d = Path(out_dir)
    seen: Set[str] = set()
    sizes: Dict[str, int] = {}

    while True:
        done = (d / ".done").exists()
        files = sorted(f.name for f in d.glob("*.gguf"))
        if done and all(f in seen for f in files):
            break

        started = [f for f in files if (d / f).stat().st_size > header_threshold_bytes]
        for f in files:
            p = d / f
            sz = p.stat().st_size
            stable = sizes.get(f) == sz and sz > header_threshold_bytes
            sizes[f] = sz
            later = any(g > f for g in started)
            if f in seen or not stable or not (later or done):
                continue

            for attempt in range(max_retries):
                r = subprocess.run([
                    "hf", "upload", repo_id, str(p), f"{path_prefix}/{f}",
                    "--commit-message", f"stream shard {f}",
                ])
                if r.returncode == 0:
                    break
                time.sleep(30)
            else:
                raise RuntimeError(f"Failed to upload {f} to {repo_id} after {max_retries} attempts")

            seen.add(f)
            os.truncate(p, 0)

        time.sleep(poll_interval_sec)

    return len(seen)
