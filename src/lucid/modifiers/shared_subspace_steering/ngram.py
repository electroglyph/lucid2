# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path


def ngram_disk_table(
    directory: Path, tensors: list, expected, cache_key: str | None, cleanup
):
    import torch

    if (
        not tensors
        or any(
            t.device.type != "cpu"
            or t.dtype != expected.dtype
            or t.shape[1:] != expected.shape[1:]
            for t in tensors
        )
        or sum(t.shape[0] for t in tensors) != expected.shape[0]
    ):
        raise RuntimeError(
            "PLE n-gram checkpoint shards do not match the expected table."
        )

    destination = directory / f"ngram-{cache_key}.bin" if cache_key else None
    if (
        destination is None
        or not destination.is_file()
        or destination.stat().st_size != expected.nbytes
    ):
        available = shutil.disk_usage(directory).free
        if available < expected.nbytes:
            raise RuntimeError(
                f"The model needs {expected.nbytes / 1024**3:.1f} GiB of free disk for the n-gram table "
                f"in {directory}. Only {available / 1024**3:.1f} GiB is available."
            )
        with tempfile.NamedTemporaryFile(
            prefix="ngram-", suffix=".partial", dir=directory, delete=False
        ) as handle:
            temporary = Path(handle.name)
            cleanup.callback(temporary.unlink, missing_ok=True)
            for tensor in tensors:
                # Pass checkpoint bytes directly to the file, one shard at a time.
                handle.write(
                    memoryview(tensor.detach().contiguous().view(torch.uint8).numpy())
                )
            handle.flush()
            os.fsync(handle.fileno())
        if temporary.stat().st_size != expected.nbytes:
            raise RuntimeError(
                "The file-backed PLE n-gram table was written incompletely."
            )
        if destination is None:
            destination = temporary
        else:
            temporary.replace(destination)
    return torch.from_file(
        str(destination), shared=False, size=expected.numel(), dtype=expected.dtype
    ).view(expected.shape)
