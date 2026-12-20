# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from threading import RLock

_load_lock = RLock()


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
        raise RuntimeError("PLE n-gram weight shards do not match the expected table.")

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
                # Pass weight bytes directly to the file, one shard at a time.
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


def split_table(path):
    """Detect sharded embedding storage from the index before allocating weights."""
    import json

    index = Path(path) / "model.safetensors.index.json"
    if not index.exists():
        return False
    weights = json.loads(index.read_text())["weight_map"]
    return any(k.endswith("ngram_embedding.shard_0.weight") for k in weights)


def load_sharded(loader, path, options):
    """Stream the host table and stage ROCm transfers outside private mmap pages."""
    from contextlib import ExitStack

    import torch
    import transformers.core_model_loading as core
    import transformers.modeling_utils as modeling

    from .scoped import override

    with _load_lock, ExitStack() as stack:
        original = core.Concatenate.convert
        device = core.get_device
        materialize = core._materialize_copy

        def placement(mapping, name, *args, **kwargs):
            if name.endswith("ngram_embedding.weight"):
                return "cpu"
            return device(mapping, name, *args, **kwargs)

        def convert(op, input_dict, source_patterns, target_patterns, **kwargs):
            if (
                getattr(op, "num_shards_attribute", None) != "split_ngram_parts"
                or op.dim != 0
            ):
                return original(
                    op, input_dict, source_patterns, target_patterns, **kwargs
                )
            if len(source_patterns) != 1 or not input_dict.get(source_patterns[0]):
                raise ValueError("Expected nonempty embedding shards")
            parts = input_dict.pop(source_patterns[0])
            shape = (sum(t.size(0) for t in parts), *parts[0].shape[1:])
            expected = torch.empty(shape, dtype=parts[0].dtype, device="meta")
            directory = (
                Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
                / "lucid2"
            )
            directory.mkdir(parents=True, exist_ok=True)
            table = ngram_disk_table(directory, parts, expected, None, stack)
            return {op.get_target_pattern(target_patterns): table}

        def copy(tensor, device=None, dtype=None):
            if torch.version.hip and str(device).startswith("cuda"):
                return tensor[...].clone().to(device=device, dtype=dtype)
            return materialize(tensor, device, dtype)

        # Limit overrides to this load. The private mapping stays live after unlink.
        enabled = core.is_env_variable_true

        def sync(name):
            return name == "HF_DEACTIVATE_ASYNC_LOAD" or enabled(name)

        stack.enter_context(override(core, "is_env_variable_true", sync))
        stack.enter_context(
            override(modeling, "caching_allocator_warmup", lambda *a, **kw: None)
        )
        stack.enter_context(override(core, "get_device", placement))
        stack.enter_context(override(core, "_materialize_copy", copy))
        stack.enter_context(override(core.Concatenate, "convert", convert))
        return loader.from_pretrained(path, **options)
