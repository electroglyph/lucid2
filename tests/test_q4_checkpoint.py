# SPDX-License-Identifier: Apache-2.0
"""Opt-in checks of Triton arithmetic on packed weights, without model generation."""

import json
import os
from collections import Counter
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")


@torch.no_grad()
def test_checkpoint_products():
    if not (path := os.getenv("LUCID2_Q4_CHECKPOINT")):
        pytest.skip("set LUCID2_Q4_CHECKPOINT to a fractional Q4 checkpoint")
    if not torch.cuda.is_available():
        pytest.skip("GPU required")
    pytest.importorskip("triton")
    from safetensors import safe_open

    from lucid2.modifiers.shared_subspace_steering import q4_fused, q4_kernel

    root = Path(path)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    gen = torch.Generator(device="cuda").manual_seed(123)
    shapes = Counter()
    errors = []
    for key in sorted(index):
        if not key.endswith(".weight_offset"):
            continue

        def read(suffix):
            name = key.removesuffix("offset") + suffix
            with safe_open(root / index[name], framework="pt") as shard:
                return shard.get_tensor(name).cuda()

        q, s, o = read("packed"), read("scale"), read("offset")
        n, k = q.size(0), q.size(1) * 2
        shapes[n, k] += 1
        eligible = n >= 4096 and n % 64 == 0 and "embed_tokens" not in key
        if eligible:
            x = torch.randn(32, k, generator=gen, device="cuda", dtype=torch.bfloat16)
        refs = []
        for start in range(0, n, 4096):
            rows = slice(start, start + 4096)
            packed = q[rows]
            codes = torch.stack((packed % 16, packed // 16), -1).view(-1, k // 256, 256)
            w = (codes.float() + o[rows, :, None].float()) * s[rows, :, None].float()
            w = w.view(-1, k).bfloat16()
            assert torch.equal(q4_kernel.unpack(packed, s[rows], o[rows]), w), key
            if eligible:
                refs.append(x.float() @ w.float().T)
        if not eligible:
            continue
        ref = torch.cat(refs, dim=1)
        for rows in (1, 15, 32):
            actual = q4_fused.linear(x[:rows], q, s, o)
            error = (actual.float() - ref[:rows]).norm() / ref[:rows].norm()
            errors.append(error.item())
            assert error < 0.004, (key, rows, error)
    assert errors
    print(shapes, len(errors), max(errors))
