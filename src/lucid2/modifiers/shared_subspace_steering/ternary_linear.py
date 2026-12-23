# SPDX-License-Identifier: Apache-2.0
"""Rotated linear and embedding weights with bounded decode workspace."""

import os
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from . import ternary_codec as codec
from .packed_linear import FrozenLinearFunction


@lru_cache(None)
def _accelerator():
    try:
        from torch.utils._triton import has_triton

        if not has_triton():
            return None
        from . import ternary_kernel
    except ImportError:
        return None
    return ternary_kernel


def validate(parts, shape, bits):
    n, k = shape
    expected = {
        "d": ((k,), torch.float16),
        "s": ((n, k // 64), torch.float16),
        "q": ((n, k * bits // 8), torch.int8 if bits == 8 else torch.uint8),
    }
    if not bits:
        expected.update(
            {
                "q": (((n * k + 4) // 5,), torch.uint8),
                "g": ((n, k // 64), torch.uint8),
                "s": ((n, k // 128), torch.uint8),
                "r": ((n, 1), torch.float16),
            }
        )
    if k % 512 or not n or not k or parts.keys() != expected.keys():
        raise ValueError("Invalid rotated weight layout")
    for key, (size, dtype) in expected.items():
        value = parts[key]
        if value.shape != size or value.dtype != dtype or not value.is_contiguous():
            raise ValueError(f"Invalid rotated weight component {key}")
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError("Nonfinite rotated weight metadata")
    if not bits and (
        parts["q"].max() > 242 or (parts["r"] <= 0).any() or (parts["d"] == 0).any()
    ):
        raise ValueError("Invalid ternary codes, row scales or rotation")


class RotatedEmbedding(nn.Module):
    def __init__(self, original, parts, device):
        super().__init__()
        validate(parts, original.weight.shape, 3)
        self.embed_norm = getattr(original, "embed_norm", nn.Identity())
        for name, value in parts.items():
            self.register_buffer(name, value.to(device))

    def forward(self, ids):
        rows = ids.reshape(-1)
        x = codec.decode_table(self.q[rows], self.s[rows], self.d, 3)
        return self.embed_norm(x.view(*ids.shape, -1))


class RotatedLinear(nn.Linear):
    """Only q, g and s are edited. The row and rotation factors stay frozen."""

    s3_decoded_dtype = torch.bfloat16

    def __init__(self, original, parts, device):
        nn.Module.__init__(self)
        self.in_features = original.in_features
        self.out_features = original.out_features
        self.bias = original.bias
        self.backend = (
            _accelerator()
            if torch.device(device).type == "cuda"
            and os.environ.get("LUCID2_TRITON_DECODE", "1") == "1"
            else None
        )
        self.bits = 0 if "g" in parts else (8 if parts["q"].dtype == torch.int8 else 4)
        validate(parts, original.weight.shape, self.bits)
        self.register_buffer("d", parts["d"].to(device))
        if self.bits:
            for name in ("q", "s"):
                self.register_buffer(name, parts[name].to(device))
        else:
            self.register_buffer("r", parts["r"].to(device))
            self.sizes = tuple(parts[k].numel() for k in ("q", "g", "s"))
            self.register_buffer("s3_storage", self.pack(parts, device))

    @staticmethod
    def pack(parts, device):
        return torch.cat([parts[k].flatten() for k in ("q", "g", "s")]).to(device)

    def parts(self, storage):
        q, g, s = storage.split(self.sizes)
        return q, g.view(self.out_features, -1), s.view(self.out_features, -1)

    def decode_ternary(self, q, g, s, r, d, offset=0):
        if self.backend and d.is_cuda:
            return self.backend.decode(q, g, s, r, d, offset, 0)
        return codec.decode(q, g, s, r, d, offset)

    def blocks(self, storage):
        fast = self.backend.decode if self.backend and self.d.is_cuda else None
        if not self.bits:
            q, g, s = self.parts(storage)
        # Bound both prefill and backward workspace independently of vocabulary.
        step = max(1, (32 << 20 if fast else 2 << 20) // self.in_features)
        for start in range(0, self.out_features, step):
            rows = slice(start, start + step)
            if self.bits:
                if fast:
                    w = fast(
                        self.q[rows], None, self.s[rows], None, self.d, 0, self.bits
                    )
                else:
                    w = codec.decode_table(
                        self.q[rows], self.s[rows], self.d, self.bits
                    )
            else:
                args = (
                    q,
                    g[rows],
                    s[rows],
                    self.r[rows],
                    self.d,
                    start * self.in_features,
                )
                w = self.decode_ternary(*args)
            yield rows, w

    def decode_storage(self, storage):
        blocks = [w for _, w in self.blocks(storage)]
        return blocks[0] if len(blocks) == 1 else torch.cat(blocks)

    @property
    def weight(self):
        return self.decode_storage(getattr(self, "s3_storage", None))

    def multiply(self, x, transpose=False):
        if (
            self.backend
            and x.is_cuda
            and not transpose
            and self.bias is None
            and x.dtype == torch.bfloat16
            and x.shape[-1] == self.in_features
            and 0 < x.numel() <= 2 * self.in_features
        ):
            if self.bits:
                return self.backend.matvec(
                    x, self.q, None, self.s, None, self.d, self.bits
                )
            q, g, s = self.parts(self.s3_storage)
            return self.backend.matvec(x, q, g, s, self.r, self.d, 0)
        result, chunks = None, []
        for rows, w in self.blocks(getattr(self, "s3_storage", None)):
            if transpose:
                if w.size(0) == self.out_features:
                    return x @ w
                # A vocabulary projection can span hundreds of tiles. Round
                # the input gradient only once, after summing every tile.
                part = x[..., rows].float() @ w.float()
                result = part if result is None else result.add_(part)
            else:
                chunks.append(
                    F.linear(x, w, None if self.bias is None else self.bias[rows])
                )
        if transpose:
            return result.to(x.dtype)
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, -1)

    def forward(self, x):
        if torch.is_grad_enabled() and x.requires_grad:
            return FrozenLinearFunction.apply(x, self)
        return self.multiply(x)
