# SPDX-License-Identifier: Apache-2.0
"""Rotated linear and embedding weights with bounded decode workspace."""

import math
import os
from functools import lru_cache
from weakref import WeakKeyDictionary

import torch
from torch import nn
from torch.nn import functional as F

from lucid2.infra.ternary import projection_layout

from . import ternary_codec as codec
from .packed_linear import FrozenLinearFunction
from .projection import tensor_stamp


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


def _backend(device):
    if (
        torch.device(device).type == "cuda"
        and os.environ.get("LUCID2_TRITON_DECODE", "1") == "1"
    ):
        return _accelerator()
    return None


def _table_bits(parts, width):
    q = parts.get("q")
    if q is not None and q.ndim == 2 and width:
        for bits in (3, 4, 8):
            if q.size(1) * 8 == width * bits:
                return bits
    raise ValueError("Invalid rotated table width")


def validate(parts, shape, bits):
    n, k = shape
    expected = {
        "d": ((k,), torch.float16),
        "s": ((n, k // 64), torch.float16),
        "q": ((n, k * bits // 8), torch.int8 if bits == 8 else torch.uint8),
    }
    if not bits:
        types = {"U8": torch.uint8, "F16": torch.float16}
        expected = {
            key: (size, types[dtype])
            for key, (size, dtype) in projection_layout(n, k).items()
        }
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
        self.bits = _table_bits(parts, original.weight.size(1))
        validate(parts, original.weight.shape, self.bits)
        self.backend = _backend(device)
        self.embed_norm = getattr(original, "embed_norm", nn.Identity())
        for name, value in parts.items():
            self.register_buffer(name, value.to(device))

    def forward(self, ids):
        rows = ids.reshape(-1)
        if not rows.numel():
            empty = self.d.new_empty((*ids.shape, len(self.d)), dtype=torch.bfloat16)
            return self.embed_norm(empty)
        q, s = self.q[rows], self.s[rows]
        if self.backend and q.is_cuda:
            x = self.backend.decode(q, None, s, None, self.d, 0, self.bits)
        else:
            x = codec.decode_table(q, s, self.d, self.bits)
        return self.embed_norm(x.view(*ids.shape, -1))


class DecodedCache:
    """Share a bounded, lazy cache of decoded tiles across one model."""

    def __init__(self, device, limit, reserve):
        self.device = device
        self.limit = limit
        self.reserve = reserve
        self.entries = WeakKeyDictionary()

    def blocks(self, layer, storage):
        sources = (layer.q, layer.s) if layer.bits else (storage, layer.r)
        sources = (*sources, layer.d)
        if layer.d.device != self.device or any(t.is_inference() for t in sources):
            self.entries.pop(layer, None)
            return layer.blocks(storage)

        stamp = (layer.backend, *(tensor_stamp(t) for t in sources))
        previous = self.entries.get(layer)
        if previous is not None:
            if previous[0] == stamp:
                return previous[1]
            del self.entries[layer], previous

        size = 2 * layer.out_features * layer.in_features
        if size + sum(entry[2] for entry in self.entries.values()) > self.limit:
            return layer.blocks(storage)
        if self.device.type == "cuda" and (
            torch.cuda.mem_get_info(self.device)[0] < self.reserve + size
        ):
            return layer.blocks(storage)
        try:
            tiles = tuple(layer.blocks(storage))
        except torch.OutOfMemoryError:
            self.entries.clear()
        else:
            self.entries[layer] = (stamp, tiles, size)
            return tiles
        # Retry on the bounded streaming path after releasing the exception.
        return layer.blocks(storage)


def enable_cache(model, device):
    if device.type != "cuda":
        return
    value = os.getenv("LUCID2_ROTATED_CACHE_GIB")
    free = torch.cuda.mem_get_info(device)[0]
    limit = free // 2
    if value is not None:
        gib = float(value)
        if not math.isfinite(gib) or gib < 0:
            raise ValueError("LUCID2_ROTATED_CACHE_GIB must be nonnegative and finite")
        limit = int(min(free, gib * (1 << 30)))
    if limit:
        cache = DecodedCache(device, limit, free // 4)
        for layer in model.modules():
            if isinstance(layer, RotatedLinear):
                layer.cache = cache
        model._rotated_cache = cache.entries


def _tile_rows(width, accelerated):
    """Keep complete CUDA GEMM tiles aligned for any input batch shape."""
    rows = max(1, (32 << 20 if accelerated else 2 << 20) // width)
    if accelerated and not torch.version.hip and rows >= 128:
        return rows - rows % 128
    return rows


def _fp32_product(x, matrix):
    """Keep BF16 tensor-core inputs and avoid BF16 rounding of partial sums."""
    with torch.autocast("cuda", enabled=False):
        if hasattr(torch.ops.aten.mm, "dtype"):
            flat = x.reshape(-1, matrix.size(0))
            out = torch.mm(flat, matrix, out_dtype=torch.float32)
            return out.view(*x.shape[:-1], matrix.size(1))
        # Older PyTorch lacks mm(out_dtype=...).
        return x.float() @ matrix.float()


class RotatedLinear(nn.Linear):
    """Only q, g and s are edited. The row and rotation factors stay frozen."""

    s3_decoded_dtype = torch.bfloat16
    cache = None

    def _apply(self, fn, recurse=True):
        if self.cache is not None:
            self.cache.entries.pop(self, None)
        return super()._apply(fn, recurse=recurse)

    def __init__(self, original, parts, device):
        nn.Module.__init__(self)
        self.in_features = original.in_features
        self.out_features = original.out_features
        self.bias = original.bias
        self.backend = _backend(device)
        self.bits = 0 if "g" in parts else _table_bits(parts, self.in_features)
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
        step = _tile_rows(self.in_features, bool(fast))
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
        storage = getattr(self, "s3_storage", None)
        blocks = (
            self.blocks(storage)
            if self.cache is None
            else self.cache.blocks(self, storage)
        )
        for rows, w in blocks:
            if x.is_cuda and x.dtype == w.dtype == torch.bfloat16:
                if transpose:
                    part = _fp32_product(x[..., rows], w)
                    result = part if result is None else result.add_(part)
                else:
                    part = _fp32_product(x, w.T)
                    if (
                        self.backend
                        and not torch.version.hip
                        and w.size(0) != self.out_features
                        and not part.requires_grad
                        and (self.bias is None or not self.bias.requires_grad)
                    ):
                        if result is None:
                            result = x.new_empty((*x.shape[:-1], self.out_features))
                        bias = None if self.bias is None else self.bias[rows]
                        self.backend.store_product(part, bias, result, rows.start)
                        continue
                    if self.bias is not None:
                        part.add_(self.bias[rows])
                    chunks.append(part.to(x.dtype))
            elif transpose:
                if w.size(0) == self.out_features:
                    return x @ w
                # A vocabulary projection can span hundreds of tiles. Round
                # the input gradient only once, after summing every tile.
                with torch.autocast(x.device.type, enabled=False):
                    part = x[..., rows].float() @ w.float()
                result = part if result is None else result.add_(part)
            else:
                chunks.append(
                    F.linear(x, w, None if self.bias is None else self.bias[rows])
                )
        if transpose or result is not None:
            return result.to(x.dtype)
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, -1)

    def forward(self, x):
        if torch.is_grad_enabled() and x.requires_grad:
            return FrozenLinearFunction.apply(x, self)
        return self.multiply(x)
