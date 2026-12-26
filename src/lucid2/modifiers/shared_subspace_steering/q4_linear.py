# SPDX-License-Identifier: Apache-2.0
"""Frozen fractional Q4 projections with bounded BF16 workspace."""

import os

import torch
from torch import nn
from torch.nn import functional as F

from .packed_linear import FrozenLinearFunction


def fused_available(device):
    if (
        torch.device(device).type != "cuda"
        or os.getenv("LUCID2_Q4_FUSED") == "0"
        or (
            not torch.cuda.is_bf16_supported()
            if torch.version.hip
            else torch.cuda.get_device_capability(device)[0] < 8
        )
    ):
        return False
    try:
        from . import q4_fused  # noqa: F401 - probe optional Triton imports
    except (ImportError, OSError):
        return False
    return True


def decode(codes, scale, offset):
    if codes.is_cuda:
        try:
            from .q4_kernel import unpack
        except (ImportError, OSError):
            pass
        else:
            return unpack(codes, scale, offset)
    q = torch.stack((codes & 15, codes >> 4), -1).reshape(*scale.shape, 256)
    return (
        ((q.float() + offset.float().unsqueeze(-1)) * scale.float().unsqueeze(-1))
        .flatten(1)
        .bfloat16()
    )


def validate_grid(scale, offset):
    if not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Expected finite, positive fractional Q4 scales")
    if not torch.isfinite(offset).all():
        raise ValueError("Expected finite fractional Q4 offsets")


class FractionalLinear(nn.Linear):
    def __init__(self, original, parts, device):
        nn.Module.__init__(self)
        self.in_features = original.in_features
        self.out_features = original.out_features
        self.bias = original.bias
        n, k = self.out_features, self.in_features
        codes, scale, offset = parts
        if (
            k % 256
            or codes.shape != (n, k // 2)
            or codes.dtype != torch.uint8
            or scale.shape != (n, k // 256)
            or offset.shape != scale.shape
            or scale.dtype != torch.float16
            or offset.dtype != torch.float16
        ):
            raise ValueError("Unsupported fractional Q4 linear layout")
        validate_grid(scale, offset)
        self.fused_q4 = fused_available(device)
        self.sizes = tuple(t.nbytes for t in parts)
        self.register_buffer("s3_storage", self.pack(parts, device))

    @staticmethod
    def pack(parts, device):
        return torch.cat(
            [t.resolve_neg().contiguous().view(torch.uint8).flatten() for t in parts]
        ).to(device)

    def parts(self, storage=None):
        codes, s, o = (self.s3_storage if storage is None else storage).split(
            self.sizes
        )
        n = self.out_features
        return (
            codes.view(n, -1),
            s.view(torch.float16).view(n, -1),
            o.view(torch.float16).view(n, -1),
        )

    def decode_storage(self, storage):
        return decode(*self.parts(storage))

    @property
    def weight(self):
        return self.decode_storage(self.s3_storage)

    def multiply(self, x, transpose=False):
        if (
            self.fused_q4 and not transpose and self.bias is None
            and x.is_cuda and x.device == self.s3_storage.device
            and x.dtype == torch.bfloat16 and x.is_contiguous() and not x.is_neg()
            and x.ndim and x.size(-1) == self.in_features
            and 0 < x.numel() <= 32 * self.in_features
            and self.out_features >= 4096 and self.out_features % 64 == 0
            and self.sizes[0] < 2**31 and self.out_features * 32 < 2**31
        ):
            from .q4_fused import linear

            return linear(x, *self.parts())
        # Bound the temporary for large vocabulary projections.
        step = max(1, (128 << 20) // (2 * self.in_features))
        parts = self.parts()
        result = None
        chunks = []
        for start in range(0, self.out_features, step):
            rows = slice(start, start + step)
            w = decode(*(t[rows] for t in parts))
            if transpose:
                part = x[..., rows] @ w
                result = part if result is None else result + part
            else:
                chunks.append(
                    F.linear(x, w, None if self.bias is None else self.bias[rows])
                )
        if transpose:
            return result
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, -1)

    def forward(self, input):
        if torch.is_grad_enabled() and input.requires_grad:
            return FrozenLinearFunction.apply(input, self)
        return self.multiply(input)


class FrozenGroupLinear(nn.Linear):
    """Keep auxiliary group-32 affine INT4 or symmetric INT8 projections packed."""

    def __init__(self, original, codes, scale, minimum, device):
        nn.Module.__init__(self)
        self.in_features = original.in_features
        self.out_features = original.out_features
        self.bias = original.bias
        n, k = self.out_features, self.in_features
        affine = minimum is not None
        if (
            k % 32
            or scale.shape != (n, k // 32)
            or not scale.is_floating_point()
            or codes.shape != (n, k // 2 if affine else k)
            or codes.dtype != (torch.uint8 if affine else torch.int8)
            or (
                affine
                and (minimum.shape != scale.shape or not minimum.is_floating_point())
            )
        ):
            raise ValueError("Invalid auxiliary quantization layout")
        self.register_buffer("codes", codes.to(device))
        self.register_buffer("scale", scale.to(device))
        self.register_buffer("minimum", minimum.to(device) if affine else None)

    @property
    def weight(self):
        q = self.codes
        if self.minimum is not None:
            q = torch.stack((q & 15, q >> 4), -1)
        w = q.reshape(*self.scale.shape, 32).float() * self.scale.float().unsqueeze(-1)
        if self.minimum is not None:
            w.add_(self.minimum.float().unsqueeze(-1))
        return w.flatten(1).bfloat16()
