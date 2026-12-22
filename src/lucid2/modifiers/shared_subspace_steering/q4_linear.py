# SPDX-License-Identifier: Apache-2.0
"""Frozen fractional Q4 projections with bounded BF16 workspace."""

import torch
from torch import nn
from torch.nn import functional as F


def decode(codes, scale, offset):
    if codes.is_cuda and not torch.version.hip:
        try:
            from .q4_kernel import unpack
        except ImportError:
            pass
        else:
            return unpack(codes, scale, offset)
    q = torch.stack((codes & 15, codes >> 4), -1).reshape(*scale.shape, 256)
    return (
        ((q.float() + offset.float().unsqueeze(-1)) * scale.float().unsqueeze(-1))
        .flatten(1)
        .bfloat16()
    )


class _Linear(torch.autograd.Function):
    """Recompute frozen weights during redirection instead of retaining all layers."""

    @staticmethod
    def forward(ctx, x, module):
        ctx.module = module
        return module.multiply(x)

    @staticmethod
    def backward(ctx, grad):
        return ctx.module.multiply(grad, transpose=True), None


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
        self.sizes = tuple(t.nbytes for t in parts)
        self.register_buffer("s3_storage", self.pack(parts, device))

    @staticmethod
    def pack(parts, device):
        return torch.cat(
            [t.contiguous().view(torch.uint8).flatten() for t in parts]
        ).to(device)

    def parts(self, storage=None):
        codes, s, o = (self.s3_storage if storage is None else storage).split(self.sizes)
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

    def forward(self, x):
        if torch.is_grad_enabled() and x.requires_grad:
            return _Linear.apply(x, self)
        return self.multiply(x)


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
