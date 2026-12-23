# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph

import torch


class FrozenLinearFunction(torch.autograd.Function):
    """Recompute frozen weights during redirection instead of retaining all layers."""

    @staticmethod
    def forward(ctx, x, module):
        ctx.module = module
        return module.multiply(x)

    @staticmethod
    def backward(ctx, grad):
        return ctx.module.multiply(grad, transpose=True), None
