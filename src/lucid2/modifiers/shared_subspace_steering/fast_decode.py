# SPDX-License-Identifier: Apache-2.0
"""Triton dispatch scoped to generation on the calling thread."""

import os
import sys
from contextlib import ExitStack, contextmanager
from inspect import unwrap
from threading import RLock

from .scoped import override

_lock = RLock()


def backends(model):
    import torch

    from .properties import fused_delta_writer

    if (
        os.environ.get("LUCID2_TRITON_DECODE", "1") != "1"
        or not torch.cuda.is_available()
        or not callable(getattr(model, "modules", None))
    ):
        return ()

    try:
        from torch.utils._triton import has_triton

        if not has_triton():
            return ()
        from .conv_step import step
        from .delta_kernel import decode
        from .gated_delta import decode as fused
        from .gated_delta import prefill
    except (ImportError, OSError):
        return ()

    def cached(*args):
        result = fused(*args)
        return decode(*args) if result is None else result

    targets = {}
    for layer in model.modules():
        if not fused_delta_writer(layer):
            continue
        module = sys.modules.get(unwrap(layer.forward).__module__)
        if module is None:
            continue
        key = "torch_recurrent_gated_delta_rule"
        if (
            layer.head_k_dim in (32, 64, 128)
            and layer.head_v_dim % 16 == 0
            and callable(getattr(module, key, None))
        ):
            targets[module, key] = dispatch(getattr(module, key), cached)
        key = "torch_chunk_gated_delta_rule"
        if callable(getattr(module, key, None)):
            targets[module, key] = fallback(getattr(module, key), prefill)
        key = "causal_conv1d_update"
        if callable(getattr(module, key, None)):
            targets[module, key] = fallback(getattr(module, key), step)
    return tuple(targets.items())


def fallback(original, kernel):
    def run(*args, **kwargs):
        result = kernel(*args, **kwargs)
        return original(*args, **kwargs) if result is None else result

    return run


def dispatch(original, decode):

    def run(
        query,
        key,
        value,
        g,
        beta,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=False,
        **kwargs,
    ):
        if (
            use_qk_l2norm_in_kernel
            and output_final_state
            and all(v is None or k == "output_router_logits" for k, v in kwargs.items())
        ):
            result = decode(query, key, value, g, beta, initial_state)
            if result is not None:
                return result
        return original(
            query,
            key,
            value,
            g,
            beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            **kwargs,
        )

    return run


@contextmanager
def accelerated(backends):

    if not backends:
        yield
        return
    with _lock, ExitStack() as stack:
        for (target, key), replacement in backends:
            stack.enter_context(override(target, key, replacement))
        yield
