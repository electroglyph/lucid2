# SPDX-License-Identifier: Apache-2.0
"""Opt-in Triton dispatch scoped to generation on the calling thread."""

import os
from contextlib import ExitStack, contextmanager
from inspect import unwrap
from threading import RLock

from .scoped import override

_lock = RLock()


def backends(model):
    import torch

    from .properties import fused_delta_writer

    if os.environ.get("LUCID2_TRITON_DECODE") != "1" or not torch.cuda.is_available():
        return ()
    import sys

    modules = {}
    for layer in model.modules():
        if fused_delta_writer(layer) and layer.head_k_dim == layer.head_v_dim == 128:
            module = unwrap(layer.forward).__module__
            if callable(
                getattr(sys.modules[module], "torch_recurrent_gated_delta_rule", None)
            ):
                from .delta_kernel import decode

                modules[module] = decode
    return tuple(modules.items())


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
            and all(v is None for v in kwargs.values())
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
    import sys

    if not backends:
        yield
        return
    with _lock, ExitStack() as stack:
        for name, decode in backends:
            module = sys.modules[name]
            key = "torch_recurrent_gated_delta_rule"
            original = getattr(module, key, None)
            if callable(original):
                stack.enter_context(override(module, key, dispatch(original, decode)))
        yield
