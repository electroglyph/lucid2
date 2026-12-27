# SPDX-License-Identifier: Apache-2.0
"""Triton dispatch scoped to generation on the calling thread."""

import os
import sys
from contextlib import ExitStack, contextmanager
from functools import partial
from inspect import Parameter, signature, unwrap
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
        from . import (
            capped_gate,
            gated_norm,
            group_norm,
            grouped_experts,
            head_clip,
            row_norm,
            stream_mix,
        )
        from .conv_step import (
            float_prefill,
            float_step,
            matches_prefill,
            matches_update,
            step,
        )
        from .delta_kernel import decode
        from .gated_delta import decode as fused
        from .gated_delta import prefill
        from .sparse_mask import mask
        from .sparse_selection import select
    except (ImportError, OSError):
        return ()

    flash = None

    def cached(*args):
        if flash:
            result = flash_step(flash[2], *args)
            if result is not None:
                return result
        result = fused(*args)
        return decode(*args) if result is None else result

    device = (
        next((p.device for p in model.parameters() if p.is_cuda), None)
        if isinstance(model, torch.nn.Module)
        else None
    )
    targets = {}
    checked_sparse = set()
    from . import hybrid_decoder as native

    if isinstance(model, native.Decoder) and not model.training and device is not None:
        from .bank_kernel import combine
        from .sparse_mask import selection_mask

        targets[native, "norm"] = fallback(native.norm, row_norm.native_rms)
        targets[native, "selection_mask"] = fallback(
            native.selection_mask, selection_mask
        )
        targets[native, "combine_routes"] = fallback(native.combine_routes, combine)
        targets[native, "causal_conv1d_update"] = checked_convolution(
            native.causal_conv1d_update, step
        )
    for layer in model.modules():
        if isinstance(layer, torch.nn.Module) and not layer.training:
            conv = getattr(layer, "conv1d", None)
            if conv is None:
                conv = getattr(layer, "conv", None)
            if isinstance(conv, torch.nn.Conv1d):
                module = sys.modules.get(unwrap(layer.forward).__module__)
                key = "causal_conv1d_update"
                original = getattr(module, key, None)
                if (
                    callable(original)
                    and (module, key) not in targets
                    and compatible(getattr(original, "forward", original), float_step)
                ):
                    if matches_update(original, conv):
                        targets[module, key] = fallback(original, float_step)
                    elif (
                        conv.groups == conv.in_channels == conv.out_channels
                        and conv.stride == conv.dilation == (1,)
                        and 2 <= conv.kernel_size[0] <= 8
                        and conv.weight.is_cuda
                        and conv.weight.dtype in (torch.bfloat16, torch.float16)
                    ):
                        targets[module, key] = checked_convolution(original, step)
                key = "causal_conv1d_fn"
                original = getattr(module, key, None)
                if (
                    callable(original)
                    and (module, key) not in targets
                    and compatible(
                        getattr(original, "forward", original), float_prefill
                    )
                    and matches_prefill(original, conv)
                ):
                    targets[module, key] = fallback(original, float_prefill)
            with torch.no_grad():
                check_forward(
                    targets,
                    layer,
                    capped_gate.probe(layer, device),
                    capped_gate.capped_gate,
                    matches_precision,
                )
                args = head_clip.probe(layer, device)
                if args is not None:
                    check_forward(
                        targets,
                        layer,
                        args,
                        head_clip.clip if len(args) == 1 else head_clip.scaled_clip,
                        matches_precision,
                    )
                args = row_norm.probe(layer, device)
                if args is not None:
                    weight = getattr(layer, "weight", None)
                    if getattr(layer, "variance_epsilon", None) is not None:
                        check_forward(
                            targets,
                            layer,
                            args,
                            row_norm.rms,
                            row_norm.matches_rounding,
                        )
                        if weight is not None and (layer, "forward") not in targets:
                            check_forward(
                                targets,
                                layer,
                                args,
                                row_norm.rounded_rms,
                                partial(row_norm.matches_rounding, rounded=True),
                            )
                    elif weight is not None:
                        check_forward(
                            targets,
                            layer,
                            args,
                            row_norm.centered_rms,
                            partial(row_norm.matches_rounding, offset=True),
                        )
                check_forward(
                    targets, layer, group_norm.probe(layer), group_norm.group_rms
                )
                check_forward(
                    targets,
                    layer,
                    grouped_experts.probe(layer),
                    grouped_experts.experts,
                )
                check_forward(
                    targets, layer, stream_mix.probe(layer), stream_mix.mix_streams
                )
                check_forward(
                    targets, layer, gated_norm.probe(layer), gated_norm.gated_norm
                )
        if hasattr(layer, "token_budget") and hasattr(layer, "compress_ratio"):
            module = sys.modules.get(unwrap(layer.forward).__module__)
            for key, kernel in (
                ("select_compression_indices", select),
                ("build_attention_mask_from_topk", mask),
            ):
                if (module, key) in checked_sparse:
                    continue
                checked_sparse.add((module, key))
                original = getattr(module, key, None)
                if (
                    callable(original) and compatible(original, kernel)
                    and _matches_sparse(original, kernel, device, selection=kernel is select)
                ):
                    targets[module, key] = fallback(original, kernel)
        if not fused_delta_writer(layer):
            continue
        module = sys.modules.get(unwrap(layer.forward).__module__)
        if module is None:
            continue
        if flash is None:
            flash = flash_kernels(device)
        key = "torch_recurrent_gated_delta_rule"
        original = getattr(module, key, None)
        if (
            layer.head_k_dim in (32, 64, 128)
            and layer.head_v_dim % 16 == 0
            and callable(original)
        ):
            replacement = dispatch(original, cached)
            if compatible(getattr(original, "forward", original), replacement):
                if flash:
                    replacement.fla_version = flash[0]
                targets[module, key] = replacement
        for key, kernel in (
            ("torch_chunk_gated_delta_rule", prefill),
            ("causal_conv1d_update", step),
        ):
            original = getattr(module, key, None)
            if callable(original) and compatible(
                getattr(original, "forward", original), kernel
            ):
                if key == "causal_conv1d_update":
                    targets[module, key] = checked_convolution(original, kernel)
                else:
                    replacement = dispatch_prefill(
                        original, kernel, flash[1] if flash else None
                    )
                    if flash:
                        replacement.fla_version = flash[0]
                    targets[module, key] = replacement
    from .decoder_fusion import install

    install(model, targets, device)
    from .kv_cache import install as install_cache

    install_cache(model, targets, device)
    return tuple(targets.items())


def _matches_sparse(original, kernel, device, *, selection):
    """Check index order, padding and mask polarity on private inputs."""
    from types import SimpleNamespace
    import torch

    if device is None:
        return False
    with torch.no_grad():
        if selection:
            scores = torch.tensor([[[1., 2., 0.], [2., 1., 0.]]], device=device)
            counts = torch.tensor([[0, 0, 1, 2, 3, 4, 5]], device=device)
            probes = [(scores, counts, 4, 2, tail) for tail in (False, True)]
        else:
            cfg = SimpleNamespace(_attn_implementation="sdpa")
            ids = torch.tensor([[[2, -1, 2], [0, 1, 4]]], device=device, dtype=torch.int32)
            probes = [(cfg, ids, torch.zeros(1, 1, 2, 16, device=device), 5)]
        try:
            for args in probes:
                actual = kernel(*args)
                expected = original(*args)
                if (
                    not isinstance(expected, torch.Tensor) or actual is None
                    or expected.dtype != actual.dtype or not torch.equal(expected, actual)
                ):
                    return False
        except torch.OutOfMemoryError:
            raise
        except (AttributeError, RuntimeError, TypeError, ValueError, AssertionError):
            return False
    return True


def flash_kernels(device):
    import torch

    if device is None or device.type != "cuda":
        return ()
    if not torch.version.hip and torch.cuda.get_device_capability(device)[0] < 8:
        return ()
    try:
        if torch.version.hip:
            # FLA checks the active Triton target. HIP capability numbers
            # cannot be compared to CUDA compute capability.
            from fla.utils import IS_AMD

            if not IS_AMD:
                return ()
        from fla import __version__
        from fla.ops.gated_delta_rule import (
            chunk_gated_delta_rule as chunk,
            fused_recurrent_gated_delta_rule as step,
        )
        required = {"g", "beta", "initial_state", "output_final_state",
                    "use_qk_l2norm_in_kernel", "state_v_first"}
        for fn in (chunk, step):
            sig = signature(fn)
            if not required.issubset(sig.parameters):
                return ()
            sig.bind(None, None, None, **dict.fromkeys(required))
    except (ImportError, OSError, RuntimeError, TypeError, ValueError):
        return ()
    return __version__, chunk, step


def flash_delta(fn, q, k, v, g, beta, state, final):
    import torch

    from .gated_delta import supported

    if not supported(q, k, v, g, beta, state):
        return None
    if not torch.version.hip and torch.cuda.get_device_capability(q.device)[0] < 8:
        return None
    from triton.errors import TritonError

    with torch.cuda.device(q.device):
        try:
            return fn(
                q.resolve_neg(), k.resolve_neg(), v.resolve_neg(),
                g=g.resolve_neg(), beta=beta.resolve_neg(),
                initial_state=None if state is None else state.resolve_neg(),
                output_final_state=final, use_qk_l2norm_in_kernel=True, state_v_first=False,
            )
        except TritonError:
            # A valid layout can still exceed a target's kernel resources.
            # Leave device faults and PyTorch allocation errors visible.
            return None


def flash_step(fn, q, k, v, g, beta, state):
    if state is None or q.ndim != 4 or q.size(1) != 1:
        return None
    return flash_delta(fn, q, k, v, g, beta, state, True)


def dispatch_prefill(original, kernel, fn=None):
    def run(
        query, key, value, g, beta, chunk_size=64, initial_state=None,
        output_final_state=False, use_qk_l2norm_in_kernel=False, **kwargs,
    ):
        if (
            fn is not None
            and use_qk_l2norm_in_kernel
            and chunk_size == 64
            and all(v is None or k == "output_router_logits" for k, v in kwargs.items())
        ):
            result = flash_delta(
                fn, query, key, value, g, beta, initial_state, output_final_state
            )
            if result is not None:
                return result
        result = kernel(
            query, key, value, g, beta, chunk_size, initial_state,
            output_final_state, use_qk_l2norm_in_kernel, **kwargs,
        )
        if result is not None:
            return result
        # Transformers may delegate to FLA, whose sixth argument is scale.
        return original(
            query, key, value, g=g, beta=beta, chunk_size=chunk_size,
            initial_state=initial_state, output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kwargs,
        )

    return run


def compatible(original, kernel):
    """Allow a variadic keyword tail while matching every named argument."""

    accepts_extra = any(
        p.kind == Parameter.VAR_KEYWORD for p in signature(kernel).parameters.values()
    )

    def named(fn):
        return [
            (p.name, p.kind, p.default)
            for p in signature(fn).parameters.values()
            if not accepts_extra or p.kind != Parameter.VAR_KEYWORD
        ]

    try:
        return named(original) == named(kernel)
    except (TypeError, ValueError):
        # Some native callables have no inspectable signature.
        return False


def matches_precision(layer, *args):
    """FP32 probes alone cannot detect promotion of low-precision inputs."""
    import torch

    for dtype in (torch.bfloat16, torch.float16):
        inputs = [x.to(dtype) if x.is_floating_point() else x for x in args]
        try:
            output = layer.forward(*inputs)
        except torch.OutOfMemoryError:
            raise
        except RuntimeError:
            return False
        if not isinstance(output, torch.Tensor) or output.dtype != dtype:
            return False
    return True


def check_forward(targets, layer, args, kernel, validate=None):
    """Only substitute a forward when a deterministic probe agrees with the module."""
    if args is None or "forward" in vars(layer):
        return
    import torch

    fn = partial(kernel, layer)
    try:
        if not compatible(layer.forward, fn):
            return
        if validate is not None and not validate(layer, *args):
            return
        result = fn(*args)
        if result is None:
            return
        try:
            expected = layer.forward(*args)
        except torch.OutOfMemoryError:
            raise
        except RuntimeError:
            # A matching signature need not support the probe shape or dtype.
            return
        torch.testing.assert_close(result, expected, atol=0.002, rtol=0.012)
    except (AssertionError, TypeError, ValueError, NotImplementedError):
        return
    replacement = fallback(layer.forward, fn)
    replacement.__name__ = kernel.__name__
    targets[layer, "forward"] = replacement


def checked_convolution(original, kernel):
    """Validate the active model's update and rounding on a private cache first."""
    import torch

    verified = {}
    selected = {}

    def run(hidden_states, conv_state, weight, bias=None, activation=None):
        x, state = hidden_states, conv_state
        args = (weight, bias, activation)
        if torch.is_grad_enabled() or x.ndim != 3 or x.size(-1) != 1:
            return original(x, state, *args)
        # ROCm can change the accumulation precision when the batch changes.
        key = (x.device, x.dtype, x.shape, weight.shape, bias is not None, activation)
        if key not in verified and state.is_contiguous():
            # A zero first token can hide reversed cache updates. Exercise the
            # active helper with a nonzero history independent of trial inputs.
            probe = (
                torch.arange(state.numel(), device=x.device).float().reshape_as(state)
            )
            candidate = probe.sin().to(state)
            reference = candidate.clone()
            sample = probe[..., -1:].cos().to(x).contiguous()

            # Layers with the same layout share this choice. Zero or constant
            # checkpoint weights can hide rounding before the activation.
            def sample_like(t):
                data = torch.arange(t.numel(), device=t.device).float()
                return data.cos().reshape_as(t).to(t)

            test_args = (
                sample_like(weight),
                None if bias is None else sample_like(bias),
                activation,
            )
            result = kernel(sample, candidate, *test_args)
            if result is not None:
                try:
                    expected = original(sample, reference, *test_args)
                except torch.OutOfMemoryError:
                    raise
                except (RuntimeError, ValueError, TypeError, NotImplementedError):
                    expected = None
                verified[key] = False
                for variant in (kernel, getattr(kernel, "fused_variant", None)):
                    if variant is None or not isinstance(expected, torch.Tensor):
                        break
                    if variant is not kernel:
                        candidate = probe.sin().to(state)
                        result = variant(sample, candidate, *test_args)
                    if (
                        result is not None
                        and expected.dtype == result.dtype
                        and torch.equal(candidate, reference)
                        and torch.equal(result, expected)
                    ):
                        selected[key] = variant
                        verified[key] = True
                        break
        if verified.get(key):
            result = selected[key](x, state, *args)
            if result is not None:
                return result
        return original(x, state, *args)

    run._convolution_checks = verified
    return run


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
        # Transformers can delegate to a kernel with gk and gv before beta.
        return original(
            query,
            key,
            value,
            g=g,
            beta=beta,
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
            if hasattr(replacement, "new_generation"):
                replacement = replacement.new_generation()
            stack.enter_context(override(target, key, replacement))
        yield
