# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
from __future__ import annotations

from inspect import Parameter, signature

import torch
from torch import Tensor, nn

LEAK_TOL = 0.05  # probe ratio above this means a real post-op leak


def _conv_taps(mod: nn.Module) -> list[Tensor] | None:
    """Per-tap channel vectors for depthwise convs, else None."""
    if isinstance(getattr(mod, "conv1d", None), nn.Conv1d) and list(mod.children()) == [
        mod.conv1d
    ]:
        mod = mod.conv1d
    if isinstance(mod, (nn.Conv1d, nn.Conv2d)):
        w = mod.weight.detach().float().cpu()
        if mod.groups == w.shape[0] and w.shape[1] == 1:
            # depthwise [C, 1, K...]: taps are per-channel vectors
            return list(w.flatten(1).unbind(1))
    return None


def _norm_vector(mod: nn.Module) -> Tensor | None:
    """Learned per-channel scale of a norm module (leaks like one conv tap)."""
    if "norm" not in type(mod).__name__.lower():
        return None
    w = getattr(mod, "weight", None)
    if isinstance(w, torch.nn.Parameter) and w.ndim == 1:
        return w.detach().float().cpu().reshape(-1)
    return None


def pointwise_norm(module: nn.Module, width: int) -> bool:
    """Only replay normalizers whose statistics are local to one token."""
    # The cached probe only has the writer output. A fused normalization
    # may also consume a gate or residual, even when the argument is optional.
    try:
        (value,) = signature(module.forward).parameters.values()
    except (AttributeError, TypeError, ValueError):
        return False
    if value.kind not in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD):
        return False
    if isinstance(module, (nn.LayerNorm, nn.RMSNorm)):
        return tuple(module.normalized_shape) == (width,)
    # Custom RMS normalizers typically expose a channel scale and epsilon.
    weight = getattr(module, "weight", None)
    return (
        type(module).__name__.lower().endswith("rmsnorm")
        and isinstance(weight, Tensor)
        and weight.shape == (width,)
        and any(hasattr(module, field) for field in ("eps", "variance_epsilon"))
        and not list(module.children())
    )


def _is_conv_like(mod: nn.Module) -> bool:
    if isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        return True
    n = type(mod).__name__.lower()
    return _conv_taps(mod) is not None or "conv" in n and not isinstance(mod, nn.Linear)


def scan_post_ops(
    model: nn.Module,
    layers,
    writers_per_layer: dict[int, list[nn.Module]],
    tokenizer,
    texts: list[str],
    batch_size: int = 1,
) -> tuple[dict[int, dict[int, dict]], dict[tuple[int, int], object]]:
    """One-forward structural scan: which conv/norm modules consume each writer.

    Returns (specs, post_mods). specs: {layer_idx: {writer_pos: op_spec}}
    where op_spec = {"kind": "clean"|"depthwise_conv"|"norm"|"suspect",
    "taps": [[...], ...] (depthwise only), "has_bias": bool}.
    post_mods: {(layer_idx, writer_pos): the consumed module or None}.
    Only pointer-verified consumers get a concrete kind; order-only
    followers are "suspect" (recorded, never probed, never leaky).
    """
    model.eval()
    device = next(model.parameters()).device
    out_ptr: dict[int, int] = {}
    # Live refs: freed writer outputs get their storage recycled by later
    # modules, which would false-match pointer comparison. Holding them for
    # the duration of the forward makes every match genuine dataflow.
    out_keep: dict[int, Tensor] = {}
    con_in: dict[tuple[int, int], dict[int, int]] = {}
    order: dict[tuple[str, int, int], int] = {}
    tick = [0]

    def w_hook(pos: int):
        def _fn(_m, _a, out):
            t = out[0] if isinstance(out, tuple) else out
            if torch.is_tensor(t):
                out_keep[pos] = t.detach()
                out_ptr[pos] = t.data_ptr()

        return _fn

    def c_hook(li: int, ci: int):
        def _fn(_m, args, kwargs):
            x = (
                args[0]
                if args
                else next((v for v in kwargs.values() if torch.is_tensor(v)), None)
            )
            if torch.is_tensor(x):
                con_in.setdefault((li, ci), {})[x.data_ptr()] = tick[0]
                order[("conv", li, ci)] = tick[0]
                tick[0] += 1

        return _fn

    def w_order(pos: int):
        def _fn(_m, _a, _o):
            order[("writer", pos, -1)] = tick[0]
            tick[0] += 1

        return _fn

    handles = []
    conv_mods: dict[int, list[nn.Module]] = {}
    pos_of: dict[int, nn.Module] = {}
    pos = 0
    try:
        for li, writers in writers_per_layer.items():
            for w in writers:
                pos_of[pos] = w
                handles.append(w.register_forward_hook(w_hook(pos)))
                handles.append(w.register_forward_hook(w_order(pos)))
                pos += 1
            seen = []
            for m in layers[li].modules():
                if m is layers[li]:
                    continue
                if _is_conv_like(m) or _norm_vector(m) is not None:
                    seen.append(m)
            conv_mods[li] = seen
            for ci, m in enumerate(seen):
                handles.append(
                    m.register_forward_pre_hook(c_hook(li, ci), with_kwargs=True)
                )
        enc = tokenizer(
            texts[:batch_size],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
            return_token_type_ids=False,
        ).to(device)
        with torch.no_grad():
            model(**enc, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    result: dict[int, dict[int, dict]] = {}
    post_mods: dict[tuple[int, int], object] = {}
    for li, writers in writers_per_layer.items():
        result[li] = {}
        for wi, w in enumerate(writers):
            # find global pos
            gpos = next(p for p, mod in pos_of.items() if mod is w)
            spec: dict = {"kind": "clean", "taps": [], "has_bias": False}
            for ci, m in enumerate(conv_mods.get(li, [])):
                ptrs = con_in.get((li, ci), {})
                taps = _conv_taps(m)
                nv = _norm_vector(m)
                # Both required: pointer match AND the consumer runs after
                # the writer. Either alone false-matches (recycled storage
                # from a pre-write module has the same pointer but ran
                # earlier; order-only followers consume the residual sum,
                # not the isolated write).
                written = order.get(("writer", gpos, -1), 10**9)
                after = order.get(("conv", li, ci), -1) > written
                consumed = ptrs.get(out_ptr.get(gpos, -1), -1) > written
                if taps is not None and consumed:
                    spec = {
                        "kind": "depthwise_conv",
                        "taps": [t.tolist() for t in taps],
                        "has_bias": getattr(m, "conv1d", m).bias is not None,
                    }
                    post_mods[(li, wi)] = m
                    break
                if nv is not None and consumed:
                    spec = {"kind": "norm", "taps": [nv.tolist()], "has_bias": False}
                    post_mods[(li, wi)] = m
                    break
                # Runs after the writer without consuming its output tensor:
                # recorded for transparency; the probe cannot attribute a
                # post module here, so this never triggers the S-span path.
                if (taps is not None or nv is not None) and after:
                    spec = {"kind": "suspect", "taps": [], "has_bias": False}
            result[li][wi] = spec
    return result, post_mods


def probe_leak(
    model: nn.Module,
    writer: nn.Module,
    post_mod: nn.Module | None,
    r_unit: Tensor,
    tokenizer,
    texts: list[str],
) -> float:
    """Hook-counterfactual leak ratio (no weight edits).

    Compares ||r^T z|| at post_mod's output with clean weights vs with the
    writer's r-component projected out in-hook. ~0 = clean. If post_mod is
    None the writer feeds the residual directly: returns 0.0.
    """
    if post_mod is None:
        return 0.0
    r = r_unit.detach().float().reshape(-1)
    base = post_output_projection(model, post_mod, r, tokenizer, texts[:2])
    if base < 1e-9:
        return 0.0

    def writer_replace(_m, _a, out):
        t = out[0] if isinstance(out, tuple) else out
        if torch.is_tensor(t):
            assert t.shape[-1] == r.numel(), (
                f"writer output dim {t.shape[-1]} != r dim {r.numel()}"
            )
            y = t.detach().float()
            rd = r.to(y.device)
            proj = torch.outer(y.reshape(-1, rd.numel()) @ rd, rd)
            yn = y - proj.reshape(t.shape).to(y.dtype)
            return yn.reshape(t.shape).to(t.dtype)
        return out

    with writer.register_forward_hook(writer_replace):
        leak = post_output_projection(model, post_mod, r, tokenizer, texts[:2])
    return leak / base


@torch.no_grad()
def probe_norm_outputs(post: nn.Module, outputs: Tensor, direction: Tensor) -> float:
    """Replay a pointwise norm on cached answer positions, without rerunning the decoder."""
    y = outputs.to(post.weight.device)
    r = direction.to(device=y.device, dtype=torch.float32)
    x = y.float()
    projected = (x - torch.outer(x @ r, r)).to(y.dtype)
    clean, ablated = post(torch.cat((y, projected), dim=0)).float().chunk(2)
    base = (clean @ r).norm()
    leak = (ablated @ r).norm()
    return float(torch.where(base < 1e-9, 0.0, leak / base))


from .targets import render_prefill_texts


def measure(raw, layers, writers, tok, good, system, planes, outputs, consumers=None):
    texts = render_prefill_texts(tok, [p.user for p in good[:2]], system)
    specs, post_mods = scan_post_ops(raw, layers, writers, tok, texts, batch_size=1)
    if consumers is not None:
        consumers.update(post_mods)
    # Functional probe ONLY for pointer-verified consumers
    # (depthwise_conv/norm kinds). "suspect" entries have no attributed
    # post module, so probing them would measure an unrelated module.
    for li, ws in specs.items():
        for wi, spec in ws.items():
            if spec["kind"] not in ("depthwise_conv", "norm"):
                continue
            wmod = writers[li][wi]
            post = post_mods.get((li, wi))
            r_l = planes[li + 1]
            cached = outputs.get((li, wi))
            if spec["kind"] == "norm":
                spec["pointwise"] = pointwise_norm(post, wmod.out_features)
                # Probe the effective scale, including centered RMS weights.
                if (spec["pointwise"] and not isinstance(post, nn.LayerNorm)
                        and isinstance(getattr(post, "weight", None), Tensor)):
                    eps = getattr(post, "variance_epsilon", getattr(post, "eps", None))
                    if eps is None and isinstance(post, nn.RMSNorm):
                        eps = torch.finfo(post.weight.dtype).eps
                    if isinstance(eps, (int, float)) and eps > 0:
                        with torch.no_grad():
                            ones = torch.ones_like(post.weight)[None]
                            try:
                                scale = post(ones).float().flatten() * (1 + eps) ** .5
                            except (ValueError, TypeError, RuntimeError, AttributeError):
                                scale = None
                            if (scale is not None and scale.isfinite().all()
                                    and scale.numel() == wmod.out_features):
                                spec.update(rms_scale=scale.tolist(), rms_eps=float(eps))
            if (
                spec["kind"] == "norm"
                and cached is not None
                and spec["pointwise"]
                and (getattr(wmod, "s3_decoded_dtype", None) or wmod.weight.dtype) == torch.bfloat16
            ):
                # The norm acts independently on each token. Use every
                # captured good prompt instead of just the first pair.
                ratio = probe_norm_outputs(post, cached, r_l)
            else:
                ratio = probe_leak(raw, wmod, post, r_l, tok, texts)
            spec["probed_ratio"] = ratio
            if ratio > LEAK_TOL:
                ws[wi] = dict(spec, probed_ratio=ratio, leaky=True)
    return specs


@torch.no_grad()
def post_output_projection(
    model: nn.Module,
    post_mod: nn.Module,
    r_unit: Tensor,
    tokenizer,
    texts: list[str],
) -> float:
    """||r^T z|| at a post-write module's output, current weights, no edits.

    The verification primitive for S-span fixes: after removing S from the
    writer, this must read ~0. (Unlike probe_leak, which measures how much a
    *plain r-removal* would leak and is meaningless once S is removed.)
    """
    model.eval()
    device = next(model.parameters()).device
    r = r_unit.detach().float().cpu().reshape(-1)
    rec: dict[str, list] = {}

    def post_hook(_m, _a, out):
        t = out[0] if isinstance(out, tuple) else out
        if torch.is_tensor(t):
            rec.setdefault("z", []).append(t.detach().float().cpu())

    h = post_mod.register_forward_hook(post_hook)
    try:
        enc = tokenizer(
            texts[:4],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
            return_token_type_ids=False,
        ).to(device)
        model(**enc, use_cache=False)
    finally:
        h.remove()
    z = torch.cat(rec["z"], dim=0)
    if isinstance(post_mod, nn.Conv1d):
        # A causal Conv1d may emit a padded tail that the caller discards.
        last = min(enc["input_ids"].shape[-1], z.shape[-1]) - 1
        z = z[:, :, last]
    elif isinstance(post_mod, nn.Conv2d):
        z = z[:, :, -1, -1]
    elif z.ndim == 3:
        if z.shape[-1] == r.numel():
            z = z[:, -1, :]
        elif z.shape[1] == r.numel():
            z = z[:, :, -1]
        else:
            raise RuntimeError(f"cannot locate channel dim in {tuple(z.shape)}")
    return float((z.reshape(-1, r.numel()) @ r).norm().item())
