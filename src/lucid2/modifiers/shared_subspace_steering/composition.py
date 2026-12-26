# SPDX-License-Identifier: Apache-2.0
"""Combine independently deployed writers, retaining backend storage for export."""

import hashlib
import math
from copy import deepcopy

import torch

from .projection import IneligibleFit, tensor_stamp


class GainTooLarge(IneligibleFit):
    """A smaller gain may meet the writer's storage constraints."""


def _host_room(size, limit):
    """Keep space for the live deployment, projection workspace and KL pass."""
    import os
    from lucid2.progress import memory

    fields = memory()
    available = []
    try:
        available.append(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        pass
    if "cgroup_limit_bytes" in fields and "cgroup_current_bytes" in fields:
        available.append(fields["cgroup_limit_bytes"] - fields["cgroup_current_bytes"])
    if limit is not None:
        if "rss_bytes" not in fields:
            return False
        available.append(limit * (1 << 30) - fields["rss_bytes"])
    return bool(available) and size * 8 <= min(available)


def _snapshot(session, limit):
    """Optional native storage copy. Never move a live parameter."""
    weights = session.original
    if not weights or any(
        w.dtype not in (torch.float16, torch.bfloat16, torch.float32) for w in weights
    ):
        return None
    size = sum(w.nbytes for w in weights)
    devices = {w.device for w in weights}
    if len(devices) == 1 and all(w.is_cuda for w in weights):
        try:
            free, _ = torch.cuda.mem_get_info(next(iter(devices)))
        except RuntimeError:
            free = 0
        if size * 8 <= free:
            try:
                return {w: w.detach().clone() for w in weights}
            except torch.cuda.OutOfMemoryError:
                pass
    if not _host_room(size, limit):
        return None
    try:
        return {w: w.detach().to("cpu", copy=True) for w in weights}
    except (MemoryError, torch.OutOfMemoryError):
        return None


def _retry_cache(session, anchor, spec):
    cache = getattr(session, "_composition_cache", None)
    if cache is None:
        return None
    recipe = anchor, {k: v for k, v in spec.items() if k != "gain"}
    if "recipe" not in cache:
        cache["recipe"] = deepcopy(recipe)
    elif cache["recipe"] != recipe:
        raise ValueError("Composition recipe changed during gain retries")
    if "anchor" in cache or "donor" in cache or "fold_stock" in cache:
        # A replaced Parameter leaves the old tensor and its version intact.
        stock = cache["stock"]
        missing = set(stock)
        model = session.local.model
        missing.difference_update(model.parameters())
        if missing:
            missing.difference_update(model.buffers())
        if missing:
            raise ValueError("Composition writer bindings changed during gain retries")
        # Refit on a new storage view, an intervening write or an unversioned tensor.
        if any(tensor_stamp(w) != stamp for w, stamp in stock.items()):
            cache.pop("anchor", None)
            cache.pop("donor", None)
            cache.pop("fold_stock", None)
            for key in list(cache):
                if isinstance(key, tuple) and key[0] == "fold":
                    del cache[key]
            stock.clear()
    return cache


def _anchor(session, anchor, spec, cache):
    if cache is not None and "anchor" in cache:
        saved, original, factors, touched, stats = cache["anchor"]
        session.original.update(original)
        session.factors = factors.copy()
        session._touched = touched.copy()
        session.writer_stats = stats.copy()
        for w, value in saved.items():
            w.copy_(value)
        return
    if session.apply(anchor) != spec["anchor_digest"]:
        kind = "Crossover" if "transfers" in spec else "Composition"
        raise ValueError(f"{kind} anchor replay digest mismatch")
    if cache is not None and ("transfers" in spec or "donor" in cache):
        saved = _snapshot(session, cache["limit"])
        if saved is not None:
            cache["anchor"] = (
                saved, session.original.copy(), session.factors.copy(),
                session._touched.copy(), session.writer_stats.copy(),
            )


def _attenuate(session, gain):
    """Scale a verified anchor using the same storage path as a fractional donor."""
    capture = getattr(session, "capture_composition", None)
    if session.codec is not None or capture is not None:
        # Reproject from stock, including resident and streamed block overrides.
        # A failed projection must never leave a partially applied anchor.
        writers = set(session.original)
        apply_anchor = capture() if capture else _capture(session)
        session.restore()
        try:
            digest = apply_anchor(gain)
        except GainTooLarge as exc:
            # Reducing the donor cannot fix an invalid anchor.
            raise IneligibleFit("Anchor exceeds the storage displacement limit") from exc
        if not digest or writers != session.original.keys():
            raise IneligibleFit("Anchor attenuation lost a deployed writer")
        return
    projections = {}
    for module in session.local.model.modules():
        weight = module._parameters.get("weight")
        if weight not in session.original and getattr(module, "s3_storage", None) not in session.original:
            continue
        if hasattr(module, "s3_project") or hasattr(module, "s3_grid"):
            if (weight not in session.original or hasattr(module, "s3_deploy")
                    or (hasattr(module, "s3_project") and not getattr(module, "s3_combined", False))):
                raise IneligibleFit("Cannot attenuate a projected anchor")
            projections[weight] = module
    for w, stock in session.original.items():
        if w.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise IneligibleFit("Unsupported anchor storage")
        original = stock.to(w.device)
        target = torch.lerp(original.float(), w.float(), gain)
        module = projections.get(w)
        target = _round(module, w, target)
        if hasattr(module, "s3_grid"):
            # Fused value updates must not requantize untouched query/key rows.
            target = torch.where((w == original).all(dim=1, keepdim=True), original, target)
        if not target.isfinite().all() or torch.equal(target, original):
            raise IneligibleFit("Anchor attenuation lost a deployed writer")
        w.copy_(target)
        session.factors.pop(w, None)


@torch.no_grad()
def compose(session, params):
    anchor = params.copy()
    spec = anchor.pop("composition")
    gain = spec["gain"]
    if not math.isfinite(gain) or gain <= 0 or not session.supports_composition:
        raise ValueError("Invalid additive composition")
    anchor_gain = spec.get("anchor_gain", 1.)
    if not 0 < anchor_gain <= 1 or ("anchor_gain" in spec and "donor" not in spec):
        raise ValueError("Invalid anchor gain")
    cache = _retry_cache(session, anchor, spec)
    try:
        if "fold" in spec:
            from . import fold

            return fold.compose(session, anchor, spec, cache)
        if "transfers" in spec:
            return _crossover(session, anchor, spec, cache)
        donor = spec.get("donor")
        if not donor:
            raise ValueError("Missing composition donor")
        if "composition" in donor or "parent" in donor:
            raise ValueError("Invalid additive composition")
        if cache is not None and "donor" in cache:
            merge, donor_stats = cache["donor"]
        else:
            if session.apply(donor) != spec["donor_digest"]:
                raise ValueError("Composition donor replay digest mismatch")
            donor_stats = session.writer_stats.copy()
            if donor.get("fit") == "sparrow":
                session.donor_sparrow_stats = session.sparrow_stats.copy()
            capture = getattr(session, "capture_composition", None)
            saved = _snapshot(session, cache["limit"]) if cache is not None else None
            merge = capture() if capture else _capture(session, saved)
            if saved is not None:
                cache["donor"] = merge, donor_stats
            session.restore()
        _anchor(session, anchor, spec, cache)
        if anchor_gain < 1:
            _attenuate(session, anchor_gain)
        digest = merge(gain)
        if digest and "anchor_gain" in spec:
            session.writer_stats["composition"]["anchor_gain"] = anchor_gain
        # Keep the anchor's fitting details on shared sites. Add statistics
        # for donor-only sites when their update survived deployment.
        stats = session.writer_stats
        for name in stats.get("composition", {}).get("writers", ()):
            if name not in stats or stats[name].get("skipped"):
                stats[name] = donor_stats.get(name, {})
        return digest
    except BaseException:
        session.restore()
        raise


def _crossover(session, anchor, spec, cache):
    """Change a principal factor relative to the deployed anchor, rounding once."""
    from .principal import writer_strength

    transfers = spec["transfers"]
    if (
        anchor.get("fit") != "principal"
        or anchor.get("basis") not in ("stock", "trial", "adapter")
        or "donor" in spec
        or len(transfers) not in (1, 2)
    ):
        raise ValueError("Invalid principal crossover")
    _anchor(session, anchor, spec, cache)
    gain = spec["gain"]
    sites = session.principal_sites
    if anchor["basis"] == "stock":
        sites = getattr(session, "stock_sites", sites)
    writers = set(map(tuple, anchor["writers"]))
    changed = set()
    for transfer in transfers:
        i, j, side, lo, hi, amount = transfer["move"]
        if (
            (i, j) not in writers
            or (i, j) not in sites
            or side not in ("output", "input")
            or not math.isfinite(amount)
        ):
            raise ValueError("Invalid principal crossover target")
        module = session.writers[i][j]
        weight = module.weight
        w = getattr(module, "s3_storage", weight)
        if w in changed:
            raise ValueError("Repeated principal crossover writer")
        if w not in session.original or w not in session.factors:
            raise IneligibleFit("Inactive principal crossover writer")
        left, right = session.factors[w]
        a, b = left.float().clone(), right.float().clone()
        vector = (a if side == "output" else b).flatten()
        if (
            type(lo) is not int
            or type(hi) is not int
            or not 0 <= lo < hi <= vector.numel()
        ):
            raise ValueError("Invalid principal crossover block")
        scale = writer_strength(anchor, i, j) if side == "output" else 1.0
        if side == "input" and anchor.get("input_protection"):
            from .oblique import protect, references

            # Reference protection is linear for fixed calibration inputs.
            # Apply it only to the new term. The anchor is already protected.
            offset = torch.zeros_like(b, device=weight.device)
            offset[:, lo:hi] = amount * gain
            x = references(session, i, j, weight, a)
            b += protect(x, offset, anchor).cpu()
        else:
            vector[lo:hi] += amount * gain * scale
        # Compute both products in the same FP32 coordinates used by the
        # archived factors. Rebuilding from stock would lose anchor rounding.
        delta = a @ b - left.float() @ right.float()
        target = weight.float() + delta.to(weight.device)
        if not target.isfinite().all():
            raise IneligibleFit("Nonfinite principal crossover")
        update = _round(
            module,
            weight,
            target,
            a.to(weight.device),
            codec=session.codec,
        )
        if hasattr(module, "s3_deploy"):
            update = module.s3_deploy()
            if update is None:
                raise IneligibleFit("Cancelled principal crossover writer")
        if not update.isfinite().all():
            raise IneligibleFit("Nonfinite deployed principal crossover")
        if torch.equal(w, update) or torch.equal(
            update, session.original[w].to(w.device)
        ):
            raise IneligibleFit("Unchanged or cancelled principal crossover writer")
        w.copy_(update)
        session.factors[w] = a, b
        changed.add(w)
    if session.codec is not None:
        return storage_digest(session, len(changed), gain)
    return _native_digest(session, session._touched, len(changed), gain)


def _native_digest(session, touched, donor_count, gain):
    from .engine import deployed_digest

    deployed = []
    digest = deployed_digest(touched, session.original, deployed=deployed)
    _record_stats(session, deployed, donor_count, gain)
    return digest


def _round(module, weight, target, basis=None, *, codec=None):
    if codec is not None:
        return codec.project_refinement(module, target)
    grid = getattr(module, "s3_grid", None)
    if grid is not None:
        from .grid import deploy

        return deploy(weight, target, *grid, basis)[0]
    project = getattr(module, "s3_project", None)
    return project(target) if project is not None else target.to(weight.dtype)


def _capture(session, saved=None):
    sites = getattr(session, "_touched", {}).copy()
    codec = session.codec
    bindings = {}
    if codec is None:
        for module in session.local.model.modules():
            if hasattr(module, "s3_grid") or hasattr(module, "s3_project"):
                w = module._parameters.get("weight")
                if w in session.original:
                    bindings[w] = module, ()
    else:
        for name, module in session.local.model.named_modules():
            if not hasattr(module, "s3_project"):
                continue
            storage = getattr(module, "s3_storage", None)
            if storage is None:
                storage = module._parameters.get("weight")
            if storage in session.original:
                keys = codec.composition_keys(name)
                if not all(k in codec.edited for k in keys):
                    raise IneligibleFit("Incomplete donor storage")
                bindings[storage] = module, keys
        if bindings.keys() != session.original.keys():
            raise IneligibleFit("Missing composition writer mapping")
    # Keep only the donor's deployed storage. Stock is available again after
    # restoration, including on sites that both components edit.
    if saved is None:
        saved = {w: w.to("cpu", copy=True) for w in session.original}
    encoded = {} if codec is None else codec.edited.copy()

    def merge(gain):
        changed = False
        for w, donor in saved.items():
            module, keys = bindings.get(w, (None, ()))
            stock = session.original.get(w, w)
            if gain == 1 and w not in session.original:
                # Preserve disjoint deployments exactly. Even FP32 subtraction
                # followed by addition can lose a small donor value.
                for key in keys:
                    codec.edited[key] = encoded[key]
                update = donor.to(w.device)
            else:
                update = _project(w, stock, donor, gain, codec, module, keys)
            if not update.isfinite().all():
                raise IneligibleFit("Nonfinite combined writer")
            if torch.equal(w, update):
                continue
            changed = True
            cancelled = w in session.original and torch.equal(
                update, stock.to(w.device)
            )
            if w not in session.original:
                session.original[w] = w.to("cpu", copy=True)
            # Numeric equality can hide a signed-zero difference. A cancelled
            # site loses its restoration entry, so restore its bytes now.
            w.copy_(stock if cancelled else update)
            session.factors.pop(w, None)
            if cancelled:
                session.original.pop(w)
                for key in keys:
                    codec.edited.pop(key, None)
        if not changed:
            return ""
        session._touched = {
            w: name
            for w, name in (sites | getattr(session, "_touched", {})).items()
            if w in session.original
        }
        if codec is None and sites:
            return _native_digest(session, session._touched, len(saved), gain)
        return storage_digest(session, len(saved), gain)

    return merge


def _project(w, stock, donor, gain, codec, module, keys):
    decode = getattr(module, "decode_storage", None)
    if decode is None and w.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise IneligibleFit("Unsupported composition writer storage")

    def value(x):
        x = x.to(w.device)
        return (decode(x) if decode else x).float()

    target = value(w) + gain * (value(donor) - value(stock))
    if not target.isfinite().all():
        raise IneligibleFit("Nonfinite combined writer")
    if codec is None:
        update = _round(module, w, target)
        if hasattr(module, "s3_grid"):
            unchanged = (donor.to(w.device) == stock.to(w.device)).all(dim=1, keepdim=True)
            update = torch.where(unchanged, w, update)
        return update
    previous = {k: codec.edited[k] for k in keys if k in codec.edited}
    update = _round(module, w, target, codec=codec)
    if hasattr(module, "s3_deploy"):
        update = module.s3_deploy()
        if update is None:
            update = stock.to(w.device)
    if torch.equal(w, update):
        # Preserve the exact anchor codes even if multiple encodings decode
        # to the same live value.
        for key in keys:
            codec.edited.pop(key, None)
        codec.edited.update(previous)
    return update


def storage_digest(session, donor_count=None, gain=None):
    """Hash live tensors and exported codes in a common order across fits."""
    digest = hashlib.sha256()
    remaining = set(session.original)
    deployed = []
    sites = getattr(session, "_touched", {})
    model = session.local.model
    for named in (model.named_parameters, model.named_buffers):
        for name, w in named():
            if w not in remaining:
                continue
            remaining.remove(w)
            data = w.detach().resolve_neg().contiguous().cpu()
            if torch.equal(data, session.original[w].cpu()):
                continue
            digest.update(f"{name}:".encode())
            digest.update(data.view(torch.uint8).numpy())
            deployed.append(sites.get(w))
    if remaining:
        raise IneligibleFit("Unmapped composition storage")
    if session.codec is not None:
        # Working BF16 parameters can hide differences in exported codes.
        for key, tensor in sorted(session.codec.edited.items()):
            digest.update(f"{key}:".encode())
            digest.update(tensor.resolve_neg().contiguous().view(torch.uint8).cpu().numpy())
    if donor_count is not None:
        _record_stats(session, deployed, donor_count, gain)
    return digest.hexdigest() if deployed else ""


def _record_stats(session, deployed, donor_count, gain):
    stats = {
        "changed_writers": len(deployed),
        "donor_writers": donor_count,
        "gain": gain,
    }
    if deployed and all(deployed):
        stats["writers"] = deployed
        stats["layers"] = sorted({int(name.split(".", 1)[0]) for name in deployed})
    session.writer_stats["composition"] = stats
