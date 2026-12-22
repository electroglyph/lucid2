# SPDX-License-Identifier: Apache-2.0
"""Combine independently deployed writers, retaining backend storage for export."""

import hashlib
import math

import torch

from .projection import IneligibleFit


class GainTooLarge(IneligibleFit):
    """A smaller gain may meet the writer's storage constraints."""


@torch.no_grad()
def compose(session, params):
    anchor = params.copy()
    spec = anchor.pop("composition")
    gain = spec["gain"]
    if not math.isfinite(gain) or gain <= 0 or not session.supports_composition:
        raise ValueError("Invalid additive composition")
    try:
        if "transfers" in spec:
            return _crossover(session, anchor, spec)
        donor = spec["donor"]
        if "composition" in donor or "parent" in donor:
            raise ValueError("Invalid additive composition")
        if session.apply(donor) != spec["donor_digest"]:
            raise ValueError("Composition donor replay digest mismatch")
        donor_stats = session.writer_stats.copy()
        capture = getattr(session, "capture_composition", None)
        merge = (
            capture()
            if capture
            else _capture(
                session,
                spec.get("site_digest", False),
                anchor.get("storage_policy", spec.get("preserve_storage")),
            )
        )
        session.restore()
        if session.apply(anchor) != spec["anchor_digest"]:
            raise ValueError("Composition anchor replay digest mismatch")
        digest = merge(gain)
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


def _crossover(session, anchor, spec):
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
    if session.apply(anchor) != spec["anchor_digest"]:
        raise ValueError("Crossover anchor replay digest mismatch")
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
            policy=anchor.get("storage_policy", spec.get("preserve_storage")),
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


def _round(module, weight, target, basis=None, *, codec=None, policy=None):
    if policy and hasattr(codec, "project_refinement"):
        return codec.project_refinement(module, target, policy=policy)
    grid = getattr(module, "s3_grid", None)
    if grid is not None:
        from .grid import deploy

        return deploy(weight, target, *grid, basis)[0]
    project = getattr(module, "s3_project", None)
    return project(target) if project is not None else target.to(weight.dtype)


def _capture(session, site_digest=False, policy=None):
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
    saved = {w: w.to("cpu", copy=True) for w in session.original}
    encoded = {} if codec is None else codec.edited.copy()

    def merge(gain):
        changed = False
        for w, donor in saved.items():
            module, keys = bindings.get(w, (None, ()))
            stock = session.original.get(w, w)
            if (
                gain == 1
                and w not in session.original
                and (codec is not None or policy == "anchor")
            ):
                # Preserve disjoint deployments exactly. Even FP32 subtraction
                # followed by addition can lose a small donor value.
                for key in keys:
                    codec.edited[key] = encoded[key]
                update = donor.to(w.device)
            else:
                update = _project(w, stock, donor, gain, codec, module, keys, policy)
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
            w.copy_(update)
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
        if site_digest and sites and codec is None:
            # Reconstruct the direct fit's numeric layer/slot order, retaining
            # the anchor's memory writes after the residual writers.
            def order(item):
                layer, slot = item[1].split(".", 1)
                return (int(layer), int(slot)) if slot.isdigit() else (math.inf, 0)

            touched = dict(sorted(session._touched.items(), key=order))
            return _native_digest(session, touched, len(saved), gain)
        return storage_digest(session, len(saved), gain)

    return merge


def _project(w, stock, donor, gain, codec, module, keys, policy):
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
        return _round(module, w, target)
    previous = {k: codec.edited[k] for k in keys if k in codec.edited}
    update = _round(module, w, target, codec=codec, policy=policy)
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
            data = w.detach().contiguous().cpu()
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
            digest.update(tensor.contiguous().view(torch.uint8).cpu().numpy())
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
