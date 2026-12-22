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
    donor = spec["donor"]
    gain = spec["gain"]
    if (
        "composition" in donor
        or "parent" in donor
        or not math.isfinite(gain)
        or gain <= 0
        or not session.supports_composition
    ):
        raise ValueError("Invalid additive composition")
    try:
        if session.apply(donor) != spec["donor_digest"]:
            raise ValueError("Composition donor replay digest mismatch")
        capture = getattr(session, "capture_composition", None)
        merge = capture() if capture else _capture(session)
        session.restore()
        if session.apply(anchor) != spec["anchor_digest"]:
            raise ValueError("Composition anchor replay digest mismatch")
        return merge(gain)
    except BaseException:
        session.restore()
        raise


def _capture(session):
    codec = session.codec
    bindings = {}
    if codec is not None:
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
            if codec is not None and gain == 1 and w not in session.original:
                # Avoid a lossy second encoding of a disjoint projection.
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
            w.copy_(update)
            session.factors.pop(w, None)
            if cancelled:
                session.original.pop(w)
                for key in keys:
                    codec.edited.pop(key, None)
        if not changed:
            return ""
        return _digest(session, len(saved), gain)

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
        return target.to(w.dtype)
    previous = {k: codec.edited[k] for k in keys if k in codec.edited}
    update = module.s3_project(target)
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


def _digest(session, donor_count, gain):
    digest = hashlib.sha256()
    remaining = set(session.original)
    count = 0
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
            count += 1
    if remaining:
        raise IneligibleFit("Unmapped composition storage")
    if session.codec is not None:
        # Working BF16 parameters can hide differences in exported codes.
        for key, tensor in sorted(session.codec.edited.items()):
            digest.update(f"{key}:".encode())
            digest.update(tensor.contiguous().view(torch.uint8).cpu().numpy())
    session.writer_stats["composition"] = {
        "changed_writers": count,
        "donor_writers": donor_count,
        "gain": gain,
    }
    return digest.hexdigest() if count else ""
