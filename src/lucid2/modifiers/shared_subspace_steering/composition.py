# SPDX-License-Identifier: Apache-2.0
"""Compose two independently deployed edits on floating-point writer storage."""

import hashlib
import math

import torch

from .projection import IneligibleFit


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
        or getattr(session, "codec", None) is not None
    ):
        raise ValueError("Invalid additive composition")
    try:
        if session.apply(donor) != spec["donor_digest"]:
            raise ValueError("Composition donor replay digest mismatch")
        # Save deployed values, not idealized factors. The original snapshots
        # can live on CPU even when the live weights are on an accelerator.
        delta = {}
        for w, stock in session.original.items():
            if w.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                raise IneligibleFit("Composition requires floating-point writers")
            delta[w] = (w.float() - stock.to(w.device).float()).cpu()
        session.restore()
        if session.apply(anchor) != spec["anchor_digest"]:
            raise ValueError("Composition anchor replay digest mismatch")
        changed = False
        for w, diff in delta.items():
            update = (w.float() + gain * diff.to(w.device)).to(w.dtype)
            if not update.isfinite().all():
                raise IneligibleFit("Nonfinite combined writer")
            if torch.equal(w, update):
                continue
            changed = True
            if w not in session.original:
                session.original[w] = w.to("cpu", copy=True)
            w.copy_(update)
            session.factors.pop(w, None)
        if not changed:
            return ""
        # Hash the final storage once, including overlaps and recurrent writes.
        digest = hashlib.sha256()
        remaining = set(session.original)
        count = 0
        for name, w in session.local.model.named_parameters():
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
        session.writer_stats["composition"] = {
            "changed_writers": count,
            "donor_writers": len(delta),
            "gain": gain,
        }
        return digest.hexdigest() if count else ""
    except BaseException:
        session.restore()
        raise
