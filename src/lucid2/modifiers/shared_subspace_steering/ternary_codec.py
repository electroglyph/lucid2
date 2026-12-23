# SPDX-License-Identifier: Apache-2.0
"""Projection onto rotated base-3 weights with logarithmic group scales."""

from functools import lru_cache

import torch
from torch.nn import functional as F

from .packed_moe import trits


@lru_cache(maxsize=1)
def _reference_transform():
    # The checkpoint's reference decoder multiplies by a dense normalized
    # matrix. Keep its FP32 reduction order on the CPU reference path.
    h = torch.ones((1, 1), dtype=torch.float32, device="cpu")
    for _ in range(9):
        pair = torch.cat((h, h), 1)
        h = torch.cat((pair, torch.cat((h, -h), 1)), 0)
    return h / (512**0.5)


def rotate(x):
    """Normalized self-inverse Walsh-Hadamard transform, 512 columns at a time."""
    y = x.float().reshape(-1, 512)
    if y.device.type == "cpu":
        return (y @ _reference_transform()).view_as(x)
    width = 1
    while width < 512:
        a, b = y.view(-1, 2, width).unbind(1)
        y = torch.stack((a + b, a - b), 1)
        width *= 2
    return y.view_as(x) * (512**-0.5)


def pack_trits(values, original):
    digits = (values.flatten() + 1).byte()
    tail = digits.numel() % 5
    packed = F.pad(digits, (0, (-digits.numel()) % 5)).view(-1, 5)
    result = (packed * digits.new_tensor([1, 3, 9, 27, 81])).sum(1).byte()
    if tail:
        # The last byte may contain unused high digits.
        result[-1] += original[-1] // (3**tail) * (3**tail)
    return result


def _gains(indices):
    return torch.tensor(
        [0.62, 0.86, 1.12, 1.48], device=indices.device, dtype=torch.float32
    )[indices.long()]


def _scale(s, r):
    return torch.exp2((s.float() - 128) / 24) * r.float()


def unpack(q, g, s, r, offset=0):
    t = trits(q, offset, s.numel() * 128).view(*s.shape, 8, 16)
    indices = torch.stack([(g >> i) & 3 for i in (0, 2, 4, 6)], -1).view(*s.shape, 8)
    return t, indices, _scale(s, r)


def _raw(t, indices, scale):
    return t * _gains(indices)[..., None] * scale[..., None, None]


def decode(q, g, s, r, d, offset=0):
    raw = _raw(*unpack(q, g, s, r, offset))
    return (rotate(raw.flatten(1)) * d.float()).bfloat16()


def decode_table(q, s, d, bits):
    if bits == 3:
        a, b, c = q.int().view(len(q), -1, 3).unbind(-1)
        words = a | (b << 8) | (c << 16)
        codes = torch.stack([(words >> i) & 7 for i in range(0, 24, 3)], -1)
    elif bits == 4:
        codes = torch.stack((q & 15, q >> 4), -1)
    else:
        codes = q
    x = codes.view(*s.shape, 64).float()
    if bits != 8:
        x -= ((1 << bits) - 1) / 2
    return (rotate((x * s.float().unsqueeze(-1)).flatten(1)) * d.float()).bfloat16()


def fit(target, q, g, s, r, d, *, decoder=decode):
    """Compare exact scale, gain and trit choices, retaining stock on ties."""
    t, idx, sc = unpack(q, g, s, r)
    raw = _raw(t, idx, sc)
    original = decoder(q, g, s, r, d)
    # Fit the requested change relative to the deployed BF16 baseline.
    delta = rotate((target.float() - original.float()) / d.float())
    goal = raw + delta.view_as(raw)
    best = (goal - raw).square().sum((-1, -2))
    best_t, best_idx, best_s = t, idx, s

    def consider(codes, indices, scale):
        nonlocal best, best_t, best_idx, best_s
        candidate = _raw(codes, indices, _scale(scale, r))
        err = (goal - candidate).square().sum((-1, -2))
        take = err < best
        best_t = torch.where(take[..., None, None], codes, best_t)
        best_idx = torch.where(take[..., None], indices, best_idx)
        best_s = torch.where(take, scale, best_s)
        best = torch.minimum(best, err)

    def refit(codes, indices):
        basis = codes * _gains(indices)[..., None]
        numerator = (goal * basis).sum((-1, -2))
        denom = basis.square().sum((-1, -2))
        factor = numerator / denom.clamp_min(1e-20) / r.float()
        level = (128 + 24 * factor.clamp_min(1e-20).log2()).round().clamp(0, 255)
        return torch.where(denom > 0, level.byte(), s)

    signed = (
        (goal / (sc[..., None, None] * _gains(idx)[..., None])).round().clamp(-1, 1)
    )
    consider(signed.to(torch.int8), idx, s)
    consider(t, idx, refit(t, idx))
    for change_codes in (False, True):
        scale = _scale(best_s, r)[..., None, None]
        nearest = (goal / (scale * _gains(best_idx)[..., None])).round().clamp(-1, 1)
        codes = nearest.to(torch.int8) if change_codes else t
        denom = codes.float().square().sum(-1)
        ratio = (goal * codes).sum(-1) / denom.clamp_min(1) / scale.squeeze(-1)
        levels = torch.bucketize(ratio, ratio.new_tensor([0.74, 0.99, 1.30])).byte()
        indices = torch.where(denom > 0, levels, best_idx)
        consider(codes, indices, best_s)
        consider(codes, indices, refit(codes, indices))

    a, b, c, e = best_idx.view(len(g), -1, 4).unbind(-1)
    out_g = a | b << 2 | c << 4 | e << 6
    out_q = pack_trits(best_t, q)

    # Rotation mixes four groups, and the per-column multiplier changes the
    # distance metric. Compare the actual deployed BF16 values per full tile.
    def error(values):
        return (target.float() - values).view(-1, 512).square().sum(1)

    def select(mask, left, right):
        return torch.where(
            mask[:, None], left.view(len(mask), -1), right.view(len(mask), -1)
        ).view_as(left)

    # A conservative step along the physical error gradient can recover a
    # scale-only edit when dividing by small rotation factors overcorrects.
    diag = d.float()
    bound = diag.view(-1, 512).square().amax(1, keepdim=True)
    correction = ((target.float() - original.float()) * diag).view(-1, len(bound), 512)
    goal = raw + rotate((correction / bound).flatten(1)).view_as(raw)
    scales = refit(t, idx)
    scale_error = error(decoder(q, g, scales, r, d))
    full_error = error(decoder(out_q, out_g, best_s, r, d))
    base_error = error(original)
    full = full_error < torch.minimum(scale_error, base_error)
    best_s = select(full, best_s, select(scale_error < base_error, scales, s))
    return pack_trits(select(full, best_t, t), q), select(full, out_g, g), best_s
