# SPDX-License-Identifier: Apache-2.0
"""Preserve source MXFP8 scales and minimize deployment error in a fitted span."""

import torch


def _previous(weight, old, width):
    if (
        weight.ndim != 2
        or (old.dtype != torch.uint8 and not old.is_floating_point())
        or width < 1
        or weight.size(1) % width
        or old.shape != (len(weight), weight.size(1) // width)
    ):
        raise ValueError("Incompatible block scale layout")
    previous = (
        torch.exp2(old.float() - 127) if old.dtype == torch.uint8 else old.float()
    )
    if not previous.isfinite().all() or (previous <= 0).any():
        raise ValueError("Invalid block scale")
    return previous


def supported(weight, grid):
    if not isinstance(grid, (list, tuple)) or len(grid) != 2:
        return False
    old, width = grid
    if type(width) is not int or not torch.is_tensor(old) or old.device != weight.device:
        return False
    try:
        _previous(weight, old, width)
    except ValueError:
        return False
    return True


def scales(weight, old, width):
    previous = _previous(weight, old, width)
    peak = weight.float().reshape(len(weight), -1, width).abs().amax(-1)
    # Compare to the actual FP8 limit first. Rounding a required scale to
    # a power of two can otherwise enlarge a perfectly usable source scale.
    mantissa, exponent = torch.frexp(peak)
    # 448 = 0.875 * 2**9. Compare mantissas to avoid underflow near E8M0 zero.
    needed = torch.exp2((exponent - 9 + (mantissa > 0.875).int()).float())
    return torch.where(peak > 448 * previous, needed, previous)


def encode(values, old):
    if old.dtype == torch.uint8:
        codes = values.log2() + 127
        if (codes > 254).any():
            raise ValueError("Block scale overflow")
        return codes.byte()
    encoded = values.to(old.dtype)
    if not encoded.isfinite().all():
        raise ValueError("Block scale overflow")
    return encoded


def deploy(weight, target, old, width, basis):
    scale = scales(target, old, width)

    def rounded(x):
        groups = x.view(*scale.shape, width)
        codes = (groups / scale[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
        return (codes.float() * scale[..., None]).reshape_as(x).to(weight.dtype)

    nearest = rounded(target)
    stats = {
        "expanded_blocks": int(
            (encode(scale, old).view(torch.uint8) != old.resolve_neg().contiguous().view(torch.uint8))
            .reshape(*scale.shape, -1)
            .any(-1)
            .sum()
        )
    }
    if basis is None:
        return nearest, stats
    q = torch.linalg.qr(basis.float(), mode="reduced").Q
    error = q.T @ (target - nearest.float())
    # Correct the error only where it improves the actual quantized projection.
    candidate = rounded(torch.addmm(target, q, error))
    corrected = q.T @ (target - candidate.float())
    use = corrected.norm(dim=0) < error.norm(dim=0)
    result = torch.where(use, candidate, nearest)
    stats["corrected_columns"] = int(use.sum())
    return result, stats
