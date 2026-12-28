# SPDX-License-Identifier: Apache-2.0
"""Portable Triton unpack and Walsh-Hadamard rotation for aligned weight tiles."""

import torch
import triton
import triton.language as tl


@triton.jit
def _decode(
    Q,
    G,
    S,
    R,
    D,
    OUT,
    start,
    width: tl.constexpr,
    bits: tl.constexpr,
    X=None,
    B: tl.constexpr = 1,
    WIDE: tl.constexpr = False,
):
    i = tl.arange(0, 512)
    tile = tl.program_id(0)
    if WIDE:
        tile = tile.to(tl.int64)
    pos = tile * 512 + i
    col = pos % width
    if bits == 0:
        j = start + pos
        byte = tl.load(Q + j // 5).to(tl.int32)
        rem = j % 5
        # ceil(2**16 / 3**rem) gives the exact integer quotient for
        # every byte. Avoid a variable integer division per weight.
        reciprocal = tl.where(
            rem < 2,
            tl.where(rem == 0, 65536, 21846),
            tl.where(rem == 2, 7282, tl.where(rem == 3, 2428, 810)),
        )
        trit = ((byte * reciprocal) >> 16) % 3 - 1
        group = tl.load(G + pos // 64).to(tl.int32)
        idx = (group >> (2 * ((pos // 16) % 4))) & 3
        gain = tl.where(
            idx < 2, tl.where(idx == 0, 0.62, 0.86), tl.where(idx == 2, 1.12, 1.48)
        )
        level = tl.load(S + pos // 128).to(tl.float32)
        scale = tl.exp2((level - 128.0) / 24.0) * tl.load(R + pos // width).to(
            tl.float32
        )
        x = trit.to(tl.float32) * gain * scale
    else:
        if bits == 3:
            # Eight codes occupy three bytes. Read the complete group so
            # the last code never needs a byte beyond the end of the row.
            base = Q + (pos // 8) * 3
            word = (
                tl.load(base).to(tl.int32)
                | (tl.load(base + 1).to(tl.int32) << 8)
                | (tl.load(base + 2).to(tl.int32) << 16)
            )
            code = ((word >> (3 * (pos % 8))) & 7).to(tl.float32) - 3.5
        elif bits == 4:
            byte = tl.load(Q + pos // 2).to(tl.int32)
            code = ((byte >> (4 * (pos % 2))) & 15).to(tl.float32) - 7.5
        else:
            code = tl.load(Q + pos).to(tl.float32)
        x = code * tl.load(S + pos // 64).to(tl.float32)
    for stage in tl.static_range(9):
        # Move the butterfly axis to the innermost dimension for split/join.
        pair = tl.permute(tl.reshape(x, (256 >> stage, 2, 1 << stage)), (0, 2, 1))
        a, b = tl.split(pair)
        x = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (512,))
    y = (x * 0.04419417382415922) * tl.load(D + col).to(tl.float32)
    if X is None:
        tl.store(OUT + pos, y)
    else:
        # Accumulate one partial dot product per rotation tile. Cast weights
        # exactly as in the expanded BF16 path before applying the input.
        # Reuse the same rotated tile for each input vector.
        for row in tl.static_range(B):
            inputs = tl.load(X + row * width + col).to(tl.float32)
            partial = tl.sum(inputs * y.to(tl.bfloat16).to(tl.float32), 0)
            tl.store(OUT + row * tl.num_programs(0) + tl.program_id(0), partial)


def _packed_args(q, g, s, r, d, offset, bits):
    if bits not in (0, 3, 4, 8):
        raise ValueError("Unsupported rotated weight bit width")
    width = d.numel()
    rows = len(s)
    count = rows * width
    values = (q, g, s, r, d)
    if (
        not count
        or d.ndim != 1
        or width % 512
        or not q.is_cuda
        or any(t.device != q.device for t in values if t is not None)
        or q.dtype != (torch.int8 if bits == 8 else torch.uint8)
        or s.numel() != count // (64 if bits else 128)
    ):
        raise ValueError("Invalid rotated weight tile")
    if bits:
        if offset or q.numel() != count * bits // 8:
            raise ValueError("Invalid packed table size or offset")
    elif (
        offset < 0
        or offset + count > 5 * q.numel()
        or g is None
        or g.numel() != count // 64
        or r is None
        or r.numel() != rows
    ):
        raise ValueError("Invalid packed ternary tile")
    # Triton receives pointers without PyTorch view flags or strides.
    return tuple(
        t.resolve_neg().contiguous() if t is not None else None for t in values
    )


def decode(q, g, s, r, d, offset, bits):
    args = _packed_args(q, g, s, r, d, offset, bits)
    out = torch.empty((len(s), len(d)), device=q.device, dtype=torch.bfloat16)
    with torch.cuda.device(q.device):
        _decode[(out.numel() // 512,)](
            *args,
            out,
            offset,
            len(d),
            bits,
            WIDE=offset + out.numel() > 2**31,
            num_warps=1 if torch.version.hip else 2,
        )
    return out


def matvec(x, q, g, s, r, d, bits):
    """Small decode batches avoid writing and rereading expanded matrices."""
    args = _packed_args(q, g, s, r, d, 0, bits)
    if x.device != q.device or not x.numel() or x.shape[-1] != len(d):
        raise ValueError("Incompatible rotated product input")
    batch = x.numel() // len(d)
    partials = torch.empty(
        (batch, len(s), len(d) // 512), device=x.device, dtype=torch.float32
    )
    with torch.cuda.device(x.device):
        _decode[(partials.numel() // batch,)](
            *args,
            partials,
            0,
            len(d),
            bits,
            x.resolve_neg().contiguous(),
            batch,
            WIDE=len(s) * len(d) > 2**31,
            num_warps=4,
        )
    return partials.sum(-1).to(x.dtype).view(*x.shape[:-1], len(s))


@triton.jit
def _store_product(P, Bias, Y, count, width, stride, BLOCK: tl.constexpr):
    pos = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = pos < count
    col = pos % width
    values = tl.load(P + pos, mask=valid, other=0.0)
    if Bias is not None:
        values += tl.load(Bias + col, mask=valid, other=0.0).to(tl.float32)
    tl.store(Y + (pos // width) * stride + col, values, mask=valid)


def store_product(part, bias, output, start):
    """Round once and scatter an FP32 product into its final BF16 columns."""
    if (
        not output.is_cuda
        or not output.is_contiguous()
        or output.is_neg()
        or output.dtype != torch.bfloat16
        or part.device != output.device
        or part.dtype != torch.float32
        or part.shape[:-1] != output.shape[:-1]
        or start < 0
        or start + part.size(-1) > output.size(-1)
        or (bias is not None and (
            bias.device != output.device or bias.shape != (part.size(-1),)
        ))
    ):
        raise ValueError("Invalid rotated product destination or bias")
    count = part.numel()
    if not count:
        return
    with torch.cuda.device(output.device):
        _store_product[(triton.cdiv(count, 512),)](
            part.resolve_neg().contiguous(),
            bias.resolve_neg().contiguous() if bias is not None else None,
            output[..., start:],
            count,
            part.size(-1),
            output.size(-1),
            BLOCK=512,
        )
