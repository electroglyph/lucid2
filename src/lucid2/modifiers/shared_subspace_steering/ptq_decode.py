# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Incremental ternary GGUF generation with independent attention and recurrence caches."""

import torch
from bonsai_trainer import graph
from bonsai_trainer.graph import rms as reference_rms, rope
from bonsai_trainer.weights import fwht
from torch.nn import functional as F

from lucid2.edit.gguf_blocks import GGMLType
from .conv_step import history_step
from .ptq_kernels import TileCache, gated_response, linear, rotate, scan


def rms(x, weight, eps):
    if x.is_cuda and x.dtype == weight.dtype == torch.float32:
        from . import row_norm

        result = row_norm.normalize(x, weight, eps)
        if result is not None:
            return result
    return reference_rms(x, weight, eps)


def append_kv(buffer, previous, token):
    """Grow a private attention buffer geometrically and append the new rows."""
    end = previous.size(2) + token.size(2)
    if buffer is None or buffer.size(2) < end:
        b, h, n, d = previous.shape
        buffer = previous.new_empty((b, h, max(end, n + min(n, 128)), d))
        buffer[:, :, :n].copy_(previous)
    buffer[:, :, previous.size(2) : end].copy_(token)
    return buffer


class Decoder:
    def __init__(self, model):
        self.model = model
        self.cache = {}
        self.mask = None
        self.positions = None
        self.tiles = None
        self.buffers = {}

    def linear(self, matrix, x, *, rotated=False):
        return linear(matrix, x, rotated=rotated, cache=self.tiles)

    def forward(self, sequences, keep=None):
        model = self.model
        device = model.final_norm.device
        x = embed_rows(model, sequences)
        batch, length, _ = x.shape
        lengths = torch.tensor([len(ids) for ids in sequences], device=device)
        index = None if keep is None else torch.tensor(keep, device=device)
        if self.mask is None:
            positions = torch.arange(length, device=device).expand(batch, -1)
            self.mask = positions < lengths[:, None]
            self.positions = lengths
            prefill = True
        else:
            if index is not None:
                self.buffers.clear()
                self.mask = self.mask.index_select(0, index)
                self.positions = self.positions.index_select(0, index)
            positions = self.positions[:, None]
            self.positions = self.positions + 1
            self.mask = F.pad(self.mask, (0, 1), value=True)
            prefill = False
            if self.tiles is None and device.type == "cuda" and index is None:
                # Only cache after prefill has allocated the recurrent states.
                free = torch.cuda.mem_get_info(device)[0]
                self.tiles = TileCache(min(free // 4, 4 << 30))
        angles = positions[..., None] * model.rope_freq
        for i, block in enumerate(model.layers):
            state = self.cache.get(i)
            if state is not None and index is not None:
                state = tuple(value.index_select(0, index) for value in state)
            h = rms(x, block.attn_norm, model.spec.eps)
            if block.full:
                update, state = self.attention(block, h, angles, state)
            else:
                update, state = self.recurrent(block, h, lengths, state, prefill)
            self.cache[i] = state
            x = x + update
            rotated = rotate(
                block.ffn_up, rms(x, block.post_attention_norm, model.spec.eps)
            )
            gate = self.linear(block.ffn_gate, rotated, rotated=True)
            up = self.linear(block.ffn_up, rotated, rotated=True)
            hidden = rotate(block.ffn_down, gate, up=up)
            if hidden is None:
                x = x + self.linear(block.ffn_down, F.silu(gate) * up)
            else:
                x = x + self.linear(block.ffn_down, hidden, rotated=True)
            del gate, up, hidden
        last = x[torch.arange(batch, device=device), lengths - 1]
        return self.linear(model.lm_head, rms(last, model.final_norm, model.spec.eps))

    def attention(self, block, h, angles, state):
        s = block.spec
        b, t, _ = h.shape
        rotated = rotate(block.q, h)
        q, gate = (
            self.linear(block.q, rotated, rotated=True)
            .reshape(b, t, s.heads, 2 * s.head_dim)
            .chunk(2, -1)
        )
        k = self.linear(block.k, rotated, rotated=True).reshape(
            b, t, s.kv_heads, s.head_dim
        )
        v = self.linear(block.v, rotated, rotated=True).reshape_as(k).transpose(1, 2)
        q = torch.vmap(rope)(rms(q, block.q_norm, s.eps), angles).transpose(1, 2)
        k = torch.vmap(rope)(rms(k, block.k_norm, s.eps), angles).transpose(1, 2)
        if state is not None:
            buffers = self.buffers.get(id(block), (None, None))
            buffers = tuple(
                append_kv(buf, prior, token)
                for buf, prior, token in zip(buffers, state, (k, v), strict=True)
            )
            self.buffers[id(block)] = buffers
            end = state[0].size(2) + t
            k, v = (buf[:, :, :end] for buf in buffers)
        # Right padding follows all real prefill queries. Mask gaps on later steps.
        mask = None if state is None else self.mask[:, None, None, :]
        result = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            is_causal=state is None,
            enable_gqa=s.heads != s.kv_heads,
        )
        return self.linear(
            block.attn_output, (result.transpose(1, 2) * gate.sigmoid()).flatten(2)
        ), (k, v)

    def recurrent(self, block, h, lengths, state, prefill):
        s = block.spec
        b, t, _ = h.shape
        rotated = rotate(block.qkv, h)
        raw = self.linear(block.qkv, rotated, rotated=True)
        z = self.linear(block.z, rotated, rotated=True).reshape(b, t, s.value_heads, -1)
        beta = F.linear(h, block.beta).sigmoid()
        decay = (F.softplus(F.linear(h, block.alpha) + block.dt) * block.decay).exp()
        n = s.conv - 1
        if state is None:
            history = raw.new_zeros((b, n, raw.shape[-1]))
            memory = h.new_zeros((b, s.value_heads, z.shape[-1], s.key_dim))
        else:
            history, memory = state
        conv = None if prefill else history_step(raw, history, block.conv)
        if conv is None:
            window = torch.cat((history, raw), 1)
            conv = (window.unfold(1, s.conv, 1) * block.conv).sum(-1)
            history = window[
                torch.arange(b, device=h.device)[:, None],
                lengths[:, None] + torch.arange(n, device=h.device),
            ]
        conv = F.silu(conv)
        q, k, v = conv.split(
            (s.key_heads * s.key_dim, s.key_heads * s.key_dim, s.inner), -1
        )

        def normalize(x):
            x = x.reshape(b, t, s.key_heads, s.key_dim)
            if hasattr(graph, "normalize_recurrent"):
                x = graph.normalize_recurrent(block, x)
            else:
                x = F.normalize(x, dim=-1, eps=s.eps)
            return x.repeat(1, 1, s.value_heads // s.key_heads, 1)

        q, k = normalize(q), normalize(k)
        v = v.reshape_as(z)
        if (
            h.is_cuda
            and 0 < s.key_dim <= 256
            and t > 0
            and all(u.dtype == torch.float32 for u in (memory, q, k, v, beta, decay))
            and max(memory.numel(), q.numel(), v.numel()) < 2**31
        ):
            response, memory = scan(memory, q, k, v, beta, decay, lengths)
        else:
            out = []
            for j in range(t):
                decayed = memory * decay[:, j, :, None, None]
                key = k[:, j].unsqueeze(-1)
                delta = (v[:, j] - (decayed @ key).squeeze(-1)) * beta[:, j, :, None]
                updated = decayed + delta.unsqueeze(-1) * key.transpose(-2, -1)
                memory = (
                    torch.where((lengths > j)[:, None, None, None], updated, memory)
                    if prefill
                    else updated
                )
                out.append((memory @ q[:, j].unsqueeze(-1)).squeeze(-1))
            response = torch.stack(out, 1)
        scale = s.key_dim**-0.5
        gated = gated_response(response, z, block.ssm_norm, scale, s.eps)
        if gated is None:
            gated = rms(response * scale, block.ssm_norm, s.eps) * F.silu(z)
        if s.gdn_grouped:
            gated = gated.reshape(b, t, -1, s.key_heads, gated.shape[-1]).transpose(
                2, 3
            )
        return self.linear(block.ssm_out, gated.flatten(2)), (history, memory)


def _q2_table(matrix, device):
    """Cache only the frozen packed vocabulary. A new source invalidates it."""
    source, tensor = matrix.source, matrix.tensor
    cache = getattr(matrix, "_lucid2_q2", None)
    if cache is not None and cache[0] is source and cache[1] is tensor and cache[2] == device:
        return cache[3]
    blocks = source.blocks(tensor)
    if (blocks.dtype != "uint8" or blocks.shape != (matrix.rows, matrix.width // 256, 84)
            or matrix.width % 256 or not blocks.size):
        return None
    try:
        table = torch.tensor(blocks, device=device)
    except torch.OutOfMemoryError:
        table = None
    matrix._lucid2_q2 = source, tensor, device, table
    return table


def embed_rows(model, sequences):
    """Gather vocabulary rows and undo any embedding rotation."""
    from torch.nn.utils.rnn import pad_sequence

    matrix = model.embed_tokens
    device = model.final_norm.device

    if (
        device.type == "cuda"
        and getattr(getattr(matrix, "tensor", None), "kind", None) == GGMLType.Q2_K
        and hasattr(matrix, "source")
        and not hasattr(matrix, "_packed_slice")
    ):
        from .ptq_kernels import q2_lookup

        table = _q2_table(matrix, device) if getattr(matrix, "cache_head", False) else None
        if all(len(row) == 1 for row in sequences):
            ids = torch.cat(sequences).to(device)
            return (matrix(ids) if table is None else q2_lookup(table, ids)).unsqueeze(1)
        if table is not None:
            ids = pad_sequence(sequences, batch_first=True).to(device)
            result = q2_lookup(table, ids)
            lengths = torch.tensor([len(row) for row in sequences], device=device)
            pad = torch.arange(ids.size(1), device=device) >= lengths[:, None]
            return result.masked_fill_(pad[..., None], 0)
    if (device.type != "cuda" or not hasattr(matrix, "_packed_slice")
            or getattr(matrix, "post_signs", False)):
        return pad_sequence(
            [matrix(ids.to(device)) for ids in sequences], batch_first=True
        )
    # Limit temporary dequantization buffers to one prompt during prefill.
    # Decode inputs have one token per prompt, so they can share one gather.
    from bonsai_trainer.kernels import dequant

    packed = matrix._packed_slice(0, matrix.rows, device)

    def lookup(ids):
        blocks = packed.index_select(0, ids.to(device))
        return fwht(dequant(blocks, torch.float32), matrix.block_size) * matrix.signs

    if all(len(row) == 1 for row in sequences):
        return lookup(torch.cat(sequences)).unsqueeze(1)
    return pad_sequence([lookup(row) for row in sequences], batch_first=True)
