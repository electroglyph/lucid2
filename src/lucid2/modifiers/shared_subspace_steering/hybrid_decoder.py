# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Text path for hybrid attention and recurrent decoders with wide residuals."""

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

# Bound temporary projections without splitting the writer hooks or sampled batch.
PREFILL_TOKENS = 4096


def layout(config):
    pattern = config["hybrid_layer_pattern"]
    if len(pattern) != config["n_layers"] or config["n_kv_heads"] != 1:
        raise ValueError("Unsupported hybrid decoder layer layout")
    if not config["converted"]["PackMxfp4RoutedExperts"]:
        raise ValueError("Expected native packed MXFP4 routed experts")
    blocks = []
    for i, kind in enumerate(pattern):
        if kind in "M*":
            blocks.append((i, kind, None))
        elif kind in "-E" and blocks and blocks[-1][2] is None:
            index, mixer, _ = blocks[-1]
            blocks[-1] = index, mixer, kind
        else:
            raise ValueError(f"Invalid sublayer {kind} at {i}")
    return blocks


def linear(weight, key):
    layer = nn.Linear(weight.size(1), weight.size(0), bias=False, device="meta")
    layer.weight = nn.Parameter(weight, requires_grad=False)
    layer.native_key = key
    return layer


def norm(x, weight, eps):
    if weight is None:
        return F.rms_norm(x, (x.size(-1),), eps=eps)
    return F.rms_norm(x.float(), (x.size(-1),), weight.float(), eps).to(weight.dtype)


def causal_conv1d_update(hidden_states, conv_state, weight, bias=None, activation=None):
    # The first slot is discarded on every step, as in the HF cache.
    window = torch.cat((conv_state[..., 1:], hidden_states), -1)
    conv_state.copy_(window)
    out = F.conv1d(window, weight[:, None], bias, groups=window.size(1))
    return F.silu(out) if activation == "silu" else out


def selection_mask(top, length):
    return torch.zeros(
        *top.shape[:2], length, device=top.device, dtype=torch.bool
    ).scatter_(-1, top, True)


def combine_routes(values, weights):
    return (
        (values.view(*weights.shape, -1).float() * weights[..., None]).sum(1).to(values)
    )


class Connection(nn.Module):
    def __init__(self, read, prefix, max_forget):
        super().__init__()
        self.read = read(prefix + ".reader.read_logit").float().sigmoid()
        writer = prefix + ".writer."
        self.mix = 2 * read(writer + "write_logit").float().sigmoid()
        logits = read(writer + "discount.retention_logit").float()
        self.keep = 1 - max_forget * (-logits).sigmoid()

    def collapse(self, streams):
        return self.read.to(streams) @ streams

    def forward(self, streams, delta, next_keep=None):
        result = (
            streams.float() * self.keep[:, None]
            + delta.float().unsqueeze(-2) * self.mix[:, None]
        )
        # S³ observes the block exit, after the FFN retention step.
        mix = self.mix if next_keep is None else self.mix * next_keep
        return mix.expand(*delta.shape[:2], -1), result.to(streams.dtype)


class Mixer(nn.Module):
    def __init__(self, config, kind, prefix, read):
        super().__init__()
        self.config, self.kind = config, kind

        def get(name):
            return read(prefix + name)

        for key in ("wq", "wk", "wv", "wo"):
            setattr(self, key, linear(get(key + ".weight"), prefix + key + ".weight"))
        if kind == "M":
            self.convolution = torch.cat([get(k + "_conv1d.weight") for k in "qkv"])
            self.rate = -get("decay.A_log").float().exp()
            self.bias = get("decay.dt_bias").float()
            self.beta = get("w_beta.weight")
            self.decay = get("w_decay.weight")
            self.gate = get("wo_gate.weight")
            self.output_norm = get("o_norm.weight")
        else:
            self.index = {
                name: get("indexer." + name)
                for name in (
                    "wk.weight",
                    "wq_b.weight",
                    "weights_proj.weight",
                    "q_input_norm.weight",
                    "q_input_norm.bias",
                    "k_norm.weight",
                    "k_norm.bias",
                )
            }

    @property
    def o_proj(self):
        return self.wo

    def forward(self, x, mask, cache):
        mix = self.recurrent if self.kind == "M" else self.sparse
        batch, length = x.shape[:2]
        step = max(1, PREFILL_TOKENS // batch)
        if self.kind != "M":
            # Cap the batch x queries x keys mask and indexer workspace too.
            step = min(step, max(1, 2**22 // (batch * mask.size(1))))
        if length <= step:
            return self.wo(mix(x, mask, cache))
        end = mask.size(1) - length
        outputs = []
        for part in x.split(step, dim=1):
            end += part.size(1)
            outputs.append(mix(part, mask[:, :end], cache))
        return self.wo(torch.cat(outputs, dim=1))

    @property
    def recurrent_value(self):
        return self.wv if self.kind == "M" else None

    def recurrent(self, x, mask, cache):
        g = self.config["gdp"]
        h, p = g["n_v_heads"], g["num_householder"]
        kdim, vdim = g["qk_head_dim"], g["v_head_dim"]
        batch, length = x.shape[:2]
        values = [self.wq(x), self.wk(x), self.wv(x)]
        width = self.convolution.size(1)
        valid = mask[:, -length:]
        z = torch.cat(values, -1).transpose(1, 2) * valid[:, None]
        history = cache.get("conv")
        if history is not None and length == 1 and not torch.is_grad_enabled():
            conv = causal_conv1d_update(z, history, self.convolution, activation="silu")
        else:
            z = (
                F.pad(z, (width - 1, 0))
                if history is None
                else torch.cat((history[..., 1:], z), 2)
            )
            cache["conv"] = z[..., -width:].clone(memory_format=torch.contiguous_format)
            conv = F.silu(F.conv1d(z, self.convolution[:, None], groups=z.size(1)))
        q, k, v = conv.transpose(1, 2).split([a.size(-1) for a in values], -1)

        def unit(t):
            return t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6)

        q = unit(q.float().view(batch, length, h, kdim)) * kdim**-0.5
        k = unit(k.float().view(batch, length, h, p, kdim))
        v = v.float().view(batch, length, h, p, vdim)
        beta = F.linear(x, self.beta).float().view(batch, length, h, p).sigmoid()
        decay = (
            self.rate * F.softplus(F.linear(x, self.decay).float() + self.bias)
        ).exp()
        capture = getattr(self, "capture_writes", None)
        if capture is not None:
            # Padding is masked before convolution. Preserve the exact keys
            # and gates used by both the reference and CUDA recurrences.
            capture(x * valid[..., None], values[2] * valid[..., None], k, beta, decay)
        state = cache.get("state")
        if state is None:
            state = q.new_zeros(batch, h, vdim, kdim)
        if state.shape != (batch, h, vdim, kdim) or state.device != q.device:
            raise ValueError("Invalid recurrent cache layout")
        result = None
        if (
            q.is_cuda and vdim % 16 == 0 and kdim.bit_count() == 1
            and state.is_contiguous() and not state.is_neg()
            and all(t.dtype == torch.float32 and t.numel() < 2**31
                    for t in (q, k, v, beta, decay, state))
            and not (torch.is_grad_enabled() and any(
                t.requires_grad for t in (q, k, v, beta, decay, state)
            ))
        ):
            try:
                from .recurrent import recurrent
                from triton.errors import TritonError
            except (ImportError, OSError):
                pass
            else:
                with torch.cuda.device(q.device):
                    try:
                        result = recurrent(q, k, v, beta, decay, state)
                    except TritonError:
                        # Compilation and resource errors precede the in-place launch.
                        pass
        if result is None:
            outputs = []
            for t in range(length):
                state = state * decay[:, t, :, None, None]
                for j in range(p):
                    key = k[:, t, :, j, :, None]
                    error = v[:, t, :, j] - (state @ key).squeeze(-1)
                    state = state + (error * beta[:, t, :, j, None]).unsqueeze(
                        -1
                    ) * key.transpose(-2, -1)
                outputs.append((state @ q[:, t, :, :, None]).squeeze(-1))
            result = torch.stack(outputs, 1)
        cache["state"] = state
        gate = F.silu(F.linear(x, self.gate).float()).view(batch, length, h, vdim)
        out = result * gate
        out = norm(out, None, self.config["norm_eps"])
        return (out.flatten(2) * self.output_norm.float()).to(x.dtype)

    def sparse(self, x, mask, cache):
        b, n, _ = x.shape
        d = self.config["head_dim"]
        cfg, weights = self.config["dsa"], self.index

        def append(name, current):
            if name in cache:
                current = torch.cat((cache[name], current), 1)
            cache[name] = current
            return current

        def normalize(z, name):
            return F.layer_norm(
                z.float(),
                (z.size(-1),),
                weights[name + ".weight"].float(),
                weights[name + ".bias"].float(),
                cfg["norm_eps"],
            ).to(x.dtype)

        q = self.wq(x).view(b, n, -1, d).transpose(1, 2)
        k = append("key", self.wk(x))
        v = append("value", self.wv(x))
        idx = append("index", normalize(F.linear(x, weights["wk.weight"]), "k_norm"))
        length = k.size(1)
        allowed = mask[:, None, :] & torch.ones(
            (n, length), dtype=torch.bool, device=x.device
        ).tril(length - n)
        if length > cfg["topk"]:
            query = normalize(x, "q_input_norm")
            query = (
                F.linear(query, weights["wq_b.weight"])
                .float()
                .view(b, n, cfg["n_heads"], -1)
            )
            importance = (
                F.linear(x, weights["weights_proj.weight"]).float()
                * (query.size(-1) * cfg["n_heads"]) ** -0.5
            )
            scores = (
                (query @ idx.float()[:, None].transpose(-1, -2)).relu()
                * importance[..., None]
            ).sum(2)
            # ReLU can tie many keys at zero. Future padding must not break ties.
            top = scores.masked_fill(~allowed, -torch.inf).argsort(
                dim=-1, descending=True, stable=True
            )[..., : cfg["topk"]]
            allowed = allowed & selection_mask(top, length)
        out = F.scaled_dot_product_attention(
            q,
            k[:, None].expand(-1, q.size(1), -1, -1),
            v[:, None].expand(-1, q.size(1), -1, -1),
            attn_mask=allowed[:, None],
        )
        return out.transpose(1, 2).reshape(b, n, -1)


def unpack(weight, scale, lut):
    digits = torch.stack((weight & 15, weight >> 4), dim=-1).long()
    return (
        lut[digits].reshape(*scale.shape, 32)
        * torch.exp2(scale.float() - 127)[..., None]
    ).flatten(-2)


class FeedForward(nn.Module):
    def __init__(self, config, kind, prefix, read):
        super().__init__()
        self.clamp = config["squared_relu_tanh_clamp_scale"]
        self.routed = kind == "E"
        shared = prefix + ("shared_experts." if self.routed else "ffn.ffn.")
        self.up = linear(read(shared + "w1.weight"), shared + "w1.weight")
        self.down_proj = linear(read(shared + "w2.weight"), shared + "w2.weight")
        if not self.routed:
            return
        self.eps = config["norm_eps"]
        self.cfg = config["moe"]
        self.reader = read(prefix + "shortcut_moe_reader.read_logit").float().sigmoid()
        self.pre_norm = read(prefix + "shortcut_moe_pre_norm.weight")
        self.gate = read(prefix + "gate.weight").float()
        self.bias = read(prefix + "router_biases").float()
        self.down = read(prefix + "routed_expert_down_proj.weight")
        self.post_norm = read(prefix + "routed_expert_norm.weight")
        key = prefix + "routed_expert_up_proj.weight"
        self.routed_output = linear(read(key), key)
        values = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
        self.lut = self.gate.new_tensor(values + [-v for v in values])
        self.experts = []
        inputs = self.down.size(0)
        for key in ("w1", "w2"):
            parts = []
            for suffix in ("weight", "weight_scale"):

                def tensor(i, key=key, suffix=suffix):
                    return read(f"{prefix}experts.{i}.{key}.{suffix}")

                first = tensor(0)
                columns = inputs // (2 if suffix == "weight" else 32)
                if (
                    not inputs or inputs % 32 or first.ndim != 2
                    or not first.size(0) or first.size(1) != columns
                    or (parts and first.size(0) != parts[0].size(1))
                    or (key == "w2" and first.size(0) != self.down.size(0))
                ):
                    raise ValueError(f"Invalid packed expert layout for {key}.{suffix}")
                group = first.new_empty(self.cfg["num_experts"], *first.shape)
                group[0] = first
                for i in range(1, len(group)):
                    value = tensor(i)
                    if value.shape != first.shape or value.dtype != first.dtype:
                        raise ValueError(f"Inconsistent expert {i} layout for {key}.{suffix}")
                    group[i] = value
                parts.append(group)
            inputs = parts[0].size(1)
            self.experts.append(parts)

    def activate(self, x):
        return (
            (self.clamp * torch.tanh(x.float() / self.clamp))
            .relu()
            .square()
            .to(x.dtype)
        )

    def forward(self, x, before):
        step = max(1, PREFILL_TOKENS // x.size(0))
        if x.size(1) <= step:
            shared = self.down_proj(self.activate(self.up(x)))
        else:
            parts = [self.activate(self.up(part)) for part in x.split(step, dim=1)]
            shared = self.down_proj(torch.cat(parts, dim=1))
            del parts
        if not self.routed:
            return shared
        hidden = norm(self.reader.to(before) @ before, self.pre_norm, self.eps)
        hidden = hidden.flatten(0, 1)
        # Keep expert workspaces bounded, but expose one batch-shaped input
        # to S³'s projection hooks, even across prefill chunk boundaries.
        latent = hidden.new_empty(len(hidden), self.down.size(0))
        for start in range(0, len(hidden), PREFILL_TOKENS):
            end = start + PREFILL_TOKENS
            latent[start:end] = self.route(hidden[start:end])
        return shared.add_(self.routed_output(latent.view(*x.shape[:2], -1)))

    def _packed_route(self, z, ids):
        # The Triton projection has no backward and reads flat, complete tiles.
        if (
            not z.is_cuda or z.dtype != torch.bfloat16
            or (torch.is_grad_enabled() and z.requires_grad)
            or not ids.numel() or len(self.bias) + ids.numel() // 16 > 65535
            or any(w.size(1) % 64 for w, _ in self.experts)
            or any(
                t.device != z.device or t.dtype != torch.uint8
                or not t.is_contiguous() or t.is_neg()
                for pair in self.experts for t in pair
            )
        ):
            return None
        try:
            from .mxfp4 import project, routing
            from triton.errors import TritonError
        except (ImportError, OSError):
            return None
        with torch.cuda.device(z.device):
            if not torch.cuda.is_bf16_supported():
                return None
            route = routing(ids, len(self.bias))
            try:
                h = project(z, *self.experts[0], route, ids.size(1))
                return project(self.activate(h), *self.experts[1], route, 1)
            except TritonError:
                return None

    def route(self, hidden):
        scores = F.linear(hidden.float(), self.gate).sigmoid()
        top = self.cfg["num_experts_per_tok"]
        ids = (scores + self.bias).topk(top).indices
        mix = F.normalize(scores.gather(1, ids), p=1, dim=1) * self.cfg["routed_scale"]
        z = F.linear(hidden, self.down)
        y = self._packed_route(z, ids)
        if y is None:
            y = z.new_empty(len(z) * top, z.size(-1))
            for e in ids.unique().tolist():
                loc = (ids.flatten() == e).nonzero().flatten()
                w1, w2 = [unpack(w[e], s[e], self.lut).to(z) for w, s in self.experts]
                y[loc] = F.linear(self.activate(F.linear(z[loc // top], w1)), w2)
        return norm(combine_routes(y, mix), self.post_norm, self.eps)


class Block(nn.Module):
    def __init__(self, config, spec, read):
        super().__init__()
        i, mixer, ffn = spec
        self.eps = config["norm_eps"]
        forget = config["residual"]["wide_residual"]["retention"]["max_forget"]
        prefix = f"layers.{i}."
        self.attention = Mixer(config, mixer, prefix + "attention.", read)
        self.attn_hc = Connection(read, prefix + "attention_connection", forget)
        self.anorm = read(prefix + "attention_norm.weight")
        self.mlp = None
        if ffn:
            if ffn == "-":
                prefix = f"layers.{i + 1}."
            self.mlp_hc = Connection(read, prefix + "ffn_connection", forget)
            self.fnorm = read(prefix + "ffn_norm.weight")
            self.mlp = FeedForward(config, ffn, prefix, read)

    @property
    def self_attn(self):
        return self.attention

    @property
    def s3_no_ffn(self):
        return self.mlp is None

    def s3_stream_retention(self):
        """Diagonal carry from block input to exit with branch updates fixed."""
        keep = self.attn_hc.keep
        return keep if self.mlp is None else keep * self.mlp_hc.keep

    def forward(self, streams, mask, cache):
        x = norm(self.attn_hc.collapse(streams), self.anorm, self.eps)
        update = self.attention(x, mask, cache)
        keep = self.mlp_hc.keep if self.mlp is not None else None
        _, mid = self.attn_hc(streams, update, keep)
        if self.mlp is None:
            return mid
        x = norm(self.mlp_hc.collapse(mid), self.fnorm, self.eps)
        _, result = self.mlp_hc(mid, self.mlp(x, streams))
        return result


class Backbone(nn.Module):
    def __init__(self, config, read):
        super().__init__()
        self.embedding = read("tok_embeddings.weight")
        self.layers = nn.ModuleList(
            Block(config, spec, read) for spec in layout(config)
        )
        self.readout = read("wide_residual_readout.read_logit").float().sigmoid()
        self.final = read("norm.weight")
        self.eps = config["norm_eps"]

    def forward(self, input_ids, attention_mask=None, cache=None, use_cache=False):
        if use_cache and cache is None:
            cache = [{} for _ in self.layers]
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        streams = F.embedding(input_ids, self.embedding).unsqueeze(-2)
        streams = streams.expand(-1, -1, len(self.readout), -1)
        for i, layer in enumerate(self.layers):
            streams = layer(
                streams, attention_mask.bool(), {} if cache is None else cache[i]
            )
        hidden = norm(self.readout.to(streams) @ streams, self.final, self.eps)
        return SimpleNamespace(last_hidden_state=hidden, cache=cache)


class OutputProjection(nn.Module):
    """Keep the native BF16 table while returning unrounded FP32 logits."""

    def __init__(self, weight, fp32):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.fp32 = fp32

    def forward(self, x):
        if not self.fp32:
            return F.linear(x, self.weight)
        if x.is_cuda and x.dtype == torch.bfloat16:
            logits = torch.mm(
                x.reshape(-1, x.size(-1)), self.weight.T, out_dtype=torch.float32
            )
            return logits.view(*x.shape[:-1], -1)
        return F.linear(x.float(), self.weight.float())


class DecoderConfig(SimpleNamespace):
    def to_dict(self):
        return vars(self).copy()


class Decoder(nn.Module):
    s3_native_adapter = True

    def __init__(self, config, read):
        super().__init__()
        self.model = Backbone(config, read)
        self.lm_head = OutputProjection(
            read("output.weight"), config.get("unemb_logits_in_fp32", False)
        )
        self.device = self.lm_head.weight.device
        self.config = DecoderConfig(
            hc_count=len(self.model.readout), num_hidden_layers=len(self.model.layers)
        )

    def forward(self, input_ids, attention_mask, cache=None):
        hidden = self.model(input_ids, attention_mask, cache).last_hidden_state
        return self.lm_head(hidden[:, -1]).float()
