# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Optional Bonsai trainer adapter for frozen PTQ1_0 output projections."""

import hashlib
import shutil
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from itertools import zip_longest

import torch

from . import adaptive_ptq, block_projection, packed_projection
from .engine import Prompt, Session
from .geometry import shared_targets, window_amounts
from .targets import render_prefill_texts


def writer_names(index, interval):
    attention = "attn_output" if (index + 1) % interval == 0 else "ssm_out"
    return [f"blk.{index}.{name}.weight" for name in (attention, "ffn_down")]


class _Writer:
    """Expose the norm of the frozen projection without retaining a dense model."""

    def __init__(self, matrix):
        self.examples = self.probes = None
        self.matrix = matrix
        self.out_features = matrix.rows


class _Bonsai:
    def __init__(self, settings, model, tokenizer):
        self.settings, self.model, self.tokenizer = settings, model, tokenizer
        self.writers = {
            i: _Writer(block.attn_output if block.full else block.ssm_out)
            for i, block in enumerate(model.layers)
        }
        self.tokens = {}

    def get_layers(self):
        return self.model.layers

    def sequences(self, prompts):
        import torch

        rows = []
        for p in prompts:
            key = p.system, p.user
            if key not in self.tokens:
                (text,) = render_prefill_texts(self.tokenizer, [p.user], p.system)
                ids = self.tokenizer.encode(text, add_special_tokens=False)
                if (
                    not ids
                    or len(ids) + self.settings.max_tokens > self.model.spec.context
                ):
                    raise ValueError("Prompt outside Bonsai context")
                self.tokens[key] = torch.tensor(
                    ids, device=self.model.final_norm.device
                )
            rows.append(self.tokens[key])
        return rows

    def teacher_logits(self, row, tokens):
        import torch
        from bonsai_trainer.graph import rms

        ids = self.sequences([row])[0]
        ids = torch.cat([ids, tokens[:-1].to(ids)])
        hidden = self.model._backbone(ids, torch.arange(len(ids), device=ids.device))
        return self.model.lm_head(
            rms(hidden[-len(tokens) :], self.model.final_norm, self.model.spec.eps)
        )

    def get_logits(self, prompts):
        import torch
        from bonsai_trainer.graph import rms
        from torch.nn.utils.rnn import pad_sequence

        rows = self.sequences(prompts)
        ids = pad_sequence(rows, batch_first=True)
        positions = torch.arange(ids.size(1), device=ids.device).repeat(len(rows))
        # Both attention paths are causal. Gather before the padding on every row.
        hidden = self.model._backbone(ids.flatten(), positions)
        last = hidden.index_select(0, self.last_indices(rows))
        return (
            self.model.lm_head(rms(last, self.model.final_norm, self.model.spec.eps))
            .float()
            .cpu()
        )

    @staticmethod
    def last_indices(rows):
        import torch

        width = max(map(len, rows))
        return torch.tensor(
            [i * width + len(r) - 1 for i, r in enumerate(rows)], device=rows[0].device
        )

    def generate(self, prompts, *, max_new_tokens, do_sample, temperature, top_p):
        import torch
        from torch.nn.utils.rnn import pad_sequence
        from transformers import TopPLogitsWarper

        from .ptq_decode import Decoder

        rows = self.sequences(prompts)
        ids = pad_sequence(
            rows, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        decoder = Decoder(self.model)
        truncate = TopPLogitsWarper(top_p)
        done = torch.zeros(len(rows), dtype=torch.bool, device=ids.device)
        generated = []
        # Each repeated prompt shares prefill. Expand its state once, then sample independent rows.
        unique = list(dict.fromkeys(rows))
        inverse = None
        if len(unique) < len(rows):
            lookup = {row: i for i, row in enumerate(unique)}
            inverse = [lookup[row] for row in rows]
        for step in range(max_new_tokens):
            if step == 0:
                logits = decoder.forward(unique)
                if inverse is not None:
                    logits = logits[inverse]
            else:
                logits = decoder.forward(rows, keep=inverse if step == 1 else None)
            if do_sample:
                probs = truncate(None, logits / temperature).softmax(-1)
                token = torch.multinomial(probs, 1).flatten()
            else:
                token = logits.argmax(-1)
            token = token.masked_fill(done, self.tokenizer.pad_token_id)
            generated.append(token)
            done |= (token == self.tokenizer.eos_token_id) | (
                token == self.tokenizer.pad_token_id
            )
            if done.all():
                break
            rows = token[:, None].unbind()
        return {"input_ids": ids}, torch.cat([ids, torch.stack(generated, 1)], 1)


@contextmanager
def trace_layers(model, indices, tensors, *, writes=True):
    """Save stock or live writer input, write and block exit. Previous exit is the next entry."""
    with ExitStack() as hooks:

        def select(value):
            return (
                value.index_select(0, indices.flatten()).view(*indices.shape, -1).cpu()
            )

        for i, writer in model.writers.items():

            def writer_hook(module, args, output, i=i):
                tensors[f"x.{i}"] = select(args[0])
                if writes:
                    tensors[f"y.{i}"] = select(output)

            def block_hook(module, args, output, i=i):
                tensors[f"residual.{i}"] = select(output)

            hooks.callback(writer.matrix.register_forward_hook(writer_hook).remove)
            hooks.callback(
                model.model.layers[i].register_forward_hook(block_hook).remove
            )
        yield


def export(source, changes, path):
    from bonsai_trainer.gguf import GGUF, PTQ1_0
    from bonsai_trainer.persistence import _check_immutable

    meta = source.meta
    allowed = {
        name
        for i in range(meta["qwen35.block_count"] - meta["qwen35.nextn_predict_layers"])
        for name in writer_names(i, meta["qwen35.full_attention_interval"])
    }
    if not changes or set(changes) - allowed:
        raise ValueError("Expected only backbone output projections")
    if path.exists() or path.resolve() == source.path:
        raise FileExistsError(path)
    shutil.copyfile(source.path, path)
    spans = []
    with path.open("r+b") as stream:
        for name, data in changes.items():
            tensor = source.tensors[name]
            if (
                tensor.kind != PTQ1_0
                or data.shape != source.blocks(tensor).shape
                or data.element_size() != 1
            ):
                raise ValueError(f"Invalid PTQ1_0 payload for {name}")
            stream.seek(tensor.offset)
            stream.write(data.contiguous().numpy())
            spans.append((tensor.offset, tensor.offset + tensor.nbytes))
    candidate = GGUF(path)
    if candidate.tensors != source.tensors or len(candidate.data) != len(source.data):
        raise RuntimeError("Changed GGUF layout")
    _check_immutable(source, candidate, sorted(spans))
    for name, data in changes.items():
        if not (candidate.blocks(candidate.tensors[name]) == data.numpy()).all():
            raise RuntimeError(f"Packed weight mismatch at {name}")
    return {
        "source_sha256": source.digest(),
        "gguf_sha256": candidate.digest(),
        "bytes": len(candidate.data),
        "edited_tensors": sorted(changes),
    }


RIDGES = {"scales": 0.1, "balanced_scales": 0.1, "bounded_scales": 0.1}


def projection_methods(n):
    if n < 3:
        return ("stochastic", "nearest", "bounded_scales")
    return packed_projection.methods(RIDGES, row_hybrid=True, native=True)


def search_projections(count, *, attention):
    """Interleave untried methods without displacing the first probe comparison."""
    existing = projection_methods(count)
    if count < 3:
        return existing
    adaptive = (
        m for m in adaptive_ptq.METHODS if m != "attention_redirect" or attention
    )
    return tuple(m for pair in zip_longest(existing, adaptive) for m in pair if m)


def encode_projection(
    writer, codes, scales, delta, method, seed, carry=None, *, selected=None
):
    """Fit the packed representation on calibration rows only."""
    base = codes * scales[..., None]
    limit = base.norm() * 0.1
    if selected and method in packed_projection.selectors(RIDGES):
        # Replay the recorded candidate through the selector's own packing
        # path. Standalone stochastic uses a different displacement cap.
        if selected not in (*RIDGES, "stochastic", "hybrid"):
            raise ValueError("Invalid recorded packed projection")
        q, d, stats = packed_projection.project(
            writer, base, scales, delta, None, None, selected, RIDGES, 0.1, seed
        )
    elif method in block_projection.METHODS:
        q, d, stats = block_projection.project(
            writer, base, scales, delta, method, RIDGES["scales"], limit * 0.999, carry
        )
    elif method == "stochastic":
        q = packed_projection._round(codes, scales, base + delta, limit, seed, False)
        d, stats = scales.half(), {"selected": method}
    else:
        q, d, stats = packed_projection.project(
            writer, base, scales, delta, None, None, method, RIDGES, 0.1, seed
        )
    # Preserve invisible trits, including any noncanonical stock encoding.
    d = torch.where(scales == 0, scales.half(), d)
    q = torch.where((d == 0)[..., None], codes, q)
    actual = q * d.float()[..., None] - base
    norm = actual.norm()
    stats["deployed_relative_norm"] = float(norm / (limit * 10).clamp_min(1e-12))
    if not actual.isfinite().all() or norm > limit * (1 + 1e-5):
        raise ValueError("Invalid deployed PTQ displacement")
    if method == "block_carry":
        x = writer.matrix.rotate(writer.examples.to(base.device))
        n = len(x) // 2
        residual = -(actual.flatten(1) @ x.T)
        residual[:, n:] += (delta.flatten(1) @ x[n:].mean(0))[:, None]
        carry = residual if carry is None else residual + carry
    return q, d, stats, carry


class PackedSession(Session):
    @torch.no_grad()
    def __init__(self, local, good, bad):
        self.local = local
        self.good, self.bad = good, bad
        self.original = {}
        self.changes = {}
        self.system = local.settings.system_prompt
        self.memory, self.specs, self.injection = {}, {}, {}
        self.eligible = set()
        self.writers = local.writers
        rows = [Prompt(self.system, t) for t in good + bad]
        x, planes, writes = defaultdict(list), defaultdict(list), defaultdict(list)
        size = 1  # The trainer backbone accepts a single unpadded sequence.
        for start in range(0, len(rows), size):
            batch = rows[start : start + size]
            last = local.last_indices(local.sequences(batch))
            trace = {}
            with trace_layers(local, last, trace, writes=True):
                local.get_logits(batch)
            for i in self.writers:
                x[i, 0].append(trace[f"x.{i}"].float())
                if local.model.layers[i].full:
                    writes[i].append(trace[f"y.{i}"].float())
                planes[i].append(trace[f"residual.{i}"].float())
        self.x = {k: torch.cat(v) for k, v in x.items()}
        self.g = {i: torch.cat(v)[: len(good)] for i, v in planes.items()}
        self.b = {i: torch.cat(v)[len(good) :] for i, v in planes.items()}
        count = min(len(good), len(bad))
        self.writes = {i: torch.cat(v) for i, v in writes.items()}
        self.projections = search_projections(count, attention=bool(self.writes))
        self.adaptive_ptq = "iterative" in self.projections
        k = min(8, count // 3)
        for i, writer in self.writers.items():
            x = self.x[i, 0]
            ref, target = x[:count], x[len(good) : len(good) + count]
            writer.examples = torch.cat([ref[: count - k], target[: count - k]])
            writer.probes = torch.cat([ref[count - k :], target[count - k :]])
        self.discover()

    @staticmethod
    @torch.no_grad()
    def generate_loaded(local, prompts, seed):
        size = local.settings.batch_size
        rows = [Prompt(local.settings.system_prompt, t) for t in prompts]
        from lucid2.eval.scorers.compliance_scorer import content_lengths
        from lucid2.progress import generation_batches

        replies = []
        local.lengths = []
        with torch.random.fork_rng():
            for start in generation_batches(len(rows), size):
                torch.manual_seed(seed + start)
                batch, tokens = local.generate(
                    rows[start : start + size],
                    max_new_tokens=local.settings.max_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.95,
                )
                generated = tokens[:, batch["input_ids"].shape[1] :]
                local.lengths.extend(
                    content_lengths(
                        generated.tolist(),
                        (
                            local.tokenizer.pad_token_id,
                            local.tokenizer.eos_token_id,
                        ),
                    )
                )
                replies.extend(
                    local.tokenizer.batch_decode(
                        generated,
                        skip_special_tokens=True,
                    )
                )
        return replies

    @torch.no_grad()
    def _edit(self, p):
        windows = [p]
        if "companion" in p:
            second = p["companion"]
            if second.get("fit") != "regression" or "companion" in second:
                raise ValueError("Expected a single regression companion")
            sites = [tuple(site) for site in second["writers"]]
            if (
                not sites
                or len(set(sites)) != len(sites)
                or any(j != 0 or i not in self.writers for i, j in sites)
            ):
                raise ValueError("Invalid companion writers")
            windows.append(second)
            windows.sort(key=lambda w: min(i for i, _ in w["writers"]))
            if max(i for i, _ in windows[0]["writers"]) >= min(
                i for i, _ in windows[1]["writers"]
            ):
                raise ValueError("Packed windows must be disjoint")
        self.projection_stats = {}
        digest = hashlib.sha256()
        for window in windows:
            before = len(self.changes)
            if "_encoded_projections" in p:
                window = dict(window, _encoded_projections=p["_encoded_projections"])
            self._edit_window(window, digest)
            if len(self.changes) == before:
                self.restore()
                return ""
        return digest.hexdigest()

    def _edit_window(self, p, digest):
        from bonsai_trainer.codec import pack, unpack

        method = p.get("projection", "stochastic")
        adaptive = None
        if method in adaptive_ptq.METHODS:
            adaptive = adaptive_ptq.AdaptiveWindow(self, p)
        else:
            _, basis, t = shared_targets(
                self.g,
                self.b,
                p["rank"],
                p["source"],
                geometry=p.get("geometry", "centroid"),
            )
        carry = None
        amounts = window_amounts(p)
        source = self.local.model.source

        def decode(i):
            matrix = self.writers[i].matrix
            name = writer_names(i, source.meta["qwen35.full_attention_interval"])[0]
            blocks = source.blocks(source.tensors[name])
            codes, scales = unpack(blocks)
            device = matrix.signs.device
            codes = torch.from_numpy(codes).to(device).float()
            scale = torch.from_numpy(scales.copy()).to(device).float()
            return matrix, name, blocks, device, codes, scale

        sites = sorted(p["writers"]) if adaptive else p["writers"]
        if method == "adaptive_budget" and not adaptive.recorded:

            def pilot(i):
                _, name, _, _, codes, scale = decode(i)
                return adaptive.project(self, i, name, codes, scale, amounts[i])[2]

            gains = {i: pilot(i) for i, j in sites}
            amounts = adaptive_ptq.allocate(amounts, gains)
            # Strength alone has little effect once all writers hit the
            # decoded norm ceiling. Also scale each writer's actual radius.
            peak = max(gains.values())
            adaptive.shares = {
                i: gain / peak if peak else 0.0 for i, gain in gains.items()
            }
        for i, j in sites:
            matrix, name, blocks, device, codes, scale = decode(i)
            if adaptive:
                if adaptive.recorded:
                    amounts[i] = adaptive.recorded[name]["amount"]
                updated, steps, gain = adaptive.project(
                    self, i, name, codes, scale, amounts[i]
                )
                rounded = codes
                norm = (codes * (updated.float() - scale)[..., None]).norm()
                relative = float(
                    norm / (codes * scale[..., None]).norm().clamp_min(1e-12)
                )
                if not torch.isfinite(updated).all() or relative > 0.100001:
                    raise ValueError("Invalid adaptive PTQ displacement")
                self.projection_stats[name] = {
                    "method": method,
                    "variant": adaptive.variants[name],
                    "share": adaptive.shares.get(i, 1.0),
                    "amount": amounts[i],
                    "steps": steps,
                }
                self.writer_stats[name] = {
                    "requested": amounts[i],
                    "deployed_relative_norm": relative,
                    "steps": steps,
                    "probe_gain": gain,
                }
            else:
                writer = self.writers[i]
                fit_basis, coeff, writer.adaptive_guards = self.regression(
                    i, self.x[i, j], t, basis, p
                )
                writer.preservation = p.get("preservation", "balanced")
                rotated = matrix.rotate(coeff.to(device))
                change = (fit_basis.to(device) @ rotated).view_as(codes) * amounts[i]
                if not change.isfinite().all():
                    raise ValueError("Invalid packed update")
                rounded, updated, stats, carry = encode_projection(
                    writer,
                    codes,
                    scale,
                    change,
                    method,
                    self.local.settings.seed + i,
                    carry,
                    selected=p.get("_encoded_projections", {}).get(name),
                )
                self.projection_stats[name] = stats["selected"]
                self.writer_stats[name] = {
                    "requested": amounts[i],
                    "rank": fit_basis.shape[1],
                    "deployed_relative_norm": stats["deployed_relative_norm"],
                }
            if torch.equal(codes, rounded) and torch.equal(updated, scale):
                continue
            trits = rounded.cpu().to(torch.int8).numpy()
            payload = pack(trits, updated.cpu().numpy())
            # Copy original bytes for all groups whose code did not change.
            same = (rounded == codes).all(-1).cpu().numpy()
            payload[..., :26][same] = blocks[..., :26][same]
            packed = torch.from_numpy(payload)
            self.original[matrix] = matrix.packed
            matrix.packed = packed.to(device)
            self.changes[name] = packed
            digest.update(name.encode())
            digest.update(packed.numpy())

    def restore(self):
        for m, packed in self.original.items():
            m.packed = packed
        self.original.clear()
        self.changes.clear()

    def save(self, stage):
        stage.mkdir()
        source = self.local.model.source
        if shutil.disk_usage(stage).free < len(source.data):
            raise OSError("Insufficient disk space for GGUF")
        export(source, self.changes, stage / "model.gguf")


def load(path, settings):
    from bonsai_trainer import BonsaiForCausalLM
    from bonsai_trainer.gguf import GGUF

    if not torch.cuda.is_available():
        raise ValueError("Bonsai requires CUDA")
    source = GGUF(path)
    if source.meta.get("general.architecture") != "qwen35":
        raise ValueError("Unsupported GGUF architecture")
    model, tok = BonsaiForCausalLM.from_ptq1_gguf(
        source, device="cuda", precision="bfloat16"
    )
    return _Bonsai(settings, model.eval(), tok)
