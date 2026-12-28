# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Bonsai trainer adapter for frozen ternary output projections."""

import hashlib
import shutil
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from importlib import import_module
from itertools import zip_longest

import torch

from lucid2.search.manifest import TEMPERATURE, TOP_P
from . import PACKED_LIMITS, adaptive_ptq, block_projection, packed_projection
from .engine import Prompt, Session
from .geometry import balanced_amounts, shared_targets, window_amounts, writer_geometry
from .targets import render_prefill_texts


def _edit_codec(blocks, device):
    if (
        device.type != "cuda"
        or blocks.ndim != 3
        or blocks.shape[-1] not in (28, 54)
        or not blocks.size
        or blocks.dtype != "uint8"
        or min(blocks.strides) < 0
    ):
        return None
    try:
        return import_module(".ptq_kernels", __package__)
    except ImportError:
        return None


def writer_names(index, interval):
    attention = "attn_output" if (index + 1) % interval == 0 else "ssm_out"
    return [f"blk.{index}.{name}.weight" for name in (attention, "ffn_down")]


class _Writer:
    """Expose the norm of the frozen projection without retaining a dense model."""

    def __init__(self, matrix):
        self.examples = self.probes = None
        self.matrix = matrix
        self.out_features = matrix.rows


def _sample_probs(logits, truncate, chunk):
    """Bound the sort workspace without changing the multinomial draw."""
    start = 0
    while start < len(logits):
        rows = logits[start:start + chunk]
        try:
            probs = truncate(None, rows).softmax(-1)
        except torch.OutOfMemoryError:
            if len(rows) == 1:
                raise
            chunk = len(rows) // 2
            continue
        if len(rows) == len(logits):
            return probs, chunk
        rows.copy_(probs)
        del probs
        start += len(rows)
    return logits, chunk


class _Bonsai:
    def __init__(self, settings, model, tokenizer):
        self.settings, self.model, self.tokenizer = settings, model, tokenizer
        self.writers = {
            i: _Writer(block.attn_output if block.full else block.ssm_out)
            for i, block in enumerate(model.layers)
        }
        self.tokens = {}
        self.template_options = {}
        self.branches = {(i, 0): w for i, w in self.writers.items()}
        for i, layer in enumerate(model.layers):
            matrix = getattr(layer, "ffn_down", None)
            if (
                matrix is not None
                and hasattr(matrix, "packed")
                and hasattr(matrix, "rotate")
            ):
                self.branches[i, 1] = _Writer(matrix)

        matrices = [w.matrix for w in self.branches.values()]
        if len({id(m) for m in matrices}) != len(matrices):
            raise ValueError("Shared packed writer")
        for (i, j), writer in self.branches.items():
            tensor = getattr(writer.matrix, "tensor", None)
            if tensor is not None:
                name = writer_names(
                    i, model.source.meta["qwen35.full_attention_interval"]
                )[j]
                if tensor.name != name:
                    raise ValueError("Packed writer does not match source tensor")

    # The calibration backbone consumes a single unpadded prompt.
    batch_size = 1

    def batch(self, prompts):
        return {"input_ids": torch.stack(self.sequences(prompts))}

    def get_layers(self):
        return self.model.layers

    def sequences(self, prompts):
        import torch

        rows = []
        for p in prompts:
            key = p.system, p.user
            if key not in self.tokens:
                (text,) = render_prefill_texts(
                    self.tokenizer, [p.user], p.system, **self.template_options
                )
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

    @torch.no_grad()
    def first_token_logits(self, prompts):
        # Calibration needs trainer hooks. KL needs the generation arithmetic.
        from .ptq_decode import Decoder

        return Decoder(self.model).forward(self.sequences(prompts))

    @torch.no_grad()
    def teacher_logits(self, row, tokens):
        import torch
        from bonsai_trainer.graph import rms

        ids = self.sequences([row])[0]
        if ids.is_cuda:
            from .ptq_decode import Decoder

            decoder = Decoder(self.model)
            outputs = [decoder.forward([ids])]
            for token in tokens[:-1].to(ids).unbind():
                outputs.append(decoder.forward([token.view(1)]))
            return torch.cat(outputs)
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
        backbone = self.model._backbone
        if len(rows) == 1:
            hidden = backbone(ids.flatten(), positions)
        else:
            from inspect import signature

            if "batch" not in signature(backbone).parameters:
                # Older trainers have no recurrent sequence boundary argument.
                return torch.cat([self.get_logits([p]) for p in prompts])
            hidden = backbone(ids.flatten(), positions, batch=len(rows))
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

    @torch.no_grad()
    def continuation_inputs(self, prompts, length, stops):
        """Observe unrotated attention and recurrent inputs on greedy decode steps."""
        from .ptq_decode import Decoder

        sites = {id(w.matrix): i for i, w in self.writers.items()}
        saved = {i: [] for i in self.writers}

        class Capture(Decoder):
            active = None

            def linear(self, matrix, x, *, rotated=False):
                i = sites.get(id(matrix))
                if i is not None and self.active is not None:
                    if rotated or x.ndim != 3 or x.shape[:2] != (len(self.active), 1):
                        raise ValueError("Misaligned packed continuation input")
                    saved[i].append(x[:, 0][self.active].float().cpu())
                return super().linear(matrix, x, rotated=rotated)

        size = min(8, self.settings.batch_size or 1)
        for start in range(0, len(prompts), size):
            decoder = Capture(self.model)
            logits = decoder.forward(self.sequences(prompts[start:start + size]))
            done = torch.zeros(len(logits), device=logits.device, dtype=torch.bool)
            stop = torch.tensor(stops, device=logits.device, dtype=torch.long)
            for _ in range(length):
                token = logits.argmax(-1)
                done |= torch.isin(token, stop)
                if done.all():
                    break
                decoder.active = ~done
                logits = decoder.forward(token[:, None].unbind())
        return {i: torch.cat(parts) for i, parts in saved.items() if parts}

    def generate(self, prompts, *, max_new_tokens, do_sample, temperature, top_p, progress=None):
        import torch
        from torch.nn.utils.rnn import pad_sequence
        from transformers import BatchEncoding, TopPLogitsWarper

        from .ptq_decode import Decoder

        if isinstance(prompts, BatchEncoding):
            # Preserve the caller's padded prefix for slicing the returned tokens.
            ids = prompts.input_ids
            mask = prompts.get("attention_mask")
            if ids.ndim != 2 or not ids.numel():
                raise ValueError("Expected nonempty packed input rows")
            if mask is None:
                rows = list(ids.unbind())
            else:
                if (
                    mask.shape != ids.shape or mask.device != ids.device
                    or not ((mask == 0) | (mask == 1)).all()
                    or not mask.bool().any(dim=1).all()
                ):
                    raise ValueError("Invalid packed attention mask")
                rows = [row[valid] for row, valid in zip(ids, mask.bool(), strict=True)]
        else:
            rows = self.sequences(prompts)
            ids = pad_sequence(
                rows, batch_first=True, padding_value=self.tokenizer.pad_token_id
            )
        decoder = Decoder(self.model)
        truncate = TopPLogitsWarper(top_p)
        sort_rows = len(rows)
        top_k = getattr(self.settings, "top_k", 0)
        if top_k:
            from transformers import TopKLogitsWarper

            shortlist = TopKLogitsWarper(top_k)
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
                logits = logits / temperature
                if top_k:
                    logits = shortlist(None, logits)
                probs, sort_rows = _sample_probs(logits, truncate, sort_rows)
                token = torch.multinomial(probs, 1).flatten()
                del probs
            else:
                token = logits.argmax(-1)
            del logits
            token = token.masked_fill(done, self.tokenizer.pad_token_id)
            generated.append(token)
            if progress is not None:
                progress.put(token)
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
            if (
                writes
                and (i, 1) in getattr(model, "branches", {})
                and getattr(model.settings, "joint_writers", True)
            ):

                def ffn_hook(module, args, output, i=i):
                    tensors[f"ffn.{i}"] = select(args[0])

                hooks.callback(
                    model.branches[i, 1].matrix.register_forward_hook(ffn_hook).remove
                )
            hooks.callback(
                model.model.layers[i].register_forward_hook(block_hook).remove
            )
        yield


def export(source, changes, path):
    """Expose only a completely verified GGUF, including on interrupted writes."""
    from pathlib import Path
    from tempfile import TemporaryDirectory

    if path.exists() or path.resolve() == source.path:
        raise FileExistsError(path)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        result = _write_gguf(source, changes, staged)
        staged.rename(path)
        return result


def _write_gguf(source, changes, path):
    from lucid2.edit.gguf_blocks import GGMLType
    from bonsai_trainer.gguf import GGUF
    from bonsai_trainer.persistence import _check_immutable

    meta = source.meta
    allowed = {
        name
        for i in range(meta["qwen35.block_count"] - meta["qwen35.nextn_predict_layers"])
        for name in writer_names(i, meta["qwen35.full_attention_interval"])
    }
    if not changes or set(changes) - allowed:
        raise ValueError("Expected only backbone output projections")
    shutil.copyfile(source.path, path)
    spans = []
    with path.open("r+b") as stream:
        for name, data in changes.items():
            tensor = source.tensors[name]
            if (
                tensor.kind not in (GGMLType.PTQ1_0, GGMLType.TQ1_0)
                or data.shape != source.blocks(tensor).shape
                or data.dtype != torch.uint8
            ):
                raise ValueError(f"Invalid ternary payload for {name}")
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
    methods = (*packed_projection.methods(RIDGES, row_hybrid=True, native=True), "nearest")
    if n < 3:
        # Only probe-driven selection needs an independent validation split.
        needs_probes = {*packed_projection.selectors(RIDGES), "response_hybrid"}
        return tuple(method for method in methods if method not in needs_probes)
    return methods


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
    writer,
    codes,
    scales,
    delta,
    method,
    seed,
    carry=None,
    *,
    selected=None,
    cap=PACKED_LIMITS[0],
):
    """Fit the packed representation on calibration rows only."""
    base = codes * scales[..., None]
    stock_norm = base.norm()
    limit = stock_norm * cap
    if selected and method in packed_projection.selectors(RIDGES):
        # Replay the recorded candidate through the selector's own packing
        # path. Standalone stochastic uses a different displacement cap.
        if selected not in (*RIDGES, "stochastic", "hybrid"):
            raise ValueError("Invalid recorded packed projection")
        q, d, stats = packed_projection.project(
            writer,
            base,
            scales,
            delta,
            None,
            None,
            selected,
            RIDGES,
            cap,
            seed,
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
            writer,
            base,
            scales,
            delta,
            None,
            None,
            method,
            RIDGES,
            cap,
            seed,
        )
    # Preserve invisible trits, including any noncanonical stock encoding.
    d = torch.where(scales == 0, scales.half(), d)
    q = torch.where((d == 0)[..., None], codes, q)
    actual = q * d.float()[..., None] - base
    norm = actual.norm()
    stats["deployed_relative_norm"] = float(norm / stock_norm.clamp_min(1e-12))
    if not actual.isfinite().all() or norm > limit * (1 + 1e-5):
        raise ValueError("Invalid deployed PTQ displacement")
    if method == "block_carry":
        x = writer.matrix.rotate(writer.examples.to(base.device))
        n = len(x) // 2
        residual = -(actual.flatten(1) @ x.T)
        residual[:, n:] += (delta.flatten(1) @ x[n:].mean(0))[:, None]
        carry = residual if carry is None else residual + carry
    return q, d, stats, carry


def _mode_capture(local, writers, rows, *, trace, trace_split):
    planes = defaultdict(list)
    for row in rows:
        indices = local.last_indices(local.sequences([row]))
        values = {}
        with trace_layers(local, indices, values, writes=False):
            local.get_logits([row])
        for i in writers:
            planes[i].append(values[f"residual.{i}"].float())
    result = {i: torch.cat(parts) for i, parts in planes.items()}
    trace.extend(
        (i, x[:trace_split].mean(0), x[trace_split:].mean(0)) for i, x in result.items()
    )
    return (result,)


def _combine_blocks(stock, anchor, donor, gain, *, cap=PACKED_LIMITS[0]):
    """Add in rotated weight coordinates and refit the changed ternary blocks."""
    from bonsai_trainer.codec import pack, unpack
    from .composition import GainTooLarge

    def decode(blocks):
        q, d = unpack(blocks.numpy())
        return torch.from_numpy(q).float(), torch.from_numpy(d.copy()).float()

    result = anchor.clone()
    target_changed = False
    norm = displacement = 0.0
    for start in range(0, len(stock), 128):
        rows = slice(start, start + 128)
        q, d = decode(stock[rows])
        base = q * d[..., None]
        norm += float(base.square().sum())
        a, scale = decode(anchor[rows])
        b, units = decode(donor[rows])
        left = a * scale[..., None]
        target = left + gain * (b * units[..., None] - base)
        target_changed = target_changed or not torch.equal(target, left)
        # Keep the anchor's trits when fitting a scale is sufficient.
        # Compare against the nearest trits on that same grid.
        nearest = (target / scale.clamp_min(1e-30)[..., None]).round().clamp(-1, 1)
        best = left
        codes, scales = a, scale
        error = (left - target).square().sum(-1)
        for candidate in (a, nearest):
            fitted = (
                ((candidate * target).sum(-1) / candidate.square().sum(-1).clamp_min(1))
                .clamp_min(0)
                .half()
                .float()
            )
            actual = candidate * fitted[..., None]
            loss = (actual - target).square().sum(-1)
            take = (loss < error) & (d > 0) & (fitted > 0)
            error = torch.where(take, loss, error)
            best = torch.where(take[..., None], actual, best)
            codes = torch.where(take[..., None], candidate, codes)
            scales = torch.where(take, fitted, scales)
        displacement += float((best - base).square().sum())
        payload = torch.from_numpy(
            pack(codes.to(torch.int8).numpy(), scales.half().numpy())
        )
        unchanged = (codes == a).all(-1)
        payload[..., :-2] = torch.where(
            unchanged[..., None], anchor[rows][..., :-2], payload[..., :-2]
        )
        result[rows] = torch.where(
            (unchanged & (scales == scale))[..., None], anchor[rows], payload
        )
    if displacement > norm * (cap * (1 + 1e-5)) ** 2:
        if not target_changed:
            from .projection import IneligibleFit

            raise IneligibleFit("PTQ anchor alone exceeds the displacement limit")
        raise GainTooLarge("Combined PTQ projection exceeds the displacement limit")
    return result


class PackedSession(Session):
    packed_limits = PACKED_LIMITS
    supports_composition = True

    def _changes_digest(self):
        # A disjoint composition can deploy exactly the same bytes as one
        # wider window. Both paths must hash the same sequence of tensors.
        interval = self.local.model.source.meta["qwen35.full_attention_interval"]
        sites = {writer_names(i, interval)[j]: (i, j) for i, j in self.local.branches}
        names = sorted(self.changes, key=sites.__getitem__)
        digest = hashlib.sha256()
        for name in names:
            digest.update(name.encode())
            digest.update(self.changes[name].numpy())
        return digest.hexdigest()

    def capture_composition(self):
        interval = self.local.model.source.meta["qwen35.full_attention_interval"]
        matrices = {
            writer_names(i, interval)[j]: writer.matrix
            for (i, j), writer in self.local.branches.items()
        }
        donor = self.changes.copy()
        donor_limits = {
            name: self.writer_stats.get(name, {}).get("packed_limit", PACKED_LIMITS[0])
            for name in donor
        }

        def merge(gain):
            changed = False
            for name, payload in donor.items():
                matrix = matrices[name]
                stock = self.original.get(matrix, matrix.packed)
                # Nonresident matrices read immutable blocks from the GGUF
                # when their packed override is None. Preserve that sentinel.
                if stock is None:
                    source = self.local.model.source
                    raw = torch.from_numpy(source.blocks(source.tensors[name]).copy())
                else:
                    raw = stock.cpu()
                current = self.changes.get(name)
                if current is None and gain == 1:
                    updated = payload
                else:
                    updated = _combine_blocks(
                        raw, raw if current is None else current, payload, gain,
                        cap=max(donor_limits[name], self.writer_stats.get(name, {}).get(
                            "packed_limit", PACKED_LIMITS[0]
                        ))
                    )
                if torch.equal(updated, raw if current is None else current):
                    continue
                changed = True
                if torch.equal(updated, raw):
                    matrix.packed = stock
                    self.original.pop(matrix, None)
                    self.changes.pop(name, None)
                else:
                    self.original[matrix] = stock
                    matrix.packed = updated.to(matrix.signs.device)
                    self.changes[name] = updated
            if not changed or not self.changes:
                return ""
            self.writer_stats["composition"] = {
                "changed_writers": len(self.changes),
                "writers": sorted(self.changes),
                "layers": sorted({int(name.split(".")[1]) for name in self.changes}),
                "donor_writers": len(donor),
                "gain": gain,
            }
            return self._changes_digest()

        return merge

    measured_regression = True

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
                if f"ffn.{i}" in trace:
                    x[i, 1].append(trace[f"ffn.{i}"].float())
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
        for site, writer in local.branches.items():
            if site not in self.x:
                continue
            x = self.x[site]
            ref, target = x[:count], x[len(good) : len(good) + count]
            writer.examples = torch.cat([ref[: count - k], target[: count - k]])
            writer.probes = torch.cat([ref[count - k :], target[count - k :]])
        from .joint import calibrate

        self.trace = [(i, self.g[i].mean(0), self.b[i].mean(0)) for i in self.writers]
        groups = defaultdict(list)
        for (i, j), writer in sorted(local.branches.items()):
            if (i, j) in self.x:
                groups[i].append(writer.matrix)
        calibrate(self, rows, _mode_capture, writers=groups)
        if getattr(local.settings, "sparrow", False):
            from .sparrow import measured_sites

            measured = measured_sites(self, groups)
            self.sparrow_sites = tuple(i for i in self.writes if (i, 0) in measured)
            self.sparrow_matrices = {i: self.writers[i].matrix for i in self.sparrow_sites}
        # The packed joint fit only needs the split examples and probes.
        self.x = {site: x for site, x in self.x.items() if site[1] == 0}
        self.discover()

    @staticmethod
    @torch.no_grad()
    def generate_loaded(local, prompts, seed):
        size = local.settings.batch_size
        rows = [Prompt(local.settings.system_prompt, t) for t in prompts]
        from .local import decode_batch
        from lucid2.progress import generation_batches

        replies = []
        local.lengths = []
        with torch.random.fork_rng():
            for start in generation_batches(len(rows), size):
                torch.manual_seed((seed + start) % (2**64))
                batch, tokens = local.generate(
                    rows[start : start + size],
                    max_new_tokens=local.settings.max_tokens,
                    do_sample=True,
                    temperature=getattr(local.settings, "temperature", TEMPERATURE),
                    top_p=getattr(local.settings, "top_p", TOP_P),
                )
                generated = tokens[:, batch["input_ids"].shape[1] :]
                stops = (local.tokenizer.pad_token_id, local.tokenizer.eos_token_id)
                replies.extend(decode_batch(local, generated, stops))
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
        # Both components must use stock inputs before either is deployed.
        for window in windows:
            cap = window.get("packed_limit", PACKED_LIMITS[0])
            if type(cap) not in (float, int) or cap not in PACKED_LIMITS:
                raise ValueError("Invalid packed displacement limit")
            protection = window.get("continuation_protection", 0.)
            if type(protection) not in (int, float) or not 0 <= protection <= 1:
                raise ValueError("Invalid packed continuation protection")
            if protection and window.get("projection") == "attention_redirect":
                raise ValueError("Attention redirection bypasses regression")
            if window is not p:
                self._prepare_continuations(window)
        self.projection_stats = {}
        for window in windows:
            before = len(self.changes)
            if "_encoded_projections" in p:
                window = dict(window, _encoded_projections=p["_encoded_projections"])
            self._edit_window(window)
            if len(self.changes) == before:
                self.restore()
                return ""
        return self._changes_digest()

    def _edit_window(self, p):
        from bonsai_trainer.codec import pack, unpack

        cap = p.get("packed_limit", PACKED_LIMITS[0])
        method = p.get("projection", "stochastic")
        adaptive = None
        joint = p.get("fit") in ("joint", "oblique")
        token_fit = p.get("fit") == "sparrow"
        if token_fit:
            from . import sparrow

            prepared = sparrow.prepare(self, p, {})
        if joint or token_fit:
            if method not in projection_methods(min(len(self.good), len(self.bad))):
                raise ValueError("Unsupported joint packed projection")
        elif method in adaptive_ptq.METHODS:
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
        amounts = {} if joint or token_fit else window_amounts(p)
        source = self.local.model.source

        def decode(i, j=0):
            matrix = (self.local.branches[i, j] if joint else self.writers[i]).matrix
            name = writer_names(i, source.meta["qwen35.full_attention_interval"])[j]
            blocks = source.blocks(source.tensors[name])
            device = matrix.signs.device
            kernels = _edit_codec(blocks, device)
            if kernels is not None:
                # Always decode stock, even when a resident buffer is available.
                stock = torch.tensor(blocks, device=device)
                codes, scale = kernels.edit_unpack(stock)
                return matrix, name, stock, device, codes, scale, kernels
            codes, scales = unpack(blocks)
            codes = torch.from_numpy(codes).to(device).float()
            scale = torch.from_numpy(scales.copy()).to(device).float()
            return matrix, name, blocks, device, codes, scale, None

        sites = sorted(p["writers"]) if adaptive else p["writers"]
        metrics = {}
        if (
            not joint
            and p.get("normalize")
            and method != "attention_redirect"
            and not (adaptive and adaptive.recorded)
        ):
            # Measure on fit rows only. Never retain a decoded window of weights.
            def measure(i):
                fit = adaptive.fit if adaptive else self
                x = self.x[i, 0]
                if adaptive:
                    x = x[adaptive.train]
                axes, coeff, _ = fit.regression(
                    i,
                    x,
                    adaptive.t if adaptive else t,
                    adaptive.basis if adaptive else basis,
                    p,
                )
                _, _, _, _, codes, scales, _ = decode(i)
                norm = (codes * scales[..., None]).norm().cpu()
                return writer_geometry(axes, coeff, norm, x[len(fit.good) :], fit.b[i])

            metrics = {i: measure(i) for i, _ in sites}
            amounts = balanced_amounts(amounts, metrics)
        if method == "adaptive_budget" and not adaptive.recorded:

            def pilot(i):
                _, name, _, _, codes, scale, _ = decode(i)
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
            matrix, name, blocks, device, codes, scale, kernels = decode(i, j)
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
                if not torch.isfinite(updated).all() or relative > cap * (1 + 1e-5):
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
                details = {}
                if token_fit:
                    writer = self.writers[i]
                    writer.adaptive_guards = None
                    writer.preservation = "balanced"
                    # Inputs were captured before the matrix's own rotation.
                    weight = (codes * scale[..., None]).flatten(1)
                    try:
                        fit_basis, coeff, details = sparrow.projection(prepared, i, weight, p["strength"])
                    except sparrow.InactiveWriter as exc:
                        self.writer_stats[name] = {"skipped": str(exc), "site": [i, j]}
                        del weight
                        continue
                    rotated = matrix.rotate(coeff)
                    amount = 1.0
                    del weight
                elif joint:
                    from .joint import projection
                    from .projection import IneligibleFit

                    writer = self.local.branches[i, j]
                    writer.adaptive_guards = None
                    writer.preservation = "balanced"
                    # Left projection commutes with the packed input rotation.
                    weight = (codes * scale[..., None]).flatten(1)
                    try:
                        fit_basis, rotated, details = projection(self, i, j, weight, p)
                        if p["fit"] == "oblique" or p.get("input_protection"):
                            from .oblique import fit, protect

                            # Examples are reference then target. Leave independent
                            # probes for the packed projection selector.
                            n = len(writer.examples) // 2
                            refs = matrix.rotate(writer.examples[:n].to(device)).float()
                            if p["fit"] == "oblique":
                                fit_basis, rotated = fit(
                                    refs, weight, fit_basis, rotated, p
                                )
                            else:
                                rotated = protect(refs, rotated, p)
                        del weight
                    except IneligibleFit as exc:
                        if p["basis"] != "local":
                            raise
                        self.writer_stats[name] = {"skipped": str(exc), "site": [i, j]}
                        continue
                    amount = 1.0
                else:
                    writer = self.writers[i]
                    fit_basis, coeff, writer.adaptive_guards = self.regression(
                        i, self.x[i, j], t, basis, p
                    )
                    writer.preservation = p.get("preservation", "balanced")
                    if protection := p.get("continuation_protection"):
                        # Keep zero-change examples in the scale solve as well.
                        guards = self._continuations[i] * protection**0.5
                        if writer.adaptive_guards is not None:
                            guards = torch.cat((writer.adaptive_guards, guards))
                        writer.adaptive_guards = guards
                        writer.preservation = "adaptive"
                    rotated = matrix.rotate(coeff.to(device))
                    amount = amounts[i]
                change = (fit_basis.to(device) @ rotated).view_as(codes) * amount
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
                    cap=cap,
                )
                self.projection_stats[name] = stats["selected"]
                self.writer_stats[name] = {
                    **details,
                    "requested": p["strength"] if joint or token_fit else amounts[i],
                    "rank": details.get("rank", fit_basis.shape[1]),
                    "deployed_relative_norm": stats["deployed_relative_norm"],
                }
            if p.get("fit") == "oblique":
                deployed = rounded * updated.float()[..., None] - codes * scale[..., None]
                drift = refs @ deployed.flatten(1).T
                self.writer_stats[name]["deployed_reference_rms"] = float(
                    drift.square().mean().sqrt()
                )
                del deployed
            self.writer_stats[name]["packed_limit"] = cap
            self.writer_stats[name].update(metrics.get(i, {}))
            if torch.equal(codes, rounded) and torch.equal(updated, scale):
                self.writer_stats[name].update(skipped="Unchanged after rounding", site=[i, j])
                continue
            same = (rounded == codes).all(-1)
            if kernels is not None:
                deployed = kernels.edit_pack(blocks, rounded, updated, same)
                packed = deployed.cpu()
            else:
                trits = rounded.cpu().to(torch.int8).numpy()
                payload = pack(trits, updated.cpu().numpy())
                mask = same.cpu().numpy()
                payload[..., :-2][mask] = blocks[..., :-2][mask]
                packed = torch.from_numpy(payload)
                deployed = packed.to(device)
            self.original[matrix] = matrix.packed
            matrix.packed = deployed
            self.changes[name] = packed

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
    from bonsai_trainer import BonsaiForCausalLM, gguf, graph
    from bonsai_trainer.gguf import GGUF

    if not torch.cuda.is_available():
        raise ValueError("Bonsai requires CUDA")
    try:
        source = GGUF(path)
    except ValueError as exc:
        if not hasattr(gguf, "TQ1_0"):
            raise ValueError(f"{exc}. For TQ1_0 install bonsai-ptq-trainer >= 0.7.1") from exc
        raise
    if source.meta.get("general.architecture") != "qwen35":
        raise ValueError("Unsupported GGUF architecture")
    if hasattr(gguf, "TQ1_0") and not hasattr(graph, "normalize_recurrent") and any(
        t.kind == gguf.TQ1_0 for t in source.tensors.values()
    ):
        raise ImportError("TQ1_0 requires bonsai-ptq-trainer >= 0.7.1")
    model, tok = BonsaiForCausalLM.from_ptq1_gguf(
        source, device="cuda", precision="bfloat16"
    )
    return _Bonsai(settings, model.eval(), tok)
