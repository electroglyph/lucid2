# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Optional Bonsai trainer adapter for frozen PTQ1_0 output projections."""

import hashlib
import shutil
from collections import defaultdict
from contextlib import ExitStack, contextmanager

import torch

from .engine import Prompt, Session, regression_coefficients
from .geometry import shared_targets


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
                chat = [{"role": "system", "content": p.system}] if p.system else []
                chat.append({"role": "user", "content": p.user})
                text = self.tokenizer.apply_chat_template(
                    chat,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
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


def _round(codes, scales, target, limit, seed, nearest):
    d = scales[..., None]
    fractional = torch.where(d > 0, target / d, codes).clamp(-1, 1)
    lower = fractional.floor()
    gen = torch.Generator(device=codes.device).manual_seed(seed)
    rounded = lower + (
        torch.rand(lower.shape, device=codes.device, generator=gen) < fractional - lower
    )
    if nearest:
        rounded = fractional.round()
    cost = ((rounded - codes) * d).square().flatten()
    if cost.sum() > limit.square():
        # Shuffle only changed trits, never the entire dense FFN matrix.
        flips = cost.nonzero().flatten()
        order = flips[torch.randperm(len(flips), device=codes.device, generator=gen)]
        drop = order[cost[order].cumsum(0) > limit.square()]
        rounded.flatten()[drop] = codes.flatten()[drop]
    return rounded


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
        x, planes = defaultdict(list), defaultdict(list)
        size = 1  # The trainer backbone accepts a single unpadded sequence.
        for start in range(0, len(rows), size):
            batch = rows[start : start + size]
            last = local.last_indices(local.sequences(batch))
            trace = {}
            with trace_layers(local, last, trace, writes=False):
                local.get_logits(batch)
            for i in self.writers:
                x[i, 0].append(trace[f"x.{i}"].float())
                planes[i].append(trace[f"residual.{i}"].float())
        self.x = {k: torch.cat(v) for k, v in x.items()}
        self.g = {i: torch.cat(v)[: len(good)] for i, v in planes.items()}
        self.b = {i: torch.cat(v)[len(good) :] for i, v in planes.items()}
        self.discover()

    @torch.no_grad()
    def generate(self, prompts, seed):
        size = self.local.settings.batch_size
        rows = [Prompt(self.system, t) for t in prompts]
        replies = []
        with torch.random.fork_rng():
            for start in range(0, len(rows), size):
                torch.manual_seed(seed + start)
                batch, tokens = self.local.generate(
                    rows[start : start + size],
                    max_new_tokens=self.local.settings.max_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.95,
                )
                replies.extend(
                    self.local.tokenizer.batch_decode(
                        tokens[:, batch["input_ids"].shape[1] :],
                        skip_special_tokens=True,
                    )
                )
        return replies

    @torch.no_grad()
    def _edit(self, p):
        from bonsai_trainer.codec import pack, unpack

        _, basis, t = shared_targets(self.g, self.b, p["rank"], p["source"])
        digest = hashlib.sha256()
        source = self.local.model.source
        for i, j in p["writers"]:
            matrix = self.writers[i].matrix
            name = writer_names(i, source.meta["qwen35.full_attention_interval"])[0]
            blocks = source.blocks(source.tensors[name])
            codes, scales = unpack(blocks)
            device = matrix.signs.device
            codes = torch.from_numpy(codes).to(device).float()
            scale = torch.from_numpy(scales.copy()).to(device).float()
            coeff = regression_coefficients(self.x[i, j], t, len(self.good), p)
            rotated = matrix.rotate(coeff.to(device))
            change = (basis.to(device) @ rotated).view_as(codes) * (
                p["strength"] / len(p["writers"])
            )
            base = codes * scale[..., None]
            if not change.isfinite().all():
                raise ValueError("Invalid packed update")
            rounded = _round(
                codes,
                scale,
                base + change,
                base.norm() * 0.1,
                self.local.settings.seed + i,
                False,
            )
            if torch.equal(codes, rounded):
                continue
            packed = torch.from_numpy(
                pack(rounded.cpu().to(torch.int8).numpy(), scales)
            )
            self.original[matrix] = matrix.packed
            matrix.packed = packed.to(device)
            self.changes[name] = packed
            digest.update(name.encode())
            digest.update(packed.numpy())
        return digest.hexdigest() if self.changes else ""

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
