# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Load and export consolidated hybrid decoder models with Tekken tokenization."""

import json
import shutil
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import BatchEncoding, TopKLogitsWarper, TopPLogitsWarper

from .hybrid_decoder import Decoder
from .local import Local
from .tekken import Tokenizer

INDEX = "consolidated.safetensors.index.json"


def load(root):
    mapping = json.loads((root / INDEX).read_text())["weight_map"]
    if any(Path(name).name != name for name in mapping.values()):
        raise ValueError("Invalid consolidated shard path")
    params = json.loads((root / "params.json").read_text())
    tokenizer = Tokenizer(root / "tekken.json")
    with torch.no_grad(), ExitStack() as stack:
        shards = {
            file: stack.enter_context(
                safe_open(root / file, framework="pt", backend="pread")
            )
            for file in set(mapping.values())
        }

        def read(key):
            return shards[mapping[key]].get_tensor(key).to("cuda")

        decoder = Decoder(params, read).eval().requires_grad_(False)
        for module in decoder.modules():
            key = getattr(module, "native_key", None)
            if (
                key
                and (scale := key.removesuffix("weight") + "qscale_weight") in mapping
            ):
                module.s3_grid = (read(scale), params["quantization"]["block_size_in"])
    decoder.source = root
    return decoder, tokenizer


def release(model):
    """Release packed storage even when hooks or tracebacks retain the layers."""
    for layer in model.model.layers:
        # Expert tensors are plain nested lists outside the module state dict.
        if getattr(layer.mlp, "routed", False):
            layer.mlp.experts.clear()
    model.to_empty(device="meta")


class NativeLocal(Local):
    def get_layers(self):
        return self.model.model.layers

    @torch.no_grad()
    def forward_all_tokens(self, rows):
        self.capture_tokens(self.batch(rows))

    def capture_tokens(self, inputs):
        # Native decoding has no use_cache keyword. Omitting cache runs prefill.
        self.model(**inputs)

    def chat_tokens(self, messages, *, generation):
        text = self.tokenizer.apply_chat_template(
            [messages], tokenize=False, add_generation_prompt=generation
        )[0]
        return self.tokenizer(text, return_tensors="pt").input_ids[0]

    def _inputs(self, prompts):
        rows = []
        for p in prompts:
            chat = [
                {"role": "system", "content": p.system},
                {"role": "user", "content": p.user},
            ]
            rows.append(self.chat_tokens(chat, generation=True).to(self.model.device))

        width = max(map(len, rows))
        ids = torch.stack(
            [
                torch.nn.functional.pad(
                    row, (width - len(row), 0), value=self.tokenizer.pad_token_id
                )
                for row in rows
            ]
        )
        lengths = torch.tensor([len(r) for r in rows], device=ids.device)
        mask = torch.arange(ids.size(1), 0, -1, device=ids.device) <= lengths[:, None]
        return BatchEncoding({"input_ids": ids, "attention_mask": mask})

    def batch(self, prompts):
        return self._inputs(prompts)

    def teacher_logits(self, row, tokens):
        batch = self._inputs([row])
        ids = batch.input_ids
        mask = batch.attention_mask
        ids = torch.cat([ids, tokens[:-1].to(ids)[None]], 1)
        mask = torch.cat([mask, mask.new_ones((1, len(tokens) - 1))], 1)
        hidden = self.model.model(ids, attention_mask=mask).last_hidden_state
        return self.model.lm_head(hidden[0, -len(tokens) :])

    def get_logits(self, prompts):
        return self.model(**self._inputs(prompts)).cpu()

    def generate(
        self,
        prompts,
        *,
        max_new_tokens,
        do_sample=False,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        eos=None,
        progress=None,
    ):
        inputs = prompts if isinstance(prompts, BatchEncoding) else self._inputs(prompts)
        ids, mask = inputs.input_ids, inputs.attention_mask
        cache = [{} for _ in self.get_layers()]
        finished = torch.zeros(ids.size(0), dtype=torch.bool, device=ids.device)
        stops = set(eos or ())
        stops.update((self.tokenizer.eos_token_id, self.tokenizer.pad_token_id))
        output = [ids]
        warpers = []
        if top_k:
            warpers.append(TopKLogitsWarper(top_k))
        if top_p < 1:
            warpers.append(TopPLogitsWarper(top_p))
        for _ in range(max_new_tokens):
            logits = self.model(input_ids=ids, attention_mask=mask, cache=cache)
            if do_sample:
                logits = logits / temperature
                for warp in warpers:
                    logits = warp(None, logits)
                ids = torch.multinomial(logits.softmax(-1), 1)
            else:
                ids = logits.argmax(-1, keepdim=True)
            ids[finished] = self.tokenizer.pad_token_id
            output.append(ids)
            if progress is not None:
                progress.put(ids[:, 0])
            for stop in stops:
                finished |= ids[:, 0] == stop
            if finished.all():
                break
            mask = torch.nn.functional.pad(mask, (0, 1), value=True)
        return inputs, torch.cat(output, dim=1)

    def draw(self, prompts, seed, length, *, eos=None, sample=True, progress=None):
        from .fast_decode import accelerated

        kernels = getattr(self, "decode_backends", ())
        with accelerated(kernels), torch.random.fork_rng():
            torch.manual_seed(seed % (2**64))
            batch, tokens = self.generate(
                prompts,
                max_new_tokens=length,
                do_sample=sample,
                temperature=self.temperature if sample else 1.0,
                top_p=self.top_p if sample else 1.0,
                top_k=getattr(self.settings, "top_k", 0) if sample else 0,
                eos=eos,
                progress=progress,
            )
        return tokens[:, batch.input_ids.shape[1] :]

    def save_native(self, stage, snapshots):
        stage.mkdir()
        stage_weights(stage, self.model, snapshots)


def stage_weights(directory, model, snapshots):
    """Patch BF16 masters and their block scales without rewriting packed experts."""
    root, out = model.source, Path(directory)
    mapping = json.loads((root / INDEX).read_text())["weight_map"]
    width = json.loads((root / "params.json").read_text())["quantization"][
        "block_size_in"
    ]
    edits = {}
    for module in model.modules():
        key = getattr(module, "native_key", None)
        if key and module.weight in snapshots:
            data = module.weight.detach().cpu().contiguous()
            if not torch.isfinite(data).all():
                raise ValueError(f"Nonfinite native writer {key}")
            edits[key] = module.weight.detach()
            scale = key.removesuffix("weight") + "qscale_weight"
            if scale in mapping:
                old = snapshots[module.weight].cpu()
                changed = (old != data).view(len(old), -1, width).any(-1)
                with safe_open(root / mapping[scale], framework="pt") as src:
                    from .grid import encode, scales

                    previous = src.get_tensor(scale)
                    edits[scale] = torch.where(
                        changed,
                        encode(scales(data, previous, width), previous),
                        previous,
                    )
    if not snapshots or sum(k.endswith(".weight") for k in edits) != len(snapshots):
        raise ValueError("Could not map all edited projections to consolidated shards")
    for file in (INDEX, "params.json", "tekken.json"):
        shutil.copyfile(root / file, out / file)
    for path in root.glob("LICENSE*"):
        shutil.copyfile(path, out / path.name)
    for file in sorted(set(mapping.values())):
        target = out / file
        shutil.copyfile(root / file, target)
        changed = [k for k in edits if mapping[k] == file]
        if not changed:
            continue
        with (
            target.open("r+b") as stream,
            safe_open(root / file, framework="pt", backend="pread") as src,
        ):
            length = int.from_bytes(stream.read(8), "little")
            header = json.loads(stream.read(length))
            for key in changed:
                tensor = src.get_tensor(key)
                data = edits[key].resolve_neg().cpu().contiguous()
                if tensor.shape != data.shape or tensor.dtype != data.dtype:
                    raise ValueError(f"Native layout changed for {key}")
                stream.seek(8 + length + header[key]["data_offsets"][0])
                stream.write(data.view(torch.uint8).numpy())
        with safe_open(target, framework="pt", backend="pread") as result:
            for key in changed:
                if not torch.equal(result.get_tensor(key), edits[key].cpu()):
                    raise RuntimeError(f"Native export mismatch for {key}")
