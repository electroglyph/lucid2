# SPDX-License-Identifier: Apache-2.0
"""Private SPARROW calibration captures. Generated tokens never enter reports."""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from .local import generation_stops
from .projection import IneligibleFit

DISK_BYTES = 8 << 30


def generated_plan(local, prompts, answers, flags, *, turns=False, limit=None):
    """Keep continuation positions (or the final turn) and their source row IDs."""
    from jinja2 import TemplateError
    from .targets import _chat, render_chat

    sequences = []
    digest = hashlib.sha256()
    for idx, (row, answer) in enumerate(zip(prompts, answers, strict=True)):
        if turns:
            # Use a different calibration question as the preceding exchange.
            prev = (idx - 1) % len(prompts)
            try:
                history = [
                    {"role": "system", "content": row.system},
                    {"role": "user", "content": prompts[prev].user},
                    {"role": "assistant", "content": local.tokenizer.decode(
                        answers[prev], skip_special_tokens=True
                    )},
                ]
                final = [{"role": "user", "content": row.user}]
                if hasattr(local, "chat_tokens"):
                    ids = local.chat_tokens(history + final, generation=True).tolist()
                    prior = local.chat_tokens(history, generation=False).tolist()
                else:
                    history = local._apply_system_role(history)
                    text = render_chat(local.tokenizer, history + final, **local.template_options)
                    prefix = _chat(local.tokenizer, history, tokenize=False,
                                   add_generation_prompt=False, **local.template_options)
                    ids, prior = [
                        local.tokenizer(t, add_special_tokens=False)["input_ids"]
                        for t in (text, prefix)
                    ]
            except (TemplateError, ValueError, TypeError, IndexError, KeyError, AttributeError) as exc:
                raise IneligibleFit("Unsupported multi-turn calibration template") from exc
            if not prior or ids[:len(prior)] != prior or len(ids) <= len(prior):
                raise IneligibleFit("Cannot isolate final calibration turn")
            start = len(prior)
        else:
            if not answer:
                continue
            batch = local.batch([row])
            if set(batch) - {"input_ids", "attention_mask"}:
                raise IneligibleFit("Cannot extend auxiliary SPARROW inputs")
            tokens = batch.get("input_ids")
            mask = batch.get("attention_mask")
            if (not torch.is_tensor(tokens) or tokens.ndim != 2 or len(tokens) != 1
                    or not torch.is_tensor(mask) or mask.shape != tokens.shape):
                raise IneligibleFit("Missing continuation token mask")
            mask = mask[0].cpu()
            valid = mask.nonzero().flatten()
            if (not len(valid) or not (mask[valid] == 1).all()
                    or valid[-1] - valid[0] + 1 != len(valid)):
                raise IneligibleFit("Invalid continuation token mask")
            ids = tokens[0, valid[0]:valid[-1] + 1].tolist()
            # One predictor per answer token, including the final prompt state.
            start = len(ids) - 1
            ids += list(answer[:-1])
        maximum = getattr(getattr(local.model, "config", None), "max_position_embeddings", None)
        if start < 0 or (maximum and len(ids) > maximum):
            raise IneligibleFit("Unsupported SPARROW continuation length")
        digest.update(repr((idx, start, ids, answer, flags[idx])).encode())
        sequences.append((idx, torch.tensor(ids), start))
    count = sum(len(ids) - start for _, ids, start in sequences)
    if not count:
        raise IneligibleFit("No usable SPARROW answer positions")
    keep = torch.ones(count, dtype=torch.bool)
    if limit and count > limit:
        rng = torch.Generator().manual_seed(local.settings.seed)
        keep[torch.randperm(count, generator=rng)[limit:]] = False
    plan, indices, offset = [], [], 0
    for j in range(0, len(sequences), local.batch_size):
        group = sequences[j:j + local.batch_size]
        width = max(len(ids) for _, ids, _ in group)
        tokens = torch.full((len(group), width), local.tokenizer.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(tokens)
        positions = []
        for k, (idx, ids, start) in enumerate(group):
            tokens[k, -len(ids):] = ids
            mask[k, -len(ids):] = 1
            size = len(ids) - start
            pos = keep[offset:offset + size].nonzero().flatten() + (k + 1) * width - size
            offset += size
            positions.append(pos)
            indices.extend([idx] * len(pos))
        plan.append((dict(input_ids=tokens, attention_mask=mask), tokens.shape,
                     torch.cat(positions), torch.full((len(group),), width - 1)))
    digest.update(keep.numpy().tobytes())
    return plan, torch.tensor(indices), digest.hexdigest()


def draw_key(local, rendering, limit):
    """Track generation inputs that can change without changing prompt tokens."""
    return (
        rendering, limit, local.batch_size, local.settings.seed, local.settings.max_tokens,
        tuple(generation_stops(local)), local.tokenizer.pad_token_id,
        repr(getattr(local.model, "generation_config", None)),
        repr(getattr(local.tokenizer, "chat_template", None)),
        repr(getattr(local, "template_options", None)),
    )


def calibration_plan(session, rendering, limit):
    from .engine import Prompt

    local = session.local
    rows = [Prompt(session.system, t) for t in session.good + session.bad]
    flags = [i < len(session.good) for i in range(len(rows))]
    answers = []
    turns = rendering == "multiturn"
    stops = generation_stops(local)
    length = min(local.settings.max_tokens, 160 if turns else 48)
    for start in range(0, len(rows), local.batch_size):
        ids = local.draw(rows[start:start + local.batch_size], local.settings.seed + start,
                         length, sample=False, eos=stops or None)
        for tokens in ids.tolist():
            end = next((k for k, t in enumerate(tokens) if t in stops), len(tokens))
            answers.append(tokens[:end])
    plan, index, digest = generated_plan(local, rows, answers, flags, turns=turns, limit=limit)
    reference = torch.tensor(flags)[index]
    if not reference.any() or reference.all():
        raise IneligibleFit("Generated calibration needs both groups")
    # Logical IDs exclude padding. The physical batches are deterministic
    # given the sequences, batch size and left-padding value.
    return plan, reference, digest, (digest, local.batch_size, local.tokenizer.pad_token_id)


def capture_group(session, key, writers, axis, collect):
    """Opt-in local disk cache. Verify the content before reusing a capture."""
    root = getattr(session, "sparrow_cache", None)
    if root is None:
        return collect()
    from safetensors.torch import load_file, save_file

    root = Path(root)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    index = hashlib.sha256(repr((key, writers)).encode() + axis.contiguous().numpy().tobytes()).hexdigest()
    path = root / (index + ".safetensors")

    def checksum(data):
        h = hashlib.sha256(index.encode())
        for name, tensor in sorted(data.items()):
            h.update(repr((name, tensor.shape, tensor.dtype)).encode())
            h.update(memoryview(tensor.contiguous().numpy()))
        return h.hexdigest()

    if path.exists():
        from safetensors import SafetensorError
        try:
            data = load_file(path)
            stamp = data.pop("checksum")
            if (stamp.dtype == torch.uint8 and stamp.shape == (64,)
                    and bytes(stamp.tolist()) == checksum(data).encode()):
                import ast
                # Mapped offsets can change CPU reduction order even with
                # identical values. Match the allocator alignment of live captures.
                return {ast.literal_eval(k): v.clone() for k, v in data.items()}
        except (OSError, KeyError, ValueError, TypeError, SyntaxError, SafetensorError):
            pass
        path.unlink(missing_ok=True)
    result = collect()
    # Bound each study namespace without deleting previously saved captures.
    used = sum(p.stat().st_size for p in root.glob("*.safetensors") if p.is_file())
    if used + sum(v.nbytes for v in result.values()) + 65536 > DISK_BYTES:
        return result
    data = {repr(k): v for k, v in result.items()}
    data["checksum"] = torch.tensor(list(checksum(data).encode()), dtype=torch.uint8)
    with NamedTemporaryFile(dir=root, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        save_file(data, staged)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    return result
