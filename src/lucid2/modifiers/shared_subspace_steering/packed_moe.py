# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Base-3 expert archives with grouped steps, rotated experts and U8 shared weights."""

import hashlib
import json
import os
import shutil
from functools import partial
from pathlib import Path
from types import MethodType

import torch
from safetensors import safe_open
from torch import nn

from lucid2.infra.weight_format import packed_lookup_bytes

from .ternary_packing import trits


class ExpertWeights:
    """Indexable by the standard eager MoE forward, one dense expert at a time."""

    def __init__(self, archive, key):
        self.shape = tuple(archive.meta["expert_shapes"][key])
        if len(self.shape) != 3 or any(type(n) is not int or n <= 0 for n in self.shape):
            raise ValueError(f"Invalid expert shape for {key}")
        _, rows, width = self.shape
        self.sign = archive.signs.get(width)
        self.rotation = archive.rotation
        self.levels = archive.levels
        if (
            self.sign is None or self.sign.shape != (width,)
            or self.levels.shape != (4,)
            or rows * width % 256
            or rows * width % self.rotation.size(0)
        ):
            raise ValueError(f"Invalid packed expert layout for {key}")
        self.decode = None
        if self.sign.is_cuda and self.shape[1] * self.shape[2] % 1024 == 0:
            try:
                from .packed_decode import decode
            except ImportError:
                pass
            else:
                self.decode = decode
                used = (
                    torch.arange(5, device=archive.device).float().clamp_min_(1).sqrt()
                )
                self.steps = (1 + self.levels[:, None] / used).clamp_(0.125, 2)
        self.parts = []
        end = 0
        for part, extra in zip(
            archive.where[key + ".trits"], archive.where[key + ".ratio"], strict=True
        ):
            rows, width = part.get_tensor(key + ".shape").tolist()
            if (
                type(rows) is not int or rows <= 0 or rows % self.shape[1]
                or type(width) is not int or width != self.shape[-1]
            ):
                raise ValueError(f"Unaligned expert shard for {key}")
            count = rows * width
            data = part.get_tensor(key + ".trits")
            scale = part.get_tensor(key + ".scale")
            ratio = extra.get_tensor(key + ".ratio")
            if (
                data.dtype != torch.uint8 or data.numel() != (count + 4) // 5
                or ratio.dtype != torch.uint8 or ratio.numel() != count // 16
                or not scale.is_floating_point() or scale.numel() != count // 256
            ):
                raise ValueError(f"Invalid packed expert tensors for {key}")
            end += rows // self.shape[1]
            self.parts.append((
                end,
                data.flatten().to(archive.device),
                scale.flatten().to(archive.device),
                ratio.flatten().to(archive.device),
            ))
        if end != self.shape[0]:
            raise ValueError(f"Incomplete expert group {key}")

    def __getitem__(self, index):
        index = int(index)
        if not 0 <= index < self.shape[0]:
            raise IndexError(index)
        base = 0
        for end, data, scale, ratio in self.parts:
            if index < end:
                break
            base = end
        _, rows, width = self.shape
        count = rows * width
        at = (index - base) * count
        if self.decode is not None:
            weights = self.decode(data, scale, ratio, self.steps, self.sign, at, count)
        else:
            weights = self._unpack(data, scale, ratio, at, count, width)
        rotated = weights.view(-1, self.rotation.size(0)) @ self.rotation
        return rotated.view(rows, width).bfloat16()

    def _unpack(self, data, scale, ratio, at, count, width):
        signs = trits(data, at, count).view(-1, 4)
        codes = ratio[at // 16 : (at + count) // 16]
        codes = (
            torch.stack([(codes >> i) & 3 for i in (0, 2, 4, 6)], 1).flatten().long()
        )
        used = signs.count_nonzero(1).float().clamp_min_(1).sqrt()
        steps = (1 + self.levels[codes] / used).clamp_(0.125, 2)
        scales = scale[at // 256 : (at + count) // 256].float().view(-1, 1)
        weights = signs.float() * (steps.view(-1, 64) * scales).reshape(-1, 1)
        return weights.view(-1, width) * self.sign


class DiskLookup(nn.Module):
    def __init__(self, archive, key, shape):
        super().__init__()
        self.rows, width = archive.meta["lookup_shape"]
        self.width = width
        self.register_buffer(
            "weight", torch.empty(0, dtype=torch.bfloat16), persistent=False
        )
        self.files = []
        total = packed_lookup_bytes(self.rows, width)
        size = total - 2 * self.rows
        if shape[1] != width or shape[0] % self.rows:
            raise ValueError("Invalid lookup shape")
        for i in range(shape[0] // self.rows):
            name = key.removesuffix(".weight") + f".shard_{i}.weight"
            path = archive.folder / archive.meta["lookup"][name]
            if path.stat().st_size != total:
                raise ValueError(f"Invalid lookup shard {name}")
            raw = torch.from_file(
                str(path), size=path.stat().st_size, dtype=torch.uint8
            )
            self.files.append((raw[:size], raw[size:].clone().view(torch.float16)))

    def forward(self, ids):
        out = torch.empty((ids.numel(), self.width), dtype=torch.bfloat16)
        for i, index in enumerate(ids.cpu().flatten().tolist()):
            if index < 0:
                raise IndexError(index)
            shard, row = divmod(index, self.rows)
            data, scale = self.files[shard]
            out[i] = trits(data, row * self.width, self.width).float() * scale[
                row
            ].float().clamp_min(1e-8)
        return out.view(*ids.shape, self.width).to(ids.device)


class PackedMoE:
    def __init__(self, folder, device):
        self.folder = Path(folder)
        self.projected = {}
        self.device = device
        self.meta = json.loads((self.folder / "pack.json").read_bytes())
        spec = self.meta["experts"]
        if (
            self.meta["format"],
            self.meta["version"],
            spec["scale_group"],
            spec["step_group"],
            spec["steps"],
        ) != ("pack-of-pups", 2, 256, 4, "2-bit"):
            raise ValueError("Unsupported expert packing")
        for name in [*self.meta["files"], *self.meta.get("lookup", {}).values()]:
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("Invalid packed shard path")
        self.where = {}
        for name in self.meta["files"]:
            f = safe_open(self.folder / name, framework="pt")
            for key in f.keys():  # noqa: SIM118
                self.where.setdefault(key, []).append(f)
        self.signs = {
            int(n): torch.tensor(s, dtype=torch.float32, device=device)
            for n, s in self.meta["signs"].items()
        }
        self.levels = torch.tensor(
            self.meta["levels"], device=device, dtype=torch.float32
        )
        block = spec["rotation_block"]
        if block <= 0 or block & (block - 1):
            raise ValueError("Invalid rotation block")
        h = torch.ones(1, 1, dtype=torch.float64)
        while h.size(0) < block:
            h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
        self.rotation = (h / block**0.5).float().to(device)

    def shared(self, key):
        if key in self.where:
            return self.where[key][0].get_tensor(key).to(self.device)
        codes = self.where[key + ".q"][0].get_tensor(key + ".q")
        scales = self.where[key + ".s"][0].get_tensor(key + ".s").view(-1, 1)
        # Bound scratch memory even for the vocabulary projections.
        weights = torch.empty(
            codes.numel(), device=self.device, dtype=torch.bfloat16
        ).view(len(scales), -1)
        for dest, q, s in zip(
            weights.split(4096),
            codes.view_as(weights).split(4096),
            scales.split(4096),
            strict=True,
        ):
            dest.copy_(
                (q.to(self.device).float() - 127)
                * s.to(self.device).float().clamp_min_(1e-8)
            )
        return weights.view(self.meta["shapes"][key])

    def load(self):
        from accelerate import init_empty_weights
        from transformers import AutoConfig, AutoModelForCausalLM

        cfg = AutoConfig.from_pretrained(self.folder).get_text_config()
        with init_empty_weights():
            model = AutoModelForCausalLM.from_config(
                cfg, experts_implementation="eager"
            )
        for name, param in list(model.named_parameters()):
            key = archive_key(name)
            path, attr = name.rsplit(".", 1)
            module = model.get_submodule(path)
            if key in self.meta["expert_shapes"]:
                value = ExpertWeights(self, key)
                delattr(module, attr)
            elif (
                isinstance(module, nn.Embedding) and key not in self.meta["weight_map"]
            ):
                model.set_submodule(path, DiskLookup(self, key, param.shape))
                continue
            else:
                value = nn.Parameter(self.shared(key), requires_grad=False)
            if value.shape != param.shape:
                raise ValueError(f"Shape mismatch for {key}")
            setattr(module, attr, value)
            if isinstance(module, nn.Linear) and key + ".q" in self.where:
                module.s3_project = partial(self.project, key)
                module.s3_combined = True
        model._fused_expert_layers = []
        for path, module in model.named_modules():
            if isinstance(
                getattr(module, "gate_up_proj", None), ExpertWeights
            ) and isinstance(getattr(module, "down_proj", None), ExpertWeights):
                if can_fuse(module):
                    module.forward = fused_forward(module)
                    model._fused_expert_layers.append(path)
                else:
                    module.forward = single_token_forward(module)
        for name, buf in model.named_buffers():
            key = archive_key(name)
            if key in self.meta["weight_map"]:
                buf.copy_(self.shared(key))
        from transformers import GenerationConfig

        model.generation_config = GenerationConfig.from_pretrained(self.folder)
        model.save_pretrained = MethodType(self.save, model)
        return model.to(self.device).eval()

    @classmethod
    def from_pretrained(cls, folder, *, device_map="auto", **kwargs):
        if kwargs.get("quantization_config") is not None:
            raise ValueError("Extra quantization is incompatible with packed experts")
        if device_map == "auto":
            device_map = "cuda" if torch.cuda.is_available() else "cpu"
        if isinstance(device_map, dict):
            device_map = device_map[""]
        return cls(folder, device_map).load()

    def stock_writer(self, writer):
        project = writer.s3_project
        if project.func != self.project or len(project.args) != 1:
            return False
        (key,) = project.args
        return (
            key + ".q" in self.where
            and key + ".s" in self.where
            and torch.equal(self.shared(key), writer.weight)
        )

    def _encode(self, key, value):
        q, s = key + ".q", key + ".s"
        codes = self.where[q][0].get_tensor(q).to(value.device)
        scales = self.where[s][0].get_tensor(s).to(value.device)
        return requantize(value.bfloat16(), codes, scales)

    def project(self, key, target):
        """Score the exact U8 groups that will be written on export."""
        codes, scales = self._encode(key, target.detach())
        self.projected[key] = codes.cpu(), scales.cpu()
        return unpack_groups(codes, scales).view_as(target)

    def export_groups(self, key, value):
        # Re-encoding rounded BF16 values can change the FP16 group scales.
        cached = self.projected.get(key)
        if cached is not None and torch.equal(
            unpack_groups(*cached).view_as(value), value
        ):
            return cached
        return self._encode(key, value)

    def save(self, model, save_directory, **kwargs):
        """Copy frozen data verbatim and requantize only changed shared groups."""
        from safetensors.torch import save_file

        target = Path(save_directory)
        if target.resolve() == self.folder.resolve() or (target / "pack.json").exists():
            raise FileExistsError(target)
        changes = {}
        for name, value in model.named_parameters():
            key = archive_key(name)
            if key not in self.meta["weight_map"]:
                raise ValueError(f"Merge adapters before packed export: {name}")
            if key in self.where:
                if not torch.equal(value, self.shared(key)):
                    changes[key] = value.detach().cpu()
                continue
            q, s = key + ".q", key + ".s"
            if not torch.equal(value, self.shared(key)):
                changes[q], changes[s] = self.export_groups(key, value.detach().cpu())
        names = [
            name
            for line in (self.folder / "SHA256SUMS").read_text().splitlines()
            if (name := line.split("  ", 1)[1]) != "README.md"
        ]
        target.mkdir(parents=True, exist_ok=True)
        if any(
            Path(n).is_absolute() or ".." in Path(n).parts for n in names
        ) or not set(self.meta["files"]).issubset(names):
            raise ValueError("Invalid archive paths")
        if shutil.disk_usage(target).free < sum(
            (self.folder / n).stat().st_size for n in names
        ):
            raise OSError("Insufficient disk space for packed model")
        for name in names:
            dest = target / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.folder / name, dest)
        for filename in self.meta["files"]:
            with safe_open(self.folder / filename, framework="pt") as f:
                if not changes.keys() & set(f.keys()):
                    continue
                tensors = {
                    k: changes.pop(k) if k in changes else f.get_tensor(k)
                    for k in list(f.keys())
                }
                save_file(tensors, target / filename, metadata=f.metadata())
        if changes:
            raise ValueError("Unwritten packed changes")
        checks = target / "SHA256SUMS"
        with checks.open("w") as out:
            for name in names:
                with (target / name).open("rb") as stream:
                    print(
                        file_digest(stream),
                        name,
                        sep="  ",
                        file=out,
                    )


def archive_key(name):
    return (
        name.replace("model.", "model.language_model.", 1)
        if name.startswith("model.")
        else name
    )


def unpack_groups(codes, scales):
    groups = codes.float().view(scales.numel(), -1) - 127
    return (groups * scales.float().view(-1, 1).clamp_min_(1e-8)).bfloat16()


def requantize(value, codes, scales):
    old = codes.view(scales.numel(), -1)
    weights = value.reshape_as(old)
    changed = (weights != unpack_groups(codes, scales)).any(1)
    updated = weights[changed].float()
    new_scale = (updated.abs().amax(1, keepdim=True) / 127).to(scales.dtype)
    if not new_scale.isfinite().all():
        raise ValueError("Invalid packed weight scale")
    q = old.clone()
    s = scales.clone()
    q[changed] = (
        (updated / new_scale.float().clamp_min(1e-8)).round().clamp(-127, 127) + 127
    ).byte()
    s.view(-1, 1)[changed] = new_scale
    return q.view_as(codes), s


def can_fuse(experts):
    gate, down = experts.gate_up_proj, experts.down_proj
    count, width, inner = down.shape
    if (
        os.environ.get("LUCID2_TRITON_EXPERTS", "1") != "1"
        or getattr(experts, "num_experts", None) != count
        or gate.shape != (count, 2 * inner, width)
        or not gate.sign.is_cuda
    ):
        return False
    # ROCm uses PyTorch's CUDA device interface. NVIDIA compute capability
    # numbers only describe the CUDA backend.
    if torch.version.hip:
        with torch.cuda.device(gate.sign.device):
            if not torch.cuda.is_bf16_supported():
                return False
    elif torch.cuda.get_device_capability(gate.sign.device)[0] < 8:
        return False
    for w in (gate, down):
        _, rows, k = w.shape
        if (
            w.decode is None
            or k not in (256, 512, 1024, 2048)
            or k % w.rotation.size(0)
            or w.sign.shape != (k,)
            or w.sign.device != gate.sign.device
            or not w.sign.is_contiguous()
            or not w.steps.is_contiguous()
        ):
            return False
        base = 0
        for end, data, scale, ratio in w.parts:
            if (
                (end - base) * rows * k >= 2**31
                or end <= base
                or end - base > 65535
                or data.dtype != torch.uint8
                or ratio.dtype != torch.uint8
                or scale.dtype not in (torch.float16, torch.float32, torch.bfloat16)
                or any(
                    not t.is_contiguous() or t.device != gate.sign.device
                    for t in (data, scale, ratio)
                )
            ):
                return False
            base = end
    return True


def fused_forward(experts):
    from .packed_experts import routed

    fallback = single_token_forward(experts)

    def forward(hidden_states, top_k_index, top_k_weights):
        x, ids, weights = hidden_states, top_k_index, top_k_weights
        if (
            not torch.is_grad_enabled()
            and x.ndim == ids.ndim == 2
            and 0 < x.size(0) <= 65535
            and x.size(1) == experts.down_proj.shape[1]
            and ids.size(0) == x.size(0)
            and 0 < ids.size(1) <= 16
            and ids.shape == weights.shape
            and ids.dtype in (torch.int32, torch.int64)
            and x.dtype == weights.dtype == torch.bfloat16
            and x.device
            == ids.device
            == weights.device
            == experts.down_proj.sign.device
        ):
            return routed(experts, x, ids, weights)
        return fallback(x, ids, weights)

    return forward


def single_token_forward(experts):
    """Transfer routing indices once and preserve eager expert accumulation order."""
    eager = experts.forward

    def forward(hidden_states, top_k_index, top_k_weights):
        if hidden_states.shape[0] != 1:
            return eager(hidden_states, top_k_index, top_k_weights)
        output = torch.zeros_like(hidden_states)
        routes = top_k_index[0].tolist()
        for index, slot in sorted((index, slot) for slot, index in enumerate(routes)):
            if index == experts.num_experts:
                continue
            gate, up = nn.functional.linear(
                hidden_states, experts.gate_up_proj[index]
            ).chunk(2, -1)
            value = nn.functional.linear(
                experts.act_fn(gate) * up, experts.down_proj[index]
            )
            output.add_(value * top_k_weights[0, slot])
        return output

    return forward


def file_digest(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(8 << 20), b""):
        digest.update(chunk)
    return digest.hexdigest()


def load_archive(path):
    from transformers import AutoTokenizer

    return PackedMoE.from_pretrained(path), AutoTokenizer.from_pretrained(
        path, local_files_only=True
    )


def release_archive(model):
    """Drop archive storage even if a third-party traceback retains the decoder."""
    for module in model.modules():
        for name in ("gate_up_proj", "down_proj"):
            value = getattr(module, name, None)
            if isinstance(value, ExpertWeights):
                value.parts.clear()
        if isinstance(module, DiskLookup):
            module.files.clear()
    # The runner owns this model. Tracebacks can outlive multiple notebook
    # calls, retaining the shared projections and embeddings after teardown.
    model.to_empty(device="meta")
