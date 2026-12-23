# SPDX-License-Identifier: Apache-2.0
"""Native text-only rotated ternary archive loader and exact packed export."""

import json
import shutil
from functools import partial
from pathlib import Path
from weakref import WeakValueDictionary

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn

from lucid2.edit.safetensors_io import read_safetensors_header, write_tensor_bytes
from lucid2.infra import ternary
from lucid2.infra.weight_format import fingerprint

from . import ternary_codec
from .layout import resolve_stack
from .ternary_linear import RotatedEmbedding, RotatedLinear, enable_cache


def _weights(root, shards, prefix):
    weights, locations = {}, {}
    for shard in sorted(shards):
        for key, value in load_file(root / shard).items():
            if prefix is None:
                full = key
            elif shard == "scales.st":
                full = f"{prefix}.{key}"
            elif shard.startswith("layer-"):
                full = f"{prefix}.{int(shard[6:-3])}.{key}"
            else:
                full = key
            if full in weights:
                raise ValueError(f"Duplicate rotated weight component {full}")
            weights[full] = value
            locations[full] = shard, key
    return weights, locations


class Archive:
    residual_fit = True
    storage_version = "glimmer-ternary-v2-projection-v3"

    def __init__(self, root, shards, locations):
        self.source = root
        self.shards = shards
        self.locations = locations
        self.modules = WeakValueDictionary()
        self.original = {}
        self.edited = {}
        self.record = False

    def bind(self, name, module, parts):
        self.modules[name] = module
        self.original[name] = parts
        module.s3_project = partial(self.project, name)
        module.s3_deploy = partial(self.deploy, name, module.s3_storage.device)

    @staticmethod
    def composition_keys(name):
        return tuple(name + ".weight." + key for key in ("q", "g", "s"))

    def deploy(self, name, device):
        keys = self.composition_keys(name)
        if keys[0] not in self.edited:
            return None
        return torch.cat([self.edited[k].flatten() for k in keys]).to(device)

    def stock_writer(self, name, writer):
        if not isinstance(writer, RotatedLinear) or name not in self.original:
            return False
        src = self.original[name]
        return (
            getattr(getattr(writer, "s3_project", None), "func", None) == self.project
            and writer.s3_project.args == (name,)
            and getattr(getattr(writer, "s3_deploy", None), "func", None) == self.deploy
            and writer.s3_deploy.args[0] == name
            and all(
                torch.equal(v.cpu(), src[k])
                for k, v in zip(
                    "qgsrd",
                    (*writer.parts(writer.s3_storage), writer.r, writer.d),
                    strict=True,
                )
            )
        )

    def refit_writer(self, name, writer):
        return self.modules.get(name) is writer and self.stock_writer(name, writer)

    def project_refinement(self, module, target, *, rows=None):
        (name,) = module.s3_project.args
        return self.project(name, target, rows=rows, anchor=True)

    def project(self, name, target, *, rows=None, anchor=False):
        keys = self.composition_keys(name)
        src = self.original[name]
        original = tuple(src[k] for k in "qgs")
        q, g, s = (
            tuple(self.edited[k] for k in keys)
            if anchor and keys[0] in self.edited
            else original
        )
        n, width = len(s), len(src["d"])
        if target.shape != (n, width) or (rows is not None and not 0 < rows <= n):
            raise ValueError("Invalid rotated projection target")
        if not torch.isfinite(target).all():
            raise ValueError("Nonfinite rotated projection target")
        device = target.device
        d = src["d"].to(device)
        decoder = self.modules[name].decode_ternary
        outputs = [torch.empty_like(x) for x in (q, g, s)]
        # Multiples of five rows keep flat base-3 byte boundaries aligned.
        step = max(1, (1 << 20) // (5 * width)) * 5
        for start in range(0, n, step):
            end = min(start + step, n)
            sl = slice(start, end)
            qs = slice(start * width // 5, (end * width + 4) // 5)
            values = target[sl].float()
            r = src["r"][sl].to(device)
            parts = q[qs].to(device), g[sl].to(device), s[sl].to(device)
            if rows is not None and start < n - rows:
                values = values.clone()
                values[: n - rows - start] = decoder(*parts, r, d)[: n - rows - start]
            fitted = ternary_codec.fit(values, *parts, r, d, decoder=decoder)
            for tensor, span, fitted_part in zip(
                outputs, (qs, sl, sl), fitted, strict=True
            ):
                tensor[span].copy_(fitted_part)
        if self.record:
            if all(torch.equal(x, y) for x, y in zip(outputs, original, strict=True)):
                for key in keys:
                    self.edited.pop(key, None)
            else:
                self.edited.update(zip(keys, outputs, strict=True))
        return self.modules[name].decode_storage(
            torch.cat([v.flatten() for v in outputs]).to(device)
        )

    def export(self, output, model, snapshots):
        changed = {
            name: module
            for name, module in model.named_modules()
            if getattr(module, "s3_storage", None) in snapshots
        }
        expected = {key for name in changed for key in self.composition_keys(name)}
        if (
            not changed
            or len(changed) != len(snapshots)
            or expected != self.edited.keys()
        ):
            raise ValueError("Incomplete rotated writer replay")
        for name, module in changed.items():
            if not torch.equal(module.s3_storage.cpu(), self.deploy(name, "cpu")):
                raise ValueError("Rotated writer differs from scored storage")
        output = Path(output)
        if output.resolve().is_relative_to(self.source.resolve()) or output.exists():
            raise ValueError("Use a new directory outside the source checkpoint")
        output.mkdir(parents=True)
        for name in self.shards | ternary.assets(self.source):
            if (self.source / name).is_file():
                shutil.copyfile(self.source / name, output / name)
        for key, value in self.edited.items():
            shard, local_key = self.locations[key]
            path = output / shard
            header, offset = read_safetensors_header(path)
            with path.open("r+b") as stream:
                write_tensor_bytes(
                    stream, offset, header[local_key], value.numpy().tobytes()
                )
        for key, value in self.edited.items():
            shard, local_key = self.locations[key]
            with safe_open(output / shard, framework="pt") as staged:
                if not torch.equal(staged.get_tensor(local_key), value):
                    raise ValueError(
                        f"Staged packed data differs from deployment for {key}"
                    )
        if fingerprint(output) != fingerprint(self.source):
            raise ValueError("Rotated export changed the checkpoint layout")
        ternary.write_checksums(output, source=self.source)


def load(root, device=None):
    from accelerate import init_empty_weights
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
        GenerationConfig,
    )

    root = Path(root)
    meta = json.loads((root / "pack.json").read_bytes())
    if meta.get("format") != ternary.FORMAT or meta.get("modality") != "text":
        raise ValueError("Unsupported rotated archive format or modality")
    config = AutoConfig.from_pretrained(root, local_files_only=True)
    shards = ternary.packed_files(meta)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    size = sum((root / name).stat().st_size for name in shards)
    if device.type == "cuda" and torch.cuda.mem_get_info(device)[0] < size:
        raise ValueError(
            f"Rotated weights alone require {size / (1 << 30):.2f} GiB free GPU memory"
        )
    multimodal = getattr(config, "vision_config", None) is not None
    factory = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
    with init_empty_weights():
        model = factory.from_config(config, dtype=torch.bfloat16)
    language, layers = resolve_stack(model)
    if len(layers) != meta["layers"]:
        raise ValueError("Ternary layer count differs from the decoder configuration")
    if multimodal:
        # Text archives omit the vision branches of the enclosing model.
        parent = model
        path = next(n for n, m in model.named_modules() if m is language)
        for child in path.split(".") if path else ():
            for name in ("vision_tower", "vision_adapter", "vision_projection"):
                if name != child and isinstance(getattr(parent, name, None), nn.Module):
                    setattr(parent, name, None)
            parent = getattr(parent, child)
    prefix = None
    if "files" not in meta:
        prefix = next(n for n, m in model.named_modules() if m is layers)
    weights, locations = _weights(root, shards, prefix)
    codec = Archive(root, shards, locations)
    _bind_weights(model, weights, codec, device)
    backend = "triton" if any(m.backend for m in codec.modules.values()) else "torch"
    platform = "rocm" if device.type == "cuda" and torch.version.hip else device.type
    revision = "v2" if device.type == "cuda" else "v1"
    codec.ternary_decode = f"{platform}-{backend}-{revision}"
    model.s3_codec = codec
    if (root / "generation_config.json").exists():
        model.generation_config = GenerationConfig.from_pretrained(
            root, local_files_only=True
        )
    model.to(device).eval()
    enable_cache(model, next(iter(codec.modules.values())).d.device)
    return model, AutoTokenizer.from_pretrained(
        root, local_files_only=True
    )


def _bind_weights(model, weights, codec, device):
    embedding = model.get_input_embeddings()
    for key, param in list(model.named_parameters(remove_duplicate=False)):
        name, _, attr = key.rpartition(".")
        module = model.get_submodule(name)
        if key in weights:
            value = weights.pop(key)
            if (
                value.shape != param.shape
                or value.dtype != param.dtype
                or not value.isfinite().all()
            ):
                raise ValueError(f"Invalid decoder parameter {key}")
            setattr(module, attr, nn.Parameter(value.to(device), requires_grad=False))
            continue
        parts = {
            k: weights.pop(key + "." + k) for k in "qgsrd" if key + "." + k in weights
        }
        if "q" not in parts or attr != "weight":
            raise ValueError(f"Missing packed parameter {key}")
        if (
            module is embedding
            and isinstance(module, nn.Embedding)
            and module.max_norm is None
            and (
                type(module) is nn.Embedding
                or isinstance(getattr(module, "embed_norm", None), nn.Module)
            )
        ):
            replacement = RotatedEmbedding(module, parts, device)
            # The archive codec assigns unsigned widths by role. Keep its
            # export contract separate from the generic table kernels.
            if replacement.bits == 4:
                raise ValueError(f"Unsupported archive embedding layout {key}")
        elif type(module) is nn.Linear:
            replacement = RotatedLinear(module, parts, device)
            if replacement.bits == 3:
                raise ValueError(f"Unsupported archive projection layout {key}")
            if not replacement.bits:
                codec.bind(name, replacement, parts)
        else:
            raise ValueError(f"Unsupported packed module {name}")
        model.set_submodule(name, replacement)
    if weights:
        raise ValueError(f"Unmapped packed component {next(iter(weights))}")
    if not codec.modules:
        raise ValueError("No editable rotated ternary projections")
