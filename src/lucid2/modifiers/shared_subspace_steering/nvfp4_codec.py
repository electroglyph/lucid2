# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Source-grid editing for mixed NVFP4 safetensors checkpoints."""

import json
import shutil
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import torch
from safetensors import safe_open

from lucid2.edit.safetensors_io import discover_weight_map, read_safetensors_header


def supported(config, path):
    """Recognize model-wide and mixed recipes, including sidecar-only ModelOpt."""
    q = config.get("quantization_config") or {}
    if "nvfp4" in json.dumps(q).lower():
        return True
    root = Path(path)
    sidecar = root / "hf_quant_config.json"
    if sidecar.is_file() and "nvfp4" in sidecar.read_text().lower():
        return True
    # Some conversion tools omit quantization_config. Require the full
    # scale pair and its corresponding weight, not a model/repo name.
    if not (
        (root / "model.safetensors.index.json").exists()
        or (root / "model.safetensors").exists()
    ):
        return False
    _, keys = discover_weight_map(root)
    for key in keys:
        if key.endswith("_weight_outer_scale_denominator"):
            base = key.removesuffix("_outer_scale_denominator")
            if all(base + suffix in keys for suffix in ("", "_scale", "_amax")):
                return True
        if key.endswith((".weight_scale_2", ".weight_global_scale")):
            prefix = key.rsplit(".", 1)[0]
            if prefix + ".weight_scale" in keys and (
                prefix + ".weight" in keys or prefix + ".weight_packed" in keys
            ):
                return True
    return False


def unpack(codes):
    idx = torch.stack((codes & 15, codes >> 4), -1).flatten(-2)
    lut = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device=codes.device,
    )
    return lut[idx.long()]


def pack(values):
    """Round to nearest E2M1, ties to even, low nibble first."""
    x = values.abs().contiguous()
    edges = x.new_tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5])
    q = torch.bucketize(x, edges, out_int32=True)
    q += ((x == 0.75) | (x == 1.75) | (x == 3.5)).int()
    q = q.byte() | (values.signbit().byte() << 3)
    return q[..., ::2] | (q[..., 1::2] << 4)


def units(codes, scale, global_scale, inverse):
    if (
        codes.dtype != torch.uint8
        or codes.ndim not in (2, 3)
        or codes.size(-1) % 8
        or scale.shape != (*codes.shape[:-1], codes.size(-1) // 8)
        or scale.dtype != torch.float8_e4m3fn
        or global_scale.numel() not in (1, codes.shape[0] if codes.ndim == 3 else 1)
        or not global_scale.isfinite().all()
        or (global_scale <= 0).any()
    ):
        raise ValueError("Unsupported NVFP4 block layout or global scale")
    global_scale = (
        global_scale.reshape(())
        if global_scale.numel() == 1
        else global_scale.reshape(-1, 1, 1)
    )
    s = scale.float()
    if not s.isfinite().all() or (s < 0).any():
        raise ValueError("Invalid NVFP4 scales")
    return s / global_scale.float() if inverse else s * global_scale.float()


def unpack_integer(packed, scale, shape):
    rows, width = shape.tolist()
    if rows <= 0 or width <= 0 or not scale.isfinite().all() or (scale <= 0).any():
        raise ValueError("Invalid packed integer scale or shape")
    if (
        packed.dtype != torch.int32
        or packed.shape != (rows, (width + 3) // 4)
        or scale.shape != (rows, 1)
    ):
        raise ValueError("Unsupported compressed integer layout")
    output = torch.empty((rows, width), dtype=torch.bfloat16)
    for start in range(0, rows, 1024):
        part = slice(start, start + 1024)
        values = packed[part].view(torch.uint8)[:, :width].float() - 128
        output[part].copy_(values * scale[part].float())
    return output


class Codec:
    def __init__(self, source):
        self.source = Path(source)
        _, self.index = discover_weight_map(source)
        if any(
            Path(f).is_absolute() or ".." in Path(f).parts for f in self.index.values()
        ):
            raise ValueError("Invalid NVFP4 shard path")
        self.edited = {}
        self.formats = {}
        self.storage = {}
        self.record = False

    def components(self, name, get):
        kind = self.formats[name]
        packed = self.storage[name]
        global_key = name + (
            ".weight_global_scale" if kind == "compressed" else ".weight_scale_2"
        )
        scale = get(name + ".weight_scale")
        if scale.dtype == torch.uint8 and kind == "modelopt":
            scale = scale.view(torch.float8_e4m3fn)
        return packed, get(packed), scale, get(global_key)

    def decode(self, name, get):
        kind = self.formats[name]
        if kind in ("compressed", "modelopt"):
            _, codes, scale, g = self.components(name, get)
            unit = units(codes, scale, g, kind == "compressed")
            shape = (*codes.shape[:-1], codes.size(-1) * 2)
            codes = codes.reshape(-1, codes.size(-1))
            unit = unit.reshape(-1, unit.size(-1))
            out = torch.empty((len(codes), codes.size(1) * 2), dtype=torch.bfloat16)
            for start in range(0, len(codes), 512):
                r = slice(start, start + 512)
                out[r].copy_(
                    (
                        unpack(codes[r]).view(len(codes[r]), -1, 16) * unit[r, :, None]
                    ).flatten(1)
                )
            return out.view(shape)
        if kind == "int8":
            return unpack_integer(
                get(name + ".weight_packed"),
                get(name + ".weight_scale"),
                get(name + ".weight_shape"),
            )
        w = get(self.storage[name])
        if kind == "fp8":
            s = get(name + ".weight_scale").float()
            if (
                s.shape not in ((len(w), 1), (1,), ())
                or not (s > 0).all()
                or not s.isfinite().all()
            ):
                raise ValueError(f"Unsupported FP8 channel scales for {name}")
            return (w.float() * s).bfloat16()
        return w

    def state(self, config):
        q = config.get("quantization_config") or {}
        if q.get("transform_config") or q.get("sparsity_config"):
            raise ValueError("Unsupported NVFP4 preprocessing")
        allow_i8 = any(
            g.get("format") == "pack-quantized"
            and g["weights"]["num_bits"] == 8
            and g["weights"]["symmetric"]
            for g in q.get("config_groups", {}).values()
        )
        state = {}
        with ExitStack() as stack:
            shards = {
                f: stack.enter_context(safe_open(self.source / f, framework="pt"))
                for f in set(self.index.values())
            }

            def get(k):
                return shards[self.index[k]].get_tensor(k)

            for key in self.index:
                if not key.endswith((".weight_packed", ".weight")):
                    continue
                name = key.rsplit(".", 1)[0]
                w = get(key)
                if (
                    name + ".weight_global_scale" in self.index
                    and w.dtype == torch.uint8
                ):
                    kind = "compressed"
                elif name + ".weight_scale_2" in self.index and w.dtype == torch.uint8:
                    kind = "modelopt"
                elif key.endswith("_packed"):
                    if allow_i8 and name + ".weight_shape" in self.index:
                        kind = "int8"
                    else:
                        raise ValueError(f"Unsupported packed weight {key}")
                elif (
                    w.dtype == torch.float8_e4m3fn
                    and name + ".weight_scale" in self.index
                ):
                    kind = "fp8"
                elif (
                    w.dtype in (torch.float32, torch.float16, torch.bfloat16)
                    and name + ".weight_scale" not in self.index
                ):
                    kind = "dense"
                else:
                    raise ValueError(f"Unsupported weight storage for {key}")
                if name in self.formats:
                    raise ValueError(f"Ambiguous weight storage for {name}")
                self.storage[name] = key
                self.formats[name] = kind
                state[name + ".weight"] = self.decode(name, get)
            if not set(self.formats.values()) & {"compressed", "modelopt"}:
                raise ValueError("Missing NVFP4 projections")
            for key in self.index:
                if not key.endswith(
                    (
                        ".weight_packed",
                        ".weight",
                        ".weight_scale",
                        ".weight_scale_2",
                        ".weight_shape",
                        ".weight_global_scale",
                        ".input_global_scale",
                        ".input_scale",
                        ".k_scale",
                        ".v_scale",
                    )
                ):
                    state[key] = get(key)
        return state

    def get(self, key):
        with safe_open(self.source / self.index[key], framework="pt") as f:
            return f.get_tensor(key)

    def composition_keys(self, name):
        return (self.storage[name],)

    def stock_writer(self, name, writer):
        from .properties import plain_linear

        return (
            plain_linear(writer)
            and writer.weight.dtype == torch.bfloat16
            and self.formats.get(name) in ("compressed", "modelopt", "fp8", "int8")
            and getattr(writer.s3_project, "args", ()) == (name,)
            and self.storage.get(name) in self.index
            and self.memory_writer(writer)
        )

    def temporal_writer(self, writer):
        """Temporal feedback must reproduce the exact storage cast without recording edits."""
        project = getattr(writer, "s3_project", None)
        if (getattr(project, "func", None) != self.project or len(project.args) != 1
                or project.keywords or writer.weight.dtype != torch.bfloat16):
            return False
        (name,) = project.args
        key = self.storage.get(name)
        if self.formats.get(name) != "dense" or key not in self.index:
            return False
        source = self.get(key)
        return source.dtype == writer.weight.dtype and torch.equal(source, writer.weight.detach().cpu())

    def memory_writer(self, writer):
        project = getattr(writer, "s3_project", None)
        if getattr(project, "func", None) != self.project or not hasattr(
            writer, "weight"
        ):
            return False
        (name,) = project.args
        return torch.equal(
            self.decode(name, self.get).bfloat16(), writer.weight.detach().cpu()
        )

    def project_refinement(self, module, target, *, rows=None):
        """Keep the anchor's full storage precision outside the update."""
        (name,) = module.s3_project.args
        key = self.storage[name]
        previous = self.edited.get(key)
        if self.formats[name] == "dense":
            anchor = previous if previous is not None else self.get(key)
            target = torch.where(target == module.weight, anchor.to(target.device), target)
        else:
            # Adding zero can otherwise change the sign of a packed zero.
            target = torch.where(target == module.weight, module.weight, target)
        rounded = self.project(name, target, rows=rows)
        if self.record:
            if torch.equal(rounded, module.weight):
                # There is no live update to export. Keep any previous edit.
                if previous is None:
                    self.edited.pop(key, None)
                else:
                    self.edited[key] = previous
            elif previous is not None and rows is not None and rows < len(target):
                self.edited[key][:-rows].copy_(previous[:-rows])
        return rounded

    def discard(self, module):
        (name,) = module.s3_project.args
        self.edited.pop(self.storage[name], None)

    def project(self, name, target, *, rows=None):
        kind = self.formats[name]
        key = self.storage[name]
        if not target.isfinite().all():
            raise ValueError(f"Nonfinite update for {name}")
        if kind in ("compressed", "modelopt"):
            key, original, scale, g = self.components(name, self.get)
            unit = units(original, scale, g, kind == "compressed").to(target.device)
            if original.ndim != 2:
                raise ValueError("Stacked NVFP4 experts are frozen")
            grouped = target.float().reshape(*unit.shape, 16)
            codes = pack((grouped / unit.clamp_min(1e-30)[..., None]).flatten(1))
            codes = torch.where(
                (unit == 0).repeat_interleave(8, 1), original.to(target.device), codes
            )
            decoded = (
                (unpack(codes).reshape_as(grouped) * unit[..., None])
                .flatten(1)
                .bfloat16()
            )
        elif kind == "fp8":
            scale = self.get(name + ".weight_scale").float().to(target.device)
            codes = (target.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
            decoded = (codes.float() * scale).bfloat16()
        elif kind == "int8":
            scale = self.get(name + ".weight_scale").float().to(target.device)
            values = (target.float() / scale).round().clamp(-128, 127)
            original = self.get(key).to(target.device)
            codes = original.clone()
            codes.view(torch.uint8)[:, : target.size(1)] = (values + 128).byte()
            decoded = (values * scale).bfloat16()
        elif kind == "dense":
            codes = target.to(self.get(key).dtype)
            decoded = codes.bfloat16()
        else:
            raise ValueError(f"Unsupported writer {name}")
        if rows is not None and rows < len(target):
            # Preserve the exact original Q/K bytes, including signed zeros.
            codes = codes.clone()
            codes[:-rows].copy_(self.get(key)[:-rows])
            decoded[:-rows].copy_(target[:-rows])
        if self.record:
            self.edited[key] = codes
        return decoded

    def export(self, stage, model, snapshots):
        from lucid2.infra.hub import _model_file, tokenizer_assets

        needed = {}
        for name, m in model.named_modules():
            if getattr(m, "weight", None) in snapshots:
                needed[self.storage[name]] = (name, m.weight)
        if (
            not needed
            or len(needed) != len(snapshots)
            or not needed.keys() <= self.edited.keys()
        ):
            raise ValueError("Incomplete NVFP4 edit replay")
        stage.mkdir()
        for path in self.source.iterdir():
            if (
                path.is_file()
                and _model_file(Path(path.name))
                and path.suffix != ".safetensors"
            ):
                shutil.copyfile(path, stage / path.name)
        for path in tokenizer_assets(self.source):
            dest = stage / path.relative_to(self.source)
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(path, dest)
        for file in self.source.glob("*.safetensors"):
            if file.name not in self.index.values():
                shutil.copyfile(file, stage / file.name)
        for file in set(self.index.values()):
            dest = stage / file
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.source / file, dest)
            header, offset = read_safetensors_header(dest)
            with dest.open("r+b") as f:
                for k in needed:
                    if self.index[k] != file:
                        continue
                    data = self.edited[k].cpu().contiguous()
                    a, b = header[k]["data_offsets"]
                    if (
                        data.dtype != self.get(k).dtype
                        or list(data.shape) != header[k]["shape"]
                        or data.nbytes != b - a
                    ):
                        raise ValueError(f"NVFP4 layout mismatch: {k}")
                    f.seek(offset + a)
                    f.write(memoryview(data.view(torch.uint8).numpy()))
        saved = Codec(stage)
        saved.formats, saved.storage = self.formats, self.storage
        for name, w in needed.values():
            if not torch.equal(
                saved.decode(name, saved.get).bfloat16(), w.detach().cpu()
            ):
                raise RuntimeError(f"Export differs from scored NVFP4 writer: {name}")


def load(loader, path, config, options):
    from transformers import AutoConfig, GenerationConfig

    codec = Codec(path)
    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    if hasattr(cfg, "quantization_config"):
        del cfg.quantization_config
    with torch.device("meta"):
        cls = type(loader.from_config(cfg))
    if any(key.endswith("_weight_outer_scale_denominator") for key in codec.index):
        from .expert_banks import load_banks

        model = load_banks(codec, cls, cfg, options)
        if (Path(path) / "generation_config.json").exists():
            model.generation_config = GenerationConfig.from_pretrained(
                path, local_files_only=True
            )
        return model
    from .nvfp4_linear import install

    device = torch.device(options["device_map"])
    model, info = cls.from_pretrained(
        None,
        config=cfg,
        state_dict=codec.state(config),
        output_loading_info=True,
        **{**options, "device_map": "cpu"},
    )
    if info["missing_keys"] or info["unexpected_keys"]:
        raise ValueError(
            f"Unmatched NVFP4 tensors: {info['missing_keys'][:3]}, {info['unexpected_keys'][:3]}"
        )
    if (Path(path) / "generation_config.json").exists():
        model.generation_config = GenerationConfig.from_pretrained(
            path, local_files_only=True
        )
    install(model, codec, device)
    model.to(device)
    for name, module in model.named_modules():
        if name in codec.formats and isinstance(module, torch.nn.Linear):
            module.s3_project = partial(codec.project, name)
    from .engine import inventory
    from .layout import resolve_stack

    # Transformers may remap keys during loading. A matching module name
    # alone cannot prove the edited bytes target the loaded matrix.
    for writers in inventory(resolve_stack(model)[1]).values():
        for writer in writers:
            if not hasattr(writer, "s3_project"):
                raise ValueError("Unmapped NVFP4 checkpoint writer")
            name = writer.s3_project.args[0]
            decoded = codec.decode(name, codec.get)
            if not torch.equal(decoded.bfloat16(), writer.weight.detach().cpu()):
                raise ValueError(f"Source writer differs after loading: {name}")
    model.s3_codec = codec
    return model
