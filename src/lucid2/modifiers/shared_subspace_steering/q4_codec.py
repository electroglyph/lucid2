# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Load and edit fractional Q4 checkpoints in their original packing."""

import json
import shutil
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .q4_linear import FractionalLinear, FrozenGroupLinear, validate_grid


def _check_packing(path):
    """Reject conflicting declarations before interpreting any nibbles."""
    metadata = path / "packed_quant_config.json"
    if not metadata.is_file():
        return
    packing = json.loads(metadata.read_text())
    layout = packing.get("language_model", {})
    expected = {
        "packing_order": "low_nibble_even_col",
        "group_size": 256,
        "code_dtype": "uint4",
        "code_range": [0, 15],
        "quant_axis": -1,
    }
    for key, required in expected.items():
        if key in layout and layout[key] != required:
            raise ValueError(f"Unsupported fractional Q4 {key}")
    recipe = "qat_quantization_spec.json"
    if recipe in packing.get("scheme_spec", "") and not (path / recipe).is_file():
        raise ValueError(f"Missing declared quantization recipe {recipe}")


def _expand(name, get, keys):
    """Apply packed_quant_config.json in FP32 before the single BF16 cast."""
    prefix = name.removesuffix(".weight")
    scale = get(prefix + ".weight_scale")
    language = prefix + ".weight_offset" in keys
    packed = prefix + ".weight_packed" in keys
    group = 256 if language else 32
    codes = get(prefix + ".weight_packed" if packed else name)
    rows, groups = scale.shape
    width = groups * group
    if codes.shape != (rows, width // 2 if packed else width) or codes.dtype != (
        torch.uint8 if packed else torch.int8
    ):
        raise ValueError(f"Unexpected packed tensor layout for {name}")
    offset = None
    if packed:
        offset = get(prefix + (".weight_offset" if language else ".weight_min"))
        if offset.shape != scale.shape:
            raise ValueError(f"Invalid offset shape for {name}")
    elif language:
        raise ValueError(f"Missing fractional Q4 codes for {name}")
    if language:
        if scale.dtype != torch.float16 or offset.dtype != torch.float16:
            raise ValueError(f"Expected FP16 fractional Q4 grid for {name}")
        validate_grid(scale, offset)

    # In particular, avoid a vocabulary-sized FP32 embedding or head.
    result = torch.empty((rows, width), dtype=torch.bfloat16)
    for start in range(0, rows, 1024):
        part = slice(start, start + 1024)
        q = codes[part]
        if packed:
            q = torch.stack((q & 15, q >> 4), dim=-1)
        values = q.reshape(-1, groups, group).float()
        if language:
            values.add_(offset[part, :, None].float())
        values.mul_(scale[part, :, None].float())
        if packed and not language:
            values.add_(offset[part, :, None].float())
        result[part].copy_(values.flatten(1))
    return result


def expand_checkpoint(source: Path, output: Path):
    """Write a standard multimodal BF16 model in a fresh directory."""
    _check_packing(source)
    config = json.loads((source / "config.json").read_text())
    quant = config.pop("quantization_config", {})
    if quant.get("quant_method") != "fractional_q4":
        raise ValueError("Expected fractional Q4")
    if quant.get("group_size") != 256 or quant.get("bits") != 4:
        raise ValueError("Unsupported fractional Q4 quantization layout")
    index = "model.safetensors.index.json"
    keys = json.loads((source / index).read_text())["weight_map"]
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use an empty directory for fractional Q4 expansion")
    for filename in (
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "processor_config.json",
        "generation_config.json",
        "LICENSE",
        "USAGE_POLICY.md",
    ):
        if (source / filename).is_file():
            shutil.copyfile(source / filename, output / filename)
    (output / "config.json").write_text(json.dumps(config, indent=2))
    weight_map = {}
    pending = {}
    total = size = 0
    parts = []

    def flush():
        if pending:
            path = output / f"part-{len(parts)}.safetensors"
            save_file(pending, path, metadata={"format": "pt"})
            parts.append(path)
            weight_map.update(dict.fromkeys(pending, path.name))
            pending.clear()

    with ExitStack() as stack:
        files = {}
        for shard in sorted(set(keys.values())):
            if Path(shard).name != shard:
                raise ValueError("Unexpected weight shard path")
            files[shard] = stack.enter_context(
                safe_open(source / shard, framework="pt")
            )

        def get(key):
            return files[keys[key]].get_tensor(key)

        for key in keys:
            if key.endswith((".weight_min", ".weight_offset", ".weight_scale")):
                continue
            name = key.removesuffix("_packed")
            if name in pending or name in weight_map:
                raise ValueError(f"Duplicate tensor {name}")
            if name + "_scale" in keys:
                value = _expand(name, get, keys)
            else:
                value = get(key)
                if value.dtype != torch.bfloat16 or name != key:
                    raise ValueError(f"Unexpected unquantized tensor {key}")
            pending[name] = value
            total += value.nbytes
            size += value.nbytes
            if size >= 2**30:
                flush()
                size = 0
        flush()

    renames = {}
    for i, path in enumerate(parts, 1):
        dest = f"model-{i:05d}-of-{len(parts):05d}.safetensors"
        path.rename(output / dest)
        renames[path.name] = dest
    manifest = {
        "metadata": {"total_size": total},
        "weight_map": {k: renames[v] for k, v in weight_map.items()},
    }
    (output / index).write_text(json.dumps(manifest, indent=2))


def _fit_groups(target, packed, scale, offset, *, anchor=None):
    """Fit fractional uint4 groups and score the actual BF16 reconstruction."""
    # One candidate is always the original encoding. In particular a zero
    # edit must preserve both codes and fractional metadata exactly.
    x = target.float().reshape(*scale.shape, 256)

    def unpack(codes, scales, offsets):
        q = torch.stack((codes & 15, codes >> 4), -1).reshape_as(x).float()
        return q, scales.float().unsqueeze(-1), offsets.float().unsqueeze(-1)

    q0, s0, o0 = unpack(packed, scale, offset)

    def error(q, s, o):
        actual = ((q + o) * s).bfloat16().float()
        return (actual - x).square().sum(-1, keepdim=True)

    best = (error(q0, s0, o0), q0, s0, o0)

    def consider(q, s, o):
        nonlocal best
        err = error(q, s, o)
        use = (err < best[0]) & (s > 0) & torch.isfinite(err)
        best = tuple(
            torch.where(use, new, old)
            for new, old in zip((err, q, s, o), best, strict=True)
        )

    # Try the trained grid first. Also fit small sub-code changes through
    # the group slope and intercept, even when no code crossed a threshold.
    def nearest(s, o):
        return (x / s - o).round().clamp_(0, 15)

    q = nearest(s0, o0)
    consider(q, s0, o0)
    mean = x.mean(-1, keepdim=True)

    def refit(q, fallback):
        center = q.mean(-1, keepdim=True)
        z = q - center
        denom = z.square().sum(-1, keepdim=True)
        slope = (z * (x - mean)).sum(-1, keepdim=True) / denom.clamp_min(1e-12)
        # Round the scale before solving for the fractional offset.
        s = torch.where((denom > 0) & (slope > 0), slope, fallback).half().float()
        o = (mean / s - center).half().float()
        consider(q, s, o)
        return s, o

    refit(q0, s0)
    s, o = refit(q, s0)
    consider(nearest(s, o), s, o)
    low, high = torch.aminmax(x, dim=-1, keepdim=True)
    s = ((high - low) / 15).half().float()
    s = torch.where(s > 0, s, s0)
    o = (low / s).half().float()
    q = nearest(s, o)
    consider(q, s, o)
    refit(q, s)

    # Continuous least squares cannot see BF16 rounding boundaries. Check
    # one representable FP16 step on either side of the winning grid.
    _, q, s, o = best
    for direction in (-torch.inf, torch.inf):
        end = torch.full_like(s, direction, dtype=torch.float16)
        consider(q, torch.nextafter(s.half(), end).float(), o)
        consider(q, s, torch.nextafter(o.half(), end).float())

    if anchor is not None:
        # Re-encoding a BF16 reconstruction from the stock grid is lossy.
        # Keep the deployed group unless a new encoding strictly improves it.
        a, b, c = unpack(*anchor)
        keep = error(a, b, c) <= best[0]
        q, s, o = (
            torch.where(keep, old, new)
            for old, new in zip((a, b, c), best[1:], strict=True)
        )
    else:
        _, q, s, o = best
    result = ((q + o) * s).flatten(1).bfloat16()
    codes = q.flatten(1).byte()
    return (
        result,
        codes[:, ::2] | (codes[:, 1::2] << 4),
        s.squeeze(-1).half(),
        o.squeeze(-1).half(),
    )


def _within_budget(cost, benefit, budget):
    """Take affordable improvements in stable benefit-per-cost order."""
    cost = cost.flatten().double()
    gain = benefit.flatten().double()
    keep = (cost <= 0) & (gain > 0)
    remaining = budget.double() - cost[keep].sum()
    order = (gain / cost.clamp_min(1e-30)).argsort(descending=True, stable=True)
    order = order[(gain[order] > 0) & (cost[order] > 0)]
    # A group that does not fit must not consume budget. After each prefix,
    # skip everything larger than the remainder and try the cheaper groups.
    while order.numel():
        order = order[cost[order] <= remaining]
        prefix = cost[order].cumsum(0) <= remaining
        chosen = order[prefix]
        keep[chosen] = True
        remaining -= cost[chosen].sum()
        order = order[~prefix]
    return keep.view_as(benefit)


def _correct(stock, target, basis, fitted, packed, scale, offset):
    """Select codes column by column on the fitted fractional grid."""
    initial = target - fitted.float()
    projected = basis.T @ initial
    best_axis = projected.square().sum(0)
    best_total = initial.square().sum(0)
    original_axis, original_total = best_axis, best_total
    original = fitted
    # No extra reconstruction error beyond the cost of leaving stock alone.
    budget = (target - stock.float()).square().sum(0)
    correction = basis @ projected
    codes = torch.stack((packed & 15, packed >> 4), -1).flatten(1)
    s, o = scale.float().unsqueeze(-1), offset.float().unsqueeze(-1)
    original_codes = codes
    changed = torch.zeros_like(best_axis, dtype=torch.bool)
    for step in (0.125, 0.25, 0.5, 1.0):
        x = (target + step * correction).view(*scale.shape, 256)
        q = (x / s - o).round().clamp_(0, 15)
        candidate = ((q + o) * s).flatten(1).bfloat16()
        error = target - candidate.float()
        axis = (basis.T @ error).square().sum(0)
        total = error.square().sum(0)
        use = (axis < best_axis) & (total <= budget) & (total + axis < best_total + best_axis)
        changed |= use
        best_axis = torch.where(use, axis, best_axis)
        best_total = torch.where(use, total, best_total)
        codes = torch.where(use, q.flatten(1).byte(), codes)
        fitted = torch.where(use, candidate, fitted)
    # Changing a group grid can worsen some columns before correction.
    # Enforce the stock bound across the whole tile as well as per change.
    allowance = budget.double().sum()
    if best_total.double().sum() > allowance:
        changed &= _within_budget(
            best_total - original_total, original_axis - best_axis,
            allowance - original_total.double().sum(),
        )
        codes = torch.where(changed, codes, original_codes)
        fitted = torch.where(changed, fitted, original)
    return fitted, codes[:, ::2] | (codes[:, 1::2] << 4), changed


def _metadata_fit(target, parts, proposal):
    """Search coupled FP16 scale/offset changes where all nibbles stayed fixed."""
    packed, scale, offset = parts
    fitted, codes, s, o = proposal
    rows = (packed == codes).all(1).nonzero().flatten()
    if rows.numel() == 0:
        return proposal
    fitted, s, o = fitted.clone(), s.clone(), o.clone()

    def neighbors(values):
        # Around a normal value, one BF16 interval spans eight FP16 steps.
        options = [values]
        for direction in (-torch.inf, torch.inf):
            step = values
            end = torch.full_like(values, direction)
            for _ in range(4):
                step = torch.nextafter(step, end)
                options.append(step)
        return torch.cat(options, 1)

    # All occurrences of a code share a decoded value. Evaluate the 81
    # grids on 16 levels using counts and residual sums, not 256 weights.
    levels = torch.arange(16, device=target.device)
    for block in rows.split(1024):
        packed_rows = packed[block]
        q = torch.stack((packed_rows & 15, packed_rows >> 4), -1).flatten(1)
        scales, offsets = neighbors(scale[block]), neighbors(offset[block])
        values = ((levels + offsets.float()[:, :, None, None])
                  * scales.float()[:, None, :, None]).bfloat16().float().flatten(1, 2)
        base = values[:, :1]
        x = target[block]
        error = x - base[:, 0].gather(1, q.long())
        counts, sums = [], []
        for code in range(16):
            mask = q == code
            counts.append(mask.sum(1))
            sums.append((error * mask).sum(1))
        delta = values - base
        costs = (delta * (delta * torch.stack(counts, 1)[:, None, :]
                          - 2 * torch.stack(sums, 1)[:, None, :])).sum(2)
        valid = (scales > 0).repeat(1, offsets.size(1)) & torch.isfinite(costs)
        index = costs.masked_fill(~valid, torch.inf).argmin(1, keepdim=True)
        width = scales.size(1)
        new_s = scales.gather(1, index % width)
        new_o = offsets.gather(1, index // width)
        new = ((q.float() + new_o.float()) * new_s.float()).bfloat16()
        use = (x - new).square().sum(1) < (x - fitted[block]).square().sum(1)
        fitted[block] = torch.where(use[:, None], new, fitted[block])
        s[block] = torch.where(use[:, None], new_s, s[block])
        o[block] = torch.where(use[:, None], new_o, o[block])
    return fitted, codes, s, o


def _refit_weak(stock, target, basis, parts, first):
    """Compare the fixed-grid correction with a constrained whole-group refit."""
    base, _, scale, offset = first
    fitted, codes, changed = _correct(stock, target, basis, *first)
    current = (fitted, codes, scale, offset)
    unchanged = torch.zeros(len(stock), device=stock.device, dtype=torch.bool)
    signal = target - stock.float()
    intended = basis.T @ signal
    missing = basis.T @ (target - base.float())
    # Only compensate attenuation along the requested change. A zero
    # request, an exact fit and an overshoot need no amplification.
    error = target - fitted.float()
    projected = basis.T @ error
    shortfall = (projected * intended).sum()
    if (shortfall <= 0) | ((missing * intended).sum() <= 0):
        return current, changed, unchanged

    # Half the projected residual gives a damped proposal. The original
    # target, never the proposal, determines the reconstruction budget.
    proposal = torch.addmm(target, basis, missing, alpha=0.5)
    alternative = _metadata_fit(proposal, parts, _fit_groups(proposal, *parts))
    move = alternative[0].float() - fitted.float()
    extra = (move * (move - 2 * error)).sum(1, dtype=torch.float64)
    # Rank substitutions by the first-order improvement in the projected
    # loss minus their exact cost. Simultaneous changes interact, so check
    # the actual combined BF16 result before accepting any substitutions.
    benefit = 2 * (move * (basis @ projected)).sum(1) - extra
    budget = signal.square().sum(dtype=torch.float64)
    initial = error.square().sum(dtype=torch.float64)
    use = benefit > 0
    if extra[use].sum() > budget - initial:
        use = _within_budget(extra, benefit, budget - initial)
    candidate = tuple(
        torch.where(use[:, None], new, old)
        for new, old in zip(alternative, current, strict=True)
    )
    after = target - candidate[0].float()
    residual = basis.T @ after
    total = after.square().sum(dtype=torch.float64)
    improvement = projected.square().sum() - residual.square().sum()
    # The residual norm alone can improve even as the signed response
    # overshoots farther from the requested gain of one.
    closer = (residual * intended).sum().abs() < shortfall
    if (total <= budget) & (improvement > 0) & (improvement > total - initial) & closer:
        return candidate, changed, use
    return current, changed, unchanged


def _fit_direction(stock, target, basis, parts, limit):
    """Fit whole output directions in bounded, group-aligned column tiles."""
    if not torch.isfinite(target).all() or not torch.isfinite(basis).all():
        raise ValueError("Nonfinite fractional Q4 target or basis")
    # A thin SVD drops dependent directions without inventing extra axes.
    u, singular, _ = torch.linalg.svd(basis.float(), full_matrices=False)
    q = u[:, singular > singular.max() * max(basis.shape) * torch.finfo(u.dtype).eps]
    q = q.contiguous()
    result = torch.empty_like(stock)
    encoded = tuple(torch.empty_like(t) for t in parts)
    energy = torch.empty_like(parts[1], dtype=torch.float64)
    benefit = torch.empty_like(energy)
    refitted = torch.empty_like(energy, dtype=torch.bool)
    corrected = torch.zeros(stock.size(1), device=stock.device, dtype=torch.bool)
    base = torch.linalg.vector_norm(stock, dtype=torch.float64).square()
    bound = None if limit is None else limit ** 2 * base
    # One retry with the measured overshoot as a scale estimate. Keep the
    # original stock as the reference for both fitting and the final bound.
    gain = 1.0
    for attempt in range(2):
        for j in range(energy.size(1)):
            cols = slice(256 * j, 256 * (j + 1))
            packed = slice(128 * j, 128 * (j + 1))
            group = slice(j, j + 1)
            w = stock[:, cols]
            x = target[:, cols]
            if attempt:
                x = torch.lerp(w.float(), x, gain)
            source = parts[0][:, packed], parts[1][:, group], parts[2][:, group]
            tile, corrected[cols], refitted[:, j] = _refit_weak(
                w, x, q, source, _fit_groups(x, *source)
            )
            fitted, codes, s, o = tile
            result[:, cols] = fitted
            encoded[0][:, packed] = codes
            encoded[1][:, group] = s
            encoded[2][:, group] = o
            delta = fitted.float() - w.float()
            energy[:, j] = delta.square().sum(1, dtype=torch.float64)
            if attempt:
                benefit[:, j] = (delta * (2 * (target[:, cols] - w.float()) - delta)).sum(1)
        total = energy.sum()
        if bound is None or total <= bound:
            break
        gain = (bound / total).sqrt().float()

    if bound is not None and total > bound:
        # Rounding is discontinuous. Retain whole groups in descending order
        # of reconstruction improvement per unit of squared change.
        keep = _within_budget(energy, benefit, bound)
        for dest, original in zip(encoded, parts, strict=True):
            view = dest.view(*energy.shape, -1)
            view.copy_(torch.where(keep[..., None], view, original.view_as(view)))
        for j, block in enumerate(result.split(256, dim=1)):
            original = stock[:, 256 * j:256 * (j + 1)]
            block.copy_(torch.where(keep[:, j:j + 1], block, original))
        refitted &= keep
        total = energy.masked_fill(~keep, 0).sum()
    return result, encoded, {
        "q4_corrected_columns": int(corrected.sum()),
        "q4_refit_groups": int(refitted.sum()),
        "cap_adjusted": bool(attempt),
        "deployed_update_ratio": float((total / base.clamp_min(1e-30)).sqrt()),
    }


class PackedQ4:
    """Project every S³ write onto the source grid format before scoring."""

    def __init__(self, source, model, stack):
        from functools import partial

        self.source = Path(source)
        self.index = json.loads(
            (self.source / "model.safetensors.index.json").read_text()
        )["weight_map"]
        if any(Path(name).name != name for name in self.index.values()):
            raise ValueError("Invalid shard path")
        self.files = {
            name: stack.enter_context(safe_open(self.source / name, framework="pt"))
            for name in set(self.index.values())
        }
        self.record = False
        self.edited = {}
        for name, module in model.named_modules():
            if name + ".weight_offset" in self.index and isinstance(
                module, torch.nn.Linear
            ):
                module.s3_project = partial(self.project, name)

    storage_version = "fractional-q4-v4"

    @staticmethod
    def composition_keys(name):
        return tuple(name + suffix for suffix in (".weight_packed", ".weight_scale", ".weight_offset"))

    def deploy(self, name, device):
        if name + ".weight_packed" not in self.edited:
            # A refinement can cancel the entire parent update.
            return None
        parts = [self.edited[k] for k in self.composition_keys(name)]
        return FractionalLinear.pack(parts, device)

    def stock_writer(self, name, writer):
        deploy = getattr(writer, "s3_deploy", None)
        return (
            getattr(deploy, "func", None) == self.deploy
            and deploy.args[:1] == (name,)
            and getattr(writer.s3_project, "args", ()) == (name,)
            and self.memory_writer(writer)
        )

    def memory_writer(self, writer):
        project = getattr(writer, "s3_project", None)
        if (
            not isinstance(writer, FractionalLinear)
            or getattr(project, "func", None) != self.project
        ):
            return False
        (name,) = project.args
        keys = self.composition_keys(name)
        return all(
            torch.equal(v.cpu(), self.files[self.index[k]].get_tensor(k))
            for k, v in zip(keys, writer.parts(), strict=True)
        )

    def project_fit(self, module, stock, target, basis, limit, *, preview=False):
        """A preview for backfitting must never become part of an export."""
        (name,) = module.s3_project.args
        keys = self.composition_keys(name)
        parts = module.parts()
        result, encoded, details = _fit_direction(stock, target, basis, parts, limit)
        if self.record and not preview:
            if torch.equal(result, stock):
                for key in keys:
                    self.edited.pop(key, None)
            else:
                self.edited.update({k: v.cpu() for k, v in zip(keys, encoded, strict=True)})
        return result, details

    def project_refinement(self, module, target, *, rows=None):
        (name,) = module.s3_project.args
        keys = self.composition_keys(name)
        anchor = None
        if all(k in self.edited for k in keys):
            anchor = tuple(self.edited[k] for k in keys)
        return self.project(name, target, anchor=anchor, rows=rows)

    def project(self, name, target, *, rows=None, anchor=None):
        keys = self.composition_keys(name)
        src = [self.files[self.index[k]].get_tensor(k) for k in keys]
        result = torch.empty_like(target, dtype=torch.bfloat16)
        if self.record:
            self.edited.update(
                {k: torch.empty_like(t) for k, t in zip(keys, src, strict=True)}
            )
        # Bound GPU temporaries for the large FFN down projections.
        for start in range(0, len(target), 256):
            part = slice(start, start + 256)
            actual, *values = _fit_groups(
                target[part],
                *(v[part].to(target.device) for v in src),
                anchor=tuple(v[part].to(target.device) for v in anchor)
                if anchor
                else None,
            )
            result[part].copy_(actual)
            if self.record:
                for key, value in zip(keys, values, strict=True):
                    self.edited[key][part].copy_(value)
        if rows is not None and rows < len(target):
            result[:-rows].copy_(target[:-rows])
            if self.record:
                for k, v in zip(keys, anchor or src, strict=True):
                    self.edited[k][:-rows].copy_(v[:-rows])
        if self.record and all(
            torch.equal(self.edited[k], v) for k, v in zip(keys, src, strict=True)
        ):
            for key in keys:
                del self.edited[key]
        return result

    def export(self, output, model, snapshots):
        """Keep source headers, tensor offsets, shard boundaries and vision data."""
        import struct

        output = Path(output)
        output.mkdir(exist_ok=True, parents=True)
        changed = {name: w for name, w in model.named_parameters() if w in snapshots}
        for name, module in model.named_modules():
            if isinstance(module, FractionalLinear) and module.s3_storage in snapshots:
                changed[name + ".weight"] = module
        needed = {
            name + suffix
            for name in changed
            for suffix in ("_packed", "_scale", "_offset")
        }
        if not changed or len(changed) != len(snapshots) or set(self.edited) != needed:
            raise RuntimeError(
                "Packed replay does not cover exactly the edited fractional Q4 writers"
            )
        from lucid2.infra.hub import inference_asset, tokenizer_assets
        from lucid2.infra.weight_format import PACKING

        metadata = {
            "config.json",
            "model.safetensors.index.json",
            "processor_config.json",
            "LICENSE",
            "USAGE_POLICY.md",
            *PACKING,
        }
        for path in (*self.source.iterdir(), *tokenizer_assets(self.source)):
            relative = path.relative_to(self.source)
            if path.is_file() and (
                str(relative) in metadata or inference_asset(relative)
            ):
                dest = output / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)
        for shard in self.files:
            dest = output / shard
            # Do not modify the Hub snapshot, even for unchanged shards.
            shutil.copyfile(self.source / shard, dest)
            with dest.open("r+b") as f:
                (size,) = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(size))
                for key, value in self.edited.items():
                    if self.index[key] != shard:
                        continue
                    spec = header[key]
                    start, end = spec["data_offsets"]
                    if (
                        list(value.shape) != spec["shape"]
                        or end - start != value.nbytes
                        or spec["dtype"]
                        != ("U8" if value.dtype == torch.uint8 else "F16")
                    ):
                        raise ValueError(f"Packed layout mismatch for {key}")
                    f.seek(8 + size + start)
                    f.write(memoryview(value.contiguous().view(torch.uint8).numpy()))

        with ExitStack() as stack:
            staged = {
                shard: stack.enter_context(safe_open(output / shard, framework="pt"))
                for shard in self.files
            }

            def get(key):
                return staged[self.index[key]].get_tensor(key)

            for name, w in changed.items():
                if isinstance(w, FractionalLinear):
                    w = w.weight
                if not torch.equal(_expand(name, get, self.index), w.detach().cpu()):
                    raise RuntimeError(
                        f"Exported INT4 differs from scored weights for {name}"
                    )


def packed_size(path):
    index = json.loads((path / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    if any(Path(n).name != n for n in index.values()):
        raise ValueError("Invalid shard path")
    size = 0
    for shard in set(index.values()):
        with safe_open(path / shard, framework="pt") as f:
            for key in f.keys():  # noqa: SIM118
                if key.endswith(".weight_packed"):
                    rows, columns = f.get_slice(key).get_shape()
                    size += rows * columns
    return size


def load_fractional(path, stack):
    """Build the native architecture without allocating a dense checkpoint."""
    from functools import partial

    from accelerate import init_empty_weights
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
        GenerationConfig,
    )

    from .local import _adapt_hybrid_cache

    _check_packing(path)
    size = packed_size(path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and torch.cuda.mem_get_info()[0] < size:
        raise ValueError(
            f"Packed Q4 codes alone require {size / (1 << 30):.1f} GiB free GPU memory"
        )
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    quant = getattr(config, "quantization_config", {})
    if (
        quant.get("quant_method") != "fractional_q4"
        or quant.get("bits") != 4
        or quant.get("group_size") != 256
    ):
        raise ValueError("Unsupported fractional Q4 quantization layout")
    del config.quantization_config
    loader = (
        AutoModelForImageTextToText
        if getattr(config, "vision_config", None)
        else AutoModelForCausalLM
    )
    with init_empty_weights():
        model = loader.from_config(config, dtype=torch.bfloat16)
    codec = PackedQ4(path, model, stack)

    def get(key):
        return codec.files[codec.index[key]].get_tensor(key)

    for key, param in list(model.named_parameters()):
        name, _, attr = key.rpartition(".")
        module = model.get_submodule(name)
        if (
            attr == "weight"
            and name + ".weight_offset" in codec.index
            and type(module) is torch.nn.Linear
        ):
            parts = [
                get(name + suffix)
                for suffix in (".weight_packed", ".weight_scale", ".weight_offset")
            ]
            linear = FractionalLinear(module, parts, device)
            linear.s3_project = partial(codec.project, name)
            linear.s3_deploy = partial(codec.deploy, name, device)
            model.set_submodule(name, linear)
            continue
        if (
            attr == "weight"
            and key + "_scale" in codec.index
            and type(module) is torch.nn.Linear
        ):
            packed = key + "_packed" in codec.index
            linear = FrozenGroupLinear(
                module,
                get(key + "_packed" if packed else key),
                get(key + "_scale"),
                get(key + "_min") if packed else None,
                device,
            )
            model.set_submodule(name, linear)
            continue
        value = (
            _expand(key, get, codec.index)
            if key + "_scale" in codec.index
            else get(key)
        )
        if value.shape != param.shape or not value.is_floating_point():
            raise ValueError(f"Invalid fractional Q4 parameter {key}")
        setattr(
            module,
            attr,
            torch.nn.Parameter(
                value.to(device=device, dtype=param.dtype), requires_grad=False
            ),
        )
    for name, buf in model.named_buffers():
        if name in codec.index:
            buf.copy_(get(name))
    if (path / "generation_config.json").is_file():
        model.generation_config = GenerationConfig.from_pretrained(
            path, local_files_only=True
        )
    recipe = path / "qat_quantization_spec.json"
    if recipe.is_file():
        from hashlib import sha256

        from .q4_runtime import install

        spec = json.loads(recipe.read_text())
        install(model, spec)
        runtime = {k: spec[k] for k in ("activations", "kv_cache") if k in spec}
        if runtime:
            digest = sha256(json.dumps(runtime, sort_keys=True).encode()).hexdigest()
            codec.storage_version += "-qat-" + digest
    if any(isinstance(m, FractionalLinear) and m.fused_q4 for m in model.modules()):
        codec.storage_version += "-fused-v1-rocm" if torch.version.hip else "-fused-v1"
    model.s3_codec = codec
    _adapt_hybrid_cache(model)
    return model.to(device).eval(), AutoTokenizer.from_pretrained(
        path, local_files_only=True
    )
