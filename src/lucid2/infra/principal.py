# SPDX-License-Identifier: Apache-2.0
"""Bind plain PEFT updates to measured writers and persist the derived directions."""

import hashlib
import json
import math
import re
import tempfile
from pathlib import Path


def filename(digest):
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Invalid principal factor digest")
    return f"principal-{digest}.safetensors"


def read_factors(work, digest):
    path = Path(work) / filename(digest)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing principal factors for this study")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Principal factor digest mismatch")
    return data


def _directory(source, token):
    from lucid2.auto import is_hf_repo_id

    if not is_hf_repo_id(source):
        return Path(source).expanduser()
    from huggingface_hub import snapshot_download

    name, _, revision = str(source).partition("@")
    return Path(
        snapshot_download(
            repo_id=name,
            revision=revision or None,
            token=token,
            allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
        )
    )


def _setting(config, name, field, default):
    pattern = config.get(field) or {}
    matches = [
        value
        for key, value in pattern.items()
        if name == key or name.endswith("." + key)
    ]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous LoRA {field} for {name}")
    return matches[0] if matches else config.get(default)


def _extract(session, folder):
    import torch
    from safetensors import safe_open

    from lucid2.modifiers.shared_subspace_steering.principal import extract
    from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit

    config = json.loads((folder / "adapter_config.json").read_text())
    if (
        config.get("peft_type") != "LORA"
        or config.get("bias", "none") != "none"
        or any(
            config.get(k)
            for k in (
                "fan_in_fan_out",
                "use_dora",
                "use_rslora",
                "modules_to_save",
                "lora_bias",
                "use_bdlora",
                "use_qalora",
                "target_parameters",
                "alora_invocation_tokens",
                "layer_replication",
                "trainable_token_indices",
                "megatron_config",
            )
        )
    ):
        raise ValueError("Principal fitting requires a plain linear PEFT LoRA")
    writers = {session.writers[i][j]: (i, j) for i, j in session.principal_sites}
    names = {
        name: writers[m]
        for name, m in session.local.model.named_modules(remove_duplicate=False)
        if m in writers
    }
    result = {}
    prefix = "base_model.model."
    left, right = ".lora_B.weight", ".lora_A.weight"
    with (
        torch.no_grad(),
        safe_open(
            folder / "adapter_model.safetensors", framework="pt", device="cpu"
        ) as archive,
    ):
        keys = set(archive.keys())
        modules = {key[: -len(right)] for key in keys if key.endswith(right)}
        if not modules or keys != {m + part for m in modules for part in (left, right)}:
            raise ValueError("Expected complete pairs of LoRA tensors only")
        module_names = [m.removeprefix(prefix) for m in modules]
        for field in ("rank_pattern", "alpha_pattern"):
            patterns = config.get(field) or {}
            if not isinstance(patterns, dict) or any(
                not any(
                    name == key or name.endswith("." + key) for name in module_names
                )
                for key in patterns
            ):
                raise ValueError(f"Unresolved LoRA {field} pattern")
        seen = set()
        for module in sorted(modules):
            name = module.removeprefix(prefix)
            if name not in names or names[name] in seen:
                raise ValueError(f"Unsupported or ambiguous principal writer {name}")
            i, j = names[name]
            seen.add((i, j))
            w = session.writers[i][j].weight
            u, c = archive.get_tensor(module + left), archive.get_tensor(module + right)
            rank = _setting(config, name, "rank_pattern", "r")
            alpha = _setting(config, name, "alpha_pattern", "lora_alpha")
            if (
                type(rank) is not int
                or rank < 1
                or type(alpha) not in (float, int)
                or not math.isfinite(alpha)
                or alpha <= 0
                or not u.is_floating_point()
                or not c.is_floating_point()
                or u.shape != (w.size(0), rank)
                or c.shape != (rank, w.size(1))
            ):
                raise ValueError(f"Invalid principal LoRA scale or shape for {name}")
            delta = u.to(w.device, torch.float32) @ c.to(w.device, torch.float32)
            if alpha != rank:
                delta.mul_(alpha / rank)
            try:
                a, b = extract(w, delta)
            except IneligibleFit as exc:
                print(f"[lucid2] Skipping principal writer {i}.{j} ({exc})")
                continue
            result[f"{i}.{j}.left"] = a.cpu()
            result[f"{i}.{j}.right"] = b.cpu()
    if not result:
        raise ValueError("Adapter has no independent principal directions")
    return result


def attach(session, work, source=None, *, expected=None, token=None):
    """Use a content-addressed, path-free sidecar for resume and archived replay."""
    from safetensors.torch import load, save

    if not getattr(session, "principal_sites", None):
        raise ValueError(
            "Principal adapter requires measured linear writers with supported storage"
        )
    if source is not None:
        tensors = _extract(session, _directory(source, token))
        data = save(tensors)
        digest = hashlib.sha256(data).hexdigest()
        if expected is not None and expected != digest:
            raise ValueError("Principal adapter differs from this study")
        work = Path(work)
        work.mkdir(parents=True, exist_ok=True)
        path = work / filename(digest)
        if not path.exists():
            with tempfile.NamedTemporaryFile(dir=work, delete=False) as temp:
                temp.write(data)
            Path(temp.name).replace(path)
        else:
            read_factors(work, digest)
    else:
        digest = expected
        tensors = load(read_factors(work, digest))

    pairs = {}
    for i, j in sorted(session.principal_sites):
        key = f"{i}.{j}"
        if key + ".left" not in tensors:
            continue
        u = tensors[key + ".left"]
        c = tensors.get(key + ".right")
        w = session.writers[i][j].weight
        if (
            c is None
            or u.shape != (w.size(0), 1)
            or c.shape != (1, w.size(1))
            or not u.is_floating_point()
            or not c.is_floating_point()
            or not u.isfinite().all()
            or not c.isfinite().all()
        ):
            raise ValueError("Invalid principal factor dimensions or values")
        pairs[i, j] = u.float(), c.float()
    if not pairs or len(pairs) * 2 != len(tensors):
        raise ValueError("Principal factors do not match the active writers")
    session.principal_factors = pairs
    return digest
