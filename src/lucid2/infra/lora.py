# SPDX-License-Identifier: Apache-2.0
"""Optional PEFT adapter for fully represented floating-point linear edits."""

import json
import re
from collections import Counter


def export_lora(session, directory):
    import torch
    from safetensors.torch import save_file

    from lucid2.modifiers.shared_subspace_steering.properties import plain_linear

    originals = getattr(session, "original", {})
    factors = getattr(session, "factors", {})
    if not originals:
        raise ValueError("Edit has no complete low-rank factorization")
    targets = {}
    saved = {}
    formats = getattr(getattr(session, "codec", None), "formats", {})
    model = session.local.model
    native = getattr(model, "s3_native_adapter", False)
    if native:
        storage = Counter(
            (p.device, p.untyped_storage().data_ptr())
            for _, p in model.named_parameters(remove_duplicate=False)
        )
    for name, module in model.named_modules(remove_duplicate=False):
        w = getattr(module, "weight", None)
        if not isinstance(w, torch.Tensor) or w not in originals:
            continue
        if (
            not name
            or not plain_linear(module)
            or not w.is_floating_point()
            or hasattr(module, "s3_deploy")
            or (not native and (hasattr(module, "native_key") or hasattr(module, "s3_grid")))
            or (
                native
                and (
                    not getattr(module, "native_key", None)
                    or storage[w.device, w.untyped_storage().data_ptr()] != 1
                    or module.bias is not None
                )
            )
            or (hasattr(module, "s3_project") and formats.get(name) != "dense")
            or w in targets
        ):
            raise ValueError("Adapter requires independent unencoded linear writers")
        # PEFT can preserve a complete projection when rounding or a later
        # recurrent update invalidates the fitted low-rank delta.
        if native and (w not in factors or hasattr(module, "s3_grid")):
            saved[w] = name
        elif w in factors:
            targets[w] = name
        else:
            raise ValueError("Edit has no complete low-rank factorization")
    if len(targets) + len(saved) != len(originals):
        raise ValueError("Unable to map every edited writer to a module")
    if not targets:
        raise ValueError("Edit has no eligible low-rank projection")
    rank = max(factors[w][0].size(1) for w in targets)
    tensors = {}
    for w, name in targets.items():
        left, right = (x.detach().cpu().float() for x in factors[w])
        if left.size(1) != right.size(0) or (left.size(0), right.size(1)) != w.shape:
            raise ValueError("Invalid LoRA dimensions")
        # A single padded rank keeps every module at unit PEFT scaling.
        prefix = "base_model.model." + name
        pad = rank - left.size(1)
        tensors[prefix + ".lora_A.weight"] = torch.nn.functional.pad(
            right, (0, 0, 0, pad)
        ).contiguous()
        tensors[prefix + ".lora_B.weight"] = torch.nn.functional.pad(
            left, (0, pad)
        ).contiguous()
        stock = originals[w].detach().cpu().float()
        deployed = w.detach().cpu().float()
        eps = torch.finfo(w.dtype).eps
        for start in range(0, len(left), 512):
            sl = slice(start, start + 512)
            predicted = torch.addmm(stock[sl], left[sl], right)
            scale = stock[sl].abs() + deployed[sl].abs()
            if not torch.all((predicted - deployed[sl]).abs() <= eps * scale + 1e-6):
                raise ValueError("LoRA reconstruction exceeds rounding tolerance")
    config = dict(
        peft_type="LORA",
        task_type="CAUSAL_LM",
        inference_mode=True,
        r=rank,
        lora_alpha=rank,
        lora_dropout=0.0,
        bias="none",
        target_modules="(?:" + "|".join(map(re.escape, targets.values())) + ")",
    )
    if native:
        # The native decoder is an nn.Module without GenerationMixin.
        config["task_type"] = None
        if saved:
            config["modules_to_save"] = list(saved.values())
        for w, name in saved.items():
            if not w.isfinite().all():
                raise ValueError("Nonfinite saved projection")
            tensors[f"base_model.model.{name}.weight"] = w.detach().cpu().contiguous()
    directory.mkdir()
    save_file(
        tensors, directory / "adapter_model.safetensors", metadata={"format": "pt"}
    )
    (directory / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    info = {"rank": rank, "modules": len(targets)}
    if native:
        info.update(backend="consolidated", modules_to_save=len(saved))
    return info
