# SPDX-License-Identifier: Apache-2.0
"""Optional PEFT adapter for fully represented floating-point linear edits."""

import json
import re


def export_lora(session, directory):
    import torch
    from safetensors.torch import save_file

    from lucid2.modifiers.shared_subspace_steering.properties import plain_linear

    originals = getattr(session, "original", {})
    factors = getattr(session, "factors", {})
    if not originals or any(w not in factors for w in originals):
        raise ValueError("Edit has no complete low-rank factorization")
    targets = {}
    formats = getattr(getattr(session, "codec", None), "formats", {})
    model = session.local.model
    for name, module in model.named_modules(remove_duplicate=False):
        w = getattr(module, "weight", None)
        if not isinstance(w, torch.Tensor) or w not in originals:
            continue
        if (
            not name
            or not plain_linear(module)
            or not w.is_floating_point()
            or any(
                hasattr(module, attr) for attr in ("s3_grid", "s3_deploy", "native_key")
            )
            or (hasattr(module, "s3_project") and formats.get(name) != "dense")
            or w in targets
        ):
            raise ValueError("Adapter requires independent unencoded linear writers")
        targets[w] = name
    if len(targets) != len(originals):
        raise ValueError("Unable to map every edited writer to a module")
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
    directory.mkdir()
    save_file(
        tensors, directory / "adapter_model.safetensors", metadata={"format": "pt"}
    )
    (directory / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    return {"rank": rank, "modules": len(targets)}
