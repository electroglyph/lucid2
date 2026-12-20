"""Optional PyTorch / Hugging Face Transformers capture backend.

Supports dense models, MoEs, VLMs, optional 4-bit bitsandbytes loading, and automatic VRAM
batch-size probing, writing the same float32 memmap layout as `llama-ablate-capture`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

import numpy as np

from lucid2.capture.base import CAPTURE_BACKENDS, ActivationMeta, CaptureBackend, default_point_names
from lucid2.capture.hf_loader import (
    find_decoder_layers,
    get_hidden_size,
    load_hf_model_and_tokenizer,
    probe_max_batch_size,
)
from lucid2.data.prompts import read_jsonl


@CAPTURE_BACKENDS.register("hf_torch")
class HFTorchCaptureBackend(CaptureBackend):
    """Captures pre-attention and pre-FFN residual stream activations via PyTorch forward hooks."""

    def __init__(
        self,
        *,
        device_map: str = "auto",
        dtype: str = "bfloat16",
        load_in_4bit: bool = False,
        trust_remote_code: bool = False,
        batch_size: int = 0,
        max_batch_size: int = 32,
    ) -> None:
        self.device_map = device_map
        self.dtype = dtype
        self.load_in_4bit = load_in_4bit
        self.trust_remote_code = trust_remote_code
        self.batch_size = int(batch_size)
        self.max_batch_size = int(max_batch_size)

    def capture(
        self,
        model_path: str | Path,
        prompts_jsonl: str | Path,
        out_acts_path: str | Path,
        **kwargs: Any,
    ) -> ActivationMeta:
        import torch

        model, tokenizer = load_hf_model_and_tokenizer(
            model_path,
            device_map=self.device_map,
            dtype=self.dtype,
            load_in_4bit=self.load_in_4bit,
            trust_remote_code=self.trust_remote_code,
        )
        layers = find_decoder_layers(model)
        n_layer = len(layers)
        n_embd = get_hidden_size(model)
        cfg_obj = getattr(model, "config", None)
        text_cfg_obj = getattr(cfg_obj, "text_config", None)
        n_loops = max(
            1,
            int(
                getattr(text_cfg_obj, "num_loops", 0)
                or getattr(cfg_obj, "num_loops", 0)
                or 1
            ),
        )
        n_logical = n_layer * n_loops
        n_points = 2 * n_logical + 1

        bsz_run = (
            self.batch_size
            if self.batch_size > 0
            else probe_max_batch_size(model, tokenizer, max_batch_size=self.max_batch_size)
        )

        prompts = [r["text"] for r in read_jsonl(prompts_jsonl)]
        n_prompts = len(prompts)

        out_path = Path(out_acts_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mm = np.memmap(out_path, dtype=np.float32, mode="w+", shape=(n_prompts, n_points, n_embd))

        batch_buf: Optional[np.ndarray] = None
        call_counts: dict[tuple[int, int], int] = {}
        handles: List[Any] = []

        def _make_pre_hook(phys_il: int, offset: int):
            def _hook(_mod: Any, inputs: Any) -> None:
                nonlocal batch_buf
                h = inputs[0] if isinstance(inputs, tuple) else inputs
                if batch_buf is not None:
                    if h.ndim == 4:
                        h = h.mean(dim=-2)
                    loop_idx = call_counts.get((phys_il, offset), 0)
                    call_counts[(phys_il, offset)] = loop_idx + 1
                    logical_il = loop_idx * n_layer + phys_il
                    if logical_il < n_logical:
                        batch_buf[:, 2 * logical_il + offset, :] = h[:, -1, :].detach().float().cpu().numpy()
            return _hook

        for il, layer in enumerate(layers):
            is_hc_layer = hasattr(layer, "attn_hyper_connection") or hasattr(layer, "mlp_hyper_connection")
            if is_hc_layer:
                pre_attn_mod = getattr(layer, "self_attn", None) or getattr(layer, "linear_attn", None) or layer
            else:
                pre_attn_mod = (
                    getattr(layer, "input_layernorm", None)
                    if (hasattr(layer, "mlp_res_proj") or hasattr(layer, "attn_res_proj"))
                    else None
                ) or layer
            handles.append(pre_attn_mod.register_forward_pre_hook(_make_pre_hook(il, 0)))
            mlp_mod = (
                getattr(layer, "mlp", None)
                or getattr(layer, "feed_forward", None)
                or getattr(layer, "block_sparse_moe", None)
                or getattr(layer, "shared_mlp", None)
            )
            pre_ffn_norm = (
                getattr(layer, "pre_feedforward_layernorm", None)
                or getattr(layer, "pre_ffn_norm", None)
                or getattr(layer, "ffn_norm", None)
            )
            has_post_ffn_norm = (
                getattr(layer, "post_feedforward_layernorm", None) is not None
                or getattr(layer, "post_mlp_layernorm", None) is not None
                or getattr(layer, "post_ffn_norm", None) is not None
            )
            if is_hc_layer:
                norm_mod = mlp_mod
            elif pre_ffn_norm is not None:
                norm_mod = pre_ffn_norm
            elif has_post_ffn_norm:
                norm_mod = mlp_mod
            else:
                norm_mod = (
                    getattr(layer, "post_attention_layernorm", None)
                    or getattr(layer, "ffn_norm", None)
                    or getattr(layer, "ln_2", None)
                    or mlp_mod
                )
            if norm_mod is not None:
                handles.append(norm_mod.register_forward_pre_hook(_make_pre_hook(il, 1)))

        try:
            with torch.no_grad():
                for start in range(0, n_prompts, bsz_run):
                    batch = prompts[start : start + bsz_run]
                    bsz = len(batch)
                    batch_buf = np.zeros((bsz, n_points, n_embd), dtype=np.float32)
                    call_counts.clear()
                    enc = tokenizer(
                        batch,
                        return_tensors="pt",
                        padding=True,
                        add_special_tokens=False,
                        return_token_type_ids=False,
                    )
                    first_dev = next(model.parameters()).device
                    enc = {k: v.to(first_dev) for k, v in enc.items()}
                    model(**enc, use_cache=False)
                    mm[start : start + bsz] = batch_buf
            mm.flush()
        finally:
            for h in handles:
                h.remove()
            handles.clear()
            # Drop all local references to model submodules before emptying CUDA cache so
            # downstream spawned engines (e.g. vLLM EngineCore) see a completely empty GPU.
            del model, tokenizer, layers
            try:
                del layer, mlp_mod, norm_mod, pre_ffn_norm
            except UnboundLocalError:
                pass
            try:
                del enc
            except UnboundLocalError:
                pass
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()

        meta = ActivationMeta(
            n_prompts=n_prompts,
            n_points=n_points,
            n_embd=n_embd,
            point_names=default_point_names(n_points),
            backend="hf_torch",
            model_path=str(model_path),
        )
        meta.save(out_path.with_suffix(out_path.suffix + ".meta.json"))
        return meta
