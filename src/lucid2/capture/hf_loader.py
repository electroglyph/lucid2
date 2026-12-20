"""Shared Hugging Face / PyTorch model loader supporting VLMs, bitsandbytes 4-bit, and batch probing."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Tuple


def load_hf_model_and_tokenizer(
    model_path: str | Path,
    *,
    device_map: str = "auto",
    dtype: str = "bfloat16",
    load_in_4bit: bool = False,
    trust_remote_code: bool = False,
) -> Tuple[Any, Any]:
    """Load a causal LM or VLM text backbone and left-padded tokenizer, with optional 4-bit quantization."""
    try:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "PyTorch/HF backend requires optional dependencies: pip install 'lucid2-toolkit[torch]'"
        ) from exc

    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    torch_dtype = dtype_map.get(dtype, torch.bfloat16)

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=trust_remote_code)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    load_kwargs: dict[str, Any] = {
        "device_map": device_map,
        "trust_remote_code": trust_remote_code,
    }
    if load_in_4bit:
        try:
            from transformers import BitsAndBytesConfig
            import bitsandbytes  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "4-bit HF loading requires bitsandbytes: pip install bitsandbytes"
            ) from exc
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    else:
        load_kwargs["torch_dtype"] = torch_dtype

    config = AutoConfig.from_pretrained(str(model_path), trust_remote_code=trust_remote_code)
    model = _load_causal_or_vlm(str(model_path), config, AutoModelForCausalLM, load_kwargs)
    model.eval()
    return model, tokenizer


def _load_causal_or_vlm(model_id: str, config: Any, causal_cls: Any, load_kwargs: dict[str, Any]) -> Any:
    """Load via AutoModelForCausalLM, falling back to VLM auto-classes when the checkpoint includes vision."""
    has_vision = hasattr(config, "vision_config") or hasattr(config, "text_config")
    loaders = []
    if not has_vision:
        loaders.append(causal_cls)
    for cls_name in ("AutoModelForImageTextToText", "AutoModelForMultimodalLM", "AutoModelForVision2Seq"):
        try:
            import transformers as _tf
            cls = getattr(_tf, cls_name, None)
            if cls is not None:
                loaders.append(cls)
        except Exception:
            pass
    if has_vision:
        loaders.append(causal_cls)

    last_err: Optional[Exception] = None
    for cls in loaders:
        try:
            return cls.from_pretrained(model_id, **load_kwargs)
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to load Hugging Face model '{model_id}': {last_err}") from last_err


def find_decoder_layers(model: Any) -> Any:
    """Locate the transformer decoder layers list across dense, MoE, hybrid, and VLM model wrappers."""
    for path in (
        ("model", "language_model", "layers"),
        ("model", "language_model", "model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
        ("model", "llm", "layers"),
        ("backbone", "layers"),
        ("gpt_neox", "layers"),
        ("transformer", "encoder", "layers"),
        ("transformer", "h"),
        ("layers",),
    ):
        cur = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok:
            return cur
    raise RuntimeError("Could not locate decoder layers module list on Hugging Face model")


def get_hidden_size(model: Any) -> int:
    cfg = model.config
    text_cfg = getattr(cfg, "text_config", None)
    for src in (text_cfg, cfg):
        if src is None:
            continue
        for attr in ("hidden_size", "n_embd", "dim", "d_model"):
            if hasattr(src, attr):
                return int(getattr(src, attr))
    raise RuntimeError("Could not determine hidden_size from Hugging Face model config")


def probe_max_batch_size(
    model: Any,
    tokenizer: Any,
    *,
    seq_len: int = 128,
    max_batch_size: int = 32,
) -> int:
    """Probe the largest safe forward batch size without OOMing VRAM (powers of 2 up to max_batch_size)."""
    import torch

    device = next(model.parameters()).device
    if device.type != "cuda":
        return min(4, max_batch_size)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    best = 1
    bsz = 1
    while bsz <= max_batch_size:
        try:
            dummy = torch.full((bsz, seq_len), pad_id, dtype=torch.long, device=device)
            mask = torch.ones_like(dummy)
            with torch.no_grad():
                model(input_ids=dummy, attention_mask=mask, use_cache=False)
            del dummy, mask
            best = bsz
            bsz *= 2
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            break
    # Step down one level when we hit the VRAM ceiling to leave headroom for KV cache during generate()
    if bsz <= max_batch_size and best > 1:
        best = max(1, best // 2)
    torch.cuda.empty_cache()
    return best
