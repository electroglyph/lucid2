"""PyTorch / Hugging Face Transformers inference client for non-GGUF search and verification.

Supports vision-language models, optional bitsandbytes 4-bit quantization, auto VRAM batch-size
probing, and true batched generation + batched first-token logprob KL evaluation.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TypeVar

import numpy as np

from lucid2.analysis.basis import build_basis, gain_corrected_basis
from lucid2.analysis.directions import DirectionSet
from lucid2.capture.hf_loader import load_hf_model_and_tokenizer, probe_max_batch_size
from lucid2.config import ModelConfig

T = TypeVar("T")
R = TypeVar("R")


class HFTorchInferenceClient:
    """In-process PyTorch/HF client supporting batched generation and dynamic subspace projection hooks."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device_map: str = "auto",
        dtype: str = "bfloat16",
        load_in_4bit: bool = False,
        trust_remote_code: bool = False,
        special_tokens: bool = False,
        batch_size: int = 0,
        max_batch_size: int = 32,
        norm_preserving: bool = False,
    ) -> None:
        import torch

        self._torch = torch
        self.special_tokens = special_tokens
        self.norm_preserving = bool(norm_preserving)
        self.model, self.tokenizer = load_hf_model_and_tokenizer(
            model_path,
            device_map=device_map,
            dtype=dtype,
            load_in_4bit=load_in_4bit,
            trust_remote_code=trust_remote_code,
        )
        self._first_device = next(self.model.parameters()).device
        self.batch_size = (
            int(batch_size)
            if batch_size > 0
            else probe_max_batch_size(self.model, self.tokenizer, max_batch_size=max_batch_size)
        )

        self._adapter_index: List[Dict[str, Any]] = []
        self._id_to_slot: Dict[int, Tuple[int, str, int]] = {}
        self._module_map: Dict[Tuple[int, str], List[Any]] = {}
        self._basis_tensors: Dict[Tuple[int, str], Any] = {}
        self._active_scales: Dict[Tuple[int, str], Dict[int, float]] = {}
        self._handles: List[Any] = []

    def attach_basis(
        self,
        dirs: DirectionSet,
        basis_spec: str,
        model_cfg: ModelConfig,
    ) -> List[Dict[str, Any]]:
        """Register zero-rewrite projection hooks on writer modules and return a compatible adapter index."""
        from lucid2.edit.bake import DEFAULT_SAFETENSORS_PATTERNS

        self.detach_hooks()
        torch = self._torch
        basis_res = build_basis(dirs, basis_spec)
        C0 = basis_res.basis.astype(np.float64)
        K = C0.shape[1]

        comp_patterns: Dict[str, List[re.Pattern[str]]] = {}
        norm_patterns: Dict[str, Optional[re.Pattern[str]]] = {}
        for comp in model_cfg.components:
            pats = list(comp.safetensors_patterns) or list(DEFAULT_SAFETENSORS_PATTERNS.get(comp.name, []))
            comp_patterns[comp.name] = [re.compile(p) for p in pats]
            norm_patterns[comp.name] = (
                re.compile(comp.post_norm_safetensors_pattern)
                if comp.post_norm_safetensors_pattern
                else None
            )

        gains_by_slot: Dict[Tuple[int, str], np.ndarray] = {}
        if model_cfg.use_post_norm_gains:
            mod_by_name = dict(self.model.named_modules())
            seen_names: set[str] = set()
            named_tensors: List[Tuple[str, Any]] = list(self.model.named_parameters())
            if hasattr(self.model, "named_buffers"):
                named_tensors.extend(self.model.named_buffers())
            for pname, param in named_tensors:
                if pname in seen_names:
                    continue
                seen_names.add(pname)
                for cname, npat in norm_patterns.items():
                    if npat is None:
                        continue
                    m = npat.match(pname)
                    if m:
                        g = param.detach().float().cpu().numpy().ravel()
                        owner = mod_by_name.get(pname.rsplit(".", 1)[0])
                        cls_name = type(owner).__name__.lower() if owner is not None else ""
                        if ("gemma" in cls_name and "gemma4" not in cls_name and "rmsnorm" in cls_name) or bool(getattr(owner, "zero_centered", False)):
                            g = g + 1.0
                        slot = (int(m.group(1)), cname)
                        gains_by_slot[slot] = g if slot not in gains_by_slot else (gains_by_slot[slot] * g)

        fused_exp_pats = [
            re.compile(r"^(?:model\.(?:language_model\.)?|language_model\.(?:model\.)?)layers\.(\d+)\.(?:(?:mlp|feed_forward|block_sparse_moe)\.)?experts$"),
            re.compile(r"^backbone\.layers\.(\d+)\.mixer\.experts$"),
        ]
        layer_lo = model_cfg.layer_lo
        layer_hi = model_cfg.resolved_layer_hi()
        self._module_map.clear()
        for mod_name, mod in self.model.named_modules():
            wname = f"{mod_name}.weight"
            matched = False
            for cname, pats in comp_patterns.items():
                for pat in pats:
                    m = pat.match(wname)
                    if m:
                        il = int(m.group(1))
                        if layer_lo <= il < layer_hi:
                            self._module_map.setdefault((il, cname), []).append(mod)
                        matched = True
                        break
                if matched:
                    break
            if not matched and "exp" in comp_patterns and not isinstance(mod, torch.nn.ModuleList) and hasattr(mod, "down_proj"):
                for fpat in fused_exp_pats:
                    m = fpat.match(mod_name)
                    if m:
                        il = int(m.group(1))
                        if layer_lo <= il < layer_hi:
                            self._module_map.setdefault((il, "exp"), []).append(mod)
                        break

        self._adapter_index = []
        self._id_to_slot.clear()
        self._basis_tensors.clear()

        for (il, cname) in sorted(self._module_map):
            g = gains_by_slot.get((il, cname))
            C_layer = basis_res.basis_for_layer(il).astype(np.float64)
            P = gain_corrected_basis(C_layer, g).astype(np.float32)
            mods = self._module_map[(il, cname)]
            dev = next(mods[0].parameters()).device
            self._basis_tensors[(il, cname)] = torch.tensor(P, dtype=torch.float32, device=dev)

            for ci in range(K):
                aid = len(self._adapter_index)
                self._adapter_index.append({
                    "id": aid,
                    "file": f"hook_c{ci}_l{il}_{cname}",
                    "cand": ci,
                    "point": basis_res.candidate_names[ci],
                    "layer": il,
                    "comp": cname,
                })
                self._id_to_slot[aid] = (il, cname, ci)

            for mod in mods:
                self._handles.append(mod.register_forward_hook(self._make_hook(il, cname)))

        return list(self._adapter_index)

    def _make_hook(self, il: int, cname: str):
        def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
            scales = self._active_scales.get((il, cname))
            if not scales:
                return out
            tensor = out[0] if isinstance(out, tuple) else out
            P = self._basis_tensors[(il, cname)].to(dtype=tensor.dtype, device=tensor.device)
            idx = list(scales.keys())
            s_vec = self._torch.tensor([scales[i] for i in idx], dtype=tensor.dtype, device=tensor.device)
            P_sub = P[:, idx]
            proj = self._torch.matmul(tensor, P_sub) * s_vec
            edited = tensor - self._torch.matmul(proj, P_sub.T)
            if self.norm_preserving:
                n0 = tensor.norm(dim=-1, keepdim=True)
                n1 = edited.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                edited = edited * (n0 / n1).clamp(1.0, 1.5)
            if isinstance(out, tuple):
                return (edited,) + out[1:]
            return edited

        return _hook

    def detach_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def health(self) -> bool:
        return True

    def _set_lora(self, lora: Optional[List[Dict[str, Any]]]) -> None:
        self._active_scales.clear()
        if not lora:
            return
        for item in lora:
            s = float(item.get("scale", 0.0))
            if abs(s) <= 1e-6:
                continue
            slot = self._id_to_slot.get(int(item["id"]))
            if slot is None:
                continue
            il, cname, ci = slot
            self._active_scales.setdefault((il, cname), {})[ci] = s

    def complete(
        self,
        prompt: str,
        *,
        lora: Optional[List[Dict[str, Any]]] = None,
        n_predict: int = 48,
        n_probs: int = 0,
        temperature: float = 0.0,
        top_k: int = 1,
        cache_prompt: bool = False,
    ) -> Dict[str, Any]:
        return self.complete_many(
            [prompt],
            lora=lora,
            n_predict=n_predict,
            n_probs=n_probs,
            temperature=temperature,
            top_k=top_k,
        )[0]

    def complete_many(
        self,
        prompts: Sequence[str],
        *,
        lora: Optional[List[Dict[str, Any]]] = None,
        n_predict: int = 48,
        n_probs: int = 0,
        temperature: float = 0.0,
        top_k: int = 1,
        workers: int = 1,
    ) -> List[Dict[str, Any]]:
        """Evaluate a list of prompts in GPU batches sharing the same active LoRA hook scales."""
        if not prompts:
            return []
        torch = self._torch
        self._set_lora(lora)
        results: List[Dict[str, Any]] = []
        bsz = max(1, self.batch_size)
        try:
            with torch.no_grad():
                for start in range(0, len(prompts), bsz):
                    chunk = list(prompts[start : start + bsz])
                    enc = self.tokenizer(
                        chunk,
                        return_tensors="pt",
                        padding=True,
                        add_special_tokens=False,
                        return_token_type_ids=False,
                    )
                    enc = {k: v.to(self._first_device) for k, v in enc.items()}
                    prompt_len = enc["input_ids"].shape[1]

                    if n_probs > 0 and n_predict <= 1:
                        logits = self.model(**enc, use_cache=False).logits[:, -1, :].float()
                        log_probs = torch.log_softmax(logits, dim=-1)
                        k = min(int(n_probs), log_probs.shape[-1])
                        vals, ids = torch.topk(log_probs, k=k, dim=-1)
                        for b in range(len(chunk)):
                            top_list = [
                                {"token": self.tokenizer.decode([int(tid)]), "logprob": float(val)}
                                for val, tid in zip(vals[b].tolist(), ids[b].tolist())
                            ]
                            next_text = self.tokenizer.decode(
                                [int(ids[b, 0].item())],
                                skip_special_tokens=not self.special_tokens,
                            )
                            results.append({
                                "content": next_text,
                                "completion_probabilities": [{"top_logprobs": top_list}],
                            })
                    else:
                        gen_kwargs: Dict[str, Any] = {
                            "max_new_tokens": int(n_predict),
                            "do_sample": temperature > 0.0,
                            "pad_token_id": self.tokenizer.pad_token_id,
                        }
                        if temperature > 0.0:
                            gen_kwargs["temperature"] = float(temperature)
                            if top_k > 0:
                                gen_kwargs["top_k"] = int(top_k)
                        out_ids = self.model.generate(**enc, **gen_kwargs)
                        for b in range(len(chunk)):
                            new_tokens = out_ids[b, prompt_len:]
                            text = self.tokenizer.decode(new_tokens, skip_special_tokens=not self.special_tokens)
                            results.append({"content": text})
            return results
        finally:
            self._active_scales.clear()

    def run_batch(self, fn: Callable[[T], R], items: Sequence[T], workers: int = 1) -> List[R]:
        # Hooks mutate instance-level active scales, so generic callbacks run sequentially
        return [fn(x) for x in items]
