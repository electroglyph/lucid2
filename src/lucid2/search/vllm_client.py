"""vLLM inference client with worker-level subspace projection hooks for fast batched search & verification.

Uses vLLM's continuous batching, PagedAttention, FlashAttention/FP8 kernels, prefix caching,
and Tensor Parallelism while applying exact per-trial directional projections
`y' = y - ((y @ P) * s) @ P^T` via `worker_extension_cls` + `collective_rpc` without reloading weights.
"""

from __future__ import annotations

import gc
import importlib.util
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TypeVar

import numpy as np

from lucid2.analysis.basis import build_basis, gain_corrected_basis
from lucid2.analysis.directions import DirectionSet
from lucid2.config import ModelConfig

T = TypeVar("T")
R = TypeVar("R")

_VLLM_FUSED_EXP_PATTERNS: Tuple[str, ...] = (
    r"^(?:model\.(?:language_model\.)?|language_model\.(?:model\.)?)layers\.(\d+)\.(?:(?:mlp|feed_forward|block_sparse_moe)\.)?experts$",
    r"^backbone\.layers\.(\d+)\.mixer\.experts$",
)


def _default_vllm_max_model_len(model_path: str, cap: int = 4096) -> int:
    """Cap vLLM max_model_len to avoid KV-cache OOM on 128K-1M context models during short search generations."""
    try:
        import json as _json
        cfg_p = Path(model_path) / "config.json"
        if cfg_p.exists():
            raw = _json.loads(cfg_p.read_text(encoding="utf-8"))
            tc = raw.get("text_config", raw)
            for key in ("max_position_embeddings", "n_positions", "seq_length", "model_max_length"):
                val = tc.get(key) or raw.get(key)
                if isinstance(val, int) and val > 0:
                    return min(cap, val)
    except Exception:
        pass
    return cap


def is_vllm_available() -> bool:
    """Return True when `vllm` is installed and a CUDA GPU is available."""
    try:
        if importlib.util.find_spec("vllm") is None:
            return False
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _match_vllm_writer_modules(
    model: Any,
    comp_specs: Sequence[Dict[str, Any]],
    layer_lo: int,
    layer_hi: int,
) -> Dict[Tuple[int, str], List[Any]]:
    """Match writer submodules on a vLLM worker model, including fused MoE expert layers."""
    from lucid2.edit.bake import DEFAULT_SAFETENSORS_PATTERNS

    comp_patterns: Dict[str, List[re.Pattern[str]]] = {}
    for spec in comp_specs:
        cname = str(spec["name"])
        pats = list(spec.get("safetensors_patterns") or []) or list(DEFAULT_SAFETENSORS_PATTERNS.get(cname, []))
        comp_patterns[cname] = [re.compile(p) for p in pats]
    fused_exp_pats = [re.compile(p) for p in _VLLM_FUSED_EXP_PATTERNS]

    module_map: Dict[Tuple[int, str], List[Any]] = {}
    for mod_name, mod in model.named_modules():
        if not mod_name:
            continue
        wname = f"{mod_name}.weight"
        matched = False
        for cname, pats in comp_patterns.items():
            for pat in pats:
                m = pat.match(wname)
                if m:
                    il = int(m.group(1))
                    if layer_lo <= il < layer_hi:
                        module_map.setdefault((il, cname), []).append(mod)
                    matched = True
                    break
            if matched:
                break
        if not matched and "exp" in comp_patterns:
            for fpat in fused_exp_pats:
                m = fpat.match(mod_name)
                if m:
                    il = int(m.group(1))
                    if layer_lo <= il < layer_hi:
                        module_map.setdefault((il, "exp"), []).append(mod)
                    break
    return module_map


def _collect_post_norm_gains(
    model: Any,
    comp_specs: Sequence[Dict[str, Any]],
) -> Dict[Tuple[int, str], np.ndarray]:
    """Collect post-norm gain vectors from a worker model, handling Gemma zero-centered RMSNorm."""
    norm_patterns: Dict[str, re.Pattern[str]] = {}
    for spec in comp_specs:
        npat = spec.get("post_norm_safetensors_pattern")
        if npat:
            norm_patterns[str(spec["name"])] = re.compile(str(npat))
    if not norm_patterns:
        return {}

    mod_by_name = dict(model.named_modules())
    gains: Dict[Tuple[int, str], np.ndarray] = {}
    seen_names: set[str] = set()
    named_tensors: List[Tuple[str, Any]] = list(model.named_parameters())
    if hasattr(model, "named_buffers"):
        named_tensors.extend(model.named_buffers())
    for pname, param in named_tensors:
        if pname in seen_names:
            continue
        seen_names.add(pname)
        for cname, npat in norm_patterns.items():
            m = npat.match(pname)
            if m:
                g = param.detach().float().cpu().numpy().ravel()
                owner = mod_by_name.get(pname.rsplit(".", 1)[0])
                cls_name = type(owner).__name__.lower() if owner is not None else ""
                if ("gemma" in cls_name and "gemma4" not in cls_name and "rmsnorm" in cls_name) or bool(getattr(owner, "zero_centered", False)):
                    g = g + 1.0
                slot = (int(m.group(1)), cname)
                gains[slot] = g if slot not in gains else (gains[slot] * g)
    return gains


class Lucid2VLLMWorkerExtension:
    """Mixin loaded by vLLM workers via `worker_extension_cls` for zero-reload subspace hooks."""

    def _lucid2_get_model(self) -> Any:
        if hasattr(self, "get_model"):
            return self.get_model()
        runner = getattr(self, "model_runner", None)
        if runner is not None and hasattr(runner, "model"):
            return runner.model
        raise RuntimeError("Could not locate PyTorch model on vLLM worker")

    def lucid2_detach_hooks(self) -> int:
        handles = getattr(self, "_lucid2_handles", None) or []
        n = len(handles)
        for h in handles:
            h.remove()
        self._lucid2_handles = []
        self._lucid2_basis = {}
        self._lucid2_active_scales = {}
        return n

    def lucid2_attach_basis(
        self,
        basis_list: List[Any],
        layer_lo: int,
        layer_hi: int,
        comp_specs: List[Dict[str, Any]],
        use_post_norm_gains: bool,
        norm_preserving: bool = False,
    ) -> List[Tuple[int, str]]:
        """Register forward projection hooks on matching residual-writer modules inside this worker."""
        import torch

        self.lucid2_detach_hooks()
        model = self._lucid2_get_model()
        C_arr = np.asarray(basis_list, dtype=np.float64)  # (n_embd, K) or (n_layer, n_embd, K)
        self._lucid2_norm_preserving = bool(norm_preserving)

        module_map = _match_vllm_writer_modules(model, comp_specs, int(layer_lo), int(layer_hi))
        gains_by_slot = _collect_post_norm_gains(model, comp_specs) if use_post_norm_gains else {}

        self._lucid2_basis: Dict[Tuple[int, str], Any] = {}
        self._lucid2_active_scales: Dict[Tuple[int, str], Dict[int, float]] = {}
        self._lucid2_handles: List[Any] = []

        attached_slots: List[Tuple[int, str]] = []
        for slot in sorted(module_map):
            il, cname = slot
            mods = module_map[slot]
            g = gains_by_slot.get(slot)
            C_layer = C_arr[il] if (C_arr.ndim == 3 and il < C_arr.shape[0]) else (C_arr[-1] if C_arr.ndim == 3 else C_arr)
            P = gain_corrected_basis(C_layer, g).astype(np.float32)

            dev = None
            for mod in mods:
                try:
                    dev = next(mod.parameters()).device
                    break
                except StopIteration:
                    continue
            if dev is None:
                try:
                    dev = next(model.parameters()).device
                except StopIteration:
                    dev = torch.device("cpu")

            self._lucid2_basis[slot] = torch.tensor(P, dtype=torch.float32, device=dev)
            attached_slots.append(slot)

            for mod in mods:
                self._lucid2_handles.append(mod.register_forward_hook(self._lucid2_make_hook(slot)))

        return attached_slots

    def _lucid2_make_hook(self, slot: Tuple[int, str]):
        import torch

        def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
            scales = self._lucid2_active_scales.get(slot)
            if not scales:
                return out
            is_tuple = isinstance(out, tuple)
            tensor = out[0] if is_tuple else out
            if not isinstance(tensor, torch.Tensor):
                return out
            P = self._lucid2_basis[slot]
            if P.device != tensor.device or P.dtype != tensor.dtype:
                P = P.to(device=tensor.device, dtype=tensor.dtype)
            idx = list(scales.keys())
            s_vec = torch.tensor([scales[i] for i in idx], dtype=tensor.dtype, device=tensor.device)
            P_sub = P[:, idx]
            proj = torch.matmul(tensor, P_sub) * s_vec
            edited = tensor - torch.matmul(proj, P_sub.T)
            if getattr(self, "_lucid2_norm_preserving", False):
                n0 = tensor.norm(dim=-1, keepdim=True)
                n1 = edited.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                edited = edited * (n0 / n1).clamp(1.0, 1.5)
            if is_tuple:
                return (edited,) + out[1:]
            return edited

        return _hook

    def lucid2_set_scales(self, active_entries: List[List[Any]]) -> bool:
        """Update active per-(layer, component) candidate scales from msgpack/pickle-safe list triples."""
        parsed: Dict[Tuple[int, str], Dict[int, float]] = {}
        for il, cname, pairs in active_entries:
            parsed[(int(il), str(cname))] = {int(ci): float(val) for ci, val in pairs}
        self._lucid2_active_scales = parsed
        return True


class VLLMInferenceClient:
    """In-process vLLM client supporting continuous batching, Tensor Parallelism, and dynamic projection hooks."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        dtype: str = "auto",
        tensor_parallel_size: int = 0,
        gpu_memory_utilization: float = 0.90,
        max_model_len: Optional[int] = None,
        max_logprobs: int = 64,
        load_in_4bit: bool = False,
        trust_remote_code: bool = False,
        special_tokens: bool = False,
        enable_prefix_caching: bool = True,
        norm_preserving: bool = False,
        llm: Optional[Any] = None,
        tokenizer: Optional[Any] = None,
    ) -> None:
        self.model_path = str(model_path)
        self.special_tokens = bool(special_tokens)
        self.max_logprobs = max(40, int(max_logprobs))
        self.enable_prefix_caching = bool(enable_prefix_caching)
        self.norm_preserving = bool(norm_preserving)
        self._owns_llm = llm is None

        if llm is not None:
            self.llm = llm
            self.tokenizer = tokenizer if tokenizer is not None else llm.get_tokenizer()
        else:
            # Avoid FlashInfer JIT sampling failures on CUDA <12.8 toolkits (Lucid2 uses greedy decoding).
            os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
            try:
                import torch
                from vllm import LLM
            except ImportError as exc:
                raise ImportError(
                    "vLLM backend requires vllm (Linux + CUDA): pip install 'lucid2-toolkit[vllm]'. "
                    "Or switch to --backend hf_torch (PyTorch) or pass a GGUF with --backend llama_cpp (no PyTorch/vLLM needed)."
                ) from exc

            tp = int(tensor_parallel_size)
            if tp <= 0:
                tp = max(1, int(torch.cuda.device_count())) if torch.cuda.is_available() else 1

            llm_kwargs: Dict[str, Any] = {
                "model": self.model_path,
                "dtype": dtype,
                "tensor_parallel_size": tp,
                "gpu_memory_utilization": float(gpu_memory_utilization),
                "enforce_eager": True,
                "max_logprobs": self.max_logprobs,
                "enable_prefix_caching": self.enable_prefix_caching,
                "trust_remote_code": bool(trust_remote_code),
                "worker_extension_cls": "lucid2.search.vllm_client.Lucid2VLLMWorkerExtension",
            }
            resolved_max_len = (
                int(max_model_len)
                if (max_model_len is not None and int(max_model_len) > 0)
                else _default_vllm_max_model_len(self.model_path)
            )
            llm_kwargs["max_model_len"] = resolved_max_len
            if load_in_4bit:
                llm_kwargs["quantization"] = "bitsandbytes"
                llm_kwargs["load_format"] = "bitsandbytes"

            self.llm = LLM(**llm_kwargs)
            self.tokenizer = tokenizer if tokenizer is not None else self.llm.get_tokenizer()

        self._adapter_index: List[Dict[str, Any]] = []
        self._id_to_slot: Dict[int, Tuple[int, str, int]] = {}
        self._last_scales_key: Optional[Tuple[Tuple[int, str, Tuple[Tuple[int, float], ...]], ...]] = None

    def __enter__(self) -> "VLLMInferenceClient":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def close(self) -> None:
        """Detach worker hooks and release vLLM engine GPU memory."""
        if getattr(self, "llm", None) is None:
            return
        try:
            self.detach_hooks()
        except Exception:
            pass
        if self._owns_llm:
            llm_obj = self.llm
            self.llm = None
            try:
                del llm_obj
            except Exception:
                pass
            try:
                from vllm.distributed.parallel_state import destroy_model_parallel
                destroy_model_parallel()
            except Exception:
                pass
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def attach_basis(
        self,
        dirs: DirectionSet,
        basis_spec: str,
        model_cfg: ModelConfig,
    ) -> List[Dict[str, Any]]:
        """Register zero-rewrite projection hooks on all vLLM workers and return an adapter index."""
        basis_res = build_basis(dirs, basis_spec)
        C_payload = (
            basis_res.per_layer_basis.astype(np.float64)
            if basis_res.is_per_layer and basis_res.per_layer_basis is not None
            else basis_res.basis.astype(np.float64)
        )
        K = basis_res.rank

        comp_specs = [
            {
                "name": comp.name,
                "safetensors_patterns": list(comp.safetensors_patterns),
                "post_norm_safetensors_pattern": comp.post_norm_safetensors_pattern,
            }
            for comp in model_cfg.components
        ]
        layer_lo = int(model_cfg.layer_lo)
        layer_hi = int(model_cfg.resolved_layer_hi())

        per_worker = self.llm.collective_rpc(
            "lucid2_attach_basis",
            args=(C_payload.tolist(), layer_lo, layer_hi, comp_specs, bool(model_cfg.use_post_norm_gains), bool(self.norm_preserving)),
        )
        all_slots = sorted({(int(il), str(cname)) for slots in per_worker for il, cname in (slots or [])})

        self._adapter_index = []
        self._id_to_slot.clear()
        for il, cname in all_slots:
            for ci in range(K):
                aid = len(self._adapter_index)
                self._adapter_index.append({
                    "id": aid,
                    "file": f"vllm_hook_c{ci}_l{il}_{cname}",
                    "cand": ci,
                    "point": basis_res.candidate_names[ci],
                    "layer": il,
                    "comp": cname,
                })
                self._id_to_slot[aid] = (il, cname, ci)

        self._last_scales_key = None
        self._set_lora(None)
        return list(self._adapter_index)

    def detach_hooks(self) -> None:
        if getattr(self, "llm", None) is not None:
            self.llm.collective_rpc("lucid2_detach_hooks")
        self._last_scales_key = None

    def health(self) -> bool:
        return getattr(self, "llm", None) is not None

    def _set_lora(self, lora: Optional[List[Dict[str, Any]]]) -> None:
        active: Dict[Tuple[int, str], Dict[int, float]] = {}
        if lora:
            for item in lora:
                s = float(item.get("scale", 0.0))
                if abs(s) <= 1e-6:
                    continue
                slot = self._id_to_slot.get(int(item["id"]))
                if slot is None:
                    continue
                il, cname, ci = slot
                active.setdefault((il, cname), {})[ci] = s

        key = tuple(
            (il, cname, tuple(sorted((ci, round(val, 8)) for ci, val in d.items())))
            for (il, cname), d in sorted(active.items())
        )
        if key == self._last_scales_key:
            return
        payload = [
            [il, cname, [[ci, val] for ci, val in sorted(d.items())]]
            for (il, cname), d in sorted(active.items())
        ]
        self.llm.collective_rpc("lucid2_set_scales", args=(payload,))
        if self.enable_prefix_caching and hasattr(self.llm, "reset_prefix_cache"):
            self.llm.reset_prefix_cache()
        self._last_scales_key = key

    def _encode_prompts(self, prompts: Sequence[str]) -> List[Dict[str, List[int]]]:
        """Pre-tokenize without adding extra BOS tokens so chat-templated prompts match HF/llama.cpp."""
        out: List[Dict[str, List[int]]] = []
        for p in prompts:
            ids = self.tokenizer.encode(p, add_special_tokens=False)
            out.append({"prompt_token_ids": [int(t) for t in ids]})
        return out

    def _make_sampling_params(
        self,
        *,
        n_predict: int,
        n_probs: int,
        temperature: float,
        top_k: int,
    ) -> Any:
        try:
            from vllm import SamplingParams
        except ImportError:
            # Allows unit tests with injected mock LLM to run without vllm installed
            from types import SimpleNamespace
            return SimpleNamespace(
                max_tokens=int(n_predict),
                temperature=float(temperature),
                top_k=int(top_k) if temperature > 0.0 and top_k > 0 else -1,
                logprobs=min(int(n_probs), self.max_logprobs) if n_probs > 0 else None,
                skip_special_tokens=not self.special_tokens,
            )

        kwargs: Dict[str, Any] = {
            "max_tokens": max(1, int(n_predict)),
            "temperature": float(temperature),
            "skip_special_tokens": not self.special_tokens,
        }
        if temperature > 0.0 and top_k > 0:
            kwargs["top_k"] = int(top_k)
        if n_probs > 0:
            kwargs["logprobs"] = min(int(n_probs), self.max_logprobs)
        return SamplingParams(**kwargs)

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
        """Evaluate all prompts in a single continuous-batched vLLM generation call."""
        if not prompts:
            return []
        self._set_lora(lora)
        prompt_inputs = self._encode_prompts(prompts)
        want_kl = n_probs > 0 and n_predict <= 1
        sp = self._make_sampling_params(
            n_predict=1 if want_kl else n_predict,
            n_probs=n_probs if want_kl else 0,
            temperature=0.0 if want_kl else temperature,
            top_k=top_k,
        )
        try:
            outputs = self.llm.generate(prompt_inputs, sp, use_tqdm=False)
        except TypeError:
            outputs = self.llm.generate(prompt_inputs, sp)

        results: List[Dict[str, Any]] = []
        for req_out in outputs:
            first = req_out.outputs[0]
            rec: Dict[str, Any] = {"content": first.text}
            if want_kl:
                step_lps = first.logprobs[0] if getattr(first, "logprobs", None) else {}
                items = []
                for tid, lp_obj in step_lps.items():
                    lp_val = float(lp_obj.logprob if hasattr(lp_obj, "logprob") else lp_obj)
                    tok_str = getattr(lp_obj, "decoded_token", None)
                    if tok_str is None:
                        tok_str = self.tokenizer.decode([int(tid)])
                    items.append({"token": tok_str, "logprob": lp_val})
                items.sort(key=lambda x: x["logprob"], reverse=True)
                rec["completion_probabilities"] = [{"top_logprobs": items}]
            results.append(rec)
        return results

    def run_batch(self, fn: Callable[[T], R], items: Sequence[T], workers: int = 1) -> List[R]:
        return [fn(x) for x in items]
