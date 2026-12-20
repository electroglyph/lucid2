from lucid.search.adapters import AdapterBuildResult, build_rank1_adapters
from lucid.search.client import (
    ComponentPreflightResult,
    LlamaServerClient,
    ManagedLlamaServer,
    measure_kl_noise_floor,
    preflight_check_lora_routing,
    resolve_gguf_entrypoint,
)
from lucid.search.hf_client import HFTorchInferenceClient
from lucid.search.vllm_client import LucidVLLMWorkerExtension, VLLMInferenceClient, is_vllm_available
from lucid.search.interactive import (
    format_pareto_table,
    interactive_select_trial,
    run_chat_repl,
)
from lucid.search.kernels import (
    KERNELS,
    build_lora_scales_for_params,
    compute_scales_matrix,
)
from lucid.search.optimizer import (
    TrialRecord,
    compute_pareto_front,
    select_pareto_knee,
)
from lucid.search.verify import verify_run

from .runner import run_search

__all__ = [
    "AdapterBuildResult",
    "ComponentPreflightResult",
    "HFTorchInferenceClient",
    "KERNELS",
    "LlamaServerClient",
    "LucidVLLMWorkerExtension",
    "ManagedLlamaServer",
    "TrialRecord",
    "VLLMInferenceClient",
    "build_lora_scales_for_params",
    "build_rank1_adapters",
    "compute_pareto_front",
    "compute_scales_matrix",
    "format_pareto_table",
    "interactive_select_trial",
    "is_vllm_available",
    "measure_kl_noise_floor",
    "preflight_check_lora_routing",
    "resolve_gguf_entrypoint",
    "run_chat_repl",
    "run_search",
    "select_pareto_knee",
    "verify_run",
]
