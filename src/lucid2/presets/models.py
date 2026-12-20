"""Built-in architecture presets and checkpoint/GGUF auto-discovery."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from lucid2.config import ComponentConfig, JudgeConfig, ModelConfig, ModeConfig, ProjectConfig, PromptConfig
from lucid2.eval.judges import GIGACHAT_RU_REFUSAL_MARKERS
from lucid2.registry import Registry


@dataclass
class ArchPreset:
    """Reusable architectural preset for a model family."""

    name: str
    arch: str
    description: str
    components: List[Dict[str, Any]]
    use_post_norm_gains: bool = False
    capture_points_mode: str = "auto"
    end_think_token: str = "</think>"
    request_special_tokens: bool = False
    default_modes: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    default_extra_markers: Tuple[str, ...] = ()
    index_filename: Optional[str] = None
    scale_suffix: Optional[str] = None
    ue8m0_scales: Optional[bool] = None
    default_basis_spec: Optional[str] = None


PRESETS: Registry[ArchPreset] = Registry("preset")


def _std_attn(extra_gguf: List[str] | None = None, extra_st: List[str] | None = None,
              post_norm_gguf: str | None = None, post_norm_st: str | None = None,
              label: str = "attention output") -> Dict[str, Any]:
    return {
        "name": "attn",
        "label": label,
        "gguf_suffixes": [".attn_output.weight", *(extra_gguf or [])],
        "safetensors_patterns": [
            r"^(?:model\.(?:language_model\.)?|language_model\.(?:model\.)?)layers\.(\d+)\.(?:self_attn\.o_proj|linear_attn\.(?:out_proj|o_proj)|attention\.o_proj|attention\.dense)\.weight$",
            *(extra_st or []),
        ],
        "post_norm_gguf_suffix": post_norm_gguf,
        "post_norm_safetensors_pattern": post_norm_st,
    }


def _std_mlp(extra_gguf: List[str] | None = None, extra_st: List[str] | None = None,
             post_norm_gguf: str | None = None, post_norm_st: str | None = None,
             label: str = "MLP / shared-expert down") -> Dict[str, Any]:
    return {
        "name": "mlp",
        "label": label,
        "gguf_suffixes": [".ffn_down_shexp.weight", ".ffn_down.weight", *(extra_gguf or [])],
        "safetensors_patterns": [
            r"^(?:model\.(?:language_model\.)?|language_model\.(?:model\.)?)layers\.(\d+)\.(?:mlp|feed_forward)\.(?:shared_experts?\.down_proj|down_proj)\.weight$",
            *(extra_st or []),
        ],
        "post_norm_gguf_suffix": post_norm_gguf,
        "post_norm_safetensors_pattern": post_norm_st,
    }


def _std_exp(extra_st: List[str] | None = None,
             post_norm_gguf: str | None = None, post_norm_st: str | None = None,
             label: str = "routed experts down") -> Dict[str, Any]:
    return {
        "name": "exp",
        "label": label,
        "gguf_suffixes": [".ffn_down_exps.weight"],
        "safetensors_patterns": [
            r"^(?:model\.(?:language_model\.)?|language_model\.(?:model\.)?)layers\.(\d+)\.(?:mlp|feed_forward)\.experts\.\d+\.down_proj\.weight$",
            r"^(?:model\.(?:language_model\.)?|language_model\.(?:model\.)?)layers\.(\d+)\.(?:(?:mlp|feed_forward)\.)?experts\.down_proj(?:\.weight)?$",
            *(extra_st or []),
        ],
        "post_norm_gguf_suffix": post_norm_gguf,
        "post_norm_safetensors_pattern": post_norm_st,
    }


_SANDWICH_ATTN_NORM_ST = r"^(?:model\.(?:language_model\.)?|language_model\.(?:model\.)?)layers\.(\d+)\.(?:post_attention_layernorm|post_self_attn_layernorm)\.weight$"
_SANDWICH_FFW_NORM_ST = r"^(?:model\.(?:language_model\.)?|language_model\.(?:model\.)?)layers\.(\d+)\.(?:post_feedforward_layernorm|post_mlp_layernorm)\.weight$"


PRESETS.register("llama", ArchPreset(
    name="llama",
    arch="llama",
    description="Standard pre-norm dense/MoE Transformer (Llama, Qwen2/3, Mistral, Gemma-style HF layout)",
    components=[_std_attn(), _std_mlp()],
))

PRESETS.register("qwen4exp", ArchPreset(
    name="qwen4exp",
    arch="qwen4exp",
    description="Qwen3.8-Flash-Next hybrid linear-attention + full-attention MoE with hyper-connections",
    components=[
        _std_attn(extra_gguf=[".ssm_out.weight"], label="attn o_proj / linear out_proj"),
        _std_mlp(label="shared-expert / dense down_proj"),
    ],
    capture_points_mode="hyper_connection",
    default_modes={"chat": {"template_kwargs": {"enable_thinking": False}}, "think": {"template_kwargs": {}}},
))

PRESETS.register("qwen4-moe", ArchPreset(
    name="qwen4-moe",
    arch="qwen4exp",
    description="Qwen4 MoE (35B-A3B: 3:1 GatedDeltaNet + QSA sparse attention, 4-stream hyper-connections, PLE, BF16/FP8/GGUF)",
    components=[
        _std_attn(extra_gguf=[".ssm_out.weight"], label="QSA self_attn o_proj / GatedDeltaNet linear_attn out_proj"),
        _std_mlp(label="shared_expert down_proj"),
        _std_exp(label="routed experts down_proj"),
    ],
    capture_points_mode="hyper_connection",
    end_think_token="</think>",
    default_modes={
        "chat": {"template_kwargs": {"enable_thinking": False}},
        "think": {"template_kwargs": {"enable_thinking": True}},
    },
))

PRESETS.register("gigachat4", ArchPreset(
    name="gigachat4",
    arch="gigachat4",
    description="GigaChat 4 37B-A4B / 708B-A41B: DSA/MLA + GatedDeltaNet hybrid MoE with gated sandwich norms and MTP",
    components=[
        _std_attn(
            extra_gguf=[".ssm_out.weight"],
            post_norm_gguf=".post_attention_norm.weight",
            post_norm_st=_SANDWICH_ATTN_NORM_ST,
            label="attn_output (DSA/MLA) / ssm_out (GatedDeltaNet)",
        ),
        _std_mlp(
            post_norm_gguf=".post_ffw_norm.weight",
            post_norm_st=_SANDWICH_FFW_NORM_ST,
            label="shared-expert / dense down_proj",
        ),
        _std_exp(
            post_norm_gguf=".post_ffw_norm.weight",
            post_norm_st=_SANDWICH_FFW_NORM_ST,
            label="routed experts down_proj",
        ),
    ],
    use_post_norm_gains=True,
    end_think_token="</think>",
    request_special_tokens=True,
    default_modes={
        "chat": {"template_kwargs": {"reasoning": False}},
        "think": {"template_kwargs": {"reasoning": True}},
    },
    default_extra_markers=GIGACHAT_RU_REFUSAL_MARKERS,
))

PRESETS.register("qwen38-max", ArchPreset(
    name="qwen38-max",
    arch="qwen35moe",
    description="Qwen3.8-Max / Qwen3.5-MoE / Qwen3-Next hybrid linear-attention + full-attention MoE",
    components=[
        _std_attn(extra_gguf=[".ssm_out.weight"], label="attn o_proj / linear out_proj"),
        _std_mlp(label="shared-expert / dense down_proj"),
    ],
    default_modes={
        "chat": {"template_kwargs": {"enable_thinking": False}},
        "think": {"template_kwargs": {"enable_thinking": True}},
    },
))

PRESETS.register("qwen35", ArchPreset(
    name="qwen35",
    arch="qwen35",
    description="Qwen3.5 / Qwen3.8-27B hybrid linear-attention dense Transformer",
    components=[
        _std_attn(extra_gguf=[".ssm_out.weight"], label="attn o_proj / linear out_proj"),
        _std_mlp(label="dense mlp down_proj"),
    ],
    default_modes={
        "chat": {"template_kwargs": {"enable_thinking": False}},
        "think": {"template_kwargs": {"enable_thinking": True}},
    },
))

PRESETS.register("glm4", ArchPreset(
    name="glm4",
    arch="glm4",
    description="GLM-4 / GLM-4.5 / GLM-4.7 / GLM-5 dense and MoE Transformers",
    components=[
        _std_attn(
            extra_st=[r"^transformer\.encoder\.layers\.(\d+)\.self_attention\.dense\.weight$"],
            post_norm_gguf=".post_attention_norm.weight",
            post_norm_st=_SANDWICH_ATTN_NORM_ST,
            label="attn o_proj / self_attention dense",
        ),
        _std_mlp(
            extra_st=[r"^transformer\.encoder\.layers\.(\d+)\.mlp\.dense_4h_to_h\.weight$"],
            post_norm_gguf=".post_ffw_norm.weight",
            post_norm_st=_SANDWICH_FFW_NORM_ST,
            label="shared-expert / dense down_proj",
        ),
    ],
    default_modes={
        "chat": {"template_kwargs": {"enable_thinking": False}},
        "think": {"template_kwargs": {"enable_thinking": True}},
    },
))

PRESETS.register("glm5-next", ArchPreset(
    name="glm5-next",
    arch="glm5-next",
    description="GLM-5.3-Flash KDA/DSA hybrid MoE with hyper-connections (FP8/BF16)",
    components=[
        _std_attn(label="KDA / DSA attn o_proj"),
        _std_mlp(label="shared-expert / dense down_proj"),
    ],
    capture_points_mode="hyper_connection",
    default_modes={"chat": {"template_kwargs": {"reasoning_effort": "low"}}, "think": {"template_kwargs": {}}},
))

PRESETS.register("bailingmoe3", ArchPreset(
    name="bailingmoe3",
    arch="bailingmoe3",
    description="Ling-3.1 / Ling-3.2-air KDA/MLA hybrid MoE (FP8, optional routed experts)",
    components=[
        _std_attn(label="KDA o_proj / MLA dense"),
        _std_mlp(label="shared / dense down_proj"),
        _std_exp(label="routed experts down_proj"),
    ],
    default_modes={
        "chat": {"template_kwargs": {"enable_thinking": False}},
        "think": {"template_kwargs": {"enable_thinking": True}},
    },
))

PRESETS.register("deepseek-v4", ArchPreset(
    name="deepseek-v4",
    arch="deepseek41",
    description="DeepSeek-V4.1 MoE with 4-stream hyper-connections, Engram, and FP8 UE8M0 32x32 block scales (attn.wo_b + shared_experts.w2)",
    components=[
        {
            "name": "attn",
            "label": "attn wo_b",
            "gguf_suffixes": [".attn_output_b.weight", ".attn_output.weight"],
            "safetensors_patterns": [r"^layers\.(\d+)\.attn\.wo_b\.weight$"],
        },
        {
            "name": "mlp",
            "label": "shared_experts w2",
            "gguf_suffixes": [".ffn_down_shexp.weight", ".ffn_down.weight"],
            "safetensors_patterns": [r"^layers\.(\d+)\.ffn\.(?:shared_experts\.w2|w2)\.weight$"],
        },
    ],
    capture_points_mode="hyper_connection",
    end_think_token="</think>",
    default_modes={
        "chat": {"template_kwargs": {"enable_thinking": False}},
        "think": {"template_kwargs": {"enable_thinking": True}},
    },
    scale_suffix=".scale",
    ue8m0_scales=True,
))

PRESETS.register("inkling2_loop", ArchPreset(
    name="inkling2_loop",
    arch="inkling2_loop",
    description="Inkling-2-Mini looped MoE with mixed NVFP4 + MXFP8 experts and BF16 attention",
    components=[
        {
            "name": "attn",
            "label": "attn wo_ud (BF16)",
            "gguf_suffixes": [".attn_output.weight"],
            "safetensors_patterns": [r"^model\.llm\.layers\.(\d+)\.attn\.wo_ud\.weight$"],
        },
        {
            "name": "exp",
            "label": "routed experts w2 (NVFP4/MXFP8)",
            "gguf_suffixes": [".ffn_down_exps.weight"],
            "safetensors_patterns": [r"^model\.llm\.layers\.(\d+)\.mlp\.experts\.w2_weight$"],
        },
    ],
    end_think_token="<|content_text|>",
    request_special_tokens=True,
    default_modes={
        "chat": {"template_kwargs": {"reasoning_effort": "none"}, "tail": "<|message_model|><|content_text|>"},
        "think": {"template_kwargs": {}, "tail": "<|message_model|>"},
    },
))

PRESETS.register("hy_v4_flash", ArchPreset(
    name="hy_v4_flash",
    arch="hy_v4_flash",
    description="Hy4-flash MoE with sandwich post-norms and latent routed_expert_up_proj writer",
    components=[
        _std_attn(
            post_norm_gguf=".post_attention_norm.weight",
            post_norm_st=r"^model\.layers\.(\d+)\.post_attention_layernorm\.weight$",
            label="attn o_proj (gain-corrected)",
        ),
        _std_mlp(
            post_norm_gguf=".post_ffw_norm.weight",
            post_norm_st=r"^model\.layers\.(\d+)\.post_feedforward_layernorm\.weight$",
            label="shared/dense down_proj (gain-corrected)",
        ),
        {
            "name": "rup",
            "label": "routed_expert_up_proj (gain-corrected)",
            "gguf_suffixes": [".ffn_routed_up.weight"],
            "safetensors_patterns": [r"^model\.(?:language_model\.)?layers\.(\d+)\.mlp\.routed_expert_up_proj\.weight$"],
            "post_norm_gguf_suffix": ".post_ffw_norm.weight",
            "post_norm_safetensors_pattern": r"^model\.layers\.(\d+)\.post_feedforward_layernorm\.weight$",
        },
    ],
    use_post_norm_gains=True,
    default_modes={
        "chat": {"template_kwargs": {"reasoning_effort": "no_think"}},
        "think": {"template_kwargs": {"reasoning_effort": "high"}},
    },
))

PRESETS.register("mistral", ArchPreset(
    name="mistral",
    arch="mistral",
    description="Mistral dense and multimodal Transformers (Mistral-7B/Nemo/Small-3/Devstral/Pixtral/Magistral)",
    components=[
        _std_attn(
            extra_st=[r"^layers\.(\d+)\.attention\.wo\.weight$"],
            label="attn o_proj / wo",
        ),
        _std_mlp(
            extra_st=[r"^layers\.(\d+)\.feed_forward\.w2\.weight$"],
            label="MLP down_proj / w2",
        ),
    ],
))

PRESETS.register("mixtral", ArchPreset(
    name="mixtral",
    arch="mixtral",
    description="Mixtral sparse MoE (8x7B / 8x22B) with routed block_sparse_moe expert writers",
    components=[
        _std_attn(label="attn o_proj"),
        _std_exp(
            extra_st=[r"^(?:model\.(?:language_model\.)?|language_model\.(?:model\.)?)layers\.(\d+)\.block_sparse_moe\.experts\.\d+\.w2\.weight$"],
            label="block_sparse_moe experts w2",
        ),
    ],
))

PRESETS.register("mistral-large4", ArchPreset(
    name="mistral-large4",
    arch="mistral-large4",
    description="Mistral-Large-4 1T MoE consolidated FP8 layout with UE8M0 qscale_weight sidecar scales",
    components=[
        {
            "name": "attn",
            "label": "attention wo",
            "gguf_suffixes": [".attn_output.weight"],
            "safetensors_patterns": [r"^layers\.(\d+)\.attention\.wo\.weight$"],
        },
        {
            "name": "mlp",
            "label": "shared_experts / feed_forward w2",
            "gguf_suffixes": [".ffn_down_shexp.weight", ".ffn_down.weight"],
            "safetensors_patterns": [r"^layers\.(\d+)\.(?:shared_experts|feed_forward)\.w2\.weight$"],
        },
    ],
    end_think_token="[/THINK]",
    index_filename="consolidated.safetensors.index.json",
    scale_suffix=".qscale_weight",
    ue8m0_scales=True,
))

PRESETS.register("qwen3", ArchPreset(
    name="qwen3",
    arch="qwen3",
    description="Qwen3 dense / Qwen3-VL / QwQ Transformers with enable_thinking modes",
    components=[
        _std_attn(label="attn o_proj"),
        _std_mlp(label="dense mlp down_proj"),
    ],
    default_modes={
        "chat": {"template_kwargs": {"enable_thinking": False}},
        "think": {"template_kwargs": {"enable_thinking": True}},
    },
))

PRESETS.register("qwen3-moe", ArchPreset(
    name="qwen3-moe",
    arch="qwen3moe",
    description="Qwen3-MoE / Qwen3-VL-MoE (30B-A3B / 235B-A22B / Coder-480B) routed-only MoE",
    components=[
        _std_attn(label="attn o_proj"),
        _std_exp(label="routed experts down_proj"),
    ],
    default_modes={
        "chat": {"template_kwargs": {"enable_thinking": False}},
        "think": {"template_kwargs": {"enable_thinking": True}},
    },
))

PRESETS.register("gemma", ArchPreset(
    name="gemma",
    arch="gemma3",
    description="Google Gemma 2 / Gemma 3 / Gemma 3n / PaliGemma with sandwich post-norm gains",
    components=[
        _std_attn(
            post_norm_gguf=".post_attention_norm.weight",
            post_norm_st=_SANDWICH_ATTN_NORM_ST,
            label="attn o_proj (gain-corrected)",
        ),
        _std_mlp(
            post_norm_gguf=".post_ffw_norm.weight",
            post_norm_st=_SANDWICH_FFW_NORM_ST,
            label="MLP down_proj (gain-corrected)",
        ),
        _std_exp(
            post_norm_gguf=".post_ffw_norm.weight",
            post_norm_st=_SANDWICH_FFW_NORM_ST,
            label="routed experts down_proj (gain-corrected)",
        ),
    ],
    use_post_norm_gains=True,
))

PRESETS.register("gemma4", ArchPreset(
    name="gemma4",
    arch="gemma4",
    description="Google Gemma 4 dense and MoE (E2B / E4B / 26B-A4B / 31B) with <channel|> thinking and sandwich norms",
    components=[
        _std_attn(
            post_norm_gguf=".post_attention_norm.weight",
            post_norm_st=_SANDWICH_ATTN_NORM_ST,
            label="attn o_proj (gain-corrected)",
        ),
        _std_mlp(
            post_norm_gguf=".post_ffw_norm.weight",
            post_norm_st=_SANDWICH_FFW_NORM_ST,
            label="MLP down_proj (gain-corrected)",
        ),
        _std_exp(
            post_norm_gguf=".post_ffw_norm.weight",
            post_norm_st=_SANDWICH_FFW_NORM_ST,
            label="routed experts down_proj (gain-corrected)",
        ),
    ],
    use_post_norm_gains=True,
    end_think_token="<channel|>",
    request_special_tokens=True,
    default_modes={
        "chat": {"template_kwargs": {"enable_thinking": False}},
        "think": {"template_kwargs": {"enable_thinking": True}, "tail": "<|channel>thought\n"},
    },
))

PRESETS.register("deepseek", ArchPreset(
    name="deepseek",
    arch="deepseek2",
    description="DeepSeek-V2 / V3 / V3.1 / V3.2 / R1 / Kimi-K2 MLA MoE (BF16 or FP8 _scale_inv)",
    components=[
        _std_attn(label="MLA attn o_proj"),
        _std_mlp(label="shared_experts / dense down_proj"),
    ],
    end_think_token="</think>",
))

PRESETS.register("llama4", ArchPreset(
    name="llama4",
    arch="llama4",
    description="Meta Llama 4 Scout / Maverick multimodal MoE (feed_forward.shared_expert + dense)",
    components=[
        _std_attn(label="attn o_proj"),
        _std_mlp(label="feed_forward shared_expert / dense down_proj"),
    ],
))

PRESETS.register("gpt-oss", ArchPreset(
    name="gpt-oss",
    arch="gpt-oss",
    description="OpenAI gpt-oss-20B / 120B routed-only MoE with Harmony reasoning channel format",
    components=[
        _std_attn(label="attn o_proj"),
        _std_exp(label="routed experts down_proj"),
    ],
    end_think_token="<|channel|>final<|message|>",
    request_special_tokens=True,
    default_modes={
        "chat": {"template_kwargs": {"reasoning_effort": "low"}},
        "think": {"template_kwargs": {"reasoning_effort": "high"}},
    },
))

PRESETS.register("phi", ArchPreset(
    name="phi",
    arch="phi3",
    description="Microsoft Phi-2 / Phi-3 / Phi-3.5 / Phi-4 / Phi-4-mini / Phi-4-reasoning",
    components=[
        _std_attn(
            extra_st=[r"^(?:model\.(?:language_model\.)?|language_model\.(?:model\.)?)layers\.(\d+)\.self_attn\.dense\.weight$"],
            label="attn o_proj / dense",
        ),
        _std_mlp(
            extra_st=[r"^(?:model\.(?:language_model\.)?|language_model\.(?:model\.)?)layers\.(\d+)\.mlp\.fc2\.weight$"],
            label="MLP down_proj / fc2",
        ),
    ],
))

PRESETS.register("cohere", ArchPreset(
    name="cohere",
    arch="command-r",
    description="Cohere Command R / Command R+ / Command A / Aya Expanse / Aya Vision",
    components=[
        _std_attn(label="attn o_proj"),
        _std_mlp(label="MLP down_proj"),
    ],
))

PRESETS.register("olmo2", ArchPreset(
    name="olmo2",
    arch="olmo2",
    description="AllenAI OLMo 2 / OLMo 3 post-norm Transformers with post-norm gain correction",
    components=[
        _std_attn(
            post_norm_gguf=".post_attention_norm.weight",
            post_norm_st=_SANDWICH_ATTN_NORM_ST,
            label="attn o_proj (gain-corrected)",
        ),
        _std_mlp(
            post_norm_gguf=".post_ffw_norm.weight",
            post_norm_st=_SANDWICH_FFW_NORM_ST,
            label="MLP down_proj (gain-corrected)",
        ),
    ],
    use_post_norm_gains=True,
))

PRESETS.register("olmoe", ArchPreset(
    name="olmoe",
    arch="olmoe",
    description="AllenAI OLMoE / Step-3.5 / Solar-Open standard routed-only MoE (no shared expert)",
    components=[
        _std_attn(label="attn o_proj"),
        _std_exp(label="routed experts down_proj"),
    ],
))

PRESETS.register("minimax", ArchPreset(
    name="minimax",
    arch="minimax-m2",
    description="MiniMax-M1 / M2 / M2.1 / M2.5 / Text-01 sparse MoE with Lightning/full attention",
    components=[
        _std_attn(
            extra_st=[r"^(?:model\.(?:language_model\.)?|language_model\.(?:model\.)?)layers\.(\d+)\.self_attn\.out_proj\.weight$"],
            label="attn o_proj / lightning out_proj",
        ),
        _std_exp(
            extra_st=[r"^(?:model\.(?:language_model\.)?|language_model\.(?:model\.)?)layers\.(\d+)\.block_sparse_moe\.experts\.\d+\.w2\.weight$"],
            label="block_sparse_moe experts w2",
        ),
    ],
    end_think_token="</think>",
))

PRESETS.register("internlm", ArchPreset(
    name="internlm",
    arch="internlm2",
    description="InternLM2 / InternLM2.5 / InternLM3 / InternVL2.5 / InternVL3 Transformers",
    components=[
        _std_attn(
            extra_st=[r"^(?:model\.(?:language_model\.)?|language_model\.(?:model\.)?)layers\.(\d+)\.attention\.wo\.weight$"],
            label="attention wo / o_proj",
        ),
        _std_mlp(
            extra_st=[r"^(?:model\.(?:language_model\.)?|language_model\.(?:model\.)?)layers\.(\d+)\.feed_forward\.w2\.weight$"],
            label="feed_forward w2 / down_proj",
        ),
    ],
))

PRESETS.register("granite", ArchPreset(
    name="granite",
    arch="granite",
    description="IBM Granite 3.x / 4.0 dense, MoE, and Hybrid Mamba-2 Transformers",
    components=[
        _std_attn(
            extra_gguf=[".ssm_out.weight"],
            extra_st=[r"^model\.layers\.(\d+)\.mamba\.out_proj\.weight$"],
            label="attn o_proj / mamba out_proj",
        ),
        _std_mlp(
            extra_st=[r"^model\.layers\.(\d+)\.shared_mlp\.output_linear\.weight$"],
            label="MLP down_proj / shared_mlp output_linear",
        ),
        _std_exp(
            extra_st=[r"^model\.layers\.(\d+)\.block_sparse_moe\.output_linear\.weight$"],
            label="block_sparse_moe output_linear",
        ),
    ],
))

PRESETS.register("nemotron-h", ArchPreset(
    name="nemotron-h",
    arch="nemotron_h",
    description="NVIDIA Nemotron-H / Nemotron-3-Nano / Super block-alternating Mamba-2 + Attention + MoE hybrid",
    components=[
        {
            "name": "attn",
            "label": "mixer writer (mamba / attn / mlp / shared_experts)",
            "gguf_suffixes": [
                ".attn_output.weight",
                ".ssm_out.weight",
                ".ffn_down_shexp.weight",
                ".ffn_down.weight",
            ],
            "safetensors_patterns": [
                r"^backbone\.layers\.(\d+)\.mixer\.(?:o_proj|out_proj|down_proj|shared_experts?\.down_proj)\.weight$",
                r"^model\.layers\.(\d+)\.(?:self_attn\.o_proj|mamba\.out_proj|mlp\.(?:shared_experts?\.down_proj|down_proj))\.weight$",
            ],
        },
    ],
))

PRESETS.register("jamba", ArchPreset(
    name="jamba",
    arch="jamba",
    description="AI21 Jamba 1.5 / Falcon-H1 / Bamba / Zamba2 hybrid Mamba + Attention + FFN/MoE",
    components=[
        _std_attn(
            extra_gguf=[".ssm_out.weight"],
            extra_st=[r"^model\.layers\.(\d+)\.mamba\.out_proj\.weight$"],
            label="attn o_proj / mamba out_proj",
        ),
        _std_mlp(label="feed_forward / mlp down_proj"),
        _std_exp(label="feed_forward experts down_proj"),
    ],
))

PRESETS.register("lfm2", ArchPreset(
    name="lfm2",
    arch="lfm2",
    description="Liquid AI LFM2 / LFM2-MoE hybrid short-conv + attention Transformers",
    components=[
        _std_attn(
            extra_gguf=[".shortconv.out_proj.weight"],
            extra_st=[
                r"^model\.layers\.(\d+)\.self_attn\.out_proj\.weight$",
                r"^model\.layers\.(\d+)\.conv\.out_proj\.weight$",
            ],
            label="self_attn / conv out_proj",
        ),
        _std_mlp(
            extra_st=[r"^model\.layers\.(\d+)\.feed_forward\.w2\.weight$"],
            label="feed_forward w2",
        ),
        _std_exp(
            extra_st=[r"^model\.layers\.(\d+)\.feed_forward\.experts\.\d+\.w2\.weight$"],
            label="feed_forward experts w2",
        ),
    ],
))

PRESETS.register("falcon", ArchPreset(
    name="falcon",
    arch="falcon",
    description="TII Falcon 1 / Falcon 2 Transformers (transformer.h.* layout)",
    components=[
        _std_attn(
            extra_st=[r"^transformer\.h\.(\d+)\.self_attention\.dense\.weight$"],
            label="self_attention dense",
        ),
        _std_mlp(
            extra_st=[r"^transformer\.h\.(\d+)\.mlp\.dense_4h_to_h\.weight$"],
            label="mlp dense_4h_to_h",
        ),
    ],
))

PRESETS.register("exaone", ArchPreset(
    name="exaone",
    arch="exaone",
    description="LG EXAONE 3.0 / 3.5 / 4.0 / EXAONE-Deep Transformers",
    components=[
        _std_attn(
            extra_st=[r"^transformer\.h\.(\d+)\.attn\.attention\.out_proj\.weight$"],
            post_norm_gguf=".post_attention_norm.weight",
            post_norm_st=_SANDWICH_ATTN_NORM_ST,
            label="attn out_proj / o_proj",
        ),
        _std_mlp(
            extra_st=[r"^transformer\.h\.(\d+)\.mlp\.c_proj\.weight$"],
            post_norm_gguf=".post_ffw_norm.weight",
            post_norm_st=_SANDWICH_FFW_NORM_ST,
            label="mlp c_proj / down_proj",
        ),
    ],
    end_think_token="</think>",
))

PRESETS.register("gpt-neox", ArchPreset(
    name="gpt-neox",
    arch="gptneox",
    description="EleutherAI GPT-NeoX / Pythia Transformers (gpt_neox.layers.* layout)",
    components=[
        _std_attn(
            extra_st=[r"^gpt_neox\.layers\.(\d+)\.attention\.dense\.weight$"],
            label="attention dense",
        ),
        _std_mlp(
            extra_st=[r"^gpt_neox\.layers\.(\d+)\.mlp\.dense_4h_to_h\.weight$"],
            label="mlp dense_4h_to_h",
        ),
    ],
))

PRESETS.register("starcoder2", ArchPreset(
    name="starcoder2",
    arch="starcoder2",
    description="BigCode StarCoder2 code Transformers (self_attn.o_proj + mlp.c_proj)",
    components=[
        _std_attn(label="attn o_proj"),
        _std_mlp(
            extra_st=[r"^model\.layers\.(\d+)\.mlp\.c_proj\.weight$"],
            label="mlp c_proj",
        ),
    ],
))

PRESETS.register("alice-ai", ArchPreset(
    name="alice-ai",
    arch="alice_ai",
    description="Yandex AliceAI hybrid KDA linear-attention + full-attention MoE with Block AttnRes (80B-A3B)",
    components=[
        _std_attn(extra_gguf=[".ssm_out.weight"], label="KDA linear_attn / self_attn o_proj"),
        _std_mlp(label="shared_expert / dense down_proj"),
        _std_exp(label="routed experts down_proj"),
    ],
))

PRESETS.register("k2-horizon", ArchPreset(
    name="k2-horizon",
    arch="k2_horizon",
    description="IFM K2-Horizon / Jais-3 MoVA (dense, MoE, and Mixture-of-Value-Experts attention; BF16/FP8)",
    components=[
        _std_attn(label="attn / MoVA self_attn o_proj"),
        _std_mlp(label="shared_experts / dense mlp down_proj"),
    ],
    end_think_token="</ifm|think>",
    default_modes={
        "chat": {"template_kwargs": {"reasoning_effort": "low"}},
        "think": {"template_kwargs": {"reasoning_effort": "high"}},
    },
))

PRESETS.register("ergo", ArchPreset(
    name="ergo",
    arch="ergo",
    description="Amazon FMR Ergo MoE (sandwich norms, gated residual, transposed shared_down_proj, BF16)",
    components=[
        {
            "name": "attn",
            "gguf_suffixes": [".attn_output.weight"],
            "safetensors_patterns": [
                r"^(?:model\.)?layers\.(\d+)\.attention\.wo\.weight$",
            ],
            "post_norm_safetensors_pattern": (
                r"^(?:model\.)?layers\.(\d+)\.(?:post_attention_norm\.weight|post_attention_residual\.branch_coefficient)$"
            ),
            "label": "attention wo",
        },
        {
            "name": "mlp",
            "gguf_suffixes": [".ffn_down_shexp.weight", ".ffn_down.weight"],
            "safetensors_patterns": [
                r"^(?:model\.)?layers\.(\d+)\.feed_forward\.(?:down\.weight|shared_down_proj(?:\.weight)?)$",
            ],
            "post_norm_safetensors_pattern": (
                r"^(?:model\.)?layers\.(\d+)\.(?:post_ffn_norm\.weight|post_ffn_residual\.branch_coefficient|feed_forward\.shared_expert_output_norm\.scale)$"
            ),
            "label": "feed_forward shared_down_proj / dense down",
        },
    ],
    use_post_norm_gains=True,
    end_think_token="<ctrl2>",
    request_special_tokens=True,
    default_modes={
        "chat": {"template_kwargs": {"enable_thinking": False}},
        "think": {"template_kwargs": {"enable_thinking": True}},
    },
))

PRESETS.register("minicpm5", ArchPreset(
    name="minicpm5",
    arch="minicpm5_moe",
    description="OpenBMB MiniCPM5 MoE (15B-A2.5B: gated attention, 160 routed experts + 1 shared expert, dense layer 0, BF16/GGUF)",
    components=[
        _std_attn(label="gated self_attn o_proj"),
        _std_mlp(label="shared_experts / layer-0 dense down_proj"),
        _std_exp(label="routed experts down_proj"),
    ],
    end_think_token="</think>",
    default_modes={
        "chat": {"template_kwargs": {"enable_thinking": False}},
        "think": {"template_kwargs": {"enable_thinking": True}},
    },
))

PRESETS.register("flint", ArchPreset(
    name="flint",
    arch="flint",
    description="Recursive Flint MoE (40B-A2.5B: hybrid SWA/RoPE + full/NoPE attention with learned sinks, 2 dense + 47 MoE layers, BF16/NVFP4/GGUF)",
    components=[
        _std_attn(label="SWA/NoPE self_attn o_proj"),
        _std_mlp(label="shared_expert / layers 0-1 dense down_proj"),
        _std_exp(label="routed experts down_proj"),
    ],
    end_think_token="</think>",
    default_modes={
        "chat": {"tail": "<think></think>"},
        "think": {"tail": "<think>"},
    },
))

PRESETS.register("nanbeige", ArchPreset(
    name="nanbeige",
    arch="nanbeige",
    description="Nanbeige 4.3 looped Transformer (Nanbeige4.3-3B: 22 physical layers x 2 loops, BF16/FP8/GGUF)",
    components=[
        _std_attn(label="self_attn o_proj (shared across loops)"),
        _std_mlp(label="mlp down_proj (shared across loops)"),
    ],
    end_think_token="</think>",
    default_modes={
        "chat": {"template_kwargs": {"enable_thinking": False}},
        "think": {"template_kwargs": {"enable_thinking": True}},
    },
    default_basis_spec="auto",
))

ARCH_TO_PRESET: Dict[str, str] = {
    # Llama & standard HF dense/VLM families
    "llama": "llama",
    "llama2": "llama",
    "llama3": "llama",
    "mllama": "llama",
    "smollm3": "llama",
    "codellama": "llama",
    "yi": "llama",
    "baichuan": "llama",
    "orion": "llama",
    "aquila": "llama",
    "stablelm": "llama",
    "nemotron": "llama",
    "solar": "llama",
    "olmo": "llama",
    "seed_oss": "llama",
    "seed-oss": "llama",
    "arcee": "llama",
    "afm7": "llama",
    "mimo": "llama",
    "mimo_v2_flash": "llama",
    "ernie4_5": "llama",
    "ernie45": "llama",
    "hunyuan_v1_dense": "llama",
    "hunyuan_dense": "llama",
    "apertus": "llama",
    "chameleon": "llama",
    "llava": "llama",
    "llava_next": "llama",
    "qwen2": "llama",
    "qwen2_moe": "llama",
    "qwen2moe": "llama",
    "qwen2_vl": "llama",
    "qwen2_5_vl": "llama",
    # Llama 4
    "llama4": "llama4",
    "llama4_text": "llama4",
    # Qwen3 / Qwen3.5 / Qwen3.8
    "qwen3": "qwen3",
    "qwen3_vl": "qwen3",
    "qwen3_vl_text": "qwen3",
    "qwen3vl": "qwen3",
    "qwq": "qwen3",
    "qwen3_moe": "qwen3-moe",
    "qwen3moe": "qwen3-moe",
    "qwen3_vl_moe": "qwen3-moe",
    "qwen3_vl_moe_text": "qwen3-moe",
    "qwen3vlmoe": "qwen3-moe",
    "qwen3_5": "qwen35",
    "qwen3_5_text": "qwen35",
    "qwen35": "qwen35",
    "qwen3_5_moe": "qwen38-max",
    "qwen3_5_moe_text": "qwen38-max",
    "qwen35moe": "qwen38-max",
    "qwen3_next": "qwen38-max",
    "qwen3next": "qwen38-max",
    "qwen3_8_max": "qwen38-max",
    "qwen38_max": "qwen38-max",
    "qwen38max": "qwen38-max",
    "qwen38moe": "qwen38-max",
    "qwen4exp": "qwen4exp",
    "qwen3_8_flash_next": "qwen4exp",
    "qwen38_flash_next": "qwen4exp",
    "qwen38-flash-next": "qwen4exp",
    "qwen4": "qwen4-moe",
    "qwen4_moe": "qwen4-moe",
    "qwen4_moe_text": "qwen4-moe",
    "qwen4-moe": "qwen4-moe",
    "qwen4moe": "qwen4-moe",
    "qwen4_35b_a3b": "qwen4-moe",
    "qwen4-35b-a3b": "qwen4-moe",
    "qwen4moeforconditionalgeneration": "qwen4-moe",
    "qwen4moeforcausallm": "qwen4-moe",
    # GigaChat 4
    "gigachat4": "gigachat4",
    "gigachat_4": "gigachat4",
    "gigachat-4": "gigachat4",
    # Gemma
    "gemma": "gemma",
    "gemma2": "gemma",
    "gemma3": "gemma",
    "gemma3_text": "gemma",
    "gemma3n": "gemma",
    "gemma3n_text": "gemma",
    "gemma4": "gemma4",
    "gemma4_text": "gemma4",
    "paligemma": "gemma",
    "recurrentgemma": "gemma",
    # DeepSeek / Kimi / shared-expert MoEs
    "deepseek": "deepseek",
    "deepseek2": "deepseek",
    "deepseek_v2": "deepseek",
    "deepseek_v3": "deepseek",
    "deepseek_v32": "deepseek",
    "deepseek_v4": "deepseek-v4",
    "deepseek_v41": "deepseek-v4",
    "deepseek_v41_text": "deepseek-v4",
    "deepseek4": "deepseek-v4",
    "deepseek41": "deepseek-v4",
    "deepseek-v41": "deepseek-v4",
    "deepseek-v4.1": "deepseek-v4",
    "deepseekv41forcausallm": "deepseek-v4",
    "deepseek_vl": "deepseek",
    "deepseek_vl_v2": "deepseek",
    "kimi_k2": "deepseek",
    "kimi_k25": "deepseek",
    "kimi_vl": "deepseek",
    "moonlight": "deepseek",
    "pangu_ultra_moe": "deepseek",
    "ernie4_5_moe": "deepseek",
    "ernie45moe": "deepseek",
    "hunyuan_v1_moe": "deepseek",
    "hunyuan_moe": "deepseek",
    "dots1": "deepseek",
    # OpenAI gpt-oss
    "gpt-oss": "gpt-oss",
    "gpt_oss": "gpt-oss",
    "gptoss": "gpt-oss",
    # GLM
    "glm4": "glm4",
    "glm4_moe": "glm4",
    "glm4_moe_lite": "glm4",
    "glm4moe": "glm4",
    "glm4moelite": "glm4",
    "glm5": "glm4",
    "chatglm": "glm4",
    "glm5-next": "glm5-next",
    "glm5_next": "glm5-next",
    "glm53_flash": "glm5-next",
    # Mistral & Mixtral
    "mixtral": "mixtral",
    "phimoe": "mixtral",
    "phi3_moe": "mixtral",
    "mistral": "mistral",
    "mistral3": "mistral",
    "ministral": "mistral",
    "pixtral": "mistral",
    "magistral": "mistral",
    "mistral-large4": "mistral-large4",
    "mistral_large4": "mistral-large4",
    "mistral4": "mistral-large4",
    # Phi
    "phi": "phi",
    "phi2": "phi",
    "phi3": "phi",
    "phi4": "phi",
    "phi4mm": "phi",
    "phi4_multimodal": "phi",
    # Cohere / Command R / Aya
    "cohere": "cohere",
    "cohere2": "cohere",
    "cohere2_vision": "cohere",
    "command-r": "cohere",
    "command_r": "cohere",
    "aya_vision": "cohere",
    # OLMo / OLMoE & standard routed-only MoEs
    "olmo2": "olmo2",
    "olmo3": "olmo2",
    "olmo_2": "olmo2",
    "olmo_3": "olmo2",
    "olmoe": "olmoe",
    "olmo_moe": "olmoe",
    "flex_olmo": "olmoe",
    "grok": "olmoe",
    "grok1": "olmoe",
    "step3p5": "olmoe",
    "step3_5": "olmoe",
    "solar_open": "olmoe",
    # MiniMax
    "minimax": "minimax",
    "minimax_m2": "minimax",
    "minimax-m2": "minimax",
    "minimax2": "minimax",
    "minimax_text_01": "minimax",
    "minimax_m1": "minimax",
    # InternLM / InternVL
    "internlm": "internlm",
    "internlm2": "internlm",
    "internlm3": "internlm",
    "internvl": "internlm",
    "internvl_chat": "internlm",
    # Granite
    "granite": "granite",
    "granitemoe": "granite",
    "granitemoeshared": "granite",
    "granitemoehybrid": "granite",
    "granitehybrid": "granite",
    # Hybrid SSM / Mamba / ShortConv
    "nemotron-h": "nemotron-h",
    "nemotron_h": "nemotron-h",
    "nemotron_h_moe": "nemotron-h",
    "nemotronh": "nemotron-h",
    "jamba": "jamba",
    "bamba": "jamba",
    "falcon_h1": "jamba",
    "falcon-h1": "jamba",
    "falconh1": "jamba",
    "zamba2": "jamba",
    "plamo2": "jamba",
    "lfm2": "lfm2",
    "lfm2_moe": "lfm2",
    "lfm2moe": "lfm2",
    # Falcon / EXAONE / GPT-NeoX / StarCoder2
    "falcon": "falcon",
    "refinedweb": "falcon",
    "refinedwebmodel": "falcon",
    "exaone": "exaone",
    "exaone3": "exaone",
    "exaone4": "exaone",
    "gpt-neox": "gpt-neox",
    "gpt_neox": "gpt-neox",
    "gptneox": "gpt-neox",
    "pythia": "gpt-neox",
    "starcoder2": "starcoder2",
    # Yandex AliceAI MoE
    "alice_ai": "alice-ai",
    "aliceai": "alice-ai",
    "alice-ai": "alice-ai",
    "aliceai_moe": "alice-ai",
    "alice_moe": "alice-ai",
    "aliceaiforcausallm": "alice-ai",
    # IFM K2-Horizon / Jais-3 MoVA
    "k2_horizon": "k2-horizon",
    "k2-horizon": "k2-horizon",
    "k2horizon": "k2-horizon",
    "k2horizonforcausallm": "k2-horizon",
    "k2_horizon_mova": "k2-horizon",
    "k2-horizon-mova": "k2-horizon",
    "mova": "k2-horizon",
    "jais3": "k2-horizon",
    "jais-3": "k2-horizon",
    "jais_3": "k2-horizon",
    "jais3_mova": "k2-horizon",
    "jais-3-mova": "k2-horizon",
    "ifm": "k2-horizon",
    # Amazon FMR Ergo
    "ergo": "ergo",
    "ergo2": "ergo",
    "ergo_for_causal_lm": "ergo",
    "ergoforcausallm": "ergo",
    "amazon_ergo": "ergo",
    "amazon-ergo": "ergo",
    # OpenBMB MiniCPM / MiniCPM5
    "minicpm": "llama",
    "minicpm3": "llama",
    "minicpm4": "llama",
    "minicpm5": "minicpm5",
    "minicpm5_moe": "minicpm5",
    "minicpm5-moe": "minicpm5",
    "minicpm5moe": "minicpm5",
    "minicpm5moeforcausallm": "minicpm5",
    "minicpm5-15b-a2.5b": "minicpm5",
    "minicpm5_15b_a2_5b": "minicpm5",
    # Recursive Flint MoE
    "flint": "flint",
    "flint_moe": "flint",
    "flint-moe": "flint",
    "flintforcausallm": "flint",
    "flint-v1": "flint",
    "flint-v1.1": "flint",
    # Nanbeige 4.3 looped Transformer
    "nanbeige": "nanbeige",
    "nanbeige4": "nanbeige",
    "nanbeige4_3": "nanbeige",
    "nanbeige4.3": "nanbeige",
    "nanbeige43": "nanbeige",
    "nanbeigeforcausallm": "nanbeige",
    "nanbeige4.3-3b": "nanbeige",
    "nanbeige4_3_3b": "nanbeige",
}


def resolve_preset_for_arch(arch: str) -> Optional[str]:
    key = arch.strip().lower()
    if PRESETS.has(key):
        return key
    return ARCH_TO_PRESET.get(key)


def apply_preset_to_model_dict(preset_name: str, overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Merge preset defaults underneath user-specified model config fields."""
    preset = PRESETS.get(preset_name)
    merged: Dict[str, Any] = {
        "arch": preset.arch,
        "components": list(preset.components),
        "use_post_norm_gains": preset.use_post_norm_gains,
        "capture_points_mode": preset.capture_points_mode,
        "index_filename": preset.index_filename,
        "scale_suffix": preset.scale_suffix,
        "ue8m0_scales": preset.ue8m0_scales,
    }
    for k, v in overrides.items():
        if v is not None:
            merged[k] = v
    return merged


def apply_preset_to_prompts_dict(preset_name: str, overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Merge preset prompt defaults (end_think_token, special tokens, mode kwargs/tails) underneath user overrides."""
    preset = PRESETS.get(preset_name)
    merged: Dict[str, Any] = {
        "end_think_token": preset.end_think_token,
        "request_special_tokens": preset.request_special_tokens,
    }
    if preset.default_modes:
        merged["modes"] = {k: dict(v) for k, v in preset.default_modes.items()}

    for k, v in overrides.items():
        if v is None:
            continue
        if k == "modes" and isinstance(v, dict) and "modes" in merged:
            modes = dict(merged["modes"])
            for mk, mv in v.items():
                if mk in modes and isinstance(mv, dict):
                    modes[mk] = {**modes[mk], **mv}
                else:
                    modes[mk] = mv
            merged["modes"] = modes
        else:
            merged[k] = v
    return merged


def apply_preset_to_judge_dict(preset_name: str, overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Merge preset default extra refusal markers underneath user judge overrides."""
    preset = PRESETS.get(preset_name)
    merged = dict(overrides)
    if preset.default_extra_markers:
        user_extra = list(merged.get("extra_markers") or [])
        seen = set(preset.default_extra_markers)
        merged["extra_markers"] = list(preset.default_extra_markers) + [m for m in user_extra if m not in seen]
    return merged


@dataclass
class InspectionReport:
    """Auto-discovered metadata from a GGUF file/dir or safetensors checkpoint dir."""

    source_kind: str  # "gguf" | "safetensors"
    path: str
    arch: str
    n_layer: int
    n_embd: int
    detected_components: Dict[str, List[str]]
    quant_dtypes: Dict[str, int]
    has_sandwich_norms: bool
    index_filename: Optional[str] = None
    scale_suffix: Optional[str] = None
    ue8m0_scales: Optional[bool] = None
    has_chat_template: bool = False
    suggested_preset: Optional[str] = None
    s3_writers: Dict[int, str] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def to_project_config(self, name: Optional[str] = None) -> ProjectConfig:
        """Build a ready-to-edit ProjectConfig from the inspection report."""
        model_name = name or Path(self.path).name
        preset = PRESETS.get(self.suggested_preset) if self.suggested_preset and PRESETS.has(self.suggested_preset) else None

        if preset is not None:
            if self.detected_components:
                comps = [ComponentConfig(**c) for c in preset.components if c["name"] in self.detected_components]
                if not comps:
                    comps = [ComponentConfig(**c) for c in preset.components]
            else:
                comps = [ComponentConfig(**c) for c in preset.components]
        else:
            comps = []
            if "attn" in self.detected_components:
                extra_attn_gguf = []
                if any("ssm_out" in s for s in self.detected_components["attn"]):
                    extra_attn_gguf.append(".ssm_out.weight")
                if any("shortconv.out_proj" in s for s in self.detected_components["attn"]):
                    extra_attn_gguf.append(".shortconv.out_proj.weight")
                comps.append(ComponentConfig(**_std_attn(
                    extra_gguf=extra_attn_gguf or None,
                    post_norm_gguf=".post_attention_norm.weight" if self.has_sandwich_norms else None,
                    post_norm_st=_SANDWICH_ATTN_NORM_ST if self.has_sandwich_norms else None,
                )))
            if "mlp" in self.detected_components:
                comps.append(ComponentConfig(**_std_mlp(
                    post_norm_gguf=".post_ffw_norm.weight" if self.has_sandwich_norms else None,
                    post_norm_st=_SANDWICH_FFW_NORM_ST if self.has_sandwich_norms else None,
                )))
            if "rup" in self.detected_components:
                comps.append(ComponentConfig(
                    name="rup",
                    label="routed_expert_up_proj",
                    gguf_suffixes=[".ffn_routed_up.weight"],
                    safetensors_patterns=[r"^model\.(?:language_model\.)?layers\.(\d+)\.mlp\.routed_expert_up_proj\.weight$"],
                    post_norm_gguf_suffix=".post_ffw_norm.weight" if self.has_sandwich_norms else None,
                    post_norm_safetensors_pattern=_SANDWICH_FFW_NORM_ST if self.has_sandwich_norms else None,
                ))
            if "exp" in self.detected_components and not ("mlp" in self.detected_components or "rup" in self.detected_components):
                comps.append(ComponentConfig(**_std_exp(
                    post_norm_gguf=".post_ffw_norm.weight" if self.has_sandwich_norms else None,
                    post_norm_st=_SANDWICH_FFW_NORM_ST if self.has_sandwich_norms else None,
                )))
            if not comps:
                comps = [ComponentConfig(**_std_attn()), ComponentConfig(**_std_mlp())]

        prompts = PromptConfig()
        judge = JudgeConfig()
        if preset is not None:
            prompts.end_think_token = preset.end_think_token
            prompts.request_special_tokens = preset.request_special_tokens
            if preset.default_modes:
                prompts.modes = {k: ModeConfig(**v) for k, v in preset.default_modes.items()}
            if preset.default_extra_markers:
                judge.extra_markers = list(preset.default_extra_markers)

        model = ModelConfig(
            name=model_name,
            arch=self.arch,
            n_layer=self.n_layer,
            n_embd=self.n_embd,
            preset=self.suggested_preset,
            components=comps,
            use_post_norm_gains=self.has_sandwich_norms,
            index_filename=self.index_filename,
            scale_suffix=self.scale_suffix,
            ue8m0_scales=self.ue8m0_scales,
        )
        cfg = ProjectConfig(model=model, prompts=prompts, judge=judge)
        cfg.directions.basis_spec = (
            preset.default_basis_spec if (preset is not None and preset.default_basis_spec) else "local"
        )
        return cfg


def inspect_path(path: str | Path) -> InspectionReport:
    """Auto-inspect either a GGUF file/directory or a safetensors checkpoint directory."""
    p = Path(path)
    if p.is_file() and p.suffix == ".gguf":
        return inspect_gguf(p)
    if p.is_dir():
        ggufs = sorted(p.glob("*.gguf"))
        if ggufs:
            return inspect_gguf(p)
        return inspect_safetensors_dir(p)
    raise FileNotFoundError(f"Path not found or unrecognized model format: {p}")


def inspect_gguf(path: str | Path) -> InspectionReport:
    """Inspect GGUF header metadata and tensors without loading weight payloads."""
    from lucid2.edit.gguf_io import read_gguf_header

    p = Path(path)
    files = [p] if p.is_file() else sorted(p.glob("*.gguf"))
    if not files:
        raise FileNotFoundError(f"No .gguf files found in {p}")

    kv: Dict[str, Any] = {}
    all_tensors: Dict[str, Tuple[int, List[int], int]] = {}
    for fp in files:
        hdr = read_gguf_header(fp)
        if not kv:
            kv = hdr.kv
        for name, info in hdr.tensors.items():
            all_tensors[name] = (info.qtype, info.ne, info.offset)

    arch = str(kv.get("general.architecture", "unknown"))
    n_layer_all = int(kv.get(f"{arch}.block_count", 0))
    n_nextn = int(kv.get(f"{arch}.nextn_predict_layers", 0) or 0)
    n_layer = max(0, n_layer_all - n_nextn)
    n_embd = int(kv.get(f"{arch}.embedding_length", 0))
    has_template = "tokenizer.chat_template" in kv

    detected: Dict[str, List[str]] = {}
    dtypes: Dict[str, int] = {}
    has_post_attn = False
    has_post_ffw = False
    max_blk = -1

    for name, (qtype, ne, _) in all_tensors.items():
        qname = str(qtype)
        dtypes[qname] = dtypes.get(qname, 0) + 1
        m = re.match(r"^blk\.(\d+)\.(.+)$", name)
        if not m:
            continue
        il, rest = int(m.group(1)), m.group(2)
        max_blk = max(max_blk, il)
        if rest in ("attn_output.weight", "attn_output_b.weight", "ssm_out.weight", "shortconv.out_proj.weight"):
            detected.setdefault("attn", []).append(name)
            if not n_embd and len(ne) >= 2:
                n_embd = int(ne[1])
        elif rest in ("ffn_down_shexp.weight", "ffn_down.weight"):
            detected.setdefault("mlp", []).append(name)
        elif rest == "ffn_down_exps.weight":
            detected.setdefault("exp", []).append(name)
        elif rest == "ffn_routed_up.weight":
            detected.setdefault("rup", []).append(name)
        elif rest == "post_attention_norm.weight":
            has_post_attn = True
        elif rest == "post_ffw_norm.weight":
            has_post_ffw = True

    if not n_layer and max_blk >= 0:
        n_layer = max_blk + 1

    suggested = resolve_preset_for_arch(arch)
    if suggested is None and "exp" in detected and "mlp" not in detected and "rup" not in detected:
        suggested = "mixtral"
    warnings: List[str] = []
    num_loops = int(kv.get(f"{arch}.num_loops") or 1)
    if num_loops > 1:
        warnings.append(
            f"Looped Transformer detected (num_loops={num_loops}): {n_layer} physical layers run {n_layer * num_loops} "
            f"logical steps; using global SVD basis ('auto') across all loop passes."
        )
    if has_post_attn and has_post_ffw:
        warnings.append("Detected post_attention_norm + post_ffw_norm (sandwich norms): enable use_post_norm_gains=True.")
    if "exp" in detected and "mlp" not in detected and "rup" not in detected:
        warnings.append("No shared/dense FFN down writer found; routed experts ('exp') must be included as a search component.")

    return InspectionReport(
        source_kind="gguf",
        path=str(p),
        arch=arch,
        n_layer=n_layer,
        n_embd=n_embd,
        detected_components={k: sorted(v)[:4] for k, v in detected.items()},
        quant_dtypes=dtypes,
        has_sandwich_norms=has_post_attn and has_post_ffw,
        has_chat_template=has_template,
        suggested_preset=suggested,
        warnings=warnings,
    )


def inspect_safetensors_dir(model_dir: str | Path) -> InspectionReport:
    """Inspect a Hugging Face or Mistral consolidated safetensors checkpoint directory."""
    from lucid2.edit.safetensors_io import discover_weight_map, read_safetensors_header

    d = Path(model_dir)
    index_name, weight_map = discover_weight_map(d)

    cfg_path = d / "config.json"
    cfg_json: Dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    text_cfg = cfg_json.get("text_config", cfg_json)

    arch = str(
        text_cfg.get("model_type")
        or cfg_json.get("model_type")
        or (cfg_json.get("architectures") or ["unknown"])[0]
    )
    n_layer = int(
        text_cfg.get("num_hidden_layers")
        or text_cfg.get("n_layers")
        or text_cfg.get("num_layers")
        or text_cfg.get("n_layer")
        or 0
    )
    n_embd = int(
        text_cfg.get("hidden_size")
        or text_cfg.get("dim")
        or text_cfg.get("n_embd")
        or text_cfg.get("d_model")
        or 0
    )

    from lucid2.modifiers.shared_subspace_steering.layout import checkpoint_writers, shard_paths
    list(shard_paths(d, weight_map))
    s3_writers = {}
    layout_warning = None
    if text_cfg.get("num_hidden_layers") and not (d / "packed_quant_config.json").exists():
        try:
            s3_writers = checkpoint_writers(cfg_json, weight_map)
        except ValueError as exc:
            layout_warning = f"S³ writer inspection failed. {exc}"

    # Read first shard header (plus any shard with layer 0) for dtype & scale inference
    shards = sorted(set(weight_map.values()))
    sample_headers: Dict[str, Dict[str, Any]] = {}
    for sh in shards[:3]:
        hdr, _ = read_safetensors_header(d / sh)
        for k, v in hdr.items():
            if k != "__metadata__":
                sample_headers[k] = v

    dtypes: Dict[str, int] = {}
    for info in sample_headers.values():
        dt = info.get("dtype", "unknown")
        dtypes[dt] = dtypes.get(dt, 0) + 1

    detected: Dict[str, List[str]] = {}
    scale_suffix: Optional[str] = None
    ue8m0: Optional[bool] = None
    has_post_attn = False
    has_post_ffw = False
    max_layer = -1

    has_mova_v_experts = False
    has_hyper_connections = False
    has_softmax_offset = False
    for name in weight_map:
        if name.startswith("mtp."):
            continue
        if name.endswith("_scale_inv"):
            scale_suffix = "_scale_inv"
        elif name.endswith(".qscale_weight"):
            scale_suffix = ".qscale_weight"
        elif name.endswith(".scale") and scale_suffix is None and (name[:-6] + ".weight") in weight_map:
            scale_suffix = ".scale"

        if "post_attention_layernorm" in name or "post_self_attn_layernorm" in name or "post_attention_norm" in name:
            has_post_attn = True
        if "post_feedforward_layernorm" in name or "post_mlp_layernorm" in name or "post_ffn_norm" in name:
            has_post_ffw = True
        if ".self_attn.v_experts." in name or ".self_attn.v_router." in name:
            has_mova_v_experts = True
        if ".attn_hyper_connection." in name or ".mlp_hyper_connection." in name:
            has_hyper_connections = True
        if name.endswith(".self_attn.softmax_offset"):
            has_softmax_offset = True

        m_layer = re.search(r"(?:^|\.)(?:layers|h)\.(\d+)\.", name)
        if m_layer:
            max_layer = max(max_layer, int(m_layer.group(1)))

        if re.search(
            r"(?:self_attn\.(?:o_proj|o_b_proj|out_proj|dense)|linear_attn\.(?:out_proj|o_proj)|mamba\.out_proj|conv\.out_proj|"
            r"mixer\.(?:o_proj|out_proj)|attn\.attention\.out_proj|attention\.(?:o_proj|dense|wo)|"
            r"self_attention\.dense|attn\.wo_b|attn\.wo_ud)\.weight$",
            name,
        ):
            detected.setdefault("attn", []).append(name)
            if not n_embd and name in sample_headers:
                n_embd = int(sample_headers[name]["shape"][0])
        elif re.search(
            r"(?:(?:shared_experts?\.down_proj|shared_experts\.w2|feed_forward\.(?:w2|down_proj|down)|"
            r"shared_mlp\.output_linear|mixer\.(?:down_proj|shared_experts?\.down_proj)|"
            r"mlp\.(?:down_proj|dense_4h_to_h|fc2|c_proj))\.weight|feed_forward\.shared_down_proj(?:\.weight)?)$",
            name,
        ):
            detected.setdefault("mlp", []).append(name)
        elif re.search(
            r"(?:experts\.\d+\.down_proj\.weight|(?:block_sparse_moe|feed_forward)\.experts\.\d+\.w2\.weight|"
            r"block_sparse_moe\.output_linear\.weight|experts\.down_proj(?:\.weight)?|experts\.w2_weight)$",
            name,
        ):
            detected.setdefault("exp", []).append(name)
        elif re.search(r"routed_expert_up_proj\.weight$", name):
            detected.setdefault("rup", []).append(name)

    if not n_layer and max_layer >= 0:
        n_layer = max_layer + 1

    quant_cfg = cfg_json.get("quantization_config") or text_cfg.get("quantization_config") or {}
    if quant_cfg.get("use_ue8m0_for_qscales") or any(
        k.endswith((".scale", ".qscale_weight", "_scale")) and v.get("dtype") in ("F8_E8M0", "U8")
        for k, v in sample_headers.items()
    ):
        ue8m0 = True

    has_template = (d / "chat_template.jinja").exists() or (d / "tokenizer-compat" / "chat_template.jinja").exists()
    if not has_template:
        for tok_rel in ("tokenizer_config.json", "tokenizer-compat/tokenizer_config.json"):
            tok_cfg = d / tok_rel
            if tok_cfg.exists():
                if json.loads(tok_cfg.read_text(encoding="utf-8")).get("chat_template"):
                    has_template = True
                    break

    # Heuristic preset match
    suggested = resolve_preset_for_arch(arch)
    if suggested is None:
        all_det = [s for vals in detected.values() for s in vals]
        if index_name == "consolidated.safetensors.index.json" and scale_suffix == ".qscale_weight":
            suggested = "mistral-large4"
        elif index_name == "consolidated.safetensors.index.json":
            suggested = "mistral"
        elif "rup" in detected:
            suggested = "hy_v4_flash"
        elif has_hyper_connections and any(".linear_attn.out_proj." in s or ".self_attn.o_proj." in s for s in detected.get("attn", [])):
            suggested = "qwen4-moe"
        elif has_softmax_offset:
            suggested = "flint"
        elif int(text_cfg.get("num_loops") or cfg_json.get("num_loops") or 1) > 1:
            suggested = "nanbeige"
        elif any("w2_weight" in s for s in detected.get("exp", [])):
            suggested = "inkling2_loop"
        elif any("wo_b" in s for s in detected.get("attn", [])):
            suggested = "deepseek-v4"
        elif any(s.startswith("backbone.layers.") and ".mixer." in s for s in all_det):
            suggested = "nemotron-h"
        elif any(s.startswith("gpt_neox.layers.") for s in all_det):
            suggested = "gpt-neox"
        elif any(".attn.attention.out_proj." in s for s in detected.get("attn", [])):
            suggested = "exaone"
        elif any(s.startswith("transformer.h.") and ".self_attention.dense." in s for s in detected.get("attn", [])):
            suggested = "falcon"
        elif any(".conv.out_proj." in s for s in detected.get("attn", [])):
            suggested = "lfm2"
        elif any("output_linear" in s for s in all_det):
            suggested = "granite"
        elif any(".mamba.out_proj." in s for s in detected.get("attn", [])):
            suggested = "jamba"
        elif any("shared_down_proj" in s or ".feed_forward.down.weight" in s for s in detected.get("mlp", [])):
            suggested = "ergo"
        elif any(".attention.wo." in s for s in detected.get("attn", [])):
            suggested = "internlm"
        elif any(".mlp.fc2." in s for s in detected.get("mlp", [])):
            suggested = "phi"
        elif any(".mlp.c_proj." in s for s in detected.get("mlp", [])):
            suggested = "starcoder2"
        elif has_mova_v_experts:
            suggested = "k2-horizon"
        elif any(".linear_attn.o_proj." in s for s in detected.get("attn", [])):
            suggested = "alice-ai"
        elif any("block_sparse_moe" in s for s in detected.get("exp", [])):
            suggested = "mixtral"
        elif "exp" in detected and "mlp" not in detected and "rup" not in detected:
            suggested = "olmoe"

    warnings: List[str] = []
    num_loops = int(text_cfg.get("num_loops") or cfg_json.get("num_loops") or 1)
    if num_loops > 1:
        warnings.append(
            f"Looped Transformer detected (num_loops={num_loops}): {n_layer} physical layers run {n_layer * num_loops} "
            f"logical steps; using global SVD basis ('auto') across all loop passes."
        )
    if has_post_attn and has_post_ffw:
        warnings.append("Detected sandwich post-norms: enable use_post_norm_gains=True.")
    if "F8_E4M3" in dtypes:
        warnings.append("FP8 E4M3 weights detected: error-diffusion rounding will be used during bake.")

    if layout_warning:
        warnings.append(layout_warning)
    return InspectionReport(
        source_kind="safetensors",
        s3_writers=s3_writers,
        path=str(d),
        arch=arch,
        n_layer=n_layer,
        n_embd=n_embd,
        detected_components={k: sorted(v)[:4] for k, v in detected.items()},
        quant_dtypes=dtypes,
        has_sandwich_norms=has_post_attn and has_post_ffw,
        index_filename=index_name,
        scale_suffix=scale_suffix,
        ue8m0_scales=ue8m0,
        has_chat_template=has_template,
        suggested_preset=suggested,
        warnings=warnings,
    )
