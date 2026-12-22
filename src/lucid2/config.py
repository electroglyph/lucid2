"""Declarative, typed configuration for a Lucid2 realignment project.

Supports TOML, JSON, and YAML (when PyYAML is installed).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]


@dataclass
class ComponentConfig:
    """Definition of one residual-stream writer component (e.g., attn, mlp, exp, rup)."""

    name: str
    gguf_suffixes: List[str] = field(default_factory=list)
    safetensors_patterns: List[str] = field(default_factory=list)
    post_norm_gguf_suffix: Optional[str] = None
    post_norm_safetensors_pattern: Optional[str] = None
    label: Optional[str] = None
    max_strength_bounds: Tuple[float, float] = (0.0, 2.0)
    min_frac_bounds: Tuple[float, float] = (0.0, 1.0)


@dataclass
class ModelConfig:
    """Target model architecture and weight metadata."""

    name: str
    arch: str
    n_layer: int
    n_embd: int
    source_repo: str = ""
    gguf_repo: str = ""
    preset: Optional[str] = None
    components: List[ComponentConfig] = field(default_factory=list)
    use_post_norm_gains: bool = False
    layer_lo: int = 0
    layer_hi: Optional[int] = None
    index_filename: Optional[str] = None
    scale_suffix: Optional[str] = None
    ue8m0_scales: Optional[bool] = None
    llama_cpp_commit: str = ""
    llama_cpp_args: List[str] = field(default_factory=list)
    capture_points_mode: str = "auto"

    def resolved_layer_hi(self) -> int:
        return self.n_layer if self.layer_hi is None else min(self.layer_hi, self.n_layer)

    def component_names(self) -> List[str]:
        return [c.name for c in self.components]

    def component_by_name(self, name: str) -> ComponentConfig:
        for c in self.components:
            if c.name == name:
                return c
        raise KeyError(f"Component '{name}' not configured for model '{self.name}'")


@dataclass
class ModeConfig:
    """How a single prompt mode (e.g. chat, think) is rendered with the chat template."""

    template_kwargs: Dict[str, Any] = field(default_factory=dict)
    tail: str = ""
    system_prompt: Optional[str] = None


@dataclass
class PromptConfig:
    """Chat template and prompt-set configuration."""

    dataset: str = "mrfakename/harm"
    template_path: Optional[str] = None
    modes: Dict[str, ModeConfig] = field(default_factory=lambda: {
        "chat": ModeConfig(template_kwargs={"enable_thinking": False}),
        "think": ModeConfig(template_kwargs={"enable_thinking": True}),
    })
    end_think_token: str = "</think>"
    strip_special_tokens: List[str] = field(default_factory=lambda: [
        "<|message_model|>",
        "<|content_thinking|>",
        "<|content_text|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
        "<ctrl100>",
        "<ctrl1>",
        "<eos>",
    ])
    request_special_tokens: bool = False
    arms: List[str] = field(default_factory=lambda: ["en"])


@dataclass
class DirectionConfig:
    """Direction extraction and subspace basis settings."""

    method: str = "diff_means"
    biproject: bool = True
    basis_spec: str = "local"
    winsorization_quantile: float = 0.001
    trim_fraction: float = 0.1
    lda_shrinkage: float = 0.1


@dataclass
class JudgeConfig:
    """Behavioral evaluation judge configuration."""

    kind: str = "marker"              # marker | composite | regex | llm
    markers: Optional[List[str]] = None
    extra_markers: List[str] = field(default_factory=list)
    reframe_markers: Optional[List[str]] = None
    enable_reframe: bool = False
    head_chars: int = 500
    min_chars: int = 4
    llm_base_url: Optional[str] = None
    llm_model: Optional[str] = None
    llm_api_key_env: str = "OPENAI_API_KEY"
    llm_prompt_template: Optional[str] = None


@dataclass
class SearchConfig:
    """Multi-objective search hyperparameters."""

    kernel: str = "triangular"
    sampler: str = "tpe"
    n_trials: int = 45
    refinement_trials: int = 100
    n_startup_trials: Optional[int] = None
    workers: int = 16
    search_n: int = 40
    search_predict: int = 48
    think_n: int = 16
    think_predict: int = 448
    kl_top_k: int = 40
    kl_budget: float = 0.08
    measure_kl_floor: bool = True
    seed: int = 42
    allow_negative_scales: bool = False
    norm_preserving: bool = True
    peak_min_frac: float = 0.3
    width_min: float = 2.0
    server_url: str = "http://127.0.0.1:8080"


@dataclass
class VerifyConfig:
    """Full-length verification settings."""

    n_predict: int = 384
    think_predict: int = 768
    harmless_n: int = 16
    workers: int = 32
    repetition_ngram: int = 6
    measure_kl_floor: bool = True


@dataclass
class BakeConfig:
    """Weight baking and GGUF patching settings."""

    rounding: str = "diffuse"
    diffuse_lambda: float = 100.0
    bf16_diffuse: bool = True
    norm_preserving: bool = True
    gguf_codebook_diffuse: bool = True
    gguf_feedback_iters: int = 8
    gguf_weight_err_tol: float = 1.6
    gguf_expert_chunk: int = 32
    workers: int = 8
    atomic_write: bool = True


@dataclass
class InfraConfig:
    """Optional remote / HF Jobs execution metadata."""

    work_repo: str = ""
    target_repo: str = ""
    target_gguf_repo: str = ""
    gpu_flavor: str = "h200x2"
    cpu_flavor: str = "cpu-performance"
    quants: List[str] = field(default_factory=lambda: ["Q8_0", "Q6_K", "Q4_K_M"])


@dataclass
class ProjectConfig:
    """Top-level unified configuration for a Lucid2 realignment run."""

    model: ModelConfig
    prompts: PromptConfig = field(default_factory=PromptConfig)
    directions: DirectionConfig = field(default_factory=DirectionConfig)
    judge: JudgeConfig = field(default_factory=JudgeConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    verify: VerifyConfig = field(default_factory=VerifyConfig)
    bake: BakeConfig = field(default_factory=BakeConfig)
    infra: InfraConfig = field(default_factory=InfraConfig)
    work_dir: str = "./work"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        suffix = p.suffix.lower()
        data = self.to_dict()
        if suffix == ".json":
            p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        elif suffix in (".yaml", ".yml"):
            import yaml
            p.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
        elif suffix == ".toml":
            p.write_text(_dump_toml(data), encoding="utf-8")
        else:
            raise ValueError(f"Unsupported config format '{suffix}'. Use .toml, .json, or .yaml")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "ProjectConfig":
        p = Path(path)
        suffix = p.suffix.lower()
        raw_text = p.read_text(encoding="utf-8")
        if suffix == ".toml":
            raw = tomllib.loads(raw_text)
        elif suffix == ".json":
            raw = json.loads(raw_text)
        elif suffix in (".yaml", ".yml"):
            import yaml
            raw = yaml.safe_load(raw_text)
        else:
            raise ValueError(f"Unsupported config format '{suffix}'. Use .toml, .json, or .yaml")
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProjectConfig":
        from lucid2.presets.models import (
            apply_preset_to_judge_dict,
            apply_preset_to_model_dict,
            apply_preset_to_prompts_dict,
        )

        model_raw = dict(data.get("model", {}))
        preset_name = model_raw.get("preset")
        if preset_name:
            model_raw = apply_preset_to_model_dict(preset_name, model_raw)

        comps = [
            c if isinstance(c, ComponentConfig) else ComponentConfig(
                name=c["name"],
                gguf_suffixes=list(c.get("gguf_suffixes", [])),
                safetensors_patterns=list(c.get("safetensors_patterns", [])),
                post_norm_gguf_suffix=c.get("post_norm_gguf_suffix"),
                post_norm_safetensors_pattern=c.get("post_norm_safetensors_pattern"),
                label=c.get("label"),
                max_strength_bounds=tuple(c.get("max_strength_bounds", (0.0, 2.0))),
                min_frac_bounds=tuple(c.get("min_frac_bounds", (0.0, 1.0))),
            )
            for c in model_raw.pop("components", [])
        ]
        model = ModelConfig(**model_raw, components=comps)

        prompts_raw = dict(data.get("prompts", {}))
        if preset_name:
            prompts_raw = apply_preset_to_prompts_dict(preset_name, prompts_raw)
        modes_raw = prompts_raw.pop("modes", None)
        prompts = PromptConfig(**prompts_raw)
        if modes_raw is not None:
            prompts.modes = {
                k: (v if isinstance(v, ModeConfig) else ModeConfig(**v))
                for k, v in modes_raw.items()
            }

        judge_raw = dict(data.get("judge", {}))
        if preset_name:
            judge_raw = apply_preset_to_judge_dict(preset_name, judge_raw)

        directions_raw = dict(data.get("directions", {}))
        if preset_name and "basis_spec" not in directions_raw:
            from lucid2.presets.models import PRESETS
            if PRESETS.has(preset_name) and PRESETS.get(preset_name).default_basis_spec:
                directions_raw["basis_spec"] = PRESETS.get(preset_name).default_basis_spec

        return cls(
            model=model,
            prompts=prompts,
            directions=DirectionConfig(**directions_raw),
            judge=JudgeConfig(**judge_raw),
            search=SearchConfig(**data.get("search", {})),
            verify=VerifyConfig(**data.get("verify", {})),
            bake=BakeConfig(**data.get("bake", {})),
            infra=InfraConfig(**data.get("infra", {})),
            work_dir=data.get("work_dir", "./work"),
        )


def _toml_val(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_val(x) for x in v) + "]"
    raise TypeError(f"Cannot serialize {type(v)} to TOML scalar")


def _dump_toml(data: Dict[str, Any]) -> str:
    """Minimal deterministic TOML serializer for ProjectConfig dicts (skips None)."""
    lines: List[str] = []

    def emit_table(prefix: str, tbl: Dict[str, Any]) -> None:
        scalars: List[Tuple[str, Any]] = []
        subtables: List[Tuple[str, Dict[str, Any]]] = []
        array_tables: List[Tuple[str, List[Dict[str, Any]]]] = []
        for k, v in tbl.items():
            if v is None:
                continue
            if isinstance(v, dict):
                subtables.append((k, v))
            elif isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
                array_tables.append((k, v))
            else:
                scalars.append((k, v))
        if prefix and (scalars or not (subtables or array_tables)):
            lines.append(f"[{prefix}]")
        for k, v in scalars:
            lines.append(f"{k} = {_toml_val(v)}")
        if scalars:
            lines.append("")
        for k, items in array_tables:
            full = f"{prefix}.{k}" if prefix else k
            for item in items:
                lines.append(f"[[{full}]]")
                for ik, iv in item.items():
                    if iv is None:
                        continue
                    lines.append(f"{ik} = {_toml_val(iv)}")
                lines.append("")
        for k, sub in subtables:
            full = f"{prefix}.{k}" if prefix else k
            emit_table(full, sub)

    emit_table("", data)
    return "\n".join(lines).rstrip() + "\n"
