"""High-level Python SDK orchestrator (`RealignmentPipeline`) tying all stages together."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from lucid2.analysis.basis import BasisResult, build_basis, direction_stats_summary
from lucid2.analysis.directions import DirectionSet, compute_directions
from lucid2.capture.base import CAPTURE_BACKENDS, ActivationMeta, ActivationStore
from lucid2.config import ProjectConfig
from lucid2.data.prompts import PromptRenderer, build_prompt_datasets
from lucid2.edit.bake import BakeTensorReport, bake_safetensors, shards_for_edit
from lucid2.edit.merge_lora import MergedLoRAResult, build_merged_lora
from lucid2.edit.patch_gguf import PatchShardReport, patch_gguf_shard
from lucid2.edit.spec import EditSpec, build_edit_spec
from lucid2.eval.judges import Judge, build_judge
from lucid2.search.adapters import AdapterBuildResult, build_rank1_adapters
from lucid2.search.client import (
    ComponentPreflightResult,
    LlamaServerClient,
    preflight_check_lora_routing,
)
from lucid2.auto import realign
from lucid2.search.verify import verify_run


class RealignmentPipeline:
    """Ergonomic high-level facade for running any subset of the Lucid2 realignment pipeline."""

    def __init__(
        self,
        config: ProjectConfig | str | Path,
        *,
        judge: Optional[Judge] = None,
        client: Optional[LlamaServerClient] = None,
    ) -> None:
        self.cfg: ProjectConfig = (
            config if isinstance(config, ProjectConfig) else ProjectConfig.load(config)
        )
        self.work_dir = Path(self.cfg.work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.judge = judge
        self.client = client

    def prepare_prompts(
        self,
        src_dir: str | Path,
        out_dir: Optional[str | Path] = None,
        *,
        model_source: Optional[str | Path] = None,
        extra_arm_files: Optional[Dict[str, Dict[str, str | Path]]] = None,
    ) -> Dict[str, int]:
        renderer = PromptRenderer.from_config(self.cfg.prompts, model_source=model_source)
        return build_prompt_datasets(
            renderer,
            src_dir,
            out_dir or (self.work_dir / "data"),
            arms=self.cfg.prompts.arms or None,
            extra_arm_files=extra_arm_files,
        )

    def capture_activations(
        self,
        model_path: str | Path,
        prompts_jsonl: Optional[str | Path] = None,
        out_acts: Optional[str | Path] = None,
        *,
        backend: str = "llama_cpp",
        backend_kwargs: Optional[Dict[str, Any]] = None,
        **capture_kwargs: Any,
    ) -> ActivationMeta:
        backend_cls = CAPTURE_BACKENDS.get(backend)
        runner = backend_cls(**(backend_kwargs or {}))
        return runner.capture(
            model_path,
            prompts_jsonl or (self.work_dir / "data" / "capture.jsonl"),
            out_acts or (self.work_dir / "acts.f32"),
            **capture_kwargs,
        )

    def analyze_directions(
        self,
        acts_path: Optional[str | Path] = None,
        prompts_jsonl: Optional[str | Path] = None,
        out_npz: Optional[str | Path] = None,
    ) -> DirectionSet:
        store = ActivationStore(
            acts_path or (self.work_dir / "acts.f32"),
            prompts_jsonl or (self.work_dir / "data" / "capture.jsonl"),
            n_embd=self.cfg.model.n_embd,
        )
        dset = compute_directions(
            store,
            method=self.cfg.directions.method,
            biproject=self.cfg.directions.biproject,
            winsorization_quantile=self.cfg.directions.winsorization_quantile,
            opts={"trim_fraction": self.cfg.directions.trim_fraction},
        )
        dset.save(out_npz or (self.work_dir / "dirs.npz"))
        return dset

    def inspect_basis(self, dirs: DirectionSet | str | Path, spec: Optional[str] = None) -> Dict[str, Any]:
        dset = dirs if isinstance(dirs, DirectionSet) else DirectionSet.load(dirs)
        return direction_stats_summary(dset, spec or self.cfg.directions.basis_spec)

    def build_adapters(
        self,
        gguf_dir: str | Path,
        dirs: DirectionSet | str | Path,
        out_dir: Optional[str | Path] = None,
        *,
        basis_spec: Optional[str] = None,
    ) -> AdapterBuildResult:
        dset = dirs if isinstance(dirs, DirectionSet) else DirectionSet.load(dirs)
        return build_rank1_adapters(
            gguf_dir,
            dset,
            basis_spec or self.cfg.directions.basis_spec,
            out_dir or (self.work_dir / "adapters"),
            self.cfg.model,
        )

    def preflight(
        self,
        adapters_dir: Optional[str | Path] = None,
        data_dir: Optional[str | Path] = None,
        *,
        n_prompts: int = 4,
        test_scale: float = 2.0,
    ) -> List[ComponentPreflightResult]:
        import json
        from lucid2.data.prompts import read_jsonl

        ad_path = Path(adapters_dir or (self.work_dir / "adapters"))
        d_path = Path(data_dir or (self.work_dir / "data"))
        index = json.loads((ad_path / "index.json").read_text(encoding="utf-8"))
        good = read_jsonl(d_path / "eval_good.jsonl")[:n_prompts]
        srv = self.client or LlamaServerClient(
            self.cfg.search.server_url,
            special_tokens=self.cfg.prompts.request_special_tokens,
            has_adapters_loaded=True,
        )
        return preflight_check_lora_routing(srv, index, [e["chat"] for e in good], test_scale=test_scale)

    def search(self, model=None, **kwargs):
        """Search the stock model directly. No adapters are required."""
        from lucid2.search.runner import Settings
        cfg=self.cfg.search
        kwargs.setdefault("work_dir",self.work_dir)
        kwargs.setdefault("n_trials",cfg.n_trials)
        kwargs.setdefault("refinement_trials", cfg.refinement_trials)
        kwargs.setdefault("settings",Settings(seed=cfg.seed,startup=cfg.n_startup_trials))
        return realign(model or self.cfg.model.source_repo,**kwargs)

    def verify(
        self,
        trial: str = "base",
        *,
        data_dir: Optional[str | Path] = None,
        adapters_dir: Optional[str | Path] = None,
        trials_jsonl: Optional[str | Path] = None,
        out_path: Optional[str | Path] = None,
        artifact_mode: bool = False,
    ) -> Dict[str, Any]:
        out = out_path or (self.work_dir / "verify" / f"v_{'artifact' if artifact_mode else trial}.json")
        return verify_run(
            self.cfg,
            data_dir or (self.work_dir / "data"),
            out,
            trial=trial,
            adapters_dir=adapters_dir or (self.work_dir / "adapters"),
            trials_jsonl=trials_jsonl or (self.work_dir / "search" / "trials.jsonl"),
            artifact_mode=artifact_mode,
            client=self.client,
            judge=self.judge or build_judge(self.cfg.judge,self.cfg.prompts),
        )

    def make_edit(
        self,
        trial_number: int,
        *,
        dirs_npz: Optional[str | Path] = None,
        trials_jsonl: Optional[str | Path] = None,
        adapters_dir: Optional[str | Path] = None,
        out_npz: Optional[str | Path] = None,
        basis_spec: Optional[str] = None,
    ) -> EditSpec:
        ad_dir = Path(adapters_dir or (self.work_dir / "adapters"))
        dset = DirectionSet.load(dirs_npz or (self.work_dir / "dirs.npz"))
        gains = ad_dir / "gains.npz"
        manifest = ad_dir / "manifest.json"
        spec = build_edit_spec(
            dset,
            basis_spec or self.cfg.directions.basis_spec,
            trials_jsonl or (self.work_dir / "search" / "trials.jsonl"),
            trial_number,
            self.cfg.model,
            gains_npz=gains if gains.exists() else None,
            adapters_manifest=manifest if manifest.exists() else None,
        )
        spec.save(out_npz or (self.work_dir / "edit.npz"))
        return spec

    def bake(
        self,
        model_dir: str | Path,
        edit: EditSpec | str | Path,
        *,
        only_shards: Optional[Sequence[str]] = None,
    ) -> List[BakeTensorReport]:
        spec = edit if isinstance(edit, EditSpec) else EditSpec.load(edit)
        return bake_safetensors(
            model_dir,
            spec,
            model_cfg=self.cfg.model,
            bake_cfg=self.cfg.bake,
            only_shards=only_shards,
        )

    def patch_gguf(
        self,
        gguf_path: str | Path,
        edit: EditSpec | str | Path,
        *,
        libggml_dir: Optional[str | Path] = None,
        output_path: Optional[str | Path] = None,
    ) -> PatchShardReport:
        spec = edit if isinstance(edit, EditSpec) else EditSpec.load(edit)
        return patch_gguf_shard(
            gguf_path,
            spec,
            libggml_dir=libggml_dir,
            output_path=output_path,
            model_cfg=self.cfg.model,
            bake_cfg=self.cfg.bake,
        )

    def merge_lora(
        self,
        gguf_dir: str | Path,
        edit: EditSpec | str | Path,
        out_path: str | Path,
    ) -> MergedLoRAResult:
        spec = edit if isinstance(edit, EditSpec) else EditSpec.load(edit)
        return build_merged_lora(gguf_dir, spec, out_path, model_cfg=self.cfg.model)
