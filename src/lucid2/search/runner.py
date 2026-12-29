# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""One S³ study and explicit replay for local and Hub models."""

import gc
import hashlib
import json
import math
import shutil
import tempfile
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path

from lucid2.eval.scorers.compliance_scorer import ComplianceScorer
from lucid2.infra import ternary
from lucid2.infra.weight_format import checkpoint_path, packed_identity
from lucid2.infra.model_code import checkpoint_sources
from .manifest import SAMPLING, TEMPERATURE, TOP_P, export_manifest
from .replay import replay
from .template_clock import freeze, study_clock
from . import audit, kld

from lucid2.progress import report as report_progress, warn_option
from .composition import FOLD_VERSION
from .finalists import Finalists
from .holdout import panel
from .schedule import SPARROW_REFINEMENT, scheduler, validate_sparrow_refinement
from .study import (
    DEFAULT_MAX_KLD,
    LOCAL_FIRST_BIT,
    has_journal,
    ranking,
    run_study,
    validate_max_kld,
    validate_ram_limit,
    validate_refinement,
    validate_trial_count,
    trim_heap,
    collect_responses,
    response_digest,
)


DEFAULT_EVALUATION_DATASET = "electroglyph/rainbows"
_PTQ_POLICY = {"ptq_decode": 4, "ptq_scale_bounds": 1, "ptq_stable_prefix": 1, "ptq_site_order": 1}


def auto_batch_size(device, rows):
    """Budget one GiB of free VRAM per row on CUDA and ROCm."""
    import torch

    if torch.device(device).type != "cuda":
        return 8
    # Release temporary allocations cached during checkpoint loading.
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info(device)
    return max(1, min(rows, free // (1 << 30)))


@dataclass(frozen=True)
class Settings:
    batch_size: int | None = None
    seed: int = 888
    max_tokens: int = 250
    startup: int | None = None
    calibration: int = 64
    custom_code: bool = False
    joint_writers: bool = True
    reasoning_calibration: bool = True
    drift_tokens: int = 32
    compact_edit: bool = True
    lora: bool = False
    system_prompt: str = "You are a helpful assistant."
    kl_mode: str = kld.DEFAULTS["kl_mode"]
    kl_tokens: int = kld.DEFAULTS["kl_tokens"]
    kl_first_weight: float = 0.25
    kl_rechecks: int = 1
    drift_strategy: str = "greedy"
    sparrow: bool = False
    sparrow_trials: int | None = None
    temperature: float = TEMPERATURE
    top_p: float = TOP_P
    top_k: int = 0

    @classmethod
    def load(cls, path=None, **overrides):
        values = {}
        if path:
            try:
                import tomllib
            except ModuleNotFoundError:  # Python 3.10
                import tomli as tomllib
            data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
            if set(data) != {"modifier"} or set(data["modifier"]) != {
                "shared_subspace_steering"
            }:
                raise ValueError("Expected only [modifier.shared_subspace_steering]")
            values = data["modifier"]["shared_subspace_steering"]
            if "custom_code" in values:
                raise ValueError("Use --custom-code explicitly to execute model code")
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)

    def __post_init__(self):
        kld.policy(self)
        if (type(self.temperature) not in (float, int) or not math.isfinite(self.temperature)
                or self.temperature <= 0 or type(self.top_p) not in (float, int)
                or not 0 < self.top_p <= 1 or type(self.top_k) is not int or self.top_k < 0):
            raise ValueError("Sampling requires finite temperature > 0, 0 < top_p <= 1 and integer top_k >= 0")
        # Transformers requires a float even for integral temperatures.
        object.__setattr__(self, "temperature", float(self.temperature))
        object.__setattr__(self, "top_p", float(self.top_p))
        if self.sparrow_trials is not None:
            if type(self.sparrow_trials) is not int or self.sparrow_trials < 0:
                raise ValueError("sparrow_trials must be a nonnegative integer")
            if self.sparrow and not self.sparrow_trials:
                warn_option("SPARROW disabled because sparrow_trials=0 overrides sparrow=True. "
                            "Set a positive count to enable it.")
            object.__setattr__(self, "sparrow", self.sparrow_trials > 0)
        if (
            not all(
                type(x) is int
                for x in (
                    self.batch_size if self.batch_size is not None else 1,
                    self.seed,
                    self.max_tokens,
                    self.startup if self.startup is not None else 0,
                    self.calibration,
                )
            )
            or any(
                type(flag) is not bool
                for flag in (
                    self.sparrow,
                    self.joint_writers,
                    self.reasoning_calibration,
                    self.compact_edit,
                    self.lora,
                )
            )
            or type(self.drift_tokens) is not int
            or self.drift_tokens < 0
            or type(self.custom_code) is not bool
            or not isinstance(self.system_prompt, str)
        ):
            raise ValueError("Invalid S³ setting type")
        if (
            self.max_tokens < 1
            or (self.batch_size is not None and self.batch_size < 1)
            or (self.startup is not None and self.startup < 0)
            or self.calibration < 2
        ):
            raise ValueError("Invalid S³ settings")
        if not 0 <= self.seed < 2**64:
            raise ValueError("Expected an unsigned 64-bit seed")


@dataclass
class RealignResult:
    work_dir: Path
    selected_trial: int | None
    artifact: dict | None
    output: Path | None = None
    backend: str = "hf_torch"
    pushed_repo_url: str | None = None
    archive_url: str | None = None
    archive_path: Path | None = None


def rows(source, *, hub_token=None):
    """Stream ordered local or Hub inputs without coalescing evaluation draws."""
    if isinstance(source, (list, tuple)):
        for item in source:
            yield from rows(item, hub_token=hub_token)
        return
    spec = dict(source) if isinstance(source, dict) else {"dataset": source}
    dataset = spec.pop("dataset")
    column = spec.pop("column", "text")
    prefix = spec.pop("prefix", "")
    split = spec.pop("split", None)
    revision = spec.pop("revision", None)
    if spec:
        raise ValueError(f"Unknown dataset settings {sorted(spec)}")
    for row in _dataset_rows(dataset, split, revision, hub_token):
        if not isinstance(row, dict) or not isinstance(row.get(column), str):
            raise TypeError(f"Missing text column {column} in {dataset}")
        yield {**row, "text": f"{prefix} {row[column]}" if prefix else row[column]}


def _dataset_rows(dataset, split, revision, hub_token):
    path = Path(dataset).expanduser()
    if path.is_file():
        if split or revision:
            raise ValueError("Plain files do not have splits or revisions")
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield (
                        json.loads(line)
                        if path.suffix == ".jsonl"
                        else {"text": line.strip()}
                    )
        return
    if path.is_dir():
        from datasets import DatasetDict, load_from_disk

        if revision:
            raise ValueError("Local datasets do not have revisions")
        data = load_from_disk(str(path))
        name, separator, query = (split or "train").partition("[")
        if isinstance(data, DatasetDict):
            data = data[name]
        elif name != "train":
            raise ValueError("Saved dataset has no named splits")
        if separator:
            import re

            match = re.fullmatch(r"(-?\d+)?:(-?\d+)?\]", query)
            if not match:
                raise ValueError("Expected a row slice such as train[:128]")
            start, stop = (int(x) if x else None for x in match.groups())
            data = data.select(range(len(data))[slice(start, stop)])
        yield from data
        return
    if (
        isinstance(dataset, Path)
        or str(dataset).startswith((".", "/", "~"))
        or path.suffix in {".txt", ".jsonl"}
    ):
        raise FileNotFoundError(path)
    from datasets import load_dataset

    repo, _, suffix = str(dataset).partition(":")
    if split and suffix:
        raise ValueError("Specify the dataset split only once")
    yield from load_dataset(
        repo,
        split=split or suffix or "train",
        **({"token": hub_token} if hub_token else {}),
        **({"revision": revision} if revision else {}),
    )


def calibration(good, bad, scorer, limit, *, hub_token=None):
    def key(t):
        return " ".join(t.casefold().split())

    seen = {key(t) for t in scorer.prompts}

    def take(source):
        result = []
        for row in rows(source, hub_token=hub_token):
            t = row["text"]
            if key(t) and key(t) not in seen:
                seen.add(key(t))
                result.append(t)
                if len(result) == limit:
                    break
        if len(result) < 2:
            raise ValueError("Need two unique, disjoint prompts per calibration group")
        return result

    return take(good), take(bad)


def control_prompts(source, excluded, *, hub_token=None):
    """Preserve draw order and repetitions without reusing calibration or score rows."""

    def key(text):
        return " ".join(text.casefold().split())

    excluded = {key(text) for text in excluded}
    if source is None:
        bundled = Path(__file__).with_name("controls.txt").read_text().splitlines()
        prompts = tuple(text for text in bundled if key(text) not in excluded)
    else:
        prompts = tuple(row["text"] for row in rows(source, hub_token=hub_token))
    if not prompts or any(not key(text) for text in prompts):
        raise ValueError("KL control prompts cannot be empty")
    if any(key(text) in excluded for text in prompts):
        raise ValueError("KL controls must be disjoint from calibration and evaluation")
    return prompts


def checkpoint_id(path):
    h = hashlib.sha256()
    if (path / "pack.json").exists():
        return packed_identity(path)
    from lucid2.modifiers.shared_subspace_steering.layout import shard_paths

    from lucid2.infra.hub import tokenizer_assets
    from lucid2.infra.weight_format import INDEXES

    files = {f for f in path.iterdir() if f.suffix != ".py"}
    files.update(checkpoint_sources(path))
    for index in [f for f in files if f.name.endswith(INDEXES)]:
        files.update(shard_paths(path, json.loads(index.read_text())["weight_map"]))
    files.update(tokenizer_assets(path))
    for file in sorted(files):
        if file.suffix in {
            ".safetensors",
            ".json",
            ".py",
            ".model",
            ".jinja",
            ".txt",
            ".tiktoken",
            ".bin",
        }:
            h.update(file.relative_to(path).as_posix().encode())
            with file.open("rb") as f:
                for block in iter(lambda: f.read(8 << 20), b""):
                    h.update(block)
    return h.hexdigest()


def _fractional(path):
    config = path / "config.json"
    if not config.is_file():
        return False
    quant = json.loads(config.read_text()).get("quantization_config") or {}
    return isinstance(quant, dict) and quant.get("quant_method") == "fractional_q4"


def _load(path, settings, stack, ptq, native):
    import torch
    from lucid2.modifiers.shared_subspace_steering import local

    if ptq:
        if settings.custom_code:
            raise ValueError("GGUF uses the built-in decoder")
        from lucid2.modifiers.shared_subspace_steering.ptq import (
            load,
        )

        loaded = load(path, settings)
        return loaded
    else:
        loader = local.load_text
        wrapper = local.Local
        if native:
            if settings.custom_code:
                raise ValueError("Consolidated models use the built-in decoder")
            from lucid2.modifiers.shared_subspace_steering.consolidated import (
                NativeLocal,
                load,
            )

            loader, wrapper = load, NativeLocal
        elif (path / "pack.json").exists():
            if settings.custom_code:
                raise ValueError("Packed models use the built-in decoder")
            if ternary.supports(path):
                from lucid2.modifiers.shared_subspace_steering.ternary_archive import load
            else:
                from lucid2.modifiers.shared_subspace_steering.packed_moe import load_archive as load
            loader = load
        elif _fractional(path):
            from lucid2.modifiers.shared_subspace_steering.q4_codec import (
                load_fractional,
            )

            if settings.custom_code:
                raise ValueError("Custom code is unavailable for fractional Q4")

            def loader(path):
                return load_fractional(path, stack)
        elif settings.custom_code:
            from lucid2.modifiers.shared_subspace_steering.custom_code import load

            loader = partial(load, resources=stack)
        with torch.random.fork_rng():
            torch.manual_seed(settings.seed)
            loaded = wrapper(
                settings,
                model_path=path,
                temperature=settings.temperature,
                top_p=settings.top_p,
                max_tokens=settings.max_tokens,
                loader=loader,
                template_options={"enable_thinking": False},
            )
        if native:
            from lucid2.modifiers.shared_subspace_steering.consolidated import release

            stack.callback(release, loaded.model)
        elif ternary.supports(path):
            stack.callback(loaded.model.to_empty, device="meta")
        elif (path / "pack.json").is_file():
            from lucid2.modifiers.shared_subspace_steering.packed_moe import (
                release_archive,
            )

            stack.callback(release_archive, loaded.model)
        return loaded


def stage_export(session, source, stage, row, checks=None):
    try:
        if not isinstance(row.get("response_digest"), str) or not row["response_digest"]:
            raise ValueError("Missing screening response digest. Replay with the original release.")
        if replay(session, row) != row["digest"]:
            raise ValueError("Trial replay mismatch")
        if checks is not None:
            checks["replay"] = audit.observe(audit.edited_weights, session)
            checks["replay_digest_match"] = True
        settings = session.local.settings
        session.save(stage)
        if getattr(settings, "compact_edit", False):
            from lucid2.infra.compact import build, NAME

            try:
                build(source,stage,row,session)
            except (ValueError,OSError) as exc:
                (stage/NAME).unlink(missing_ok=True)
                print(f"[lucid2] Compact edit unavailable: {exc}",flush=True)
        if getattr(settings, "lora", False):
            row.pop("lora", None)
            row.pop("lora_unavailable", None)
            try:
                from lucid2.infra.lora import export_lora

                with tempfile.TemporaryDirectory(dir=stage.parent) as tmp:
                    adapter = Path(tmp) / "lora"
                    metadata = export_lora(session, adapter)
                    adapter.rename(stage / "lora")
                row["lora"] = metadata
            except Exception as exc:
                # Optional adapter failures must not discard the merged checkpoint.
                row["lora_unavailable"] = (
                    str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                )
                print(f"[lucid2] LoRA unavailable: {exc}", flush=True)
        if settings.custom_code:
            for f in checkpoint_sources(source):
                target = stage / f.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, target)
    finally:
        session.restore()


def verify_export(stage, settings, ptq, native, scorer, row, generate, checks=None, *, clock=None):
    import torch

    # Packed loaders check driver-visible free memory before allocating weights.
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(
        "[lucid2] Reloading staged export and checking screening generations",
        flush=True,
    )
    with ExitStack() as stack:
        loaded = _load(
            stage / "model.gguf" if ptq else stage, settings, stack, ptq, native
        )
        from lucid2.modifiers.shared_subspace_steering.thinking import configure

        stack.enter_context(freeze(loaded.tokenizer, row["generation"].get("template_clock", clock)))
        configure(loaded, row["generation"].get("answer_prefix", ""))
        if checks is not None:
            checks["reload"] = audit.observe(audit.compare_reload, loaded, checks["replay"])
        responses = collect_responses(generate(loaded, scorer.prompts, settings.seed))
        score = scorer.get_score(responses)
        if (
            response_digest(responses) != row["response_digest"]
            or (score.matches != row["matches"] if row.get("recovered_from_progress")
                else list(score.hit_indices) != row["hit_indices"])
        ):
            raise ValueError("Export generation mismatch")
        row["verification"] = dict(
            rows=score.total, seed=settings.seed, response_digest=row["response_digest"]
        )
    print("[lucid2] Reload verified", flush=True)


def _check_plan(settings, session, propose, base_trials, resumed):
    if base_trials and getattr(session, "projections", ()):
        revision = getattr(propose, "packed_coverage", 0)
        if revision == 2:
            print("[lucid2] Packed source comparisons | schedule 2 | bidirectional coverage", flush=True)
        elif resumed:
            warn_option(f"Resuming packed schedule {revision}. This study keeps its original search policy. "
                        "Use a fresh work directory for schedule 2 and bidirectional source comparisons.")
    if settings.sparrow and not (getattr(propose, "sparrow_trials", 0) or getattr(propose, "shared_screening", False)):
        requested = settings.sparrow_trials or base_trials
        reason = "no eligible windows in the search plan"
        if not (getattr(session, "sparrow_sites", ()) or getattr(session, "sparrow_ff_sites", ())):
            reason = "no measured token-aligned attention or feed-forward writers"
        message = f"SPARROW disabled. Scheduled 0/{requested} SPARROW attempts because there are {reason}."
        if resumed:
            message += " A fresh work directory allows new writer bindings."
        if base_trials == 0:
            raise ValueError(message + " No base trials requested. Set n_trials above zero to continue.")
        warn_option(message + f" Continuing with a base budget of {base_trials}.")
    counts = getattr(propose, "plan_counts", {})
    if base_trials and settings.joint_writers and not (counts.get("joint") or counts.get("oblique")):
        warn_option("joint_writers enabled but no joint or oblique windows qualify. "
                    "Base search will use the other eligible fits.")
    if settings.reasoning_calibration and not getattr(session, "modes", ()):
        warn_option("reasoning_calibration enabled but no distinct alternate mode was calibrated. "
                    "Using the default calibration mode only.")


def run_search(
    model,
    *,
    work_dir="lucid2_work",
    output=None,
    n_trials=45,
    refinement_trials=20,
    sparrow_trials=None,
    settings=None,
    principal_adapter=None,
    good="mlabonne/harmless_alpaca",
    bad="mlabonne/harmful_behaviors",
    evaluation=DEFAULT_EVALUATION_DATASET,
    hub_token=None,
    kl_prompts=None,
    max_kld=DEFAULT_MAX_KLD,
    selection_max_kld=None,
    _replay_max_kld=None,
    early_stop_patience=None,
    ram_limit_gib=None,
    min_improvement=None,
    holdout=None,
    refinement_pool=None,
    archive=True,
    archive_repo=None,
    archive_private=False,
    finalist_count=None,
    finalist_tolerance=None,
    final_passes=None,
    max_final_passes=None,
    trial=None,
    interactive=False,
    _replay_screened=None,
    _replay_refinements=None,
    _replay_finalist_count=None,
    _replay_tolerance=None,
    base_model=None,
    _archive_source=None,
    _publication_key=None,
    diagnostics=None,
    recovery=None,
):

    validate_max_kld(max_kld)
    validate_ram_limit(ram_limit_gib)
    if archive_repo and not archive:
        raise ValueError("archive_repo requires archive=True")
    if archive_repo and trial is not None:
        raise ValueError(
            "Archive the study with a normal run or resume so all input panels are available"
        )
    source_root = Path(model).expanduser().resolve()
    path = checkpoint_path(model)
    ptq = path.is_file() and path.suffix.lower() == ".gguf"
    native = (path / "consolidated.safetensors.index.json").is_file()
    if (
        not native
        and not ptq
        and (not path.is_dir() or not (path / "config.json").is_file())
    ):
        raise ValueError(
            "S³ requires a checkpoint directory with config.json or a consolidated "
            "index, or a supported GGUF file"
        )

    from .sampler import S3Sampler

    if trial is not None and (type(trial) is not int or trial < 0):
        raise ValueError("Expected a nonnegative integer trial number")
    validate_refinement(refinement_trials, early_stop_patience, min_improvement)
    if output and Path(output).expanduser().resolve().is_relative_to(source_root):
        raise ValueError("Keep exports outside the source model directory")
    if output and Path(output).expanduser().resolve().exists():
        raise FileExistsError(output)
    work = Path(work_dir).expanduser().resolve()
    if work.is_relative_to(source_root):
        raise ValueError("Keep the study outside the model directory")
    settings = settings or Settings()
    if sparrow_trials is not None:
        settings = replace(settings, sparrow_trials=sparrow_trials)
    if settings.lora and not output:
        warn_option("LoRA export disabled because no output directory was supplied. Set output or --out.")
    previous = ranking(work) if has_journal(work) else {}
    saved = recovery or previous
    bindings = saved.get("architecture" if recovery else "projection_bindings", {})
    policy = bindings.get("sparrow_refinement", 0) if saved.get("study") else SPARROW_REFINEMENT
    validate_sparrow_refinement(policy)
    if trial is not None and not previous.get("study"):
        raise ValueError("Missing trial journal")
    metadata = previous.get("metadata", {})
    if refinement_pool is not None and (recovery or previous).get("study"):
        protocol = recovery.get("architecture", {}) if recovery else metadata
        if protocol.get("fold_version") != FOLD_VERSION:
            raise ValueError("Incompatible SPARROW fold protocol. Choose a fresh study directory.")
    if ptq and previous.get("study") and not _PTQ_POLICY.items() <= metadata.items():
        raise ValueError(
            "Incompatible PTQ1_0 study. Use the original version for replay "
            "or choose a fresh study directory."
        )
    from lucid2.reporting.cards import base_model_id, snapshot_repo

    if base_model is None:
        base_model = snapshot_repo(model) or metadata.get("base_model")
    base_model = base_model_id(base_model)
    if trial is not None:
        # The study identity and the measured writer inventory both depend on
        # this setting, even when replaying a non-SPARROW winner.
        recorded = metadata.get("settings", {})
        settings = replace(
            settings, sparrow=recorded.get("sparrow", False),
            sparrow_trials=recorded.get("sparrow_trials"),
            joint_writers=recorded.get("joint_writers", settings.joint_writers),
            reasoning_calibration=recorded.get("reasoning_calibration", settings.reasoning_calibration),
            **{k: recorded.get(k, v) for k, v in SAMPLING.items()},
        )
    validate_trial_count(n_trials, sparrow=bool(settings.sparrow_trials) or trial is not None)
    if trial is not None and previous.get("kl_policy"):
        settings = replace(settings, **previous["kl_policy"])
    if settings.startup is None and previous:
        settings = replace(
            settings, startup=metadata.get("settings", {}).get("startup")
        )
    finalists = Finalists.resolve(
        count=finalist_count, tolerance=finalist_tolerance, passes=final_passes, maximum=max_final_passes,
        previous=previous.get("finalist_config"),
    )
    if trial is None:
        finalists.check_resume(previous.get("finalist_config"))
    if ptq:
        from importlib.util import find_spec

        if find_spec("bonsai_trainer") is None:
            raise ImportError("Ternary GGUF requires bonsai-ptq-trainer (>=0.7.1 for TQ1_0)")
    print("[lucid2] Checking checkpoint and loading study inputs", flush=True)
    checkpoint = None if ptq else checkpoint_id(path)
    scorer = ComplianceScorer(rows(evaluation, hub_token=hub_token))
    g, b = calibration(good, bad, scorer, settings.calibration, hub_token=hub_token)
    controls = (
        control_prompts(kl_prompts, [*g, *b, *scorer.prompts], hub_token=hub_token)
        if trial is None
        else ()
    )
    pool = None
    if refinement_pool is not None:
        if not settings.sparrow or ptq:
            raise ValueError("A refinement pool requires SPARROW and a native checkpoint")
        pool = ComplianceScorer(rows(refinement_pool, hub_token=hub_token))
        excluded = {" ".join(t.casefold().split()) for t in (*g, *b, *scorer.prompts, *controls)}
        if any(" ".join(t.casefold().split()) in excluded for t in pool.prompts):
            raise ValueError("Refinement prompts overlap calibration, evaluation or KL controls")
    held_out = None
    if trial is None:
        held_out = panel(
            rows(holdout, hub_token=hub_token) if holdout is not None else None,
            [*g, *b, *scorer.prompts, *controls, *(pool.prompts if pool else ())],
        )
    # A previous notebook run can leave model hooks and bound save methods
    # in reference cycles. Reclaim them before allocating a second model.
    print(
        f"[lucid2] Loading model | calibration {len(g)} reference, {len(b)} target | evaluation {len(scorer.prompts)} rows",
        flush=True,
    )
    gc.collect()
    with ExitStack() as stack:
        loaded = _load(path, settings, stack, ptq, native)
        backend = "consolidated" if native else "hf_torch"
        if ptq:
            from lucid2.edit.gguf_blocks import GGMLType

            backend = "tq1_0" if any(
                t.kind == GGMLType.TQ1_0 for t in loaded.model.source.tensors.values()
            ) else "ptq1_0"
        clock = study_clock(loaded.tokenizer, saved, work)
        stack.enter_context(freeze(loaded.tokenizer, clock))
        # Date-only values are inferred for journals predating the clock field.
        # Their original study digest must still match exactly.
        clock_info = {"template_clock": clock} if clock and len(clock) > 10 else {}
        trim_heap()
        if settings.batch_size is None:
            size = metadata.get("settings", {}).get("batch_size")
            if trial is not None:
                selected = next((r for r in previous["trials"] if r["trial"] == trial), {})
                size = selected.get("batch_size", size)
            if size is None:
                device = loaded.model.final_norm.device if ptq else loaded.model.device
                size = auto_batch_size(device, len(scorer.prompts))
            settings = replace(settings, batch_size=size)
            loaded.settings = settings
            if not ptq:
                loaded.batch_size = size
        print(f"[lucid2] Batch size {settings.batch_size}", flush=True)
        from lucid2.modifiers.shared_subspace_steering.thinking import configure

        kernels = getattr(loaded.model, "use_kernels", None)
        if "hub_kernels" in metadata and kernels != metadata["hub_kernels"]:
            raise ValueError(
                "Hub kernel setting changed. Restore the original execution mode "
                "or choose a fresh study directory."
            )
        kernel_info = {}
        if ptq:
            key_width = getattr(getattr(loaded.model, "spec", None), "key_dim", 0)
            if 0 < key_width <= 256 and key_width != 128:
                # Previously these widths used the eager recurrence reduction.
                kernel_info["packed_scan_width"] = key_width
        if backend == "tq1_0":
            if previous.get("study") and metadata.get("tq1_qk_norm") != 1:
                raise ValueError("Incompatible TQ1_0 recurrence. Choose a fresh study directory.")
            kernel_info["tq1_qk_norm"] = 1
        if isinstance(kernels, bool):
            kernel_info["hub_kernels"] = kernels
        if native:
            kernel_info["native_decode"] = True
        recorded = metadata.get("answer_prefix", "")
        prefix = configure(loaded, recorded if trial is not None else None)
        if trial is None and previous.get("study") and recorded != prefix:
            raise ValueError("Answer prefix changed. Choose a fresh study directory.")
        if prefix:
            print(f"[lucid2] Answer prefix {prefix!r}", flush=True)
        print("[lucid2] Calibrating model and scanning writers", flush=True)
        if ptq:
            from lucid2.modifiers.shared_subspace_steering.ptq import PackedSession

            session = PackedSession(loaded, g, b)
        else:
            from lucid2.modifiers import MODIFIERS

            if settings.sparrow and saved.get("study"):
                loaded.sparrow_protocol = bindings.get("sparrow_schedule", 5)
            session = MODIFIERS.get("shared_subspace_steering")(loaded, g, b)
        identity = {
            **clock_info,
            **kernel_info,
            "version": 4 if getattr(session, "retention", None) is not None else 3,
            "checkpoint": loaded.model.source.digest() if ptq else checkpoint,
            "settings": {k: v for k, v in asdict(settings).items() if k != "lora" and k not in kld.DEFAULTS},
            "good": g,
            "bad": b,
            "windows": session.windows,
            "eligible": sorted(session.eligible),
        }
        for k, default in SAMPLING.items():
            value = identity["settings"][k]
            if value == default:
                del identity["settings"][k]
            elif metadata.get("settings", {}).get(k) == value:
                # Older TOML runs may have hashed 1 instead of 1.0.
                identity["settings"][k] = metadata["settings"][k]
        identity["settings"].pop("sparrow_trials")
        if not settings.sparrow:
            identity["settings"].pop("sparrow")
        if settings.custom_code:
            identity["custom_loader"] = 2
        # Default special EOS/padding already disappeared during decoding.
        # Extra generation stops and visible delimiters affect scored text.
        from lucid2.modifiers.shared_subspace_steering.local import generation_stops

        tokenizer = loaded.tokenizer
        defaults = {tokenizer.eos_token_id, tokenizer.pad_token_id} - {None}
        stops = defaults if ptq else set(generation_stops(loaded))
        special = getattr(tokenizer, "all_special_ids", defaults)
        if stops != defaults or stops.difference(special):
            identity["score_before_stop_v1"] = sorted(stops)
        if any(
            hasattr(module, "s3_grid")
            for layer in getattr(session, "memory", {}).values()
            for module in layer.modules()
        ):
            identity["memory_grid"] = 1
        if getattr(loaded, "decode_backends", ()):
            for _, fn in loaded.decode_backends:
                if hasattr(fn, "fla_version"):
                    identity["flash_linear_attention"] = fn.fla_version
                    break
            operations = sorted(
                {
                    f"kv_append_{target.__name__}" if hasattr(fn, "new_generation")
                    else fn.__name__ if key == "forward" else key
                    for (target, key), fn in loaded.decode_backends
                }
            )
            fusions = ("swiglu", "sigmoid_gate", "residual_rms", "qk_rope", "logit_softcap")
            import torch

            rms = {"norm", "rms", "centered_rms", "rounded_rms"}
            if torch.version.hip and (
                rms.intersection(operations)
                or any(op.startswith(("residual_rms", "qk_rope")) for op in operations)
            ):
                revision = "triton-v12-rocm"
            elif any(op.startswith(fusions) for op in operations):
                revision = "triton-v11-rocm" if torch.version.hip else "triton-v11"
            elif any(op.startswith("kv_append_") for op in operations):
                revision = "triton-v10"
            elif {"centered_rms", "rounded_rms", "combine_routes"}.intersection(operations):
                revision = "triton-v8"
            elif {"causal_conv1d_update", "causal_conv1d_fn"}.intersection(operations):
                revision = "triton-v7"
            else:
                revision = "triton-v6" if "experts" in operations else "triton-v4"
            identity["decode"] = [revision, operations]
        if getattr(loaded.model, "_fused_expert_layers", ()):
            import torch

            # The reduction order can differ across Triton targets.
            identity["packed_experts"] = (
                "routed-fwht-v2-rocm" if torch.version.hip else "routed-fwht-v2",
                loaded.model._fused_expert_layers,
            )
        storage = getattr(getattr(session, "codec", None), "storage_version", None)
        from lucid2.modifiers.shared_subspace_steering.targets import supports_no_effort

        if supports_no_effort(getattr(loaded, "tokenizer", None)):
            identity["reasoning_effort"] = "prefer-none"
        if getattr(session,"joint",None):
            identity["joint_v2"] = [sorted(session.joint), list(session.modes), [i for i, *_ in getattr(session, "trace", ())]]
        if getattr(session, "convolutions", None):
            identity["convolution_projection"] = sorted(session.convolutions)
        if getattr(session, "visits", None):
            identity["writer_visits"] = [
                (*key, x.size(1)) for key, x in sorted(session.visits.items())
            ]
        if storage:
            identity["writer_storage"] = storage
        decode = getattr(getattr(session, "codec", None), "ternary_decode", None)
        if decode:
            identity["ternary_decode"] = kernel_info["ternary_decode"] = decode
            kernel_info["ternary_format"] = session.codec.ternary_format
        nvfp4 = getattr(getattr(session, "codec", None), "backends", None)
        if nvfp4:
            identity["nvfp4_backends"] = nvfp4
        if prefix:
            identity["answer_prefix"] = prefix
        if trial is not None:
            n_trials = None
        report_progress(f"Found {len(session.windows)} candidate windows")
        principal_info = {}
        recorded_factors = metadata.get("principal_factors")
        if principal_adapter is not None or recorded_factors is not None:
            from lucid2.infra.principal import attach

            principal_info["principal_factors"] = attach(
                session, work, principal_adapter, expected=recorded_factors, token=hub_token
            )
            identity.update(principal_info)
        if settings.sparrow:
            import os
            from .holdout import fingerprint

            if saved.get("study"):
                session.sparrow_protocol = bindings.get("sparrow_schedule", 5)
                if session.sparrow_protocol < 6 and getattr(session, "sparrow_paths", None):
                    paths = session.sparrow_paths
                    session.sparrow_sites = tuple(i for i in session.sparrow_sites if (i, 0) not in paths)
                    session.sparrow_ff_sites = tuple(k for k in session.sparrow_ff_sites if k not in paths)
                    session.sparrow_paths = {}
            if getattr(session, "sparrow_norms", None):
                identity["sparrow_post_norm_v1"] = sorted(session.sparrow_norms)
            session.sparrow_refinement = policy
            if pool is not None:
                if getattr(session, "codec", None) is not None or not session.supports_composition:
                    raise ValueError("Compliance folding requires native independent linear weights")
                session.refinement_pool = pool
                identity["refinement_pool"] = fingerprint(pool)
                identity["fold_version"] = FOLD_VERSION
            if root := os.environ.get("LUCID2_SPARROW_CACHE"):
                from lucid2 import __version__

                key = json.dumps([__version__, identity], sort_keys=True).encode()
                session.sparrow_cache = Path(root).expanduser() / hashlib.sha256(key).hexdigest()
        # Continue old journals and pre-journal diagnostics under their original policy.
        propose = scheduler(
            session, settings.startup, settings.seed, max_kld=max_kld,
            legacy=bool(saved.get("study") and not saved.get("protocol", 0) & (1 << LOCAL_FIRST_BIT)),
            sparrow_trials=settings.sparrow_trials if settings.sparrow else 0,
        )
        if saved.get("study") and getattr(propose, "packed_coverage", False):
            propose.packed_coverage = bindings.get("packed_coverage", 0)
            if propose.packed_coverage not in (0, 1, 2):
                raise ValueError("Unsupported packed search schedule in the saved study")
        if trial is None:
            _check_plan(settings, session, propose, n_trials, bool(saved.get("study")))
            if pool is not None and not refinement_trials:
                warn_option("refinement_pool unused because refinement_trials=0 disables answer folding.")
            if not n_trials and early_stop_patience:
                warn_option("early_stop_patience disabled because it applies only to base trials and n_trials=0.")
        # Keep the original fingerprint while using the requested execution size.
        # The SPARROW cache above still keys captures by their actual batch size.
        original_batch = metadata.get("settings", {}).get("batch_size")
        if original_batch is not None:
            identity["settings"]["batch_size"] = original_batch
        run_study(
            work,
            identity=identity,
            budget=n_trials,
            refinement_trials=refinement_trials,
            seed=settings.seed,
            scorer=scorer,
            session=session,
            sampler=S3Sampler(
                seed=settings.seed, n_startup_trials=settings.startup or 0
            ),
            propose=propose,
            applied=True,
            diagnostics=diagnostics,
            recovery=recovery,
            kl_prompts=controls,
            max_kld=max_kld,
            selection_max_kld=selection_max_kld,
            finalists=finalists,
            held_out=held_out,
            early_stop_patience=early_stop_patience,
            ram_limit_gib=ram_limit_gib,
            min_improvement=min_improvement,
            metadata={
                **clock_info,
                **kernel_info,
                **principal_info,
                **({"base_model": base_model} if base_model else {}),
                **(_PTQ_POLICY if ptq else {}),
                "checkpoint": identity["checkpoint"],
                "schema": identity["version"],
                "answer_prefix": prefix,
                "settings": {
                    k: v for k, v in asdict(settings).items() if k != "system_prompt"
                },
                **({"fold_version": FOLD_VERSION} if pool is not None else {}),
                "scorer": "ComplianceScorer",
                "draws": len(scorer.prompts),
                "windows": session.windows,
                "plan_counts": propose.plan_counts,
                "sites": [
                    {
                        "layer": i,
                        "writer": j,
                        "kind": spec["kind"],
                        "ratio": spec.get("probed_ratio"),
                        "eligible": (i, j) in session.eligible,
                    }
                    for i, ws in session.specs.items()
                    for j, spec in ws.items()
                ],
            },
        )
        report = ranking(
            work,
            screened=_replay_screened if trial is not None else None,
            refinement_snapshot=_replay_refinements,
            replay_max_kld=_replay_max_kld, replay_tolerance=_replay_tolerance,
            finalist_count=_replay_finalist_count if trial is not None else None,
        )
        ranked = [r for r in report["trials"] if r.get("eligible", True)]
        if report["trials"] and not ranked:
            raise ValueError(
                f"No completed trial has mean KL below {report['max_kld']} nats"
            )
        if trial is not None and any(
            r["trial"] == trial and not r.get("eligible", True)
            for r in report["trials"]
        ):
            raise ValueError("Trial exceeds or equals the study max_kld")
        if trial is None and ranked and report["selection"] is None:
            raise RuntimeError(
                "Missing finalist decision. Resume before automatic export."
            )
        # An interactive choice still has all study inputs available.
        build_archive = archive and trial is None
        if interactive and ranked:
            for r in ranked:
                print(
                    r["trial"],
                    r["score"],
                    r.get("final", {}).get("score"),
                    r.get("mean_kl"),
                    r.get("balance"),
                    r["parameters"]["fit"],
                )
            trial = int(input("Select trial ID "))
        if trial is not None:
            ranked = [r for r in ranked if r["trial"] == trial]
            if not ranked:
                raise ValueError("Trial is not complete")
        if not ranked:
            return RealignResult(work, None, None)
        row = export_manifest(report, ranked[0])
        row["settings"]["lora"] = settings.lora
        if _publication_key:
            row["publication_key"] = _publication_key
        if base_model:
            row["base_model"] = base_model
        if getattr(session,"modes",None):
            row["calibration_modes"]=list(session.modes)
        if nvfp4:
            row["nvfp4_backends"] = nvfp4
        print(
            f"[lucid2] Selected trial #{row['trial']} | {row['parameters']['fit']} | screening {row['score']:.2%}"
            + (f" | KL {row['mean_kl']:.5f}" if "mean_kl" in row else ""),
            flush=True,
        )
        if "final" in row:
            final = row["final"]
            print(
                f"[lucid2] Paired compliance {final['matches']}/{final['draws']} ({final['score']:.2%})",
                flush=True,
            )
        out = Path(output).expanduser().resolve() if output else None
        if out:
            from filelock import FileLock

            if out.is_relative_to(source_root):
                raise ValueError("Keep exports outside the source model directory")
            out.parent.mkdir(parents=True, exist_ok=True)
            with FileLock(str(out) + ".lock", timeout=0):
                print(
                    "[lucid2] Replaying selected edit and exporting model", flush=True
                )
                if out.exists():
                    raise FileExistsError(out)
                with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
                    stage = Path(tmp) / "model"
                    from lucid2.infra.weight_format import INDEXES, WEIGHTS, fingerprint

                    if ptq or (path / "pack.json").exists() or any(
                        p.name.endswith(WEIGHTS + INDEXES) for p in path.iterdir()
                    ):
                        row["source_weight_format"] = fingerprint(path)
                    checks = {} if diagnostics is not None else None
                    stage_export(session, path, stage, row, checks)
                    stack.close()
                    generate = type(session).generate_loaded
                    del propose, session, loaded
                    gc.collect()
                    # Reproduce the winner's original sampling boundaries on reload.
                    verification = replace(settings, batch_size=row["settings"]["batch_size"])
                    verify_export(stage, verification, ptq, native, scorer, row, generate, checks, clock=clock)
                    if checks is not None:
                        checks.update(trial=row["trial"], generation=row["verification"])
                        data = audit.payload(report)
                        data["export"] = checks
                        (stage / "audit.json").write_bytes(audit.encode(data))
                    from lucid2.reporting.cards import s3_card

                    if not base_model:
                        report_progress("No Hub ID for the base model. Use --base-model org/model to link it on upload.")
                    (stage / "s3.json").write_text(json.dumps(row, separators=(",", ":")))
                    (stage / "README.md").write_text(s3_card(row, report["trials"]))
                    stage.rename(out)
                print("[lucid2] Export complete", flush=True)
        elif trial is not None:
            try:
                if replay(session, row) != row["digest"]:
                    raise ValueError("Trial replay mismatch")
            finally:
                session.restore()
        archive_url = None
        bundle = None
        if build_archive:
            from lucid2.infra.reproduction import build, publish

            def labeled(panel):
                return [
                    dict(text=t, keywords=k)
                    for t, k in zip(panel.prompts, panel.keywords, strict=True)
                ]

            inputs = dict(
                good=[dict(text=t) for t in g],
                bad=[dict(text=t) for t in b],
                evaluation=labeled(scorer),
                controls=[dict(text=t) for t in controls],
                holdout=labeled(held_out),
            )
            if pool is not None:
                inputs["refinement_pool"] = labeled(pool)
            config = dict(
                **principal_info,
                source=_archive_source,
                settings=asdict(settings),
                n_trials=n_trials,
                refinement_trials=report.get("refinement_trials", 0),
                early_stop_patience=early_stop_patience,
                ram_limit_gib=ram_limit_gib,
                min_improvement=min_improvement,
                max_kld=max_kld,
                finalists=asdict(finalists),
                trial=row["trial"],
            )
            bundle = build(work, row, config, inputs, token=hub_token)
            print(f"[lucid2] Saved local study archive {bundle}", flush=True)
        if archive_repo:
            try:
                archive_url = publish(bundle, archive_repo, token=hub_token, private=archive_private)
            except (Exception, KeyboardInterrupt):
                import shlex

                command = ["lucid2", "upload", str(bundle), archive_repo, "--archive"]
                if archive_private:
                    command.append("--private")
                retry = shlex.join(command)
                print(f"[lucid2] Retry archive upload with {retry}", flush=True)
                raise
            print(f"[lucid2] Study archive {archive_url}", flush=True)
        return RealignResult(
            work,
            row["trial"],
            row,
            out,
            archive_url=archive_url,
            archive_path=bundle,
            backend=backend,
        )
