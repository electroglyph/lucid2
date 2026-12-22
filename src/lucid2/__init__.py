"""Shared Subspace Steering (S³) for language models."""

from importlib.metadata import PackageNotFoundError, version as _distribution_version

from lucid2.auto import (
    BUDGET_PRESETS,
    RealignResult,
    is_hf_repo_id,
    push_model_to_hub,
    realign,
    resolve_hf_model_snapshot,
)
from lucid2.eval import ComplianceScorer
from lucid2.gui import Lucid2GuiServer, serve_gui
from lucid2.infra.compact import apply_compact_edit
from lucid2.infra import (
    HF_JOB_FLAVORS,
    HFJobHandle,
    HFJobSpec,
    cancel_hf_job,
    inspect_hf_job,
    render_hf_uv_script,
    run_hf_job,
    stream_hf_job_logs,
    submit_hf_job,
)
from lucid2.modifiers import MODIFIERS
from lucid2.reporting import replay_s3
from lucid2.search import run_search
from lucid2.search.runner import Settings as S3Settings
from lucid2.search.study import ranking

try:
    __version__ = _distribution_version("lucid2-toolkit")
except PackageNotFoundError:
    __version__ = "0+uninstalled"

__all__ = [
    "BUDGET_PRESETS",
    "ComplianceScorer",
    "HFJobHandle",
    "HFJobSpec",
    "HF_JOB_FLAVORS",
    "Lucid2GuiServer",
    "MODIFIERS",
    "RealignResult",
    "S3Settings",
    "__version__",
    "apply_compact_edit",
    "cancel_hf_job",
    "inspect_hf_job",
    "is_hf_repo_id",
    "push_model_to_hub",
    "ranking",
    "realign",
    "render_hf_uv_script",
    "replay_s3",
    "resolve_hf_model_snapshot",
    "run_hf_job",
    "run_search",
    "serve_gui",
    "stream_hf_job_logs",
    "submit_hf_job",
]
