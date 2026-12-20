"""Zero-dependency local web GUI for running Lucid2 without memorizing CLI flags."""

from lucid2.gui.server import (
    Lucid2GuiServer,
    build_hf_job_argv,
    build_run_argv,
    detect_environment,
    format_cli_preview,
    inspect_model_target,
    load_pareto_summary,
    parse_trial_line,
    serve_gui,
)

__all__ = [
    "Lucid2GuiServer",
    "build_hf_job_argv",
    "build_run_argv",
    "detect_environment",
    "format_cli_preview",
    "inspect_model_target",
    "load_pareto_summary",
    "parse_trial_line",
    "serve_gui",
]
