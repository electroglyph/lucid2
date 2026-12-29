# SPDX-License-Identifier: Apache-2.0
"""Execution settings shared by S³ export, replay and publication retries."""

import json

TEMPERATURE = 0.7
TOP_P = 0.95
SAMPLING = {"temperature": TEMPERATURE, "top_p": TOP_P, "top_k": 0}
SNAPSHOT_FIELDS = ("refinement_trials", "refinement_attempts", "budget", "attempts")


def snapshot(record):
    return tuple(record.get(k) for k in SNAPSHOT_FIELDS)


def generation_settings(metadata):
    return {
        **{k: metadata[k] for k in ("hub_kernels", "native_decode", "ternary_decode", "ternary_format", "template_clock") if k in metadata},
        **{k: metadata.get("settings", {}).get(k, v) for k, v in SAMPLING.items()
           if k != "top_k" or metadata.get("settings", {}).get(k)},
        "enable_thinking": False,
        "answer_prefix": metadata.get("answer_prefix", ""),
    }


def export_manifest(report, trial):
    """Create the journal-backed part of an S³ export."""
    meta = report["metadata"]
    selection = report["selection"]
    row = {
        **{k: v for k, v in trial.items() if k != "audit"},
        **{k: report[k] for k in ("study", "baseline", "max_kld", *SNAPSHOT_FIELDS)},
        **{k: meta[k] for k in ("checkpoint", "schema", "draws")},
        "generation": generation_settings(meta),
        "settings": dict(meta["settings"]),
        "selection": selection,
    }
    if "batch_size" in trial:
        row["settings"]["batch_size"] = trial["batch_size"]
    if "screening_max_kld" in report:
        row["screening_max_kld"] = report["screening_max_kld"]
    if report.get("projection_bindings", {}).get("shared_screening"):
        row["shared_screening"] = True
    if report.get("sparrow_trials"):
        row["sparrow_trials"] = report["sparrow_trials"]
    if selection and selection["winner"] == row["trial"] and report.get("validation"):
        row["validation"] = report["validation"]
    if report.get("holdout") and report["holdout"]["trial"] == row["trial"]:
        row["holdout"] = report["holdout"]
    return row


# Added during export or publication, outside the measured trial.
_EXPORT_FIELDS = {
    "base_model",
    "publication_key",
    "source_weight_format",
    "compact_edit",
    "lora",
    "lora_unavailable",
    "calibration_modes",
    "nvfp4_backends",
}


def matches_study(manifest, report, trial):
    """Check the entire measured record, including the deployed packing choices."""
    if not isinstance(manifest, dict) or not isinstance(manifest.get("settings"), dict):
        return False
    digest = trial.get("response_digest")
    if not isinstance(digest, str) or not digest:
        return False
    try:
        expected = export_manifest(report, trial)
        actual = {k: v for k, v in manifest.items() if k not in _EXPORT_FIELDS}
        # A manual export made before selection can outlive its screening
        # population. Its KL balance and run counts can change on extension.
        if manifest.get("selection") is None:
            expected["selection"] = None
            for k in ("balance", *SNAPSHOT_FIELDS):
                expected.pop(k, None)
                actual.pop(k, None)
            for k in ("final", "validation", "holdout"):
                expected.pop(k, None)
        # An adapter can be requested on replay without changing the measurement.
        if type(actual["settings"].get("lora")) is not bool:
            return False
        expected["settings"]["lora"] = actual["settings"]["lora"]
        if "verification" in manifest or "source_weight_format" in manifest:
            expected["verification"] = dict(
                rows=expected["draws"],
                seed=expected["settings"]["seed"],
                response_digest=digest,
            )
        # Python equates booleans with 0 and 1, even inside nested writer lists.
        return json.dumps(actual, sort_keys=True, allow_nan=False) == json.dumps(
            expected, sort_keys=True, allow_nan=False
        )
    except (KeyError, TypeError, ValueError):
        return False
