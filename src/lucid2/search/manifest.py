# SPDX-License-Identifier: Apache-2.0
"""Execution settings shared by S³ export, replay and publication retries."""

TEMPERATURE = 0.7
TOP_P = 0.95


def generation_settings(metadata):
    return {
        **{k: metadata[k] for k in ("hub_kernels", "native_decode") if k in metadata},
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "enable_thinking": False,
        "answer_prefix": metadata.get("answer_prefix", ""),
    }


def matches_study(manifest, metadata):
    """Compare effective settings, including resolved batch size and startup."""
    if type(manifest.get("trial")) is not int or type(manifest.get("score")) not in (
        int,
        float,
    ):
        return False
    if ("generation" in manifest or "answer_prefix" in metadata) and (
        manifest.get("generation") != generation_settings(metadata)
    ):
        return False
    recorded = metadata.get("settings", {})
    supplied = manifest.get("settings")
    if not isinstance(recorded, dict) or not isinstance(supplied, dict):
        return False
    # An adapter can be requested on replay without changing the measured edit.
    return {k: v for k, v in supplied.items() if k != "lora"} == {
        k: v for k, v in recorded.items() if k != "lora"
    }
