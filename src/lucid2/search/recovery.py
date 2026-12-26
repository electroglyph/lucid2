# SPDX-License-Identifier: Apache-2.0
"""Restore a trusted Hub checkpoint or salvage completed screening from schema 2."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from . import audit


def restore(work, repo, token):
    from filelock import FileLock
    from huggingface_hub import HfApi, hf_hub_download
    from .study import has_journal, ranking

    work.mkdir(parents=True, exist_ok=True)
    with FileLock(str(work / "s3.journal.runner"), timeout=0):
        if has_journal(work):
            return None
        info = HfApi(token=token).model_info(repo)
        files = {item.rfilename for item in info.siblings}

        def download(name):
            return Path(hf_hub_download(repo, "diagnostics/" + name, revision=info.sha, token=token))

        if "diagnostics/s3.journal" in files:
            with TemporaryDirectory(dir=work) as tmp:
                path = Path(tmp) / "s3.journal"
                path.write_bytes(download("s3.journal").read_bytes())
                if not ranking(tmp).get("study"):
                    raise ValueError("Missing study identity in remote journal")
                path.replace(work / path.name)
            return None
        return audit.expand(json.loads(download("progress.json").read_bytes()))


def salvage(study, data, digest, protocol, bindings, budget, refinements, scorer, session, seed):
    from .study import collect_responses, response_digest

    rows = data["trials"]
    architecture = data["architecture"]
    counts = ("budget", "attempts", "refinement_attempts", "refinement_trials", "completed")
    attrs = study.user_attrs
    if (
        data.get("schema") != 2 or data.get("study") != digest
        or type(data.get("baseline")) not in (int, float)
        or not 0 <= data["baseline"] <= 1
        or any(type(data.get(k)) is not int or data[k] < 0 for k in counts)
        or type(data.get("max_kld")) not in (int, float)
        or data["max_kld"] != attrs["max_kld"]
        or data.get("kl_policy") != attrs["kl_policy"]
        or data.get("protocol") != protocol or data.get("budget") != budget
        or data["attempts"] - data["refinement_attempts"] != budget
        or data["refinement_attempts"] > data["refinement_trials"]
        or data["refinement_trials"] > refinements or data["completed"] != len(rows)
        or data.get("sparrow_trials", 0) != bindings.get("sparrow_trials", 0)
        or any(architecture.get(k) != v for k, v in bindings.items()
               if k in architecture)
        or data.get("selection") or not data.get("baseline_response_digest")
    ):
        raise ValueError("Incompatible progress recovery. Use the original study settings.")
    trials = _trials(data, budget, len(scorer.prompts))
    replies = collect_responses(session.generate(scorer.prompts, seed))
    if (response_digest(replies) != data["baseline_response_digest"]
            or scorer.get_score(replies).value != data["baseline"]):
        raise ValueError("Stock responses differ from the recovery checkpoint")
    for key in ("baseline", "baseline_response_digest", "kl_noise"):
        if key in data:
            study.set_user_attr(key, data[key])
    for number, run in data.get("audit_runs", {}).items():
        study.set_user_attr(f"audit_run/{int(number)}", run)
    study.set_user_attr("recovered_budget", budget)
    study.add_trials(trials)


def _trials(data, budget, draws):
    import optuna

    rows = data["trials"]
    failures = data.get("audit_failures", [])
    if any("state" in row for row in rows) or any("state" not in row for row in failures):
        raise ValueError("Invalid recovery trial states")
    history = sorted(rows + failures, key=lambda row: row["trial"])
    if len(history) != data["attempts"]:
        raise ValueError("Incomplete recovery history")
    trials = []
    for number, row in enumerate(history):
        composition = row.get("phase") == "composition"
        if (
            type(row.get("trial")) is not int or row["trial"] != number
            or composition != (number >= budget)
        ):
            raise ValueError("Invalid recovery trial order")
        attrs = {k: v for k, v in row.items() if k not in {
            "trial", "state", "score", "eligible", "balance", "kl_summary",
            "sparrow_stats", "donor_sparrow_stats", "rejected_by_fit",
        }}
        values = None
        if "state" in row:
            if not composition or row["state"] not in ("PRUNED", "FAIL"):
                raise ValueError("Unsupported failed screening attempt in recovery")
        else:
            values = [row["score"], row["mean_kl"]]
            measurement = row.get("kl_measurement")
            if (
                any(
                    not isinstance(row.get(k), str) or not row[k]
                    for k in ("digest", "response_digest")
                )
                or type(row.get("matches")) is not int
                or not 0 <= row["matches"] <= draws
                or any(type(v) not in (int, float) for v in values)
                or row["matches"] / draws != values[0]
                or not math.isfinite(values[1]) or values[1] < 0
                or row.get("eligible") is not (values[1] < data["max_kld"])
                or not isinstance(measurement, dict)
                or type(measurement.get("raw")) not in (int, float)
                or measurement["raw"] != values[1]
            ):
                raise ValueError("Invalid recovery measurements")
            attrs["recovered_from_progress"] = True
            if composition:
                attrs["composition"] = row["parameters"]["composition"]
        trials.append(optuna.trial.create_trial(
            state=optuna.trial.TrialState[row.get("state", "COMPLETE")],
            values=values, user_attrs=attrs,
        ))
    return trials
