# SPDX-License-Identifier: Apache-2.0
"""Single-file, resumable public measurements for the opt-in writer study."""

import json
import time
from pathlib import Path
from statistics import fmean, stdev

from .credentials import check_credentials

FILE = "diagnostics/progress.json"


def compare(rows, control="uniform"):
    """Pair by window, strength and sampling seed. Never discard failed KL tests."""
    controls = {}
    groups = {}
    for row in rows:
        p = row["parameters"]
        key = (p["block"], p["dose"], p["draw_seed"])
        if p["arm"] == control:
            controls[key] = row
        groups.setdefault(p["arm"], []).append((key, row))
    summary = {}
    for arm, group in groups.items():
        pairs = [(r, controls[k]) for k, r in group if k in controls]
        if not pairs:
            continue
        valid = [(r, c) for r, c in pairs if r["eligible"] and c["eligible"]]
        # Seeds and doses on the same writer window are repeated measurements.
        # Report spread across windows, without assuming the windows are independent.
        by_window = {}
        for r, c in pairs:
            by_window.setdefault(r["parameters"]["block"], []).append(
                r["score"] - c["score"]
            )
        effects = [fmean(deltas) for deltas in by_window.values()]
        summary[arm] = {
            "windows": len(effects),
            "window_delta_score_sd": stdev(effects) if len(effects) > 1 else None,
            "windows_improved": sum(x > 0 for x in effects),
            "windows_worse": sum(x < 0 for x in effects),
            "same_edit": sum(r["digest"] == c["digest"] for r, c in pairs),
            "stock_edits": sum(not r["digest"] for r, _ in pairs),
            "became_eligible": sum(
                r["eligible"] and not c["eligible"] for r, c in pairs
            ),
            "lost_eligibility": sum(
                c["eligible"] and not r["eligible"] for r, c in pairs
            ),
            "pairs": len(pairs),
            "eligible": sum(r["eligible"] for r, _ in pairs),
            "distinct": len({r["digest"] for r, _ in pairs if r["digest"]}),
            "paired_eligible": len(valid),
            "delta_score": fmean(r["score"] - c["score"] for r, c in pairs),
            "delta_kl": fmean(r["mean_kl"] - c["mean_kl"] for r, c in pairs),
            "eligible_delta_score": fmean(r["score"] - c["score"] for r, c in valid)
            if valid
            else None,
        }
    return summary


def retry(fn, **kwargs):
    from huggingface_hub.errors import HfHubHTTPError

    delay = 1
    while True:
        try:
            return fn(**kwargs)
        except HfHubHTTPError as exc:
            if exc.response is None or exc.response.status_code != 429:
                raise
            wait = exc.response.headers.get("Retry-After")
            time.sleep(int(wait) if wait and wait.isdigit() else delay)
            delay = min(60, delay * 2)


class WriterCheckpoint:
    def __init__(self, repo, token, interval, private):
        from huggingface_hub import HfApi

        if type(interval) is not int or interval < 10:
            raise ValueError("Upload at intervals of at least ten trials")
        self.api = HfApi(token=token)
        self.repo, self.token = repo, token
        self.interval, self.private = interval, private
        self.confirmed = 0
        self.head = None

    def resume(self, study):
        import optuna
        from huggingface_hub.errors import RepositoryNotFoundError

        try:
            info = retry(self.api.model_info, repo_id=self.repo)
        except RepositoryNotFoundError:
            return
        if self.private and not info.private:
            raise ValueError("Existing experiment repository is public")
        self.head = info.sha
        files = {item.rfilename for item in info.siblings}
        if FILE not in files:
            if files - {".gitattributes"}:
                raise ValueError("Use a dedicated writer experiment repository")
            return
        path = retry(
            self.api.hf_hub_download,
            repo_id=self.repo,
            filename=FILE,
            revision=self.head,
        )
        data = json.loads(Path(path).read_bytes())
        if data["study"] != study.user_attrs["identity"]:
            raise ValueError("Remote experiment identity mismatch")
        rows = sorted(data["trials"], key=lambda t: t["trial"])
        local = [t for t in study.trials if t.state.name == "COMPLETE"]
        for trial, row in zip(local, rows):
            if (
                trial.user_attrs["digest"] != row["digest"]
                or trial.user_attrs["response_digest"] != row["response_digest"]
            ):
                raise ValueError("Remote checkpoint and local journal disagree")
        if len(local) < len(rows):
            for key in ("baseline", "stock_by_seed", "baseline_response_digest"):
                study.set_user_attr(key, data[key])
            for key, value in data["audit_runs"].items():
                study.set_user_attr(f"audit_run/{key}", value)
            for row in rows[len(local) :]:
                attrs = {
                    k: v
                    for k, v in row.items()
                    if k not in {"trial", "score", "eligible", "balance", "kl_summary"}
                }
                study.add_trial(
                    optuna.trial.create_trial(
                        values=[row["score"], row["mean_kl"]], user_attrs=attrs
                    )
                )
        self.confirmed = len(rows)

    def __call__(self, study, completed, *, final=False):
        from lucid2.search.audit import payload
        from lucid2.search.study import _ranking

        pending = completed - self.confirmed
        if pending <= 0 or (not final and pending < self.interval):
            return
        report = _ranking(study)
        data = payload(report)
        data.update(
            experiment=self.config, stock_by_seed=study.user_attrs["stock_by_seed"]
        )
        for row, source in zip(data["trials"], report["trials"], strict=True):
            for key in (
                "displacement",
                "hit_indices",
                "kl_by_prompt",
                "response_lengths",
            ):
                if key in source:
                    row[key] = source[key]
        data["comparison"] = compare(data["trials"])
        data["vs_protected"] = compare(data["trials"], "protected")
        data["vs_scalar"] = compare(data["trials"], "scalar")
        content = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
        check_credentials(content, self.token)
        if self.head is None:
            retry(
                self.api.create_repo,
                repo_id=self.repo,
                private=self.private,
                exist_ok=False,
            )
        commit = retry(
            self.api.upload_file,
            repo_id=self.repo,
            path_in_repo=FILE,
            path_or_fileobj=content,
            parent_commit=self.head,
            commit_message=f"record {completed} matched writer trials",
        )
        self.head = commit.oid
        self.confirmed = completed
        print(
            f"[lucid2] Uploaded {completed} writer measurements to {self.repo}",
            flush=True,
        )
