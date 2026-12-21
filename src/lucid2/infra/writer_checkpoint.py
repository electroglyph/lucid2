# SPDX-License-Identifier: Apache-2.0
"""Incremental, resumable public measurements for the opt-in writer study."""

import gzip
import hashlib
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


def encode(data, token):
    raw = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
    check_credentials(raw, token)
    return raw


def compact(rows, start, seen):
    """Intern exact measurements by field and absolute completed-row offset."""
    packed = []
    for index, source in enumerate(rows, start):
        row = source.copy()
        for field in ("writer_stats", "displacement", "kl_by_prompt", "kl_measurement"):
            if field not in row:
                continue
            value = row[field]
            # Keep one-off window statistics separate from repeatable measurements.
            if field == "displacement":
                value = row[field] = value.copy()
                for key in ("normal_equations", "skipped_windows", "hybrid"):
                    if key in value:
                        row.setdefault("window_data", {})[key] = value.pop(key)
            raw = json.dumps(
                value, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
            key = field, hashlib.sha256(raw).digest()
            earlier = seen.setdefault(key, index)
            if earlier != index:
                row[field] = {"same_as": earlier}
        packed.append(row)
    return packed


def unpack(data, download):
    """Validate the complete manifest before importing any observations."""
    if "chunks" not in data:
        return sorted(data["trials"], key=lambda row: row["trial"])
    rows = []
    for chunk in data["chunks"]:
        raw = download(chunk["file"])
        if hashlib.sha256(raw).hexdigest() != chunk["sha256"]:
            raise ValueError("Writer checkpoint checksum mismatch")
        part = json.loads(gzip.decompress(raw))
        if (
            part["study"] != data["study"]
            or part["start"] != len(rows)
            or len(part["trials"]) != chunk["count"]
        ):
            raise ValueError("Writer checkpoint chunk mismatch")
        for row in part["trials"]:
            for field, value in row.items():
                if isinstance(value, dict) and set(value) == {"same_as"}:
                    index = value["same_as"]
                    if type(index) is not int or not 0 <= index < len(rows):
                        raise ValueError("Invalid measurement reference")
                    row[field] = rows[index][field]
            rows.append(row)
    for row in rows:
        if "window_data" in row:
            row["displacement"] = dict(row["displacement"], **row.pop("window_data"))
    if len(rows) != data["completed"]:
        raise ValueError("Incomplete writer checkpoint")
    return rows


def summarize(rows, stock):
    out = {}
    for arm in sorted({r["parameters"]["arm"] for r in rows}):
        group = [r for r in rows if r["parameters"]["arm"] == arm]
        valid = [r for r in group if r["eligible"]]
        best = max(valid, key=lambda r: (r["score"], -r["mean_kl"]), default=None)
        out[arm] = {
            "trials": len(group),
            "eligible": len(valid),
            "mean_kl": fmean(r["mean_kl"] for r in group),
            "delta_stock": fmean(
                r["score"] - stock[str(r["parameters"]["draw_seed"])] for r in group
            ),
            "best": None
            if best is None
            else {k: best[k] for k in ("trial", "score", "mean_kl")},
        }
    return out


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
        self.chunks = []
        self.seen = {}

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

        def download(name):
            return Path(
                retry(
                    self.api.hf_hub_download,
                    repo_id=self.repo,
                    filename=name,
                    revision=self.head,
                )
            ).read_bytes()

        rows = unpack(data, download)
        self.chunks = data.get("chunks", [])
        if self.chunks:
            compact(rows, 0, self.seen)
        local = [t for t in study.trials if t.state.name == "COMPLETE"]
        for trial, row in zip(local, rows):
            if (
                trial.user_attrs["digest"] != row["digest"]
                or trial.user_attrs["response_digest"] != row["response_digest"]
            ):
                raise ValueError("Remote checkpoint and local journal disagree")
        if "stock_details" in data and not study.user_attrs.get("stock_details"):
            study.set_user_attr("stock_details", data["stock_details"])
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
                "hits_by_prompt",
                "kl_by_prompt",
                "response_lengths",
            ):
                if key in source:
                    row[key] = source[key]
        data["comparison"] = compare(data["trials"])
        data["vs_protected"] = compare(data["trials"], "protected")
        data["vs_scalar"] = compare(data["trials"], "scalar")
        from huggingface_hub import CommitOperationAdd

        rows = sorted(data.pop("trials"), key=lambda r: r["trial"])
        data["by_method"] = summarize(rows, data["stock_by_seed"])
        data["stock_details"] = study.user_attrs.get("stock_details", {})
        data["budget"] = study.user_attrs.get("budget")
        data["layout"] = "writer-chunks-v1"
        data["reader"] = (
            "lucid2.infra.writer_checkpoint.unpack(progress, download_bytes). same_as indexes completed rows from zero."
        )
        data["calibration_split"] = (
            "Alternating rows in each group, even indices fit coefficients, odd indices check displacement. Trajectories start at the answer boundary."
        )
        start = sum(chunk["count"] for chunk in self.chunks)
        # On first extension of a legacy progress.json include the legacy prefix.
        seen = self.seen.copy()
        part = compact(rows[start:], start, seen)
        for row in part:
            row.pop("balance", None)  # changes as the study's KL distribution changes
        raw = encode(
            {"study": data["study"], "start": start, "trials": part}, self.token
        )
        compressed = gzip.compress(raw, compresslevel=9, mtime=0)
        name = f"diagnostics/trials/{start:06d}-{completed:06d}.json.gz"
        data["chunks"] = [
            *self.chunks,
            {
                "file": name,
                "count": len(part),
                "bytes": len(compressed),
                "sha256": hashlib.sha256(compressed).hexdigest(),
            },
        ]
        content = encode(data, self.token)
        if self.head is None:
            retry(
                self.api.create_repo,
                repo_id=self.repo,
                private=self.private,
                exist_ok=False,
            )

        def upload():
            # The Hub client mutates operations during upload. Rebuild on retry.
            return self.api.create_commit(
                repo_id=self.repo,
                operations=[
                    CommitOperationAdd(path_in_repo=path, path_or_fileobj=blob)
                    for path, blob in ((name, compressed), (FILE, content))
                ],
                parent_commit=self.head,
                commit_message=f"record {completed} matched writer trials",
            )

        commit = retry(upload)
        self.seen = seen
        self.chunks = data["chunks"]
        self.head = commit.oid
        self.confirmed = completed
        print(
            f"[lucid2] Uploaded {completed} writer measurements to {self.repo}",
            flush=True,
        )
