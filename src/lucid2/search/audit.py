# SPDX-License-Identifier: Apache-2.0
"""Optional, aggregate-only measurements for comparing real search runs."""

import hashlib
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from importlib.metadata import PackageNotFoundError, version
from time import monotonic

from lucid2.modifiers.shared_subspace_steering import USER_RECIPIENT
from lucid2.progress import memory


def observe(fn, *args):
    """Instrumentation must never replace an edit, restore or generation error."""
    try:
        return fn(*args)
    except Exception:
        return {"unavailable": True}


def allocator_bytes():
    """glibc accounting remains available when procfs hides page details."""
    import ctypes

    class Mallinfo(ctypes.Structure):
        _fields_ = [
            (name, ctypes.c_size_t)
            for name in (
                "arena",
                "ordblks",
                "smblks",
                "hblks",
                "hblkhd",
                "usmblks",
                "fsmblks",
                "uordblks",
                "fordblks",
                "keepcost",
            )
        ]

    read = ctypes.CDLL(None).mallinfo2
    read.restype = Mallinfo
    info = read()
    return dict(
        heap_used_bytes=info.uordblks,
        heap_free_bytes=info.fordblks,
        heap_mapped_bytes=info.hblkhd,
    )


def resources():
    result = memory()
    if sys.platform == "linux":
        result["allocator"] = observe(allocator_bytes)
        try:
            with open("/proc/self/smaps_rollup") as rollup:
                for line in rollup:
                    key, _, value = line.partition(":")
                    if key in {"Pss", "Pss_Anon", "Pss_File", "Pss_Shmem", "Private_Dirty", "Locked"}:
                        result[key.lower() + "_bytes"] = int(value.split()[0]) * 1024
        except (OSError, ValueError, IndexError):
            pass
    gpu = getattr(sys.modules.get("torch"), "cuda", None)
    if gpu is not None and gpu.is_initialized():
        host_stats = getattr(getattr(gpu, "memory", None), "host_memory_stats", None)
        if callable(host_stats):
            stats = observe(host_stats)
            result["pinned_host"] = {
                key: value for key, value in stats.items() if key.endswith(".current")
            }
        result["devices"] = []
        for index in range(gpu.device_count()):
            stats = gpu.memory_stats(index)
            result["devices"].append(
                {
                    name: stats[name]
                    for name in (
                        "allocated_bytes.all.current",
                        "reserved_bytes.all.current",
                        "allocated_bytes.all.peak",
                        "inactive_split_bytes.all.current",
                        "num_alloc_retries",
                        "num_ooms",
                    )
                    if name in stats
                }
            )
    return result


def panel_digest(scorer):
    # Separate the ordered scoring panel from study settings for A/B runs.
    data = json.dumps([scorer.prompts, scorer.keywords], separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def environment(session, seed, identity, scorer):
    local = getattr(session, "local", None)
    settings = getattr(local, "settings", None)
    packages = {}
    for name in (
        "lucid2-toolkit",
        "torch",
        "transformers",
        "triton",
        "optuna",
        "tokenizers",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    result = dict(
        packages=packages,
        seed=seed,
        draws=len(scorer.prompts),
        unique_prompts=len(set(scorer.prompts)),
        panel_digest=panel_digest(scorer),
        batch_size=getattr(settings, "batch_size", None),
        max_tokens=getattr(settings, "max_tokens", None),
        sampling={name: getattr(settings, name) for name in ("temperature", "top_p", "top_k")
                  if hasattr(settings, name)},
        decode=identity.get("decode"),
        hub_kernels=identity.get("hub_kernels"),
        packed_experts=identity.get("packed_experts"),
        writer_storage=identity.get("writer_storage"),
        writer_visits=identity.get("writer_visits"),
        convolution_sites=identity.get("convolution_projection"),
        nvfp4_backends=identity.get("nvfp4_backends"),
        reasoning_effort=identity.get("reasoning_effort"),
        tokenizer_padding=getattr(
            getattr(local, "tokenizer", None), "padding_side", None
        ),
        calibration=observe(calibration, session),
        closed_thinking=bool(
            identity.get("answer_prefix") or getattr(local, "template_closed_thinking", False)
        ),
        memory=resources(),
    )
    if "ternary_decode" in identity:
        result["ternary_decode"] = identity["ternary_decode"]
    if identity.get("answer_prefix") == USER_RECIPIENT:
        result["user_recipient"] = True
    torch = sys.modules.get("torch")
    if torch is not None:
        result.update(
            deterministic=torch.are_deterministic_algorithms_enabled(),
            matmul_precision=torch.get_float32_matmul_precision(),
            cuda=torch.version.cuda,
            hip=torch.version.hip,
        )
    return result


def tensors(value):
    """Walk only known tensor containers, never model objects or cache keys."""
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from tensors(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from tensors(item)
    elif is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            yield from tensors(getattr(value, field.name))


def calibration(session):
    # Once per load. A content digest lets a resumed run detect changes even
    # when the shapes and PyTorch mutation counters agree.
    digest = hashlib.sha256()
    count = 0
    for name in ("x", "g", "b", "d"):
        for tensor in tensors(vars(session).get(name)):
            digest.update(_digest(tensor).encode())
            count += 1
    return {"sha256": digest.hexdigest(), "tensors": count} if count else None


def caches(session):
    local = getattr(session, "local", None)
    result = {}
    for obj, names in (
        (
            session,
            (
                "_fit_cache",
                "ridge_cache",
                "joint_cache",
                "memory_cache",
                "readout_cache",
                "gradients",
                "guards",
                "visits",
                "injection",
                "trace",
                "mode_traces",
                "modes",
                "x",
                "g",
                "b",
                "d",
            ),
        ),
        (local, ("cache", "tokens", "past_key_values")),
        (getattr(local, "model", None), ("_cache", "_rotated_cache", "past_key_values")),
    ):
        for name in names:
            value = getattr(obj, "__dict__", {}).get(name)
            if value is None or (name == "_fit_cache" and not value):
                continue
            if name == "readout_cache":
                value = [projection.axes for _, projection in value.values()]
            counts = dict(
                entries=len(value) if isinstance(value, (Mapping, list, tuple)) else 1,
                tensors=0,
                cpu_bytes=0,
                gpu_bytes=0,
                versions=0,
            )
            if name in ("_cache", "past_key_values") and hasattr(value, "layers"):
                layers = value.layers
                counts["entries"] = len(layers)
                value = [
                    getattr(layer, attr, None)
                    for layer in layers
                    for attr in ("keys", "values", "conv_states", "recurrent_states")
                ]
            for tensor in tensors(value):
                counts["tensors"] += 1
                counts["gpu_bytes" if tensor.is_cuda else "cpu_bytes"] += tensor.nbytes
                if not tensor.is_inference():
                    counts["versions"] += tensor._version
            prefix = "model." if obj is getattr(local, "model", None) else ""
            result[prefix + name] = counts
    return result


def lengths(local):
    values = getattr(local, "lengths", None)
    if not values:
        return {}
    cap = getattr(getattr(local, "settings", None), "max_tokens", None)
    checks = [
        status
        for _, fn in getattr(local, "decode_backends", ())
        for status in getattr(fn, "_convolution_checks", {}).values()
    ]
    return dict(
        convolution_probes_passed=checks.count(True),
        convolution_probes_failed=checks.count(False),
        rows=len(values),
        tokens=sum(values),
        empty=values.count(0),
        at_limit=values.count(cap),
        longest=max(values),
    )


def _live(key):
    value = getattr(key, "packed", key)
    if value is None and hasattr(key, "source") and hasattr(key, "tensor"):
        import torch

        return torch.from_numpy(key.source.blocks(key.tensor).copy())
    return value


def _compare(items):
    import torch

    mismatches = 0
    for key, stock in items:
        if stock is None:
            mismatches += int(getattr(key, "packed", key) is not None)
            continue
        live = _live(key).detach()
        if (
            live.shape != stock.shape
            or live.dtype != stock.dtype
            or not torch.equal(
                live.contiguous().view(torch.uint8).to(stock.device),
                stock.contiguous().view(torch.uint8),
            )
        ):
            mismatches += 1
    return dict(checked=len(items), mismatches=mismatches)


class TrialAudit:
    def __init__(self, session, start):
        self.time = monotonic()
        self.data = dict(
            run_start=start,
            interrupted=False,
            before=observe(resources),
            caches_before=observe(caches, session),
        )

    def mark(self, phase):
        self.data[phase] = observe(resources)
        self.data[phase + "_seconds"] = round(monotonic() - self.time, 4)

    def restore(self, session, trial):
        snapshots = []
        self.data["restore_completed"] = False
        try:
            try:
                original = getattr(session, "original", None)
                if isinstance(original, Mapping):
                    snapshots = list(original.items())
                self.mark("before_restore")
            finally:
                session.restore()
            self.data["restore_completed"] = True
            if snapshots:
                self.data["stock"] = observe(_compare, snapshots)
        finally:
            snapshots.clear()
            self.data["caches_after"] = observe(caches, session)
            if isinstance(getattr(session, "original", None), Mapping):
                self.data["remaining_snapshots"] = len(session.original)
            self.mark("after_restore")
            try:
                trial.set_user_attr("audit", self.data)
            except Exception:
                print("[lucid2] Could not record trial diagnostics", flush=True)


def _tensors(local):
    model = local.model
    if (
        hasattr(local, "writers")
        and hasattr(model, "source")
        and hasattr(local, "tokens")
    ):
        for i, writer in local.writers.items():
            yield f"packed.{i}", writer.matrix
        for (i, j), writer in getattr(local, "branches", {}).items():
            if j:
                yield f"packed.{i}.{j}", writer.matrix
    else:
        yield from model.named_parameters()
        yield from model.named_buffers()


def _digest(tensor):
    import torch

    value = tensor.detach()
    digest = hashlib.sha256(str((tuple(value.shape), value.dtype)).encode())
    if not value.numel():
        return digest.hexdigest()
    if not value.ndim:
        value = value.unsqueeze(0)
    # Bound temporary host copies for large projections.
    width = max(1, (8 << 20) // max(1, value[0].nbytes))
    for part in value.split(width):
        digest.update(part.contiguous().view(torch.uint8).cpu().numpy())
    return digest.hexdigest()


def edited_weights(session):
    keys = {id(k) for k in session.original}
    hashes = {
        name: _digest(_live(key))
        for name, key in _tensors(session.local)
        if id(key) in keys
    }
    return dict(expected=len(keys), hashes=hashes)


def compare_reload(local, replay):
    expected = replay.get("hashes", {})
    actual = {
        name: _digest(_live(key)) for name, key in _tensors(local) if name in expected
    }
    complete = bool(expected) and len(actual) == len(expected) == replay["expected"]
    return dict(
        checked=len(actual),
        complete=complete,
        hashes=actual,
        match=actual == expected if complete else None,
    )


def _coverage(rows, limit):
    """Summarize screening without using ranking order or paired scores."""
    groups = defaultdict(list)
    for row in rows:
        fit = row.get("parameters", {}).get("fit")
        if fit:
            groups[fit].append(row)
    result = {}
    for fit, group in groups.items():
        eligible = [
            t
            for t in group
            if t.get(
                "eligible", limit is None or t.get("mean_kl", float("inf")) < limit
            )
        ]
        best = min(
            eligible,
            key=lambda t: (-t["score"], t.get("mean_kl", 0), t["trial"]),
            default=None,
        )
        writer_sets = set()
        for trial in group:
            p = trial["parameters"]
            donor = p.get("composition", {}).get("donor", {})
            sites = frozenset(
                tuple(site)
                for window in (p, p.get("companion") or {}, donor, donor.get("companion") or {})
                for site in window.get("writers", ())
            )
            if sites:
                writer_sets.add(sites)
        result[fit] = {
            "writer_sets": len(writer_sets),
            "completed": len(group),
            "eligible": len(eligible),
            "distinct": len({t["digest"] for t in group if t.get("digest")}),
            "best_trial": best["trial"] if best else None,
        }
    return result


def _selection(selection):
    # Finalist records also contain per-prompt results. Copy only aggregate fields.
    result = {
        k: selection[k]
        for k in ("protocol", "winner", "screened", "batch_size")
        if k in selection
    }
    result["finalists"] = [
        {
            k: row[k]
            for k in ("trial", "matches", "draws", "score", "mean_kl")
            if k in row
        }
        for row in selection.get("finalists", ())
    ]
    result["passes"] = [r["passes"] for r in selection.get("rounds", ())]
    if selection.get("protocol") == "paired_v3":
        result["tolerance"] = selection["config"]["tolerance"]
        fields = ("trial", "matches", "draws", "mean_kl", "leader", "gap", "two_se", "frontier", "reason")
        result["rounds"] = [
            dict(passes=r["passes"], results=[{k: row[k] for k in fields} for row in r["results"]])
            for r in selection["rounds"]
        ]
    return result


def payload(report):
    from lucid2.reporting.techniques import technique_counts

    fields = (
        "trial",
        "lucid2_version",
        "score",
        "matches",
        "mean_kl",
        "kl_measurement",
        "eligible",
        "balance",
        "parameters",
        "phase",
        "phase_reason",
        "window_source",
        "variant_parent",
        "sparrow_parent",
        "sparrow_pilot",
        "regression_pilot",
        "direction_probe",
        "endpoint_parent",
        "protection_parent",
        "rejected_endpoint_parent",
        "rejected_protection_parent",
        "cursor",
        "writer_stats",
        "encoded_projections",
        "composition_probes",
        "fold_version",
        "refinement_timing",
        "readout_probes",
        "memory_upper",
        "strength_probes",
        "gate_probes",
        "regression_parent",
        "packed_action",
        "rejected_packed_action",
        "packed_parents",
        "digest",
        "strength_parent",
        "rejected_strength_parent",
        "duplicates",
        "proposal_attempts",
        "response_digest",
        "audit",
    )
    data = {
        k: report[k]
        for k in ("study", "baseline", "max_kld", "convergence", "early_stop")
    }
    data.update(
        schema=2,
        coverage=_coverage(report["trials"], report["max_kld"]),
        techniques=technique_counts(report["trials"]),
        completed=len(report["trials"]),
        trials=[{k: t[k] for k in fields if k in t} for t in report["trials"]],
    )
    for key in (
        "screening_max_kld",
        "audit_runs",
        "composition_pilot",
        "audit_failures",
        "kl_noise",
        "kl_policy",
        "baseline_response_digest",
    ):
        if report.get(key):
            data[key] = report[key]
    for key in ("protocol", "budget", "sparrow_trials", "attempts", "refinement_trials", "refinement_attempts"):
        if report.get(key) is not None:
            data[key] = report[key]
    if report.get("selection"):
        data["selection"] = _selection(report["selection"])
    if drift := (report.get("validation") or {}).get("drift"):
        data["continuation_kl"] = {
            trial: {key: stats[key] for key in ("tokens", "first_mean", "first_max", "control_mean",
                                                "later_control_mean", "mean") if key in stats}
            for trial, stats in drift["trials"].items()
        }
    if checks := (report.get("validation") or {}).get("reasoning_modes"):
        data["reasoning_modes"] = checks
    meta = report.get("metadata", {})
    data["architecture"] = {
        k: meta[k] for k in ("checkpoint", "plan_counts", "sites", "draws", "fold_version", "template_clock") if k in meta
    }
    bindings = report.get("projection_bindings", {})
    for key in (
        "sparrow_plan",
        "sparrow_schedule",
        "shared_screening",
        "regression_modes",
        "sparrow_refinement",
        "local_first",
        "packed_coverage",
        "packed_limits",
        "continuation_protection",
        "principal_plan",
        "principal",
        "readout",
        "oblique",
        "projections",
        "modes",
    ):
        if bindings.get(key):
            data["architecture"][key] = bindings[key]
    for source, trial in zip(report["trials"], data["trials"], strict=True):
        for key in ("sparrow_stats", "donor_sparrow_stats"):
            if stats := source.get(key):
                trial[key] = {k: stats[k] for k in ("positions", "active", "residual_ratio")}
                for field in ("feedback_clipped", "normalized_residual_ratio"):
                    if field in stats:
                        trial[key][field] = stats[field]
                for field in (
                    "normalized_writers", "linear_attention_writers", "gain_writers",
                    "generated_positions", "temporal_writers", "stream_layers", "gated_writers", "router_layers",
                    "encoded_feedback", "post_norm_writers",
                ):
                    if stats.get(field):
                        trial[key][field] = stats[field]
        if source.get("rejected"):
            trial["rejected_by_fit"] = dict(
                Counter(p["fit"] for p in source["rejected"] if "fit" in p)
            )
        values = source.get("kl_by_prompt")
        if values:
            trial["kl_summary"] = {
                "controls": len(values),
                "min": min(values),
                "max": max(values),
            }
    return data


# Only resource and cache snapshots use shared metric names. Preserve trial
# parameters, scores, writer statistics and restoration results as plain JSON.
_SNAPSHOTS = (
    "before",
    "edited",
    "generated",
    "before_restore",
    "after_restore",
    "caches_before",
    "caches_after",
)


def _snapshots(data, transform):
    def convert(row):
        audit = row.get("audit")
        if not audit:
            return row
        metrics = dict(audit)
        for key in _SNAPSHOTS:
            if key in audit:
                metrics[key] = transform(audit[key])
        return dict(row, audit=metrics)

    return {
        key: [convert(row) for row in rows]
        if key in ("trials", "audit_failures")
        else rows
        for key, rows in data.items()
    }


def encode(data):
    """Serialize a public audit, sharing repeated telemetry keys across trials."""
    layouts = {}

    def pack(value):
        if isinstance(value, list):
            return [pack(v) for v in value]
        if not isinstance(value, dict):
            return value
        if len(value) >= 2 and all(isinstance(v, (int, float)) for v in value.values()):
            index = layouts.setdefault(tuple(value), len(layouts))
            return {"$": [index, *value.values()]}
        return {k: pack(v) for k, v in value.items()}

    public = _snapshots(data, pack)
    if layouts:
        public["metric_keys"] = list(layouts)
    return json.dumps(public, allow_nan=False, separators=(",", ":")).encode()


def expand(data):
    """Restore named metrics from a parsed progress or audit JSON document."""
    layouts = data.get("metric_keys")
    if not layouts:
        return data

    def unpack(value):
        if isinstance(value, list):
            return [unpack(v) for v in value]
        if not isinstance(value, dict):
            return value
        if value.keys() == {"$"}:
            index, *values = value["$"]
            return dict(zip(layouts[index], values, strict=True))
        return {k: unpack(v) for k, v in value.items()}

    expanded = _snapshots(data, unpack)
    del expanded["metric_keys"]
    return expanded
