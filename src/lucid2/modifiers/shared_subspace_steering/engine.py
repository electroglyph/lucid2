# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
"""Shared calibration, structural writer discovery and reversible S³ edits."""

import hashlib
from copy import deepcopy
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from functools import cached_property
from itertools import chain
from math import gcd
from typing import NamedTuple

import torch

from . import DEFAULT_UPDATE_LIMIT, MAX_UPDATE_LIMIT, MIN_UPDATE_LIMIT, scan, targets
from .geometry import (
    balanced_amounts,
    fit_coefficients,
    residual_contrasts,
    secondary_gains,
    shared_targets,
    window_amounts,
    writer_geometry,
)
from .layout import WRITER_PATHS
from .projection import IneligibleFit, tensor_layout, tensor_stamp
from .properties import attention_streams, feed_forward, stream_count, writer_input
from .ridge import apply_prepared_ridge, build_leak_span, prepare_s_ridge
from .streams import (
    stream_allocation,
    stream_coefficients,
    stream_plan,
    stream_retention,
    window_injection,
)


def shortlist(windows, anchor):
    """Keep each width's winner and prioritize the strongest source's endpoint."""
    groups = {}
    for pair in windows:
        groups.setdefault(len(pair[1]).bit_length(), []).append(pair)
    first, second = [], []
    for group in groups.values():
        first.append(group[0])
        if len(group) > 1:
            endpoint = next((p for p in group if p[0] == anchor == p[1][-1]), None)
            second.append(endpoint if endpoint and endpoint != group[0] else group[1])
    selected = first + second
    return selected + [p for p in windows if p not in selected]


class Prompt(NamedTuple):
    system: str
    user: str


def _shared_tensors(roots):
    """Find overlapping byte spans per device, conservatively including stride gaps."""
    spans = defaultdict(list)
    for root in roots:
        if not isinstance(root, torch.nn.Module):
            continue
        for named in (root.named_parameters, root.named_buffers):
            for _, t in named(remove_duplicate=False):
                if t.is_meta or t.layout != torch.strided or not t.numel():
                    continue
                start = t.data_ptr()
                last = sum((n - 1) * stride for n, stride in zip(t.shape, t.stride()))
                spans[t.device].append((start, start + (last + 1) * t.element_size(), id(t)))

    shared = set()
    for ranges in spans.values():
        end, owner = 0, None
        for start, stop, key in sorted(ranges):
            if start < end:
                shared.update((owner, key))
            if stop > end:
                end, owner = stop, key
    return shared


def _overlapping_writer(weight):
    """Two matrix entries alias if their stride offsets can cancel in bounds."""
    if weight.is_contiguous() or weight.numel() < 2:
        return False
    if any(n > 1 and stride == 0 for n, stride in zip(weight.shape, weight.stride())):
        return True
    if weight.ndim != 2:
        return False
    row, col = weight.stride()
    unit = gcd(row, col)
    return col // unit < weight.size(0) and row // unit < weight.size(1)


def _writer_storage(writer, shared):
    """Only touch the persistent storage visible to alias checks and replay."""
    if not isinstance(writer, torch.nn.Linear):
        return None
    packed = hasattr(writer, "s3_storage") or hasattr(writer, "s3_deploy")
    name = "s3_storage" if packed else "weight"
    w = writer._parameters.get(name, writer._buffers.get(name))
    if (
        w is None
        or w is not getattr(writer, name, None)
        or w.is_meta
        or w.layout != torch.strided
        or not w.numel()
        or id(w) in shared
        or _overlapping_writer(w)
    ):
        return None
    if packed:
        if not all(
            callable(getattr(writer, k, None)) for k in ("s3_deploy", "s3_project")
        ):
            return None
    elif not w.is_floating_point() or w.shape != (
        writer.out_features,
        writer.in_features,
    ):
        return None
    return w


def inventory(layers, *, shared=None):
    if shared is None:
        layers = list(layers)
        shared = _shared_tensors(layers)
    result = {}
    seen = set()
    for i, layer in enumerate(layers):
        outputs = [getattr(getattr(layer, a, None), b, None) for a, b in WRITER_PATHS]
        found = [
            getattr(m, "linear", m)
            if isinstance(getattr(m, "gate_proj", None), torch.nn.Linear)
            else m
            for m in outputs
            if m is not None
        ]
        if not found:
            continue
        if len(found) != 1 or not isinstance(found[0], torch.nn.Linear):
            raise ValueError(f"Ambiguous or packed writer at layer {i}")
        ff = feed_forward(layer, found[0])
        result[i] = found + ([ff.output] if ff else [])
        if ff and ff.routed is not None:
            result[i].append(ff.routed)
        for m in result[i]:
            w = _writer_storage(m, shared)
            if w is None or id(w) in seen:
                raise ValueError(
                    f"Nonresident, unmapped, packed or shared writer at layer {i}"
                )
            seen.add(id(w))
    if not result:
        raise ValueError("No supported output writers")
    return result


@torch.no_grad()
def capture(
    local, writers, rows, *, guards=None, visits=None, trace=None, trace_split=None, routers=None
):
    planes, inputs, outputs = defaultdict(list), defaultdict(list), defaultdict(list)

    connections = attention_streams(local, writers)
    injection = defaultdict(list)
    lengths = {}
    counts = {}
    repeated = defaultdict(list)

    def inject(i, slot):
        def record(m, args, out):
            if not isinstance(out, (tuple, list)) or len(out) not in (
                (2, 3) if slot == 0 else (3,)
            ):
                raise ValueError("Unsupported hyper-connection output")
            w = out[slot]
            if (
                not torch.is_tensor(w)
                or not w.is_floating_point()
                or w.ndim not in (2, 3)
                or (w.ndim == 3 and len(w) != len(batch))
            ):
                raise ValueError("Invalid stream weights")
            w = w.reshape(len(batch), -1, w.shape[-1])
            lengths[i] = w.shape[1]
            injection[i].append(w[:, -1].detach().float().cpu().clone())

        return record

    def save(bucket, key, x):
        if isinstance(x, tuple):
            x = x[0]
        if x.ndim == 2:
            x = x.reshape(len(batch), -1, x.shape[-1])
        if bucket is planes and connections:
            if (
                x.ndim not in (3, 4)
                or lengths.get(key) != x.shape[1]
                or len(x) != len(batch)
            ):
                raise ValueError("Misaligned stream weights")
            x = x.reshape(len(batch), x.shape[1], -1, writers[key][0].out_features)
        elif x.ndim != 3 or len(x) != len(batch):
            raise ValueError("Unsupported residual stream")
        current[id(bucket), key].append(x[:, -1].detach().cpu().clone())

        if trace is not None and bucket is planes:
            execution.append(key)

    def hook(key):
        def record(m, args, kwargs, out):
            x = writer_input(args, kwargs)
            if guards is not None and connections and key[1] == 0 and valid_guard:
                values = x.reshape(len(batch), -1, x.shape[-1])
                if values.shape[1] != mask.shape[1]:
                    raise ValueError("Misaligned stream guard positions")
                guards[key].append(values[:, -8].detach().cpu().clone())
            save(inputs, key, x)
            save(outputs, key, out)

        return record

    with ExitStack() as stack:
        for i, layer in enumerate(local.get_layers()):
            if connections:
                if i not in connections:
                    continue
                module, slot = connections[i]
                stack.enter_context(module.register_forward_hook(inject(i, slot)))
            stack.enter_context(
                layer.register_forward_hook(lambda m, a, o, i=i: save(planes, i, o))
            )
            for j, m in enumerate(writers.get(i, ())):
                stack.enter_context(m.register_forward_hook(hook((i, j)), with_kwargs=True))
        for start in range(0, len(rows), local.batch_size):
            batch = rows[start : start + local.batch_size]
            valid_guard = False
            if (
                connections
                and guards is not None
                and callable(getattr(local, "batch", None))
            ):
                mask = local.batch(batch).get("attention_mask")
                valid_guard = (
                    mask is not None and mask.shape[1] >= 8 and bool(mask[:, -8].all())
                )
            current = defaultdict(list)
            execution = []
            if routers is not None and not start:
                from .routing import observe
                with observe(local.get_layers(), writers, routers):
                    local.get_logits(batch)
            else:
                local.get_logits(batch)
            if trace is not None:
                if start and execution != [k for k, *_ in trace]:
                    raise ValueError("Inconsistent decoder visit order")
                seen = defaultdict(int)
                n = max(0, min(len(batch), trace_split - start))
                for pos, k in enumerate(execution):
                    value = current[id(planes), k][seen[k]].float()
                    seen[k] += 1
                    if not start:
                        trace.append(
                            (k, torch.zeros_like(value[0]), torch.zeros_like(value[0]))
                        )
                    trace[pos][1].add_(value[:n].sum(0) / trace_split)
                    trace[pos][2].add_(value[n:].sum(0) / (len(rows) - trace_split))
            # Keep one final residual per row. A shared writer must fit every
            # invocation, in prompt-major order, without editing it twice.
            for bucket in planes, inputs, outputs:
                for (group, key), values in current.items():
                    if group != id(bucket):
                        continue
                    layer = key if bucket is planes else key[0]
                    if counts.setdefault(layer, len(values)) != len(values) or (
                        connections and len(values) > 1
                    ):
                        raise ValueError("Inconsistent writer execution")
                    bucket[key].append(values[-1])
                    if bucket is inputs and len(values) > 1 and visits is not None:
                        repeated[key].append(torch.stack(values, 1))
    if visits is not None:
        visits.update({k: torch.cat(v) for k, v in repeated.items()})

    def join(group):
        data = {k: torch.cat(v) for k, v in group.items()}
        if any(len(t) != len(rows) for t in data.values()):
            raise ValueError("Inconsistent writer execution")
        return data

    planes = join(planes)
    injection = join(injection)
    if connections:
        count = next(iter(planes.values())).shape[1]
        declared = stream_count(local.model.config)
        if count < 2 or declared not in (1, count):
            raise ValueError("Invalid stream count")
        for i in writers:
            if (
                i not in injection
                or injection[i].shape != planes[i].shape[:2]
                or planes[i].shape[1] != count
                or not injection[i].isfinite().all()
            ):
                raise ValueError("Invalid stream injection")
    elif any(planes[i].shape[-1] != ws[0].out_features for i, ws in writers.items()):
        raise ValueError("Unsupported residual width")
    if any((i, 0) not in inputs for i in writers):
        raise ValueError("Inactive output projection")
    return planes, join(inputs), join(outputs), injection


class Session:
    codec = None
    retention = None

    def __init__(self, local, good, bad):
        self.local = local
        self.original = {}
        self.gradients = None
        raw = local.model.requires_grad_(False)
        if getattr(raw, "is_quantized", False):
            raise ValueError("Dense floating-point model required")
        layers = local.get_layers()
        shared = _shared_tensors([raw])
        self.writers = inventory(layers, shared=shared)
        base_counts = {i: len(group) for i, group in self.writers.items()}
        self.codec = getattr(raw, "s3_codec", None)
        if self.codec is not None and any(
            not hasattr(m, "s3_project") for ws in self.writers.values() for m in ws
        ):
            raise ValueError("Incomplete packed writer coverage")
        from .properties import delta_writers

        discover = (getattr(local.settings, "sparrow", False) and self.codec is None
                    and getattr(local, "sparrow_protocol", 8) >= 8)
        self.memory = delta_writers(local) if min(len(good), len(bad)) >= 3 else {}
        if self.codec is not None:
            self.codec.record = True
        for i, module in list(self.memory.items()):
            if not self._memory_supported(module, shared):
                print(
                    f"[lucid2] Skipping memory refinement at layer {i}: shared or unmapped storage"
                )
                del self.memory[i]
        self.memory_cache = None
        self.system = local.settings.system_prompt
        self.good, self.bad = good, bad
        rows = [Prompt(self.system, t) for t in good + bad]
        if getattr(local.settings, "sparrow", False):
            from . import transfer
            self.sparrow_gates = {}
            self.unverified_gates = set()
            if getattr(local, "sparrow_protocol", 7) >= 7:
                self.sparrow_gates = transfer.gated_sites(self, rows, shared)
        self.sparrow_routers = {}
        self.router_effects = set()
        guard_rows = defaultdict(list)
        self.visits = {}
        self.trace = []
        planes, self.x, y, self.injection = capture(
            local,
            self.writers,
            rows,
            guards=guard_rows,
            routers=self.sparrow_routers if discover else None,
            visits=self.visits,
            trace=self.trace
            if getattr(local.settings, "joint_writers", True)
            or getattr(local.settings, "sparrow", False)
            else None,
            trace_split=len(good),
        )
        from .memory import readout_sites

        self.readout_sites = readout_sites(self)
        self.measured_regression = True
        self.sequential = bool(self.injection) and self.codec is None
        self.retention = stream_retention(layers, self.injection)
        self.guards = {
            key: torch.cat(parts)
            for key, parts in guard_rows.items()
            if sum(map(len, parts)) == len(rows)
        }
        if len(self.guards) != len(self.writers):
            self.guards.clear()
        n = len(good)
        self.g = {i: t[:n].float() for i, t in planes.items()}
        self.b = {i: t[n:].float() for i, t in planes.items()}

        def means(group):
            a = torch.stack(
                [group[i].double().mean(0).float() for i in range(len(layers))]
            )
            return torch.cat([a[:1], a])

        consumers = {}
        self.specs = {}
        if not self.injection:
            self.d = targets.refusal_direction(means(self.b), means(self.g))
            self.specs = scan.measure(
                raw,
                layers,
                self.writers,
                local.tokenizer,
                rows[:n],
                self.system,
                self.d,
                {k: t[:n] for k, t in y.items()},
                consumers,
            )
        self.eligible = {
            (i, j)
            for i, ws in self.specs.items()
            for j, s in ws.items()
            if s.get("leaky") and (i, j) in self.x
        }
        self.convolutions = {
            site
            for site in self.eligible
            if self.specs[site[0]][site[1]]["kind"] == "depthwise_conv"
        }
        from .joint import calibrate
        from .principal import sites, stock_sites

        calibrate(self, rows, capture)
        if getattr(local.settings, "sparrow", False):
            from . import sparrow, temporal

            measured = sparrow.measured_sites(self, self.writers).copy()
            # Extra projections discovered by token gating need per-token scaling.
            # Other fits must retain the original inventory and eligibility.
            for site in self.sparrow_gates:
                i, j = site
                if j >= base_counts[i]:
                    self.joint.pop(site, None)
                    self.oblique_sites.pop(site, None)
                    self.eligible.discard(site)
                    self.convolutions.discard(site)
            self.oblique = bool(self.oblique_sites)
            if len(self.joint) < 2:
                self.joint.clear()
            # Only pointer-verified, token-local RMS consumers can be replayed
            # directly on rounded writer outputs.
            self.boundary_norms = {}
            encoded = callable(getattr(self.codec, "project_fit", None))
            if not self.injection and (encoded or (self.codec is None and sparrow._answer_prefix(self))):
                self.boundary_norms = {
                    site: post for site, post in consumers.items()
                    if "rms_scale" in self.specs[site[0]][site[1]]
                    and site not in self.sparrow_gates and site not in self.visits
                    and (encoded or sparrow.plain_linear(self.writers[site[0]][site[1]]))
                }
            self.sparrow_norms = self.boundary_norms if encoded else {}
            self.sparrow_paths = temporal.discover(self, measured, consumers)
            if self.sparrow_paths:
                self.sparrow_protocol = 6
            if (getattr(local, "sparrow_protocol", 7) >= 7
                    and (self.sparrow_gates or self.unverified_gates or (self.injection and len(self.writers) > 1))):
                self.sparrow_protocol = 7
            self.sparrow_sites = sparrow.sites(self, measured)
            self.sparrow_ff_sites = sparrow.feed_forward_sites(self, measured)
            if self.codec is not None and self.sparrow_paths:
                self.sparrow_protocol = 10
                self.sparrow_recurrent = set()
            if discover:
                from .properties import recurrent_output

                self.sparrow_recurrent = {
                    i for i in self.sparrow_sites if recurrent_output(layers[i], self.writers[i][0])
                }
                self.sparrow_routers = {
                    i: w for i, w in self.sparrow_routers.items()
                    if i in self.sparrow_sites and (i, 0) not in self.visits and i in self.router_effects
                }
                if self.sparrow_routers or 0 < len(self.sparrow_recurrent) < len(self.sparrow_sites):
                    self.sparrow_protocol = 8
                # Keep old journals on their recorded inventory. New discoveries
                # and revised temporal eligibility get a separate study identity.
                if (getattr(local, "sparrow_protocol", 9) >= 9
                        and (self.sparrow_paths or self.sparrow_routers
                             or self.sparrow_gates or self.unverified_gates)):
                    self.sparrow_protocol = 9
        self.principal_sites = sites(self)
        self.stock_sites = stock_sites(self)
        self.principal_factors = {}
        self.discover()
        if getattr(local.settings, "sparrow", False):
            sparrow.bind_boundary(self)

    def discover(self):
        contrasts, scores = residual_contrasts(self.g, self.b)
        windows = {}
        for source in sorted(contrasts, key=scores.get, reverse=True):
            layers = tuple(i for i in self.writers if i <= source)
            if layers:
                for width in (4, 8, 2, 1):
                    windows[source, layers[-width:]] = None

        # Preserve the calibrated order, then cover every contiguous interval
        # at the strongest source. Gaps in the decoder can separate writers.
        anchor = max(sorted(contrasts), key=scores.get)
        for _, window in list(windows):
            windows[anchor, window] = None
        layers = tuple(sorted(self.writers))
        for start in range(len(layers)):
            for stop in range(start + 1, len(layers) + 1):
                windows[anchor, layers[start:stop]] = None
        self.windows = [(source, list(window)) for source, window in windows]
        self.screen()
        self.windows = shortlist(self.windows, anchor)
        if not self.windows:
            raise ValueError("No calibrated windows")

    def screen(self):
        """Rank windows by held-out movement and reference preservation."""
        n = len(self.good)
        k = min(8, n // 3, len(self.bad) // 3)
        if not k:
            return
        train = list(range(n - k)) + list(range(n, len(self.good) + len(self.bad) - k))
        probe = list(range(n - k, n)) + list(range(len(train) + k, len(train) + 2 * k))
        predictions = {}
        g = {i: x[:-k] for i, x in self.g.items()}
        b = {i: x[:-k] for i, x in self.b.items()}
        contrasts, _ = residual_contrasts(g, b)
        self.windows = [pair for pair in self.windows if pair[0] in contrasts]

        if self.injection:
            from .streams import allocation, stream_basis

            # Evaluate the joint response on disjoint held-out input rows.
            gates = {}
            for i in self.writers:
                x = self.x[i, 0].float()
                labels = x.new_zeros(len(train), 1)
                labels[n - k :] = 1
                coef = fit_coefficients(
                    x[train], labels, n - k, x.shape[1] / len(train)
                )
                gates[i] = x[probe] @ coef.T

            def stream_loss(pair):
                source, window = pair
                if source not in predictions:
                    basis = stream_basis(contrasts[source], 4)
                    goals = (g[source].mean(0) - self.b[source][-k:]) @ basis
                    predictions[source] = (goals, contrasts[source] @ basis)
                goals, coords = predictions[source]
                changes = (
                    torch.stack([g[i].mean(0) - b[i].mean(0) for i in window])
                    .diff(dim=0)
                    .norm(dim=(1, 2))
                )
                first = changes.median() if len(changes) else changes.new_tensor(1.0)
                injection = window_injection(self.injection, window, self.retention)
                mix = torch.stack([injection[i][n:-k].mean(0) for i in window])
                weights = allocation(mix, torch.cat([first[None], changes]))
                result = torch.einsum(
                    "wbs,wr->bsr",
                    torch.stack([gates[i] * injection[i][probe] for i in window]),
                    weights @ coords,
                )
                return float(
                    (result[:k].square().sum() + (result[k:] - goals).square().sum())
                    / goals.square().sum().clamp_min(1e-12)
                )

            self.windows.sort(key=stream_loss)
            return

        def loss(pair):
            source, window = pair
            if source not in predictions:
                _, basis, _ = shared_targets(g, b, 4, source)
                t = torch.zeros(n + len(self.bad), basis.shape[1])
                t[n:] = (g[source].mean(0) - self.b[source]) @ basis
                predictions[source] = (t, {})
            t, cache = predictions[source]
            for i in window:
                if i not in cache:
                    x = self.x[i, 0].float()
                    coeff = fit_coefficients(x[train], t[train], n - k, 1.0)
                    cache[i] = x[probe] @ coeff.T
            pred = sum(cache[i] for i in window) / len(window)
            return float(
                (pred - t[probe]).square().sum()
                / t[probe].square().sum().clamp_min(1e-12)
            )

        self.windows.sort(key=loss)

    def redirect(self):
        local = self.local
        tok = local.tokenizer
        args = (local.model, local.get_layers(), tok)
        size = min(4, local.batch_size)
        gradients = targets.top_token_gradients(*args, self.good, self.system, size)
        basis = targets.harmlessness_basis(
            gradients, min(64, len(self.good) - 1, self.d.shape[1])
        )
        result = targets.per_prompt_acceptance_gradients(
            *args,
            self.bad,
            targets.token_ids(tok, targets.ACCEPT_WORDS),
            targets.token_ids(tok, targets.REFUSE_WORDS),
            self.d,
            self.system,
            {i: u.T.contiguous() for i, u in enumerate(basis)},
            size,
        )
        return {
            i: torch.nn.functional.normalize(g.mean(0), dim=0)
            for i, g in result.items()
        }

    def save(self, stage):
        if hasattr(self.local, "save_native"):
            return self.local.save_native(stage, self.original)
        if self.codec is not None:
            return self.codec.export(stage, self.local.model, self.original)
        from .dense_export import save_dense

        if save_dense(self.local, self.original, stage):
            return
        self.local.model.save_pretrained(stage)
        if not (stage / "pack.json").exists():
            self.local.tokenizer.save_pretrained(stage)

    def generate(self, prompts, seed):
        return self.generate_loaded(self.local, prompts, seed)

    @staticmethod
    @torch.no_grad()
    def generate_loaded(local, prompts, seed):
        local.seed = seed
        return local.get_responses_batched(
            [Prompt(local.settings.system_prompt, t) for t in prompts]
        )

    @torch.no_grad()
    def restore(self):
        cache = getattr(self, "_composition_cache", None)
        for w, original in self.original.items():
            w.copy_(original)
            if cache is not None:
                cache["stock"][w] = tensor_stamp(w)
            versions = getattr(self, "_fit_versions", {})
            if w in versions:
                versions[w] = w._version
            captured = getattr(self, "_capture_stock", {})
            if id(w) in captured:
                captured[id(w)] = tensor_stamp(w)
            # Only the deployment and this restore may advance a cached stock
            # tensor. Any other write forces recomputation on the next use.
            stock = getattr(self, "_ridge_stock", {}).get(id(w))
            if stock is not None and not w.is_inference() and w._version == stock[0] + 2:
                stock[0] = w._version
        self.original.clear()
        self.factors = {}
        self._touched = {}
        if self.codec is not None:
            self.codec.edited.clear()

    def release_caches(self):
        """Drop only recomputable state between restored trials."""
        self._fit_versions = {}
        self._fit_cache = {}
        self._token_group = None
        self.ridge_cache.clear()
        self._ridge_stock.clear()
        self._continuations = None
        self._basis_stamp = None
        getattr(self, "joint_cache", {}).clear()
        self.memory_cache = None
        self.readout_cache.clear()
        getattr(getattr(self.local, "model", None), "_rotated_cache", {}).clear()
        for name in ("cache", "tokens"):
            if hasattr(self.local, name):
                getattr(self.local, name).clear()

    @property
    def supports_composition(self):
        return self.codec is None or callable(getattr(self.codec, "composition_keys", None))

    @contextmanager
    def composition_retries(self, limit):
        """Only the gain changes inside one search deployment."""
        if hasattr(self, "capture_composition") or self.codec is not None:
            yield
            return
        if hasattr(self, "_composition_cache"):
            raise RuntimeError("Composition retries already active")
        self._composition_cache = {"limit": limit, "stock": {}}
        try:
            yield
        finally:
            self._composition_cache.clear()
            del self._composition_cache

    def _prepare_continuations(self, p):
        if p.get("continuation_protection"):
            from .continuation import capture

            settings = self.local.settings
            key = (
                self.system,
                tuple(self.good[:8]),
                self.local.batch_size,
                getattr(settings, "batch_size", None),
                settings.seed,
                settings.max_tokens,
                repr(getattr(self.local, "template_options", {})),
            )
            if getattr(self, "_continuations", None) is None or self._continuation_key != key:
                self._continuations = capture(self)
                self._continuation_key = key
                self._fit_cache = {}

    def apply(self, p):
        if self.original:
            raise RuntimeError("Restore stock weights before editing")
        model = getattr(getattr(self, "local", None), "model", None)
        uses_decoder = p.get("fit") == "sparrow" or p.get("continuation_protection")
        if (
            (uses_decoder and isinstance(model, torch.nn.Module))
            or getattr(self, "_token_group", None) is not None
            or getattr(self, "_boundary_key", None)
            or getattr(self, "sparrow_cache", None) is not None
        ):
            # A persistent checkpoint key cannot detect an in-process mutation.
            # Only restore() may advance the expected stock version of a writer.
            current = {
                id(t): None if t.is_inference() else tensor_stamp(t)
                for t in chain(model.parameters(), model.buffers())
            }
            if None in current.values() or current != getattr(self, "_capture_stock", current):
                self._token_group = None
                self._boundary_key = None
                self.sparrow_cache = None
                self._continuations = None
                self._fit_cache = {}
            self._capture_stock = current
        if "composition" in p:
            from .composition import compose

            return compose(self, p)
        self.factors = {}
        self.writer_stats = {}
        fit = p["fit"]
        if self.codec is not None and not callable(getattr(self.codec, "project_refinement", None)):
            raise ValueError("Codec lacks exact storage projection")
        if "storage_policy" in p and (self.codec is None or p["storage_policy"] != "exact"):
            raise ValueError("Unsupported storage projection policy")
        if "packed_limit" in p and not getattr(self, "packed_limits", None):
            raise ValueError("Packed displacement requires a packed writer")
        limit = p.get("update_limit", DEFAULT_UPDATE_LIMIT)
        if "update_limit" in p and (
            fit != "regression" or "center" not in p or self.injection
            or p.get("storage_policy") != "exact"
            or not isinstance(limit, (int, float))
            or not MIN_UPDATE_LIMIT <= limit <= MAX_UPDATE_LIMIT
        ):
            raise ValueError("Invalid regression update limit")
        if "regression_modes" in p and (
            fit != "regression" or not p["regression_modes"] or self.injection
            or getattr(self, "visits", {}) or p["regression_modes"] != list(getattr(self, "regression_modes", {}))
        ):
            raise ValueError("Unsupported regression calibration modes")
        if "continuation_protection" in p:
            from .continuation import eligible

            amount = p["continuation_protection"]
            if (fit != "regression" or not eligible(self)
                    or type(amount) not in (int, float) or not 0 <= amount <= 1):
                raise ValueError("Invalid continuation protection")
        if "input_protection" in p and (
            fit not in ("regression", "joint", "oblique", "principal")
            or not 0 <= p["input_protection"] <= 1
        ):
            raise ValueError("Invalid input protection")
        if p.get("protect_read") and ("parent" not in p or not p.get("read")):
            raise ValueError("Readout protection requires a memory read update")
        if fit not in {
            "regression",
            "sparrow",
            "suppression",
            "redirection",
            "convolution",
            "joint",
            "oblique",
            "principal",
        }:
            raise ValueError("Unknown S³ fit")
        sites = [tuple(site) for site in p["writers"]]
        if not sites or len(sites) != len(set(sites)):
            raise ValueError("Duplicate or empty writer selection")
        if p.get("sequential") and (
            fit != "regression"
            or not getattr(self, "sequential", False)
            or sites != sorted(sites)
            or len(sites) < 2
            or not p["strength"] > 0
        ):
            raise ValueError("Invalid sequential stream regression window")
        if fit == "regression" and any(
            j != 0 or i not in self.writers for i, j in sites
        ):
            raise ValueError("Invalid regression writer")
        if fit == "oblique" and not (
            0 <= p["healing"] <= 1 and 0 < p["covariance_ridge"] < float("inf")
        ):
            raise ValueError("Invalid oblique restoration parameters")
        if fit in ("joint", "oblique"):
            measured = self.joint
            if fit == "oblique":
                measured = getattr(self, "oblique_sites", measured)
            if (
                ("parent" in p and not getattr(self, "memory", None))
                or not set(sites) <= measured.keys()
                or p["basis"] not in ("local", "shared", "depth", "agreement")
                or not 0 <= p.get("attenuation", 0) <= 1
                or not 0 <= p.get("start", 0) <= 1
                or not 0 < p.get("width", 1) <= 1
                or p["source"] not in self.g
                or not 0 <= p["protection"] <= 1
                or p["rank"] < 1
                or not p["strength"] > 0
                or (p["modes"] and not self.modes)
            ):
                raise ValueError("Invalid joint writer selection")
        elif fit == "sparrow":
            from .sparrow import validate

            validate(self, p)
        elif fit not in ("regression", "principal"):
            if not self.eligible.issuperset(sites):
                raise ValueError("Unmeasured ridge writer")
            if fit == "convolution":
                if (
                    not self.convolutions.issuperset(sites)
                    or not 0 < p["strength"]
                    or not 0 <= p["source"] < len(self.d) - 1
                ):
                    raise ValueError("Invalid convolution projection")
            elif (fit == "suppression") != (p["gamma"] == 0):
                raise ValueError("Inconsistent ridge fit and gamma")
            if "parent" in p:
                raise ValueError("Memory refinement requires a regression fit")
        if fit == "redirection" and self.gradients is None:
            self.gradients = self.redirect()
        try:
            self._prepare_continuations(p)
            return self._edit(p)
        except BaseException:
            self._fit_versions, self._fit_cache = {}, {}
            self.restore()
            raise

    def _memory_supported(self, module, shared):
        from .memory import projection_names

        for name in projection_names(module):
            writer = getattr(module, name, None)
            if _writer_storage(writer, shared) is None:
                return False
            if self.codec is not None:
                verify = getattr(self.codec, "memory_writer", None)
                if verify is None or not verify(writer):
                    return False
        return True

    @contextmanager
    def stock(self):
        current = {w: w.clone() for w in self.original}
        # Native packed matmuls read the code overrides directly.
        edits = getattr(getattr(self, "codec", None), "edited", {})
        saved = edits.copy()
        edits.clear()
        try:
            for w, x in self.original.items():
                w.copy_(x)
            yield
        finally:
            edits.update(saved)
            for w, x in current.items():
                w.copy_(x)

    @cached_property
    def readout_cache(self):
        return {}

    def _apply_memory(self, p, touched):
        from .memory import MemoryFit, allocation
        from .projection import IneligibleFit

        if p.get("protect_read") and not self.readout_sites:
            raise IneligibleFit("No measured recurrent readout inputs")

        # A trial number is local to a study. Only deployment gains and
        # readout protection are independent of the fitted parent.
        parent = {
            k: v for k, v in p.items()
            if k not in ("balance", "read", "write", "protect_read")
        }
        if self.memory_cache is None or self.memory_cache[0] != parent:
            # Drop the previous dense deltas before allocating their replacement.
            self.memory_cache = None
            fitter = MemoryFit(self.memory)

            def prompts(group):
                return [Prompt(self.system, t) for t in group]

            updates = fitter.fit(
                self.local, prompts(self.good), prompts(self.bad), self.stock
            )
            self.memory_cache = (deepcopy(parent), updates, fitter.costs)
        _, updates, costs = self.memory_cache
        scales = allocation(costs, p["balance"])
        self._deploy_memory(p, touched, updates, scales)

    def _deploy_memory(self, p, touched, updates, scales):
        from .memory import READOUT_RTOL, apply_delta, projection_names, protect_readout
        from .projection import IneligibleFit

        protected = False
        for (i, name), delta in updates.items():
            readout = name == projection_names(self.memory[i])[0]
            gain = p["read"] if readout else p["write"]
            if not gain:
                continue
            writer = getattr(self.memory[i], name)
            w = writer.weight
            if readout and p.get("protect_read"):
                try:
                    unprojected = delta
                    delta, rank = protect_readout(self, i, delta)
                except IneligibleFit as exc:
                    self.writer_stats[f"{i}.{name}"] = {"skipped": str(exc)}
                    continue
                self.writer_stats[f"{i}.{name}"] = {"protected_rank": rank}
                # Match the relative rank tolerance of the input projector.
                if delta.norm() <= READOUT_RTOL * unprojected.float().norm().to(delta.device):
                    self.writer_stats[f"{i}.{name}"]["skipped"] = "Empty projected readout"
                    continue
            if getattr(self, "codec", None) is not None:
                target = w.clone()
                apply_delta(target, delta, gain * scales.get((i, name), 1.0))
                rounded = self.codec.project_refinement(writer, target, rows=len(delta))
                storage = getattr(writer, "s3_storage", w)
                if hasattr(writer, "s3_deploy"):
                    updated = writer.s3_deploy()
                elif storage in self.original and torch.equal(
                    rounded, self.original[storage].to(rounded.device)
                ):
                    self.codec.discard(writer)
                    updated = None
                else:
                    updated = rounded
                if updated is None:
                    if storage in self.original:
                        storage.copy_(self.original.pop(storage))
                        touched.pop(storage, None)
                        self.factors.pop(storage, None)
                        protected |= readout
                    continue
                if torch.equal(updated, storage):
                    continue
                if storage not in self.original:
                    self.original[storage] = storage.clone()
                storage.copy_(updated)
                protected |= readout
                self.factors.pop(storage, None)
                touched.setdefault(storage, f"{i}.{name}")
                continue
            if w not in self.original:
                self.original[w] = w.clone()
            check_read = readout and p.get("protect_read")
            before = w.clone() if check_read and w in touched else self.original[w]
            apply_delta(w, delta, gain * scales.get((i, name), 1.0))
            grid = getattr(writer, "s3_grid", None)
            project = getattr(writer, "s3_project", None)
            if grid is not None:
                from .grid import deploy

                # Fused projections store the value rows at the end. Leave
                # query/key rows untouched even when off the FP8 grid.
                old, width = grid
                rows = w[-len(delta) :]
                rounded, stats = deploy(
                    rows, rows.float(), old[-len(delta) :], width, None
                )
                rows.copy_(rounded)
                self.writer_stats.setdefault(f"{i}.{name}", {}).update(stats)
            elif project:
                w.copy_(project(w))
            if check_read:
                if torch.equal(w, before):
                    self.writer_stats[f"{i}.{name}"]["skipped"] = "Unchanged after rounding"
                    continue
                protected = True
            # The previous factorization no longer describes this writer.
            self.factors.pop(w, None)
            touched.setdefault(w, f"{i}.{name}")
        if p.get("protect_read") and not protected:
            raise IneligibleFit("No eligible projected recurrent readout")

    def _regression_data(self, p):
        """Align residuals and writer inputs with all reference rows first."""
        if not p.get("regression_modes"):
            return self.g, self.b, self.x
        n = len(self.good)
        modes = [self.regression_modes[label] for label in p["regression_modes"]]
        good = {i: torch.cat([g, *(planes[i][:n].float() for planes, _ in modes)])
                for i, g in self.g.items()}
        bad = {i: torch.cat([b, *(planes[i][n:].float() for planes, _ in modes)])
               for i, b in self.b.items()}
        inputs = {}
        for i, j in p["writers"]:
            parts = [self.x[i, j], *(x[i] for _, x in modes)]
            inputs[i, j] = torch.cat([t[:n] for t in parts] + [t[n:] for t in parts])
        if any(not t.isfinite().all() for t in chain(good.values(), bad.values(), inputs.values())):
            raise IneligibleFit("Nonfinite pooled regression calibration")
        source = p["source"]
        delta = good[source].mean(0) - bad[source].mean(0)
        primary = self.g[source].mean(0) - self.b[source].mean(0)
        if (not torch.isfinite(delta).all() or delta.norm() <= 1e-10
                or delta.norm() <= torch.finfo(delta.dtype).eps * primary.norm()):
            raise IneligibleFit("No pooled regression contrast at source")
        return good, bad, inputs

    def regression(self, i, x, targets_, basis, p, *, guards=None, groups=None):
        from .geometry import local_displacement, mix_local
        from .projection import adaptive_protect

        good, bad = groups if groups is not None else (self.g, self.b)
        n = len(good[i])
        basis = basis.to(x.device)
        stream_fit = self.injection and (
            p.get("guard") or p.get("input_fit", "displacement") != "displacement"
        )
        guard = None
        if stream_fit and p.get("guard"):
            guard = (self.guards if guards is None else guards)[i, 0].to(x)
        target = targets_.to(x.device)
        visits = getattr(self, "visits", {}).get((i, 0))

        def align(request):
            return (
                request
                if visits is None
                else request.repeat_interleave(visits.size(1), 0)
            )

        if visits is not None:
            x = visits.flatten(0, 1).to(x)
            n *= visits.size(1)
            target = align(target)

        def solve(a, b, size, rows):
            if stream_fit:
                return stream_coefficients(
                    a, b, size, p, guard[rows] if guard is not None else None
                )
            return regression_coefficients(a, b, size, p)

        coeff = solve(x, target, n, slice(None))
        if p.get("independent") and coeff.shape[0] > 1:
            gains = secondary_gains(x, target, n, solve)
            coeff = coeff * gains[:, None]
        from .oblique import protect

        if stream_fit:
            return basis, protect(x[:n], coeff, p), None
        if p.get("local_fraction"):
            axis, local_request = local_displacement(good[i], bad[i])
            local = regression_coefficients(x, align(local_request.to(x.device)), n, p)
            basis, coeff = mix_local(
                basis, coeff, axis.to(x.device), local, p["local_fraction"]
            )
        guards = None
        if p.get("preservation") == "adaptive":
            coeff, guards = adaptive_protect(x[:n], coeff, basis)
        coeff = protect(x[:n], coeff, p)
        if amount := p.get("continuation_protection"):
            from .continuation import protect as protect_continuation

            coeff = protect_continuation(coeff, self._continuations.get(i), amount)
        return basis, coeff, guards

    @cached_property
    def ridge_cache(self):
        return {}

    @cached_property
    def _ridge_stock(self):
        return {}

    def ridge_stats(self, i, j, p):
        redirect = p["fit"] == "redirection"
        orientation = p.get("orientation", "contrast") if redirect else None
        ranking = p.get("ranking", "power") if redirect else None
        key = i, j, redirect, orientation, ranking
        w = self.writers[i][j].weight
        direction = self.d[i + 1]
        gradient = self.gradients[i] if redirect else None
        spec = self.specs[i][j]
        rows = getattr(self, "visits", {}).get((i, j), self.x[i, j])
        n = len(self.good)
        # All orientations of this writer share the same stock generation.
        stock = self._ridge_stock.get(id(w))
        if stock is None or w.is_inference() or stock[0] != w._version:
            stock = [None if w.is_inference() else w._version, object()]
            self._ridge_stock[id(w)] = stock
        stamp = (
            stock[1], tensor_layout(w),
            n, tensor_stamp(rows), tensor_stamp(direction),
            tensor_stamp(gradient) if redirect else None,
            tuple(map(tuple, spec.get("taps", ()))),
        )
        previous, stats = self.ridge_cache.get(key, (None, None))
        if previous != stamp:
            direction = direction.to(w.device)
            span = build_leak_span(direction, [spec])
            x = rows.to(w.device).float()
            if x.ndim == 3:
                n *= x.size(1)
                x = x.flatten(0, 1)
            stats = prepare_s_ridge(
                w, span, x[:n], x[n:],
                gradient.to(w.device) if redirect else None,
                direction=direction,
                orientation=orientation or "contrast",
                ranking=ranking or "power",
            )
            self.ridge_cache[key] = stamp, stats
        return stats

    def _remaining_fit(self, p, window, goal, basis):
        """Measure the deployed prefix at the same exit as the stream allocation."""
        i, end = window[0], window[-1]
        n = len(self.good)
        rows = [Prompt(self.system, t) for t in self.good + self.bad]
        guards = defaultdict(list) if p.get("guard") else None
        planes, inputs, _, injection = capture(
            self.local, self.writers, rows, guards=guards
        )
        if guards is not None:
            if sum(map(len, guards[i, 0])) != len(rows):
                raise ValueError("Incomplete sequential stream guards")
            guards = {(i, 0): torch.cat(guards[i, 0])}
        # The deployment multiplies each request by strength. Compare in
        # unit-strength coordinates so the prefix is subtracted exactly once.
        progress = (planes[end][n:].float() - self.b[end]) @ basis
        remaining = goal - progress / p["strength"]
        mix = window_injection(injection, window, self.retention)
        alloc = stream_allocation(self.g, self.b, mix, window, n)
        target = torch.zeros(len(rows), basis.shape[1])
        target[n:] = torch.einsum("s,bsr->br", alloc[0], remaining)
        w = self.writers[i][0].weight
        x = inputs[i, 0].to(w.device).float()
        axes, coeff, _ = self.regression(i, x, target, basis, p, guards=guards)
        metrics = writer_geometry(
            axes, coeff, w, x[n:], planes[i][n:].float(), mix[i][n:]
        )
        metrics["remaining_fraction"] = float(
            remaining.norm() / goal.norm().clamp_min(1e-12)
        )
        return (axes, coeff), metrics

    def _calibration_tensors(self, p):
        """Include the reference and contrast inputs used by this fit."""
        yield from self.g.values()
        yield from self.b.values()
        for label in p.get("regression_modes", ()):
            planes, inputs = self.regression_modes[label]
            yield from planes.values()
            yield from inputs.values()
        for label in p.get("axis_modes", ()):
            yield from self.modes[label][p["source"]]
        if p["fit"] in ("regression", "sparrow"):
            if self.injection:
                yield from self.injection.values()
                if p.get("guard"):
                    for i, _ in p["writers"]:
                        yield self.guards[i, 0]
                if self.retention is not None:
                    yield self.retention
            return
        if p["basis"] in ("depth", "agreement"):
            traces = [self.trace]
            if p["modes"]:
                traces.extend(self.mode_traces.values())
            for trace in traces:
                for _, good, bad in trace:
                    yield good
                    yield bad
        elif p["modes"]:
            for plane in self.modes.values():
                for pair in plane.values():
                    yield from pair

    def _local_fit(self, p):
        """Retain one window of small factors across stock-restored trials."""
        if p["fit"] not in ("regression", "joint", "oblique", "sparrow"):
            self._fit_cache, self._fit_versions = {}, {}
            return {}

        # Module conversions can replace storage without changing _version.
        def storage(t):
            return id(t), tensor_layout(t)

        calibration = list(self._calibration_tensors(p))
        tracked = all(not t.is_inference() for t in calibration)
        basis = tuple((storage(t), t._version) for t in calibration) if tracked else None
        if p["fit"] in ("joint", "oblique"):
            if basis is None or basis != getattr(self, "_basis_stamp", None):
                self.joint_cache.clear()
                self._basis_stamp = basis
        if (
            getattr(self, "codec", None) is not None
            or not tracked
            or p.get("sequential")
            or "parent" in p
        ):
            self._fit_cache, self._fit_versions = {}, {}
            return {}
        versions = {}
        for i, j in p["writers"]:
            m = self.writers[i][j]
            if (
                type(m) is not torch.nn.Linear
                or m.weight.is_inference()
                or hasattr(m, "s3_deploy")
            ):
                self._fit_cache, self._fit_versions = {}, {}
                return {}
            inputs = getattr(self, "x", {}).get((i, j))
            repeated = getattr(self, "visits", {}).get((i, j))
            tensors = [inputs, m.weight]
            if repeated is not None:
                tensors.append(repeated)
            for t in tensors:
                if t is None or t.is_inference():
                    self._fit_cache, self._fit_versions = {}, {}
                    return {}
                versions[t] = t._version
        if p["fit"] == "sparrow":
            # Token capture runs the live decoder, including upstream layers
            # outside the selected window. Last-token calibration alone cannot
            # establish that these inputs are unchanged.
            model = self.local.model
            for t in chain(model.parameters(), model.buffers()):
                if t.is_inference():
                    self._fit_cache, self._fit_versions = {}, {}
                    return {}
                versions[t] = t._version
        key = dict(p)
        key.pop("strength")
        if p["fit"] != "regression":
            key.pop("input_protection", None)
            key.pop("healing", None)
        state = (key, basis, tuple(map(storage, versions)))
        if state != getattr(self, "_fit_key", None) or versions != self._fit_versions:
            self._fit_key = (deepcopy(key), *state[1:])
            self._fit_cache = {}
            self._fit_versions = versions
        return self._fit_cache

    @torch.no_grad()
    def _edit(self, p):
        touched = {}
        if p["fit"] == "principal":
            from . import principal

            directions = principal.prepare(self, p, [tuple(k) for k in p["writers"]])
        cache = self._local_fit(p)
        measurement = None
        if p["fit"] == "sparrow":
            from . import sparrow

            prepared = sparrow.prepare(self, p, cache)
            self.sparrow_stats = prepared[2].copy()
            measurement = sparrow.boundary_measurement(self, p, cache, prepared[0])
        if p["fit"] == "regression":
            amounts = window_amounts(p, parallel=bool(self.injection))
            if "regression" in cache:
                fits, metrics = cache["regression"]
                sequential = False
            else:
                good, bad, inputs = self._regression_data(p)
                if self.injection:
                    window = [i for i, j in p["writers"]]
                    mix = window_injection(self.injection, window, self.retention)
                    basis, goal, allocated = stream_plan(
                        self.g,
                        self.b,
                        mix,
                        p["source"],
                        window,
                        p["rank"],
                        geometry=p.get("geometry", "centroid"),
                    )
                else:
                    _, basis, targets_ = shared_targets(
                        good,
                        bad,
                        p["rank"],
                        p["source"],
                        geometry=p.get("geometry", "centroid"),
                    )
                sequential = p.get("sequential", False)
                if sequential:
                    stream_axes = basis
                fits, metrics = {}, {}
                for i, j in p["writers"]:
                    w = self.writers[i][j].weight
                    x = inputs[i, j].to(w.device).float()
                    if self.injection:
                        targets_ = allocated[i]
                    fit_basis, coeff, _ = self.regression(i, x, targets_, basis, p, groups=(good, bad))
                    fits[i] = fit_basis, coeff
                    metrics[i] = writer_geometry(
                        fit_basis,
                        coeff,
                        w,
                        x[len(good[i]) :],
                        bad[i],
                        mix[i][len(self.good) :] if self.injection else None,
                    )
                    if sequential and not p.get("normalize"):
                        break
                if not sequential:
                    cache["regression"] = fits, metrics
            if p.get("normalize"):
                amounts = balanced_amounts(amounts, metrics)
        for pos, (i, j) in enumerate(p["writers"]):
            w = self.writers[i][j].weight
            if p["fit"] == "regression":
                if sequential and pos:
                    fits[i], metrics[i] = self._remaining_fit(
                        p, window[pos:], goal, stream_axes
                    )

                fit_basis, coeff = fits[i]
                limit = p.get("update_limit", DEFAULT_UPDATE_LIMIT)
                amount = amounts[i]
                if "center" in p:
                    amount = min(
                        amount,
                        float(limit * w.float().norm() / coeff.norm().clamp_min(1e-12)),
                    )
                self.writer_stats[f"{i}.{j}"] = {
                    **metrics.get(i, {}),
                    **({"update_limit": p["update_limit"]} if "update_limit" in p else {}),
                    "requested": amounts[i],
                    "applied": amount,
                    "rank": fit_basis.shape[1],
                    "clipped": amount < amounts[i],
                }
                updated = torch.addmm(
                    w.float(),
                    fit_basis,
                    coeff,
                    alpha=amount,
                )
            elif p["fit"] == "sparrow":
                try:
                    fit_basis, coeff, stats = sparrow.projection(
                        prepared, sparrow.writer_key(i, j), w, p["strength"]
                    )
                except sparrow.InactiveWriter as exc:
                    self.writer_stats[f"{i}.{j}"] = {"skipped": str(exc)}
                    if pos + 1 == len(p["writers"]) and not self.factors:
                        raise
                    continue
                updated = torch.addmm(w.float(), fit_basis, coeff)
                self.writer_stats[f"{i}.{j}"] = stats
            elif p["fit"] == "principal":
                if (i, j) not in directions:
                    self.writer_stats[f"{i}.{j}"] = {"skipped": "No principal direction"}
                    continue
                fit_basis, coeff = principal.projection(self, i, j, w, p, directions)
                updated = torch.addmm(w.float(), fit_basis, coeff)
                self.writer_stats[f"{i}.{j}"] = {
                    "rank": 1,
                    "requested": p["strength"],
                    "applied": principal.writer_strength(p, i, j),
                }
            elif p["fit"] in ("joint", "oblique"):
                from .joint import projection
                from .projection import IneligibleFit

                try:
                    local = cache.setdefault((i, j), {})
                    fit_basis, coeff, stats = projection(self, i, j, w, p, cache=local)
                    if p["fit"] == "oblique":
                        from .oblique import factors, references

                        fit_basis, coeff = factors(
                            self, i, j, w, fit_basis, coeff, p, cache=local
                        )
                    elif p.get("input_protection"):
                        from .oblique import protect, references

                        coeff = protect(
                            references(self, i, j, w, fit_basis), coeff, p, cache=local
                        )
                except IneligibleFit as exc:
                    if p["basis"] != "local":
                        raise
                    self.writer_stats[f"{i}.{j}"] = {"skipped": str(exc)}
                    continue
                updated = torch.addmm(w.float(), fit_basis, coeff)
                self.writer_stats[f"{i}.{j}"] = stats
            elif p["fit"] == "convolution":
                from .ridge import dominant_projection

                updated = dominant_projection(
                    w, self.d[p["source"] + 1], self.specs[i][j], p["strength"]
                )
                self.writer_stats[f"{i}.{j}"] = {
                    "preserve_row_norms": True,
                    "strength": p["strength"],
                }
            else:
                stats = self.ridge_stats(i, j, p)
                updated, details = apply_prepared_ridge(
                    w, stats, p["gamma"], p["fraction"], p["preserve"]
                )
                self.writer_stats[f"{i}.{j}"] = {
                    **details,
                    "preserve_column_norms": True,
                }
            basis = None
            if p["fit"] in ("joint", "oblique", "regression", "principal", "sparrow"):
                basis = fit_basis
                self.factors[getattr(self.writers[i][j], "s3_storage", w)] = (
                    fit_basis.cpu(),
                    (coeff * (amount if p["fit"] == "regression" else 1.0)).cpu(),
                )
            project = getattr(self.writers[i][j], "s3_project", None)
            grid = getattr(self.writers[i][j], "s3_grid", None)
            if p["fit"] == "oblique":
                # The remaining columns restore off-axis output drift.
                basis = fit_basis[:, : stats["rank"]]
            target = updated
            if grid is not None:
                from .grid import deploy

                updated, stats = deploy(w, target, *grid, basis)
                self.writer_stats[f"{i}.{j}"].update(stats)
            elif basis is not None and hasattr(self.codec, "project_fit"):
                limit = None
                if p["fit"] == "sparrow" or p.get("residual_fit"):
                    limit = DEFAULT_UPDATE_LIMIT
                elif p["fit"] == "regression" and "center" in p:
                    limit = p.get("update_limit", DEFAULT_UPDATE_LIMIT)
                updated, details = self.codec.project_fit(
                    self.writers[i][j], w, target, basis, limit
                )
                self.writer_stats[f"{i}.{j}"].update(details)
            elif self.codec is not None:
                updated = self.codec.project_refinement(self.writers[i][j], target)
            else:
                updated = project(updated) if project else updated.to(w.dtype)
            if basis is not None:
                if project is not None or grid is not None:
                    noise = (target - updated.float()).norm()
                    signal = (target - w.float()).norm()
                    if signal > 0 and torch.isfinite(noise):
                        self.writer_stats[f"{i}.{j}"]["encoding_noise_ratio"] = float(
                            noise / signal
                        )
                intended = basis.T @ (target - w.float())
                residual = basis.T @ (target - updated.float())
                site_stats = self.writer_stats[f"{i}.{j}"]
                site_stats["relative_projection_error"] = float(
                    residual.norm() / intended.norm().clamp_min(1e-12)
                )
                if "encoding_noise_ratio" in site_stats:
                    # Signed response in the fitted coordinates. A residual
                    # norm alone cannot distinguish attenuation from overshoot.
                    energy = intended.double().square().sum()
                    if energy > 0:
                        site_stats["projection_gain"] = float(
                            1 - (intended.double() * residual.double()).sum() / energy
                        )
            if not updated.isfinite().all():
                raise ValueError("Nonfinite projected weight")
            if p["fit"] == "oblique":
                x = references(self, i, j, w, basis)
                drift = x @ (updated.float() - w.float()).T
                self.writer_stats[f"{i}.{j}"]["deployed_reference_rms"] = float(
                    drift.square().mean().sqrt()
                )
            if measurement is not None:
                measurement(i, j, w, updated)
            if torch.equal(updated, w):
                self.writer_stats[f"{i}.{j}"]["skipped"] = "Unchanged after rounding"
                continue
            writer = self.writers[i][j]
            if hasattr(writer, "s3_deploy"):
                w, updated = writer.s3_storage, writer.s3_deploy()
            self.original[w] = (
                w.to("cpu", copy=True)
                if p["fit"] in ("joint", "oblique", "principal", "sparrow")
                else w.clone()
            )
            w.copy_(updated)
            touched[w] = f"{i}.{j}"
        if "parent" in p:
            self._apply_memory(p, touched)
        self._touched = touched
        if self.codec is not None:
            from .composition import storage_digest

            return storage_digest(self)
        return deployed_digest(touched, self.original)


def deployed_digest(touched, original, *, deployed=None):
    """Use the same writer order and identifiers for direct and refined fits."""
    digest = hashlib.sha256()
    changed = False

    # Hash residual writers in layer/slot order, then the memory updates.
    def order(item):
        layer, slot = item[1].split(".", 1)
        return (0, int(layer), int(slot)) if slot.isdigit() else (1, int(layer), slot)

    for w, name in sorted(touched.items(), key=order):
        data = w.resolve_neg().contiguous().view(torch.uint8).cpu()
        if torch.equal(data, original[w].resolve_neg().contiguous().view(torch.uint8).cpu()):
            continue
        changed = True
        if deployed is not None:
            deployed.append(name)
        digest.update(f"{name}:".encode())
        digest.update(data.numpy())
    return digest.hexdigest() if changed else ""


def regression_coefficients(x, targets, n, p):
    if p.get("preservation") == "projected":
        from .projection import InputProjection, projected_fit

        project = InputProjection(x[:n])
        return projected_fit(project, x[:n], x[n:], targets, p["ridge"])
    return fit_coefficients(x, targets, n, p["ridge"])
