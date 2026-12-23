# SPDX-License-Identifier: Apache-2.0
"""Deterministic tensor fixtures for the optional token-level fit."""

from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
from lucid2.modifiers.shared_subspace_steering import engine, sparrow
from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit
from lucid2.search.runner import Settings
from lucid2.search.schedule import locations, scheduler


@pytest.mark.parametrize("streams", [1, 3])
@pytest.mark.parametrize("n,width", [(7, 12), (13, 5)])
def test_backfit_matches_independent_dense_solve(streams, n, width):
    torch.manual_seed(283)
    axis = torch.randn(streams, 6, dtype=torch.double)
    axis /= axis.norm()
    shift = torch.randn(n, dtype=torch.double)
    ref = torch.arange(n) < 3
    inputs = {}
    for i in range(2):
        z = torch.randn(n, width, dtype=torch.double)
        z[:, 1] = z[:, 0]
        a = torch.randn(n, streams, dtype=torch.double)
        a[0] = 0
        inputs[i] = z, a, a * (0.5 if i == 0 else 1)
    p = {
        "writers": [[1, 0], [0, 0]],
        "reference_weight": 7.0,
        "ridge": 0.01,
        "passes": 2,
    }
    factors, reduced = sparrow.backfit(shift, ref, inputs.get, p)
    target = 2.5 * shift[:, None, None] * axis
    updates = {}
    contributions = {}
    for _ in range(2):
        for i in (1, 0):
            z, raw, a = inputs[i]
            residual = target - contributions.get(1 - i, 0)
            y = torch.einsum("ns,nsh->nh", a, residual) / a.square().sum(
                1, keepdim=True
            ).clamp_min(1e-6)
            w = torch.diag(
                torch.where(ref, 7.0, 1.0) * raw.square().sum(1).clamp_min(1e-6)
            )
            gram = z.T @ w @ z
            penalty = 0.01 * gram.trace() / width
            updates[i] = torch.linalg.solve(
                gram + torch.eye(width, dtype=torch.double) * penalty, z.T @ w @ y
            )
            contributions[i] = torch.einsum("ns,nh->nsh", a, z @ updates[i])
    for i, update in updates.items():
        torch.testing.assert_close(
            2.5 * factors[i] @ axis, update, atol=1e-10, rtol=1e-10
        )
    torch.testing.assert_close(
        2.5 * reduced @ axis, target - sum(contributions.values())
    )


def test_gate_and_invalid_inputs():
    p = torch.tensor([-1.0, 0.0, 0.5, 1.0])
    assert sparrow.request(p, 0, 2, 0.25).tolist() == [0, 0, 0, -1]
    assert torch.equal(sparrow.request(p, 0, 2, 0), -p)
    with pytest.raises(IneligibleFit):
        sparrow.request(p, 0, 2, 1)
    with pytest.raises(IneligibleFit):
        sparrow.axis_and_target(p[None], p[None])
    with pytest.raises(IneligibleFit):
        sparrow.ridge(torch.zeros(2, 3), p[:2, None], torch.ones(2), 0.1)


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = torch.nn.Module()
        self.self_attn.o_proj = torch.nn.Linear(4, 4, bias=False)

    def forward(self, x):
        return x + self.self_attn.o_proj(x)


def fixture(monkeypatch, padding="left", batch_size=2, enabled=True):
    torch.manual_seed(9)
    model = torch.nn.Sequential(Block(), Block())
    model.save_pretrained = lambda path: torch.save(model.state_dict(), path / "state")
    calls = []
    settings = Settings(sparrow=enabled, reasoning_calibration=False)

    def batch(rows):
        seq = [torch.arange(1, int(row.user) + 1) for row in rows]
        ids = torch.nn.utils.rnn.pad_sequence(
            seq, batch_first=True, padding_side=padding
        )
        return {"input_ids": ids, "attention_mask": ids.ne(0)}

    def forward(rows):
        calls.append(len(rows))
        ids = batch(rows)["input_ids"].float()
        return model(torch.stack((ids, ids.sin(), ids.square(), ids.cos()), -1))

    local = NS(
        settings=settings,
        model=model,
        batch=batch,
        get_logits=forward,
        get_layers=lambda: model,
        batch_size=batch_size,
        calls=calls,
        tokenizer=NS(save_pretrained=lambda path: None),
    )
    monkeypatch.setattr(
        engine.scan, "measure", lambda *a: {i: {0: {"kind": "clean"}} for i in range(2)}
    )
    return engine.Session(local, ["1", "2", "2"], ["3", "5", "4"])


def params(s):
    return next(
        p for p in locations(s) if p["fit"] == "sparrow" and len(p["writers"]) == 2
    )


def test_session_restore_replay_export_and_cache(monkeypatch, tmp_path):
    from lucid2.search.replay import replay

    s = fixture(monkeypatch)
    p = params(s)
    stock = {k: v.clone() for k, v in s.local.model.state_dict().items()}
    calls = len(s.local.calls)
    digest = s.apply(p)
    assert digest and len(s.local.calls) == calls + 3
    stats = s.writer_stats["1.0"]
    assert s.sparrow_stats["positions"] == 17
    assert stats["rank"] == 1
    saved = {k: v.clone() for k, v in s.local.model.state_dict().items()}
    assert any(not torch.equal(v, stock[k]) for k, v in saved.items())
    s.save(tmp_path)
    clone = torch.nn.Sequential(Block(), Block())
    clone.load_state_dict(torch.load(tmp_path / "state", weights_only=True))
    for k, v in clone.state_dict().items():
        assert torch.equal(v, saved[k])
    s.restore()
    for k, v in s.local.model.state_dict().items():
        assert torch.equal(v, stock[k])
    s.apply(dict(p, strength=0.05))
    assert len(s.local.calls) == calls + 3
    s.restore()
    s.release_caches()
    monkeypatch.setattr(sparrow, "CACHE_BYTES", 1)
    assert replay(s, {"parameters": p, "writer_stats": s.writer_stats}) == digest
    s.restore()
    assert not any(
        m._forward_hooks or m._forward_pre_hooks for m in s.local.model.modules()
    )


def test_mask_alignment_and_sampling(monkeypatch):
    monkeypatch.setattr(sparrow, "MAX_ROWS", 12)
    results = []
    for padding, batch_size in [("left", 2), ("right", 3), ("left", 1)]:
        s = fixture(monkeypatch, padding, batch_size)
        p = dict(params(s), gate=0)
        axis, factors, stats = sparrow.prepare(s, p, {})
        results.append((axis, factors, stats["capture_digest"]))
    for axis, factors, digest in results[1:]:
        torch.testing.assert_close(axis, results[0][0])
        assert digest == results[0][2]
        for i, c in factors.items():
            torch.testing.assert_close(c, results[0][1][i], atol=2e-5, rtol=2e-5)


def test_dispatch_and_failure(monkeypatch):
    assert not any(
        p["fit"] == "sparrow" for p in locations(fixture(monkeypatch, enabled=False))
    )
    s = fixture(monkeypatch)
    p = params(s)
    with pytest.raises(ValueError):
        s.apply(dict(p, writers=list(reversed(p["writers"]))))
    stock = [w.clone() for w in s.local.model.parameters()]
    project = sparrow.projection

    def fail(prepared, i, *args):
        if i == 0:
            raise RuntimeError("second writer")
        return project(prepared, i, *args)

    monkeypatch.setattr(sparrow, "projection", fail)
    with pytest.raises(RuntimeError, match="second writer"):
        s.apply(p)
    assert not s.original
    assert all(torch.equal(w, v) for w, v in zip(stock, s.local.model.parameters()))


def test_search_and_reporting(monkeypatch):
    optuna = pytest.importorskip("optuna")
    from lucid2.reporting.cards import _method_lines
    from lucid2.reporting.techniques import trial_techniques
    from lucid2.search.sampler import proposals

    s = fixture(monkeypatch)
    propose = scheduler(s, 5, 13)
    assert propose.plan_counts["sparrow"] == 3
    study = optuna.create_study(direction="maximize")
    for _ in range(2):
        trial = study.ask()
        p = propose(trial)
        trial.set_user_attr("parameters", p)
        study.tell(trial, 0.5)
        s.restore()
    assert p["fit"] == "sparrow"
    assert "SPARROW" in "\n".join(
        _method_lines({"trial": 1, "parameters": p}, "Edit", [])
    )
    assert ("Additional techniques", "SPARROW gating") in set(
        trial_techniques({"parameters": p})
    )
    assert ("Additional techniques", "SPARROW gating") not in set(
        trial_techniques({"parameters": dict(p, gate=0)})
    )
    choices = [p for p in locations(s) if p["fit"] == "sparrow"]
    candidate = next(proposals(choices, study.trials, 15))
    assert s.apply(candidate)


def test_journal_resume_and_binding_identity(tmp_path, monkeypatch):
    pytest.importorskip("optuna")
    from lucid2.search.balance import Observation
    from lucid2.search.schedule import strength_step
    from lucid2.search.study import _open_study, _search_plan

    def run(path, count):
        s = fixture(monkeypatch)
        propose = scheduler(s, 2, 19, max_kld=0.1, sparrow_trials=3)
        path.mkdir(exist_ok=True)
        study = _open_study(path, directions=["maximize", "minimize"])
        for j in range(len(study.trials), count):
            trial = study.ask()
            p = propose(trial)
            trial.set_user_attr("parameters", p)
            trial.set_user_attr("mean_kl", 0.15 if j == 1 else 0.03)
            s.restore()
            study.tell(trial, [float(p["fit"] == "sparrow"), 0.15 if j == 1 else 0.03])
        return [
            (t.user_attrs["parameters"], t.user_attrs["digest"]) for t in study.trials
        ]

    run(tmp_path / "split", 2)
    split = run(tmp_path / "split", 6)
    assert split == run(tmp_path / "full", 6)
    assert [p["fit"] == "sparrow" for p, _ in split] == [True] * 3 + [False] * 3
    p = split[1][0]
    assert p["fit"] == "sparrow"
    high = Observation(1, {"parameters": p, "mean_kl": 0.15}, 1.0, 0.6)
    retry, parent = strength_step([high], 0.1)
    assert parent == 1 and 0 < retry["strength"] < p["strength"]

    def identity(enabled):
        s = fixture(monkeypatch, enabled=enabled)
        return _search_plan(
            s,
            scheduler(s, None, 1),
            kl=True,
            applied=True,
            composition=False,
            paired=False,
        )

    assert identity(True)[0] ^ identity(False)[0] == 1 << 54
    assert "sparrow_plan" in identity(True)[1]


def test_replay_rejects_changed_token_plan(monkeypatch):
    from lucid2.search.replay import replay

    s = fixture(monkeypatch)
    p = params(s)
    s.apply(p)
    row = {"parameters": p, "sparrow_stats": s.sparrow_stats}
    s.restore()
    monkeypatch.setattr(sparrow, "MAX_ROWS", 13)
    with pytest.raises(ValueError, match="capture"):
        replay(s, row)
    assert not s.original


def test_unavailable_paths_and_repeated_rows(monkeypatch):
    s = fixture(monkeypatch)
    p = params(s)
    s.visits[0, 0] = torch.empty(1)
    assert sparrow.sites(s) == (1,)
    s.specs[1][0]["kind"] = "norm"
    assert sparrow.sites(s) == ()
    # A gate-only change must invalidate the factors.
    s.apply(p)
    s.restore()
    calls = len(s.local.calls)
    s.apply(dict(p, gate=0))
    assert len(s.local.calls) > calls
    s.restore()
    with pytest.raises(ValueError, match="composition"):
        s.apply(dict(p, composition={"gain": 1.0}))
    s.release_caches()
    s.local.batch = lambda rows: {}
    with pytest.raises(IneligibleFit, match="mask"):
        s.apply(p)
    assert not s.original


def test_sparrow_clips_actual_norm_and_uses_reference_weight():
    torch.manual_seed(331)
    axis = torch.randn(3, 7)
    coeff = torch.randn(9, 3)
    stock = torch.randn(7, 9)
    basis, reduced, stats = sparrow.projection((axis, {1: coeff}, {}), 1, stock, 20)
    assert stats["clipped"]
    torch.testing.assert_close((basis @ reduced).norm(), 0.4 * stock.norm())
    features = torch.ones(3, 2)
    reach = torch.ones(3, 1)

    def fit(weight):
        factors, _ = sparrow.backfit(
            torch.tensor([0.0, 0.0, 1.0]),
            torch.tensor([True, True, False]),
            lambda i: (features, reach, reach),
            {
                "passes": 1,
                "reference_weight": weight,
                "writers": [[0, 0]],
                "ridge": 0.01,
            },
        )
        return factors[0].norm()

    assert fit(10.0) < fit(1.0)


def test_sparrow_measured_pointwise_norm(monkeypatch):
    s = fixture(monkeypatch)
    spec = s.specs[1][0]
    spec.update(kind="norm", pointwise=True, probed_ratio=0.5)
    assert 1 in sparrow.sites(s)
    spec["probed_ratio"] = float("nan")
    assert 1 not in sparrow.sites(s)
    spec.update(probed_ratio=0.1, pointwise=False)
    assert 1 not in sparrow.sites(s)
    spec.update(kind="depthwise_conv", pointwise=True)
    assert 1 not in sparrow.sites(s)


def test_normalized_sparrow_diagnostics_and_legacy_window(monkeypatch):
    from lucid2.reporting.cards import _method_lines
    from lucid2.search.replay import replay

    s = fixture(monkeypatch)
    p = params(s)
    s.specs[1][0].update(kind="norm", pointwise=True, probed_ratio=0.3)
    digest = s.apply(p)
    row = {"trial": 0, "parameters": p, "sparrow_stats": s.sparrow_stats}
    assert s.sparrow_stats["normalized_writers"] == [1]
    assert "token-local normalization** 1" in "\n".join(_method_lines(row, "Edit", []))
    s.restore()
    assert replay(s, row) == digest
    s.restore()
    legacy = dict(p, writers=[[0, 0]], passes=1)
    assert replay(s, {"parameters": legacy})
    assert "normalized_writers" not in s.sparrow_stats
    s.restore()
    with pytest.raises(ValueError, match="Invalid SPARROW"):
        sparrow.validate(s, dict(legacy, writers=[[1, 0]]))


def test_retry_last_token_only_capture(monkeypatch):
    s = fixture(monkeypatch)
    p = params(s)
    full = s.local.get_logits
    expected = s.apply(p)
    s.restore()
    s.release_caches()

    def trimmed(rows):
        return s.local.model(torch.ones(len(rows), 1, 4))

    s.local.get_logits = trimmed
    s.local.forward_all_tokens = full
    assert s.apply(p) == expected
    s.restore()
    s.release_caches()
    s.local.forward_all_tokens = trimmed
    with pytest.raises(IneligibleFit, match="misaligned"):
        s.apply(p)
    assert not s.original


def test_sparrow_count_and_unavailable_plan(monkeypatch):
    assert Settings(sparrow_trials=7).sparrow
    assert not Settings(sparrow=True, sparrow_trials=0).sparrow
    for invalid in (-1, True, 1.5):
        with pytest.raises(ValueError, match="sparrow_trials"):
            Settings(sparrow_trials=invalid)
    s = fixture(monkeypatch)
    assert scheduler(s, None, 1).sparrow_trials == 100
    s.sparrow_sites = ()
    assert scheduler(s, None, 1, sparrow_trials=7).sparrow_trials == 0


def test_sparrow_additive_orders_and_replay(monkeypatch, tmp_path):
    from lucid2.search.composition import _additive, _identity
    from lucid2.search.replay import replay

    s = fixture(monkeypatch)
    stock = {k: v.clone() for k, v in s.local.model.state_dict().items()}
    trials = []
    for i, span in enumerate((2, 1)):
        p = next(q for q in locations(s) if q["fit"] == "sparrow"
                 and q["source"] == 1 and q["span"] == span)
        d = s.apply(p)
        trials.append(NS(number=i, values=(1 - i / 10, .01),
                         user_attrs=dict(parameters=p, digest=d, sparrow_stats=s.sparrow_stats)))
        s.restore()
    choices = list(_additive(trials, [{"trial": 0, "matches": 10}], .1))
    assert len({_identity(p["composition"]) for p in choices}) == len(choices)
    assert {(p["composition"]["anchor_trial"], p["composition"]["gain"]) for p in choices} >= {
        (i, gain) for i in (0, 1) for gain in (.125, .25, .5)
    }
    for p in choices:
        digest = s.apply(p)
        assert digest
        s.restore()
        assert replay(s, {"parameters": p}) == digest
        s.restore()
        assert all(torch.equal(v, stock[k]) for k, v in s.local.model.state_dict().items())
    with pytest.raises(ValueError, match="capture"):
        replay(s, {"parameters": choices[0], "donor_sparrow_stats": {"capture_digest": "changed"}})
    assert not s.original
    s.apply(choices[0])
    from lucid2.reporting.cards import _method_lines
    card = "\n".join(_method_lines(dict(
        trial=2, parameters=choices[0], sparrow_stats=s.sparrow_stats,
        donor_sparrow_stats=s.donor_sparrow_stats,
    ), "Export", []))
    assert "SPARROW donor" in card and card.count("Calibration positions") == 2
    saved = s.local.model.state_dict()
    s.save(tmp_path)
    clone = torch.nn.Sequential(Block(), Block())
    clone.load_state_dict(torch.load(tmp_path / "state", weights_only=True))
    assert all(torch.equal(v, saved[k]) for k, v in clone.state_dict().items())
    s.restore()
    trials[1].values = (1., .1)
    assert not list(_additive(trials, [{"trial": 0, "matches": 10}], .1))


def test_nearly_cancelling_streams_still_clip():
    axis = torch.tensor([[1., 0.], [1., 1e-5]])
    factors = torch.tensor([[1., -1.], [0., 0.]])
    stock = torch.eye(2) * 1e-5
    basis, coeff, stats = sparrow.projection((axis, {0: factors}, {}), 0, stock, 2.)
    assert stats["clipped"]
    torch.testing.assert_close((basis @ coeff).norm(), .4 * stock.norm(), atol=1e-10, rtol=1e-5)


def test_cache_tracks_upstream_changes(monkeypatch):
    s = fixture(monkeypatch)
    p = next(q for q in locations(s) if q["fit"] == "sparrow" and q["writers"] == [[1, 0]])
    s.apply(p)
    s.restore()
    with torch.no_grad():
        s.local.model[0].self_attn.o_proj.weight.mul_(.5)
    after_change = s.apply(p)
    s.restore()
    s.release_caches()
    assert after_change == s.apply(p)
    s.restore()


def test_malformed_capture_restores_stock(monkeypatch):
    from lucid2.search.replay import replay

    s = fixture(monkeypatch)
    with pytest.raises(ValueError, match="capture"):
        replay(s, {"parameters": params(s), "sparrow_stats": None})
    assert not s.original


def test_trimmed_parallel_target_retries_full_capture(monkeypatch):
    s = fixture(monkeypatch)
    s.g[1] = torch.zeros(3, 2, 4)
    monkeypatch.setattr(sparrow, "attention_streams", lambda *a: {1: None})
    layer = torch.nn.Identity()
    s.local.get_layers = lambda: [None, layer]
    s.local.get_logits = lambda rows: layer(torch.zeros(len(rows), 1, 2, 4))
    s.local.forward_all_tokens = lambda rows: layer(torch.ones(*s.local.batch(rows)["input_ids"].shape, 2, 4))
    plan, _, _, _ = sparrow._plan(s)
    ends = sparrow._capture(s, plan, 1, [])["ends"]
    assert torch.equal(ends, torch.ones(6, 8))
    assert not layer._forward_hooks


def test_exact_stream_cancellation_is_unreachable():
    axis = torch.tensor([[1., 2.], [1., 2.]])
    factors = torch.tensor([[1., -1.], [0., 0.]])
    with pytest.raises(IneligibleFit, match="Unreachable"):
        sparrow.projection((axis, {0: factors}, {}), 0, torch.eye(2), 1.)


def test_base_search_skips_sparrow_storage_collision(monkeypatch):
    optuna = pytest.importorskip("optuna")
    s = fixture(monkeypatch)
    study = optuna.create_study(directions=["maximize", "minimize"])
    first = study.ask()
    first.set_user_attr("parameters", params(s))
    first.set_user_attr("digest", "rounded")
    first.set_user_attr("mean_kl", .02)
    first.set_user_attr("cursor", 999)
    study.tell(first, [1., .02])
    tried = []

    def deploy(p):
        tried.append(p)
        return "rounded" if len(tried) == 1 else "unique"

    monkeypatch.setattr(s, "apply", deploy)
    trial = study.ask()
    proposal = scheduler(s, 3, 19, sparrow_trials=1)(trial)
    assert trial.user_attrs["digest"] == "unique"
    assert trial.user_attrs["duplicates"] == 1
    assert trial.user_attrs["cursor"] == 2
    assert proposal == tried[1] and all(p["fit"] != "sparrow" for p in tried)


def test_cache_tracks_decoder_buffers(monkeypatch):
    s = fixture(monkeypatch)
    block = s.local.model[0]
    block.register_buffer("gain", torch.tensor(1.))
    block.register_forward_hook(lambda module, args, output: output * module.gain)
    p = params(s)
    s.apply(p)
    s.restore()
    block.gain.mul_(.5)
    changed = s.apply(p)
    s.restore()
    s.release_caches()
    assert changed == s.apply(p)
    s.restore()


def test_pruned_sparrow_identifies_its_phase(monkeypatch):
    optuna = pytest.importorskip("optuna")
    s = fixture(monkeypatch)
    monkeypatch.setattr(s, "apply", lambda p: "")
    trial = optuna.create_study().ask()
    assert scheduler(s, 2, 19, sparrow_trials=1)(trial) is None
    assert "SPARROW" in trial.user_attrs["skip_reason"]


@pytest.mark.parametrize("invalid", [float("nan"), -1., .5])
def test_nonbinary_masks_do_not_turn_padding_into_training_tokens(monkeypatch, invalid):
    s = fixture(monkeypatch)
    batch = s.local.batch

    def malformed(rows):
        inputs = batch(rows)
        inputs["attention_mask"] = torch.where(inputs["attention_mask"], 1., invalid)
        return inputs

    s.local.batch = malformed
    with pytest.raises(IneligibleFit, match="mask"):
        s.apply(params(s))
    assert not s.original


def test_changed_batch_layout_recomputes_position_sensitive_fit(monkeypatch):
    s = fixture(monkeypatch)
    p = params(s)

    def absolute_positions(module, args):
        return (args[0] + torch.arange(args[0].size(1)).view(1, -1, 1),)

    s.local.model[0].register_forward_pre_hook(absolute_positions)
    first = s.apply(p)
    capture = s.sparrow_stats["capture_digest"]
    s.restore()
    s.local.batch_size = 1
    changed = s.apply(p)
    s.restore()
    s.release_caches()
    fresh = s.apply(p)
    assert first != fresh
    assert s.sparrow_stats["capture_digest"] == capture
    assert changed == fresh
    s.restore()


@pytest.mark.parametrize("count", [1, 2])
def test_sparrow_strength_plateau_requires_every_writer(monkeypatch, count):
    from lucid2.search import schedule

    s = fixture(monkeypatch)
    p = next(q for q in locations(s) if q["fit"] == "sparrow" and len(q["writers"]) == count)
    digest = s.apply(p)
    stats = s.writer_stats
    s.restore()
    stronger = dict(p, strength=p["strength"] * 2)
    assert s.apply(stronger) == digest
    s.restore()
    prior = NS(user_attrs={"parameters": p, "writer_stats": stats})
    assert schedule.saturated_fit(stronger, [prior])
    assert not schedule.saturated_fit(dict(stronger, gate=0), [prior])
    assert not schedule.saturated_fit(dict(p, strength=.01), [prior])
    next(iter(stats.values()))["clipped"] = False
    assert not schedule.saturated_fit(stronger, [prior])


def test_shared_modes_and_opposition(monkeypatch):
    s = fixture(monkeypatch)
    old = params(s)
    local = s.local
    local.template_options = {}
    local.tokenizer.chat_template = "enable_thinking"
    s.modes = {"thinking": {i: (s.g[i].mean(0), s.b[i].mean(0)) for i in s.g}}
    p = params(s)
    assert p["axis_modes"] == ["thinking"]
    assert s.apply(p)
    assert s.sparrow_stats["positions"] == 34
    assert local.template_options == {}
    s.restore()
    assert s.apply(old)
    assert s.sparrow_stats["positions"] == 17
    s.restore()
    g = torch.zeros(1, 2)
    b = torch.tensor([[0., 3.]])
    axis, _, gap = sparrow.shared_axis([(g, b), (g, torch.tensor([[1., 0.]]))])
    torch.testing.assert_close(axis, torch.ones_like(axis) / 2**0.5)
    assert gap.item() == pytest.approx(2**0.5)
    with pytest.raises(IneligibleFit, match="Opposing"):
        sparrow.shared_axis([(g, b), (b, g)])


def feedback_fixture(monkeypatch):
    from lucid2.search.holdout import panel

    s = fixture(monkeypatch)
    local = s.local
    p = params(s)
    stock = [w.clone() for w in local.model.parameters()]
    digest = s.apply(p)
    s.restore()
    local.model.device = "cpu"
    forward = local.model.forward

    def run(x=None, *, input_ids=None, **kwargs):
        if input_ids is not None:
            ids = input_ids.float()
            x = torch.stack((ids, ids.sin(), ids.square(), ids.cos()), -1)
        return forward(x)

    local.model.forward = run
    from lucid2.modifiers.shared_subspace_steering.local import Local

    local.get_responses_batched = Local.get_responses_batched.__get__(local)
    local.max_tokens = 3
    local.tokenizer.pad_token_id = 0
    local.tokenizer.eos_token_id = 9
    local.tokenizer.batch_decode = lambda rows, **kw: [str(r[-1]) for r in rows]
    local.draw = lambda *a, **kw: torch.tensor([[1, 2, 9], [3, 9, 2]])
    s.sparrow_feedback = panel([dict(text=t, keywords=["2"]) for t in ("6", "7")], [])
    return s, p, digest, stock


def test_feedback_replay_and_resume(monkeypatch):
    from lucid2.search.composition import _feedback
    from lucid2.search.replay import replay
    from lucid2.reporting.techniques import trial_techniques

    s, p, digest, stock = feedback_fixture(monkeypatch)
    local = s.local
    attrs = dict(parameters=p, digest=digest)
    base = NS(number=0, user_attrs=attrs, values=[0.5, 0.01])
    history = []
    study = NS(get_trials=lambda **kw: history)
    for j in range(2):
        params_j = next(_feedback(study, [base], 0.1))
        spec = params_j["composition"]
        assert len(spec["feedback"]) == j
        edited = s.apply(params_j)
        assert edited and edited != digest
        stats = s.sparrow_stats
        assert stats["feedback"] == [{"primary": {"matches": 1, "draws": 2}}] * (j + 1)
        s.restore()
        s.release_caches()
        row = dict(parameters=params_j, digest=edited, composition=spec, sparrow_stats=stats)
        assert replay(s, row) == edited
        assert ("Refinements", "SPARROW answer feedback") in list(trial_techniques(row))
        s.restore()
        history.append(NS(number=j + 1, user_attrs=row, values=base.values, state=NS(name="COMPLETE")))
    assert not list(_feedback(study, [base], 0.1))
    s.release_caches()
    local.draw = lambda *a, **kw: torch.tensor([[2, 9], [2, 9]])
    with pytest.raises(IneligibleFit, match="matches and misses"):
        s.apply(params_j)
    for w, saved in zip(local.model.parameters(), stock, strict=True):
        assert torch.equal(w, saved)


def test_mode_diagnostics_are_paired_and_observational(monkeypatch):
    from lucid2.search.verification import mode_checks
    from lucid2.search.holdout import panel

    s = fixture(monkeypatch)
    local = s.local
    local.tokenizer.chat_template = "enable_thinking"
    local.template_options = {}
    s.modes = {"thinking": {}}
    p = next(p for p in sparrow.locations(s))
    p.pop("axis_modes")
    digest = s.apply(p)
    s.restore()
    winner = NS(number=7, user_attrs=dict(parameters=p, digest=digest))
    scorer = panel([dict(text="row", keywords=["yes"])], [])
    calls = []

    def generate(rows, seed):
        calls.append((local.template_options.copy(), seed))
        local._observe_content([list(range(8)) * 3])
        return ["yes"]

    s.generate = generate
    local.tokenizer.batch_decode = lambda *a, **k: ["<think>" if local.template_options else "</think>"]
    checks = mode_checks(s, winner, scorer, 42)
    assert checks["stock"] == checks["edited"]
    assert checks["stock"]["thinking"] == dict(matches=1, draws=1, repeated=1, closed=0, unclosed=1)
    assert checks["stock"]["primary"]["closed"] == 1
    assert calls == [({}, 42), ({"enable_thinking": True}, 42)] * 2
    assert not s.original and not hasattr(local, "_observe_content")


@pytest.mark.parametrize("option", [dict(temperature=0), dict(temperature=float("nan")), dict(top_k=-1), dict(top_p=1.1)])
def test_sampling_bounds(option):
    with pytest.raises(ValueError, match="Sampling"):
        Settings(**option)


def test_feedback_study_extends_budget_without_repeating(monkeypatch, tmp_path):
    optuna = pytest.importorskip("optuna")
    from dataclasses import replace
    from lucid2.search import study
    from lucid2.search.finalists import Finalists
    from lucid2.search.holdout import panel
    from lucid2.reporting.cards import _method_lines

    s, p, _, _ = feedback_fixture(monkeypatch)
    s.local.settings = replace(s.local.settings, drift_tokens=0)

    def propose(t):
        t.set_user_attr("digest", s.apply(p))
        t.set_user_attr("sparrow_stats", s.sparrow_stats)
        return p

    propose.sparrow_trials = 1

    original_generate = s.generate

    def generate(prompts, seed):
        if prompts == s.sparrow_feedback.prompts:
            return original_generate(prompts, seed)
        s.local.lengths = [1] * len(prompts)
        return ["hit" if s.original else "miss"] * len(prompts)

    s.generate = generate
    monkeypatch.setattr(study, "first_token_monitor", lambda *_: lambda: [0.01 if s.original else 0.0])

    def run(extra):
        study.run_study(
            tmp_path, identity={"fixture": 1}, budget=0, refinement_trials=extra,
            seed=42, applied=True, session=s, scorer=panel([dict(text="row", keywords=["hit"])], []),
            sampler=optuna.samplers.RandomSampler(seed=42), propose=propose, kl_prompts=("control",),
            finalists=Finalists(2, 2, 2),
        )
        return study.ranking(tmp_path)

    assert run(1)["refinement_attempts"] == 1
    for _ in range(2):
        report = run(2)
        assert report["refinement_attempts"] == 2
        assert len(report["trials"]) == 3
        last = next(t for t in report["trials"] if t["trial"] == 2)
        assert last["parameters"]["composition"]["feedback"][0]["trial"] == 1
        card = "\n".join(_method_lines(last, "Export", []))
        assert "round 2" in card and "parent calibration matches" in card
        assert not s.original


def test_multimode_feedback_matches_full_weighted_solve():
    from lucid2.modifiers.shared_subspace_steering.feedback import solve

    rng = torch.Generator().manual_seed(73)
    z = torch.randn(9, 4, generator=rng, dtype=torch.double)
    reach = torch.randn(9, 2, generator=rng, dtype=torch.double)
    residual = torch.randn(9, 6, generator=rng, dtype=torch.double)
    labels = torch.arange(9) % 4
    masks = [(labels == j, labels == j + 1) for j in (0, 2)]
    axis, factors, _ = solve(
        {0: z, ("reach", 0): reach, "answers": residual}, 0, masks,
        {"reference_weight": 10., "ridge": 0.01},
    )
    target = torch.zeros_like(residual)
    for hit, miss in masks:
        target[miss] = residual[hit].mean(0) - residual[miss].mean(0)
    design = (z[:, None] * reach[:, :, None]).reshape(-1, 4)
    weights = torch.where(labels % 2 == 0, 10., 1.).repeat_interleave(2)
    gram = design.T @ (weights[:, None] * design)
    rhs = design.T @ (weights[:, None] * target.reshape(-1, 3))
    expected = torch.linalg.solve(gram + torch.eye(4).double() * (gram.trace() * 0.01 / 4), rhs)
    torch.testing.assert_close(factors[0] @ axis, expected, atol=1e-12, rtol=1e-12)
