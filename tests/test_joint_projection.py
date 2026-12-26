# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
from lucid2.modifiers.shared_subspace_steering import joint
from lucid2.modifiers.shared_subspace_steering.grid import deploy, scales
from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit
from lucid2.search.schedule import locations
from lucid2.search.verification import drift


def test_reference_variance_and_mode_rank():
    g = torch.tensor([[1.0, -2, 0, 0], [1.0, 2, 0, 0]])
    b = g + torch.tensor([0.0, 2, 1, 0])
    modes = [(g.mean(0), torch.tensor([1.0, 0, 0, 3]))]
    axes, n = joint.basis(g, b, modes, 0.9)
    assert n == 1 and axes.shape == (4, 2)
    torch.testing.assert_close(axes.T @ axes, torch.eye(2))
    assert not axes[:2].count_nonzero()
    with pytest.raises(IneligibleFit):
        joint.basis(g, g, [], 0)


def test_branch_discovery_excludes_disconnected_and_restores_hooks():
    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.first = torch.nn.Identity()
            self.other = torch.nn.Identity()

        def forward(self, x):
            self.other(x)
            return x + self.first(x)

    layers = [Layer(), Layer()]

    def run(rows):
        x = torch.ones(len(rows), 2, 3)
        return layers[1](layers[0](x))

    local = NS(get_layers=lambda: layers, get_logits=run)
    writers = {i: [m.first, m.other] for i, m in enumerate(layers)}
    assert joint.active_paths(local, writers, [0]) == {(0, 0): 0.5, (1, 0): 0.5}
    assert run([0]).eq(4).all()
    assert not any(
        module._forward_hooks for layer in layers for module in layer.modules()
    )


def test_explore_branch_subsets_and_widths():
    sess = NS(
        joint={(i, j): 1.0 for i in range(3) for j in range(3)},
        windows=[(2, [1, 2]), (0, [0])],
        eligible=set(),
        injection={},
        g={2: torch.ones(4, 8)},
        modes={"high": {}},
    )
    sess.windows.append((2, [99]))
    plans = [p for p in locations(sess) if p["fit"] == "joint"]
    assert {p["branches"] for p in plans[:5]} == {
        "all",
        "attention",
        "feed_forward",
        "shared",
        "routed",
    }
    assert max(len(p["writers"]) for p in plans) == 9
    assert {p["basis"] for p in plans} == {"local"}
    assert {p["basis"] for p in locations(sess, legacy=True) if p["fit"] == "joint"} == {"local", "shared"}
    assert {p["rank"] for p in plans} == {1, 2}
    assert [p["location"] for p in plans] == list(range(len(plans)))


def test_mode_restoration_on_failure():
    tok = NS(
        reasoning_effort="low",
        prefill_closed_thinking=True,
        _lucid2_answer_prefix="prefix",
    )
    local = NS(tokenizer=tok, template_options={}, cache={"key": 1})
    with pytest.raises(RuntimeError), joint.mode(local, {"reasoning_effort": "high"}):
        assert not local.cache and tok.reasoning_effort == "high"
        raise RuntimeError
    assert tok.prefill_closed_thinking and tok.reasoning_effort == "low"
    assert tok._lucid2_answer_prefix == "prefix" and local.cache == {"key": 1}


def test_rounded_projection_keeps_representable_scales_and_improves_error():
    torch.manual_seed(1)
    w = torch.randn(32, 64).bfloat16()
    target = w.float() + torch.randn_like(w.float()) * 0.3
    target[0, 0] = 500.0
    old = torch.ones(32, 2)
    old[1] = 2.0
    new = scales(target, old, 32)
    assert new[0, 0] == 2 and torch.equal(old[1:], new[1:])
    q = torch.linalg.qr(torch.randn(32, 3)).Q
    nearest, _ = deploy(w, target, old, 32, None)
    corrected, stats = deploy(w, target, old, 32, q)
    assert stats["expanded_blocks"] == 1 and stats["corrected_columns"] > 0
    assert (q.T @ (corrected - target)).norm() < (q.T @ (nearest - target)).norm()
    assert torch.equal(deploy(w, corrected.float(), old, 32, q)[0], corrected)
    with pytest.raises(ValueError, match="scale"):
        deploy(w, target, old.zero_(), 32, q)


def test_drift_catches_later_change_and_uses_stock_tokens():
    seen = []

    class Local:
        settings = NS(system_prompt="")
        model = NS()
        tokenizer = NS(eos_token_id=3, pad_token_id=0)
        edited = False

        def draw(self, *args, sample):
            assert not sample
            assert not self.edited
            return torch.tensor([[1, 2, 3, 0]])

        def teacher_logits(self, row, tokens):
            seen.append(tokens.tolist())
            logits = torch.zeros(3, 4)
            if self.edited:
                logits[1, 2] = 5
            return logits

    local = Local()

    def edit(p):
        local.edited = True
        return "digest"

    session = NS(
        local=local, apply=edit, restore=lambda: setattr(local, "edited", False)
    )
    trial = NS(number=2, user_attrs={"digest": "digest", "parameters": {}})
    report = drift(session, [trial], ["test"], 42, 4)
    assert seen == [[1, 2, 3]] * 3 and not local.edited
    assert report["stock_repeat"]["maximum"] == 0
    result = report["trials"]["2"]
    assert result["maximum"] > result["mean"] > 0
    trial.user_attrs["digest"] = "wrong"
    with pytest.raises(ValueError, match="mismatch"):
        drift(session, [trial], ["test"], 42, 4)
    assert not local.edited


def test_empty_local_contrast_only_skips_that_layer():
    from lucid2.modifiers.shared_subspace_steering.engine import Session

    s = Session.__new__(Session)
    s.joint_cache = {}
    s.g = {i: torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]) for i in range(2)}
    s.b = {0: s.g[0], 1: s.g[1] + torch.tensor([0.0, 1.0, 0.0])}
    s.writers = {
        i: [torch.nn.Linear(3, 3, bias=False).requires_grad_(False)] for i in s.g
    }
    s.joint = {(0, 0): 1.0, (1, 0): 1.0}
    s.original = {}
    s.codec = None
    params = {
        "fit": "joint",
        "basis": "local",
        "rank": 1,
        "strength": 1.0,
        "source": 1,
        "writers": [[0, 0], [1, 0]],
        "weighted": False,
        "modes": False,
        "protection": 0.0,
    }
    assert s.apply(params)
    assert "skipped" in s.writer_stats["0.0"]
    assert list(s.original) == [s.writers[1][0].weight]
    s.restore()
    with pytest.raises(IneligibleFit):
        s.apply(dict(params, source=0, basis="shared"))
    assert not s.original
    with pytest.raises(ValueError, match="Invalid joint"):
        s.apply(dict(params, attenuation=-1))
    assert not s.apply(dict(params, strength=1e-30))
    assert s.writer_stats["1.0"]["skipped"] == "Unchanged after rounding"
    for protection in (0.2, 0.4, 0.6):
        assert s.apply(dict(params, protection=protection))
        s.restore()
    assert len(s.joint_cache) == len(s.writers)
    writer = s.writers[1][0]
    writer.s3_project = lambda x: x.to(writer.weight.dtype)
    assert not s.apply(dict(params, strength=1e-30))
    assert "encoding_noise_ratio" not in s.writer_stats["1.0"]


def test_execution_window_uses_order_and_modes():
    eye = torch.eye(4)
    trace = [(i, torch.zeros(4), eye[j]) for j, i in enumerate([0, 1, 1, 2])]
    s = NS(trace=trace, mode_traces={"high": trace})
    p = {"start": 1.0, "width": 0.5, "modes": True, "basis": "depth"}
    pairs, meta = joint.depth_vectors(s, p)
    assert len(pairs) == 4 and torch.equal(pairs[0][1], eye[2])
    assert meta == {"visit_start": 2, "visit_stop": 4, "mode_cosine": 1.0}
    trace[-1] = (2, torch.zeros(4), -eye[2])
    pairs, _ = joint.depth_vectors(s, dict(p, basis="agreement"))
    assert len(pairs) == 2


def test_repeated_writer_attenuation():
    g = torch.tensor([[1.0, 0.0]])
    s = NS(
        visits={(0, 0): torch.ones(2, 4, 2)},
        g={0: g},
        b={0: g + 1},
        joint_cache={},
        writers=[0],
        joint={(0, 0): 1.0},
    )
    p = {
        "basis": "local",
        "strength": 4.0,
        "attenuation": 0.5,
        "rank": 1,
        "modes": False,
        "weighted": False,
        "protection": 0.0,
    }
    assert joint.projection(s, 0, 0, torch.eye(2), p)[2]["applied"] == 2.0
    s.visits.clear()
    assert joint.projection(s, 0, 0, torch.eye(2), p)[2]["applied"] == 4.0


def test_strength_expansion_follows_eligible_leader():
    from lucid2.search.sampler import strength_range

    a = NS(value=0.9, user_attrs={"mean_kl": 0.01, "parameters": {"strength": 1.9}})
    b = NS(value=0.5, user_attrs={"mean_kl": 0.01, "parameters": {"strength": 0.7}})
    assert strength_range([a, b], 0.1).high == 3.8
    assert strength_range([a, b], 0.005).high == 2
    b.value = 1.0
    assert strength_range([a, b], 0.1).high == 2


def test_encoding_damage_breaks_window_ties():
    from lucid2.search.sampler import stream_windows

    a = {
        "fit": "joint",
        "branches": "attention",
        "writers": [[0, 0]],
        "source": 0,
        "location": 0,
    }
    b = dict(a, writers=[[1, 0]], location=1)
    trial = NS(
        value=0.5,
        user_attrs={
            "parameters": dict(a, source=2),
            "writer_stats": {"0.0": {"encoding_noise_ratio": 2.0}},
        },
    )
    assert next(stream_windows([a, b], [trial], 1)) == b
    trial.user_attrs["writer_stats"] = {"0.0": {"rank": 2}}
    trial.user_attrs["rejected"] = [{"fit": "regression"}]
    assert next(stream_windows([a, b], [trial], 1)) == a


def test_single_row_batches_probe_both_calibration_groups(monkeypatch):
    calls = []

    class Local:
        settings = NS()
        batch_size = 1
        tokenizer = NS(chat_template="reasoning_effort")

        def __init__(self):
            self.template_options = {}
            self.cache = {}

        def batch(self, rows):
            assert len(rows) == 1
            mode = self.template_options.get("reasoning_effort")
            return {
                "input_ids": torch.tensor([[int(mode == "high" and rows[0] == "b")]])
            }

    def probe(local, writers, sample):
        calls.append(sample)
        return {(0, 0): 0.2} if sample == ["a"] else {(1, 0): 0.4}

    def capture(local, writers, rows, trace, trace_split):
        trace.append((0, torch.zeros(2), torch.ones(2)))
        return ({0: torch.eye(2)},)

    monkeypatch.setattr(joint, "active_paths", probe)
    s = NS(
        local=Local(),
        writers={0: [0], 1: [0]},
        good=["a"],
        x={(0, 0), (1, 0)},
        trace=[(0, None, None)],
    )
    joint.calibrate(s, ["a", "b"], capture)
    assert calls == [["a"], ["b"]]
    assert s.joint == {(0, 0): 0.2, (1, 0): 0.4}
    assert set(s.modes) == {"high"}
    assert s.local.template_options == {}
    s.x = {(0, 0)}
    joint.calibrate(s, ["a", "b"], capture)
    assert not s.joint and s.oblique_sites == {(0, 0): 0.2}
    assert set(s.modes) == {"high"}


def test_teacher_preserves_padding_and_predicts_every_token():
    from lucid2.search.verification import UnsupportedTrace, teacher

    class Model(torch.nn.Module):
        def forward(self, input_ids, attention_mask, logits_to_keep, use_cache):
            assert input_ids.tolist() == [[0, 1, 2, 3]]
            assert attention_mask.tolist() == [[0, 1, 1, 1]]
            assert logits_to_keep == 2 and not use_cache
            return NS(logits=torch.ones(1, 2, 6))

    batch = {
        "input_ids": torch.tensor([[0, 1, 2]]),
        "attention_mask": torch.tensor([[0, 1, 1]]),
    }
    local = NS(batch=lambda rows: batch, model=Model())
    assert teacher(local, "test", torch.tensor([3, 4])).shape == (2, 6)
    batch["attention_mask"] = torch.ones(1, 1, 3, 3)
    with pytest.raises(UnsupportedTrace, match="mask"):
        teacher(local, "test", torch.tensor([3, 4]))
    batch["pixel_values"] = None
    with pytest.raises(UnsupportedTrace):
        teacher(local, "test", torch.tensor([3, 4]))


def test_single_branch_per_layer_has_no_weight_coordinate():
    from lucid2.search.sampler import space_for, stream_space

    p = {"fit": "joint", "writers": [[1, 0], [2, 0]]}
    space = space_for("joint", 3)
    assert "weighted" not in stream_space(space, p)
    p["writers"].append([1, 1])
    assert "weighted" in stream_space(space, p)


def test_agreement_ignores_zero_contrast_visits():
    zero, axis = torch.eye(2)[0] * 0, torch.eye(2)[1]
    session = NS(trace=[(0, zero, zero), (1, zero, axis), (2, zero, -axis)])
    params = {"width": 1.0, "start": 0.0, "modes": False, "basis": "agreement"}
    pairs, _ = joint.depth_vectors(session, params)
    assert len(pairs) == 1 and torch.equal(pairs[0][1], axis)
    session.trace = session.trace[:1]
    with pytest.raises(IneligibleFit):
        joint.depth_vectors(session, params)


def test_joint_card_describes_reference_separately_from_extraction():
    from lucid2.reporting.cards import s3_card

    row = {
        "trial": 0,
        "baseline": 0.0,
        "score": 1.0,
        "matches": 1,
        "draws": 1,
        "calibration_modes": ["high"],
        "parameters": {
            "fit": "joint",
            "basis": "depth",
            "branches": "attention",
            "source": 2,
            "weighted": False,
            "rank": 2,
            "protection": 0.4,
            "attenuation": 0.5,
            "modes": False,
            "writers": [[1, 0]],
        },
        "writer_stats": {
            "1.0": {
                "visit_start": 4,
                "visit_stop": 8,
                "encoding_noise_ratio": 0.12,
                "mode_cosine": None,
            }
        },
    }
    card = s3_card(row, [])
    assert "Residual ridge correction" not in card
    row["parameters"]["residual_fit"] = True
    assert "Residual ridge correction" in s3_card(row, [])
    assert "Calibration visits** 5–8" in card
    assert "Source layer" not in card
    assert "Reference layer** 2" in card
    assert "Extra calibration modes" not in card
    row["parameters"]["modes"] = True
    row["writer_stats"]["1.0"]["mode_cosine"] = 0.812
    card = s3_card(row, [])
    assert "Extra calibration modes** high" in card
    assert "Mean cross-mode cosine** 0.812" in card


def test_block_scales_preserve_small_and_non_power_of_two_values():
    from lucid2.modifiers.shared_subspace_steering.grid import encode

    old = torch.tensor([[0, 127, 128]], dtype=torch.uint8)
    target = torch.tensor([[0.0, 448.0, 897.0]])
    assert encode(scales(target, old, 1), old).tolist() == [[0, 127, 129]]
    previous = torch.tensor([[1.5]])
    assert torch.equal(scales(torch.tensor([[650.0]]), previous, 1), previous)
    with pytest.raises(ValueError, match="layout"):
        scales(target, old, 2)
    with pytest.raises(ValueError, match="overflow"):
        encode(torch.tensor([[float("inf")]]), old)


def test_unstable_branch_visits_release_hooks():
    layer = torch.nn.Sequential(torch.nn.Identity())
    calls = 0

    def run(rows):
        nonlocal calls
        calls += 1
        for _ in range(calls):
            layer(torch.ones(1, 1, 2))

    local = NS(get_layers=lambda: [layer], get_logits=run)
    with pytest.raises(IneligibleFit, match="Unstable"):
        joint.active_paths(local, {0: [layer[0]]}, ["a"])
    assert not layer._forward_hooks and not layer[0]._forward_hooks


def test_optional_modes_and_unavailable_branches(monkeypatch):
    local = NS(
        settings=NS(),
        batch_size=2,
        tokenizer=NS(chat_template="enable_thinking"),
        template_options={},
    )
    s = NS(
        local=local,
        writers={0: [1, 2]},
        x={(0, 0), (0, 1)},
        good=["a"],
        trace=[(0, None, None)],
    )

    def probe(*args):
        raise IneligibleFit("inactive")

    monkeypatch.setattr(joint, "active_paths", probe)
    joint.calibrate(s, ["a", "b"], None)
    assert not s.joint
    gains = {(0, 0): 0.3}
    monkeypatch.setattr(joint, "active_paths", lambda *args: gains)
    joint.calibrate(s, ["a", "b"], None)
    assert not s.joint
    gains[0, 1] = 0.5
    joint.calibrate(s, ["a", "b"], None)
    assert s.joint == gains and not s.modes

    def batch(rows):
        if local.template_options:
            raise ValueError("unsupported")
        return {"input_ids": torch.ones(2, 1)}

    local.batch = batch
    joint.calibrate(s, ["a", "b"], None)
    assert s.joint == gains and not s.modes
    local.batch = lambda rows: {
        "input_ids": torch.tensor([[int(bool(local.template_options))]])
    }
    joint.calibrate(s, ["a", "b"], lambda *a, **kw: ({},))
    assert not s.modes and not local.template_options


def test_drift_validation_handles_unsupported_and_invalid_traces():
    from lucid2.search.verification import (
        UnsupportedTrace,
        continuation,
        divergences,
        teacher,
        verify,
    )

    local = NS(
        settings=NS(
            drift_tokens=4, max_tokens=3, system_prompt=""
        ),
        model=NS(),
        tokenizer=NS(eos_token_id=2, pad_token_id=0),
    )
    prompt = torch.tensor([[1, 3]])
    local.generate = lambda *a, **kw: ({"input_ids": prompt}, prompt)
    t = NS(number=4, user_attrs={"parameters": {}, "digest": "expected"})
    s = NS(local=local)
    result = verify(s, [t], {"winner": 4, "finalists": []}, ["test"], 3)
    assert "Empty stock" in result["drift_skipped"]
    local.generate = lambda *a, **kw: (
        {"input_ids": prompt},
        torch.tensor([[1, 3, 4, 2, 0]]),
    )
    assert continuation(local, None, 0, 3).tolist() == [4, 2]
    local.teacher_logits = lambda *a: torch.ones(1, 2)
    with pytest.raises(UnsupportedTrace):
        teacher(local, None, torch.tensor([4, 2]))
    with pytest.raises(ValueError, match="vocabulary"):
        divergences(torch.zeros(1, 2), torch.zeros(1, 1))
    with pytest.raises(ValueError, match="Nonfinite"):
        divergences(torch.zeros(1, 2), torch.tensor([[0.0, -torch.inf]]))
    local.settings.drift_tokens = 0
    local.settings.capability_checks = True  # Ignored even for legacy settings.
    assert verify(s, [t], {"winner": 4, "finalists": []}, ["test"], 3, set()) == {}


def test_capture_rejects_different_execution_order():
    from lucid2.modifiers.shared_subspace_steering.engine import capture

    layers = [torch.nn.Sequential(torch.nn.Identity()) for _ in range(2)]

    def forward(rows):
        x = torch.ones(1, 1, 4)
        for i in rows[0]:
            x = layers[i](x)

    local = NS(model=NS(), batch_size=1, get_layers=lambda: layers, get_logits=forward)
    with pytest.raises(ValueError, match="visit order"):
        capture(
            local,
            {i: [l[0]] for i, l in enumerate(layers)},
            [[0, 1], [1, 0]],
            trace=[],
            trace_split=1,
        )
    assert all(not layer._forward_hooks for layer in layers)


def test_unobserved_non_tensor_exit_is_ineligible():
    class Block(torch.nn.Module):
        def forward(self, x):
            return {"hidden": x}

    layer = Block()
    local = NS(get_layers=lambda: [layer], get_logits=lambda rows: layer(torch.ones(1)))
    assert joint.active_paths(local, {0: [layer]}, ["x"]) == {}
    assert not layer._forward_hooks


def test_single_writer_sampling_with_legacy_progress():
    from lucid2.search.convergence import summary
    from lucid2.search.sampler import proposals

    p = {
        "fit": "joint",
        "branches": "attention",
        "writers": [[0, 0]],
        "source": 0,
        "location": 0,
        "rank": 1,
        "modes": False,
        "basis": "local",
        "weighted": False,
    }
    result = next(proposals([p], [], 123))
    assert result["rank"] == 1 and not result["modes"]
    legacy = dict(p)
    del legacy["basis"]
    stats = summary([{"parameters": legacy, "score": 0.5}], None, {})
    assert stats["by_writer_group"] == {"attention": 1}
    assert "by_joint_basis" not in stats


def test_single_live_writer_still_offers_oblique(monkeypatch):
    s = NS(
        local=NS(settings=NS(), batch_size=2),
        writers={0: [object()]},
        x={(0, 0): torch.eye(3)},
        good=[0],
        windows=[(0, [0])],
        eligible=set(),
        injection={},
    )
    monkeypatch.setattr(joint, "active_paths", lambda *args: {(0, 0): 0.5})
    joint.calibrate(s, [0, 1], None)
    assert {p["fit"] for p in locations(s)} == {"regression", "oblique"}
    s.local.settings.joint_writers = False
    joint.calibrate(s, [0, 1], None)
    assert {p["fit"] for p in locations(s)} == {"regression"}


def test_residual_fit_corrects_missing_contrast_and_preserves_plain_projection():
    from lucid2.reporting.techniques import technique_counts
    from lucid2.search.schedule import joint_locations

    g = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    b = torch.tensor([[1.0, 1.0], [1.0, 1.0]])
    x = torch.eye(4)
    s = NS(
        g={0: g, 1: g},
        b={0: b, 1: b},
        x={(0, 0): x, (1, 0): x},
        joint={(0, 0): 1.0, (1, 0): 1.0},
        joint_cache={},
        windows=[(1, [1]), (0, [0, 1]), (1, [0, 1])],
        injection={},
        modes={},
        codec=None,
        writers={0: [], 1: []},
    )
    plain = next(joint_locations(s))
    assert "residual_fit" not in plain
    s.codec = NS(residual_fit=True)
    corrected = next(joint_locations(s))
    assert corrected["source"] == plain["source"] == 1
    assert corrected["residual_fit"] and corrected["writers"] == [[0, 0], [1, 0]]
    weight = torch.tensor([[8.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    a, c, _ = joint.projection(s, 0, 0, weight, plain)
    assert c.count_nonzero() == 0
    a, c, stats = joint.projection(s, 0, 0, weight, corrected)
    change = x @ c.T @ a.T
    assert not change[:2].count_nonzero()
    assert (change[2:, 1] < 0).all() and stats["residual_fit"]
    assert c.norm() <= 0.4 * weight.norm()
    for p, active in [(plain, False), (corrected, True)]:
        counts = technique_counts([{"parameters": p}])
        assert (
            "residual ridge correction" in counts.get("Additional techniques", {})
        ) == active
    s.x[0, 0] = x[:-1]
    with pytest.raises(IneligibleFit, match="aligned"):
        joint.projection(s, 0, 0, weight, corrected)


@pytest.mark.parametrize("fit,basis,retired", [
    ("oblique", "depth", True), ("oblique", "local", False),
    ("joint", "depth", False), ("redirection", None, True),
    ("suppression", None, False),
])
def test_retired_technique_card(fit, basis, retired):
    from lucid2.reporting.cards import s3_card

    row = dict(trial=0, baseline=0., score=1., matches=1, draws=1,
               parameters=dict(fit=fit, basis=basis, writers=[[1, 0]], source=1,
                               rank=1, branches="attention", weighted=False, protection=.5))
    assert ("retired from new searches" in s3_card(row, [])) == retired


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.uint8, torch.int8])
def test_block_scale_must_survive_storage_roundtrip(dtype):
    from lucid2.modifiers.shared_subspace_steering.grid import supported

    old = torch.ones(1, 1, dtype=dtype)
    w = torch.ones(1, 4, dtype=torch.bfloat16)
    target = torch.full((1, 4), 448. * 65536)
    if dtype == torch.int8:
        assert not supported(w, (old, 4))
        with pytest.raises(ValueError, match="scale"):
            deploy(w, target, old, 4, None)
    elif dtype == torch.float16:
        with pytest.raises(ValueError, match="overflow"):
            deploy(w, target, old, 4, None)
    else:
        actual, _ = deploy(w, target, old, 4, None)
        assert torch.equal(actual.float(), target)


def test_block_scale_negative_view_matches_materialized():
    old = torch.ones(2, 2)
    target = torch.arange(8).float().view(2, 4)
    actual = deploy(target, target, (-old)._neg_view(), 2, None)
    expected = deploy(target, target, old, 2, None)
    torch.testing.assert_close(actual, expected)
