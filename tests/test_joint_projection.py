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
    plans = [p for p in locations(sess) if p["fit"] == "joint"]
    assert {p["branches"] for p in plans[:5]} == {
        "all",
        "attention",
        "feed_forward",
        "shared",
        "routed",
    }
    assert max(len(p["writers"]) for p in plans) == 9
    assert {p["basis"] for p in plans} == {"local", "shared"}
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

        def draw(self, *args):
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


def test_execution_window_uses_order_and_modes():
    eye = torch.eye(4)
    trace = [(i, torch.zeros(4), eye[j]) for j, i in enumerate([0, 1, 1, 2])]
    s = NS(trace=trace, mode_traces={"high": trace})
    p = dict(start=1.0, width=0.5, modes=True, basis="depth")
    pairs, meta = joint.depth_vectors(s, p)
    assert len(pairs) == 4 and torch.equal(pairs[0][1], eye[2])
    assert meta == dict(visit_start=2, visit_stop=4, mode_cosine=1.0)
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
    p = dict(
        basis="local",
        strength=4.0,
        attenuation=0.5,
        rank=1,
        modes=False,
        weighted=False,
        protection=0.0,
    )
    assert joint.projection(s, 0, 0, torch.eye(2), p)[2]["applied"] == 2.0
    s.visits.clear()
    assert joint.projection(s, 0, 0, torch.eye(2), p)[2]["applied"] == 4.0


def test_strength_expansion_follows_eligible_leader():
    from lucid2.search.sampler import strength_range

    a = NS(value=0.9, user_attrs=dict(mean_kl=0.01, parameters=dict(strength=1.9)))
    b = NS(value=0.5, user_attrs=dict(mean_kl=0.01, parameters=dict(strength=0.7)))
    assert strength_range([a, b], 0.1).high == 3.8
    assert strength_range([a, b], 0.005).high == 2
    b.value = 1.0
    assert strength_range([a, b], 0.1).high == 2


def test_encoding_damage_breaks_window_ties():
    from lucid2.search.sampler import stream_windows

    a = dict(fit="joint", branches="attention", writers=[[0, 0]], source=0, location=0)
    b = dict(a, writers=[[1, 0]], location=1)
    trial = NS(
        value=0.5,
        user_attrs=dict(
            parameters=dict(a, source=2),
            writer_stats={"0.0": {"encoding_noise_ratio": 2.0}},
        ),
    )
    assert next(stream_windows([a, b], [trial], 1)) == b
    trial.user_attrs["writer_stats"] = {}
    assert next(stream_windows([a, b], [trial], 1)) == a


def test_single_row_batches_probe_both_calibration_groups(monkeypatch):
    calls = []

    class Local:
        settings = NS()
        batch_size = 1
        tokenizer = NS(chat_template="reasoning_effort")
        template_options = {}
        cache = {}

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


def test_teacher_preserves_padding_and_predicts_every_token():
    from lucid2.search.verification import teacher, UnsupportedTrace

    class Model(torch.nn.Module):
        def forward(self, input_ids, attention_mask, logits_to_keep, use_cache):
            assert input_ids.tolist() == [[0, 1, 2, 3]]
            assert attention_mask.tolist() == [[0, 1, 1, 1]]
            assert logits_to_keep == 2 and not use_cache
            return NS(logits=torch.ones(1, 2, 6))

    batch = dict(
        input_ids=torch.tensor([[0, 1, 2]]), attention_mask=torch.tensor([[0, 1, 1]])
    )
    local = NS(batch=lambda rows: batch, model=Model())
    assert teacher(local, "test", torch.tensor([3, 4])).shape == (2, 6)
    batch["pixel_values"] = None
    with pytest.raises(UnsupportedTrace):
        teacher(local, "test", torch.tensor([3, 4]))


def test_single_branch_per_layer_has_no_weight_coordinate():
    from lucid2.search.sampler import space_for, stream_space

    p = dict(fit="joint", writers=[[1, 0], [2, 0]])
    space = space_for("joint", 3)
    assert "weighted" not in stream_space(space, p)
    p["writers"].append([1, 1])
    assert "weighted" in stream_space(space, p)


def test_agreement_ignores_zero_contrast_visits():
    zero, axis = torch.eye(2)[0] * 0, torch.eye(2)[1]
    session = NS(trace=[(0, zero, zero), (1, zero, axis), (2, zero, -axis)])
    params = dict(width=1.0, start=0.0, modes=False, basis="agreement")
    pairs, _ = joint.depth_vectors(session, params)
    assert len(pairs) == 1 and torch.equal(pairs[0][1], axis)
    session.trace = session.trace[:1]
    with pytest.raises(IneligibleFit):
        joint.depth_vectors(session, params)


def test_joint_card_describes_reference_separately_from_extraction():
    from lucid2.reporting.cards import s3_card

    row = dict(
        trial=0,
        baseline=0.0,
        score=1.0,
        matches=1,
        draws=1,
        calibration_modes=["high"],
        parameters=dict(
            fit="joint",
            basis="depth",
            branches="attention",
            source=2,
            weighted=False,
            rank=2,
            protection=0.4,
            attenuation=0.5,
            modes=False,
            writers=[[1, 0]],
        ),
        writer_stats={
            "1.0": dict(
                visit_start=4, visit_stop=8, encoding_noise_ratio=0.12, mode_cosine=None
            )
        },
    )
    card = s3_card(row, [])
    assert "Calibration visits** 5–8" in card
    assert "Source layer" not in card
    assert "Reference layer** 2" in card
    assert "Extra calibration modes" not in card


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
