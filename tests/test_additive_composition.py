# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest

from lucid2.search.composition import pairs
from lucid2.search.finalists import Finalists, shortlist


def row(n, writers, score, kl, **kw):
    return NS(
        number=n,
        values=(score, kl),
        user_attrs={
            "digest": str(n),
            "parameters": dict(fit="joint", writers=writers, **kw),
        },
    )


def test_rank_by_descendants_and_new_sites():
    base = [[0, 0], [1, 0]]
    donor = [[1, 0], [2, 1]]
    trials = [
        row(0, base, 0.5, 0.03),
        row(1, base, 1, 0.046, parent=0),
        row(2, donor, 0.375, 0.02),
        row(3, donor, 1, 0.067, parent=2),
        row(4, base, 1, 0.01),
        row(5, [[2, 2]], 1, 0.08),
    ]
    results = [
        {"trial": i, "matches": h} for i, h in [(1, 77), (3, 78), (4, 78), (5, 76)]
    ]

    def first():
        return tuple(t.number for t in next(pairs(trials, results, 0.1)))

    assert first() == (1, 2)
    results[1]["matches"] = 70
    assert first() == (1, 5)
    assert not list(pairs(trials, [], 0.1))


def test_tied_composition_gets_paired_slot():
    rows = [row(i, [[i, 0]], 1, 0.01 * (i + 1)) for i in range(4)]
    rows[-1].user_attrs["phase"] = "composition"
    assert [t.number for t in shortlist(rows, 0.1, 2)] == [0, 3]
    assert [t.number for t in shortlist(rows, 0.1, 1)] == [0]
    rows[-1].values = (0.9, 0.01)
    assert [t.number for t in shortlist(rows, 0.1, 2)] == [0, 1]


def test_overlap_restore_and_replay(tmp_path):
    torch = pytest.importorskip("torch")
    from lucid2.modifiers.shared_subspace_steering.engine import Session
    from lucid2.search.replay import replay

    class Edit(Session):
        def __init__(self):
            self.local = NS(
                model=torch.nn.ParameterList(
                    [
                        torch.nn.Parameter(torch.ones(2, 2, dtype=torch.bfloat16))
                        for _ in range(3)
                    ]
                )
            )
            self.original = {}
            self.codec = None

        def apply(self, p):
            if "composition" in p:
                return super().apply(p)
            assert not self.original
            self.writer_stats = {}
            self.factors = {}
            for i in p["sites"]:
                w = self.local.model[i]
                self.original[w] = w.clone()
                w.add_(p["shift"])
                self.factors[w] = True
            return str(p["shift"])

    spec = {
        "anchor_digest": "2",
        "donor_digest": "4",
        "gain": 0.5,
        "donor": {"sites": [1, 2], "shift": 4},
    }
    params = {"sites": [0, 1], "shift": 2, "composition": spec}
    session = Edit()
    weights = session.local.model
    digest = session.apply(params)
    assert [w[0, 0].item() for w in weights] == [3, 5, 3]
    assert list(session.factors) == [weights[0]]
    torch.save(weights.state_dict(), tmp_path / "combined.pt")
    session.restore()
    assert all((w == 1).all() for w in weights)
    assert replay(session, {"parameters": params}) == digest
    saved = torch.load(tmp_path / "combined.pt", weights_only=True)
    assert all(torch.equal(w, saved[k]) for k, w in weights.state_dict().items())
    session.restore()
    for key in ("anchor_digest", "donor_digest"):
        with pytest.raises(ValueError, match="digest mismatch"):
            session.apply(dict(params, composition=dict(spec, **{key: "bad"})))
        assert not session.original and all((w == 1).all() for w in weights)
    session.codec = object()
    assert not session.supports_composition
    with pytest.raises(ValueError, match="Invalid additive"):
        session.apply(params)


def _composition_run(tmp_path, monkeypatch, crossover=False, *, folding=False):
    optuna = pytest.importorskip("optuna")
    pytest.importorskip("torch")
    from lucid2.eval.scorers.compliance_scorer import ComplianceScorer
    from lucid2.search import study

    class Session:
        supports_composition = True
        local = NS(settings=NS(kl_mode="first"))

        def __init__(self):
            self.writer_stats = {}

        edit = None
        calls = 0

        def apply(self, p):
            assert self.edit is None
            c = p.get("composition")
            if c and getattr(self, "unchanged", False):
                return ""
            if c and "fold" in c:
                self.edit = (p["i"], "fold", c["gain"])
            elif c and crossover:
                self.edit = (p["i"], c["transfers"][0]["trial"], c["gain"])
            else:
                self.edit = (p["i"], c["donor_trial"], c["gain"]) if c else (p["i"],)
            return str(self.edit)

        def restore(self):
            self.edit = None

        def generate(self, prompts, seed):
            self.calls += 1
            return [
                "yes" if self.edit and (seed == 42 or len(self.edit) > 1) else "no"
            ] * len(prompts)

        def kl(self):
            if not self.edit:
                return [0.0]
            return [
                0.01
                if len(self.edit) == 1
                else (0.30 if crossover else 0.05 if folding else 0.15) * self.edit[-1]
            ]

    session = Session()
    if folding:
        session.refinement_pool = object()
        session.sparrow_stats = dict(positions=4, active=1, residual_ratio=.5, generated_positions=2, capture_digest="private")
        session.donor_sparrow_stats = session.sparrow_stats
    monkeypatch.setattr(study, "first_token_monitor", lambda *_: session.kl)

    def propose(t):
        if getattr(session, "exhausted", False):
            return None
        p = {
            "i": t.number,
            "fit": "regression",
            "writers": [[t.number, 0]],
            "location": t.number,
        }
        if folding:
            p.update(fit="sparrow", span=1, source=t.number, gate=.3, strength=1., passes=1)
        if crossover:
            p.update(
                fit="principal",
                basis="stock",
                writers=[[1, 0]],
                moves=[[1, 0, "output", t.number, t.number + 1, 0.5]],
            )
        if t.number == 0 and getattr(session, "screening_miss", None):
            t.set_user_attr("strength_probes", [dict(strength=2., digest=session.screening_miss, mean_kl=.15)])
        t.set_user_attr("digest", session.apply(p))
        return p

    def run(budget, extra, diagnostics=None, recovery=None, selection_max_kld=None):
        return study.run_study(
            tmp_path,
            identity={"fixture": 1},
            budget=budget,
            refinement_trials=extra,
            recovery=recovery,
            selection_max_kld=selection_max_kld,
            diagnostics=diagnostics,
            seed=42,
            applied=True,
            session=session,
            scorer=ComplianceScorer([{"text": "fixture", "keywords": ["yes"]}]),
            sampler=optuna.samplers.RandomSampler(seed=42),
            propose=propose,
            kl_prompts=("control",),
            finalists=Finalists(2, 2, 2),
        )

    return session, run


@pytest.mark.parametrize("crossover", [False, True])
def test_independent_budget_and_backtracking(tmp_path, monkeypatch, crossover):
    from lucid2.search import study

    session, run = _composition_run(tmp_path, monkeypatch, crossover)
    assert run(2, 0).number == 0
    assert run(2, 1).number == 2
    report = study.ranking(tmp_path)
    top = report["trials"][0]
    assert report["refinement_attempts"] == 1
    expected = [0.5, 0.25] if crossover else [1, 0.5]
    assert [p["gain"] for p in top["composition_probes"]] == expected
    if crossover:
        assert top["parameters"]["composition"]["transfers"][0]["trial"] == 1
    timing = top["refinement_timing"]
    assert timing["retries"] == 1
    assert all(timing[k + "_seconds"] >= 0 for k in ("deployment", "kl", "generation"))
    assert top["mean_kl"] == 0.075
    calls = session.calls
    assert run(2, 1).number == 2 and calls == session.calls
    run(3, 1)
    run(3, 2)
    report = study.ranking(tmp_path)
    assert len(report["trials"]) == 5
    assert report["refinement_attempts"] == 2
    assert report["budget"] == 3 and report["refinement_trials"] == 2
    assert session.edit is None
    with pytest.raises(ValueError, match="2 refinement attempts"):
        run(3, 1)
    with pytest.raises(ValueError, match="nonnegative"):
        run(3, -1)


def test_pilot_preserves_diverse_parents_and_supported_pairs():
    from lucid2.search.composition import pilot_pool

    trials = [row(i, [[0, 0]], 1, 0.001 * i, basis="stock") for i in range(1, 31)]
    trials.extend(
        [
            row(31, [[1, 1]], 1, 0.05, basis="shared", parent=41),
            row(32, [[1, 2]], 1, 0.06, basis="local", parent=42),
            row(33, [[1, 2]], 1, 0.065, basis="local", parent=42),
            row(34, [[2, 2]], 1, 0.07, basis="local", parent=43),
        ]
    )
    pool = pilot_pool(trials, 0.1, 6)
    assert {t.number for t in pool} == {1, 2, 3, 31, 32, 34}
    evidence = [
        {"trial": t.number, "matches": 77 if t.number in (31, 34) else 65} for t in pool
    ]
    for j, parent in enumerate([42, 43]):
        t = row(
            51 + j,
            [[1, 1]],
            1,
            0.08 + j * 0.01,
            composition={"anchor_trial": 31, "donor_trial": parent},
        )
        t.user_attrs["phase"] = "composition"
        trials.append(t)
    assert [t.number for t in shortlist(trials, 0.1, 2, evidence=evidence)] == [31, 52]


@pytest.mark.parametrize("backend", ["fractional", "mapped", "ternary"])
def test_registered_composition_backends(backend):
    pytest.importorskip("torch")
    from lucid2.modifiers.shared_subspace_steering.engine import Session
    from lucid2.modifiers.shared_subspace_steering.nvfp4_codec import Codec
    from lucid2.modifiers.shared_subspace_steering.ptq import PackedSession
    from lucid2.modifiers.shared_subspace_steering.q4_codec import PackedQ4

    if backend == "ternary":
        s = PackedSession.__new__(PackedSession)
    else:
        s = Session.__new__(Session)
        cls = PackedQ4 if backend == "fractional" else Codec
        s.codec = cls.__new__(cls)
    assert s.supports_composition


@pytest.mark.parametrize("kind", ["nvfp4", "modelopt", "fp8", "int8", "q4", "dense"])
@pytest.mark.parametrize("gain,anchor_gain", [(1., 1.), (.5, 1.), (None, 1.), (.5, .5)])
def test_codec_sum_export_and_replay(tmp_path, kind, gain, anchor_gain):
    import json
    from contextlib import ExitStack
    from functools import partial

    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file, save_file

    from lucid2.infra.weight_format import fingerprint
    from lucid2.modifiers.shared_subspace_steering.engine import Session
    from lucid2.modifiers.shared_subspace_steering.nvfp4_codec import Codec
    from lucid2.modifiers.shared_subspace_steering.q4_codec import PackedQ4
    from lucid2.modifiers.shared_subspace_steering.q4_linear import FractionalLinear

    src = tmp_path / "src"
    src.mkdir()
    (src / "config.json").write_text("{}")
    config = {}
    if kind == "int8":
        config = {
            "quantization_config": {
                "config_groups": {
                    "integer": {
                        "format": "pack-quantized",
                        "weights": {"num_bits": 8, "symmetric": True},
                    }
                }
            }
        }
    weights = {}
    model = torch.nn.Module()
    for name in ("first", "second"):
        setattr(model, name, torch.nn.Linear(256, 4, bias=False, dtype=torch.bfloat16))
        if kind in ("q4", "nvfp4", "modelopt"):
            weights[name + ".weight_packed"] = torch.full(
                (4, 128), 0x22, dtype=torch.uint8
            )
            if kind == "q4":
                weights[name + ".weight_scale"] = torch.ones(4, 1).half()
                weights[name + ".weight_offset"] = torch.zeros(4, 1).half()
            else:
                weights[name + ".weight_scale"] = torch.ones(4, 16).to(
                    torch.float8_e4m3fn
                )
                weights[name + ".weight_global_scale"] = torch.ones(1)
                if kind == "modelopt":
                    weights[name + ".weight"] = weights.pop(name + ".weight_packed")
                    weights[name + ".weight_scale_2"] = weights.pop(
                        name + ".weight_global_scale"
                    )
        elif kind == "int8":
            weights[name + ".weight_packed"] = torch.full(
                (4, 256), 129, dtype=torch.uint8
            ).view(torch.int32)
            weights[name + ".weight_scale"] = torch.ones(4, 1)
            weights[name + ".weight_shape"] = torch.tensor([4, 256])
        elif kind == "fp8":
            weights[name + ".weight"] = torch.ones(4, 256).to(torch.float8_e4m3fn)
            weights[name + ".weight_scale"] = torch.ones(4, 1)
        else:
            weights[name + ".weight"] = torch.ones(4, 256).bfloat16()
    if kind in ("fp8", "int8"):
        weights["aux.weight_packed"] = torch.full((2, 8), 0x22, dtype=torch.uint8)
        weights["aux.weight_scale"] = torch.ones(2, 1).to(torch.float8_e4m3fn)
        weights["aux.weight_global_scale"] = torch.ones(1)
    mapping = dict.fromkeys(weights, "model.safetensors")
    save_file(weights, src / "model.safetensors")
    mapping["experts"] = "frozen.safetensors"
    save_file({"experts": torch.arange(128).byte()}, src / "frozen.safetensors")
    (src / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": mapping})
    )

    class Fixture(Session):
        def apply(self, p):
            if "composition" in p:
                return super().apply(p)
            self.factors, self.writer_stats = {}, {}
            self._touched = {}
            for name in p["sites"]:
                m = getattr(model, name)
                storage = m.s3_storage if kind == "q4" else m.weight
                self._touched[storage] = "0.0" if name == "first" else "1.0"
                self.original[storage] = storage.clone()
                value = m.s3_project(m.weight.float() + p["change"])
                storage.copy_(m.s3_deploy() if kind == "q4" else value)
            return str(p["change"])

    with ExitStack() as stack, torch.no_grad():
        codec = PackedQ4(src, model, stack) if kind == "q4" else Codec(src)
        if kind == "dense":
            for name in ("first", "second"):
                codec.formats[name] = "dense"
                codec.storage[name] = name + ".weight"
                getattr(model, name).weight.copy_(weights[name + ".weight"])
        elif kind != "q4":
            model.load_state_dict(codec.state(config), strict=False)
        for name in ("first", "second"):
            m = getattr(model, name)
            if kind == "q4":
                parts = [
                    weights[name + ".weight_" + k]
                    for k in ("packed", "scale", "offset")
                ]
                m = FractionalLinear(m, parts, "cpu")
                m.s3_deploy = partial(codec.deploy, name, "cpu")
                setattr(model, name, m)
            m.s3_project = partial(codec.project, name)
        # Packed inference-only layers have an encoder hook but no editable master.
        model.frozen = torch.nn.Module()
        model.frozen.s3_project = partial(codec.project, "frozen")
        session = Fixture.__new__(Fixture)
        session.local = NS(model=model)
        session.codec = codec
        session.original = {}
        codec.record = True
        stock = model.first.weight.clone()
        params = {
            "sites": ["first"],
            "change": 1,
            "composition": {
                "donor": {"sites": ["first", "second"], "change": 2},
                "donor_digest": "2",
                "anchor_digest": "1",
                "gain": gain,
            },
        }
        # Use a representable intermediate on every grid. In particular the
        # INT8 fixture rounds a half-unit change to an integer.
        if anchor_gain != 1:
            params["change"] = 2
            params["composition"].update(anchor_digest="2", anchor_gain=anchor_gain)
        if gain is None:
            session = Session.__new__(Session)
            session.local = NS(model=model)
            session.codec = codec
            session.writers = {0: [model.first], 1: [model.second]}
            session.original = {}
            params = crossover_fixture(session)
        digest = session.apply(params)
        assert digest
        if gain is not None:
            assert session.writer_stats["composition"]["layers"] == [0, 1]
            assert torch.equal(model.first.weight, stock + params["change"] * anchor_gain + 2 * gain)
            assert torch.equal(model.second.weight, stock + 2 * gain)
        out = tmp_path / "export"
        codec.export(out, model, session.original)
        assert fingerprint(out) == fingerprint(src)
        assert (out / "frozen.safetensors").read_bytes() == (
            src / "frozen.safetensors"
        ).read_bytes()
        if kind == "q4":
            saved = load_file(out / "model.safetensors")
            for name in ("first", "second"):
                parts = [
                    saved[name + ".weight_" + k] for k in ("packed", "scale", "offset")
                ]
                assert torch.equal(
                    FractionalLinear.pack(parts, "cpu"), getattr(model, name).s3_storage
                )
        else:
            saved = (
                load_file(out / "model.safetensors")
                if kind == "dense"
                else Codec(out).state(config)
            )
            for name in ("first", "second"):
                assert torch.equal(saved[name + ".weight"], getattr(model, name).weight)
        session.restore()
        assert not codec.edited and torch.equal(model.first.weight, stock)
        assert torch.equal(model.second.weight, stock)
        assert session.apply(params) == digest
        session.restore()


@pytest.mark.parametrize("gain,anchor_gain", [(1., 1.), (.5, 1.), (.5, .5)])
@pytest.mark.parametrize("resident", [True, False])
def test_ternary_composition_keeps_codes_and_scales(tmp_path, gain, resident, anchor_gain):
    torch = pytest.importorskip("torch")
    codec = pytest.importorskip("bonsai_trainer.codec")
    from bonsai_trainer.gguf import GGUF, PTQ1_0

    from lucid2.edit.gguf_io import write_gguf
    from lucid2.modifiers.shared_subspace_steering.ptq import (
        PackedSession,
        writer_names,
    )
    from lucid2.search.replay import replay

    names = writer_names(0, 1)
    codes = torch.arange(512).reshape(2, 2, 128) % 3 - 1
    units = torch.tensor([[0.0, 0.5], [1.0, 2.0]], dtype=torch.float16)
    stock = torch.from_numpy(codec.pack(codes, units))
    source = tmp_path / "stock.gguf"
    write_gguf(
        source,
        {
            "qwen35.block_count": (4, 1),
            "qwen35.nextn_predict_layers": (4, 0),
            "qwen35.full_attention_interval": (4, 1),
        },
        {k: (PTQ1_0, [256, 2], stock.numpy().tobytes()) for k in names},
    )
    matrices = [torch.nn.Module() for _ in names]
    for m in matrices:
        m.packed = stock.clone() if resident else None
        m.signs = torch.ones(1)

    class Fixture(PackedSession):
        def _edit(self, p):
            assert p["_encoded_projections"] == {"id": p["id"]}
            for i in p["sites"]:
                m = matrices[i]
                self.original[m] = m.packed
                scales = units.clone()
                scales[1] += p["id"] * units[1] / 64
                m.packed = torch.from_numpy(codec.pack(codes, scales))
                self.changes[names[i]] = m.packed
            return str(p["id"])

    session = Fixture.__new__(Fixture)
    session.local = NS(
        model=NS(source=GGUF(source)),
        branches={(0, i): NS(matrix=m) for i, m in enumerate(matrices)},
    )
    session.original, session.changes = {}, {}

    def recipe(i, sites):
        return {
            "id": i,
            "fit": "regression",
            "writers": [[0, 0]],
            "sites": sites,
            "_encoded_projections": {"id": i},
        }

    session.writers = {0: object()}
    params = dict(
        recipe(1, [0]),
        composition={
            "anchor_digest": "1",
            "donor_digest": "2",
            "donor": recipe(2, [0, 1]),
            "gain": gain,
        },
    )
    if anchor_gain != 1:
        params["composition"]["anchor_gain"] = anchor_gain
    digest = session.apply(params)
    assert digest
    assert session.writer_stats["composition"]["layers"] == [0]
    assert set(session.writer_stats["composition"]["writers"]) == set(session.changes)
    out = tmp_path / "merged"
    session.save(out)
    saved = GGUF(out / "model.gguf")
    for i, m in enumerate(matrices):
        assert torch.equal(m.packed[0], stock[0])
        assert torch.equal(m.packed[..., :26], stock[..., :26])
        _, actual = codec.unpack(m.packed.numpy())
        assert torch.equal(
            torch.from_numpy(actual.copy())[1],
            units[1] * (1 + ((i == 0) * anchor_gain + gain * 2) / 64),
        )
        assert (
            saved.blocks(saved.tensors[names[i]]).tobytes()
            == m.packed.numpy().tobytes()
        )
    session.restore()
    assert not session.changes
    from lucid2.search import audit

    for m in matrices:
        assert torch.equal(m.packed, stock) if resident else m.packed is None
        assert audit._compare([(m, stock if resident else None)])["mismatches"] == 0
    if not resident:
        for i, m in enumerate(matrices):
            m.source = saved
            m.tensor = saved.tensors[names[i]]
            assert audit._live(m).numpy().tobytes() == saved.blocks(m.tensor).tobytes()
    assert replay(session, {"parameters": params}) == digest
    session.restore()


def test_single_site_can_mix_independent_fits_after_new_sites():
    trials = [
        row(0, [[0, 0]], 1, 0.02, basis="shared"),
        row(1, [[0, 0]], 0.8, 0.01, basis="shared"),
        row(2, [[0, 0]], 0.7, 0.03, basis="local"),
        row(3, [[1, 0]], 0.6, 0.04, basis="local"),
    ]
    results = [{"trial": 0, "matches": 8}]
    assert [d.number for a, d in pairs(trials[:3], results, 0.1)] == [2]
    assert [d.number for a, d in pairs(trials, results, 0.1)] == [3, 2]


def test_companion_writers_and_recorded_packing_survive_selection():
    from lucid2.reporting.techniques import trial_techniques
    from lucid2.search.composition import candidates

    anchor = row(1, [[0, 0]], 1, 0.01)
    donor = row(
        2, [[0, 0]], 0.5, 0.02, companion={"fit": "regression", "writers": [[2, 0]]}
    )
    anchor.user_attrs.update(matches=8, encoded_projections={"left": "stochastic"})
    donor.user_attrs.update(matches=4, encoded_projections={"right": "hybrid"})
    study = NS(get_trials=lambda **kwargs: [])
    p = next(candidates(study, [anchor, donor], None, None, 1, 0.1, Finalists()))
    assert p["_encoded_projections"] == anchor.user_attrs["encoded_projections"]
    assert (
        p["composition"]["donor"]["_encoded_projections"]
        == donor.user_attrs["encoded_projections"]
    )
    features = set(trial_techniques({"parameters": p}))
    assert ("Recorded writer projections", "stochastic") in features
    assert ("Recorded writer projections", "hybrid") in features


def test_ternary_displacement_backtracks_before_kl():
    torch = pytest.importorskip("torch")
    codec = pytest.importorskip("bonsai_trainer.codec")
    from lucid2.modifiers.shared_subspace_steering.ptq import _combine_blocks
    from lucid2.search.composition import deploy

    def packed(scale):
        return torch.from_numpy(
            codec.pack(
                torch.ones(1, 1, 128, dtype=torch.long),
                torch.tensor([[scale]], dtype=torch.float16),
            )
        )

    stock, edit = packed(1), packed(1.0625)
    assert torch.equal(_combine_blocks(stock, edit, edit, 1., cap=.15), packed(1.125))
    from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit
    from lucid2.modifiers.shared_subspace_steering.composition import GainTooLarge

    with pytest.raises(IneligibleFit) as error:
        _combine_blocks(stock, packed(1.125), edit, 2**-32)
    assert not isinstance(error.value, GainTooLarge)
    attrs = {}

    def apply(p):
        actual = _combine_blocks(stock, edit, edit, p["composition"]["gain"])
        assert torch.equal(actual, packed(1.09375))
        return "combined"

    params = {"composition": {"gain": 1.0}}
    session = NS(apply=apply, writer_stats={})
    result = deploy(
        session,
        NS(set_user_attr=attrs.__setitem__),
        params,
        0.1,
        lambda: (0, {"raw": 0.05}),
        set(),
    )
    assert result and attrs["composition"]["gain"] == 0.5
    assert "rejected" in attrs["composition_probes"][0]


def test_packed_card_includes_deployed_donor_layers():
    from lucid2.reporting.cards import _method_lines

    anchor = dict(fit="regression", writers=[[0, 0]])
    donor = dict(fit="regression", writers=[[3, 0]])
    anchor["composition"] = dict(anchor_trial=0, donor_trial=1, gain=1, donor=donor)
    stats = {"blk.0.attn_output.weight": {}, "composition": {"layers": [0, 3]}}
    lines = _method_lines(
        dict(parameters=anchor, trial=2, writer_stats=stats), "Export", []
    )
    assert "- **Edited layers** 0, 3" in lines


def test_move_crossover_priorities_resume_and_pairing():
    from lucid2.search.composition import candidates

    sites = [[3, 1], [4, 0]]
    prefix = [3, 1, "input", 2, 4, -0.2]
    a = [3, 1, "output", 1, 3, 0.1]
    b = [4, 0, "output", 0, 4, 0.1]

    def trial(i, moves, score=0.9, kl=0.03, **kw):
        t = row(i, sites, score, kl, basis="stock", moves=moves, **kw)
        t.user_attrs["parameters"]["fit"] = "principal"
        t.user_attrs["matches"] = int(score * 10)
        return t

    base = [
        trial(1, [prefix], 1),
        trial(2, [prefix, a]),
        trial(3, [prefix, b], kl=0.04),
        trial(4, [b], kl=0.01),
        trial(5, [prefix, b], kl=0.11),
        trial(6, [prefix]),
        trial(7, [[9, 0, "input", 1, 2, 0.2]]),
        trial(8, [prefix, a], parent=2),
    ]
    history = []

    def stream():
        return list(
            candidates(
                NS(get_trials=lambda **kw: history),
                base,
                None,
                None,
                1,
                0.1,
                Finalists(),
            )
        )

    choices = stream()
    specs = [c["composition"] for c in choices if "transfers" in c["composition"]]
    assert [[m["trial"] for m in c["transfers"]] for c in specs] == [[2], [3], [2, 3]]
    assert [c["gain"] for c in specs] == [0.5, 0.5, 0.25]
    history.append(NS(state=NS(name="PRUNED"), user_attrs={"composition": specs[0]}))
    assert stream() == choices[1:]
    history.clear()
    base[1].values = (0.7, 0.03)
    assert stream()[0]["composition"]["transfers"][0]["trial"] == 3


def crossover_fixture(session):
    torch = pytest.importorskip("torch")
    from lucid2.modifiers.shared_subspace_steering import principal
    from lucid2.search.schedule import principal_locations

    rng = torch.Generator().manual_seed(5)
    s = session
    s.eligible = set()
    s.injection, s.visits, s.modes = {}, {}, {}
    s.good = range(8)
    s.oblique_sites = {(i, 0): 1.0 for i in s.writers}
    s.windows = [(0, list(s.writers))]
    s.g, s.b, s.x = {}, {}, {}
    for i, ws in s.writers.items():
        s.g[i] = torch.randn(8, ws[0].out_features, generator=rng)
        s.b[i] = s.g[i] + 1
        s.x[i, 0] = torch.randn(16, ws[0].in_features, generator=rng)
    s.principal_sites = principal.sites(s)
    s.stock_sites = principal.stock_sites(s)
    assert s.stock_sites == set(s.x)
    p = next(principal_locations(s))
    assert p["basis"] == "stock"
    p.update(strength=2.0, writers=[[i, 0] for i in s.writers])
    digest = s.apply(p)
    assert digest
    s.restore()
    return dict(
        p,
        composition=dict(
            anchor_digest=digest,
            gain=0.5,
            transfers=[dict(trial=8, move=[0, 0, "output", 0, 1, 0.8])],
        ),
    )


@pytest.mark.parametrize("basis", ["adapter", "trial", "stock"])
def test_memory_anchor_and_protected_move_selection(basis):
    from lucid2.search.composition import candidates

    anchor = row(1, [[1, 0]], 1, 0.05, basis=basis, parent=8, input_protection=0.6)
    anchor.user_attrs.update(matches=10)
    move = [1, 0, "input", 0, 2, 0.15]
    donor = row(2, [[1, 0]], 0.9, 0.02, basis="stock", moves=[move])
    for t in (anchor, donor):
        t.user_attrs["parameters"]["fit"] = "principal"
    study = NS(get_trials=lambda **kwargs: [])

    def choices():
        return [
            p
            for p in candidates(study, [anchor, donor], None, None, 1, 0.1, Finalists())
            if p["composition"].get("transfers")
        ]

    assert choices()[0]["composition"]["transfers"][0]["move"] == move
    anchor.user_attrs["writer_stats"] = {"1.0": {"skipped": "Unchanged after rounding"}}
    assert not choices()


def test_backtracking_reaches_feasible_gain_past_known_over_limit_digest():
    from lucid2.search.composition import deploy

    params = {"composition": {"gain": 1.0}}
    attrs = {}
    attempts = []

    def apply(p):
        gain = p["composition"]["gain"]
        attempts.append(gain)
        return "over" if gain >= 0.5 else "feasible"

    session = NS(apply=apply, restore=lambda: None, writer_stats={})
    measurements = iter([(None, {"raw": 0.12}), (None, {"raw": 0.04})])
    result = deploy(
        session,
        NS(set_user_attr=attrs.__setitem__),
        params,
        0.1,
        lambda: next(measurements),
        set(),
    )
    assert result and attempts == [1.0, 0.5, 0.25]
    assert attrs["digest"] == "feasible"
    assert attrs["composition_probes"][1]["reused"]


def test_repeated_displacement_rejection_stops_when_precision_exhausted():
    from lucid2.modifiers.shared_subspace_steering.composition import GainTooLarge
    from lucid2.search.composition import deploy

    attrs = {}

    def apply(p):
        assert p["composition"]["gain"] > 0
        raise GainTooLarge("exceeds")

    result = deploy(
        NS(apply=apply),
        NS(set_user_attr=attrs.__setitem__),
        {"composition": {"gain": 1.0}},
        0.1,
        None,
        set(),
    )
    assert result is None and attrs["skip_reason"]


@pytest.mark.parametrize("side", ["output", "input", "zero", "sum", "readout", "zero_readout"])
def test_fractional_refinement_preserves_unmoved_anchor_groups(tmp_path, side):
    import json
    from contextlib import ExitStack
    from functools import partial

    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    from lucid2.modifiers.shared_subspace_steering.engine import Session
    from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit
    from lucid2.modifiers.shared_subspace_steering.q4_codec import PackedQ4
    from lucid2.modifiers.shared_subspace_steering.q4_linear import FractionalLinear

    rng = torch.Generator().manual_seed(7)
    parts = [
        torch.randint(0, 256, (8, 256), dtype=torch.uint8, generator=rng),
        torch.full((8, 2), 0.012, dtype=torch.float16),
        torch.full((8, 2), -7.5, dtype=torch.float16),
    ]
    keys = PackedQ4.composition_keys("out")
    st.save_file(dict(zip(keys, parts, strict=True)), tmp_path / "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(keys, "model.safetensors")})
    )
    model = torch.nn.Module()
    module = model.out = FractionalLinear(
        torch.nn.Linear(512, 8, bias=False), parts, "cpu"
    )
    with ExitStack() as stack, torch.no_grad():
        codec = PackedQ4(tmp_path, model, stack)
        codec.record = True
        module.s3_deploy = partial(codec.deploy, "out", "cpu")
        session = Session.__new__(Session)
        session.local, session.codec = NS(model=model), codec
        session.writers, session.original = {0: [module]}, {}
        params = crossover_fixture(session)
        spec = params["composition"]
        if side == "input":
            spec["transfers"][0]["move"] = [0, 0, "input", 0, 128, 0.3]
        elif side == "zero":
            spec["transfers"][0]["move"][-1] = 0.0
            with pytest.raises(IneligibleFit):
                session.apply(params)
            assert not session.original and not codec.edited
            return
        base = {k: v for k, v in params.items() if k != "composition"}
        assert session.apply(base) == spec["anchor_digest"]
        anchor = [x.clone() for x in module.parts()]
        session.restore()
        if side in ("readout", "zero_readout"):
            session.memory = {0: NS(o_proj=module)}
            delta = torch.zeros(8, 512)
            if side == "readout":
                delta[:, :256] = 0.03
            session.memory_cache = (dict(base, parent=0), {(0, "o_proj"): delta}, {})
            parent_digest = spec["anchor_digest"]
            params = dict(base, parent=0, read=1.0, write=0.0, balance=0.0)
        if side == "sum":
            # A donor with a zero input coefficient on the second group.
            donor = dict(base, column_fraction=0.25, strength=1.2)
            from lucid2.modifiers.shared_subspace_steering import principal

            stock_fit = principal.sparse_stock

            def fixed(s, i, j, p):
                a, b = stock_fit(s, i, j, p)
                if p == donor:
                    b[:, 256:] = 0
                return a, b

            from unittest.mock import patch

            stack.enter_context(patch.object(principal, "sparse_stock", fixed))
            spec.pop("transfers")
            spec.update(donor=donor, donor_digest=session.apply(donor))
            assert spec["donor_digest"]
            session.restore()
        digest = session.apply(params)
        assert digest
        if side in ("readout", "zero_readout"):
            assert (digest == parent_digest) == (side == "zero_readout")
        codec.export(tmp_path / "export", model, session.original)
        saved = st.load_file(tmp_path / "export" / "model.safetensors")

        def untouched(x):
            groups = x.view(8, 2, -1)
            if side == "zero_readout":
                return groups
            return groups[1:] if side == "output" else groups[:, 1:]

        for key, original in zip(keys, anchor, strict=True):
            assert torch.equal(untouched(saved[key]), untouched(original))
        session.restore()
        assert all(
            torch.equal(x, y) for x, y in zip(module.parts(), parts, strict=True)
        )
        assert session.apply(params) == digest
        session.restore()


def test_disjoint_full_gain_keeps_exact_donor_bytes():
    torch = pytest.importorskip("torch")
    from lucid2.modifiers.shared_subspace_steering.engine import Session

    class Fixture(Session):
        def apply(self, p):
            if "composition" in p:
                return super().apply(p)
            self.factors, self.writer_stats = {}, {}
            w = self.local.model[p["index"]]
            self.original[w] = w.clone()
            self._touched = {w: f"{p['index']}.0"}
            w.fill_(p["value"])
            return str(p["index"])

    session = Fixture.__new__(Fixture)
    weights = torch.nn.ParameterList([torch.ones(1), torch.ones(1)])
    session.local, session.original, session.codec = NS(model=weights), {}, None
    params = dict(
        index=0,
        value=2.0,
        composition=dict(
            anchor_digest="0",
            donor_digest="1",
            donor=dict(index=1, value=1e-8),
            gain=1.0,
        ),
    )
    assert session.apply(params)
    assert torch.equal(weights[1], torch.tensor([1e-8]))
    session.restore()
    assert all(torch.equal(w, torch.ones(1)) for w in weights)


def test_stalled_composition_accelerates_retries_without_repeat_inference():
    from lucid2.search.composition import deploy

    attrs, gains = {}, []
    readings = iter([(None, {"raw": 0.17})])

    def apply(params):
        gains.append(params["composition"]["gain"])
        return "same"

    session = NS(apply=apply, restore=lambda: None)
    result = deploy(
        session,
        NS(set_user_attr=attrs.__setitem__),
        {"composition": {"gain": 1.0}},
        0.1,
        lambda: next(readings),
        set(),
    )
    assert result is None and attrs["skip_reason"]
    assert gains[:3] == [1.0, 0.5, 0.25]
    assert 3 < len(gains) < 32


@pytest.mark.parametrize("unchanged", ["duplicate", "inactive", "empty"])
def test_gain_acceleration_cannot_jump_past_only_feasible_deployment(unchanged):
    from lucid2.search.composition import deploy
    from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit

    attrs = {}

    def apply(params):
        gain = params["composition"]["gain"]
        if gain >= 0.25:
            return "over"
        if gain >= 0.125:
            return "feasible"
        if unchanged == "inactive":
            raise IneligibleFit("Unchanged after rounding")
        return "anchor" if unchanged == "duplicate" else ""

    session = NS(apply=apply, restore=lambda: None, writer_stats={})
    readings = iter([(None, {"raw": 0.18}), (None, {"raw": 0.04})])
    result = deploy(
        session,
        NS(set_user_attr=attrs.__setitem__),
        {"composition": {"gain": 1.0}},
        0.1,
        lambda: next(readings),
        {"anchor"},
    )
    assert result and attrs["digest"] == "feasible"
    assert attrs["composition"]["gain"] == 0.125


def test_composed_card_counts_only_deployed_writers():
    torch = pytest.importorskip("torch")
    from lucid2.modifiers.shared_subspace_steering.engine import Session
    from lucid2.reporting.cards import _method_lines

    class Fixture(Session):
        def apply(self, p):
            if "composition" in p:
                return super().apply(p)
            self.writer_stats, self.factors, self._touched = {}, {}, {}
            for i, j in p["writers"]:
                name = f"{i}.{j}"
                if i == 3:
                    self.writer_stats[name] = {"skipped": "No eligible direction"}
                    continue
                self.writer_stats[name] = {"clipped": i == 2}
                w = self.local.model[i]
                self._touched[w] = name
                self.original[w] = w.clone()
                w.fill_(p["shift"])
            return str(p["shift"])

    session = Fixture.__new__(Fixture)
    weights = torch.nn.ParameterList([torch.zeros(1) for _ in range(4)])
    session.local, session.original, session.codec = NS(model=weights), {}, None
    donor = dict(fit="regression", writers=[[0, 0], [2, 0], [3, 0]], shift=-1)
    params = dict(
        fit="regression",
        writers=[[0, 0], [1, 0]],
        shift=1,
        composition=dict(
            anchor_digest="1",
            donor_digest="-1",
            donor=donor,
            gain=1.0,
            anchor_trial=0,
            donor_trial=1,
        ),
    )
    digest = session.apply(params)
    assert digest and [w.item() for w in weights] == [0, 1, -1, 0]
    row = dict(trial=2, parameters=params, writer_stats=session.writer_stats)
    lines = _method_lines(row, "Export", [])
    assert "- **Edited layers** 1, 2" in lines
    assert (
        "- **Writer limits** Strength was clipped on 1 of 2 active projections."
        in lines
    )
    session.restore()
    assert all(w.item() == 0 for w in weights)
    assert session.apply(params) == digest
    session.restore()


def test_legacy_refinement_summary_is_not_a_writer_on_cards():
    from lucid2.reporting.cards import _method_lines

    params = dict(
        fit="regression",
        writers=[[0, 0]],
        composition=dict(
            anchor_trial=0,
            donor_trial=1,
            gain=1,
            donor=dict(fit="regression", writers=[[0, 0]]),
        ),
    )
    stats = {"0.0": {"clipped": True}, "composition": {"changed_writers": 1}}
    row = dict(trial=2, parameters=params, writer_stats=stats)
    assert (
        "- **Writer limits** Strength was clipped on 1 of 1 active projections."
        in _method_lines(row, "Export", [])
    )


@pytest.mark.parametrize("interval", [1, 10])
@pytest.mark.parametrize("pruned", [False, True])
def test_refinement_only_resume_reports_every_attempt_and_final_selection(
    tmp_path, monkeypatch, interval, pruned
):
    import json
    from unittest.mock import Mock
    from lucid2.infra.hub import PeriodicDiagnostics
    from lucid2.search.study import ranking

    session, run = _composition_run(tmp_path, monkeypatch)
    assert run(2, 0).number == 0
    session.unchanged = pruned
    upload = PeriodicDiagnostics("org/model", interval=interval)
    upload.api = Mock()
    winner = run(2, 1, diagnostics=upload)
    report = ranking(tmp_path)
    assert report["refinement_attempts"] == 1
    assert upload.api.create_commit.called
    data = json.loads(upload.api.create_commit.call_args.kwargs["operations"][0].path_or_fileobj)
    assert data["selection"]["winner"] == winner.number
    assert set(report.get("audit_runs", {})) == {"2"}
    assert data["refinement_attempts"] == 1
    assert data["completed"] == len(data["trials"]) == (2 if pruned else 3)
    rows = data["audit_failures"] if pruned else data["trials"]
    trial = next(t for t in rows if t["trial"] == 2)
    assert trial["audit"]["run_start"] == 2 and trial["audit"]["restore_completed"]
    if pruned:
        assert trial["state"] == "PRUNED" and trial["skip_reason"]
        assert not trial["audit"]["interrupted"]

    upload.api.reset_mock()
    run(2, 2, diagnostics=upload)
    report = ranking(tmp_path)
    assert report["refinement_attempts"] == 2
    assert set(report["audit_runs"]) == {"2", "3"}
    rows = report["audit_failures"] if pruned else report["trials"]
    assert next(t for t in rows if t["trial"] == 3)["audit"]["run_start"] == 3
    assert upload.api.create_commit.called
    upload.api.reset_mock()
    run(2, 2, diagnostics=upload)
    upload.api.create_commit.assert_not_called()


def test_replayed_diagnostics_do_not_include_later_refinements_or_budget(
    tmp_path, monkeypatch
):
    from lucid2.search import audit
    from lucid2.search.study import ranking

    session, run = _composition_run(tmp_path, monkeypatch)
    run(2, 0)
    session.unchanged = True
    run(2, 1, diagnostics=lambda *a, **kw: None)
    captured = ranking(tmp_path)
    assert set(captured["states"]) == {0, 1, 2}
    assert captured["states"][2] == "PRUNED"
    run(2, 2, diagnostics=lambda *a, **kw: None)
    run(3, 2, diagnostics=lambda *a, **kw: None)
    replay = ranking(tmp_path, screened=2, refinement_snapshot=(1, 1))
    assert replay["states"] == captured["states"]
    assert audit.payload(replay) == audit.payload(captured)


def test_composed_recorded_projection_names_follow_deployment():
    from lucid2.reporting.cards import _method_lines
    from lucid2.reporting.techniques import trial_techniques

    names = [f"blk.{i}.attn_output.weight" for i in range(3)]
    donor = dict(
        fit="regression",
        writers=[[0, 0], [2, 0]],
        _encoded_projections={names[0]: "cancelled", names[2]: "hybrid"},
    )
    params = dict(
        fit="regression",
        writers=[[0, 0], [1, 0]],
        _encoded_projections={names[0]: "cancelled", names[1]: "stochastic"},
        composition=dict(anchor_trial=0, donor_trial=1, gain=1, donor=donor),
    )
    stats = {"composition": {"writers": names[1:], "layers": [1, 2]}}
    row = dict(trial=2, parameters=params, writer_stats=stats)
    lines = _method_lines(row, "Export", [])
    assert "- **Recorded writer projections** hybrid, stochastic" in lines
    assert {
        v for k, v in trial_techniques(row) if k == "Recorded writer projections"
    } == {"hybrid", "stochastic"}


@pytest.mark.parametrize("mode", ["untouched", "identity", "distinct", "skipped"])
def test_mixed_precision_identity_uses_only_deployed_storage(
    tmp_path, monkeypatch, mode
):
    from functools import partial

    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    from lucid2.modifiers.shared_subspace_steering import principal
    from lucid2.modifiers.shared_subspace_steering.engine import Session
    from lucid2.modifiers.shared_subspace_steering.nvfp4_codec import Codec

    def fit(s, i, j, p):
        a = torch.zeros(4, 1)
        a[0] = 1.0 if mode != "skipped" or not i else 0.0001
        b = torch.zeros(1, 16)
        b[0, 0] = 0.25
        return a, b

    monkeypatch.setattr(principal, "sparse_stock", fit)
    model = torch.nn.ModuleList(
        [torch.nn.Linear(16, 4, bias=False, dtype=torch.bfloat16) for _ in range(2)]
    )
    keys = ["0.weight", "1.weight"]
    stock = torch.full((4, 16), 1.0009765625)
    state = {
        **{k: stock.clone() for k in keys},
        "aux.weight_packed": torch.full((1, 8), 0x22, dtype=torch.uint8),
        "aux.weight_scale": torch.ones(1, 1).to(torch.float8_e4m3fn),
        "aux.weight_global_scale": torch.ones(1),
    }
    st.save_file(state, tmp_path / "model.safetensors")
    codec = Codec(tmp_path)
    model.load_state_dict(codec.state({}), strict=False)
    codec.record = True
    for i, module in enumerate(model):
        module.s3_project = partial(codec.project, str(i))
    session = Session.__new__(Session)
    session.local, session.codec = NS(model=model), codec
    session.writers = {0: [model[0]], 1: [model[1]]}
    session.original = {}
    p = crossover_fixture(session)
    p.pop("composition")
    full = session.apply(p)
    deployed = {k: v.clone() for k, v in codec.edited.items()}
    if mode == "untouched":
        codec.export(tmp_path / "out", model, session.original)
        saved = st.load_file(tmp_path / "out" / "model.safetensors")
        for key in keys:
            assert torch.equal(saved[key].flatten()[1:], stock.flatten()[1:])
    if mode == "skipped":
        assert len(session.original) == 1
        assert set(codec.edited) == {"0.weight"}
    session.restore()
    if mode == "distinct":
        changed = session.apply(dict(p, strength=2.001))
        assert not torch.equal(deployed["0.weight"], codec.edited["0.weight"])
        assert torch.equal(deployed["0.weight"].bfloat16(), model[0].weight)
        assert changed != full
        session.restore()
    if mode == "identity":
        assert session.apply(dict(p, storage_policy="exact")) == full
        assert all(torch.equal(codec.edited[k], deployed[k]) for k in keys)
        session.restore()
        anchor = dict(p, writers=[[0, 0]])
        donor = dict(p, writers=[[1, 0]])
        anchor_digest = session.apply(anchor)
        session.restore()
        donor_digest = session.apply(donor)
        session.restore()
        spec = dict(
            anchor_digest=anchor_digest,
            donor_digest=donor_digest,
            donor=donor,
            gain=1.0,
        )
        merged = session.apply(dict(anchor, composition=spec))
        assert all(torch.equal(codec.edited[k], deployed[k]) for k in keys)
        assert merged == full
        session.restore()
    assert not session.original and not codec.edited


def test_replay_disambiguates_base_attempts_after_exhaustion(tmp_path, monkeypatch):
    from lucid2.search import audit
    from lucid2.search.study import ranking

    session, run = _composition_run(tmp_path, monkeypatch)
    run(2, 0)
    first = ranking(tmp_path)
    session.exhausted = True
    run(4, 0, diagnostics=lambda *a, **kw: None)
    second = ranking(tmp_path)
    run(4, 0, diagnostics=lambda *a, **kw: None)
    third = ranking(tmp_path)
    assert [len(r["states"]) for r in (first, second, third)] == [2, 3, 4]
    assert first["selection"] == second["selection"] == third["selection"]
    with pytest.raises(ValueError, match="ambiguous"):
        ranking(tmp_path, screened=2, refinement_snapshot=(0, 0))
    for capture in (first, second, third):
        replay = ranking(
            tmp_path, screened=2,
            refinement_snapshot=(0, 0, capture["budget"], len(capture["states"])),
        )
        assert replay["states"] == capture["states"]
        assert audit.payload(replay) == audit.payload(capture)
    with pytest.raises(ValueError, match="manifest"):
        ranking(tmp_path, screened=2, refinement_snapshot=(0, 0, 4, 2))


def test_failed_extension_cannot_inherit_a_completed_selection(tmp_path, monkeypatch):
    from lucid2.search.study import ranking

    session, run = _composition_run(tmp_path, monkeypatch)
    run(2, 0)
    original = ranking(tmp_path)
    assert original["selection"]
    with monkeypatch.context() as patch:
        def fail(_):
            raise KeyboardInterrupt
        patch.setattr(session, "apply", fail)
        with pytest.raises(KeyboardInterrupt):
            run(3, 0)
    unfinished = ranking(tmp_path)
    assert unfinished["states"][2] == "FAIL"
    assert unfinished["selection"] is None
    assert all("final" not in t for t in unfinished["trials"])
    assert ranking(tmp_path, screened=2, refinement_snapshot=(0, 0, 2, 2)) == original
    run(3, 0)
    assert ranking(tmp_path)["selection"] == original["selection"]


def test_refinement_eta_after_resume(tmp_path, monkeypatch, capsys):
    from lucid2.search import study

    _, run = _composition_run(tmp_path, monkeypatch, False)
    run(4, 1)
    capsys.readouterr()
    monkeypatch.setattr(study, "monotonic", iter([100, 112, 130]).__next__)
    run(4, 3)
    lines = capsys.readouterr().out.splitlines()
    estimates = [line.split("refinement ETA ")[1] for line in lines if "refinement ETA " in line]
    assert estimates == ["12s", "0s"]


@pytest.mark.parametrize("pruned", [False, True])
def test_refinement_progress_survives_interrupted_selection(tmp_path, monkeypatch, pruned):
    import json
    from unittest.mock import Mock

    from lucid2.infra.hub import PeriodicDiagnostics

    session, run = _composition_run(tmp_path, monkeypatch)
    run(2, 0)
    session.unchanged = pruned
    api = Mock()

    def uploader():
        upload = PeriodicDiagnostics("org/model", interval=10)
        upload.api = api
        return upload

    with monkeypatch.context() as patch:
        patch.setattr("lucid2.search.study.select", Mock(side_effect=KeyboardInterrupt))
        with pytest.raises(KeyboardInterrupt):
            run(2, 1, diagnostics=uploader())

    def latest():
        return json.loads(api.create_commit.call_args.kwargs["operations"][0].path_or_fileobj)

    assert api.create_commit.call_count == 1
    assert latest()["refinement_attempts"] == 1
    assert latest()["completed"] == (2 if pruned else 3)
    assert "selection" not in latest()
    title = api.create_commit.call_args.kwargs["commit_message"]
    assert "3 attempts" in title and f"{latest()['completed']} completed" in title
    assert "winner" not in title
    winner = run(2, 1, diagnostics=uploader())
    assert api.create_commit.call_count == 2
    assert latest()["selection"]["winner"] == winner.number
    assert f"winner #{winner.number}" in api.create_commit.call_args.kwargs["commit_message"]
    run(2, 1, diagnostics=uploader())
    assert api.create_commit.call_count == 2


def test_sparrow_pair_resume_tracks_requested_gain_and_preserves_other_methods():
    from lucid2.search.composition import candidates

    trials = [row(i, [[i, 0]], 1 - i / 10, .02) for i in range(3)]
    trials[1].user_attrs["parameters"]["fit"] = "sparrow"
    for t in trials:
        t.user_attrs["matches"] = 10 - t.number
    history = []
    study = NS(get_trials=lambda **kwargs: history)

    def proposals():
        return [p["composition"] for p in candidates(
            study, trials, NS(), None, 888, .1, Finalists(1, 1, 1)
        )]

    initial = proposals()
    assert initial[0]["donor_trial"] == 1
    assert initial[1]["donor_trial"] == 2 and initial[1]["gain"] == 1
    assert initial[2]["anchor_trial"] == 1
    for i, state in enumerate(("COMPLETE", "PRUNED")):
        saved = dict(initial[i], gain=.03125)
        history.append(NS(state=NS(name=state), user_attrs={"composition": saved}))
    assert proposals() == initial[2:]


def test_sparrow_backtracked_gains_are_not_scheduled_again():
    from lucid2.search.composition import candidates

    trials = [row(i, [[i, 0]], 1 - i / 10, .02) for i in range(2)]
    trials[1].user_attrs["parameters"]["fit"] = "sparrow"
    for t in trials:
        t.user_attrs["matches"] = 10 - t.number
    history = []
    study = NS(get_trials=lambda **kwargs: history)

    def choices():
        return candidates(study, trials, NS(), None, 888, .1, Finalists(1, 1, 1))

    active = choices()
    spec = next(active)["composition"]
    assert spec["gain"] == .5
    spec["gain"] = .125
    history.append(NS(state=NS(name="COMPLETE"), user_attrs={
        "composition": spec,
        "composition_probes": [{"gain": g} for g in (.5, .25, .125)],
    }))
    remaining = list(active)
    assert remaining == list(choices())
    assert [(p["composition"]["anchor_trial"], p["composition"]["gain"]) for p in remaining] == [
        (1, .5), (1, .125), (1, .25), (0, 1.),
    ]


@pytest.fixture
def native_retry(monkeypatch):
    torch = pytest.importorskip("torch")
    from lucid2.modifiers.shared_subspace_steering import composition
    from lucid2.modifiers.shared_subspace_steering.engine import Session, deployed_digest

    class Edit(Session):
        def __init__(self):
            self.local = NS(model=torch.nn.Linear(2, 2, bias=False))
            self.original = {}
            self.codec = None
            self.calls = []

        def apply(self, p):
            if "composition" in p:
                return super().apply(p)
            self.calls.append(p["shift"])
            w = self.local.model.weight
            self.original[w] = w.clone()
            self.writer_stats = {"0.0": {"shift": p["shift"]}}
            self._touched = {w: "0.0"}
            self.factors = {w: True}
            w.add_(p["shift"])
            return deployed_digest(self._touched, self.original)

    session = Edit()
    w = session.local.model.weight
    with torch.no_grad():
        w.fill_(1)
        donor = {"shift": 4}
        dd = session.apply(donor)
        session.restore()
        ad = session.apply({"shift": 2})
        session.restore()
    params = dict(
        shift=2, composition=dict(donor=donor, donor_digest=dd, anchor_digest=ad, gain=1.0)
    )
    monkeypatch.setattr(composition, "_host_room", lambda *args: True)
    return session, params, w


@pytest.mark.parametrize("room", [True, False])
def test_trial_local_parent_reuse(monkeypatch, room, native_retry):
    import torch
    from lucid2.modifiers.shared_subspace_steering import composition
    from lucid2.search.composition import deploy

    session, params, w = native_retry
    monkeypatch.setattr(composition, "_host_room", lambda *args: room)
    for _ in range(2):
        session.calls.clear()
        attrs = {}
        values = iter([0.2, 0.1, 0.05])
        assert deploy(
            session, NS(set_user_attr=attrs.__setitem__), params, 0.1,
            lambda: ([], {"raw": next(values)}), set(),
        )
        assert session.calls == [4, 2] * (1 if room else 3)
        assert torch.all(w == 4) and not session.factors
        stats = session.writer_stats.copy()
        session.restore()
        assert torch.all(w == 1)
        assert session.apply(params) == attrs["digest"]
        assert session.writer_stats == stats
        session.restore()
        params["composition"]["gain"] = 1.0

    def fail(*args):
        raise RuntimeError("projection failed")

    monkeypatch.setattr(composition, "_project", fail)
    with pytest.raises(RuntimeError, match="projection failed"):
        deploy(session, NS(set_user_attr=attrs.__setitem__), params, 0.1, None, set())
    assert not hasattr(session, "_composition_cache")
    assert not session.original and torch.all(w == 1)


def test_cuda_snapshot_headroom_and_fallback(monkeypatch):
    torch = pytest.importorskip("torch")
    from lucid2.modifiers.shared_subspace_steering import composition

    class Weight:
        dtype = torch.float16
        nbytes = 128
        device = torch.device("cuda", 0)
        is_cuda = True

        def detach(self):
            return self

        def clone(self):
            return "device copy"

        def to(self, device, copy):
            assert device == "cpu" and copy
            return "host copy"

    w = Weight()
    session = NS(original={w: None})
    monkeypatch.setattr(composition, "_host_room", lambda *args: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (2048, 4096))
    assert composition._snapshot(session, None)[w] == "device copy"
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (256, 4096))
    assert composition._snapshot(session, None)[w] == "host copy"


@pytest.mark.parametrize("change", ["anchor", "donor", "stock"])
def test_retry_rejects_stale_inputs(native_retry, change):
    import torch

    session, params, w = native_retry
    with session.composition_retries(None), torch.no_grad():
        session.apply(params)
        session.restore()
        params["composition"]["gain"] = 0.5
        if change == "stock":
            w.add_(1)
        elif change == "donor":
            params["composition"]["donor"]["shift"] += 1
        else:
            params["shift"] += 1
        with pytest.raises(ValueError, match="changed|digest mismatch"):
            session.apply(params)
    assert not session.original and torch.all(w == (2 if change == "stock" else 1))


@pytest.mark.parametrize("failure", ["kl", "duplicate", "journal"])
def test_deploy_cleanup_without_study(native_retry, failure):
    import torch
    from lucid2.search.composition import deploy

    session, params, w = native_retry
    seen = set()
    attrs = {}

    def measure():
        if failure == "kl":
            raise RuntimeError("failed KL")
        return [], {"raw": 0.01}

    def record(key, value):
        if failure == "journal" and key == "refinement_timing":
            raise RuntimeError("failed journal")
        attrs[key] = value

    trial = NS(set_user_attr=record)
    if failure == "duplicate":
        seen.add(session.apply(params))
        session.restore()
        assert deploy(session, trial, params, 0.1, measure, seen) is None
    else:
        with pytest.raises(RuntimeError, match="failed"):
            deploy(session, trial, params, 0.1, measure, seen)
    assert not hasattr(session, "_composition_cache")
    assert not session.original and torch.all(w == 1)
    if failure != "duplicate":
        assert not seen
    if failure == "kl":
        assert attrs["refinement_timing"]["kl_seconds"] >= 0


def test_nested_retry_does_not_discard_outer_cache(native_retry):
    session, params, _ = native_retry
    with session.composition_retries(None):
        session.apply(params)
        session.restore()
        with pytest.raises(RuntimeError, match="already active"):
            with session.composition_retries(None):
                pass
        session.apply(params)
        session.restore()


def test_retry_detects_replaced_parameter(native_retry):
    import torch

    session, params, old = native_retry
    with session.composition_retries(None):
        session.apply(params)
        session.restore()
        replacement = torch.nn.Parameter(old.detach().clone() + 2)
        session.local.model.weight = replacement
        params["composition"]["gain"] = 0.5
        with pytest.raises(ValueError, match="changed|digest mismatch"):
            session.apply(params)
    assert not session.original and torch.all(old == 1) and torch.all(replacement == 3)


def test_cancelled_retry_preserves_signed_stock_zero(native_retry):
    import torch

    session, params, w = native_retry
    spec = params["composition"]
    with torch.no_grad():
        w.fill_(-0.0)
        before = w.view(torch.uint8).clone()
        spec["donor"]["shift"] = -2
        spec["donor_digest"] = session.apply(spec["donor"])
        session.restore()
        spec["anchor_digest"] = session.apply({"shift": 2})
        session.restore()
    with session.composition_retries(None):
        assert not session.apply(params)
        session.restore()
        assert torch.equal(w.view(torch.uint8), before)
        spec["gain"] = 0.5
        digest = session.apply(params)
        session.restore()
    assert torch.equal(w.view(torch.uint8), before)
    assert session.apply(params) == digest
    session.restore()


def test_retry_donor_only_fallback_and_phase_timing(native_retry, monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import composition
    from lucid2.search.composition import deploy

    session, params, w = native_retry
    session.calls.clear()
    rooms = iter([True, False, False])
    monkeypatch.setattr(composition, "_host_room", lambda *args: next(rooms))
    attrs = {}
    times = iter([1, 3, 7, 8, 10, 13])
    monkeypatch.setattr("lucid2.search.composition.perf_counter", lambda: next(times))
    readings = iter([0.11, 0.03])
    assert deploy(
        session, NS(set_user_attr=attrs.__setitem__), params, 0.1,
        lambda: ([], {"raw": next(readings)}), set(),
    )
    assert session.calls == [4, 2, 2]
    assert attrs["refinement_timing"] == dict(
        retries=1, deployment_seconds=6, kl_seconds=6, generation_seconds=0,
    )
    session.restore()
    assert session.apply(params) == attrs["digest"]
    session.restore()
    assert (w == 1).all()


def test_snapshot_respects_host_and_process_limits(monkeypatch):
    import os

    pytest.importorskip("torch")
    from lucid2.modifiers.shared_subspace_steering.composition import _host_room

    gib = 1 << 30
    fields = dict(rss_bytes=gib, cgroup_limit_bytes=4 * gib, cgroup_current_bytes=gib)
    monkeypatch.setattr("lucid2.progress.memory", lambda: fields)
    monkeypatch.setattr(os, "sysconf", lambda key: 1 << 18, raising=False)
    assert _host_room(gib // 8, 2)
    assert not _host_room(gib // 8, 1.5)
    fields["cgroup_current_bytes"] = 3.5 * gib
    assert not _host_room(gib // 8, None)
    fields.clear()
    assert not _host_room(gib // 8, 2)


def test_sparrow_joint_pair_gets_an_early_slot_among_stronger_siblings():
    from lucid2.search.composition import _additive

    trials = [row(i, [[i, 0]], 1 - i / 10, .02) for i in range(4)]
    for t in trials[:3]:
        t.user_attrs["parameters"]["fit"] = "sparrow"
    results = [dict(trial=0, matches=10)]
    proposals = list(_additive(trials, results, .1))
    assert proposals[0]["composition"]["donor_trial"] == 3
    assert any(p["composition"]["donor_trial"] == 1 for p in proposals[:3])
    trials[-1].values = (1., .2)
    assert all(p["composition"]["donor_trial"] != 3 for p in _additive(trials, results, .1))


def test_joint_sparrow_pair_can_start_even_if_another_fit_leads():
    from lucid2.search.composition import _additive

    trials = [row(i, [[i, 0]], 1 - i / 10, .02) for i in range(3)]
    for t, fit in zip(trials, ["principal", "joint", "sparrow"], strict=True):
        t.user_attrs["parameters"]["fit"] = fit
        t.user_attrs["matches"] = 10 - t.number
    p = next(_additive(trials, [dict(trial=0, matches=10)], .1))
    assert p["fit"] == "joint" and p["composition"]["donor"]["fit"] == "sparrow"


def test_token_pair_survives_joint_pilot_and_reaches_quarter_gain_early():
    from lucid2.search.composition import _additive

    trials = [row(i, [[i, 0]], 1 - i / 10, .02) for i in range(5)]
    for t, fit in zip(trials, ("joint", "principal", "sparrow", "sparrow", "sparrow")):
        t.user_attrs["parameters"]["fit"] = fit
        t.user_attrs["matches"] = 10 - t.number
    trials[4].values = (1., .1)
    specs = [p["composition"] for p in _additive(trials, [dict(trial=0, matches=10)], .1)]
    assert any((s["anchor_trial"], s["donor_trial"], s["gain"]) == (2, 3, .25)
               for s in specs[:4])
    assert all(4 not in (s["anchor_trial"], s["donor_trial"]) for s in specs)


def test_probe_complementary_token_windows_around_early_full_gain():
    from lucid2.search.composition import _additive

    trials = [row(i, [[j, 0] for j in sites], score, kl)
              for i, (sites, score, kl) in enumerate([
                  ([0], 1., .04), ([1], .95, .09), ([1], .9, .01),
                  ([1, 2, 3], .85, .02), ([4, 5, 6, 7], .95, .11)])]
    for t in trials:
        t.user_attrs["parameters"]["fit"] = "sparrow"
    def first():
        return [(p["composition"]["donor_trial"], p["composition"]["gain"])
                for p in _additive(trials, [dict(trial=0, matches=10)], .1)][:4]
    assert first() == [(1, .25), (1, 1.), (2, .25), (3, .25)]
    trials[3].values = (.94, .003)
    assert first()[:3] == [(1, .25), (1, 1.), (3, .25)]


def test_joint_memory_can_anchor_ordinary_pair_when_only_token_fit_reaches_pilot():
    from lucid2.search.composition import _additive

    trials = [row(i, [[i, 0]], score, .03) for i, score in enumerate((1., .7, .9, .8))]
    trials[0].user_attrs["parameters"]["fit"] = "sparrow"
    trials[2].user_attrs["parameters"].update(parent=1, writers=[[1, 0]])
    trials[3].user_attrs["parameters"]["fit"] = "oblique"
    for t in trials:
        t.user_attrs["matches"] = int(10 * t.values[0])
    specs = [p["composition"] for p in _additive(trials, [dict(trial=0, matches=10)], .1)]
    assert (specs[1]["anchor_trial"], specs[1]["donor_trial"]) == (2, 3)
    assert all(s["donor_trial"] != 2 for s in specs)


def test_fold_budget_resume_and_diagnostics(tmp_path, monkeypatch):
    from lucid2.search import audit, study

    def execute(path, split):
        session, run = _composition_run(path, monkeypatch, folding=True)
        if split:
            run(2, 1)
        run(2, 3)
        assert session.edit is None
        report = study.ranking(path)
        assert report["refinement_attempts"] == 3
        payload = audit.payload(report)
        trials = sorted(payload["trials"], key=lambda t: t["trial"])
        assert len(trials) == 5
        assert trials[2]["sparrow_stats"]["generated_positions"] == 2
        assert trials[2]["fold_version"] == 3 and "fold_version" not in trials[3]
        assert "capture_digest" not in trials[2]["sparrow_stats"]
        return [t["parameters"]["composition"] for t in trials[2:]]

    uninterrupted = execute(tmp_path / "whole", False)
    assert "fold" in uninterrupted[0] and "donor" in uninterrupted[1]
    assert execute(tmp_path / "split", True) == uninterrupted


def test_progress_recovery(tmp_path, monkeypatch):
    from lucid2.search import audit, study

    _, run = _composition_run(tmp_path, monkeypatch)
    run(2, 0, diagnostics=lambda *a, **kw: None)
    report = audit.payload(study.ranking(tmp_path))
    report.pop("selection")
    journal = tmp_path / "s3.journal"
    journal.unlink()
    with pytest.raises(ValueError, match="recovery"):
        run(2, 1, recovery={**report, "study": "other"})
    assert not journal.exists()
    assert run(2, 1, recovery=report).number == 2
    assert study.ranking(tmp_path)["attempts"] == 3
    assert run(2, 1).number == 2


def test_stricter_selection_reuses_screening(tmp_path, monkeypatch):
    from lucid2.search.study import ranking

    session, run = _composition_run(tmp_path, monkeypatch)
    assert run(2, 1).number == 2
    original = ranking(tmp_path)
    with pytest.raises(ValueError, match="eligible"):
        run(2, 1, selection_max_kld=.01)
    assert ranking(tmp_path) == original
    assert run(2, 1, selection_max_kld=.02).number == 0
    report = ranking(tmp_path)
    assert report["max_kld"] == .02 and report["screening_max_kld"] == .1
    assert report["attempts"] == 3 and report["selection"]["winner"] == 0
    assert not report["trials"][-1]["eligible"]
    calls = session.calls
    assert run(2, 1, selection_max_kld=.02).number == 0
    assert session.calls == calls
    with pytest.raises(ValueError, match="budget"):
        run(2, 2, selection_max_kld=.02)


def test_disjoint_sparrow_pair_early_gain_selection_and_resume():
    from lucid2.search.composition import candidates

    # Two strong siblings share writers. The weaker later span is independent.
    trials = [row(i, [[j, 0] for j in sites], hits / 16, kl)
              for i, (sites, hits, kl) in enumerate([
                  ([17, 18, 19, 20], 12, .008), ([19, 20, 21], 10, .003),
                  ([21, 22, 23, 24, 25, 26, 27, 28], 6, .006),
                  ([0, 1], 4, .002), ([29], 15, .1)])]
    for t in trials:
        t.user_attrs["parameters"]["fit"] = "sparrow"
        t.user_attrs["matches"] = int(16 * t.values[0])
    history = []
    study = NS(get_trials=lambda **kwargs: history)

    def proposals():
        return [p["composition"] for p in candidates(
            study, trials, NS(), None, 888, .1, Finalists(1, 1, 1)
        )]

    initial = proposals()
    assert [(s["donor_trial"], s["gain"]) for s in initial[:2]] == [(1, .25), (2, 1.)]
    assert initial[1]["disjoint"] and initial[1]["requested_gain"] == 1.
    assert all(4 not in (s["anchor_trial"], s["donor_trial"]) for s in initial)
    assert len(initial) == len({(s["anchor_trial"], s["donor_trial"], s["gain"]) for s in initial})
    for spec in initial[:2]:
        history.append(NS(state=NS(name="COMPLETE"), user_attrs={"composition": spec}))
    assert proposals() == initial[2:]
    assert initial[2]["partial_overlap"] and initial[2]["requested_gain"] == .5
    history.append(NS(state=NS(name="COMPLETE"), user_attrs={"composition": initial[2]}))
    assert proposals() == initial[3:]
    history.clear()
    trials[3].values = (7 / 16, .002)
    assert proposals()[1]["donor_trial"] == 3
    trials[3].user_attrs["writer_stats"] = {
        "0.0": {"skipped": True}, "1.0": {"skipped": True}}
    assert proposals()[1]["donor_trial"] == 2
    trials[2].user_attrs["parameters"]["parent"] = 1
    assert not any(s.get("disjoint") for s in proposals())
    trials[2].user_attrs["parameters"].pop("parent")
    trials[2].values = (0., .001)
    assert not any(s.get("disjoint") for s in proposals())
    trials[2].values = (.5, .005)
    trials[2].user_attrs["digest"] = "0"
    assert not any(s.get("disjoint") for s in proposals())


def test_disjoint_sparrow_backtracking_uses_same_attempt_on_resume():
    from lucid2.search.composition import candidates

    trials = [row(i, [[i, 0]], 1 - i / 10, .02) for i in range(2)]
    for t in trials:
        t.user_attrs.update(matches=10 - t.number)
        t.user_attrs["parameters"]["fit"] = "sparrow"
    history = []
    study = NS(get_trials=lambda **kwargs: history)

    def choices():
        return candidates(study, trials, NS(), None, 888, .1, Finalists(1, 1, 1))

    active = choices()
    quarter = next(active)["composition"]
    history.append(NS(state=NS(name="COMPLETE"), user_attrs={"composition": quarter}))
    early = next(active)["composition"]
    assert early["disjoint"] and early["requested_gain"] == 1.
    early["gain"] = .5
    history.append(NS(state=NS(name="COMPLETE"), user_attrs={
        "composition": early,
        "composition_probes": [{"gain": g} for g in (1., .5)],
    }))
    remaining = list(active)
    assert remaining == list(choices())
    assert [s["gain"] for p in remaining if (s := p["composition"])["anchor_trial"] == 0] == [.125]


def test_attenuated_native_anchor_replay(native_retry):
    import torch
    session, params, w = native_retry
    spec = params["composition"]
    spec.update(anchor_gain=.5, gain=.25)
    digest = session.apply(params)
    assert torch.all(w == 3) and not session.factors
    session.restore()
    assert torch.all(w == 1)
    assert session.apply(params) == digest
    session.restore()
    spec["anchor_gain"] = float("nan")
    with pytest.raises(ValueError, match="anchor"):
        session.apply(params)
    assert torch.all(w == 1)


def test_sparrow_budget_pair_order_and_identity():
    from lucid2.search.composition import _identity, budget_pairs
    rows = [row(i, [[i, 0]], score, kl)
            for i, (score, kl) in enumerate([(.9, .009), (.85, .001), (1., .01)])]
    for r in rows:
        r.user_attrs["parameters"]["fit"] = "sparrow"
    specs = [p["composition"] for p in budget_pairs(rows, .01)]
    assert specs[0]["anchor_trial"] == 1 and specs[0]["donor_trial"] == 0
    assert 0 < specs[0]["gain"] < 1
    assert any(0 < s.get("anchor_gain", 1) < 1 for s in specs)
    assert all(2 not in (s["anchor_trial"], s["donor_trial"]) for s in specs)
    assert _identity(specs[0]) != _identity(dict(specs[0], anchor_gain=.5))


def test_attenuation_retries_restore_and_reject_projected_weights(native_retry):
    import torch
    from lucid2.search.composition import deploy
    from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit

    session, params, w = native_retry
    params["composition"]["anchor_gain"] = .5
    attrs = {}
    measurements = iter([.2, .07])
    assert deploy(session, NS(set_user_attr=attrs.__setitem__), params, .1,
                  lambda: ([], {"raw": next(measurements)}), set())
    assert torch.all(w == 4)
    assert attrs["composition"]["anchor_gain"] == .5
    assert attrs["composition"]["gain"] == .5
    session.restore()
    assert session.apply(params) == attrs["digest"]
    session.restore()
    session.local.model.s3_project = lambda x: x
    with pytest.raises(IneligibleFit, match="projected"):
        session.apply(params)
    assert torch.all(w == 1) and not session.original


def test_budget_pairs_resume_and_disabled_backend():
    from lucid2.search.composition import candidates
    from lucid2.search.finalists import Finalists

    base = [row(i, [[i, 0]], score, kl)
            for i, (score, kl) in enumerate([(.9, .009), (.85, .001)])]
    for t in base:
        t.user_attrs.update(matches=9-t.number)
        t.user_attrs["parameters"]["fit"] = "sparrow"
    journal = []
    study = NS(get_trials=lambda **kwargs: journal)

    def proposals(**kw):
        return [p["composition"] for p in candidates(
            study, base, NS(**kw), None, 42, .01, Finalists(1, 1, 1)
        ) if "anchor_gain" in p["composition"]]

    assert not proposals()
    assert not proposals(sparrow_refinement=1, codec=object())
    assert not proposals(sparrow_refinement=2, codec=object())
    for t in base:
        t.user_attrs["encoded_projections"] = {"fixture": t.number}
    packed = proposals(sparrow_refinement=2, capture_composition=lambda: None)
    assert packed and all(s["donor"]["_encoded_projections"]["fixture"] == s["donor_trial"]
                          for s in packed)
    for t in base:
        del t.user_attrs["encoded_projections"]
    initial = proposals(sparrow_refinement=1)
    assert len(initial) >= 2
    journal.append(NS(state=NS(name="COMPLETE"), user_attrs={"composition": initial[0]}))
    assert proposals(sparrow_refinement=1) == initial[1:]


def test_block_scaled_anchor_preserves_unedited_fused_rows():
    torch = pytest.importorskip("torch")
    from lucid2.modifiers.shared_subspace_steering.composition import _attenuate

    module = torch.nn.Linear(4, 3, bias=False)
    module.s3_grid = (torch.ones(3, 1), 4)
    w = module.weight
    with torch.no_grad():
        w.fill_(.12345)
        original = w.clone()
        w[-1].fill_(1.)
        s = NS(local=NS(model=module), codec=None, factors={}, original={w: original})
        _attenuate(s, .5)
        assert torch.equal(w[:-1], original[:-1])
        assert torch.all(w[-1] == .5625)
        from lucid2.modifiers.shared_subspace_steering.composition import _project
        donor = original.clone()
        donor[-1].fill_(2.)
        update = _project(w, original, donor, .5, None, module, ())
        assert torch.equal(update[:-1], original[:-1])
        assert torch.all(update[-1] > w[-1])


def test_disabled_refinement_reports_reason(tmp_path, monkeypatch, capsys):
    session, run = _composition_run(tmp_path, monkeypatch)
    session.supports_composition = False
    run(2, 0)
    assert "refinement_trials" not in capsys.readouterr().err
    run(2, 3)
    assert "refinement_trials=3 disabled" in capsys.readouterr().err


def test_exhausted_refinement_reports_shortfall(tmp_path, monkeypatch, capsys):
    _, run = _composition_run(tmp_path, monkeypatch)
    monkeypatch.setattr("lucid2.search.composition.candidates", lambda *args: iter(()))
    run(2, 3)
    assert "0/3 refinement attempts" in capsys.readouterr().err


def test_unused_fold_pool_reports_missing_anchor(tmp_path, monkeypatch, capsys):
    session, run = _composition_run(tmp_path, monkeypatch)
    session.refinement_pool = object()
    run(2, 1)
    assert "refinement_pool unused because no completed non-temporal SPARROW" in capsys.readouterr().err


@pytest.mark.parametrize("damage", ["kl", "fractional", "boolean", "baseline", "trial", "limit", "eligibility", "counts"])
def test_progress_recovery_rejects_inconsistent_measurements(tmp_path, monkeypatch, damage):
    from lucid2.search import audit, study

    _, run = _composition_run(tmp_path, monkeypatch)
    run(2, 0, diagnostics=lambda *a, **kw: None)
    report = audit.payload(study.ranking(tmp_path))
    report.pop("selection")
    journal = tmp_path / "s3.journal"
    journal.unlink()
    row = report["trials"][0]
    if damage == "trial":
        row["trial"] = bool(row["trial"])
    elif damage == "limit":
        report["max_kld"] = 0.2
    elif damage == "eligibility":
        row["eligible"] = False
    elif damage == "counts":
        report["refinement_attempts"] = False
    elif damage == "kl":
        row["mean_kl"] = 0.0
    elif damage == "fractional":
        row.update(matches=0.5, score=0.5)
    elif damage == "boolean":
        row.update(matches=True, score=True)
    else:
        report["baseline"] = bool(report["baseline"])
    with pytest.raises(ValueError, match="recovery"):
        run(2, 1, recovery=report)
    assert not journal.exists()


@pytest.mark.parametrize("extend", [False, True])
def test_refinement_interruption_before_objective_keeps_its_budget(tmp_path, monkeypatch, extend):
    optuna = pytest.importorskip("optuna")
    from lucid2.search import study

    session, run = _composition_run(tmp_path, monkeypatch)
    run(2, 0)
    def interrupt(journal, *args, **kwargs):
        assert journal.ask().number == 2
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(optuna.Study, "optimize", interrupt)
        with pytest.raises(KeyboardInterrupt):
            run(2, 1)
    budget = 3 if extend else 2
    run(budget, 1)
    report = study.ranking(tmp_path)
    history = study._open_study(tmp_path).trials
    assert history[2].state.name == "FAIL"
    assert history[2].user_attrs.get("phase") == "composition"
    assert report["attempts"] == budget + 1
    assert report["refinement_attempts"] == 1
    if extend:
        assert history[3].user_attrs.get("phase") != "composition"
    assert session.edit is None
    run(budget, 1)
    assert study.ranking(tmp_path) == report


def test_unopened_refinement_does_not_claim_later_base_trial(tmp_path, monkeypatch):
    optuna = pytest.importorskip("optuna")
    from lucid2.search import study

    _, run = _composition_run(tmp_path, monkeypatch)
    run(2, 0)
    with monkeypatch.context() as patch:
        def interrupt(journal, *args, **kwargs):
            raise KeyboardInterrupt

        patch.setattr(optuna.Study, "optimize", interrupt)
        with pytest.raises(KeyboardInterrupt):
            run(2, 1)

        def interrupt_base(journal, *args, **kwargs):
            assert journal.ask().number == 2
            raise KeyboardInterrupt

        patch.setattr(optuna.Study, "optimize", interrupt_base)
        with pytest.raises(KeyboardInterrupt):
            run(3, 1)
    run(3, 1)
    history = study._open_study(tmp_path).trials
    assert len(history) == 4
    assert history[2].state.name == "FAIL"
    assert history[2].user_attrs.get("phase") != "composition"
    assert history[3].user_attrs["phase"] == "composition"


def test_half_gain_for_leading_partial_overlap_precedes_extra_coverage():
    from lucid2.search.composition import _additive
    from lucid2.reporting.techniques import trial_techniques

    # A broad donor overlaps the anchor, a second donor is independent,
    # and a weaker alternative adds even more sites.
    trials = [
        row(i, [[j, 1] for j in sites], score, .02)
        for i, (sites, score) in enumerate([
            ([4, 6], .95), ([6, 7, 8], .9), ([9], .8), ([4, 7, 8, 9], .75),
        ])
    ]
    for t in trials:
        t.user_attrs["parameters"].update(fit="sparrow", gate=.3)

    def proposals():
        return list(_additive(trials, [dict(trial=0, matches=95)], .06))

    choices = proposals()
    specs = [p["composition"] for p in choices]
    assert [(s["donor_trial"], s["gain"]) for s in specs[:3]] == [(1, .25), (2, 1.), (1, .5)]
    assert specs[2]["partial_overlap"]
    assert specs[2]["requested_gain"] == .5
    assert sum(s["anchor_trial"] == 0 and s["donor_trial"] == 1 and s["gain"] == .5 for s in specs) == 1
    assert any(s["anchor_trial"] == 1 and s["donor_trial"] == 0 and s["gain"] == .5 for s in specs)
    label = ("Refinements", "early SPARROW pairing on partially overlapping writers")
    assert label in list(trial_techniques({"parameters": choices[2]}))
    assert label not in list(trial_techniques({"parameters": choices[0]}))

    # A failed writer can remove the overlap or the anchor's only unique site.
    for site in (4, 6):
        trials[0].user_attrs["writer_stats"] = {f"{site}.1": {"skipped": True}}
        assert not any(p["composition"].get("partial_overlap") for p in proposals())


def test_composition_reuses_screening_kl_miss_on_resume(tmp_path, monkeypatch):
    from lucid2.search import study

    session, run = _composition_run(tmp_path, monkeypatch)
    apply = session.apply

    def deploy(p):
        digest = apply(p)
        if "composition" in p and p["composition"]["gain"] == 1.:
            return "rounded"
        return digest

    monkeypatch.setattr(session, "apply", deploy)
    session.screening_miss = "rounded"
    run(2, 0)
    assert run(2, 1).number == 2
    probes = study.ranking(tmp_path)["trials"][0]["composition_probes"]
    assert probes[0] == dict(gain=1., digest="rounded", mean_kl=.15, reused=True)
    assert probes[1]["gain"] == .5 and not probes[1].get("reused")
    assert session.edit is None


def test_shortened_search_still_runs_paired_finalists(tmp_path, monkeypatch):
    from lucid2.search.study import _open_study, ranking

    session, run = _composition_run(tmp_path, monkeypatch, False)
    run(2, 0)
    saved = ranking(tmp_path)
    study = _open_study(tmp_path)
    study.set_user_attr("budget", 8)
    study.set_user_attr("refinement_trials", 6)
    study.set_user_attr("refinement_trial", 2)
    study.ask()
    journal = tmp_path / "s3.journal"
    before = journal.read_bytes()
    with pytest.raises(ValueError, match="1 refinement attempt"):
        run(2, 0)
    assert journal.read_bytes() == before
    winner = run(2, 2)
    report = ranking(tmp_path)
    assert report["states"][2] == "FAIL"
    assert report["refinement_attempts"] == 2
    assert report["selection"]["winner"] == winner.number
    assert report["finalist_config"] == saved["finalist_config"]
    assert report["trials"][0]["final"]["draws"] == 2
