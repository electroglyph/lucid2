from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")

from lucid2.modifiers.shared_subspace_steering import principal
from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit


def test_separate_row_scaling_and_rank_one():
    gen = torch.Generator().manual_seed(32)
    weight = torch.randn(128, 97, generator=gen)
    shift = torch.randn(128, 1, generator=gen) @ torch.randn(1, 97, generator=gen)
    radial = torch.randn(128, 1, generator=gen) * 0.13 * weight
    u, c = principal.extract(weight, shift + radial)
    torch.testing.assert_close(u @ c, shift, atol=1e-5, rtol=1e-5)
    assert torch.equal(principal.extract(weight, shift + radial)[0], u)
    assert u.shape == (128, 1) and c.shape == (1, 97)
    for bad in (shift * 0, radial):
        with pytest.raises(IneligibleFit, match="direction"):
            principal.extract(weight, bad)
    with pytest.raises(ValueError, match="finite"):
        principal.extract(weight, shift * float("nan"))
    with pytest.raises(ValueError, match="shape"):
        principal.extract(weight, shift[:, :-1])


def sample():
    from lucid2.modifiers.shared_subspace_steering.engine import Session, inventory

    rng = torch.Generator().manual_seed(721)
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList()
    for branch, name in (("self_attn", "o_proj"), ("linear_attn", "out_proj")):
        layer = torch.nn.Module()
        part = torch.nn.Module()
        writer = torch.nn.Linear(9, 6, bias=False).requires_grad_(False)
        writer.weight.copy_(torch.randn(6, 9, generator=rng))
        part.add_module(name, writer)
        layer.add_module(branch, part)
        model.layers.append(layer)
    s = Session.__new__(Session)
    s.local = NS(model=model)
    s.writers = inventory(model.layers)
    s.original, s.joint_cache, s.codec = {}, {}, None
    s.injection, s.visits, s.modes, s.eligible = {}, {}, {}, set()
    s.oblique = True
    s.windows = [(1, [0, 1]), (0, [0]), (1, [1])]
    s.joint = s.oblique_sites = {(i, 0): 1.0 for i in s.writers}
    s.x = {k: torch.randn(8, 9, generator=rng) for k in s.joint}
    s.g = {i: torch.randn(4, 6, generator=rng) for i in s.writers}
    s.b = {i: s.g[i] + torch.eye(6)[i] for i in s.writers}
    s.good = range(4)
    s.principal_sites = principal.sites(s)
    s.principal_factors = {}
    return s


def adapter(folder, session, *, invalid=False):
    import json

    from safetensors.torch import save_file

    folder.mkdir()
    rng = torch.Generator().manual_seed(144)
    factors = {}
    for name, m in session.local.model.named_modules():
        if type(m) is not torch.nn.Linear:
            continue
        path = "base_model.model." + name
        factors[path + ".lora_B.weight"] = torch.randn(6, 3, generator=rng)
        factors[path + ".lora_A.weight"] = torch.randn(3, 9, generator=rng)
    cfg = {"peft_type": "LORA", "r": 3, "lora_alpha": 1.5, "use_dora": invalid}
    (folder / "adapter_config.json").write_text(json.dumps(cfg))
    save_file(factors, folder / "adapter_model.safetensors")
    return factors


def test_adapter_startup_optimizer_replay_and_export(tmp_path):
    import optuna

    from lucid2.infra import principal as source
    from lucid2.infra.lora import export_lora
    from lucid2.search import sampler, schedule
    from lucid2.search.balance import Observation

    session = sample()
    original = [w.clone() for w in session.local.model.parameters()]
    data = adapter(tmp_path / "source", session)
    work = tmp_path / "work"
    key = source.attach(session, work, tmp_path / "source")
    plan = list(schedule.locations(session))
    assert plan[0]["fit"] == "principal"
    choices = [p for p in plan if p["fit"] == "principal"]
    assert any(p["basis"] == "stock" for p in choices)
    choices = [p for p in choices if p["basis"] == "adapter"]
    assert len(choices) == 3
    schedule_fn = schedule.scheduler(session, None, 444, max_kld=0.1)
    trial = optuna.create_study(directions=["maximize", "minimize"]).ask()
    params = schedule_fn(trial)
    assert params == plan[0] == next(sampler.proposals(choices, [], 444))
    assert params["writers"] == [[0, 0], [1, 0]]
    for (name, w), old in zip(session.local.model.named_parameters(), original):
        prefix = "base_model.model." + name.removesuffix(".weight")
        d = data[prefix + ".lora_B.weight"] @ data[prefix + ".lora_A.weight"]
        u, c = principal.extract(old, d * 0.5)
        torch.testing.assert_close(w, torch.addmm(old, u, c), atol=0, rtol=0)
    assert export_lora(session, tmp_path / "export") == {"rank": 1, "modules": 2}
    session.restore()
    assert all(
        torch.equal(w, v) for w, v in zip(session.local.model.parameters(), original)
    )
    restored = sample()
    source.attach(restored, work, expected=key)
    assert restored.apply(params) == trial.user_attrs["digest"]
    restored.restore()
    t = Observation(0, {"parameters": params, "mean_kl": 0.04}, 0.75, 0.3)
    draw = next(sampler.proposals(choices, [t], 444, parallel=True, max_kld=0.1))
    assert set(draw) == set(params) and draw["strength"] != 1
    assert restored.apply(draw) != trial.user_attrs["digest"]
    restored.restore()
    (work / source.filename(key)).write_bytes(b"broken")
    with pytest.raises(ValueError, match="digest"):
        source.attach(restored, work, expected=key)


def test_principal_native_starts_from_measured_source_and_restores_on_failure(
    monkeypatch,
):
    from lucid2.search import schedule
    from lucid2.search.balance import Observation

    s = sample()
    params = next(p for p in schedule.locations(s) if p["fit"] == "oblique")
    stock = [w.clone() for w in s.local.model.parameters()]
    digest = s.apply(params)
    assert digest
    original = [w.clone() for w in s.local.model.parameters()]
    s.restore()
    obs = Observation(
        2, {"parameters": params, "mean_kl": 0.07, "digest": digest}, 0.75, 0.5
    )
    (candidate,) = schedule.principal_trials(s, [obs], 0)
    assert candidate["template"] == params
    assert not s.principal_factors
    d = s.apply(candidate)
    assert d and d != digest
    for old, edited, w in zip(stock, original, s.local.model.parameters()):
        u, c = principal.extract(old, edited - old)
        torch.testing.assert_close(w, torch.addmm(old, u, c), atol=0, rtol=0)
    s.restore()
    assert s.apply(candidate) == d
    s.restore()
    with pytest.raises(ValueError, match="source trial digest"):
        s.apply(dict(candidate, template_digest="invalid"))
    assert not s.original and not s.factors
    assert all(torch.equal(w, v) for w, v in zip(s.local.model.parameters(), stock))

    for version in (None, 1, True, 2.0):
        invalid = dict(candidate, refit_version=version)
        if version is None:
            del invalid["refit_version"]
        with pytest.raises(ValueError, match="principal source trial"):
            s.apply(invalid)
        assert not s.original and not s.factors
        assert all(torch.equal(w, v) for w, v in zip(s.local.model.parameters(), stock))

    project = principal.projection

    def fail_second(session, i, *args):
        if i == 1:
            raise RuntimeError("second writer")
        return project(session, i, *args)

    monkeypatch.setattr(principal, "projection", fail_second)
    with pytest.raises(RuntimeError, match="second writer"):
        s.apply(candidate)
    assert not s.original and not s.factors
    assert all(torch.equal(w, v) for w, v in zip(s.local.model.parameters(), stock))


def test_native_source_rewards_and_skips():
    from lucid2.search.balance import Observation
    from lucid2.search.schedule import principal_trials

    s = sample()

    def seen(i, score, kl, fit="joint", rank=2, **extra):
        p = dict(fit=fit, writers=[[0, 0]], **extra)
        return Observation(
            i,
            {
                "parameters": p,
                "digest": str(i),
                "mean_kl": kl,
                "writer_stats": {"0.0": {"rank": rank}},
            },
            score,
            0.5,
        )

    good, other = seen(1, 0.875, 0.088), seen(2, 0.75, 0.04)

    def selected(*rows):
        return [item["template_digest"] for item in principal_trials(s, rows, 3)]

    assert selected(good, other) == ["1"]
    assert selected(good, seen(2, 0.875, 0.04)) == ["2"]
    assert selected(good, seen(2, 0.875, 0.088)) == ["1"]
    assert (
        selected(
            seen(0, 0, 0.02),
            seen(2, 1, 0.04, rank=1),
            seen(3, 0.9, 0.01, parent=0),
            seen(4, 0.9, 0.01, fit="principal"),
        )
        == []
    )
    s.principal_sites.clear()
    assert selected(good) == []


def test_adapter_rejects_encoded_unsupported_or_ambiguous_updates(tmp_path):
    from lucid2.infra import principal as source

    s = sample()
    before = principal.sites(s)
    s.local.model.name_or_path = "different"
    assert principal.sites(s) == before
    s.writers[0][0].s3_project = lambda t: t
    assert principal.sites(s) == {(1, 0)}
    s.principal_sites = principal.sites(s)
    work = tmp_path / "work"
    adapter(tmp_path / "source", s)
    with pytest.raises(ValueError, match="ambiguous"):
        source.attach(s, work, tmp_path / "source")
    adapter(tmp_path / "unsupported", s, invalid=True)
    with pytest.raises(ValueError, match="plain linear"):
        source.attach(s, work, tmp_path / "unsupported")
    s.codec = NS()
    assert not principal.sites(s)
    with pytest.raises(ValueError, match="digest"):
        source.filename("../not-a-digest")
    assert not work.exists()


def test_archive_carries_only_pinned_directions(tmp_path):
    from lucid2.infra import principal as source
    from lucid2.infra import reproduction
    from lucid2.search.schedule import locations

    s = sample()
    work, original, unpacked = (
        tmp_path / name for name in ("work", "private", "unpacked")
    )
    adapter(original, s)
    key = source.attach(s, work, original)
    (work / "s3.journal").write_bytes(b"fixture")
    (work / "principal-stale.safetensors").write_bytes(b"unused")
    bundle = reproduction.build(work, {}, {"principal_factors": key}, {})
    reproduction.unpack(bundle, unpacked)
    assert [p.name for p in unpacked.glob("*.safetensors")] == [source.filename(key)]
    restored = sample()
    source.attach(restored, unpacked, expected=key)
    p = next(locations(s))
    assert restored.apply(p) == s.apply(p)
    restored.restore()
    s.restore()


def test_cli_job_and_gui_use_one_principal_option():
    from lucid2.cli import build_parser
    from lucid2.gui.server import build_hf_job_argv, build_run_argv
    from lucid2.infra.hf_jobs import HFJobSpec, _lucid2_run_cli_args

    parser = build_parser()
    option = {"principal_adapter": "org/adapter@version"}
    spec = HFJobSpec("org/input", "org/output", **option)
    run = build_run_argv(dict(model="org/input", output="out", **option))[0]
    job = build_hf_job_argv(
        dict(source_model="org/input", dest_repo="org/output", flavor="l4x1", **option)
    )[0]
    for args in (_lucid2_run_cli_args(spec, use_env=False)[1:], run[3:], job[3:]):
        assert parser.parse_args(args).principal_adapter == option["principal_adapter"]
    with pytest.raises(ValueError, match="principal_adapter"):
        HFJobSpec("org/input", "org/output", principal_adapter="./local")


def test_scheduler_learns_from_trials_without_an_adapter():
    from lucid2.search import schedule

    session = sample()
    session.memory = {}
    parents = []
    for number, fit in enumerate(["oblique", "joint", "regression"]):
        p = next(p for p in schedule.locations(session) if p["fit"] == fit)
        digest = session.apply(p)
        assert digest
        stats = session.writer_stats
        session.restore()
        a = {"parameters": p, "writer_stats": stats, "digest": digest, "mean_kl": 0.06}
        parents.append(
            NS(
                number=number,
                values=[1.0 if number == 0 else 0.25, 0.06],
                state=NS(name="COMPLETE"),
                user_attrs=a,
            )
        )
    scheduler = schedule.scheduler(session, 0, 500, max_kld=0.1)
    # Complete the existing endpoint probe so the optimizer owns the next draw.
    endpoint = {}
    prior = scheduler(
        NS(
            number=3,
            study=NS(get_trials=lambda **kw: parents),
            set_user_attr=endpoint.__setitem__,
        )
    )
    assert endpoint["endpoint_parent"] == 0
    session.restore()
    parents.append(
        NS(
            number=3,
            values=[0.5, 0.06],
            state=NS(name="COMPLETE"),
            user_attrs=dict(endpoint, parameters=prior, mean_kl=0.06),
        )
    )

    def choose():
        attrs = {}
        trial = NS(
            number=len(parents),
            study=NS(get_trials=lambda **kw: parents),
            set_user_attr=attrs.__setitem__,
        )
        picked = scheduler(trial)
        assert picked["fit"] == "principal" and picked["basis"] == "trial"
        assert picked["template_digest"] == parents[0].user_attrs["digest"]
        assert attrs["digest"] not in {t.user_attrs["digest"] for t in parents}
        session.restore()
        return picked, attrs["digest"]

    first = choose()
    assert first == choose()


def test_reject_unsupported_adapter_and_check_rank_scaling(tmp_path):
    import json

    from lucid2.infra import principal as source

    s = sample()
    folder = tmp_path / "source"
    adapter(folder, s)
    path = folder / "adapter_config.json"
    config = json.loads(path.read_text())
    work = tmp_path / "work"
    original = source.attach(s, work, folder)
    assert source.attach(s, work, folder, expected=original) == original
    path.write_text(json.dumps(dict(config, alpha_pattern={"o_proj": 2.5})))
    with pytest.raises(ValueError, match="differs"):
        source.attach(s, work, folder, expected=original)
    path.write_text(json.dumps(dict(config, rank_pattern={"o_proj": 2})))
    with pytest.raises(ValueError, match="scale or shape"):
        source.attach(s, work, folder)
    assert source.attach(s, work, expected=original) == original


def test_dominant_radial_row_does_not_take_the_direction():
    w = torch.eye(6)
    d = torch.zeros_like(w)
    d[0, 0] = 7
    d[1, 2] = 0.5
    u, c = principal.extract(w, d)
    expected = d.clone()
    expected[0, 0] = 0
    torch.testing.assert_close(u @ c, expected)


def test_reject_unresolved_scale_pattern(tmp_path):
    import json
    from lucid2.infra import principal as source

    s = sample()
    folder = tmp_path / "source"
    adapter(folder, s)
    path = folder / "adapter_config.json"
    config = json.loads(path.read_text())
    config["alpha_pattern"] = {r"layers\..*\.o_proj": 7}
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="pattern"):
        source.attach(s, tmp_path / "work", folder)


@pytest.mark.parametrize("width", [1, 4])
def test_dominant_direction_can_span_several_smaller_rows(width):
    w = torch.zeros(6, width + 2)
    w[:, -1] = 1
    d = torch.zeros_like(w)
    d[0, 0] = 2
    d[1:, 1:-1] = 1.5 / width**0.5
    u, c = principal.extract(w, d)
    d[0] = 0
    torch.testing.assert_close(u @ c, d)


def test_dense_writers_in_mixed_codec_and_partial_trial(tmp_path):
    from functools import partial
    from lucid2.modifiers.shared_subspace_steering.nvfp4_codec import Codec
    from lucid2.search.balance import Observation
    from lucid2.search.schedule import locations, principal_trials
    from lucid2.infra.lora import export_lora

    s = sample()
    template = next(p for p in locations(s) if p["fit"] == "oblique" and len(p["writers"]) == 2)
    stock = [w.clone() for w in s.local.model.parameters()]
    digest = s.apply(template)
    s.restore()
    s.writers[1][0].s3_grid = None
    s.principal_sites = principal.sites(s)
    assert s.principal_sites == {(0, 0)}
    parent = Observation(1, dict(parameters=template, digest=digest, mean_kl=0.03), 0.9, 0.3)
    candidate, = principal_trials(s, [parent], 0)
    assert candidate["writers"] == [[0, 0]]
    deployed = s.apply(candidate)
    assert deployed and torch.equal(stock[1], s.writers[1][0].weight)
    s.restore()
    assert s.apply(candidate) == deployed
    s.restore()
    del s.writers[1][0].s3_grid
    import json
    from safetensors.torch import save_file

    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    key = "layers.0.self_attn.o_proj.weight"
    save_file({key: stock[0].bfloat16()}, src / "shard.safetensors")
    save_file({"experts": torch.arange(12)}, src / "experts.safetensors")
    (src / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {key: "shard.safetensors", "experts": "experts.safetensors"}
    }))
    codec = s.codec = Codec(src)
    codec.record = True
    for name, m in s.local.model.named_modules():
        if type(m) is torch.nn.Linear:
            codec.formats[name] = "dense" if m is s.writers[0][0] else "compressed"
            codec.storage[name] = name + ".weight"
            m.s3_project = partial(codec.project, name)
    s.principal_sites = principal.sites(s)
    assert s.principal_sites == {(0, 0)}
    s.writers[0][0].bfloat16()
    s.principal_factors = {(0, 0): (torch.ones(6, 1), torch.ones(1, 9))}
    p = next(locations(s))
    assert s.apply(p) and len(codec.edited) == 1
    codec.export(out, s.local.model, s.original)
    assert torch.equal(Codec(out).get(key), s.writers[0][0].weight)
    assert (out / "experts.safetensors").read_bytes() == (src / "experts.safetensors").read_bytes()
    assert export_lora(s, tmp_path / "adapter")["modules"] == 1
    s.restore()
    assert not codec.edited and torch.equal(s.writers[0][0].weight, stock[0].bfloat16())


def test_unavailable_principal_source_moves_to_next_trial():
    from lucid2.search.balance import Observation
    from lucid2.search.schedule import principal_trials
    s = sample()
    def source(n, score):
        return Observation(n, dict(parameters=dict(fit="oblique", writers=[[0, 0]]),
                                   digest=str(n), mean_kl=0.04), score, 0.2)
    rows = [source(0, 1), source(1, 0.8)]
    first, = principal_trials(s, rows, 0)
    rows[1].user_attrs["rejected"] = [first]
    rows[1].user_attrs["unavailable_principal"] = ["0"]
    second, = principal_trials(s, rows, 0)
    assert second["template_digest"] == "1"


def test_principal_prefers_feasible_source_but_keeps_over_limit_fallback():
    from lucid2.search.balance import Observation
    from lucid2.search.schedule import principal_trials
    session = sample()
    def parent(n, score, kl):
        return Observation(n, dict(parameters=dict(fit="oblique", writers=[[0, 0]]),
                                   digest=str(n), mean_kl=kl), score, 0.2)
    rows = [parent(0, 1, 0.1), parent(1, 0.75, 0.02)]
    assert next(principal_trials(session, rows, 0, max_kld=0.1))["template_digest"] == "1"
    assert next(principal_trials(session, rows[:1], 0, max_kld=0.1))["template_digest"] == "0"


def test_principal_optimizer_uses_measured_windows_and_continuous_parameters(monkeypatch):
    from lucid2.search import sampler
    from lucid2.search.balance import Observation

    s = sample()
    choices = [dict(fit="principal", basis="trial", writers=[[i, 0]],
                    location=i, template_digest=str(i), strength=1., input_protection=0.)
               for i in s.writers]
    def draw(scores):
        observations = [
            Observation(i, dict(parameters=dict(p, strength=0.5 + i, input_protection=0.8*i),
                                mean_kl=0.02), scores[i], 0.3)
            for i, p in enumerate(choices)
        ]
        return next(sampler.proposals(choices, observations, 77, max_kld=0.1))
    def fail(*args, **kwargs):
        pytest.fail("expected a joint GP proposal")
    monkeypatch.setattr(sampler.S3Sampler, "sample_independent", fail)
    a, b = draw([1., 0.]), draw([0., 1.])
    assert a["template_digest"] == "0" and b["template_digest"] == "1"
    assert a["strength"] < b["strength"]
    assert a["input_protection"] < b["input_protection"]


def test_adapter_coverage_when_startup_is_zero():
    from lucid2.search import schedule

    s = sample()
    s.memory = {}
    s.principal_factors = {(0, 0): (torch.ones(6, 1), torch.ones(1, 9))}
    p = next(p for p in schedule.locations(s) if p["fit"] == "oblique")
    d = s.apply(p)
    s.restore()
    # A rejected first adapter deployment must not starve native refits.
    a = dict(parameters=p, digest=d, mean_kl=0.02, phase="refinement",
             rejected=[next(schedule.locations(s))])
    row = NS(number=0, values=[0.75, 0.02], state=NS(name="COMPLETE"), user_attrs=a)
    pick = schedule.scheduler(s, 0, 42, max_kld=0.1)
    attrs = {}
    q = pick(NS(number=1, study=NS(get_trials=lambda **kw: [row]),
                set_user_attr=attrs.__setitem__))
    assert q["fit"] == "principal" and q["template_digest"] == d


def test_scheduler_records_unavailable_source_once(monkeypatch):
    from lucid2.search import schedule

    s = sample()
    s.memory = {}
    p = next(p for p in schedule.locations(s) if p["fit"] == "oblique")
    digest = s.apply(p)
    s.restore()
    row = NS(number=0, values=[0.75, 0.02], state=NS(name="COMPLETE"),
             user_attrs=dict(parameters=p, digest=digest, mean_kl=0.02, phase="refinement"))
    attempted = []

    def unavailable(session, params, writers):
        if params["basis"] == "stock":
            raise IneligibleFit("No stock calibration signal in this fixture")
        attempted.append(params["template_digest"])
        raise principal.UnavailableSource("No independent direction")

    monkeypatch.setattr(principal, "prepare", unavailable)
    attrs = {}
    pick = schedule.scheduler(s, 0, 42, max_kld=0.1)
    q = pick(NS(number=1, study=NS(get_trials=lambda **kw: [row]),
                set_user_attr=attrs.__setitem__))
    assert q["fit"] != "principal"
    assert attempted == attrs["unavailable_principal"] == [digest]


def test_principal_retains_successful_refits_when_source_leader_changes():
    from lucid2.search.balance import Observation
    from lucid2.search.schedule import principal_trials

    s = sample()
    def row(n, p, score):
        return Observation(n, dict(parameters=p, mean_kl=.03, digest=str(n)), score, .3)
    a = row(0, dict(fit="oblique", writers=[[0, 0]]), .6)
    b = row(2, dict(fit="oblique", writers=[[1, 0]]), .7)
    base, = principal_trials(s, [a], 0)
    child = row(1, dict(base, strength=.5), .95)
    choices = list(principal_trials(s, [a, child, b], 0))
    assert [p["template_digest"] for p in choices] == ["2", "0"]
    assert choices[1] == base


def test_plain_linear_subclasses_and_custom_forward(tmp_path):
    from lucid2.infra.lora import export_lora
    from lucid2.search.schedule import locations

    class Dense(torch.nn.Linear):
        pass

    class Scaled(Dense):
        def forward(self, x):
            return 2 * super().forward(x)

    s = sample()
    for i, cls in enumerate((Dense, Scaled)):
        s.writers[i][0].__class__ = cls
    s.principal_sites = principal.sites(s)
    assert s.principal_sites == {(0, 0)}
    s.principal_factors = {(0, 0): (torch.ones(6, 1), torch.ones(1, 9))}
    assert s.apply(next(locations(s)))
    assert export_lora(s, tmp_path / "adapter")["modules"] == 1
    s.restore()


def test_measured_refit_unlocks_other_source_windows():
    from lucid2.search.balance import Observation
    from lucid2.search.schedule import principal_trials

    s = sample()
    rows = [
        Observation(i, dict(parameters=dict(fit="oblique", writers=[[i, 0]]),
                            digest=str(i), mean_kl=.01), score, .2)
        for i, score in enumerate([.9, .7])
    ]
    base, = principal_trials(s, rows, 0)
    rows.append(Observation(2, dict(parameters=base, mean_kl=.02, digest="2"), .1, .3))
    assert [p["template_digest"] for p in principal_trials(s, rows, 0)] == ["0", "1"]


@pytest.mark.parametrize("fit", ["joint", "oblique"])
@pytest.mark.parametrize("basis,width,rank", [("depth", .6, 3), ("local", 1., 1)])
def test_depth_rank_follows_measured_visits_and_replays(monkeypatch, fit, basis, width, rank):
    from lucid2.search.sampler import S3Sampler
    from lucid2.search.schedule import scheduler

    s = sample()
    s.memory = {}
    s.trace = [(i % 2, torch.zeros(6), torch.eye(6)[i]) for i in range(5)]
    original = S3Sampler.sample_independent

    def upper_rank(self, study, trial, name, distribution):
        if name == "rank":
            return max(distribution.choices) if hasattr(distribution, "choices") else distribution.high
        if name in ("basis", "width", "protection"):
            return dict(basis=basis, width=width, protection=0.)[name]
        return original(self, study, trial, name, distribution)

    monkeypatch.setattr(S3Sampler, "sample_independent", upper_rank)
    apply = s.apply

    def only_projection(p):
        if p["fit"] != fit:
            raise IneligibleFit("skip other families")
        return apply(p)

    monkeypatch.setattr(s, "apply", only_projection)
    attrs = {}
    p = scheduler(s, 0, 12, max_kld=.1, legacy=basis == "depth")(
        NS(number=0, study=NS(get_trials=lambda **kw: []), set_user_attr=attrs.__setitem__)
    )
    assert p["basis"] == basis and p["rank"] == rank
    assert {stats["rank"] for stats in s.writer_stats.values()} == {rank}
    s.restore()
    assert s.apply(p) == attrs["digest"]
    s.restore()


def test_stock_principal_without_template_replays(tmp_path):
    from lucid2.infra.lora import export_lora
    from lucid2.infra.principal import attach
    from lucid2.search.schedule import principal_locations

    s = sample()
    p = next(principal_locations(s))
    assert p["basis"] == "stock" and "template" not in p
    old = [m.weight.clone() for layer in s.writers.values() for m in layer if m is not None]
    digest = s.apply(p)
    assert digest and s.factors
    assert export_lora(s, tmp_path / "export") == {"rank": 1, "modules": 2}
    fresh = sample()
    attach(fresh, tmp_path / "work", tmp_path / "export")
    fresh.apply(next(principal_locations(fresh)))
    for a, b in zip(s.local.model.parameters(), fresh.local.model.parameters()):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
    s.restore()
    assert s.apply(p) == digest
    s.restore()
    assert all(torch.equal(a, b) for a, b in zip(old, s.local.model.parameters()))


def test_stock_principal_rejects_missing_contrast():
    from lucid2.search.schedule import principal_locations

    s = sample()
    p = next(principal_locations(s))
    with pytest.raises(ValueError, match="Invalid stock"):
        s.apply(dict(p, column_fraction=0))
    s.b = s.g
    with pytest.raises(IneligibleFit, match="No eligible"):
        s.apply(p)
    assert not s.original


def test_stock_window_can_omit_an_interior_writer():
    from lucid2.search.balance import Observation
    from lucid2.search.schedule import stock_subsets

    writers = [[i, j] for i in range(12) for j in range(2)]
    p = dict(fit="principal", basis="stock", strength=1., input_protection=0.,
             location=5, writers=writers)
    attrs = dict(parameters=p, mean_kl=0.04)
    row = Observation(3, attrs, 0.75, 0.4)
    variants = list(stock_subsets([row], 0.1))
    assert len(variants) == len(writers)
    assert any(q["writers"] == writers[:2] + writers[3:] for q in variants)
    assert not list(stock_subsets([row], 0.03))
    assert not list(stock_subsets([Observation(3, attrs, 0., 0.)], 0.1))


def test_stock_startup_backtracks_from_measured_kl(monkeypatch):
    import optuna
    from lucid2.search.schedule import scheduler

    s = sample()
    trial = optuna.create_study(directions=["maximize", "minimize"]).ask()
    from lucid2.search import schedule

    plan = [p for p in schedule.locations(s) if p["fit"] == "principal"]
    monkeypatch.setattr(schedule, "locations", lambda session, **kw: iter(plan))
    readings = iter([0.16, 0.05])
    p = scheduler(s, None, 888, max_kld=0.1)(trial, probe_kl=lambda digest: next(readings))
    assert p["basis"] == "stock" and 0 < p["strength"] < 1
    assert trial.user_attrs["strength_probes"][-1]["digest"] == trial.user_attrs["digest"]
    s.restore()
    assert s.apply(p) == trial.user_attrs["digest"]
    s.restore()


def test_sparse_stock_replay_and_support():
    from lucid2.search.schedule import principal_locations

    s = sample()
    p = next(principal_locations(s))
    digest = s.apply(p)
    assert digest
    for u, c in s.factors.values():
        assert torch.count_nonzero(c) == 1
    s.restore()
    assert s.apply(p) == digest
    s.restore()


def test_stock_optimizer_keeps_gate_parameters_local():
    from lucid2.search import schedule, sampler
    from lucid2.search.balance import Observation

    s = sample()
    choices = [p for p in schedule.locations(s) if p["fit"] == "principal"]
    stock = choices[0]
    trial = dict(fit="principal", basis="trial", template_digest="a", location=4,
                 writers=[[0, 0]], strength=1., input_protection=0.)
    history = [
        Observation(i, dict(parameters=p, mean_kl=0.04), 0.5, 0.3)
        for i, p in enumerate([stock, trial])
    ]
    draws = list(sampler.proposals([*choices, trial], history, 42, max_kld=0.1))
    assert {p["basis"] for p in draws} == {"stock", "trial"}
    for p in draws:
        for name in ("column_fraction", "gate_ridge", "reference_weight", "output_mix"):
            assert (name in p) == (p["basis"] == "stock")


def discovery_fixture():
    """Twenty-four independent writers with analytically known unit edits."""
    s = sample()
    s.memory = {}
    s.windows = [(11, list(range(12))), (5, [4, 5])]
    s.writers, s.x, s.g, s.b = {}, {}, {}, {}
    for i in range(12):
        s.writers[i] = []
        s.g[i] = torch.zeros(4, 4)
        s.b[i] = torch.eye(4)
        for j in range(2):
            m = torch.nn.Linear(4, 4, bias=False).requires_grad_(False)
            m.weight.copy_(torch.eye(4))
            s.writers[i].append(m)
            x = torch.zeros(8, 4)
            x[4:, (i + j) % 4] = 1
            s.x[i, j] = x
    s.joint = {}
    s.oblique_sites = dict.fromkeys(s.x, 1.0)
    s.principal_sites = principal.sites(s)
    return s


@pytest.mark.parametrize("seed,missing", [(888, (1, 0)), (17, (11, 1))])
def test_discover_hidden_stock_edit(tmp_path, seed, missing):
    """Only the synthetic objective sees the omitted site and target tensors."""
    import optuna
    from lucid2.search.schedule import scheduler

    s = discovery_fixture()
    target = {}
    for i, j in s.x:
        w = torch.eye(4)
        if (i, j) != missing:
            index = (i + j) % 4
            w[index, index] = 0.7
        target[i, j] = w

    def exact():
        return sum(torch.equal(s.writers[i][j].weight, w) for (i, j), w in target.items())

    def resume():
        storage = optuna.storages.JournalStorage(
            optuna.storages.journal.JournalFileBackend(str(tmp_path / "synthetic.journal"))
        )
        return optuna.create_study(storage=storage, study_name="discovery", load_if_exists=True,
                                   directions=["maximize", "minimize"])

    study = resume()
    propose = scheduler(s, None, seed, max_kld=0.1)
    seen = set()
    omissions = set()
    for step in range(55):
        if step == 5:
            study = resume()
            s = discovery_fixture()
            propose = scheduler(s, None, seed, max_kld=0.1)
        trial = study.ask()
        p = propose(trial, probe_kl=lambda digest: 0.05)
        assert p is not None
        trial.set_user_attr("parameters", p)
        trial.set_user_attr("mean_kl", 0.05)
        digest = trial.user_attrs["digest"]
        assert digest not in seen
        seen.add(digest)
        matches = exact()
        if p.get("subset") and len(p["writers"]) == 23 and p["strength"] == 1:
            omissions.update(set(s.x) - set(map(tuple, p["writers"])))
        study.tell(trial, [matches / len(target), 0.05])
        s.restore()
        assert exact() == 1 and not s.original
        if matches == len(target):
            break
    winner = max(resume().trials, key=lambda t: t.values[0])
    assert winner.values == [1.0, 0.05]
    if missing == (11, 1):
        assert omissions == set(s.x)
    s = discovery_fixture()
    assert s.apply(winner.user_attrs["parameters"]) == winner.user_attrs["digest"]
    assert exact() == len(target)
    s.restore()


def test_mean_axis_alone_cannot_reverse_only_part_of_a_column():
    """A rank-one target can still be unreachable with a fixed output axis."""
    from lucid2.search.schedule import principal_locations

    s = sample()
    w = s.writers[0][0].weight
    x = s.x[0, 0]
    y = x @ w.T
    axis = y[:4].mean(0) - y[4:].mean(0)
    # Manufacture a rank-one target outside the stock family. Relative to
    # the fixed axis, one row needs a positive gate and another a negative one.
    target = w.clone()
    target[0, 0] += axis[0]
    target[1, 0] -= axis[1]

    def incompatible_columns(edited):
        signs = (edited - w).sign() * axis[:, None].sign()
        return (signs.amin(0) < 0) & (signs.amax(0) > 0)

    assert incompatible_columns(target).sum() == 1
    base = next(principal_locations(s))
    for fraction in (0.075, 0.5, 1.0):
        params = dict(base, column_fraction=fraction)
        u, c = principal.sparse_stock(s, 0, 0, params)
        assert not incompatible_columns(torch.addmm(w, u, c)).any()


def test_stock_direction_can_change_row_signs():
    from lucid2.search.schedule import principal_locations

    s = discovery_fixture()
    s.x[0, 0][4:, 1] = 1
    s.b[0][:] = torch.tensor([1., -1., 0., 0.])
    p = next(principal_locations(s))
    u, c = principal.sparse_stock(s, 0, 0, dict(p, output_mix=1.0))
    assert u[0] < 0 < u[1]
    assert torch.count_nonzero(c) == 1


def test_stock_block_moves_reach_both_factors_and_replay():
    from lucid2.search.schedule import principal_locations

    s = discovery_fixture()
    p = next(principal_locations(s))
    moves = [[0, 0, "output", 1, 2, 0.5], [0, 0, "input", 2, 4, -0.25]]
    q = dict(p, moves=moves)
    digest = s.apply(q)
    u, c = s.factors[s.writers[0][0].weight]
    torch.testing.assert_close(u.flatten(), torch.tensor([-1., .5, 0., 0.]))
    torch.testing.assert_close(c.flatten(), torch.tensor([.3, 0., -.25, -.25]))
    s.restore()
    assert s.apply(q) == digest
    s.restore()
    for move in ([0, 0, "output", 2, 5, .1], [0, 0, "bad", 1, 2, .1],
                 [0, 0, "input", 1, 2, float("nan")], [20, 1, "input", 0, 1, .2]):
        with pytest.raises(ValueError, match="move"):
            s.apply(dict(p, moves=[move]))
        assert not s.original


@pytest.mark.parametrize("gate", [0.5, -0.5])
def test_blind_stock_search_reverses_rows_and_changes_gate(gate):
    """An independently constructed target needs both a new output and a new input."""
    import optuna
    from lucid2.search.schedule import scheduler

    s = discovery_fixture()
    s.windows = [(0, [0])]
    s.principal_sites = {(0, 0)}
    w = s.writers[0][0].weight
    target = torch.eye(4)
    target[:, 0] += torch.tensor([-.5, .5, 0., 0.]) * .3
    target[:, 1] += torch.tensor([-.5, .5, 0., 0.]) * gate
    study = optuna.create_study(directions=["maximize", "minimize"])
    pick = scheduler(s, None, 888, max_kld=.1)
    for step in range(50):
        trial = study.ask()
        p = pick(trial, probe_kl=lambda digest: .05)
        assert p
        trial.set_user_attr("parameters", p)
        trial.set_user_attr("mean_kl", .05)
        distance = float((w - target).norm())
        study.tell(trial, [1 / (1 + distance), .05])
        s.restore()
        if distance == 0:
            break
    assert distance == 0
    assert s.apply(p) == trial.user_attrs["digest"]
    assert torch.equal(w, target)
    s.restore()


def test_direction_probe_skips_ineligible_writer():
    from lucid2.search.schedule import principal_locations

    s = discovery_fixture()
    s.x[0, 0].zero_()
    p = next(principal_locations(s))
    with pytest.raises(IneligibleFit, match="move"):
        s.apply(dict(p, moves=[[0, 0, "input", 0, 1, .25]]))
    assert not s.original


def test_periodic_stock_gains_preserve_phase_after_omission():
    from lucid2.search.schedule import principal_locations, stock_subsets
    from lucid2.search.balance import Observation

    s = discovery_fixture()
    s.memory = {i: object() for i in range(12) if i % 4 != 3}
    choices = list(principal_locations(s))
    p = next(q for q in choices if q.get("period") == 2 and q["phase"] == 0)
    row = Observation(0, dict(parameters=p, mean_kl=.05), .875, .3)
    q = next(q for q in stock_subsets([row], .1) if [1, 0] not in q["writers"])
    digest = s.apply(q)
    for i, j in q["writers"]:
        w = s.writers[i][j].weight
        expected = 1.2 if j else (1.6 if i % 2 == 0 else .9)
        assert s.writer_stats[f"{i}.{j}"]["applied"] == pytest.approx(expected)
        assert (w - torch.eye(4)).norm() == pytest.approx(.3 * expected)
    s.restore()
    assert s.apply(q) == digest
    s.restore()
    with pytest.raises(ValueError):
        s.apply(dict(q, phase=2))
    assert not s.original


def test_stock_plan_prefers_selective_windows_and_detects_signal_period():
    from lucid2.search.stock_windows import patterns, ranked

    spans = [tuple((i, 0) for i in range(start, start + 9)) for start in (0, 9)]
    measurements = {site: (1., .8) for site in spans[0]}
    measurements.update({site: (1., .05 if site[0] % 3 == 1 else .2) for site in spans[1]})
    assert ranked(spans, measurements, 1) == spans[::-1]
    assert any(p["period"] == 3 and p["phase"] == 1
               for p in patterns(spans[1], measurements, 1))
    assert not list(patterns(spans[0], measurements, 1))
    assert ranked(spans, {}, 1) == spans


def test_stock_measurement_preserves_random_state_and_all_windows():
    from lucid2.search.stock_windows import measure
    from lucid2.search.schedule import principal_locations

    s = discovery_fixture()
    for contrast in s.b.values():
        contrast.fill_(1.)
    before = torch.random.get_rng_state()
    measurements = measure(s, sorted(s.principal_sites))
    assert len(measurements) == 24
    assert torch.equal(before, torch.random.get_rng_state())
    assert {tuple(sorted({i for i, j in p["writers"]})) for p in principal_locations(s)} == {
        tuple(w) for _, w in s.windows
    }


def test_periodic_stock_search_discovers_hidden_pattern_and_omission():
    import optuna
    from lucid2.search.schedule import scheduler

    s = discovery_fixture()
    layers = []
    for i in range(12):
        layer = torch.nn.Module()
        parent = torch.nn.Sequential() if i % 4 == 3 else torch.nn.Module()
        parent.add_module("out", s.writers[i][0])
        layer.add_module("branch", parent)
        layers.append(layer)
    s.local.get_layers = lambda: layers
    goal = {}
    for i, j in s.x:
        mat = torch.eye(4)
        if (i, j) != (1, 0):
            index = (i + j) % 4
            gain = 1.2 if j else (.9 if i % 2 else 1.6)
            mat[index, index] -= torch.tensor(.3) * gain
        goal[i, j] = mat
    propose = scheduler(s, None, 12, max_kld=.1)
    study = optuna.create_study(directions=["maximize", "minimize"])
    for _ in range(30):
        trial = study.ask()
        params = propose(trial, probe_kl=lambda digest: .05)
        assert params is not None
        matches = sum(torch.equal(s.writers[i][j].weight, w) for (i, j), w in goal.items())
        trial.set_user_attr("parameters", params)
        trial.set_user_attr("mean_kl", .05)
        study.tell(trial, [matches / len(goal), .05])
        s.restore()
        if matches == len(goal):
            break
    assert matches == len(goal)
    assert s.apply(params) == trial.user_attrs["digest"]
    s.restore()


def test_stock_optimizer_conditions_modulation_and_branch_gain():
    from lucid2.search import sampler, schedule
    from lucid2.search.balance import Observation

    s = discovery_fixture()
    for x in s.x.values():
        x[:4] = torch.eye(4) * 0.01
    s.memory = {i: object() for i in range(12) if i % 4 != 3}
    choices = [p for p in schedule.locations(s) if p["fit"] == "principal"]
    history = [
        Observation(i, dict(parameters=p, mean_kl=.05), .75, .3)
        for i, p in enumerate(choices[:2])
    ]
    draws = list(sampler.proposals(choices, history, 7, max_kld=.1))
    assert any(p.get("branch_gain", 1.) != 1. for p in draws)
    assert any(p.get("modulation", 1.) != 1. for p in draws)
    for p in draws:
        assert ("modulation" in p) == ("phase" in p)
        assert s.apply(p)
        s.restore()


def test_ranked_principal_plan_binds_measured_cycle():
    from lucid2.search.schedule import scheduler

    s = discovery_fixture()
    before = scheduler(s, None, 888).principal_plan
    s.memory = {i: object() for i in range(12) if i % 4 != 3}
    changed = scheduler(s, None, 888).principal_plan
    assert changed != before
    assert scheduler(s, None, 888).principal_plan == changed


def test_cycle_uses_feed_forward_layout_and_eligible_slots():
    from lucid2.search.stock_windows import cycle_length

    s = discovery_fixture()
    for i in range(0, 12, 3):
        s.writers[i][1] = torch.nn.Linear(7, 4, bias=False)
    assert cycle_length(s) == 3
    s.principal_sites = {k for k in s.x if k[1] == 0}
    assert cycle_length(s) == 1


def test_feed_forward_only_periodic_search_and_replay():
    from lucid2.search.schedule import principal_locations

    s = discovery_fixture()
    s.principal_sites = {(i, 1) for i in range(12)}
    s.memory = {i: object() for i in range(0, 12, 2)}
    s.g = {i: g[:, None].expand(-1, 4, -1) for i, g in s.g.items()}
    s.b = {i: b[:, None].expand(-1, 4, -1) for i, b in s.b.items()}
    p = next(principal_locations(s))
    assert p.get("period") == 2 and "branch_gain" not in p
    digest = s.apply(p)
    for i in range(12):
        assert torch.equal(s.writers[i][0].weight, torch.eye(4))
        assert s.writer_stats[f"{i}.1"]["applied"] == pytest.approx(1.6 if i % 2 == 0 else .9)
    s.restore()
    assert s.apply(p) == digest
    s.restore()


def test_stock_gp_strength_is_independent_of_other_phases():
    from lucid2.search import sampler, schedule
    from lucid2.search.balance import Observation

    s = discovery_fixture()
    s.memory = {i: object() for i in range(0, 12, 2)}
    p, _, other = list(schedule.principal_locations(s))[:3]
    p["location"] = 0

    def draw(strength):
        q = dict(other, strength=strength, location=2)
        history = [Observation(0, {"parameters": q, "mean_kl": .05}, 1., .1)]
        return next(sampler.proposals([p], history, 7, max_kld=.1))

    assert draw(1.) == draw(16.)


def test_scheduler_probes_both_stock_gains_before_coordinates():
    import optuna

    from lucid2.search.schedule import scheduler

    s = discovery_fixture()
    layers = [torch.nn.Sequential() if i % 2 else torch.nn.Module() for i in range(12)]
    for i, layer in enumerate(layers):
        layer.add_module("output", s.writers[i][0])
    s.local.get_layers = lambda: layers
    pick = scheduler(s, None, 888, max_kld=.1)
    study = optuna.create_study(directions=["maximize", "minimize"])
    varied = set()
    for _ in range(24):
        trial = study.ask()
        p = pick(trial, probe_kl=lambda digest: .05)
        if p.get("moves"):
            s.restore()
            break
        if p.get("period") == 2 and not p.get("subset"):
            for key, start in (("modulation", 4 / 3), ("branch_gain", 1.)):
                if p[key] != start:
                    varied.add(key)
        trial.set_user_attr("parameters", p)
        trial.set_user_attr("mean_kl", .05)
        study.tell(trial, [float(p.get("phase") == 0), .05])
        s.restore()
    assert varied == {"modulation", "branch_gain"}


def test_stock_gp_keeps_same_phase_backtracked_strength():
    from lucid2.search import sampler, schedule
    from lucid2.search.balance import Observation

    s = discovery_fixture()
    s.memory = {i: object() for i in range(0, 12, 2)}
    p = dict(next(schedule.principal_locations(s)), location=0)
    q = dict(p, strength=.01)
    history = [Observation(0, {"parameters": q, "mean_kl": .05}, 1., .1)]
    proposal = next(sampler.proposals([p], history, 7, max_kld=.1))
    assert proposal["strength"] < .25


def test_sparse_attention_can_use_repeated_feed_forward_branch():
    from lucid2.search.stock_windows import patterns

    sites = [(0, 0)] + [(i, 1) for i in range(8)]
    assert any(p.get("periodic_branch") == "feed_forward" for p in patterns(sites, {}, 2))


def test_periodic_search_handles_missing_phases_and_one_sided_subsets():
    from lucid2.search.sampler import gain_coordinates
    from lucid2.search.stock_windows import patterns

    # Only two phases have independently editable outputs.
    sites = [(i, 0) for i in (1, 3, 5, 7)]
    variants = list(patterns(sites, {}, 4))
    assert [(p["period"], p["phase"]) for p in variants] == [(4, 1), (4, 3)]
    p = dict(variants[0], writers=sites, branch_gain=1.)
    assert list(gain_coordinates(p)) == ["modulation"]
    p["writers"] = [(1, 0), (5, 0), (5, 1)]
    assert list(gain_coordinates(p)) == ["branch_gain"]
    p["writers"] = [(5, 1)]
    assert not list(gain_coordinates(p))


def test_reused_stock_writer_fits_earlier_visits_and_holds_out_whole_rows():
    from lucid2.search.schedule import principal_locations
    from lucid2.search.stock_windows import measure

    s = discovery_fixture()
    site = (0, 0)
    s.principal_sites = {site}
    s.b[0].fill_(1.)
    first = s.x[site].clone()
    last = s.x[site].zero_()
    s.visits[site] = torch.stack([first, last], dim=1)
    # Only the first invocation separates the groups. Swapping visit order
    # must preserve the held-out measurement and the fitted writer.
    measured = measure(s, [site])
    assert site in measured and measured[site][1] == 0
    plan = next(principal_locations(s))
    digest = s.apply(plan)
    assert digest
    s.restore()
    s.visits[site] = s.visits[site].flip(1)
    s.x[site] = first
    assert measure(s, [site]) == measured
    assert s.apply(plan) == digest
    s.restore()


def test_stock_probe_history_survives_rounded_retry_and_resume(monkeypatch, tmp_path):
    import optuna

    from lucid2.search import schedule

    s = sample()
    plan = [p for p in schedule.locations(s) if p["fit"] == "principal"]
    monkeypatch.setattr(schedule, "locations", lambda session, **kw: iter(plan))
    # An infeasible first deployment rounds to itself on backtracking.
    # A later window also rounds to it on the next trial.
    deployments = iter(["high", "high", "ok", "high", "fresh"])
    s.apply = lambda p: next(deployments)

    def resume():
        backend = optuna.storages.journal.JournalFileBackend(str(tmp_path / "probes.journal"))
        return optuna.create_study(
            study_name="probes", storage=optuna.storages.JournalStorage(backend),
            load_if_exists=True, directions=["maximize", "minimize"],
        )

    study = resume()
    measured = []

    def probe(digest):
        measured.append(digest)
        return .2 if digest == "high" else .05

    first = study.ask()
    p = schedule.scheduler(s, None, 888, max_kld=.1)(first, probe_kl=probe)
    first.set_user_attr("parameters", p)
    first.set_user_attr("mean_kl", .05)
    study.tell(first, [0., .05])
    assert [v["digest"] for v in first.user_attrs["strength_probes"]] == ["high", "ok"]
    second = resume().ask()
    schedule.scheduler(s, None, 888, max_kld=.1)(second, probe_kl=probe)
    assert measured == ["high", "ok", "fresh"]
    assert second.user_attrs["digest"] == "fresh"


def test_stock_optimizer_anchors_to_the_exact_omission(monkeypatch):
    from lucid2.search import sampler, schedule
    from lucid2.search.balance import Observation

    s = discovery_fixture()
    base = dict(next(schedule.principal_locations(s)), location=0)
    row = Observation(0, {"parameters": base, "mean_kl": .05}, .5, .2)
    selected, sibling, *_ = schedule.stock_subsets([row], .1)
    rows = [
        Observation(i, {"parameters": p, "mean_kl": .05}, score, .2)
        for i, (p, score) in enumerate([(selected, .5), (sibling, 1.)])
    ]
    anchors = []

    def record(params, leader, space, evidence):
        anchors.append((leader["writers"], evidence))
        return params

    monkeypatch.setattr(sampler, "regularize", record)
    next(sampler.proposals([selected], rows, 7, max_kld=.1))
    assert anchors == [(selected["writers"], 1)]


def test_stock_fit_always_uses_available_visits_and_rejects_misaligned_visits():
    from lucid2.search.schedule import principal_locations
    from lucid2.search.stock_windows import measure

    s = discovery_fixture()
    site = (0, 0)
    s.principal_sites = {site}
    direct = next(principal_locations(s))
    digest = s.apply(direct)
    s.restore()
    last = s.x[site]
    s.visits[site] = torch.stack([last.roll(1, dims=1), last], dim=1)
    current = next(principal_locations(s))
    reused = s.apply(current)
    assert reused != digest
    s.restore()
    assert s.apply(direct) == reused
    s.restore()
    s.visits[site] = s.visits[site][:-1]
    assert measure(s, [site]) == {}
    with pytest.raises(IneligibleFit):
        s.apply(direct)
    assert not s.original


def test_reused_gate_matches_explicit_expansion_of_every_invocation():
    from lucid2.search.stock_windows import GATE

    s = sample()
    gen = torch.Generator().manual_seed(418)
    x = torch.randn(8, 3, 9, generator=gen)
    s.visits[0, 0] = x
    s.x[0, 0] = x[:, -1]
    s.guards = {(0, 0): torch.randn(8, 9, generator=gen)}
    actual = principal.sparse_stock(s, 0, 0, GATE)
    s.visits.clear()
    # Independent construction with three consecutive rows per prompt.
    s.x[0, 0] = torch.cat(list(x))
    s.g[0] = s.g[0].repeat_interleave(3, 0)
    s.b[0] = s.b[0].repeat_interleave(3, 0)
    expected = principal.sparse_stock(s, 0, 0, GATE)
    for value, reference in zip(actual, expected):
        torch.testing.assert_close(value, reference)


@pytest.mark.parametrize("mapped", [False, True, "fp32"])
def test_crossover_rounds_against_deployed_weights_and_replays(mapped, tmp_path):
    import json
    from lucid2.search.schedule import principal_locations
    from lucid2.search.replay import replay
    from lucid2.reporting.cards import _method_lines
    from lucid2.reporting.techniques import trial_techniques
    from lucid2.infra.lora import export_lora

    s = sample()
    p = dict(
        next(principal_locations(s)), strength=0.87, period=2, phase=0, modulation=1.5
    )
    s.local.model.bfloat16()
    if mapped:
        from functools import partial
        from lucid2.modifiers.shared_subspace_steering.nvfp4_codec import Codec

        codec = s.codec = Codec.__new__(Codec)
        codec.formats, codec.edited, codec.storage = {}, {}, {}
        codec.record = True
        source = {}
        codec.get = source.__getitem__
        for name, module in s.local.model.named_modules():
            if isinstance(module, torch.nn.Linear):
                codec.formats[name] = "dense"
                codec.storage[name] = name + ".weight"
                source[name + ".weight"] = module.weight.clone()
                if mapped == "fp32":
                    source[name + ".weight"] = module.weight.float().clone()
                module.s3_project = partial(codec.project, name)
        assert principal.sites(s) == s.principal_sites
    weights = [s.writers[i][0].weight for i in range(2)]
    stock = [w.clone() for w in weights]
    digest = s.apply(p)
    anchor = [w.clone() for w in weights]
    key = "layers.0.self_attn.o_proj.weight"
    if mapped:
        encoded = codec.edited[key].clone()
    left, right = s.factors[weights[0]]
    updated = left.clone()
    updated[1:4] += 0.25 * 0.071 * 0.87 * 1.5
    expected = (anchor[0].float() + (updated @ right - left @ right)).bfloat16()
    assert not torch.equal(expected, anchor[0])
    assert not torch.equal(expected, (stock[0].float() + updated @ right).bfloat16())
    s.restore()
    spec = dict(
        anchor_trial=3,
        anchor_digest=digest,
        gain=0.25,
        transfers=[dict(trial=4, digest="donor", move=[0, 0, "output", 1, 4, 0.071])],
    )
    params = dict(p, composition=spec)
    result = s.apply(params)
    assert result and torch.equal(weights[0], expected)
    if not mapped:
        import hashlib

        actual = hashlib.sha256()
        for i, j in p["writers"]:
            actual.update(f"{i}.{j}:".encode())
            actual.update(s.writers[i][j].weight.view(torch.uint8).numpy())
        assert result == actual.hexdigest()
    assert torch.equal(weights[1], anchor[1])
    assert torch.equal(s.factors[weights[0]][0], updated)
    if mapped:
        assert torch.equal(codec.edited[key][4:], encoded[4:])
        assert torch.equal(codec.edited[key][:1], encoded[:1])
        assert torch.equal(codec.edited[key].bfloat16(), expected)
    else:
        assert export_lora(s, tmp_path / "lora") == dict(rank=1, modules=2)
    row = dict(parameters=params, trial=5, writer_stats=s.writer_stats)
    assert ("Additional techniques", "principal move crossover") in trial_techniques(
        row
    )
    assert "Principal move crossover" in "\n".join(_method_lines(row, "Result", []))
    s.restore()
    assert replay(s, json.loads(json.dumps(row))) == result
    s.restore()
    from lucid2.search.composition import deploy

    readings = iter([0.2, 0.05])
    attrs = {}
    spec["gain"] = 0.5
    trial = NS(set_user_attr=attrs.__setitem__)
    assert deploy(s, trial, params, 0.1, lambda: ([], {"raw": next(readings)}), set())
    assert attrs["digest"] == result and torch.equal(weights[0], expected)
    assert torch.equal(s.factors[weights[0]][0], updated)
    assert not hasattr(s, "_composition_cache")
    s.restore()
    with pytest.raises(ValueError, match="anchor replay"):
        s.apply(dict(p, composition=dict(spec, anchor_digest="bad")))
    spec["transfers"].append(
        dict(trial=8, digest="other", move=[1, 0, "input", 2, 11, 0.2])
    )
    with pytest.raises(ValueError, match="block"):
        s.apply(params)
    assert not s.original and all(torch.equal(w, x) for w, x in zip(weights, stock))
    spec["transfers"][1]["move"][4] = 8
    assert s.apply(params) != result
    assert torch.equal(weights[0], expected) and not torch.equal(weights[1], anchor[1])
    s.restore()


@pytest.mark.parametrize("basis", ["stock", "adapter", "trial"])
def test_protected_input_crossover_preserves_memory_and_hashes_all_sites(basis):
    from lucid2.modifiers.shared_subspace_steering.oblique import protect
    from lucid2.search.schedule import principal_locations, locations

    s = sample()
    p = next(principal_locations(s))
    if basis == "adapter":
        s.principal_factors = principal.prepare(s, p, list(map(tuple, p["writers"])))
        p = next(principal_locations(s))
    elif basis == "trial":
        template = next(
            x for x in locations(s) if x["fit"] == "oblique" and len(x["writers"]) == 2
        )
        p = dict(
            p,
            basis="trial",
            template=template,
            template_digest=s.apply(template),
            refit_version=2,
        )
        s.restore()
    s.memory = {0: object()}
    extra = s.local.model.memory = torch.nn.Parameter(
        torch.ones(3), requires_grad=False
    )

    def memory(params, touched):
        s.original[extra] = extra.clone()
        extra.add_(params["write"])
        touched[extra] = "0.value"

    s._apply_memory = memory
    p = dict(p, parent=1, input_protection=0.8, write=0.5)
    w = s.writers[0][0].weight
    digest = s.apply(p)
    left, right = s.factors[w]
    delta = torch.zeros_like(right)
    delta[:, 1:4] = 0.25
    expected = right + protect(s.x[0, 0][:4], delta, p)
    s.restore()
    spec = dict(
        anchor_trial=2,
        anchor_digest=digest,
        gain=0.5,
        transfers=[dict(trial=3, digest="move", move=[0, 0, "input", 1, 4, 0.5])],
    )
    params = dict(p, composition=spec)
    result = s.apply(params)
    assert result
    torch.testing.assert_close(s.factors[w][1], expected)
    assert torch.equal(extra, torch.full_like(extra, 1.5))
    s.restore()
    assert torch.equal(extra, torch.ones_like(extra))
    params["write"] = 0.75
    spec["anchor_digest"] = s.apply(dict(p, write=0.75))
    s.restore()
    assert s.apply(params) != result
    s.restore()


def test_crossover_grid_addition_deploys_on_grid():
    from lucid2.modifiers.shared_subspace_steering import grid
    from lucid2.modifiers.shared_subspace_steering.composition import _capture

    s = sample()
    w = s.writers[0][0].weight
    s.writers[0][0].s3_grid = (torch.ones(6, 1), 9)
    w.fill_(1.0)
    s.original[w] = w.clone()
    w.fill_(1.125)
    merge = _capture(s)
    s.restore()
    s.writer_stats = {}
    merge(0.3)
    expected, _ = grid.deploy(w, torch.full_like(w, 1.0375), torch.ones(6, 1), 9, None)
    assert torch.equal(w, expected)
    s.restore()


def test_adapter_start_keeps_calibrated_stock_move_donors():
    from lucid2.search.schedule import principal_locations

    s = sample()
    s.principal_factors = {(0, 0): (torch.ones(6, 1), torch.ones(1, 9))}
    first, *rest = principal_locations(s)
    assert first["basis"] == "adapter"
    assert any(p["basis"] == "stock" for p in rest)


def test_measured_grid_principal_crossover_uses_exportable_scales():
    from lucid2.modifiers.shared_subspace_steering import grid
    from lucid2.search.schedule import principal_locations

    s = sample()
    writer = s.writers[0][0]
    old = torch.ones(6, 1)
    writer.s3_grid = (old, 9)
    s.principal_sites = principal.sites(s)
    s.stock_sites = principal.stock_sites(s)
    assert (0, 0) in s.stock_sites - s.principal_sites
    p = next(p for p in principal_locations(s) if [0, 0] in p["writers"])
    stock = writer.weight.clone()
    digest = s.apply(p)
    s.restore()
    p["composition"] = dict(
        anchor_digest=digest,
        gain=0.5,
        transfers=[dict(trial=3, move=[0, 0, "output", 0, 2, 2.0])],
    )
    result = s.apply(p)
    q, _ = grid.deploy(stock, writer.weight, old, 9, None)
    assert torch.equal(writer.weight, q)
    s.restore()
    assert torch.equal(stock, writer.weight)
    assert s.apply(p) == result
    s.restore()


def test_unusable_grid_does_not_disable_other_stock_sites():
    s = sample()
    s.writers[0][0].s3_grid = (torch.ones(6, 1), 4)
    s.principal_sites = principal.sites(s)
    assert principal.stock_sites(s) == {(1, 0)}


def test_short_budget_principal_probes_and_recombines_on_resume():
    from lucid2.search.composition import candidates
    from lucid2.search.finalists import Finalists
    from lucid2.search.schedule import principal_locations
    from lucid2.reporting.cards import _method_lines
    from lucid2.reporting.techniques import trial_techniques

    s = sample()
    p = next(principal_locations(s))
    anchor = s.apply(p)
    s.restore()
    history = [
        NS(
            number=0,
            values=(0.9, 0.05),
            state=NS(name="COMPLETE"),
            user_attrs=dict(digest=anchor, parameters=p, matches=9),
        )
    ]
    study = NS(get_trials=lambda **kw: history)

    def choose():
        return candidates(study, history, s, None, 42, 0.1, Finalists())

    stream = choose()
    for i in (1, 2):
        q = next(stream)
        spec = q["composition"]
        assert spec["probe"] and spec["transfers"][0]["move"][0] == i - 1
        digest = s.apply(q)
        assert digest and digest != anchor
        s.restore()
        row = dict(trial=i, parameters=q, writer_stats=s.writer_stats)
        assert "Principal block probe" in "\n".join(_method_lines(row, "Edit", []))
        assert ("Additional techniques", "principal block probe") in trial_techniques(
            row
        )
        history.append(
            NS(
                number=i,
                values=(0.9, 0.04),
                state=NS(name="COMPLETE"),
                user_attrs=dict(
                    phase="composition", parameters=q, composition=spec, digest=digest
                ),
            )
        )
    combined = next(stream)
    assert next(choose()) == combined
    spec = combined["composition"]
    assert [m["trial"] for m in spec["transfers"]] == [1, 2]
    assert spec["gain"] == 0.25
    digest = s.apply(combined)
    s.restore()
    assert digest and s.apply(combined) == digest
    s.restore()
    history[1].user_attrs["composition"]["gain"] = 0.125
    assert next(choose())["composition"]["gain"] == 0.0625
    history[1].values = (0.4, 0.01)
    assert next(choose())["composition"]["probe"]


def test_disjoint_addition_shares_native_principal_digest():
    from lucid2.search.schedule import principal_locations
    from lucid2.search.composition import candidates
    from lucid2.search.finalists import Finalists

    s = sample()
    p = next(principal_locations(s))
    stock = list(s.local.model.parameters())
    direct = s.apply(p)
    expected = [w.clone() for w in stock]
    s.restore()
    trials = []
    for i, site in enumerate(reversed(p["writers"])):
        part = dict(p, writers=[site])
        digest = s.apply(part)
        s.restore()
        trials.append(
            NS(
                number=i,
                values=(1 - i * 0.1, 0.05),
                user_attrs=dict(parameters=part, digest=digest, matches=10 - i),
            )
        )
    params = next(
        c
        for c in candidates(
            NS(get_trials=lambda **kw: []), trials, s, None, 1, 0.1, Finalists()
        )
        if "donor" in c["composition"]
    )
    merged = s.apply(params)
    assert all(torch.equal(w, e) for w, e in zip(stock, expected))
    assert merged == direct
    s.restore()
    # The storage digest must agree even for a manually constructed edit.
    spec = params["composition"]
    fields = ("anchor_digest", "donor_digest", "gain", "donor")
    params["composition"] = {key: spec[key] for key in fields}
    assert s.apply(params) == direct
    s.restore()


def test_native_digest_ignores_writer_enumeration_order():
    from lucid2.search.schedule import principal_locations

    s = sample()
    p = next(principal_locations(s))
    direct = s.apply(p)
    expected = [w.clone() for w in s.local.model.parameters()]
    s.restore()
    reverse = s.apply(dict(p, writers=p["writers"][::-1]))
    assert all(torch.equal(w, e) for w, e in zip(s.local.model.parameters(), expected, strict=True))
    assert reverse == direct
    s.restore()


def test_omitting_only_reused_writer_removes_reuse_from_trial_and_card():
    from lucid2.search.balance import Observation
    from lucid2.search.schedule import principal_locations, stock_subsets
    from lucid2.reporting.cards import _stock_lines
    from lucid2.reporting.techniques import trial_techniques

    s = discovery_fixture()
    s.principal_sites = {(0, 0), (1, 0)}
    x = s.x[0, 0]
    s.visits[0, 0] = torch.stack([x, x], dim=1)
    p = next(principal_locations(s))
    feature = ("Additional techniques", "all visits of reused writers")
    attrs = dict(parameters=p, mean_kl=.05)
    assert feature in set(trial_techniques(attrs))
    row = Observation(0, attrs, 1., 0.)
    drop, keep = stock_subsets([row], .1)
    assert drop["writers"] == [[1, 0]]
    assert feature in set(trial_techniques({"parameters": keep}))
    assert feature not in set(trial_techniques({"parameters": drop}))
    assert "all visits" in " ".join(_stock_lines(p, {"0.0"}))
    assert "all visits" not in " ".join(_stock_lines(p, {"1.0"}))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_native_composition_retry_matches_independent_replay(dtype, monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import composition
    from lucid2.search.schedule import principal_locations

    monkeypatch.setattr(composition, "_host_room", lambda *args: True)
    session = sample()
    model = session.local.model.to(dtype)
    windows = list(principal_locations(session))

    def state():
        return [w.view(torch.uint8).clone() for w in model.parameters()]

    stock = state()
    for i, j in ((0, 1), (1, 0), (1, 2)):
        anchor = dict(windows[i], strength=0.82, period=2, phase=0, modulation=1.5)
        donor = dict(windows[j], strength=0.39, period=2, phase=0, modulation=1.5)
        ad = session.apply(anchor)
        session.restore()
        dd = session.apply(donor)
        session.restore()

        def run():
            records = []
            for gain in (1.0, 0.5, 0.25):
                spec = dict(anchor_digest=ad, donor=donor, donor_digest=dd, gain=gain)
                digest = session.apply(dict(anchor, composition=spec))
                factors = {
                    name: tuple(t.clone() for t in session.factors[w])
                    for name, w in model.named_parameters() if w in session.factors
                }
                records.append((digest, state(), factors, session.writer_stats.copy()))
                session.restore()
                torch.testing.assert_close(state(), stock, rtol=0, atol=0)
            return records

        expected = run()
        with session.composition_retries(None):
            actual = run()
        for replayed, cached in zip(expected, actual, strict=True):
            assert replayed[0] == cached[0] and replayed[3] == cached[3]
            torch.testing.assert_close(replayed[1:3], cached[1:3], rtol=0, atol=0)


@pytest.mark.parametrize("periodic", [False, True])
def test_first_normalized_stock_window_compares_residual_without_a_winner(periodic):
    from lucid2.search.schedule import principal_locations, scheduler

    s = discovery_fixture()
    if periodic:
        s.memory = {i: object() for i in range(0, 12, 2)}
    s.specs = {i: {j: {"kind": "norm"} for j in (0, 1)} for i in s.writers}
    original = list(principal_locations(s))
    before = scheduler(s, None, 888).principal_plan
    assert all(p["output_mix"] == 0 for p in original)
    i, j = original[0]["writers"][0]
    s.specs[i][j]["rms_scale"] = [1., .5, 2., 1.]
    paired = list(principal_locations(s))
    assert paired == [original[0], dict(original[0], output_mix=1.), *original[1:]]
    assert scheduler(s, None, 888).principal_plan != before
    assert list(principal_locations(s)) == paired


def test_residual_comparison_survives_zero_score_and_resume(tmp_path, monkeypatch):
    import optuna

    from lucid2.search.replay import replay
    from lucid2.search.schedule import scheduler

    monkeypatch.setattr("lucid2.search.schedule._locations", lambda session: ())

    def reopen():
        storage = optuna.storages.JournalStorage(
            optuna.storages.journal.JournalFileBackend(str(tmp_path / "comparison.journal"))
        )
        return optuna.create_study(storage=storage, study_name="comparison", load_if_exists=True,
                                   directions=["maximize", "minimize"])

    def fixture():
        session = discovery_fixture()
        session.specs = {i: {0: {"rms_scale": [1., .5, 2., 1.]}} for i in session.writers}
        return session

    digests = set()
    for mix in (0., 1.):
        s = fixture()
        study = reopen()
        trial = study.ask()
        p = scheduler(s, None, 888, max_kld=.1)(trial, probe_kl=lambda digest: .05)
        assert p["output_mix"] == mix
        trial.set_user_attr("parameters", p)
        trial.set_user_attr("mean_kl", .05)
        digests.add(trial.user_attrs["digest"])
        study.tell(trial, [mix, .05])
        s.restore()
        assert not s.original
    assert len(digests) == 2
    selected = reopen().trials[1].user_attrs
    s = fixture()
    assert replay(s, selected) == selected["digest"]
    s.restore()
