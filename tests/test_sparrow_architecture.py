# SPDX-License-Identifier: Apache-2.0
from collections import Counter
from types import SimpleNamespace as NS

import pytest
torch = pytest.importorskip("torch")

from lucid2.modifiers.shared_subspace_steering import sparrow
from lucid2.search.schedule import token_variant
from lucid2.search.replay import replay


def layout():
    g = {i: torch.zeros(4, 4, 8) for i in range(40)}
    return NS(g=g, b={i: x + 1 for i, x in g.items()}, injection=True,
              sparrow_protocol=8, sparrow_sites=tuple(g),
              sparrow_ff_sites=tuple((i, 1) for i in reversed(g)),
              sparrow_recurrent={i for i in g if i % 4 != 3})


def test_filtered_windows_cover_hybrid_layout():
    s = layout()
    plan = list(sparrow.locations(s))
    keys = {(p["source"], tuple(map(tuple, p["writers"]))) for p in plan}
    assert len(plan) == len(keys)
    assert Counter(p.get("attention_group") for p in plan) == {None: 1242, "recurrent": 245, "other": 62}
    assert {p.get("attention_group") for p in plan[:6]} == {None, "recurrent", "other"}
    for p in plan:
        if "attention_group" in p:
            sparrow.validate(s, p)
            assert len(p["writers"]) > 1
            assert all((i in s.sparrow_recurrent) == (p["attention_group"] == "recurrent")
                       and not j for i, j in p["writers"])
    s.sparrow_protocol = 7
    assert len(list(sparrow.locations(s))) == 1242


def test_real_router_fixture():
    from test_s3_memory import fused_session

    s = fused_session(False, sparrow=True)
    assert set(s.sparrow_routers) == {0, 1}
    p = next(p for p in sparrow.locations(s) if p["writers"] == [[1, 0], [0, 0]])
    trial = NS(number=1, value=.8, user_attrs=dict(parameters=p, mean_kl=.002))
    protected, parent = token_variant(s, [trial], [trial], .01)
    assert protected == dict(p, protect_router=True) and parent == 1
    assert token_variant(s, [trial], [trial], .001) is None
    stock = {k: w.clone() for k, w in s.local.model.named_parameters()}
    digest = s.apply(protected)
    stats = s.sparrow_stats
    assert digest and sorted(stats["router_layers"]) == [0, 1]
    for i, weight in s.sparrow_routers.items():
        axes, _ = s.factors[s.writers[i][0].weight]
        assert (weight.float() @ axes).norm() < 1e-5
    s.restore()
    s.release_caches()
    assert replay(s, dict(parameters=protected, sparrow_stats=stats)) == digest
    s.restore()
    assert all(torch.equal(w, stock[k]) for k, w in s.local.model.named_parameters())


def test_projection_keeps_dependent_contrasts_and_rejects_collapse():
    from lucid2.modifiers.shared_subspace_steering import routing
    from lucid2.modifiers.shared_subspace_steering.projection import IneligibleFit

    weight = torch.eye(6)[:2]
    axis = torch.tensor([[1., 0., 2., 1., 0., 0.], [2., 0., 4., 2., 0., 0.]])
    protected = routing.protect(axis, weight)
    torch.testing.assert_close(protected @ axis.T, axis @ axis.T)
    torch.testing.assert_close(protected @ weight.T, torch.zeros(2, 2))
    with pytest.raises(IneligibleFit):
        routing.protect(weight, weight)


def test_router_detection_depends_on_output_and_order():
    from lucid2.modifiers.shared_subspace_steering import routing

    class Select(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.arbitrary = torch.nn.Parameter(torch.eye(5)[:3])
            self.corrupt = False

        def forward(self, x):
            y = x @ self.arbitrary.T
            ids = y.argmax(-1, keepdim=True)
            return y, (ids + int(self.corrupt)) % 3

    layer = torch.nn.Sequential(torch.nn.Linear(5, 5), Select())
    x = torch.eye(5)
    def discover(reverse=False):
        result = {}
        with routing.observe([layer], {0: [layer[0]]}, result):
            if reverse:
                layer[1](x)
                layer[0](x)
            else:
                layer(x)
        assert not any(m._forward_hooks for m in layer.modules())
        return result
    assert discover()[0] is layer[1].arbitrary
    assert not discover(True)
    layer[1].corrupt = True
    assert not discover()


def test_filtered_window_fits_and_reloads(tmp_path):
    from test_s3_memory import fused_wrapper
    from lucid2 import S3Settings
    from lucid2.modifiers.shared_subspace_steering.engine import Session

    local = fused_wrapper(False)
    config = local.model.config
    config.num_hidden_layers = 4
    config.layer_types = ["linear_attention", "indexed_attention"] * 2
    local.model = type(local.model)(config).eval()
    local.get_layers = lambda: local.model.model.layers
    local.batch_size = 2
    local.settings = S3Settings(batch_size=2, sparrow=True, reasoning_calibration=False)
    local.batch = lambda rows: dict(input_ids=torch.stack([r.user for r in rows]),
                                    attention_mask=torch.ones(len(rows), 8, dtype=torch.long))
    local.get_logits = lambda rows: local.model(**local.batch(rows), use_cache=False).logits[:, -1]
    rows = list(torch.randint(3, 120, (8, 8)))
    s = Session(local, rows[:4], rows[4:])
    assert s.sparrow_recurrent == {0, 2}
    s.sparrow_refinement = 2
    plan = list(sparrow.locations(s))
    for group in ("recurrent", "other"):
        p = next(p for p in plan if p.get("attention_group") == group)
        p = dict(p, protect_router=True)
        from lucid2.search.sparrow_refine import _subsets
        from types import SimpleNamespace
        for q in _subsets(SimpleNamespace(user_attrs={"parameters": p}), s):
            digest = s.apply(q)
            assert digest and s.sparrow_stats["router_layers"] == [q["writers"][0][0]]
            row = dict(parameters=q, sparrow_stats=s.sparrow_stats)
            s.restore()
            s.release_caches()
            assert replay(s, row) == digest
            s.restore()
        with pytest.raises(ValueError):
            s.apply(dict(p, attention_group="other" if group == "recurrent" else "recurrent"))
        digest = s.apply(p)
        assert digest
        row = dict(parameters=p, sparrow_stats=s.sparrow_stats)
        local.model.save_pretrained(tmp_path)
        clone = type(local.model).from_pretrained(tmp_path, attn_implementation="eager")
        assert all(torch.equal(v, clone.state_dict()[k]) for k, v in local.model.state_dict().items())
        s.restore()
        s.release_caches()
        assert replay(s, row) == digest
        s.restore()


def test_router_residual_includes_off_axis_displacement():
    from lucid2.modifiers.shared_subspace_steering import routing

    axis = torch.eye(3)[:2]
    axes = {0: axis + torch.tensor([[0., 0., .5], [0., 0., -.5]])}
    residual = torch.ones(5, 2, 2, dtype=torch.double)
    reach = torch.ones(5, 2, dtype=torch.double)
    prediction = torch.tensor([[.7, .1]]).expand(5, 2)
    expected = residual @ axis.double() + reach[..., None] * (prediction @ (axis - axes[0]))[:, None, :]
    energy = routing.residual_energy(residual, axis, axes, {0: (reach, prediction)})
    torch.testing.assert_close(energy, expected.square().sum())


def test_resume_protected_schedule(tmp_path):
    pytest.importorskip("optuna")
    from lucid2.search.schedule import scheduler
    from lucid2.search.study import _open_study
    from test_s3_memory import fused_session

    def run(name, stop):
        session = fused_session(False, sparrow=True)
        propose = scheduler(session, None, 19, max_kld=.01, sparrow_trials=10)
        assert propose.sparrow_trials == 10
        path = tmp_path / name
        path.mkdir(exist_ok=True)
        study = _open_study(path, directions=["maximize", "minimize"])
        for j in range(len(study.trials), stop):
            trial = study.ask()
            trial.set_user_attr("sparrow_attempt", True)
            p = propose(trial)
            trial.set_user_attr("parameters", p)
            trial.set_user_attr("mean_kl", .003)
            session.restore()
            study.tell(trial, [.8 if p.get("protect_router") else .5, .003])
        return [(t.user_attrs["parameters"], t.user_attrs["digest"]) for t in study.trials]

    full = run("full", 10)
    assert run("split", 4) == full[:4]
    assert run("split", 10) == full
    assert len({digest for _, digest in full}) == len(full)
    assert any(p.get("protect_router") for p, _ in full)


def test_recurrent_layout_follows_owner_after_rename():
    from test_s3_memory import fused_wrapper
    from lucid2.modifiers.shared_subspace_steering.properties import recurrent_output

    recurrent, indexed = fused_wrapper(False).get_layers()
    owner = recurrent.linear_attn
    writer = owner.out_proj
    assert recurrent_output(recurrent, writer)
    del recurrent.linear_attn
    recurrent.renamed = owner
    assert recurrent_output(recurrent, writer)
    assert not recurrent_output(indexed, indexed.self_attn.o_proj)
    owner.conv1d = torch.nn.Identity()
    assert not recurrent_output(recurrent, writer)
