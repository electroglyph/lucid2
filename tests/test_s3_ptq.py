# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
import pytest

torch = pytest.importorskip("torch")
from lucid2.modifiers.shared_subspace_steering.ptq import _round, writer_names


def test_interval_writer_names():
    assert writer_names(2, 4) == ["blk.2.ssm_out.weight", "blk.2.ffn_down.weight"]
    assert writer_names(3, 4)[0] == "blk.3.attn_output.weight"


def test_stochastic_rounding_replays_within_budget():
    codes = torch.zeros(4, 8, 128)
    scale = torch.ones(4, 8)
    limit = torch.tensor(5.0)
    target = codes + 0.2

    def draw(seed):
        return _round(codes, scale, target, limit, seed, False)

    a = draw(17)
    assert 0 < a.norm() <= limit and torch.equal(a, draw(17))
    assert not torch.equal(a, draw(18))
    assert torch.equal(codes, torch.zeros_like(codes))
