# SPDX-License-Identifier: Apache-2.0
"""Generation primitives shared by CUDA and ROCm."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA or ROCm required"
)


@pytest.mark.parametrize("channels,taps,bias", [(257, 3, True), (8192, 4, False)])
@torch.no_grad()
def test_causal_step(channels, taps, bias):
    from lucid2.modifiers.shared_subspace_steering.conv_step import step

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    state = rand(2, channels, taps)
    w = rand(channels, taps)
    b = rand(channels) if bias else None
    for _ in range(3):
        x = rand(2, channels, 1)
        expected = torch.cat([state[:, :, 1:], x], -1)
        ref = torch.nn.functional.conv1d(expected, w[:, None], b, groups=channels)
        y = step(x, state, w, b, "silu")
        assert torch.equal(state, expected)
        torch.testing.assert_close(
            y, torch.nn.functional.silu(ref), atol=0.002, rtol=0.01
        )
    assert step(x, state, w, b, "relu") is None
    assert torch.equal(state, expected)
