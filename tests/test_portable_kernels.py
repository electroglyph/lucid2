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


@pytest.mark.parametrize("width,values", [(64, 32), (128, 128)])
@torch.no_grad()
def test_grouped_delta(width, values):
    from lucid2.modifiers.shared_subspace_steering.gated_delta import decode

    torch.manual_seed(23)
    state = torch.randn(3, 4, width, values, device="cuda")
    ref = state.clone()
    for _ in range(6):
        q, k = torch.randn(2, 3, 1, 2, width, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(3, 1, 4, values, device="cuda", dtype=q.dtype)
        g = -torch.rand(3, 1, 4, device="cuda")
        b = torch.rand_like(g)
        old = state.clone()
        y, new = decode(q, k, v, g, b, state)
        assert torch.equal(state, old)
        state = new
        q, k = [z.float().squeeze(1).repeat_interleave(2, 1) for z in (q, k)]
        q, k = [z * torch.rsqrt((z * z).sum(-1, keepdim=True) + 1e-6) for z in (q, k)]
        ref = ref * g[:, 0, :, None, None].exp()
        delta = (v[:, 0].float() - (ref * k[..., None]).sum(-2)) * b[:, 0, :, None]
        ref = ref + k[..., None] * delta.unsqueeze(-2)
        expected = (ref * (q[..., None] * width**-0.5)).sum(-2)
        torch.testing.assert_close(ref, state, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(y[:, 0].float(), expected, atol=0.001, rtol=0.005)
