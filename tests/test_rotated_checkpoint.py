# SPDX-License-Identifier: Apache-2.0
"""Opt-in projection checks with local packed weights and synthetic inputs."""

import os

import pytest

torch = pytest.importorskip("torch")


@torch.no_grad()
def test_rotated_checkpoint_products(monkeypatch):
    path = os.getenv("LUCID2_ROTATED_CHECKPOINT")
    if not path:
        pytest.skip("Set LUCID2_ROTATED_CHECKPOINT to a local rotated archive")
    if not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm required")
    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering import ternary_archive, ternary_codec, ternary_linear

    monkeypatch.setenv("LUCID2_TRITON_DECODE", "1")
    monkeypatch.setenv("LUCID2_ROTATED_CACHE_GIB", "0")
    model, _ = ternary_archive.load(path, "cuda")
    layers = [m for m in model.modules() if isinstance(m, ternary_linear.RotatedLinear)]
    assert layers and all(m.backend for m in layers)
    generator = torch.Generator(device="cuda").manual_seed(143)
    errors = []

    def relative(actual, expected):
        return (actual.double() - expected.double()).norm() / expected.double().norm().clamp_min(1e-20)

    for m in layers:
        width = m.in_features
        x = torch.randn(7, 1, 2 * width, device="cuda", dtype=torch.bfloat16, generator=generator)[..., ::2]
        output = m(x)
        pair = m(x[:2])
        if m.bias is None:
            assert torch.equal(pair, torch.cat([m(x[:1]), m(x[1:2])]))
        for rows, weight in m.blocks(getattr(m, "s3_storage", None)):
            # Check every output column independently of the fused store.
            product = ternary_linear._fp32_product(x, weight.T)
            if m.bias is not None:
                product += m.bias[rows]
            assert torch.equal(output[..., rows], product.bfloat16())

            # Re-decode the last rows of every tile, including the short tail,
            # with PyTorch and use FP64 accumulation for the reference.
            end = rows.start + len(weight)
            sample = slice(max(rows.start, end - 8), end)
            if m.bits:
                ref = ternary_codec.decode_table(m.q[sample], m.s[sample], m.d, m.bits)
            else:
                q, g, s = m.parts(m.s3_storage)
                ref = ternary_codec.decode(q, g[sample], s[sample], m.r[sample], m.d, sample.start * width)
            expected = x.double() @ ref.double().T
            if m.bias is not None:
                expected += m.bias[sample].double()
            expected = expected.bfloat16()
            errors.append(torch.stack((
                relative(weight[-len(ref):], ref),
                relative(output[..., sample], expected),
                relative(pair[..., sample], expected[:2]),
            )))
    worst = torch.stack(errors).amax(0)
    assert (worst < worst.new_tensor([.001, .008, .008])).all(), worst
