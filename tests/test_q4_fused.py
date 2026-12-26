# SPDX-License-Identifier: Apache-2.0
"""Dispatch and synthetic numerical checks for fractional Q4 inference."""

import sys
from types import ModuleType

import pytest

torch = pytest.importorskip("torch")
from lucid2.modifiers import shared_subspace_steering as backend
from lucid2.modifiers.shared_subspace_steering import q4_linear, q4_runtime


def test_fused_dispatch(monkeypatch):
    path = backend.__name__ + ".q4_fused"
    monkeypatch.delattr(backend, "q4_fused", raising=False)
    monkeypatch.setitem(sys.modules, path, None)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.delenv("LUCID2_Q4_FUSED", raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 0))
    assert not q4_linear.fused_available("cuda")
    monkeypatch.setitem(sys.modules, path, ModuleType(path))
    assert q4_linear.fused_available("cuda")
    assert not q4_linear.fused_available("cpu")
    monkeypatch.setenv("LUCID2_Q4_FUSED", "0")
    assert not q4_linear.fused_available("cuda")
    monkeypatch.delenv("LUCID2_Q4_FUSED")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (7, 5))
    assert not q4_linear.fused_available("cuda")
    monkeypatch.setattr(torch.version, "hip", "6")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert q4_linear.fused_available("cuda")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert not q4_linear.fused_available("cuda")


@pytest.fixture
def gpu(monkeypatch):
    monkeypatch.delenv("LUCID2_Q4_FUSED", raising=False)
    if not torch.cuda.is_available() or not q4_linear.fused_available("cuda"):
        pytest.skip("requires BF16 GPU and Triton")
    gen = torch.Generator().manual_seed(25)
    codes = torch.randint(256, (4096, 256), generator=gen, dtype=torch.uint8)
    scale = torch.rand(4096, 2, generator=gen).half() * .01 + .001
    offset = torch.rand(4096, 2, generator=gen).half() - 8
    layer = torch.nn.Linear(512, 4096, bias=False, device="meta")
    return q4_linear.FractionalLinear(layer, (codes, scale, offset), "cuda")


@pytest.mark.parametrize("width", [256, 6656, 19968, 32768])
def test_activation_grid(gpu, width):
    x = torch.randn(9, width, generator=torch.Generator().manual_seed(11)).bfloat16().cuda()
    x[0].zero_()
    x[1].mul_(1e-7)
    x[2, :4] = x.new_tensor([127., .5, 1.5, -2.5])
    x[3, 0] = float("nan")
    x[4, 0] = float("inf")
    x[5].mul_(1e10)
    actual = q4_runtime._activation(gpu, (), {"input": x})[1]["input"]
    gpu.fused_q4 = False
    expected = q4_runtime._activation(gpu, (x,), {})[0][0]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize("rows", [1, 15, 32, 33])
def test_multiply_and_restore(gpu, rows, monkeypatch):
    from lucid2.modifiers.shared_subspace_steering import q4_fused

    calls = []
    kernel = q4_fused.linear

    def record(*args):
        calls.append(True)
        return kernel(*args)

    monkeypatch.setattr(q4_fused, "linear", record)
    stock = gpu.s3_storage.clone()
    x = torch.randn(rows, 1, 512, generator=torch.Generator().manual_seed(7)).bfloat16().cuda()
    x.requires_grad_()
    y = gpu(x)
    assert len(calls) == int(rows <= 32)
    ref = torch.nn.functional.linear(x, gpu.weight)
    torch.testing.assert_close(y, ref, atol=.016, rtol=.01)
    y.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(y) @ gpu.weight)
    gpu.parts()[0].zero_()
    assert not torch.equal(gpu(x), y)
    gpu.s3_storage.copy_(stock)
    assert torch.equal(gpu(x), y)
    calls.clear()
    gpu(x.expand(rows, 2, 512))
    gpu.bias = torch.nn.Parameter(x.new_zeros(4096), requires_grad=False)
    gpu(x)
    assert not calls


def test_negative_input_view(gpu):
    x = torch._neg_view(torch.ones(1, 512, device="cuda", dtype=torch.bfloat16))
    actual = q4_runtime._activation(gpu, (x,), {})[0][0]
    result = gpu(x)
    gpu.fused_q4 = False
    assert torch.equal(actual, q4_runtime._activation(gpu, (x,), {})[0][0])
    assert torch.equal(result, gpu(x))


def test_long_product_cancellation(gpu):
    from lucid2.modifiers.shared_subspace_steering import q4_fused

    # Unit weights. The outer tiles cancel exactly. Each interior tile
    # contributes 2**-18, but individual terms are below one FP32 ulp at 1.
    k = 19968
    codes = torch.zeros(64, k // 2, device="cuda", dtype=torch.uint8)
    grid = torch.ones(64, k // 256, device="cuda", dtype=torch.float16)
    x = torch.zeros(1, k, device="cuda", dtype=torch.bfloat16)
    x[:, 128:-128] = 2**-25
    x[0, 0], x[0, -1] = 1, -1
    result = q4_fused.linear(x, codes, grid, grid)
    assert torch.equal(result, x.double().sum().bfloat16().expand_as(result))
