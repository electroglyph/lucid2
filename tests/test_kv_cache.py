# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
cache = pytest.importorskip("transformers.cache_utils")
from lucid2.modifiers.shared_subspace_steering import fast_decode, kv_cache


@pytest.mark.parametrize("sliding", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_append(monkeypatch, device, sliding):
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("requires GPU")
        pytest.importorskip("triton")
        from lucid2.modifiers.shared_subspace_steering.kv_append import append
    else:

        def append(k, v, a, b, pos):
            a[:, :, pos : pos + 1].copy_(k)
            b[:, :, pos : pos + 1].copy_(v)

        monkeypatch.setattr(kv_cache, "_compatible", lambda k, v, *args: k.size(2) == 1)

    def make():
        return cache.DynamicSlidingWindowLayer(9) if sliding else cache.DynamicLayer()

    original = make()
    layer = make()
    cls = type(layer)
    update = kv_cache.bind(cls, cls.update, append, sliding)
    gen = torch.Generator().manual_seed(89)
    with torch.no_grad():
        for i in range(270):
            n = 12 if i in (0, 150) else 1
            k, v = torch.randn(2, 2, 3, n, 128, generator=gen).to(
                device, torch.bfloat16
            )
            expected = original.update(k, v)
            actual = update(layer, k, v)
            if i == 1:
                addr = layer.keys.untyped_storage().data_ptr()
            if i == 2:
                assert layer.keys.untyped_storage().data_ptr() == addr
            assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
            assert torch.equal(layer.keys, original.keys)
            assert torch.equal(layer.values, original.values)
            assert layer.get_mask_sizes(1) == original.get_mask_sizes(1)
            if i == 140:
                for item in (layer, original):
                    item.reorder_cache(torch.tensor([1, 0], device=device))
            if i == 267 and sliding:
                original.activate_past_recording()
                layer.activate_past_recording()


def test_dispatch(monkeypatch):
    name = kv_cache.__package__ + ".kv_append"
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setitem(sys.modules, name, None)
    model = SimpleNamespace(generate=lambda: None)
    targets = {}
    kv_cache.install(model, targets, "cuda")
    assert not targets
    monkeypatch.setitem(sys.modules, name, SimpleNamespace(append=lambda *args: None))
    kv_cache.install(model, targets, "cuda")
    assert len(targets) == 2
    original = cache.DynamicLayer.update
    with (
        pytest.raises(RuntimeError, match="abort"),
        fast_decode.accelerated(tuple(targets.items())),
    ):
        assert cache.DynamicLayer.update is not original
        raise RuntimeError("abort")
    assert cache.DynamicLayer.update is original


def test_failed_reservation_keeps_original_history(monkeypatch):
    layer = cache.DynamicLayer()
    x = torch.arange(64).reshape(1, 1, 1, 64).float()
    layer.update(x, -x)
    monkeypatch.setattr(kv_cache, "_compatible", lambda *args: True)

    def fail(*args, **kwargs):
        raise torch.OutOfMemoryError()

    monkeypatch.setattr(torch.Tensor, "new_empty", fail)
    update = kv_cache.bind(cache.DynamicLayer, cache.DynamicLayer.update, None, False)
    k, v = update(layer, x + 1, -x - 1)
    assert torch.equal(k, torch.cat((x, x + 1), 2))
    assert torch.equal(v, -k)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@torch.no_grad()
def test_negative_cache_views():
    pytest.importorskip("triton")
    from lucid2.modifiers.shared_subspace_steering.kv_append import append

    layer = cache.DynamicLayer()
    x = torch.ones(2, 2, 1, 128, device="cuda", dtype=torch.bfloat16)
    layer.update(x, x)
    update = kv_cache.bind(type(layer), type(layer).update, append, False)
    k, v = update(layer, x, torch._neg_view(x))
    assert torch.equal(k, torch.cat((x, x), 2))
    assert torch.equal(v, torch.cat((x, -x), 2))
