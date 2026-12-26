# SPDX-License-Identifier: Apache-2.0
"""Generation-local append buffers for Transformers dynamic attention caches."""

import torch


def _compatible(k, v, keys, values):
    return (
        not torch.is_grad_enabled()
        and k.is_cuda
        and k.ndim == 4
        and k.size(2) == 1
        and k.size(3) in (64, 128, 256)
        and k.numel() > 0
        and k.dtype in (torch.bfloat16, torch.float16)
        and k.is_contiguous()
        and v.is_contiguous()
        and not k.is_neg()
        and not v.is_neg()
        and v.shape == k.shape
        and keys.ndim == 4
        and keys.shape == values.shape
        and keys.shape[:2] == k.shape[:2]
        and keys.size(3) == k.size(3)
        and all(t.device == k.device and t.dtype == k.dtype for t in (v, keys, values))
    )


def bind(cls, original, append, sliding):
    # One dictionary per generation. A reordering, crop or offload replaces
    # the layer views and invalidates the saved write position.
    buffers = {}

    def update(self, key_states, value_states, *args, **kwargs):
        k, v = key_states, value_states
        if (
            type(self) is not cls
            or not self.is_initialized
            or not isinstance(k, torch.Tensor)
            or not isinstance(v, torch.Tensor)
            or (sliding and (self.record_past or self.sliding_window <= 1))
            or not _compatible(k, v, self.keys, self.values)
        ):
            buffers.pop(id(self), None)
            return original(self, k, v, *args, **kwargs)

        entry = buffers.get(id(self))
        if entry is not None and entry[0] is self.keys and entry[1] is self.values:
            _, _, a, b, pos = entry
        else:
            a = None
        if a is None or pos == a.size(2):
            pos = self.keys.size(2)
            # Keep spare capacity bounded for large batches and many KV heads.
            spare = min(128, (8 << 20) // (2 * k.numel() * k.element_size()))
            if spare < 2:
                buffers.pop(id(self), None)
                return original(self, k, v, *args, **kwargs)
            shape = (*k.shape[:2], pos + spare, k.size(3))
            try:
                a = k.new_empty(shape)
                b = v.new_empty(shape)
            except torch.OutOfMemoryError:
                buffers.pop(id(self), None)
                del a
                return original(self, k, v, *args, **kwargs)
            a[:, :, :pos].copy_(self.keys)
            b[:, :, :pos].copy_(self.values)
        append(k, v, a, b, pos)
        end = pos + 1
        start = pos - self.keys.size(2)
        keys, values = a[:, :, start:end], b[:, :, start:end]
        if sliding:
            self.cumulative_length += 1
            self.keys = keys[:, :, 1 - self.sliding_window :]
            self.values = values[:, :, 1 - self.sliding_window :]
        else:
            self.keys, self.values = keys, values
        buffers[id(self)] = self.keys, self.values, a, b, end
        return keys, values

    update.new_generation = lambda: bind(cls, original, append, sliding)
    return update


def _matches(cls, sliding):
    """Check the installed cache protocol on private tensors before patching."""
    try:
        layer = cls(sliding_window=3) if sliding else cls()
        x = torch.arange(4, device="cpu").float().view(1, 1, 4, 1)
        layer.update(x, -x)
        k, v = layer.update(x[:, :, :1], -x[:, :, :1])
        full = torch.cat((x[:, :, -2:] if sliding else x, x[:, :, :1]), dim=2)
        stored = full[:, :, -2:] if sliding else full
        return (
            layer.is_initialized
            and layer.get_seq_length() == 5
            and (
                not sliding or (not layer.record_past and layer.cumulative_length == 5)
            )
            and torch.equal(k, full)
            and torch.equal(v, -full)
            and torch.equal(layer.keys, stored)
            and torch.equal(layer.values, -stored)
        )
    except (TypeError, AttributeError, ValueError, RuntimeError):
        return False


def install(model, targets, device):
    if device is None or not callable(getattr(model, "generate", None)):
        return
    try:
        from transformers.cache_utils import DynamicLayer, DynamicSlidingWindowLayer

        from .kv_append import append
    except (ImportError, OSError):
        return
    for cls, sliding in ((DynamicLayer, False), (DynamicSlidingWindowLayer, True)):
        if _matches(cls, sliding):
            targets[cls, "update"] = bind(cls, cls.update, append, sliding)
