"""Read only connection weights from an optional local consolidated checkpoint."""

import json
import os
from pathlib import Path

import pytest


def test_checkpoint_stream_retention():
    root = os.environ.get("LUCID2_STREAM_CHECKPOINT")
    if not root:
        pytest.skip("Set LUCID2_STREAM_CHECKPOINT to a consolidated checkpoint")
    torch = pytest.importorskip("torch")
    from safetensors import safe_open

    from lucid2.modifiers.shared_subspace_steering.hybrid_decoder import (
        Block,
        Connection,
        layout,
    )
    from lucid2.modifiers.shared_subspace_steering.streams import (
        stream_retention,
        window_injection,
    )

    root = Path(root)
    config = json.loads((root / "params.json").read_text())
    files = json.loads((root / "consolidated.safetensors.index.json").read_text())[
        "weight_map"
    ]
    forget = config["residual"]["wide_residual"]["retention"]["max_forget"]

    def read(key):
        with safe_open(root / files[key], framework="pt") as shard:
            return shard.get_tensor(key)

    layers = []
    injection = {}
    for i, _, ff in layout(config):
        block = Block.__new__(Block)
        torch.nn.Module.__init__(block)
        block.attn_hc = Connection(read, f"layers.{i}.attention_connection", forget)
        mix = block.attn_hc.mix
        block.mlp = None
        if ff:
            j = i + int(ff == "-")
            block.mlp_hc = Connection(read, f"layers.{j}.ffn_connection", forget)
            block.mlp = torch.nn.Identity()
            mix = mix * block.mlp_hc.keep
        injection[len(layers)] = mix.unsqueeze(0)
        layers.append(block)

    retention = stream_retention(layers, injection)
    last = len(layers) - 1
    for end in range(1, len(layers)):
        actual = window_injection(injection, list(range(end + 1)), retention)
        expected = injection[end]
        torch.testing.assert_close(actual[end], expected)
        for i in reversed(range(end)):
            expected = injection[i]
            for block in layers[i + 1 : end + 1]:
                expected = expected * block.attn_hc.keep
                if block.mlp is not None:
                    expected = expected * block.mlp_hc.keep
            torch.testing.assert_close(actual[i], expected, atol=1e-10, rtol=1e-5)
    sparse = window_injection(injection, [0, last], retention)
    torch.testing.assert_close(sparse[0], actual[0], atol=1e-10, rtol=1e-5)
    assert window_injection(injection, [last], retention) is injection
    assert stream_retention([object()], injection) is None
    with pytest.raises(ValueError, match="Incomplete"):
        stream_retention([layers[0], object()], injection)
