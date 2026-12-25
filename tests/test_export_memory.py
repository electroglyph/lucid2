import pytest
import torch

from lucid2.search import runner


def test_release_cached_gpu_memory_before_reload(monkeypatch, tmp_path):
    events = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("release"))

    def load(*args):
        events.append("reload")
        raise ValueError("insufficient memory")

    monkeypatch.setattr(runner, "_load", load)
    with pytest.raises(ValueError, match="insufficient memory"):
        runner.verify_export(tmp_path, None, False, False, None, {}, None)
    assert events == ["release", "reload"]
