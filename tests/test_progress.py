from threading import Event


def test_live_batch_heartbeat_and_cleanup(monkeypatch):
    from lucid2 import progress

    seen = Event()
    lines = []

    def report(line):
        lines.append(line)
        seen.set()

    monkeypatch.setattr(progress, "report", report)
    batches = progress.generation_batches(3, 2, interval=0.01)
    assert next(batches) == 0
    assert seen.wait(2)
    assert "1-2/3" in lines[0]
    assert list(batches) == [2]
    assert "3/3" in lines[-1]


def test_memory_reports_process_and_allocator_without_initializing_cuda(monkeypatch):
    import sys
    from types import SimpleNamespace as NS
    from lucid2.progress import memory, memory_text

    gpu = NS(is_initialized=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", NS(cuda=gpu))
    assert "vram_bytes" not in memory()
    gpu.is_initialized = lambda: True
    gpu.memory_allocated = lambda: 2**30
    gpu.memory_reserved = lambda: 2**31
    gpu.max_memory_allocated = lambda: 2**31
    fields = memory()
    assert fields["vram_bytes"] == 2**30
    assert "VRAM 1.00" in memory_text(fields)
    assert "RAM 1.00" in memory_text({"rss_bytes": 2**30})
