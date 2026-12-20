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
