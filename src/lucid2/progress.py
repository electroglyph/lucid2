"""Live generation feedback without inspecting prompts or synchronizing the GPU."""

from threading import Event, Thread
from time import monotonic


def report(line):
    print(f"[lucid2] {line}", flush=True)


def generation_batches(total, size, *, interval=15):
    """Report the current batch even when a backend blocks until generation ends."""
    done = Event()
    started = monotonic()
    current = 0

    def heartbeat():
        while not done.wait(interval):
            first = current
            report(
                f"Generating rows {first + 1}-{min(total, first + size)}/{total} | "
                f"{first} completed | elapsed {monotonic() - started:.1f}s"
            )

    worker = Thread(target=heartbeat, daemon=True)
    worker.start()
    try:
        for current in range(0, total, size):
            yield current
    finally:
        done.set()
        worker.join()
    if monotonic() - started >= interval:
        report(f"Generated {total}/{total} rows in {monotonic() - started:.1f}s")
