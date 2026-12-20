"""Live generation feedback without inspecting prompts or synchronizing the GPU."""

from threading import Event, Thread
from time import monotonic


def duration(seconds):
    minutes, seconds = divmod(max(0, round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    days, hours = divmod(hours, 24)
    if days:
        return f"{days}d {hours:02}h {minutes:02}m {seconds:02}s"
    if hours:
        return f"{hours}h {minutes:02}m {seconds:02}s"
    if minutes:
        return f"{minutes}m {seconds:02}s"
    return f"{seconds}s"


def report(line):
    print(f"[lucid2] {line}{memory_text(memory())}", flush=True)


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
                f"{first} completed | elapsed {duration(monotonic() - started)}"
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
        report(f"Generated {total}/{total} rows in {duration(monotonic() - started)}")


def memory():
    """Report process RSS and the current torch device's allocator in bytes."""
    import sys

    fields = {}
    try:
        import psutil
    except ImportError:
        pass
    else:
        try:
            fields["rss_bytes"] = psutil.Process().memory_info().rss
        except (psutil.Error, OSError):
            pass
    if "rss_bytes" not in fields:
        try:
            import os

            with open("/proc/self/statm") as stats:
                fields["rss_bytes"] = int(stats.read().split()[1]) * os.sysconf(
                    "SC_PAGE_SIZE"
                )
        except (OSError, ValueError, IndexError, AttributeError):
            pass
    gpu = getattr(sys.modules.get("torch"), "cuda", None)
    if gpu is not None and gpu.is_initialized():
        try:
            fields.update(
                vram_bytes=gpu.memory_allocated(),
                reserved_bytes=gpu.memory_reserved(),
                peak_vram_bytes=gpu.max_memory_allocated(),
            )
        except RuntimeError:
            pass
    return fields


def memory_text(fields):
    gib = 1024**3
    text = ""
    if "rss_bytes" in fields:
        text += f" | RAM {fields['rss_bytes'] / gib:.2f} GiB"
    if "vram_bytes" in fields:
        text += (
            f" | VRAM {fields['vram_bytes'] / gib:.2f} GiB allocated, "
            f"{fields['reserved_bytes'] / gib:.2f} reserved, {fields['peak_vram_bytes'] / gib:.2f} peak"
        )
    return text
