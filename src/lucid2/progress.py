"""Live generation feedback without inspecting prompts or synchronizing the GPU."""

from pathlib import Path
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
        last_reported = None
        while not done.wait(interval):
            first = current
            if first == last_reported:
                continue
            last_reported = first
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


def linux_memory(proc=Path("/proc/self"), root=Path("/sys/fs/cgroup")):
    """Measure process pages separately from the shared cgroup v2 charge."""
    fields = {}

    def read(path):
        try:
            return path.read_text().strip()
        except (OSError, UnicodeError):
            return ""

    names = {
        "RssAnon:": "anon",
        "RssFile:": "file",
        "RssShmem:": "shmem",
        "VmSwap:": "swap",
    }
    for line in read(proc / "status").splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] in names and parts[1].isdigit():
            fields[f"rss_{names[parts[0]]}_bytes"] = int(parts[1]) * 1024
    # Some sandboxed runtimes expose a mounted hierarchy but no process entry.
    membership = read(proc / "cgroup").splitlines()
    for line in membership or ["0::/"]:
        if not line.startswith("0::/"):
            continue
        relative = Path(line[4:])
        group = root if relative.is_absolute() or ".." in relative.parts else root / relative
        if not (group / "memory.current").is_file():
            group = root
        for source, name in (
            ("current", "current"),
            ("max", "limit"),
            ("swap.current", "swap"),
        ):
            value = read(group / f"memory.{source}")
            if value.isdigit():
                fields[f"cgroup_{name}_bytes"] = int(value)
        for item in read(group / "memory.stat").splitlines():
            parts = item.split()
            if (
                len(parts) == 2
                and parts[0] in {"anon", "file", "kernel", "shmem", "inactive_file"}
                and parts[1].isdigit()
            ):
                fields[f"cgroup_{parts[0]}_bytes"] = int(parts[1])
    return fields


def memory():
    """Report process RSS and the current torch device's allocator in bytes."""
    import sys

    fields = linux_memory() if sys.platform == "linux" else {}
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
    if "cgroup_current_bytes" in fields and "cgroup_limit_bytes" in fields:
        text += f" | cgroup {fields['cgroup_current_bytes'] / gib:.2f}/{fields['cgroup_limit_bytes'] / gib:.2f} GiB"
    if "vram_bytes" in fields:
        text += (
            f" | VRAM {fields['vram_bytes'] / gib:.2f} GiB allocated, "
            f"{fields['reserved_bytes'] / gib:.2f} reserved, {fields['peak_vram_bytes'] / gib:.2f} peak"
        )
    return text
