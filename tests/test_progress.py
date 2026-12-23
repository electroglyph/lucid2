def test_slow_generation_is_silent(monkeypatch, capsys):
    from types import SimpleNamespace
    from lucid2 import progress
    from lucid2.modifiers.shared_subspace_steering import local

    monkeypatch.setattr(progress, "monotonic", iter([0, 45, 90]).__next__, raising=False)
    monkeypatch.setattr(local, "generation_stops", lambda _: [])
    monkeypatch.setattr(local, "decode_batch", lambda _, ids, *args: ids)
    backend = SimpleNamespace(
        batch_size=2, seed=1, max_tokens=4, draw=lambda rows, *args, **kwargs: rows
    )
    assert local.Local.get_responses_batched(backend, [1, 2, 3]) == [1, 2, 3]
    assert capsys.readouterr().out == ""


def test_default_refinement_budget():
    from inspect import signature
    from lucid2 import realign

    assert signature(realign).parameters["refinement_trials"].default == 20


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
    assert " | RAM 1.00 GiB" == memory_text({"rss_bytes": 2**30})


def test_convergence_uses_unique_locations_and_eligible_screening_scores():
    from lucid2.search.convergence import summary

    history = [
        dict(
            score=score,
            mean_kl=kl,
            parameters={"fit": fit, "location": 0},
            duplicates=1,
            proposal_attempts=2,
        )
        for score, kl, fit in [
            (0.3, 0.01, "regression"),
            (0.4, 0.02, "suppression"),
            (0.9, 0.1, "regression"),
            (0.4, 0.02, "suppression"),
        ]
    ]
    result = summary(history, 0.1, {"plan_counts": {"regression": 3, "suppression": 1}})
    assert result["since_improvement"] == 2
    assert result["duplicate_rate"] == 0.5
    assert result["locations_seen"] == 2 and result["locations_total"] == 4
    assert result["by_fit"] == {"regression": 2, "suppression": 2}


def test_plateau_respects_startup_eligibility_and_cumulative_gains():
    from lucid2.search.convergence import plateau

    rows = [dict(score=s, mean_kl=0.01) for s in (0.2, 0.205, 0.215)]
    assert not plateau(rows, 0.1, 2, 0.01, 0)
    assert plateau(rows, 0.1, 2, 0.02, 0)
    assert not plateau(rows, 0.1, 2, 0.02, 2)
    assert not plateau(rows, 0.001, 2, 0.02, 0)
    rows[-1]["phase"] = "startup"
    assert not plateau(rows, 0.1, 2, 0.02, None)


def test_readable_duration():
    from lucid2.progress import duration
    assert duration(0) == "0s"
    assert duration(59.9) == "1m 00s"
    assert duration(5432) == "1h 30m 32s"
    assert duration(90061) == "1d 01h 01m 01s"


def test_memory_survives_denied_process_stats(monkeypatch):
    import sys
    from types import SimpleNamespace
    from lucid2.progress import memory

    class Denied(Exception):
        pass

    def denied():
        raise Denied

    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(Error=Denied, Process=denied))
    assert isinstance(memory(), dict)


def test_linux_memory_breakdown(tmp_path):
    from lucid2.progress import linux_memory, memory_text

    proc = tmp_path / "proc"
    group = tmp_path / "group"
    proc.mkdir()
    (group / "job").mkdir(parents=True)
    (proc / "status").write_text("RssAnon: 1024 kB\nRssFile: 2048 kB\nRssShmem: 32 kB\n")
    (proc / "cgroup").write_text("0::/job\n")
    (group / "job/memory.current").write_text(str(20 << 30))
    (group / "job/memory.max").write_text(str(32 << 30))
    (group / "job/memory.stat").write_text("anon 123\nfile 456\n")
    fields = linux_memory(proc, group)
    assert fields["rss_anon_bytes"] == 1024**2
    assert fields["rss_file_bytes"] == 2 * 1024**2
    assert fields["rss_shmem_bytes"] == 32 * 1024
    assert fields["cgroup_file_bytes"] == 456
    assert "20.00/32.00 GiB" in memory_text(fields)
    (group / "job/memory.max").write_text("max")
    assert "cgroup_limit_bytes" not in linux_memory(proc, group)
    assert linux_memory(tmp_path / "missing", group) == {}


def test_memory_with_hidden_process_cgroup(tmp_path):
    from lucid2.progress import linux_memory

    (tmp_path / "memory.current").write_text("1024")
    (tmp_path / "memory.max").write_text("2048")
    assert linux_memory(tmp_path / "missing", tmp_path) == {
        "cgroup_current_bytes": 1024,
        "cgroup_limit_bytes": 2048,
    }
