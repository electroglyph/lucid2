import os
import sys
from types import SimpleNamespace

import pytest

from lucid2.cli import main

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux ROCm diagnostics")

WARNING = """In file included from /python/Python.h:12,
                 from /tmp/tmp1/hip_utils.c:5:
/python/pyconfig.h:1877:9: warning: ‘_POSIX_C_SOURCE’ redefined
 1877 | #define _POSIX_C_SOURCE 200809L
      |         ^~~~~~~~~~~~~~~
In file included from /usr/include/bits/libc-header-start.h:33,
                 from /triton/backends/amd/include/hip/hip_runtime.h:48,
                 from /tmp/tmp1/hip_utils.c:2:
/usr/include/features.h:319:10: note: this is the location of the previous definition
  319 | # define _POSIX_C_SOURCE        202405L
      |          ^~~~~~~~~~~~~~~
""".encode()


@pytest.mark.parametrize("raw", [False, True])
def test_chat_native_diagnostics(monkeypatch, capfd, raw):
    noise = b"(null): Success\n" + WARNING
    keep = (b"(null): Permission denied\n" + WARNING.replace(b"hip_utils", b"other")
            + WARNING.replace(b"warning:", b"error:") + b"fatal: compile failed")

    def chat(*args, **kwargs):
        os.write(2, noise[:4])
        os.write(2, noise[4:] + keep)
        raise ValueError("broken backend")

    monkeypatch.setitem(sys.modules, "lucid2.chat", SimpleNamespace(chat=chat))
    with pytest.raises(SystemExit, match="broken backend"):
        main(["chat", "model"] + (["--raw-stderr"] if raw else []))
    os.write(2, b"\n(null): Success\n")
    expected = (noise if raw else b"") + keep + b"\n(null): Success\n"
    header, rest = capfd.readouterr().err.split("\n", 1)
    assert header.startswith("[lucid2] Initializing chat")
    assert rest == expected.decode()


def test_chat_forwards_progress_before_exit(monkeypatch, capfd):
    import time

    def chat(*args, **kwargs):
        os.write(2, b"\rLoading 25%")
        deadline = time.monotonic() + 1
        seen = ""
        while "Loading 25%" not in seen and time.monotonic() < deadline:
            time.sleep(0.01)
            seen += capfd.readouterr().err
        assert "Loading 25%" in seen

    monkeypatch.setitem(sys.modules, "lucid2.chat", SimpleNamespace(chat=chat))
    main(["chat", "model"])
