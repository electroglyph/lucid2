"""Terminal chat defaults and native diagnostic filtering."""

import os
import re
import select
import sys
from contextlib import contextmanager
from threading import Event, Thread

DEFAULT_MAX_TOKENS = 32_768

# Require the complete GCC warning, including both source snippets. A changed
# diagnostic or an interrupted block must pass through intact.
_INCLUDE = rb"In file included from [^\n]+,\n(?: +from [^\n]+,\n)* +from [^\n]*/hip_utils\.c:\d+:\n"
_DEFINE = rb" *\d+ *\| *# *define +_POSIX_C_SOURCE +"
_CARET = rb" +\| +\^~+\n"
_WARNING = re.compile(
    rb"(?m)^" + _INCLUDE
    + rb"[^\n]*/pyconfig\.h:\d+:\d+: warning: .{1,3}_POSIX_C_SOURCE.{1,3} redefined\n"
    + _DEFINE + rb"200809L\n" + _CARET
    + _INCLUDE
    + rb"[^\n]*/features\.h:\d+:\d+: note: this is the location of the previous definition\n"
    + _DEFINE + rb"202405L\n" + _CARET
)


def _forward(source, output, done):
    # Batch adjacent compiler writes, including split lines. Flush incomplete
    # diagnostics promptly so progress bars and prompts stay visible.
    poll = select.poll()
    poll.register(source, select.POLLIN)
    pending = b""
    with source, output:
        while True:
            if poll.poll(50):
                data = source.read(16384)
                if not data:
                    break
                pending += data
                if len(pending) < 32768 and (
                    b"In file included from " in pending or not pending.endswith(b"\n")
                ):
                    continue
            elif done.is_set() and not poll.poll(0):
                break
            if pending:
                _emit(output, pending)
                pending = b""
        _emit(output, pending)


def _emit(output, data):
    data = _WARNING.sub(b"", data)
    output.write(re.sub(rb"(?m)^\(null\): Success\n", b"", data))
    output.flush()


@contextmanager
def chat_diagnostics(raw):
    """Native libraries and the compiler write directly to file descriptor 2."""
    if raw or sys.platform != "linux":
        yield
        return

    saved = os.dup(2)
    read, write = os.pipe()
    done = Event()
    worker = Thread(
        target=_forward,
        args=(os.fdopen(read, "rb", buffering=0), os.fdopen(os.dup(saved), "wb"), done),
        daemon=True,
    )
    worker.start()
    try:
        os.dup2(write, 2)
        os.close(write)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        done.set()
        # A child process may still own a copy of the pipe.
        worker.join(timeout=1)
