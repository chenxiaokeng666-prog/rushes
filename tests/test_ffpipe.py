"""Streaming subprocesses (ffmpeg raw-frame pipes) keep stderr in a file, never a pipe: a chatty stderr must not stall
the stream, and its text still reaches the error message."""

from __future__ import annotations

import re
import sys
import threading
from pathlib import Path

import pytest

from rushes.ffpipe import Pipe

SRC = Path(__file__).resolve().parent.parent / "src" / "rushes"
# writes 1 MB to stderr (far past a pipe buffer) before any frame, then 4 frames of 1000 bytes, then fails
CHATTY = "import sys; sys.stderr.write('x' * 1_000_000 + 'BOOM'); sys.stderr.flush(); sys.stdout.buffer.write(b'f' * 4000); sys.exit(3)"


def _in_thread(fn, timeout=20.0):
    out: dict = {}
    t = threading.Thread(target=lambda: out.update(v=fn()), daemon=True)
    t.start()
    t.join(timeout)
    assert not t.is_alive(), "the stream stalled on a full stderr pipe"
    return out["v"]


def test_reader_with_chatty_stderr_does_not_stall_and_reports_it():
    def run():
        p = Pipe([sys.executable, "-c", CHATTY], stdout=True)
        got = []
        while len(buf := p.stdout.read(1000)) == 1000:
            got.append(buf)
        return len(got), *p.finish()

    n, code, err = _in_thread(run)
    assert n == 4 and code == 3 and err.endswith("BOOM")


def test_writer_with_chatty_stderr_does_not_stall():
    script = "import sys; sys.stderr.write('y' * 1_000_000 + 'DONE'); sys.stderr.flush(); sys.stdin.buffer.read()"

    def run():
        p = Pipe([sys.executable, "-c", script], stdin=True)
        for _ in range(64):
            p.stdin.write(b"z" * 65536)
        return p.finish()

    code, err = _in_thread(run)
    assert code == 0 and err.endswith("DONE")


def test_abort_kills_and_cleans_up():
    p = Pipe([sys.executable, "-c", "import time; time.sleep(30)"], stdout=True)
    p.abort()
    assert p.proc.returncode is not None


@pytest.mark.parametrize(
    "module",
    [
        "stages/bokeh.py",
        "stages/camoverlay.py",
        "picture/camoverlay.py",
        "engines/matte.py",
        "engines/face.py",
        "engines/graphics.py",
    ],
)
def test_no_streaming_popen_pipes_stderr(module):
    """A Popen that streams stdin or stdout must not also pipe stderr (the V4 skin stall): use rushes.ffpipe.Pipe."""
    text = (SRC / module).read_text()
    for call in re.findall(r"subprocess\.Popen\((.*?)\)\n", text, re.S):
        streams = "stdin=subprocess.PIPE" in call or "stdout=subprocess.PIPE" in call
        assert not (streams and "stderr=subprocess.PIPE" in call), f"{module}: {call}"
