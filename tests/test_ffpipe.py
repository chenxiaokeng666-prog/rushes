"""Streaming subprocesses (ffmpeg raw-frame pipes) keep stderr in a file, never a pipe: a chatty stderr must not stall
the stream, and its text still reaches the error message."""

from __future__ import annotations

import ast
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


def _piped(node: ast.expr, pipe_names: set[str]) -> bool:
    """``subprocess.PIPE`` or a bare ``PIPE`` imported from subprocess."""
    if isinstance(node, ast.Attribute):
        return node.attr == "PIPE" and isinstance(node.value, ast.Name) and node.value.id == "subprocess"
    return isinstance(node, ast.Name) and node.id in pipe_names


def streaming_popen_with_piped_stderr(source: str) -> list[int]:
    """Line numbers of ``Popen(...)`` calls that stream stdin or stdout and also pipe stderr (read from the syntax tree,
    so a call over several lines, nested brackets, comments, ``from subprocess import Popen, PIPE`` all count)."""
    tree = ast.parse(source)
    popen_names, pipe_names = {"Popen"}, set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "subprocess":
            for a in node.names:
                if a.name == "Popen":
                    popen_names.add(a.asname or a.name)
                if a.name == "PIPE":
                    pipe_names.add(a.asname or a.name)
    bad = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
        if name not in popen_names:
            continue
        kw = {k.arg: k.value for k in node.keywords if k.arg}
        streams = any(k in kw and _piped(kw[k], pipe_names) for k in ("stdin", "stdout"))
        if streams and "stderr" in kw and _piped(kw["stderr"], pipe_names):
            bad.append(node.lineno)
    return bad


def test_popen_checker_sees_every_spelling():
    """The checker itself: the spellings a lazy regex over the text misses (trailing comment, from-import, nested
    brackets over several lines) are found; safe calls are not."""
    flagged = """
from subprocess import PIPE as P, Popen
import subprocess
a = Popen(cmd, stdout=P, stderr=P)  # trailing comment, no newline right after the bracket
b = subprocess.Popen(
    list(map(str, (x for x in cmd))),
    stdin=subprocess.PIPE,
    stderr=subprocess.PIPE)
"""
    safe = """
import subprocess
a = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err)
b = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
c = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
"""
    assert streaming_popen_with_piped_stderr(flagged) == [4, 5]
    assert streaming_popen_with_piped_stderr(safe) == []


@pytest.mark.parametrize("module", sorted(p.relative_to(SRC).as_posix() for p in SRC.rglob("*.py") if "vendor" not in p.parts))
def test_no_streaming_popen_pipes_stderr(module):
    """A Popen that streams stdin or stdout must not also pipe stderr (the V4 skin stall): use rushes.ffpipe.Pipe."""
    assert streaming_popen_with_piped_stderr((SRC / module).read_text()) == [], module


# ------------------------------------------------------------------------------------------------- readers' ends
def _fake_decoder(monkeypatch, module, script: str) -> None:
    """``module``'s Pipe runs ``script`` (a Python stand-in for ffmpeg) whatever command it is given."""
    monkeypatch.setattr(module, "Pipe", lambda cmd, **kw: Pipe([sys.executable, "-c", script], **kw))


# 2 frames of 480x270 grey, then stdout closes and the process lingers before its exit (as ffmpeg does while it
# flushes and tears down): a natural end must wait for the real exit code, not kill the process
LINGER = "import sys, time, os; sys.stdout.buffer.write(b'g' * (480 * 270 * 2)); sys.stdout.close(); os.close(1); time.sleep(0.4); {tail}"


def test_screen_samples_natural_end_waits_for_the_exit_code(monkeypatch):
    from rushes.stages import camoverlay as S

    monkeypatch.setattr(S, "display_size", lambda p: (480, 270))
    _fake_decoder(monkeypatch, S, LINGER.format(tail="sys.exit(0)"))
    frames = list(S.screen_samples(Path("screen.mp4"), 0.0, 10.0))
    assert len(frames) == 2 and frames[0].shape == (270, 480)


def test_screen_samples_natural_end_reports_a_failed_decode(monkeypatch):
    from rushes.stages import camoverlay as S

    monkeypatch.setattr(S, "display_size", lambda p: (480, 270))
    _fake_decoder(monkeypatch, S, LINGER.format(tail="sys.stderr.write('corrupt input'); sys.exit(1)"))
    with pytest.raises(RuntimeError, match="corrupt input"):
        list(S.screen_samples(Path("screen.mp4"), 0.0, 10.0))


def test_screen_samples_early_stop_kills_quietly(monkeypatch):
    from rushes.stages import camoverlay as S

    monkeypatch.setattr(S, "display_size", lambda p: (480, 270))
    _fake_decoder(monkeypatch, S, "import sys, time\nwhile True: sys.stdout.buffer.write(b'g' * 480 * 270)")
    gen = S.screen_samples(Path("screen.mp4"), 0.0, 10.0)
    assert next(gen).shape == (270, 480)
    gen.close()  # the consumer stopped early: no error


def test_bokeh_planes_natural_end_logs_a_failed_decode(monkeypatch):
    from rushes.picture.yuv import layout
    from rushes.stages import bokeh as B

    lay = layout("yuv420p")
    n = lay.frame_bytes(480, 270) * 2
    logged = []
    monkeypatch.setattr(B, "log", logged.append)
    script = f"import sys, time, os; sys.stdout.buffer.write(b'g' * {n}); sys.stdout.close(); os.close(1); time.sleep(0.4); "
    _fake_decoder(monkeypatch, B, script + "sys.stderr.write('corrupt input'); sys.exit(1)")
    out = list(B._planes(Path("base.mkv"), 0, 2, 30.0, lay, (480, 270)))
    assert len(out) == 2 and any("corrupt input" in m for m in logged)
