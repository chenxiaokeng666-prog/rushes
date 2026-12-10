"""Run ffmpeg and report its frames while it runs (``-progress``), for the in-piece progress of `rushes.events`.

Outside an open piece (`rushes.events.Events.piece`, or `rushes.events.relay`) a command runs exactly as given. Inside
one, ``-progress <file>`` is added and the file's last ``frame=`` is passed to `rushes.events.tick` every ``POLL_S``.
The output files are the same either way; the progress file lives in a temporary folder (the run's ``work/scratch``
when there is one) and is removed after.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from threading import Event

from .events import piece_open, piece_scratch, tick

POLL_S = 0.25  # how often a running command's -progress file is read


def run(
    args: list[str], *, text: bool = True, scratch: Path | None = None, cancel: Event | None = None
) -> subprocess.CompletedProcess:
    """``subprocess.run(args, capture_output=True, text=text)``, reporting frames inside an open piece. Never raises
    on a non-zero exit (callers decide). ``cancel`` stops a live process so a caller can restart it with a changed
    resource allocation."""
    report = piece_open()
    if (not report and cancel is None) or not args:
        return subprocess.run(args, capture_output=True, text=text)  # noqa: S603
    scratch = scratch or (piece_scratch() if report else None)  # never the system temp folder when the run has one
    if scratch is not None:
        scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ff-progress-", dir=scratch) as d:
        prog, out, err = Path(d) / "progress", Path(d) / "out", Path(d) / "err"
        with open(out, "wb") as fo, open(err, "wb") as fe:
            cmd = [args[0], "-progress", str(prog), *args[1:]] if report else args
            proc = subprocess.Popen(cmd, stdout=fo, stderr=fe)  # noqa: S603
            try:
                while True:
                    if cancel is not None and cancel.is_set():
                        proc.kill()
                        rc = proc.wait()
                        break
                    try:
                        rc = proc.wait(timeout=POLL_S)
                        break
                    except subprocess.TimeoutExpired:
                        n = frames_done(prog) if report else 0
                        if n:
                            tick(n)
            except BaseException:
                proc.kill()
                proc.wait()
                raise
        n = frames_done(prog) if report else 0
        if n:
            tick(n, force=True)
        so, se = out.read_bytes(), err.read_bytes()
    if text:
        return subprocess.CompletedProcess(args, rc, so.decode(errors="replace"), se.decode(errors="replace"))
    return subprocess.CompletedProcess(args, rc, so, se)


def frames_done(prog: Path) -> int:
    """The last ``frame=`` of an ffmpeg -progress file (0 when there is none yet)."""
    try:
        with open(prog, "rb") as f:
            f.seek(max(0, os.fstat(f.fileno()).st_size - 4096))
            tail = f.read().decode(errors="replace")
    except OSError:
        return 0
    for line in reversed(tail.splitlines()):
        if line.startswith("frame="):
            try:
                return int(line[6:].strip())
            except ValueError:
                return 0
    return 0
