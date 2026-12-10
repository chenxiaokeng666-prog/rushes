"""The one place render runs ffmpeg (tests replace ``ffmpeg`` to count encode generations)."""

from __future__ import annotations

import os
import subprocess
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ..events import piece_open, piece_scratch, tick

POLL_S = 0.25  # how often a running command's -progress file is read


def ffmpeg(cmd: Iterable[Any], **k: Any) -> subprocess.CompletedProcess:
    """Run one ffmpeg command, capturing text output; never raises on a non-zero exit (callers decide).

    Inside an open piece (`rushes.events.Events.piece`) the command also writes ``-progress`` to a temporary file,
    read while it runs, so a long window or delivery encode reports its frames (`rushes.events.tick`). The output
    files are the same either way."""
    args = [str(c) for c in cmd]
    if not piece_open() or k or not args:
        return subprocess.run(args, capture_output=True, text=True, **k)
    scratch = piece_scratch()  # the run's work/scratch: reporting files never go to the system temp folder
    if scratch is not None:
        scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ff-progress-", dir=scratch) as d:
        prog, out, err = Path(d) / "progress", Path(d) / "out", Path(d) / "err"
        with open(out, "wb") as fo, open(err, "wb") as fe:
            proc = subprocess.Popen([args[0], "-progress", str(prog), *args[1:]], stdout=fo, stderr=fe)  # noqa: S603
            try:
                while True:
                    try:
                        rc = proc.wait(timeout=POLL_S)
                        break
                    except subprocess.TimeoutExpired:
                        n = _frames_done(prog)
                        if n:
                            tick(n)
            except BaseException:
                proc.kill()
                proc.wait()
                raise
        return subprocess.CompletedProcess(args, rc, out.read_text(errors="replace"), err.read_text(errors="replace"))


def _frames_done(prog: Path) -> int:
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
