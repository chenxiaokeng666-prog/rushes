"""The one place render runs ffmpeg (tests replace ``ffmpeg`` to count encode generations)."""

from __future__ import annotations

import subprocess
from collections.abc import Iterable
from typing import Any

from .. import ffprogress


def ffmpeg(cmd: Iterable[Any], **k: Any) -> subprocess.CompletedProcess:
    """Run one ffmpeg command, capturing text output; never raises on a non-zero exit (callers decide).

    Inside an open piece (`rushes.events.Events.piece`) it reports its frames while it runs (`rushes.ffprogress`);
    the output files are the same either way."""
    args = [str(c) for c in cmd]
    if k:
        return subprocess.run(args, capture_output=True, text=True, **k)
    return ffprogress.run(args)
