"""The one place render runs ffmpeg (tests replace ``ffmpeg`` to count encode generations)."""

from __future__ import annotations

import subprocess
from collections.abc import Iterable
from typing import Any


def ffmpeg(cmd: Iterable[Any], **k: Any) -> subprocess.CompletedProcess:
    """Run one ffmpeg command, capturing text output; never raises on a non-zero exit (callers decide)."""
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **k)
