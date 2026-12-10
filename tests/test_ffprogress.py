"""FFmpeg progress polling and completion."""

from __future__ import annotations

import subprocess

import pytest

from rushes import ffprogress
from rushes.events import relay

from .conftest import has_ffmpeg

pytestmark = pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")


def test_fast_ffmpeg_emits_final_frame_count(monkeypatch, tmp_path):
    """A command that exits before the first poll still reports its final frame count."""
    monkeypatch.setattr(ffprogress, "POLL_S", 10.0)
    messages = []
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=64x64:rate=5:d=1",
        "-frames:v",
        "5",
        "-f",
        "null",
        "-",
    ]
    with relay(messages.append):
        result = ffprogress.run(cmd, scratch=tmp_path)
    assert result.returncode == 0
    assert messages[-1] == {"frames": 5}


def test_ffprogress_still_returns_nonzero_process(monkeypatch, tmp_path):
    monkeypatch.setattr(ffprogress, "POLL_S", 10.0)
    with relay(lambda message: None):
        result = ffprogress.run(["ffmpeg", "-v", "error", "-i", str(tmp_path / "missing.mp4")], scratch=tmp_path)
    assert isinstance(result, subprocess.CompletedProcess) and result.returncode != 0
