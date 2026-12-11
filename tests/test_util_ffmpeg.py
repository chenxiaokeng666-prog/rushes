"""The filter-script option follows the installed FFmpeg (the old one was removed in FFmpeg 8)."""

from __future__ import annotations

import subprocess

import pytest

from rushes import util


@pytest.mark.parametrize(
    ("line", "major"),
    [
        ("ffmpeg version 6.1.1-3ubuntu5 Copyright (c) 2000-2023 the FFmpeg developers", 6),
        ("ffmpeg version 7.1.6-0+deb13u1 Copyright (c) 2000-2026 the FFmpeg developers", 7),
        ("ffmpeg version 9.1-essentials_build-www.gyan.dev Copyright (c) 2000-2026 the FFmpeg developers", 9),
        ("ffmpeg version n8.0 Copyright (c) 2000-2025 the FFmpeg developers", 8),
        ("ffmpeg version N-118000-g1234abcd Copyright (c) 2000-2026 the FFmpeg developers", None),
        ("", None),
    ],
)
def test_ffmpeg_major(line, major):
    assert util.ffmpeg_major(line) == major


@pytest.mark.parametrize(
    ("line", "flag"),
    [
        ("ffmpeg version 6.1.1 Copyright", "-filter_complex_script"),
        ("ffmpeg version 7.0.2 Copyright", "-/filter_complex"),
        ("ffmpeg version 9.1 Copyright", "-/filter_complex"),
        ("ffmpeg version N-118000-g1234abcd Copyright", "-/filter_complex"),
    ],
)
def test_filter_script_flag(monkeypatch, line, flag):
    def fake_run(cmd, **k):
        return subprocess.CompletedProcess(cmd, 0, stdout=line + "\n", stderr="")

    monkeypatch.setattr(util.subprocess, "run", fake_run)
    util.filter_script_flag.cache_clear()
    try:
        assert util.filter_script_flag() == flag
    finally:
        util.filter_script_flag.cache_clear()


def test_filter_script_flag_runs_on_installed_ffmpeg(tmp_path):
    """The chosen option is accepted by the FFmpeg on PATH."""
    if not util.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    util.filter_script_flag.cache_clear()
    gf = tmp_path / "graph.txt"
    gf.write_text("[0:v]null[v]")
    cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "nullsrc=s=16x16:d=0.1", util.filter_script_flag(), str(gf)]
    r = subprocess.run([*cmd, "-map", "[v]", "-f", "null", "-"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
