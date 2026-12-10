"""B-roll inserts end to end on synthetic media: ingest roles, the stage, the render, moves/bokeh/camoverlay under spans."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ffmpeg_only = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def _ff(*args) -> None:  # noqa: ANN002
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True, capture_output=True)


def _aroll(path: Path, seconds: float, size: str = "320x180", colour: str = "blue") -> Path:
    _ff("-f", "lavfi", "-i", f"color=c={colour}:s={size}:r=30:d={seconds}", "-f", "lavfi", "-i",
        f"sine=frequency=300:duration={seconds}", "-shortest", "-c:v", "libx264", "-preset", "ultrafast",
        "-pix_fmt", "yuv420p", "-c:a", "aac", path)  # fmt: skip
    return path


def _screen(path: Path, seconds: float, size: str = "320x180", colour: str = "red", audio: bool = False, busy=False) -> Path:  # noqa: ANN001
    src = f"testsrc2=s={size}:r=30:d={seconds},noise=alls=40:allf=t" if busy else f"color=c={colour}:s={size}:r=30:d={seconds}"
    args = ["-f", "lavfi", "-i", src]
    if audio:
        args += ["-f", "lavfi", "-i", f"sine=frequency=900:duration={seconds}", "-shortest", "-c:a", "aac"]
    _ff(*args, "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", path)
    return path


INS = {"gis": {"file": "screen-map*", "phrases": ["warming"], "min_s": 2.0, "max_s": 3.0}}


@ffmpeg_only
@pytest.mark.parametrize("main_glob", ["", "cam*"])
def test_ingest_keeps_a_short_silent_screen_out_of_main_and_records_it(tmp_path, main_glob):
    from rushes.artifacts import read_artifact
    from rushes.pipeline import Ctx
    from rushes.profiles import load
    from rushes.stages.ingest import ingest

    take = tmp_path / "take"
    take.mkdir()
    _aroll(take / "cam.mp4", 6.0, "160x90")
    _screen(take / "screen-map.mp4", 2.0, "640x360", busy=True)  # larger file than the A-roll, no audio: today's "main"
    _screen(take / "screen-extra.mp4", 1.0, "160x90", audio=True)
    sets = {"broll.inserts": {**INS, "other": {"file": "screen-extra*", "phrases": ["x"]}}}
    if main_glob:
        sets["ingest.main"] = main_glob
    prof = load("talking-head", hardware="cpu")
    prof.values.update(sets)
    ctx = Ctx(take=take, outdir=tmp_path / "run", profile=prof)
    ctx.stage = "ingest"
    ingest(ctx)
    ing = read_artifact(ctx.w("ingest.json"), "ingest")
    assert ing["main"].endswith("cam.mp4") and ing["cam"] is None
    b = ing["broll"]["gis"]
    assert b["file"].endswith("screen-map.mp4") and not b["has_audio"] and b["width"] == 640
    assert abs(b["duration"] - 2.0) < 0.1 and abs(b["fps"] - 30) < 0.01
    assert ing["broll"]["other"]["has_audio"] and ing["broll"]["other"]["muted"]


@ffmpeg_only
def test_without_broll_the_screen_still_fails_as_main(tmp_path):
    """Today's behaviour the inserts fix: the larger silent screen becomes main and ingest stops for lack of audio."""
    from rushes.pipeline import Ctx, StageFailed
    from rushes.profiles import load
    from rushes.stages.ingest import ingest

    take = tmp_path / "take"
    take.mkdir()
    _aroll(take / "cam.mp4", 3.0, "160x90")
    _screen(take / "screen-map.mp4", 2.0, "640x360", busy=True)
    ctx = Ctx(take=take, outdir=tmp_path / "run", profile=load("talking-head", hardware="cpu"))
    ctx.stage = "ingest"
    with pytest.raises(StageFailed, match="no audio stream"):
        ingest(ctx)


def test_ingest_key_ignores_broll_while_it_is_off():
    from rushes.stages.ingest import _key_values

    base = {"ingest.main": "", "broll.enabled": True, "broll.inserts": {}}
    assert _key_values(None, base) == {"ingest.main": ""}
    assert _key_values(None, base | {"broll.enabled": False, "broll.inserts": INS}) == {"ingest.main": ""}
    assert _key_values(None, base | {"broll.inserts": INS})["broll.inserts"] == INS
