"""An OBS multi-file take (cam + screen + program composite) on screen-tutorial: the screen is the base, the camera the
picture-in-picture; the program composite (which already contains both) is never the base."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ffmpeg_only = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def _clip(path, size, seconds=2.0, noise=0):  # noqa: ANN001
    vf = f"testsrc2=size={size}:rate=30:duration={seconds}" + (f",noise=alls={noise}:allf=t" if noise else "")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            vf,
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={seconds}",
            "-shortest",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            str(path),
        ],
        check=True,
    )


@ffmpeg_only
def test_screen_tutorial_takes_the_screen_as_base_and_the_cam_as_pip(tmp_path):
    from rushes.artifacts import read_artifact
    from rushes.pipeline import Ctx
    from rushes.profiles import load
    from rushes.stages.ingest import ingest

    take = tmp_path / "take"
    take.mkdir()
    _clip(take / "cam.mkv", "640x360", noise=40)  # the 4K camera: the largest file
    _clip(take / "screen.mkv", "320x180")
    _clip(take / "program.mkv", "480x270", noise=20)  # the OBS composite: larger than the screen
    (take / "program.mkv.take.json").write_text(json.dumps({"obs": True}))
    sizes = {p.name: p.stat().st_size for p in take.glob("*.mkv")}
    assert sizes["cam.mkv"] > sizes["program.mkv"] > sizes["screen.mkv"], sizes

    ctx = Ctx(take=take, outdir=tmp_path / "run", profile=load("screen-tutorial", hardware="cpu"))
    ctx.stage = "ingest"
    ingest(ctx)
    ing = read_artifact(ctx.w("ingest.json"), "ingest")
    assert ing["main"].endswith("screen.mkv") and ing["cam"].endswith("cam.mkv"), (ing["main"], ing["cam"])


@ffmpeg_only
def test_program_is_the_base_only_when_nothing_else_is_left(tmp_path):
    from rushes.artifacts import read_artifact
    from rushes.pipeline import Ctx
    from rushes.profiles import load
    from rushes.stages.ingest import ingest

    take = tmp_path / "take"
    take.mkdir()
    _clip(take / "cam.mkv", "320x180")
    _clip(take / "program.mkv", "640x360", noise=40)
    ctx = Ctx(take=take, outdir=tmp_path / "run", profile=load("screen-tutorial", hardware="cpu"))
    ctx.stage = "ingest"
    ingest(ctx)
    ing = read_artifact(ctx.w("ingest.json"), "ingest")
    assert ing["main"].endswith("program.mkv") and ing["cam"].endswith("cam.mkv")


@ffmpeg_only
@pytest.mark.parametrize("profile_name", ["gameplay", "screen-tutorial"])
def test_auxiliary_camera_profiles_reject_a_camera_only_take(tmp_path, profile_name):
    from rushes.pipeline import Ctx, StageFailed
    from rushes.profiles import load
    from rushes.stages.ingest import ingest

    take = tmp_path / "take"
    take.mkdir()
    _clip(take / "cam.mp4", "320x180")
    profile = load(profile_name, hardware="cpu")
    assert profile.get("ingest.cam_as_main_when_alone") is False
    ctx = Ctx(take=take, outdir=tmp_path / "run", profile=profile)
    ctx.stage = "ingest"
    with pytest.raises(StageFailed, match=r"^only a camera file matched; set \[ingest\] main$"):
        ingest(ctx)


@ffmpeg_only
@pytest.mark.parametrize("with_screen", [False, True])
def test_news_explainer_plans_presenter_only_or_presenter_with_screen(tmp_path, with_screen):
    from rushes.artifacts import read_artifact
    from rushes.pipeline import Ctx
    from rushes.profiles import load
    from rushes.stages.ingest import ingest

    take = tmp_path / "take"
    take.mkdir()
    _clip(take / "cam.mkv", "320x180")
    if with_screen:
        _clip(take / "screen.mkv", "640x360")
    profile = load("news-explainer", hardware="cpu")
    assert profile.get("layout.enabled") is True
    assert profile.get("ingest.cam_as_main_when_alone") is True
    ctx = Ctx(take=take, outdir=tmp_path / "run", profile=profile)
    ctx.stage = "ingest"
    ingest(ctx)
    ing = read_artifact(ctx.w("ingest.json"), "ingest")
    if with_screen:
        assert Path(ing["main"]).name == "screen.mkv"
        assert Path(ing["cam"]).name == "cam.mkv"
    else:
        assert Path(ing["main"]).name == "cam.mkv"
        assert ing["cam"] is None
