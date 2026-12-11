"""End-to-end smoke: a synthetic OBS-style screen, camera and program recording."""

from __future__ import annotations

import contextlib
import importlib.machinery
import io
import json
import os
import socket
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

from rushes.artifacts import read_artifact
from rushes.cli import main
from rushes.engines.asr import ASR, AsrRes
from rushes.engines.face import FACE
from rushes.engines.face import fake_engine as fake_face
from rushes.engines.graphics import GRAPHICS
from rushes.engines.graphics import fake_engine as fake_graphics
from rushes.engines.matte import MATTE
from rushes.engines.matte import fake_engine as fake_matte
from rushes.engines.ports import FnEngine, Manifest
from rushes.media import audio_streams, count_frames, probe, video_stream

from .conftest import has_ffmpeg

pytestmark = [pytest.mark.e2e, pytest.mark.smoke, pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")]

FPS = 10.0
SECONDS = 100.0
SIZE = (320, 180)


def _ff(*args: object) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", *map(str, args)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def _words() -> list[dict]:
    sentences = [
        "Here is the first powerful workflow and it saves ten seconds today.",
        "On screen you can see the largest panel and three useful controls.",
        "I think the best choice is this simple setting for every project.",
        "Open the left menu and select the first option for this example.",
        "The problem is that five small delays can break a smooth session.",
        "Personally I prefer the fastest route when the screen gets crowded.",
        "Now this second section explains two reliable ways to organize files.",
        "At the top you can see the newest status and four clear signals.",
        "I believe the strongest habit is checking every result before moving.",
        "Click this button and the next useful panel appears on the right.",
        "The biggest improvement comes from one consistent naming rule here.",
        "In my opinion the best review catches three problems before export.",
        "This third section shows seven practical checks for a clean timeline.",
        "Scroll to the bottom and inspect the first warning in this list.",
        "I love the simplest method because it saves twenty minutes later.",
        "You can see the final panel update with two important measurements.",
        "The worst mistake is skipping this one small verification step.",
        "Honestly I recommend the fastest checklist for every recording day.",
        "This final section collects four useful results into one clear summary.",
        "Thanks for watching and use the best workflow on your next project.",
    ]
    words: list[dict] = []
    for sid, sentence in enumerate(sentences):
        tokens = sentence.split()
        start = sid * 5.0 + 0.25
        step = 4.35 / len(tokens)
        for i, word in enumerate(tokens):
            t0 = start + i * step
            words.append({"w": word, "t0": round(t0, 3), "t1": round(t0 + step * 0.72, 3)})
    return words


def _make_take(root: Path) -> tuple[Path, Path]:
    take = root / "take"
    take.mkdir()
    _ff(
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size={SIZE[0]}x{SIZE[1]}:rate={FPS:g}:duration={SECONDS:g}",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "30",
        "-pix_fmt",
        "yuv420p",
        take / "screen.mkv",
    )
    face = (
        f"color=c=0x38506b:s=160x180:r={FPS:g}:d={SECONDS:g},"
        "drawbox=x=48:y=38:w=64:h=64:color=0xd8a07a:t=fill,"
        "drawbox=x=35:y=102:w=90:h=75:color=0x28445f:t=fill,"
        "drawbox=x=63:y=60:w=8:h=6:color=black:t=fill,"
        "drawbox=x=90:y=60:w=8:h=6:color=black:t=fill"
    )
    _ff(
        "-f",
        "lavfi",
        "-i",
        face,
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "30",
        "-pix_fmt",
        "yuv420p",
        take / "cam.mkv",
    )
    _ff(
        "-f",
        "lavfi",
        "-i",
        f"color=c=0x20242a:s=160x90:r={FPS:g}:d={SECONDS:g}",
        "-f",
        "lavfi",
        "-i",
        f"aevalsrc=0.08*sin(2*PI*220*t)*between(mod(t\\,5)\\,0.25\\,4.5):s=48000:d={SECONDS:g}",
        "-shortest",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "35",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "pcm_s16le",
        take / "program.mkv",
    )
    intro = root / "intro-4k30.mkv"
    _ff(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=3840x2160:rate=30:duration=1",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=880:sample_rate=48000:duration=1",
        "-shortest",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "35",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        intro,
    )
    return take, intro


def _profile(root: Path, intro: Path) -> Path:
    profile = root / "smoke-screen-cam.toml"
    profile.write_text(
        f"""name = "smoke-screen-cam"
extends = "base"

[hardware]
accel = "cpu"
encode = "cpu"
parallel = 2

[ingest]
main = "screen.mkv"
cam = "cam.mkv"
audio = "program.mkv"
sync = "none"

[face]
engine = "face/fake-smoke"

[transcribe]
engine = "faster-whisper"
align = "none"
sentence_gap = 0.7

[asr]
engine = "asr/fake-smoke"

[retakes]
enabled = false

[plan]
chapters = true
chapter_every = 20.0
chapter_min_gap = 8.0
min_chapters = 3
llm = false

[chapters]
strip = true
strip_corner = "top-right"

[cut]
max_pause = 1.5
lead_in = 0.0
tail = 0.2
lead_pad = false
edge_fade = 0.0
fillers = "keep"
repeats = "keep"
false_starts = "keep"

[picture]
layout = "single"
fit = "pad"

[layout]
enabled = true
share = 0.33
share_band = 0.04
first_beat_s = 0.0
max_screen_s = 40.0
spread = 10.0
transition = "morph"
transition_s = 0.2

[matte]
enabled = true
engine = "matte/fake-smoke"
refine = "off"

[matte.params]
temporal = 0.0

[camoverlay]
enabled = true
style = "cutout"
corner = "left"
size = 0.22
shadow = false
morph_s = 0.15

[moves]
style = "off"

[graphics]
enabled = true
engine = "graphics/fake-smoke"
lower_third = {{ template = "lower-third/clean", at = "first_sentence", title = "Synthetic smoke", subtitle = "Screen and camera" }}
link_cards = false
chapter_cards = false
subscribe = false
hold = 3.0

[captions]
mode = "emphasis"
emphasis_build = true
emphasis_max_per_min = 6.0
emphasis_min_gap = 8.0

[sound]
music = "none"
ambience = "none"
sfx = "subtle"
sfx_on = ["graphics", "transitions"]
sfx_max_per_min = 30

[audio]
chain = "simple"
denoise = "off"

[intro]
place = "after_hook"

[render]
width = {SIZE[0]}
height = {SIZE[1]}
fps = {FPS}
intro = {json.dumps(str(intro))}
audio_bitrate = "96k"
keep_mezzanine = false

[qa]
contact_sheet = false
max_freeze = 0.0
warn_only = ["crest", "pause_floor", "limiter", "harshness", "lowmid", "boom"]

[package]
llm = false
title = "Synthetic smoke"

[thumbnails]
count = 0

[shorts]
enabled = false
count = 0
"""
    )
    return profile


def _fake_asr(words: list[dict]) -> FnEngine:
    manifest = Manifest(
        id="asr/fake-smoke",
        family="asr",
        version="1",
        licence="MIT",
        isolation="inproc",
        backends=("cpu",),
        params_schema={"type": "object", "additionalProperties": False, "properties": {}},
        mem_gb=0.1,
    )
    return FnEngine(manifest, lambda req, ctx: AsrRes([dict(w) for w in words], "en"))


@contextlib.contextmanager
def _engines(words: list[dict]):
    engines = [
        fake_face([0.3, 0.18, 0.4, 0.42], id="face/fake-smoke"),
        fake_matte("disc", id="matte/fake-smoke"),
        fake_graphics("graphics/fake-smoke"),
        _fake_asr(words),
    ]
    ports = [FACE, MATTE, GRAPHICS, ASR]
    for port, engine in zip(ports, engines):
        port.register(engine)
    try:
        yield
    finally:
        for port, engine in zip(ports, engines):
            port._engines.pop(engine.manifest.id, None)  # noqa: SLF001


def _block_network(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    def refuse(name: str):
        def blocked(*args, **kwargs):  # noqa: ANN002, ANN003
            calls.append(name)
            raise OSError("network blocked by smoke test")

        return blocked

    monkeypatch.setattr(socket.socket, "connect", refuse("connect"))
    monkeypatch.setattr(socket.socket, "connect_ex", refuse("connect_ex"))
    monkeypatch.setattr(socket, "create_connection", refuse("create_connection"))
    monkeypatch.setattr(socket, "getaddrinfo", refuse("getaddrinfo"))
    return calls


def test_smoke_screen_camera_whole_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    started = time.perf_counter()
    take, intro = _make_take(tmp_path)
    profile = _profile(tmp_path, intro)
    out = tmp_path / "run"
    iv = video_stream(probe(intro))
    assert iv and (iv["width"], iv["height"]) == (3840, 2160) and float(iv["avg_frame_rate"].split("/")[0]) == 30

    calls = _block_network(monkeypatch)
    fake_whisper_module = types.ModuleType("faster_whisper")
    fake_whisper_module.__spec__ = importlib.machinery.ModuleSpec("faster_whisper", loader=None)
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_whisper_module)
    stdout = io.StringIO()
    args = ["run", str(take), "--profile", str(profile), "--hardware", "cpu", "--out", str(out), "--json"]
    with _engines(_words()), contextlib.redirect_stdout(stdout):
        rc = main(args)
        envelope = json.loads(stdout.getvalue())
        assert rc == 0 and envelope["ok"], envelope.get("error")
        assert main(["review-pack", str(take), "--profile", str(profile), "--hardware", "cpu", "--out", str(out)]) == 0
    assert not calls
    elapsed = time.perf_counter() - started
    budget = float(os.environ.get("RUSHES_SMOKE_BUDGET_S", "90"))
    assert elapsed < budget, f"synthetic screen/camera smoke took {elapsed:.1f} s (budget {budget:.0f} s)"

    ingest = read_artifact(out / "work" / "ingest.json", "ingest")
    assert Path(ingest["main"]).name == "screen.mkv"
    assert Path(ingest["cam"]).name == "cam.mkv"
    assert Path(ingest["audio_file"]).name == "program.mkv"
    transcribe = read_artifact(out / "work" / "transcribe.json", "transcribe")
    assert transcribe["engine"] == "faster-whisper" and transcribe["timing"] == "asr"

    edl = read_artifact(out / "work" / "edl.json", "edl")
    sting = edl["intro"]
    assert sting["place"] == "after_hook" and not sting["fallback"]
    assert sting["hook_end"] <= sting["at"] <= sting["hook_end"] + 1 / FPS
    assert any(p["f0"] == sting["at_frame"] + sting["frames"] for p in edl["pieces"])
    review = read_artifact(out / "work" / "draft" / "review.json", "review_pack")
    assert review["intro"][0]["place"] == "after_hook"
    assert review["intro"][0]["out0"] == pytest.approx(sting["at"])

    cam = read_artifact(out / "work" / "camoverlay.json", "camoverlay")
    cam_overlays = read_artifact(out / "work" / "overlays" / "camoverlay.json", "overlays")["overlays"]
    cards = [o for o in cam_overlays if o.get("style") == "cutout"]
    planned_cards = [o for o in cam["overlays"] if o.get("style") == "cutout"]
    assert cam["style"] == "cutout" and cards and planned_cards
    assert cam["consistent"] and not cam["geometry_changes"]
    assert {o["corner"] for o in cards} == {"bottom-left"}
    assert len({tuple(o["overlay_px"][2:]) for o in planned_cards}) == 1
    assert all(not p.get("fallback") for p in cam["pieces"].values())
    matte = read_artifact(out / "work" / "matte.json", "matte")
    static = [p for p in matte["pieces"].values() if "camoverlay" in p["consumers"]]
    assert matte["foreground"]["mode"] == "auto" and static
    assert max(p["foreground_flicker"] for p in static) == 0.0
    qa = read_artifact(out / "out" / "qa.json", "qa")
    assert qa["gates"]["overlay_geometry_stable"] and qa["gates"]["overlay_alpha_stable"]

    captions = read_artifact(out / "work" / "captions.json", "captions")
    caption_overlays = read_artifact(out / "work" / "overlays" / "captions.json", "overlays")["overlays"]
    assert captions["mode"] == "emphasis" and captions["emphasis"]["selected_count"] >= 3
    assert all(c["words"] and 0 <= c["accent_i"] < len(c["words"]) for c in captions["cues"])
    assert len(caption_overlays) == captions["emphasis"]["selected_count"]

    chapter_overlays = read_artifact(out / "work" / "overlays" / "chapterstrip.json", "overlays")["overlays"]
    assert chapter_overlays and {o["kind"] for o in chapter_overlays} == {"chapter-strip"}

    layout = read_artifact(out / "work" / "layout.json", "layout")
    assert layout["target_share"] == 0.33
    assert abs(layout["share"] - layout["target_share"]) <= layout["cfg"]["share_band"]
    screen_gaps = [s["out1"] - s["out0"] for s in layout["timeline"] if s["layout"] == "screen"]
    assert screen_gaps and max(screen_gaps) <= 40.0 + 1 / FPS

    sfx = read_artifact(out / "work" / "sfx.json", "sfx")
    kinds = {e["kind"] for e in sfx["events"]}
    assert {"graphic", "transition"} <= kinds <= {"graphic", "transition"}

    master = out / "out" / "master.mp4"
    master_doc = read_artifact(out / "out" / "master.json", "master")
    content_frames = sum(p["f1"] - p["f0"] for p in edl["pieces"])
    assert master_doc["timeline_intro_frames"] == sting["frames"]
    assert count_frames(master) == content_frames + sting["frames"]
    assert float(probe(master)["format"]["duration"]) == pytest.approx((content_frames + sting["frames"]) / FPS, abs=0.11)
    assert audio_streams(probe(master))
