"""Chrome removal, salient screen framing, motion limits, render application and screen QA gates."""

from __future__ import annotations

import subprocess

import numpy as np
import pytest
from PIL import Image, ImageDraw

from rushes.pipeline import Ctx
from rushes.profiles import load
from rushes.render.camera import move_filter, move_segments
from rushes.screen import frame_gates, median_chrome_bounds, select_salient_region, smooth_reframes
from rushes.stages import moves as moves_stage

from .conftest import has_ffmpeg

ffmpeg_only = pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")


def fake_desktop(size=(3840, 2160), cursor=(2640, 1160)) -> Image.Image:  # noqa: ANN001
    """A 4K-ish desktop with browser bars, right taskbar, body text and a movable pointer."""
    w, h = size
    im = Image.new("RGB", size, (244, 246, 249))
    d = ImageDraw.Draw(im)
    top, bottom, side = round(h * 0.14), round(h * 0.075), round(w * 0.045)
    d.rectangle((0, 0, w - 1, top), fill=(214, 218, 224))
    d.line((0, top, w - 1, top), fill=(18, 22, 28), width=max(3, h // 400))
    for x in range(50, w - side - 300, 310):
        d.rounded_rectangle((x, round(top * 0.15), x + 250, round(top * 0.70)), 18, fill=(92, 101, 114))
    d.rectangle((0, h - bottom, w - 1, h - 1), fill=(20, 24, 31))
    d.line((0, h - bottom, w - 1, h - bottom), fill=(245, 245, 245), width=max(3, h // 400))
    d.rectangle((w - side, top, w - 1, h - bottom), fill=(28, 33, 42))
    d.line((w - side, top, w - side, h - bottom), fill=(245, 245, 245), width=max(3, w // 700))
    for y in range(top + 70, h - bottom - 60, 150):
        d.rectangle((w - round(side * 0.75), y, w - round(side * 0.25), y + min(65, side)), fill=(175, 184, 197))
    d.rectangle((round(w * 0.10), round(h * 0.25), round(w * 0.82), round(h * 0.82)), fill=(255, 255, 255))
    for y in range(round(h * 0.34), round(h * 0.74), 62):
        d.rectangle((round(w * 0.17), y, round(w * 0.72), y + 18), fill=(37, 45, 58))
    x, y = cursor
    d.polygon(
        ((x, y), (x, y + 54), (x + 15, y + 39), (x + 34, y + 70), (x + 49, y + 61), (x + 30, y + 31)),
        fill="white",
        outline="black",
    )
    return im


def test_median_chrome_rect_on_4k_desktop_with_moving_cursor():
    frames = [fake_desktop(cursor=(2200 + i * 180, 1050 + i * 35)) for i in range(3)]
    got = median_chrome_bounds(frames)
    x, y, w, h = got["content"]
    assert got["detected"] and 250 <= y <= 340 and y + h <= 2020
    assert x == 0 and w <= 3740  # the right-side OS dock is outside the stable content rect
    assert got["bands"]["top"]["support"] == 3 and got["bands"]["bottom"]["support"] == 3


def test_salient_region_prefers_changed_transcript_text_and_avoids_overlay():
    im = fake_desktop((1920, 1080), cursor=(1390, 620))
    content = median_chrome_bounds([im])["content"]
    boxes = [
        {"text": "Settings", "box": [310, 390, 180, 30], "confidence": 99},
        {"text": "Deploy", "box": [1320, 560, 150, 34], "confidence": 99},
    ]
    changed = np.zeros((1080, 1920), np.float32)
    changed[520:700, 1240:1510] = 1
    got = select_salient_region(
        im, content, 2.0, boxes=boxes, terms=["deploy"], changed=changed, overlay_box=[0.72, 0.70, 0.25, 0.25]
    )
    x, y, w, h = got["region"]
    assert x <= 1395 <= x + w and y <= 575 <= y + h
    mapped = ((1395 - x) / w, (575 - y) / h)
    assert not (0.72 <= mapped[0] <= 0.97 and 0.70 <= mapped[1] <= 0.95)


def test_reframe_smoothing_holds_four_seconds_and_clamps_zoom():
    got = smooth_reframes(
        [
            {"t": 0, "zoom": 1.7, "centre": [0.3, 0.5], "score": 2},
            {"t": 2, "zoom": 3.2, "centre": [0.7, 0.5], "score": 1},
            {"t": 4.1, "zoom": 2.8, "centre": [0.7, 0.4], "score": 3},
        ],
        max_zoom=2.5,
    )
    assert [x["t"] for x in got] == [0, 4.1]
    assert max(x["zoom"] for x in got) == 2.5 and all(x["ease"] == "ease-in-out" for x in got)


@ffmpeg_only
def test_screen_plan_transform_is_applied_by_the_render_filter(tmp_path, monkeypatch):
    frame = fake_desktop((640, 360), cursor=(430, 205))
    png, clip = tmp_path / "desktop.png", tmp_path / "desktop.mkv"
    frame.save(png)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-loop",
            "1",
            "-framerate",
            "10",
            "-i",
            png,
            "-t",
            "2",
            "-c:v",
            "ffv1",
            clip,
        ],
        check=True,
    )
    ctx = Ctx(take=tmp_path, outdir=tmp_path / "run", profile=load("screen-tutorial"))
    monkeypatch.setattr(moves_stage, "ocr_boxes", lambda _im: ([], "heuristic"))
    edl = {"pieces": [{"src0": 0.0, "src1": 2.0, "out0": 0.0, "out1": 2.0, "f0": 0, "f1": 20, "rush": "main"}]}
    doc, moves, _screen = moves_stage.screen_plan(
        ctx,
        {"main": str(clip), "cam": "present", "offsets": {"main": 0.0}},
        edl,
        {"rushes": {"main": {"faces": [], "face_engine": None}}},
        [],
        1.0,
        (640, 360),
        10.0,
    )
    assert doc["chrome"]["detected"] and moves and all(m["kind"] == "screen-reframe" for m in moves)
    filt = move_filter(move_segments(moves), 0, 20)
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", clip, "-vf", f"{filt},format=rgb24", "-frames:v", "1", "-f", "rawvideo", "-"],
        check=True,
        capture_output=True,
    ).stdout
    rendered = np.frombuffer(raw, np.uint8).reshape(360, 640, 3)
    assert rendered[:12].mean() > 225  # browser grey is cropped; white application content reaches the top
    assert rendered[-12:].mean() > 150  # the dark OS taskbar is cropped


def test_screen_qa_gates_readability_and_os_chrome():
    clean = Image.new("RGB", (1280, 720), (245, 245, 245))
    small = [{"text": "body", "box": [300, 300, 100, 7], "confidence": 99}]
    gates, info = frame_gates([clean], [small])
    assert not gates["screen_readable"] and gates["no_os_chrome"] and info["text_height_share"] < 0.012
    readable = [{"text": "body", "box": [300, 300, 100, 12], "confidence": 99}]
    gates, _ = frame_gates([clean], [readable])
    assert gates == {"screen_readable": True, "no_os_chrome": True}
    chrome = readable + [{"text": "New Tab", "box": [30, 20, 100, 20], "confidence": 99}]
    gates, info = frame_gates([clean], [chrome])
    assert not gates["no_os_chrome"] and info["chrome_hits"]
