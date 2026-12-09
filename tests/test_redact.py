"""Redaction boxes: OCR hits and manual boxes -> work/redact.json (output time) -> blurred in the render (V10)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rushes import redact as R
from rushes.artifacts import read_artifact, write_artifact
from rushes.pipeline import StageFailed
from rushes.stages import scan as scan_mod
from rushes.timeline import frame_pieces

from .conftest import has_ffmpeg

FAKE_KEY = "AKIA" + "ABCDEFGHIJKLMNOP"  # split so secret scanners do not flag the fixture
W, H = 320, 180


def ff(*a):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, a)], check=True, capture_output=True)


def lap_var(gray: np.ndarray) -> float:
    g = gray.astype(np.float64)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def textured_clip(dst: Path, seconds: int = 3, fps: int = 30) -> None:
    """Synthetic screen: flat grey with a high-detail patch (a stand-in for small text) at x 100..220, y 60..100."""
    rng = np.random.default_rng(7)
    frame = np.full((H, W, 3), 90, np.uint8)
    frame[60:100, 100:220] = rng.integers(0, 256, (40, 120, 3), dtype=np.uint8)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-"]
    subprocess.run([*cmd, "-c:v", "ffv1", "-pix_fmt", "yuv420p", str(dst)], input=frame.tobytes() * (seconds * fps), check=True)


def make_scan_inputs(ctx, *, src: str = "main.mkv", pieces=((0.0, 3.0),)) -> None:
    ctx.work.mkdir(parents=True, exist_ok=True)
    ps = frame_pieces(list(pieces), 30.0)
    runtime = ps[-1].out1
    edl = {
        "engine": "t",
        "fps": 30.0,
        "out_fps": 30.0,
        "source": src,
        "pieces": [
            {"rush": "main", "src0": p.src0, "src1": p.src1, "out0": p.out0, "out1": p.out1, "f0": p.f0, "f1": p.f1} for p in ps
        ],
        "runtime": runtime,
        "source_duration": 12.0,
        "cut_sentences": [],
        "kept_sentences": [1],
        "chapters": [],
        "reject": [],
        "warnings": [],
    }
    write_artifact(ctx.w("edl.json"), "edl", edl)
    write_artifact(ctx.w("sentences.json"), "sentences", [{"id": 1, "t0": 0.0, "t1": 1.0, "text": "hello there"}])


class FakeOCR:
    """Stands in for RapidOCR: one line holding the fake key, at x 0.30..0.60, y 0.20..0.30 of the frame."""

    def __call__(self, path: str):
        w, h = 1280, 720
        quad = [[0.30 * w, 0.20 * h], [0.60 * w, 0.20 * h], [0.60 * w, 0.30 * h], [0.30 * w, 0.30 * h]]
        return SimpleNamespace(txts=["Settings", f"key {FAKE_KEY}"], boxes=[[[0, 0], [50, 0], [50, 20], [0, 20]], quad])


@pytest.fixture
def ocr_ctx(ctx_factory, monkeypatch, tmp_path):
    ctx = ctx_factory(**{"scan.ocr": True, "scan.secrets": True, "scan.pii": True, "scan.redact": True, "scan.redact_pad": 0.01})
    src = tmp_path / "main.mkv"
    ff("-f", "lavfi", "-i", "color=c=gray:s=1280x720:r=30:d=8", "-c:v", "ffv1", src)
    make_scan_inputs(ctx, src=str(src), pieces=((1.0, 4.0), (6.0, 8.0)))
    monkeypatch.setattr(scan_mod, "_ocr_engine", lambda: FakeOCR())
    return ctx


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_ocr_hit_becomes_blur_box(ocr_ctx):
    scan_mod.scan(ocr_ctx)
    boxes = read_artifact(ocr_ctx.w("redact.json"), "redact")["boxes"]
    assert boxes, "the key on screen must become a redaction box"
    b = boxes[0]
    pad = 0.01
    assert b["x"] == pytest.approx(0.30 - pad) and b["y"] == pytest.approx(0.20 - pad)
    assert b["w"] == pytest.approx(0.30 + 2 * pad) and b["h"] == pytest.approx(0.10 + 2 * pad)
    # times are OUTPUT time: pieces are 1-4 (out 0-3) and 6-8 (out 3-5); a sample at source 1.5 s shows up at out 0.5 s
    assert all(0 <= x["t0"] < x["t1"] <= 5.0 + 1e-6 for x in boxes)
    assert min(x["t0"] for x in boxes) == pytest.approx(0.0)
    res = read_artifact(ocr_ctx.w("scan.json"), "scan")
    assert res["review"] == []  # blurred, so the run no longer fails
    assert res["redacted"] and "ABCDEFGHIJKLMNOP" not in json.dumps(res)  # listed, masked, never the secret


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_ocr_hit_still_fails_with_redact_off(ocr_ctx):
    ocr_ctx.profile.values["scan.redact"] = False
    with pytest.raises(StageFailed):
        scan_mod.scan(ocr_ctx)


def test_hit_spanning_a_cut_is_split_per_piece():
    ps = frame_pieces([(1.0, 4.0), (6.0, 8.0)], 30.0)
    assert R.to_output_windows(ps, 3.5, 6.5) == [(2.5, 3.0), (3.0, 3.5)]
    assert R.to_output_windows(ps, 4.2, 5.8) == []  # wholly in the cut part


def test_fit_mapping_pad_and_crop():
    full = {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}
    pad = R.map_box_fit(full, 1920, 1080, 1080, 1920, "pad")  # 16:9 into 9:16: letterboxed
    assert pad["x"] == 0 and pad["w"] == 1 and pad["h"] == pytest.approx(1080 * (1080 / 1920) / 1920)
    crop = R.map_box_fit({"x": 0.0, "y": 0.0, "w": 0.1, "h": 0.1}, 1920, 1080, 1080, 1920, "crop")
    assert crop is None  # cropped away on the left edge of a vertical crop


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_manual_redact_box_applied(ctx_factory, tmp_path):
    ctx = ctx_factory(**{"scan.redact": True})
    src = tmp_path / "main.mkv"
    textured_clip(src)
    make_scan_inputs(ctx, src=str(src), pieces=((0.5, 2.5),))
    (ctx.take / "edits.json").write_text(
        json.dumps({"redact": [{"rush": "main", "t0": 1.0, "t1": 2.0, "x": 100 / W, "y": 60 / H, "w": 120 / W, "h": 40 / H}]})
    )
    scan_mod.scan(ctx)
    (b,) = read_artifact(ctx.w("redact.json"), "redact")["boxes"]
    assert (b["t0"], b["t1"]) == (0.5, 1.5)  # source 1.0-2.0 is output 0.5-1.5 (the piece starts at 0.5)
    assert b["origin"] == "edits"

    # render it: the same box, window by window, through the compose step
    from rushes.hardware import mezzanine_encoder
    from rushes.media import count_frames
    from rushes.render.compose import Source, WindowSources, compose_window
    from rushes.render.windows import split_windows

    pseudo = R.as_windows([b], W, H, W, H, "pad")
    ws = split_windows(2.0, 30, pseudo)
    assert [(w.f0, w.f1, len(w.overlays)) for w in ws] == [(0, 15, 0), (15, 45, 1), (45, 60, 0)]
    S = WindowSources(30.0, "30", W, H, "yuv420p", [(0, Source(str(src), 15, 60))], {}, redact={o["id"]: o for o in pseudo})
    enc = mezzanine_encoder("ffv1", "yuv420p")
    got = []
    for i, w in enumerate(ws):
        dst = tmp_path / f"w{i}.mkv"
        compose_window(w, S, None, enc, dst)
        assert count_frames(dst) == w.frames
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(dst), "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True
        ).stdout
        got.append(np.frombuffer(raw, np.uint8).reshape(-1, H, W))
    box = lambda fr: lap_var(fr[0, 60:100, 100:220])  # noqa: E731
    assert box(got[0]) > 1000 and box(got[2]) > 1000  # outside the window: untouched
    assert box(got[1]) < 0.1 * box(got[0])  # inside: detail gone
    assert np.abs(got[1][:, 120:180, 0:90].astype(int) - 90).max() <= 2  # outside the box: untouched


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_blurred_region_loses_detail(tmp_path):
    from rushes.hardware import mezzanine_encoder
    from rushes.render.compose import Source, WindowSources, compose_window
    from rushes.render.windows import split_windows

    src = tmp_path / "main.mkv"
    textured_clip(src, seconds=1)
    box = {"x": 100 / W, "y": 60 / H, "w": 120 / W, "h": 40 / H}
    pseudo = R.as_windows([{"t0": 0.0, "t1": 1.0, **box}], W, H, W, H, "pad")
    (w,) = split_windows(1.0, 30, pseudo)
    S = WindowSources(30.0, "30", W, H, "yuv420p", [(0, Source(str(src), 0, 30))], {}, redact={o["id"]: o for o in pseudo})
    dst = tmp_path / "w.mkv"
    compose_window(w, S, None, mezzanine_encoder("ffv1", "yuv420p"), dst)
    raw = lambda f: np.frombuffer(  # noqa: E731
        subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(f), "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True
        ).stdout,
        np.uint8,
    ).reshape(-1, H, W)
    before, after = raw(src)[0, 60:100, 100:220], raw(dst)[0, 60:100, 100:220]
    assert lap_var(after) <= 0.1 * lap_var(before)  # Laplacian variance drops by at least 90 %


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_sample_take_master_is_blurred_by_edits_redact(sample_run):
    """End to end: a manual redact box in edits.json -> scan -> redact.json -> the rendered master (window path)."""
    from rushes.cli import main
    from rushes.media import count_frames

    take, out = sample_run.take, sample_run.out
    master = out / "out" / "master.mp4"
    n = count_frames(master)

    def frame(t: float) -> np.ndarray:
        raw = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                f"{t:.3f}",
                "-i",
                str(master),
                "-frames:v",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "gray",
                "-",
            ],
            capture_output=True,
            check=True,
        ).stdout
        return np.frombuffer(raw, np.uint8).reshape(360, 640)

    # the sample's gradient background has a timestamp burned in at the top left (drawtext): a box over it
    t_in = 2.0
    before = lap_var(frame(t_in)[10:60, 10:200])
    edl = read_artifact(out / "work" / "edl.json", "edl")
    # a source window that covers output 1.0-3.0 of the first piece
    p = edl["pieces"][0]
    s0 = p["src0"] + 1.0
    (take / "edits.json").write_text(
        json.dumps(
            {"redact": [{"rush": "main", "t0": s0, "t1": s0 + 2.0, "x": 10 / 640, "y": 10 / 360, "w": 190 / 640, "h": 50 / 360}]}
        )
    )
    args = [
        "run",
        str(take),
        "--profile",
        "talking-head",
        "--hardware",
        "cpu",
        "--set",
        "render.width=640",
        "--set",
        "render.height=360",
    ]
    assert main([*args, "--out", str(out), "--to", "render", "--json"]) == 0
    assert count_frames(master) == n  # exact frame count preserved
    boxes = read_artifact(out / "work" / "redact.json", "redact")["boxes"]
    assert boxes and boxes[0]["t0"] == pytest.approx(p["out0"] + 1.0)
    assert lap_var(frame(p["out0"] + 2.0)[10:60, 10:200]) <= 0.1 * max(before, 1e-9)
    assert before > 5.0, before  # the region really had detail
