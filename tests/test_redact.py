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
from rushes.contract import RushesError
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
    assert res["redacted"][0]["masked"] == "[masked]" and "ABCDEFGHIJKLMNOP" not in json.dumps(
        res
    )  # listed, masked, never the secret


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_ocr_hit_still_fails_with_redact_off(ocr_ctx):
    ocr_ctx.profile.values["scan.redact"] = False
    with pytest.raises(StageFailed):
        scan_mod.scan(ocr_ctx)


class TimedOCR(FakeOCR):
    """The key is on screen only for source seconds [on, off): the sample time is read from the frame's file name."""

    def __init__(self, on: float, off: float):
        self.on, self.off = on, off

    def __call__(self, path: str):
        t = float(Path(path).stem.split("_")[1])
        return (
            super().__call__(path)
            if self.on <= t < self.off
            else SimpleNamespace(txts=["Settings"], boxes=[[[0, 0], [50, 0], [50, 20], [0, 20]]])
        )


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_text_appearing_between_samples_is_covered(ctx_factory, monkeypatch, tmp_path):
    """Samples at 0.5, 3.5, 6.5, 9.5 s; the key shows from 1.0 to 6.0 s, so only the 3.5 s sample sees it. The blur
    must still cover all of 1.0-6.0: a hit stands until the neighbouring samples, which did not see it."""
    ctx = ctx_factory(**{"scan.ocr": True, "scan.secrets": True, "scan.pii": True, "scan.redact": True, "scan.redact_pad": 0.0})
    src = tmp_path / "main.mkv"
    ff("-f", "lavfi", "-i", "color=c=gray:s=320x180:r=30:d=10", "-c:v", "ffv1", src)
    make_scan_inputs(ctx, src=str(src), pieces=((0.0, 10.0),))
    monkeypatch.setattr(scan_mod, "_ocr_engine", lambda: TimedOCR(1.0, 6.0))
    scan_mod.scan(ctx)
    boxes = read_artifact(ctx.w("redact.json"), "redact")["boxes"]
    assert boxes
    assert min(b["t0"] for b in boxes) <= 1.0 and max(b["t1"] for b in boxes) >= 6.0
    # the windows leave no gap inside 1.0-6.0
    ws = sorted((b["t0"], b["t1"]) for b in boxes)
    reach = ws[0][1]
    for a, b in ws[1:]:
        assert a <= reach or a >= 6.0
        reach = max(reach, b)
    assert read_artifact(ctx.w("scan.json"), "scan")["review"] == []


def test_hit_spanning_a_cut_is_split_per_piece():
    ps = frame_pieces([(1.0, 4.0), (6.0, 8.0)], 30.0)
    assert R.to_output_windows(ps, 3.5, 6.5) == [(2.5, 3.0), (3.0, 3.5)]
    assert R.to_output_windows(ps, 4.2, 5.8) == []  # wholly in the cut part


def test_unknown_source_size_fails_closed():
    with pytest.raises(RushesError):
        R.as_windows([{"t0": 0.0, "t1": 1.0, "x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2}], 0, 0)


def test_box_at_the_frame_edge_stays_inside():
    for box in (
        {"x": 0.99, "y": 0.99, "w": 0.01, "h": 0.01},
        {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
        {"x": 1.0, "y": 1.0, "w": 0.0, "h": 0.0},
    ):
        x, y, w, h = R.pixel_box(box, 1921, 1081)
        assert x >= 0 and y >= 0 and x + w <= 1920 and y + h <= 1080 and w >= 2 and h >= 2


@pytest.mark.parametrize(
    "entry",
    [
        {"rush": "main", "t0": 1, "t1": 2, "x": 0.1, "y": 0.1, "w": 0.2},
        {"rush": "main", "t0": 2, "t1": 1, "x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2},
        {"rush": "main", "t0": 1, "t1": 2, "x": 0.9, "y": 0.1, "w": 0.3, "h": 0.2},
        {"rush": "main", "t0": "a", "t1": 2, "x": 0, "y": 0, "w": 0.1, "h": 0.1},
    ],
)
def test_bad_manual_box_is_a_stage_failure_with_a_fix(ctx_factory, tmp_path, entry):
    ctx = ctx_factory(**{"scan.redact": True})
    make_scan_inputs(ctx, src=str(tmp_path / "main.mkv"))
    (ctx.take / "edits.json").write_text(json.dumps({"schema": "rushes.edits/2", "redact": [entry]}))
    try:
        scan_mod.scan(ctx)
    except StageFailed as e:
        assert e.fix and "redact" in e.message
    except RushesError:
        pass  # the edits schema itself refused it, also a usage error with a fix
    else:
        raise AssertionError("a bad redact entry must fail")


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_cut_policy_maps_redactions_through_the_rewritten_edl(ocr_ctx, monkeypatch):
    """on_hit=cut: build_edl rewrites edl.json; the blur windows follow the new output times."""
    from rushes.stages import cut as cut_mod

    ocr_ctx.profile.values["scan.on_hit"] = "cut"
    write_artifact(ocr_ctx.w("sentences.json"), "sentences", [{"id": 1, "t0": 1.0, "t1": 2.0, "text": f"the key is {FAKE_KEY}"}])

    def fake_build_edl(ctx, extra_cut=None):  # the first piece (source 1-4) goes: only 6-8 remains, at output 0-2
        edl = read_artifact(ctx.w("edl.json"), "edl")
        ps = frame_pieces([(6.0, 8.0)], 30.0)
        edl["pieces"] = [
            {"rush": "main", "src0": p.src0, "src1": p.src1, "out0": p.out0, "out1": p.out1, "f0": p.f0, "f1": p.f1} for p in ps
        ]
        edl["runtime"] = 2.0
        write_artifact(ctx.w("edl.json"), "edl", edl)
        return edl

    monkeypatch.setattr(cut_mod, "build_edl", fake_build_edl)
    scan_mod.scan(ocr_ctx)
    boxes = read_artifact(ocr_ctx.w("redact.json"), "redact")["boxes"]
    assert [(b["t0"], b["t1"]) for b in boxes] == [(0.0, 2.0)]  # the old EDL would have put it at 3-5


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_blur_fit_background_is_blurred_too(tmp_path):
    """fit=blur: the blurred-fill background is made from the source, so the redaction must be in it as well."""
    from rushes.hardware import mezzanine_encoder
    from rushes.render.compose import Source, WindowSources, compose_window
    from rushes.render.windows import split_windows

    src = tmp_path / "main.mkv"
    textured_clip(src, seconds=1)
    full = {"t0": 0.0, "t1": 1.0, "x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}
    out = {}
    for name, boxes in (("plain", []), ("blur", [full])):
        pseudo = R.as_windows(boxes, W, H)
        (w,) = split_windows(1.0, 30, pseudo)
        S = WindowSources(
            30.0,
            "30",
            180,
            320,
            "yuv420p",
            [(0, Source(str(src), 0, 30))],
            {},
            fit="blur",
            redact={o["id"]: o for o in pseudo},
            src_size=(W, H),
        )
        compose_window(w, S, None, mezzanine_encoder("ffv1", "yuv420p"), tmp_path / f"{name}.mkv")
        raw = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(tmp_path / f"{name}.mkv"),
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
        out[name] = np.frombuffer(raw, np.uint8).reshape(320, 180)
    # the background strips (top and bottom of the 9:16 frame) differ once the source was blurred first
    assert lap_var(out["blur"][:40]) <= lap_var(out["plain"][:40])
    assert lap_var(out["blur"][140:180]) < 0.2 * lap_var(out["plain"][140:180])  # the foreground itself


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

    pseudo = R.as_windows([b], W, H)
    ws = split_windows(2.0, 30, pseudo)
    assert [(w.f0, w.f1, len(w.overlays)) for w in ws] == [(0, 15, 0), (15, 45, 1), (45, 60, 0)]
    S = WindowSources(
        30.0, "30", W, H, "yuv420p", [(0, Source(str(src), 15, 60))], {}, redact={o["id"]: o for o in pseudo}, src_size=(W, H)
    )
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
def test_blur_box_on_rotated_footage_uses_the_display_size(tmp_path):
    """A phone clip stored 320x180 with rotation metadata decodes as 180x320 (ffmpeg auto-rotates, like the OCR stills),
    so the normalised box must be placed on the decoded size, not the stored one."""
    from rushes.hardware import mezzanine_encoder
    from rushes.render.compose import Source, WindowSources, compose_window
    from rushes.render.windows import split_windows

    coded = tmp_path / "coded.mkv"
    textured_clip(coded, seconds=1)
    src = tmp_path / "phone.mov"
    ff("-display_rotation", "90", "-i", coded, "-c", "copy", src)
    assert R.frame_size(src) == (H, W)

    def gray(f):
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(f), "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True
        ).stdout
        return np.frombuffer(raw, np.uint8).reshape(-1, W, H)

    shown = gray(src)[0]  # the patch where ffmpeg shows it: find it, then blur exactly there
    ys, xs = np.nonzero(np.abs(shown.astype(int) - 90) > 3)
    box = {"x": xs.min() / H, "y": ys.min() / W, "w": (xs.max() + 1 - xs.min()) / H, "h": (ys.max() + 1 - ys.min()) / W}
    pseudo = R.as_windows([{"t0": 0.0, "t1": 1.0, **box}], *R.frame_size(src))
    (w,) = split_windows(1.0, 30, pseudo)
    S = WindowSources(
        30.0,
        "30",
        H,
        W,
        "yuv420p",
        [(0, Source(str(src), 0, 30))],
        {},
        redact={o["id"]: o for o in pseudo},
        src_size=R.frame_size(src),
    )
    dst = tmp_path / "w.mkv"
    compose_window(w, S, None, mezzanine_encoder("ffv1", "yuv420p"), dst)
    out = gray(dst)[0]
    region = (slice(ys.min() + 4, ys.max() - 3), slice(xs.min() + 4, xs.max() - 3))
    assert lap_var(out[region]) < 0.1 * lap_var(shown[region])


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_blurred_region_loses_detail(tmp_path):
    from rushes.hardware import mezzanine_encoder
    from rushes.render.compose import Source, WindowSources, compose_window
    from rushes.render.windows import split_windows

    src = tmp_path / "main.mkv"
    textured_clip(src, seconds=1)
    box = {"x": 100 / W, "y": 60 / H, "w": 120 / W, "h": 40 / H}
    pseudo = R.as_windows([{"t0": 0.0, "t1": 1.0, **box}], W, H)
    (w,) = split_windows(1.0, 30, pseudo)
    S = WindowSources(
        30.0, "30", W, H, "yuv420p", [(0, Source(str(src), 0, 30))], {}, redact={o["id"]: o for o in pseudo}, src_size=(W, H)
    )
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


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_shorts_are_blurred_too(sample_run):
    """A redact box over the whole frame for the whole take: the short's picture (above its captions) loses its edges."""
    from rushes.cli import main

    take, out = sample_run.take, sample_run.out
    short = out / "out" / "short_1.mp4"

    def top(path: Path) -> float:
        """The most detailed of a few frames (the reframe follows the subject; the moving square comes and goes)."""
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-vf", "fps=1/2", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
            capture_output=True,
            check=True,
        ).stdout
        frs = np.frombuffer(raw, np.uint8).reshape(-1, 1920, 1080).astype(np.float64)
        edge = 0.0
        for f in frs:  # the sharpest edge above the vertical caption band
            g = f[: int(1920 * 0.62)]
            lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
            edge = max(edge, float(np.abs(lap).max()))
        return edge

    before = top(short)
    (take / "edits.json").write_text(
        json.dumps({"redact": [{"rush": "main", "t0": 0.0, "t1": 600.0, "x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}]})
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
    assert main([*args, "--out", str(out), "--json"]) == 0
    assert before >= 20 and top(short) <= 0.3 * before  # a sharp edge before; after, only the blur's soft blob
