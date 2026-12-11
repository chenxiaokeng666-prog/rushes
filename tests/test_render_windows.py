"""Render: overlay windows, overlays PTS-shifted, captions last, exact concat, one lossy encode (ADR 0006, DESIGN 10.15)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rushes import mezzanine
from rushes.artifacts import write_artifact
from rushes.cli import main
from rushes.media import count_frames, probe, video_stream
from rushes.pipeline import Ctx, mezzanine_writer
from rushes.profiles import load
from rushes.render.windows import Window, split_windows

from .conftest import has_ffmpeg

FPS = [23.976, 24, 25, 29.97, 30, 50, 59.94, 60]
ffmpeg_only = pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")


# ---------------------------------------------------------------------------------------------------- windows


@st.composite
def overlay_lists(draw) -> tuple[float, float, list[dict]]:
    runtime = draw(st.floats(0.2, 120, allow_nan=False))
    fps = draw(st.sampled_from(FPS))
    n = draw(st.integers(0, 8))
    ovs = []
    for i in range(n):
        a = draw(st.floats(-1, runtime + 1, allow_nan=False))
        d = draw(st.floats(0, 20, allow_nan=False))
        ovs.append({"id": f"o{i}", "kind": "graphic", "out0": a, "out1": a + d, "z": draw(st.integers(-2, 3))})
    return runtime, fps, ovs


@settings(max_examples=200, deadline=None)
@given(overlay_lists())
def test_windows_partition_runtime(case):
    runtime, fps, ovs = case
    ws = split_windows(runtime, fps, ovs)
    n = round(runtime * fps)
    assert ws and ws[0].f0 == 0 and ws[-1].f1 == n
    assert all(w.f1 > w.f0 for w in ws)  # no empty window
    assert all(a.f1 == b.f0 and a.out1 == b.out0 for a, b in zip(ws, ws[1:]))  # contiguous, non-overlapping
    assert sum(w.f1 - w.f0 for w in ws) == n  # frames sum exact
    assert all(w.out0 == pytest.approx(w.f0 / fps, abs=1e-9) and w.out1 == pytest.approx(w.f1 / fps, abs=1e-9) for w in ws)
    assert ws[0].out0 == 0.0 and ws[-1].out1 == pytest.approx(n / fps)
    by_id = {o["id"]: o for o in ovs}
    for w in ws:  # an overlay is active in a window iff its frame range covers the whole window
        for o in ovs:
            a, b = max(0, round(o["out0"] * fps)), min(n, round(o["out1"] * fps))
            covers = a <= w.f0 and w.f1 <= b and b > a
            assert (o["id"] in w.overlays) == covers
            assert covers or (b <= w.f0 or a >= w.f1 or b <= a)  # never partly active: windows cut at every edge
        zs = [(by_id[i].get("z", 0), i) for i in w.overlays]
        assert zs == sorted(zs)  # composited bottom to top
    assert all(a.overlays != b.overlays for a, b in zip(ws, ws[1:]))  # cut only where the active set changes


@settings(max_examples=100, deadline=None)
@given(overlay_lists(), st.lists(st.floats(0, 1), max_size=40), st.integers(1, 5))
def test_limit_runs_keeps_partition(case, rel, k):
    from rushes.render.windows import limit_runs

    runtime, fps, ovs = case
    n = round(runtime * fps)
    edges = sorted({round(x * n) for x in rel})
    ws = limit_runs(split_windows(runtime, fps, ovs), edges, fps, k)
    assert ws[0].f0 == 0 and ws[-1].f1 == n and all(a.f1 == b.f0 for a, b in zip(ws, ws[1:]))
    for w in ws:  # at most k pieces start inside or at a window: at most k runs to decode
        assert sum(1 for e in edges if w.f0 < e < w.f1) <= k - 1
    for w in ws:  # overlays unchanged by the extra cuts
        assert w.overlays == next(x.overlays for x in split_windows(runtime, fps, ovs) if x.f0 <= w.f0 < x.f1)


def test_windows_without_overlays_is_one_window():
    assert split_windows(10.0, 30, []) == [Window(0.0, 10.0, 0, 300, ())]


def test_render_piece_start_uses_audio_offset_plus_picture_delay():
    from rushes.render.fastpath import piece_starts
    from rushes.timeline import Piece, video_offset_s

    p = Piece("main", src0=2.0, src1=3.0, out0=3.0, out1=4.0, f0=90, f1=120)
    ing = {"offsets": {"main": 0.2}, "video_delays": {"main": {"video_delay_ms": 300, "source": "measured"}}}
    start, frames = piece_starts([p], 30.0, video_offset_s(ing, "main"))[0]
    assert start == round((p.src0 + 0.2 + 0.3) * 30) == 75 and frames == 30


# ---------------------------------------------------------------------------------------------------- media helpers


def _ff(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True, capture_output=True)


def _lv(n: int) -> float:
    """Full-range gray value of counter frame ``n`` (limited-range luma 16 + 8n)."""
    return 8 * n * 255 / 219


def _gray_frames(path: Path, w: int, h: int) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w)


def _counter_clip(path: Path, frames: int, size: int = 64, rate: str = "30") -> None:
    """Opaque overlay whose luma encodes its own frame number (8 levels per frame)."""
    _ff(
        *("-f", "lavfi", "-i", f"color=c=black:s={size}x{size}:r={rate}:d=10"),
        *("-vf", "geq=lum='16+8*N':cb=128:cr=128,format=yuva420p", "-frames:v", frames),
        *("-c:v", "ffv1", path),
    )


def _base(path: Path, seconds: float, rate: str = "30", color: str = "gray") -> None:
    _ff("-f", "lavfi", "-i", f"color=c={color}:s=320x180:r={rate}:d={seconds}", "-c:v", "ffv1", path)


def _sources(tmp_path: Path, base: Path, frames: int, fps: float, overlays: dict, rate: str = "30"):
    from rushes.render.compose import Source, WindowSources

    return WindowSources(
        fps=fps,
        rate=rate,
        width=320,
        height=180,
        pix_fmt="yuv420p",
        base=[(0, Source(str(base), 0, frames))],
        overlays=overlays,
    )


# ---------------------------------------------------------------------------------------------------- compose


@ffmpeg_only
def test_overlay_shifted_to_window_start(tmp_path):
    from rushes.hardware import mezzanine_encoder
    from rushes.render.compose import compose_window

    base = tmp_path / "base.mkv"
    _base(base, 3)
    clip_a, clip_b = tmp_path / "a.mkv", tmp_path / "b.mkv"
    _counter_clip(clip_a, 30)
    _counter_clip(clip_b, 30)
    ovs = [
        {
            "id": "a",
            "kind": "graphic",
            "out0": 1.0,
            "out1": 2.0,
            "box": {"x": 0, "y": 0, "w": 0.2, "h": 0.2},
            "clip": str(clip_a),
        },
        {
            "id": "b",
            "kind": "graphic",
            "out0": 1.5,
            "out1": 2.5,
            "box": {"x": 0.5, "y": 0.5, "w": 0.2, "h": 0.2},
            "clip": str(clip_b),
            "z": 1,
        },
    ]
    ws = split_windows(3.0, 30, ovs)
    assert [(w.f0, w.f1, w.overlays) for w in ws] == [
        (0, 30, ()),
        (30, 45, ("a",)),
        (45, 60, ("a", "b")),
        (60, 75, ("b",)),
        (75, 90, ()),
    ]
    src = _sources(tmp_path, base, 90, 30.0, {o["id"]: o for o in ovs})
    enc = mezzanine_encoder("ffv1", "yuv420p")
    for k in (1, 2, 3):
        dst = tmp_path / f"w{k}.mkv"
        compose_window(ws[k], src, None, enc, dst)
        assert count_frames(dst) == ws[k].f1 - ws[k].f0
        fr = _gray_frames(dst, 320, 180)
        a_luma = fr[:, 10:26, 10:26].mean(axis=(1, 2))  # inside overlay a's box (top-left 64x36)
        b_luma = fr[:, 100:120, 170:220].mean(axis=(1, 2))  # inside overlay b's box (from 160,90)
        if k == 1:  # window starts at a's out0: a shows its own frame 0, then 1, 2, ...
            assert a_luma[0] == pytest.approx(_lv(0), abs=3) and a_luma[5] == pytest.approx(_lv(5), abs=3)
        if k == 2:  # window starts 15 frames into a and at b's out0
            assert a_luma[0] == pytest.approx(_lv(15), abs=3)
            assert b_luma[0] == pytest.approx(_lv(0), abs=3) and b_luma[3] == pytest.approx(_lv(3), abs=3)
        if k == 3:  # b continues: 15 frames in
            assert b_luma[0] == pytest.approx(_lv(15), abs=3)


@ffmpeg_only
def test_captions_drawn_over_overlays(tmp_path):
    from rushes.hardware import mezzanine_encoder
    from rushes.render.compose import compose_window

    base = tmp_path / "base.mkv"
    _base(base, 2)
    clip = tmp_path / "black.mkv"  # opaque black overlay over the whole frame
    _ff("-f", "lavfi", "-i", "color=c=black:s=320x180:r=30:d=2", "-vf", "format=yuva420p", "-c:v", "ffv1", clip)
    ov = {"id": "box", "kind": "camoverlay", "out0": 0.0, "out1": 2.0, "clip": str(clip), "z": 5}
    ass = tmp_path / "c.ass"  # a white vector rectangle in the middle (an ASS drawing needs no font), from 0.5 s
    ass.write_text(
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 320\nPlayResY: 180\n\n[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
        "MarginR, MarginV, Encoding\n"
        "Style: D,Arial,20,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:00.50,0:00:02.00,D,,0,0,0,,{\\pos(140,70)\\p1}m 0 0 l 40 0 40 40 0 40{\\p0}\n"
    )
    w = split_windows(2.0, 30, [ov])[0]
    dst = tmp_path / "w.mkv"
    compose_window(w, _sources(tmp_path, base, 60, 30.0, {"box": ov}), ass, mezzanine_encoder("ffv1", "yuv420p"), dst)
    fr = _gray_frames(dst, 320, 180)
    assert fr[0].max() < 40  # before the cue: the opaque overlay hides the gray base everywhere
    assert fr[20, 80:100, 150:170].mean() > 200  # caption drawn on top of the overlay, in output time (0.67 s)
    assert fr[20, 10:30, 10:30].mean() < 40


# ---------------------------------------------------------------------------------------------------- full path


def _make_take(tmp_path: Path, rate: str = "30000/1001", seconds: float = 4.0) -> Path:
    take = tmp_path / "take"
    take.mkdir()
    _ff(
        *("-f", "lavfi", "-i", f"testsrc2=size=320x180:rate={rate}", "-f", "lavfi", "-i", "sine=f=330:sample_rate=48000"),
        *("-t", seconds, "-c:v", "libx264", "-preset", "ultrafast", "-g", "15", "-c:a", "aac", "-shortest"),
        take / "take.mp4",
    )
    return take


def _full_ctx(tmp_path: Path, **values) -> tuple[Ctx, dict]:
    """A run folder at the render stage: ingest/edl/picture/mix/captions/overlays written by hand, 29.97 fps source."""
    from rushes.media import fps_of
    from rushes.stages.cut import timeline

    take = _make_take(tmp_path)
    prof = load("talking-head", hardware="cpu", overrides=["render.width=320", "render.height=180"])
    prof.values.update(
        {"matte.enabled": False, "skin.enabled": False, "bokeh.enabled": False} | values
    )  # pixel stages only when a test asks
    ctx = Ctx(take=take, outdir=tmp_path / "run", profile=prof)
    vs = video_stream(probe(take / "take.mp4"))
    fps = fps_of(vs)
    ing = {"main": str(take / "take.mp4"), "cam": None, "duration": 4.0, "fps": fps, "offsets": {}, "warnings": []}
    ing |= {"width": 320, "height": 180, "codec": "h264", "rotation": 0, "audio_streams": 1, "audio_file": None}
    write_artifact(ctx.w("ingest.json"), "ingest", ing)
    pieces = [{"src0": 0.2002, "src1": 1.1345, "sids": [0]}, {"src0": 1.6683, "src1": 2.5025, "sids": [1]}]
    pieces += [{"src0": 2.9363, "src1": 3.8705, "sids": [2]}]
    runtime = timeline(pieces, fps)
    edl = {"engine": "words", "fps": fps, "out_fps": fps, "source": ing["main"], "pieces": pieces, "runtime": runtime}
    edl |= {"source_duration": 4.0, "cut_sentences": [], "kept_sentences": [0, 1, 2], "chapters": [], "reject": []}
    edl["warnings"] = []
    write_artifact(ctx.w("edl.json"), "edl", edl)
    plan = {"layout": "single", "fit": "pad", "pre": [], "width": 320, "height": 180, "pip": None, "plugins_skipped": []}
    write_artifact(ctx.w("picture.json"), "picture", plan)
    _ff("-f", "lavfi", "-i", f"sine=f=220:sample_rate=48000:d={runtime}", "-c:a", "pcm_f32le", ctx.w("mix.wav"))
    return ctx, edl


@ffmpeg_only
@pytest.mark.parametrize(("mezz_codec", "bumpers"), [("ffv1", False), ("prores", True)])
def test_no_double_encode_generation(tmp_path, monkeypatch, mezz_codec, bumpers):
    from rushes.render import ff
    from rushes.stages.render import render

    values = {"skin.enabled": True, "bokeh.enabled": False, "render.keep_mezzanine": True, "render.mezzanine": mezz_codec}
    values["graphics.enabled"] = True  # the hand-written graphics overlay below belongs to an enabled stage
    if bumpers:  # an intro (with audio) and an outro (no audio), other size and rate: parts of the same single encode
        intro, outro = tmp_path / "intro.mp4", tmp_path / "outro.mov"
        _ff(
            *("-f", "lavfi", "-i", "testsrc=size=160x120:rate=25:d=1", "-f", "lavfi", "-i", "sine=f=880:d=1"),
            *("-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", intro),
        )
        _ff("-f", "lavfi", "-i", "color=c=blue:s=320x240:r=24:d=0.5", "-c:v", "qtrle", outro)
        values |= {"render.intro": str(intro), "render.outro": str(outro)}
    ctx, edl = _full_ctx(tmp_path, **values)
    fps = edl["out_fps"]
    p0 = edl["pieces"][0]
    monkeypatch.setenv("RUSHES_CACHE", str(tmp_path / "usercache"))
    # a stub pixel stage wrote piece 0's mezzanine: exactly f1 - f0 frames, frame-exact from the source; 1 and 2 skipped
    a = round(p0["src0"] * fps)
    piece0 = tmp_path / "piece0.mkv"
    _ff(
        *("-i", ctx.take / "take.mp4", "-vf", f"fps=30000/1001,trim=start_frame={a}:end_frame={a + p0['f1'] - p0['f0']},negate"),
        *(("-c:v", "ffv1") if mezz_codec == "ffv1" else ("-c:v", "prores_ks", "-profile:v", "3")),
        *("-an", piece0),
    )
    ctx.stage = "skin"
    entries = {"0000": mezzanine.write_piece(ctx, 0, piece0, p0["f1"] - p0["f0"], fps, {"test": mezz_codec})}
    for k in (1, 2):
        p = edl["pieces"][k]
        entries[f"{k:04d}"] = mezzanine.skip_piece(p["f1"] - p["f0"], "no face")
    mezzanine.write_manifest(ctx, fps, entries)
    ctx.stage = None
    clip = ctx.w("ov.mkv")
    _counter_clip(clip, 40, rate="30000/1001")
    ovs = [
        {
            "id": "g1",
            "kind": "graphic",
            "out0": 0.5,
            "out1": 1.5,
            "box": {"x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2},
            "clip": str(clip),
            "z": 0,
        }
    ]
    write_artifact(ctx.w("overlays") / "graphics.json", "overlays", {"owner": "graphics", "overlays": ovs})
    write_artifact(ctx.w("words_out.json"), "words_out", [[0.1, 0.5, "hello"]])
    ctx.w("captions.ass").write_text(
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 320\nPlayResY: 180\n\n[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    calls: list[list[str]] = []
    real = ff.ffmpeg

    def spy(cmd, **k):
        calls.append([str(c) for c in cmd])
        return real(cmd, **k)

    monkeypatch.setattr(ff, "ffmpeg", spy)
    render(ctx)

    def vcodec(c: list[str]) -> str | None:
        return c[c.index("-c:v") + 1] if "-c:v" in c else None

    lossy = [c for c in calls if vcodec(c) not in (None, "ffv1", "copy")]
    assert len(lossy) == 1, [vcodec(c) for c in calls]  # exactly one lossy generation: the delivery encode
    assert Path(lossy[0][-1]).name.startswith("master")  # written atomically via master.part.mp4
    parts = sorted((ctx.w("render")).glob("window_*.mkv"))
    assert len(parts) == 3  # before, during and after the overlay
    assert not (ctx.w("render") / "joined.mkv").exists()  # the parts feed the encode directly (no joined copy)
    extra = sorted((ctx.w("render")).glob("[io][nu]tro.mkv"))
    assert len(extra) == (2 if bumpers else 0)
    # window parts are FFV1 whatever render.mezzanine says (it governs what the pixel stages write)
    assert all(video_stream(probe(p))["codec_name"] == "ffv1" for p in parts + extra)
    want = sum(p["f1"] - p["f0"] for p in edl["pieces"])
    assert want == round(edl["runtime"] * fps)
    master = json.loads(ctx.o("master.json").read_text())
    bf = sum(count_frames(p) for p in extra)
    assert master["bumper_frames"] == bf and (bf > 0) == bumpers
    if bumpers:  # 1 s at 25 fps -> 30 frames at 29.97; 0.5 s at 24 -> 15
        assert bf == 30 + 15
    assert count_frames(ctx.o("master.mp4")) == want + bf
    assert master["path"] == "windows" and master["frames"] == want + bf and master["mezzanine_writer"] == "skin"
    assert master["mezzanine_pieces"] == 1
    pr = probe(ctx.o("master.mp4"))
    v = video_stream(pr)
    a = next(x for x in pr["streams"] if x["codec_type"] == "audio")
    assert abs(float(a["duration"]) - (want + bf) * 1001 / 30000) <= 1001 / 30000  # A/V within one frame
    assert (v["color_space"], v["color_primaries"], v["color_transfer"], v["color_range"]) == (
        "smpte170m",
        "smpte170m",
        "smpte170m",
        "tv",
    )  # untagged 320x180 source: BT.601 by convention, carried by every part and the delivery


# ---------------------------------------------------------------------------------------------------- mezzanine owner


def test_mezzanine_written_by_last_pixel_stage(ctx_factory):
    """DESIGN 6 q7: the last enabled pixel-changing stage in layer order writes the mezzanine; none -> fast path."""
    from rushes.pipeline import MEZZANINE_STAGES, writes_mezzanine

    assert MEZZANINE_STAGES.index("skin") < MEZZANINE_STAGES.index("bokeh")
    assert "camoverlay" not in MEZZANINE_STAGES and "graphics" not in MEZZANINE_STAGES  # alpha overlays only

    def stub(name):  # what a pixel stage does at the end of its run
        def fn(ctx):
            if writes_mezzanine(ctx, name):
                d = ctx.w("mezz")
                d.mkdir(exist_ok=True)
                (d / "0000.mkv").write_text(name)

        return fn

    def run_all(ctx):
        for n in MEZZANINE_STAGES:
            if ctx.p(f"{n}.enabled"):
                stub(n)(ctx)
        f = ctx.w("mezz") / "0000.mkv"
        return f.read_text() if f.exists() else None

    off = {"skin.enabled": False, "bokeh.enabled": False, "matte.enabled": False}
    assert mezzanine_writer(ctx_factory(**off)) is None
    assert run_all(ctx_factory(**off)) is None
    assert mezzanine_writer(ctx_factory(**off | {"skin.enabled": True})) == "skin"
    assert run_all(ctx_factory(**off | {"skin.enabled": True})) == "skin"
    both = ctx_factory(**{"skin.enabled": True, "bokeh.enabled": True, "matte.enabled": True})
    assert mezzanine_writer(both) == "bokeh" and run_all(both) == "bokeh"
    no_matte = ctx_factory(**{"skin.enabled": True, "bokeh.enabled": True, "matte.enabled": False})
    assert mezzanine_writer(no_matte) == "skin"  # bokeh without a matte passes through: it never owns the mezzanine
    skipped = ctx_factory(**{"skin.enabled": True, "bokeh.enabled": True, "matte.enabled": True, "stages.skip": ["bokeh"]})
    assert mezzanine_writer(skipped) == "skin"


# ---------------------------------------------------------------------------------------------------- e2e


def _run(take: Path, out: Path, *extra: str) -> int:
    return main(
        ["run", str(take), "--profile", "talking-head", "--hardware", "cpu", "--out", str(out)]
        + [
            "--set",
            "render.width=640",
            "--set",
            "render.height=360",
            "--set",
            "matte.enabled=false",
            "--set",
            "skin.enabled=false",
            "--set",
            "bokeh.enabled=false",
            *extra,
        ]
    )


@pytest.mark.e2e
@ffmpeg_only
@pytest.mark.parametrize("rate", ["30", "30000/1001"])
def test_fast_path_unchanged_for_v01_profiles(sample_take, sample_run, tmp_path, rate):
    if rate == "30":  # the session's sample-take run (30 fps source)
        out = sample_run.out
    else:  # the same take re-timed to 29.97 fps: piece starts fall between source frames of a 30 fps grid
        src = sample_take / "take.mp4"
        tmp = tmp_path / "t2997.mp4"
        _ff("-i", src, "-vf", f"fps={rate}", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "copy", tmp)
        tmp.replace(src)
        out = tmp_path / "out"
        assert _run(sample_take, out, "--to", "render") == 0
    edl = json.loads((out / "work" / "edl.json").read_text())
    master = json.loads((out / "out" / "master.json").read_text())
    pad = round(float(edl.get("lead_pad_s") or 0) * edl["out_fps"])  # a held lead-in picture needs the window path
    assert master["path"] == ("windows" if pad else "fast") and not (out / "work" / "mezz").exists()
    want = sum(p["f1"] - p["f0"] for p in edl["pieces"]) + pad
    assert want == round(edl["runtime"] * edl["out_fps"]) + pad
    assert count_frames(out / "out" / "master.mp4") == want  # frame-exact cut (carry F7 item 1)
    vs = video_stream(probe(out / "out" / "master.mp4"))
    assert (vs["width"], vs["height"]) == (640, 360)
    assert vs["avg_frame_rate"] == ("30/1" if rate == "30" else "30000/1001")


@pytest.mark.e2e
@ffmpeg_only
def test_failed_gate_keeps_master_and_publish_refuses(sample_run, capsys):
    out, sample_take = sample_run.out, sample_run.take
    rc = main(
        ["run", str(sample_take), "--profile", "talking-head", "--hardware", "cpu", "--out", str(out), "--json"]
        + [
            "--set",
            "render.width=640",
            "--set",
            "render.height=360",
            "--set",
            "matte.enabled=false",
            "--set",
            "skin.enabled=false",
            "--set",
            "bokeh.enabled=false",
            "--set",
            "qa.max_pause=0.01",
            "--to",
            "qa",
        ]
    )  # only qa re-runs (it reads qa.max_pause)
    env = json.loads(capsys.readouterr().out)
    assert rc == 1 and env["error"]["kind"] == "gate_failed"
    assert (out / "out" / "master.mp4").exists()  # kept for inspection
    assert json.loads((out / "out" / "qa.json").read_text())["pass"] is False
    rc = main(["publish", str(sample_take), "--hardware", "cpu", "--out", str(out), "--dry-run", "--json"])
    env = json.loads(capsys.readouterr().out)
    assert rc == 1 and env["ok"] is False and env["error"]["kind"] == "gate_failed"


# ---------------------------------------------------------------------------------------------------- colour


def _yuv_at(path: Path, w: int, h: int, x: int, y: int) -> tuple[int, int, int]:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
        capture_output=True,
        check=True,
    ).stdout
    Y = np.frombuffer(raw[: w * h], np.uint8).reshape(h, w)
    U = np.frombuffer(raw[w * h : w * h * 5 // 4], np.uint8).reshape(h // 2, w // 2)
    V = np.frombuffer(raw[w * h * 5 // 4 : w * h * 3 // 2], np.uint8).reshape(h // 2, w // 2)
    return int(Y[y, x]), int(U[y // 2, x // 2]), int(V[y // 2, x // 2])


@ffmpeg_only
def test_rgba_overlay_in_output_colour_and_master_tagged(tmp_path):
    """Untagged HD base -> BT.709 limited: a pure red RGBA overlay lands as (63, 102, 240), and every tag is on."""
    from rushes.hardware import EncoderChoice, mezzanine_encoder
    from rushes.media import output_colour
    from rushes.render.compose import Source, WindowSources, compose_window, encode_delivery

    base = tmp_path / "base.mkv"
    _ff("-f", "lavfi", "-i", "color=c=gray:s=1280x720:r=30:d=1", "-c:v", "ffv1", base)
    assert "color_space" not in video_stream(probe(base))  # untagged
    red = tmp_path / "red.mkv"
    _ff("-f", "lavfi", "-i", "color=c=red:s=128x128:r=30:d=1", "-vf", "format=bgra", "-c:v", "ffv1", red)
    colour = output_colour(video_stream(probe(base)))
    assert (colour.space, colour.primaries, colour.trc) == ("bt709", "bt709", "bt709")
    ov = {"id": "r", "kind": "graphic", "out0": 0, "out1": 1, "box": {"x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5}, "clip": str(red)}
    src = WindowSources(30.0, "30", 1280, 720, "yuv420p", [(0, Source(str(base), 0, 30))], {"r": ov}, colour=colour)
    w = split_windows(1.0, 30, [ov])[0]
    part = tmp_path / "w.mkv"
    compose_window(w, src, None, mezzanine_encoder("ffv1", "yuv420p"), part)
    y, u, v = _yuv_at(part, 1280, 720, 640, 360)
    assert abs(y - 63) <= 2 and abs(u - 102) <= 2 and abs(v - 240) <= 2, (y, u, v)
    vs = video_stream(probe(part))
    assert (vs["color_space"], vs["color_range"]) == ("bt709", "tv")
    wav = tmp_path / "a.wav"
    _ff("-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono", "-t", "1", wav)
    master = tmp_path / "m.mp4"
    cpu = EncoderChoice.delivery("cpu", "libx264", 20)
    encode_delivery(part, wav, cpu, master, fps=30.0, frames=30, colour=colour)
    vs = video_stream(probe(master))
    assert (vs["color_space"], vs["color_primaries"], vs["color_transfer"], vs["color_range"]) == ("bt709",) * 3 + ("tv",)


# ---------------------------------------------------------------------------------------------------- publish


@ffmpeg_only
def test_publish_refused_when_render_gate_fails_after_a_pass(tmp_path, monkeypatch, capsys):
    """A passing qa.json from an earlier master never vouches for a newer one whose render gate failed."""
    import rushes.stages.render as R
    from rushes.pipeline import load_stages, mark, run_stage

    ctx, _edl = _full_ctx(tmp_path, **{"render.keep_mezzanine": False})
    st = load_stages()["render"]
    assert run_stage(ctx, st)
    write_artifact(ctx.o("qa.json"), "qa", {"pass": True, "gates": {"frame_count": True}, "failed": []})
    mark(ctx, "qa", "done")
    (ctx.o("meta.json")).write_text(json.dumps({"snippet": {"title": "t"}, "status": {"privacyStatus": "private"}}))
    pub = [
        "publish",
        str(ctx.take),
        "--profile",
        "talking-head",
        "--hardware",
        "cpu",
        "--out",
        str(ctx.outdir),
        "--dry-run",
        "--json",
    ]
    real = R.count_frames
    monkeypatch.setattr(R, "count_frames", lambda p: real(p) + 1)  # the master comes out one frame long
    assert not run_stage(ctx, st, force=True)
    qa = json.loads(ctx.o("qa.json").read_text())
    assert qa["pass"] is False and qa["failed"] == ["render.frame_count"]
    assert ctx.o("master.mp4").exists()  # kept for inspection
    rc = main(pub)
    env = json.loads(capsys.readouterr().out)
    assert rc == 1 and env["error"]["kind"] == "gate_failed"
    # also refused when qa.json passes but qa is older than the latest render
    write_artifact(ctx.o("qa.json"), "qa", {"pass": True, "gates": {}, "failed": []})
    rc = main(pub)
    env = json.loads(capsys.readouterr().out)
    assert rc == 1 and env["error"]["kind"] == "gate_failed" and "render is failed" in env["error"]["message"]


# ---------------------------------------------------------------------------------------------------- VFR end to end


@ffmpeg_only
@pytest.mark.parametrize("path", ["fast", "windows"])
def test_vfr_phone_footage_renders_frame_exact(tmp_path, path):
    """Review focus 1 through render: a variable-frame-rate rush is ingested (flagged), cut and rendered on both paths;
    the master has exactly sum(f1 - f0) frames at the conformed rate."""
    from rushes import overlays
    from rushes.stages.cut import timeline
    from rushes.stages.ingest import ingest
    from rushes.stages.render import render

    take = tmp_path / "take"
    take.mkdir()
    _ff(
        *("-f", "lavfi", "-i", "testsrc2=size=320x180:rate=40", "-f", "lavfi", "-i", "sine=f=440:sample_rate=48000"),
        *("-t", "4", "-vf", "setpts='(floor(N/2)*0.075+mod(N,2)*0.05)/TB'", "-fps_mode", "vfr"),
        *("-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", take / "phone.mp4"),
    )
    prof = load("talking-head", hardware="cpu", overrides=["render.width=320", "render.height=180"])
    prof.values.update(
        {
            "matte.enabled": False,
            "skin.enabled": False,
            "bokeh.enabled": False,
            "graphics.enabled": True,  # the windows path registers a graphics overlay below
        }
    )
    ctx = Ctx(take=take, outdir=tmp_path / "run", profile=prof)
    ctx.stage = "ingest"
    ingest(ctx)
    ing = json.loads(ctx.w("ingest.json").read_text())
    assert ing["vfr"] is True
    fps = ing["fps"]
    pieces = [{"src0": 0.31, "src1": 1.07, "sids": [0]}, {"src0": 1.5, "src1": 2.42, "sids": [1]}]
    pieces += [{"src0": 2.8, "src1": 3.6, "sids": [2]}]
    runtime = timeline(pieces, fps)
    edl = {"engine": "words", "fps": fps, "out_fps": fps, "source": ing["main"], "pieces": pieces, "runtime": runtime}
    edl |= {"source_duration": 4.0, "cut_sentences": [], "kept_sentences": [0, 1, 2], "chapters": [], "reject": []}
    edl["warnings"] = []
    write_artifact(ctx.w("edl.json"), "edl", edl)
    plan = {"layout": "single", "fit": "pad", "pre": [], "width": 320, "height": 180, "pip": None, "plugins_skipped": []}
    write_artifact(ctx.w("picture.json"), "picture", plan)
    _ff("-f", "lavfi", "-i", f"sine=f=220:sample_rate=48000:d={runtime}", "-c:a", "pcm_f32le", ctx.w("mix.wav"))
    if path == "windows":
        still = tmp_path / "g.png"
        _ff("-f", "lavfi", "-i", "color=c=red:s=64x64", "-frames:v", "1", still)
        ctx.stage = "graphics"
        overlays.register(ctx, "g", "graphic", 0.3, 1.2, (0.1, 0.1, 0.2, 0.2), still, 0)
    ctx.stage = "render"
    render(ctx)
    master = json.loads(ctx.o("master.json").read_text())
    want = sum(p["f1"] - p["f0"] for p in edl["pieces"])
    assert want == round(runtime * fps)
    assert master["path"] == path and master["frames"] == want
    assert count_frames(ctx.o("master.mp4")) == want


@ffmpeg_only
def test_untagged_hd_yuv_bumper_keeps_its_colour(tmp_path):
    """An untagged HD YUV intro is BT.709 by convention: conformed into a BT.709 master its red stays (63, 102, 240),
    not re-read as BT.601 (ffmpeg's default for untagged YUV)."""
    from rushes.hardware import mezzanine_encoder
    from rushes.media import output_colour
    from rushes.render.compose import Source, WindowSources, conform_bumper

    intro = tmp_path / "intro.mkv"  # red made with the BT.709 matrix, stored untagged
    untag = "setparams=colorspace=unknown:color_primaries=unknown:color_trc=unknown"
    _ff(
        *("-f", "lavfi", "-i", "color=c=red:s=1280x720:r=30:d=0.2", "-vf", f"scale=out_color_matrix=bt709:out_range=tv,{untag}"),
        *("-pix_fmt", "yuv420p", "-c:v", "ffv1", intro),
    )
    assert video_stream(probe(intro)).get("color_space") in (None, "unknown")
    assert all(abs(a - b) <= 2 for a, b in zip(_yuv_at(intro, 1280, 720, 640, 360), (63, 102, 240)))
    colour = output_colour(None, 720)
    src = WindowSources(30.0, "30", 1280, 720, "yuv420p", [(0, Source(str(intro), 0, 6))], colour=colour)
    part = tmp_path / "part.mkv"
    conform_bumper(intro, src, mezzanine_encoder("ffv1", "yuv420p"), part)
    y, u, v = _yuv_at(part, 1280, 720, 640, 360)
    assert abs(y - 63) <= 2 and abs(u - 102) <= 2 and abs(v - 240) <= 2, (y, u, v)


@ffmpeg_only
def test_bumper_dissolve_keeps_both_part_counts_and_softens_the_join(tmp_path):
    from rushes.hardware import mezzanine_encoder
    from rushes.media import Colour
    from rushes.render.compose import soften_part_join

    a, b = tmp_path / "a.mkv", tmp_path / "b.mkv"
    _ff("-f", "lavfi", "-i", "color=red:s=320x180:r=30:d=0.4", "-c:v", "ffv1", a)
    _ff("-f", "lavfi", "-i", "color=blue:s=320x180:r=30:d=0.4", "-c:v", "ffv1", b)
    da, db = tmp_path / "soft-a.mkv", tmp_path / "soft-b.mkv"
    mix = soften_part_join(a, 12, b, 12, 5, 30.0, mezzanine_encoder("ffv1", "yuv420p"), Colour(), da, db)
    assert mix == 5 and count_frames(da) == count_frames(db) == 12

    def frames(path):
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", path, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
            check=True,
            capture_output=True,
        ).stdout
        return np.frombuffer(raw, np.uint8).reshape(-1, 180, 320, 3)

    before, after = frames(da)[-1], frames(db)[0]
    assert np.abs(before.astype(float) - after).mean() < 40


@pytest.mark.parametrize(("plugin", "key"), [("bgblur", "bokeh.enabled"), ("skin", "skin.enabled"), ("glow", None)])
def test_old_picture_plugins_point_to_their_stages(ctx_factory, plugin, key):
    """picture.plugins once reserved bgblur and skin for v0.2; they are the bokeh and skin stages now, so a profile
    that still lists them fails with the key to use instead of being silently skipped."""
    from rushes.pipeline import StageFailed
    from rushes.stages.picture import picture

    ctx = ctx_factory(**{"picture.plugins": [plugin]})
    ctx.work.mkdir(parents=True, exist_ok=True)
    ing = {"main": "x.mp4", "cam": None, "audio_file": None, "duration": 1.0, "width": 64, "height": 36, "fps": 30.0}
    ing |= {"codec": "h264", "rotation": 0, "audio_streams": 0, "offsets": {}, "warnings": []}
    write_artifact(ctx.w("ingest.json"), "ingest", ing)
    with pytest.raises(StageFailed) as e:
        picture(ctx)
    assert plugin in e.value.message and e.value.fix and (key is None or key in e.value.fix)
