"""Moves in the render: base layer only, overlays untouched, nothing changes with moves off."""

import subprocess

import numpy as np
import pytest

from rushes.artifacts import write_artifact
from rushes.render import fastpath
from rushes.render.camera import Seg
from rushes.render.windows import Window
from rushes.timeline import frame_pieces

from .conftest import has_ffmpeg

ffmpeg_only = pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
PLAN = {"width": 320, "height": 180, "pre": ["eq=contrast=1.02"], "fit": "crop", "layout": "single"}


def _ff(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True, capture_output=True)


def test_fast_graph_identical_without_moves():
    pieces = frame_pieces([(0.0, 2.0), (3.0, 5.0)], 30.0)
    plain = fastpath.video_graph(pieces, 30.0, PLAN, None, None, False)
    assert fastpath.video_graph(pieces, 30.0, PLAN, None, None, False, moves=[]) == plain
    far = [Seg(500, 600, 1.0, 1.1)]  # past the end: touches no run
    assert fastpath.video_graph(pieces, 30.0, PLAN, None, None, False, moves=far) == plain
    assert "perspective" not in plain and "zoompan" not in plain


def test_fast_graph_moves_only_the_main_picture():
    pieces = frame_pieces([(0.0, 2.0), (3.0, 5.0)], 30.0)
    plan = PLAN | {"pip": {"corner": "bottom-right", "size": 0.25, "margin": 0.03, "offset": 0.0}}
    segs = [Seg(60, 120, 1.1, 1.1, (0.5, 0.4), (0.5, 0.4), "hold")]  # a punch-in on the second piece
    g = fastpath.video_graph(pieces, 30.0, plan, None, None, True, moves=segs)
    parts = g.split(";")
    moved = [p for p in parts if "perspective=" in p]
    # one move on the joined main picture, after the picture plan (as in the window path), before the fit
    assert len(moved) == 1 and moved[0].startswith("[cut]null,eq=contrast=1.02,perspective=") and moved[0].endswith("[in]")
    assert not any("perspective" in p for p in parts if "camcut" in p or p.startswith(("[cs", "[1:v]")))
    # the move sits before the fit's scale and the camera overlay
    assert g.index("perspective=") < g.index("force_original_aspect_ratio") < g.index("overlay=")


@ffmpeg_only
def test_overlays_bit_identical_with_moves_on_and_off(tmp_path):
    """A textured base, an opaque overlay box, a strong push: the overlay's pixels are bit-identical with the move on
    and off, while the base outside the box changes (so the move ran and never touched the overlay)."""
    from rushes.hardware import mezzanine_encoder
    from rushes.render.compose import Source, WindowSources, compose_window

    base, clip = tmp_path / "base.mkv", tmp_path / "ov.mkv"
    _ff("-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=2", "-c:v", "ffv1", base)
    _ff("-f", "lavfi", "-i", "testsrc=s=64x36:r=30:d=2", "-pix_fmt", "yuv420p", "-c:v", "ffv1", clip)
    ov = {"id": "g", "kind": "graphic", "out0": 0.0, "out1": 2.0, "box": {"x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2}}
    ov["clip"] = str(clip)
    w = Window(0.0, 2.0, 0, 60, ("g",))
    enc = mezzanine_encoder("ffv1", "yuv420p")
    frames = {}
    for name, segs in (("off", []), ("on", [Seg(0, 60, 1.0, 1.3, (0.5, 0.5), (0.6, 0.6), "linear")])):
        src = WindowSources(30.0, "30", 320, 180, "yuv420p", [(0, Source(str(base), 0, 60))], {"g": ov}, moves=segs)
        dst = tmp_path / f"{name}.mkv"
        compose_window(w, src, None, enc, dst)
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(dst), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
            capture_output=True,
            check=True,
        ).stdout
        frames[name] = np.frombuffer(raw, np.uint8)
    n = 320 * 180 * 3 // 2
    on, off = frames["on"].reshape(-1, n), frames["off"].reshape(-1, n)
    assert on.shape == off.shape == (60, n)
    Y_on, Y_off = on[:, : 320 * 180].reshape(60, 180, 320), off[:, : 320 * 180].reshape(60, 180, 320)
    box = (slice(18, 18 + 36), slice(32, 32 + 64))  # x 0.1*320, y 0.1*180, 64 x 36
    assert np.array_equal(Y_on[:, box[0], box[1]], Y_off[:, box[0], box[1]])
    assert not np.array_equal(Y_on[-1, 100:, 150:], Y_off[-1, 100:, 150:])  # the base moved
    assert np.array_equal(Y_on[0], Y_off[0])  # frame 0 of the move is the whole picture


def test_render_keys_on_moves_only_when_moves_are_placed(tmp_path):
    from rushes.pipeline import Ctx
    from rushes.profiles import load
    from rushes.stages.render import _inputs, load_moves

    ctx = Ctx(take=tmp_path, outdir=tmp_path / "run", profile=load("talking-head"))
    assert ctx.w("moves.json") not in _inputs(ctx) and load_moves(ctx) == []
    doc = {"style": "off", "over_headroom": "cap", "max_upscale": 1.1, "max_per_min": 3, "headroom": 1.0, "fps": 30.0}
    doc |= {"frames": 90, "moves": [], "cuts": [], "warnings": []}
    write_artifact(ctx.w("moves.json"), "moves", doc)
    assert ctx.w("moves.json") not in _inputs(ctx)
    m = {"id": "move:0123456789", "kind": "punch-in", "out0": 1.0, "out1": 2.0, "f0": 30, "f1": 60, "scale0": 1.1}
    m |= {"scale1": 1.1, "centre": [[0.5, 0.45], [0.5, 0.45]], "ease": "hold", "reason": "test"}
    write_artifact(ctx.w("moves.json"), "moves", doc | {"style": "subtle", "moves": [m]})
    assert ctx.w("moves.json") in _inputs(ctx) and load_moves(ctx)[0].s0 == 1.1


def test_fast_graph_move_runs_on_output_frames():
    """The move after the concat counts output frames: a segment on frames 60-119 is active exactly there."""
    pieces = frame_pieces([(0.0, 2.0), (3.0, 5.0)], 30.0)
    g = fastpath.video_graph(pieces, 30.0, PLAN, None, None, False, moves=[Seg(60, 120, 1.1, 1.1, ease="hold")])
    assert "between(in-1,60,119)" in g


def test_shorts_ignore_the_moves():
    """Shorts rebuild from the base pieces (PF6): their graph never carries a move, whatever moves.json holds."""
    import inspect

    from rushes.stages import shorts

    src = inspect.getsource(shorts)
    assert "load_moves" not in src and "load_segments" not in src and "moves=" not in src


@ffmpeg_only
def test_a_dissolve_mixes_the_two_frames_around_the_cut_and_loses_no_frame():
    """Render's cut cover: the last frame before and the first after a join are mixed 2/3 + 1/3 and 1/3 + 2/3."""
    import subprocess

    from rushes.render.compose import apply_dissolves

    g = ["color=c=red:s=32x32:r=30:d=1[ra]", "color=c=blue:s=32x32:r=30:d=1[rb]",
         "[ra]setpts=PTS-STARTPTS,trim=end_frame=10[A]", "[rb]trim=end_frame=8[B]"]  # fmt: skip
    labels = apply_dissolves(g, ["[A]", "[B]"], [10, 8], 0, frozenset({10}), "t")
    g.append("".join(labels) + "concat=n=2:v=1:a=0,setpts=N/30/TB,format=rgb24[o]")
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-filter_complex", ";".join(g), "-map", "[o]", "-fps_mode", "passthrough",
                        "-f", "rawvideo", "-"], capture_output=True, check=True)  # fmt: skip
    px = 32 * 32 * 3
    assert len(r.stdout) == 18 * px  # 10 + 8 frames, none added or lost
    first = [tuple(r.stdout[f * px : f * px + 3]) for f in range(18)]
    assert first[8] == (254, 0, 0) or first[8][0] > 240  # the frame before the last is untouched
    assert 150 < first[9][0] < 180 and 70 < first[9][2] < 100  # 2/3 old + 1/3 new
    assert 70 < first[10][0] < 100 and 150 < first[10][2] < 180  # 1/3 old + 2/3 new
    assert first[11][2] > 240
    # a join that is not a cut cover is left alone
    h = ["[x]", "[y]"]
    assert apply_dissolves([], h, [10, 8], 0, frozenset({7}), "t") == h


@ffmpeg_only
def test_a_screen_crossfade_uses_the_recorded_frames_on_each_side():
    """The layout-transition fallback is a real multi-frame crossfade, still with no duration change."""
    import subprocess

    from rushes.render.compose import apply_dissolves

    g = [
        "color=c=red:s=32x32:r=30:d=1[ra]",
        "color=c=blue:s=32x32:r=30:d=1[rb]",
        "[ra]setpts=PTS-STARTPTS,trim=end_frame=10[A]",
        "[rb]trim=end_frame=8[B]",
    ]
    labels = apply_dissolves(g, ["[A]", "[B]"], [10, 8], 0, {10: 3}, "t")
    g.append("".join(labels) + "concat=n=2:v=1:a=0,setpts=N/30/TB,format=rgb24[o]")
    r = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-filter_complex",
            ";".join(g),
            "-map",
            "[o]",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    px = 32 * 32 * 3
    first = [tuple(r.stdout[f * px : f * px + 3]) for f in range(18)]
    assert len(r.stdout) == 18 * px
    assert first[6][0] > 240 and first[13][2] > 240
    assert first[7][0] > first[9][0] > first[10][0] > first[12][0]
    assert first[7][2] < first[9][2] < first[10][2] < first[12][2]


@ffmpeg_only
def test_the_window_path_dissolves_the_join_of_two_runs_and_keeps_the_frame_count(tmp_path):
    from rushes.hardware import mezzanine_encoder
    from rushes.render.compose import Source, WindowSources, compose_window

    red, blue = tmp_path / "red.mkv", tmp_path / "blue.mkv"
    _ff("-f", "lavfi", "-i", "color=c=red:s=64x36:r=30:d=2", "-c:v", "ffv1", red)
    _ff("-f", "lavfi", "-i", "color=c=blue:s=64x36:r=30:d=2", "-c:v", "ffv1", blue)
    runs = [(0, Source(str(red), 0, 30)), (30, Source(str(blue), 0, 30))]
    src = WindowSources(30.0, "30", 64, 36, "rgb24", runs, dissolves=frozenset({30}))
    dst = tmp_path / "w.mkv"
    compose_window(Window(0.0, 2.0, 0, 60, ()), src, None, mezzanine_encoder("ffv1", "rgb24"), dst)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(dst), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout  # fmt: skip
    px = 64 * 36 * 3
    assert len(raw) == 60 * px
    at = lambda f: np.frombuffer(raw[f * px : f * px + 3], np.uint8).astype(int)  # noqa: E731
    assert at(28)[0] > 200 and at(31)[2] > 200  # untouched either side
    assert 100 < at(29)[0] < 200 and 40 < at(29)[2] < 140  # mixed, mostly red
    assert 40 < at(30)[0] < 140 and 100 < at(30)[2] < 200  # mixed, mostly blue


@ffmpeg_only
def test_a_dissolve_on_a_window_boundary_is_drawn_across_both_windows(tmp_path):
    """Overlay edges and the eight-run split can put a covered cut between two windows: each side still carries its
    blended frame, and the windows together equal one window over the same frames."""
    from rushes.hardware import mezzanine_encoder
    from rushes.render.compose import Source, WindowSources, compose_window

    red, blue = tmp_path / "red.mkv", tmp_path / "blue.mkv"
    _ff("-f", "lavfi", "-i", "color=c=red:s=64x36:r=30:d=2", "-c:v", "ffv1", red)
    _ff("-f", "lavfi", "-i", "color=c=blue:s=64x36:r=30:d=2", "-c:v", "ffv1", blue)
    runs = [(0, Source(str(red), 0, 30)), (30, Source(str(blue), 0, 30))]
    src = WindowSources(30.0, "30", 64, 36, "rgb24", runs, dissolves=frozenset({30}))
    enc = mezzanine_encoder("ffv1", "rgb24")
    px = 64 * 36 * 3

    def frames(a, b, name):
        dst = tmp_path / name
        compose_window(Window(a / 30, b / 30, a, b, ()), src, None, enc, dst)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(dst), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True, check=True).stdout  # fmt: skip
        assert len(raw) == (b - a) * px
        return raw

    whole = frames(0, 60, "whole.mkv")
    parts = frames(0, 30, "a.mkv") + frames(30, 60, "b.mkv")
    assert parts == whole
    # a cut a few frames inside one run, and one run too short to hold a third frame
    assert frames(0, 12, "c.mkv") + frames(12, 31, "d.mkv") + frames(31, 60, "e.mkv") == whole
    assert frames(0, 29, "f.mkv") + frames(29, 30, "g.mkv") + frames(30, 31, "h.mkv") + frames(31, 60, "i.mkv") == whole
