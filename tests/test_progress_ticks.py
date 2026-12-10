"""D2-progress: progress and live frames from inside a long piece (``Events.piece`` + ``rushes.events.tick``)."""

import io
import json
from pathlib import Path

import numpy as np
import pytest

import rushes.events as E
from rushes.events import Events, check_sequence, tick, validate

from .conftest import has_ffmpeg


@pytest.fixture
def clocked(tmp_path, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("rushes.events._clock", lambda: clock[0])
    sink = io.StringIO()
    ev = Events(sinks=[sink])
    out = tmp_path / "run"
    ev.start_run(out, ["matte"], take="take", profile="p")
    ev.stage_start("matte", "picture")
    return ev, sink, out, clock


def _events(sink):
    return [json.loads(x) for x in sink.getvalue().splitlines()]


def test_tick_outside_a_piece_is_a_no_op():
    tick(5)  # no piece open: nothing happens, nothing raises
    tick(5, image=lambda: 1 / 0)  # the image is never asked for


def test_slow_piece_reports_throttled_progress_and_frames(clocked):
    ev, sink, out, clock = clocked
    asked = []

    def image(i):
        def make():
            asked.append(i)
            return np.full((90, 160, 3), i % 255, np.uint8)

        return make

    # piece 1 of 3: 200 frames after 100 done before, 400 in all; one frame every 0.1 s (a slow engine)
    with ev.piece(piece=1, pieces=3, before=100, frames=200, total=400, t_out0=10.0, fps=25.0):
        for i in range(200):
            clock[0] += 0.1
            tick(i + 1, image=image(i + 1))
    ev.progress(piece=1, pieces=3, frames=300, fraction=300 / 400)
    evs = _events(sink)
    for e in evs:
        validate(e)
    inner = [e for e in evs if e["type"] == "progress" and e.get("piece") is None]
    secs = 200 * 0.1
    assert secs / E.PIECE_EVERY_S - 2 <= len(inner) <= secs / E.PIECE_EVERY_S + 1  # throttled, not per frame
    fr = [e["fraction"] for e in inner]
    assert fr == sorted(fr) and 100 / 400 < fr[0] and fr[-1] <= 300 / 400
    assert all(100 < e["frames"] <= 300 for e in inner) and all(e["fps"] and e["eta_s"] is not None for e in inner)
    frames = [e for e in evs if e["type"] == "frame"]
    assert secs / E.FRAME_EVERY_S - 2 <= len(frames) <= secs / E.FRAME_EVERY_S + 1
    assert len(asked) == len(frames)  # the image is made only for a frame that is written
    assert all(f["piece"] == 1 and 10.0 < f["t_out"] <= 10.0 + 200 / 25.0 for f in frames)
    assert (out / "work" / "live" / "matte.jpg").is_file()


def test_tick_counts_are_clamped_to_the_piece(clocked):
    """A range engine decodes some overlap around the piece: counts past the piece never pass its end."""
    ev, sink, _, clock = clocked
    with ev.piece(piece=0, pieces=2, before=0, frames=10, total=20):
        clock[0] += 5
        tick(14)
    inner = [e for e in _events(sink) if e["type"] == "progress"]
    assert inner[-1]["frames"] == 10 and inner[-1]["fraction"] == 0.5


def test_matte_alpha_array_is_laid_over_the_live_frame(clocked):
    ev, sink, out, clock = clocked
    a = np.zeros((90, 160), np.float32)
    a[:, :80] = 1.0
    with ev.piece(piece=0, pieces=1, before=0, frames=10, total=10, kind="matte"):
        clock[0] += 5
        tick(1, image=lambda: np.full((90, 160, 3), 220, np.uint8), alpha=lambda: a)
    f = [e for e in _events(sink) if e["type"] == "frame"]
    assert f and f[0]["kind"] == "matte"
    from PIL import Image

    im = np.asarray(Image.open(out / "work" / "live" / "matte.jpg").convert("RGB")).astype(int)
    assert im[:, : im.shape[1] // 4].mean() > im[:, -im.shape[1] // 4 :].mean() + 40  # the background is dimmed


def test_relay_sends_frame_counts(monkeypatch):
    """On a worker there is no run: the counts go to the client as {"frames": n} lines, throttled."""
    clock = [0.0]
    monkeypatch.setattr("rushes.events._clock", lambda: clock[0])
    sent = []
    with E.relay(sent.append):
        for i in range(100):
            clock[0] += 0.1
            tick(i + 1, image=lambda: 1 / 0)  # never decoded on a worker
    assert sent and all(set(s) == {"frames"} for s in sent)
    n = [s["frames"] for s in sent]
    assert n == sorted(n) and len(n) <= 10 / E.PIECE_EVERY_S + 1


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_render_ffmpeg_reports_progress_inside_a_piece(tmp_path):
    """render's ffmpeg calls (rushes.render.ff) report frames while they run when a piece is open."""
    from rushes.render import ff

    sink = io.StringIO()
    ev = Events(sinks=[sink], throttle_s=0.0, work_file=False)
    ev.start_run(tmp_path / "run", ["render"], take="t", profile="p")
    ev.stage_start("render", "render")
    out = tmp_path / "o.mkv"
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-re", "-f", "lavfi", "-i", "testsrc=size=160x90:rate=25:duration=2.4"]
    with ev.piece(piece=0, pieces=1, before=0, frames=60, total=60):
        r = ff.ffmpeg([*cmd, "-c:v", "ffv1", "-y", str(out)])
    assert r.returncode == 0, r.stderr
    inner = [e for e in _events(sink) if e["type"] == "progress"]
    assert inner and all(0 < e["frames"] <= 60 for e in inner)
    assert "-progress" not in r.args  # the result names the command as given
    r2 = ff.ffmpeg([*cmd[:4], *cmd[5:], "-frames:v", "5", "-c:v", "ffv1", "-y", str(out)])  # no piece: unchanged
    assert r2.returncode == 0 and "-progress" not in r2.args


def test_events_of_a_ticked_piece_form_a_valid_run(clocked):
    ev, sink, _, clock = clocked
    with ev.piece(piece=0, pieces=1, before=0, frames=50, total=50):
        for i in range(50):
            clock[0] += 0.2
            tick(i + 1)
    ev.progress(piece=0, pieces=1, frames=50, fraction=1.0)
    ev.done("miss")
    ev.end_run(True, None)
    assert check_sequence(_events(sink)) == []


def test_tick_timing_index_sets_t_out(clocked):
    """A two-pass piece (bokeh) reports frame-equivalents for progress and the real frame index for the live frame."""
    ev, sink, _, clock = clocked
    with ev.piece(piece=0, pieces=1, before=0, frames=100, total=100, t_out0=5.0, fps=25.0):
        clock[0] += 5
        tick(80, image=np.zeros((90, 160, 3), np.uint8), at=50)
    evs = _events(sink)
    assert [e["frames"] for e in evs if e["type"] == "progress"] == [80]
    assert [e["t_out"] for e in evs if e["type"] == "frame"] == [7.0]


def test_render_ffmpeg_progress_file_lives_in_the_run(tmp_path, monkeypatch):
    """The -progress file goes under the run's work/scratch, never the system temp folder."""
    from rushes.render import ff

    seen = []
    real = ff.subprocess.Popen

    def spy(args, **k):
        seen.append(args[args.index("-progress") + 1])
        return real(args, **k)

    monkeypatch.setattr(ff.subprocess, "Popen", spy)
    ev = Events(sinks=[io.StringIO()], work_file=False)
    out = tmp_path / "run"
    ev.start_run(out, ["render"], take="t", profile="p")
    ev.stage_start("render", "render")
    with ev.piece(piece=0, pieces=1, before=0, frames=5, total=5):
        ff.ffmpeg(
            ["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i", "testsrc=size=64x36:rate=5:duration=1", "-f", "null", "-"]
        )
    assert seen and Path(seen[0]).is_relative_to(out / "work" / "scratch")
    assert not any((out / "work" / "scratch").iterdir())  # removed after the command


def test_live_frame_of_a_4k_array_is_cheap():
    """A 4K float frame is strided down before conversion: tens of ms, not hundreds."""
    import time

    img = np.random.default_rng(0).random((2160, 3840, 3), dtype=np.float32)
    a = np.random.default_rng(1).random((2160, 3840), dtype=np.float32)
    E._live_image(img, 0.0, a, 0.0)  # warm up PIL
    t0 = time.perf_counter()
    im = E._live_image(img, 0.0, a, 0.0)
    assert im.width == E.LIVE_WIDTH and time.perf_counter() - t0 < 0.08
