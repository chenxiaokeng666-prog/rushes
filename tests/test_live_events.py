"""D1 additions for the GUI: live ``frame`` events (work/live/<stage>.jpg) and ``device`` events."""

import io
import json
import subprocess

import numpy as np
import pytest
from PIL import Image

from rushes.contract import RushesError
from rushes.events import FRAME_EVERY_S, LIVE_WIDTH, Events, check_sequence, validate

from .conftest import has_ffmpeg


@pytest.fixture
def run(tmp_path, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("rushes.events._clock", lambda: clock[0])
    sink = io.StringIO()
    ev = Events(sinks=[sink])
    out = tmp_path / "run"
    ev.start_run(out, ["matte", "render"], take="take", profile="p")
    return ev, sink, out, clock


def _events(sink):
    return [json.loads(x) for x in sink.getvalue().splitlines()]


def test_frame_writes_atomic_throttled_jpeg(run):
    ev, sink, out, clock = run
    ev.frame(np.zeros((360, 640, 3), np.uint8))  # outside a stage: nothing
    assert not (out / "work" / "live").exists()
    ev.stage_start("matte", "picture")
    ev.frame(np.full((360, 640, 3), 200, np.uint8), t_out=1.5, piece=0)
    jpg = out / "work" / "live" / "matte.jpg"
    im = Image.open(jpg)
    assert im.format == "JPEG" and im.width == LIVE_WIDTH and im.height == 270
    assert sorted(p.name for p in jpg.parent.iterdir()) == ["matte", "matte.jpg"]  # no temp file left
    clock[0] += FRAME_EVERY_S / 2
    ev.frame(np.zeros((360, 640, 3), np.uint8))  # throttled: the file is unchanged
    assert np.asarray(Image.open(jpg)).mean() > 150
    clock[0] += FRAME_EVERY_S
    ev.frame(np.zeros((360, 640, 3), np.uint8), kind="overlay")
    assert np.asarray(Image.open(jpg)).mean() < 10
    ev.done("miss")
    ev.end_run(True, None)
    frames = [e for e in _events(sink) if e["type"] == "frame"]
    assert [(f["path"], f["kind"], f.get("t_out"), f.get("piece")) for f in frames] == [
        ("work/live/matte.jpg", "frame", 1.5, 0),
        ("work/live/matte.jpg", "overlay", None, None),
    ]


def test_frames_are_kept_for_the_scrub_and_a_new_run_starts_over(run, monkeypatch):
    import rushes.events as E

    ev, sink, out, clock = run
    monkeypatch.setattr(E, "KEEP_MAX", 3)
    ev.stage_start("matte", "picture")
    for k in range(5):
        ev.frame(np.full((36, 64, 3), 40 * k, np.uint8), t_out=float(k))
        clock[0] += FRAME_EVERY_S
    ev.done("miss")
    ev.end_run(True, None)
    hist = out / "work" / "live" / "matte"
    assert sorted(p.name for p in hist.iterdir()) == ["0.jpg", "1.jpg", "2.jpg"]  # at most KEEP_MAX per stage
    frames = [e for e in _events(sink) if e["type"] == "frame"]
    assert [f.get("kept") for f in frames] == [0, 1, 2, None, None]
    for f in frames:
        validate(f)  # `kept` is in rushes.event/1
    assert np.asarray(Image.open(hist / "1.jpg")).mean() == pytest.approx(40, abs=4)
    ev.start_run(out, ["matte"], take="take", profile="p")  # a new run: the stage's old copies go at its first frame
    ev.stage_start("matte", "picture")
    clock[0] += FRAME_EVERY_S
    ev.frame(np.zeros((36, 64, 3), np.uint8))
    assert sorted(p.name for p in hist.iterdir()) == ["0.jpg"]


def test_frame_failure_never_fails_the_run(run, tmp_path):
    ev, sink, out, _ = run
    ev.stage_start("matte", "picture")
    ev.frame(tmp_path / "missing.mp4")  # logged, skipped
    ev.done("miss")
    assert not [e for e in _events(sink) if e["type"] == "frame"]


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_frame_from_video_with_matte(run, tmp_path):
    ev, sink, out, _ = run
    vid, alpha = tmp_path / "v.mp4", tmp_path / "a.mkv"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=white:s=320x180:d=1:r=10", "-pix_fmt", "yuv420p", str(vid)],
        check=True,
    )
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=320x180:d=1:r=10", "-vf",
                    "drawbox=x=0:y=0:w=160:h=180:c=white:t=fill", "-pix_fmt", "gray", "-c:v", "ffv1", str(alpha)], check=True)  # fmt: skip
    ev.stage_start("matte", "picture")
    ev.frame(vid, t=0.5, alpha=alpha, alpha_t=0.5, kind="matte")
    ev.wait_live()  # frames read back from a video are made off the caller's thread
    a = np.asarray(Image.open(out / "work" / "live" / "matte.jpg")).astype(int)
    assert a.shape[1] == LIVE_WIDTH
    left, right = a[:, : LIVE_WIDTH // 2 - 20].mean(), a[:, LIVE_WIDTH // 2 + 20 :].mean()
    assert left > 230 and right < 200  # the subject (alpha 1) as is, the rest dimmed


def test_device_once_per_engine_and_backend(run):
    ev, sink, _, _ = run
    ev.device("cpu")  # outside a stage
    ev.stage_start("matte", "picture")
    for _ in range(3):
        ev.device("gpu:vulkan", engine="matte/birefnet")
    ev.device("cpu", engine="matte/birefnet")  # a fallback is reported
    ev.done("miss")
    ev.stage_start("render", "picture")
    ev.device("gpu:vulkan", engine="matte/birefnet")  # another stage: reported again
    ev.done("miss")
    ev.end_run(True, None)
    evs = _events(sink)
    assert [(e["stage"], e["backend"]) for e in evs if e["type"] == "device"] == [
        ("matte", "gpu:vulkan"),
        ("matte", "cpu"),
        ("render", "gpu:vulkan"),
    ]
    assert check_sequence(evs) == []


def test_schema_refuses_bad_frame_and_device():
    from rushes.contract import RushesError

    base = {"schema": "rushes.event/1", "seq": 1, "t": 0, "run": "r", "stage": "matte"}
    validate({**base, "type": "frame", "path": "work/live/matte.jpg", "kind": "matte", "t_out": 1.0})
    validate({**base, "type": "device", "backend": "remote:RTX box", "engine": "matte/birefnet"})
    for bad in ({"type": "frame", "path": "x.jpg", "kind": "video"}, {"type": "frame", "kind": "frame"}, {"type": "device"}):
        with pytest.raises(RushesError):
            validate({**base, **bad})


def test_device_label():
    from rushes.engines.ports import device_label

    class Fake:
        pass

    class Client:
        def health(self):
            return {"machine": "RTX 5080 desktop"}

        health_or_known = health

    remote = Fake()
    remote.client = Client()
    assert device_label(Fake(), "cpu") == "cpu" and device_label(Fake(), "") == "cpu"
    assert device_label(Fake(), "vulkan") == "gpu:vulkan"
    assert device_label(remote, "remote:cuda") == "remote:RTX 5080 desktop"
    assert device_label(Fake(), "remote:cuda") == "remote:remote worker"


def test_engine_run_reports_device(ctx_factory):
    """BoundEngine.note_engine (every engine run) reports the device of the running stage."""
    from rushes.engines.ports import BoundEngine

    ctx = ctx_factory()
    sink = io.StringIO()
    ctx.events = Events(sinks=[sink], work_file=False)
    ctx.events.start_run(ctx.outdir, ["matte"], take="t", profile="t")
    ctx.events.stage_start("matte", "picture")
    ctx.stage = "matte"

    class M:
        family, id, version, licence, isolation, terms = "matte", "matte/fake", "1", "MIT", "inproc", None

    b = BoundEngine.__new__(BoundEngine)
    b.engine, b.manifest = object(), M()
    b.note_engine(ctx, "cpu")
    dev = [json.loads(x) for x in sink.getvalue().splitlines() if '"device"' in x]
    assert dev and dev[0]["backend"] == "cpu" and dev[0]["engine"] == "matte/fake"


def test_notice_event_validates_and_sits_inside_its_stage(run):
    ev, sink, out, _ = run
    ev.notice("warning", "no face model", fix="rushes models fetch --core")  # outside a stage: nothing
    ev.stage_start("matte", "picture")
    ev.notice("warning", "analyze: no face model (yunet)", fix="rushes models fetch --core", models=["yunet"])
    ev.done("miss")
    ev.stage_start("render", "derived")
    ev.done("miss")
    ev.end_run(True, None)
    evs = _events(sink)
    (n,) = [e for e in evs if e["type"] == "notice"]
    assert n == {**n, "stage": "matte", "kind": "warning", "fix": "rushes models fetch --core", "models": ["yunet"]}
    assert check_sequence(evs) == []
    with pytest.raises(RushesError):
        validate({**n, "kind": "shout"})
    with pytest.raises(RushesError):
        validate({k: v for k, v in n.items() if k != "message"})


def test_kept_frames_never_follow_a_stage_folder_link(run, tmp_path):
    """work/live/<stage> as a link (to a photo folder, say): the link is replaced by the run's own folder; nothing
    behind it is deleted or written."""
    ev, sink, out, clock = run
    photos = tmp_path / "photos"
    photos.mkdir()
    (photos / "holiday.jpg").write_bytes(b"precious")
    live = out / "work" / "live"
    live.mkdir(parents=True)
    import os

    os.symlink(photos, live / "matte")
    ev.stage_start("matte", "picture")
    ev.frame(np.full((36, 64, 3), 90, np.uint8))
    assert sorted(p.name for p in photos.iterdir()) == ["holiday.jpg"] and (photos / "holiday.jpg").read_bytes() == b"precious"
    assert (live / "matte").is_dir() and not (live / "matte").is_symlink()
    assert sorted(p.name for p in (live / "matte").iterdir()) == ["0.jpg"]  # no temp file left
    ev.done("miss")


def test_kept_frame_replaces_a_link_without_following_it(run, tmp_path):
    ev, sink, out, clock = run
    target = tmp_path / "t.jpg"
    target.write_bytes(b"keep me")
    hist = out / "work" / "live" / "matte"
    hist.mkdir(parents=True)
    import os

    ev.stage_start("matte", "picture")
    ev.frame(np.full((36, 64, 3), 90, np.uint8))
    clock[0] += FRAME_EVERY_S
    os.symlink(target, hist / "1.jpg")
    ev.frame(np.full((36, 64, 3), 90, np.uint8))
    assert target.read_bytes() == b"keep me" and not (hist / "1.jpg").is_symlink()
    ev.done("miss")


def test_live_frames_never_go_through_a_linked_live_or_work_folder(run, tmp_path):
    """work/live (or work) as a link: nothing is written or deleted behind it; a linked work/live is replaced by the
    run's own folder, a linked work/ turns live frames off (logged), and the run goes on."""
    import os

    ev, sink, out, clock = run
    photos = tmp_path / "photos"
    (photos / "matte").mkdir(parents=True)
    (photos / "matte" / "0.jpg").write_bytes(b"precious")
    (photos / "matte.jpg").write_bytes(b"precious too")
    (out / "work").mkdir(parents=True, exist_ok=True)
    os.symlink(photos, out / "work" / "live")
    ev.stage_start("matte", "picture")
    ev.frame(np.full((36, 64, 3), 90, np.uint8))
    assert (photos / "matte" / "0.jpg").read_bytes() == b"precious" and (photos / "matte.jpg").read_bytes() == b"precious too"
    assert sorted(str(p.relative_to(photos)) for p in photos.rglob("*")) == ["matte", "matte.jpg", "matte/0.jpg"]
    live = out / "work" / "live"
    assert live.is_dir() and not live.is_symlink() and (live / "matte.jpg").is_file() and (live / "matte" / "0.jpg").is_file()
    ev.done("miss")

    other = tmp_path / "run2"
    other.mkdir()
    os.symlink(photos, other / "work")
    ev.start_run(other, ["matte"], take="take", profile="p")
    ev.stage_start("matte", "picture")
    clock[0] += FRAME_EVERY_S
    ev.frame(np.full((36, 64, 3), 90, np.uint8))
    assert (photos / "matte" / "0.jpg").read_bytes() == b"precious" and not (photos / "live").exists()
    ev.done("miss")


def test_no_live_frames_where_folders_cannot_be_walked_safely(run, monkeypatch):
    import rushes.events as E

    ev, sink, out, clock = run
    monkeypatch.setattr(E, "LIVE_SAFE", False)
    ev.stage_start("matte", "picture")
    ev.frame(np.full((36, 64, 3), 90, np.uint8))
    ev.done("miss")
    assert not (out / "work" / "live").exists() and not [e for e in _events(sink) if e["type"] == "frame"]


def test_frame_from_a_video_never_blocks_the_caller(run, tmp_path, monkeypatch):
    """A stage's data path (e.g. a remote worker's stream) calls frame(); a slow read-back must not hold it."""
    import threading
    import time

    from rushes import events as E

    ev, _, out, _ = run
    gate = threading.Event()

    def slow(*a, **k):  # noqa: ANN002, ANN003, ANN202
        gate.wait(5)
        return Image.new("RGB", (LIVE_WIDTH, 90))

    monkeypatch.setattr(E, "_live_image", slow)
    ev.stage_start("matte", "picture")
    t0 = time.monotonic()
    ev.frame(tmp_path / "v.mp4", t=0.5)
    assert time.monotonic() - t0 < 0.5
    gate.set()
    ev.wait_live()
    assert (out / "work" / "live" / "matte.jpg").exists()
