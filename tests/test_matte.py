"""matte: soft subject alpha per camera piece, behind the matte port (DESIGN 10.6, ADR 0009)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rushes.artifacts import read_artifact, write_artifact
from rushes.engines.matte import MATTE, MatteReq, fake_engine, read_alpha, write_alpha
from rushes.engines.ports import EngineError
from rushes.engines.testing import engine_contract
from rushes.media import count_frames, probe, video_stream
from rushes.pipeline import LAYERS, STAGE_NAMES, load_stages, run_stage
from rushes.range_cache import piece_range
from rushes.timeline import from_dicts

from .conftest import has_ffmpeg

ffmpeg_only = pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
FPS = 30.0
BOX = [0.4, 0.2, 0.2, 0.3]


@pytest.fixture(autouse=True)
def user_cache(tmp_path, monkeypatch):
    from rushes.models import models_dir

    monkeypatch.setenv("RUSHES_MODELS", str(models_dir()))  # fetched models stay visible to the slow tests
    monkeypatch.setenv("RUSHES_CACHE", str(tmp_path / "usercache"))


def _ff(*args) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True, capture_output=True)


def _ramp_clip(path: Path, seconds: float = 2.0, rate: str = "30") -> Path:
    """Luma rises 3 video levels per frame (lossless), so a frame's brightness tells its source index."""
    graph = f"nullsrc=s=160x90:r={rate},geq=lum='min(16+N*3\\,250)':cb=128:cr=128"
    _ff(
        "-f",
        "lavfi",
        "-i",
        graph,
        "-t",
        seconds,
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-qp",
        0,
        "-pix_fmt",
        "yuv420p",
        path,
    )
    return path


def _face_rows(duration: float, present) -> list[dict]:  # noqa: ANN001
    rows = []
    for i in range(int(duration * 5)):
        t = i / 5
        on = present(t)
        rows.append(
            {
                "t": round(t, 4),
                "box": BOX if on else None,
                "score": 0.9 if on else None,
                "yaw": 0.0 if on else None,
                "pitch": 0.0 if on else None,
                "frontal": bool(on),
                "n": 1 if on else 0,
            }
        )
    return rows


def _ctx(ctx_factory, main: Path, duration: float, spans, present=lambda t: True, fps: float = FPS, **values):  # noqa: ANN001
    from rushes.stages.cut import timeline

    vals = {
        "matte.enabled": True,
        "matte.engine": "matte/fake",
        "matte.stride": 1,
        "matte.params.temporal": 0.0,
        "bokeh.enabled": True,
        "stages.skip": [],
    }
    ctx = ctx_factory(**{**vals, **values})
    ing = {"main": str(main), "cam": None, "audio_file": None, "duration": duration, "width": 160, "height": 90}
    ing |= {"fps": fps, "codec": "h264", "rotation": 0, "audio_streams": 0, "offsets": {}, "warnings": []}
    write_artifact(ctx.w("ingest.json"), "ingest", ing)
    pieces = [{"src0": a, "src1": b, "sids": [i]} for i, (a, b) in enumerate(spans)]
    runtime = timeline(pieces, fps)
    edl = {"engine": "words", "fps": fps, "out_fps": fps, "source": str(main), "pieces": pieces, "runtime": runtime}
    edl |= {"source_duration": duration, "cut_sentences": [], "kept_sentences": list(range(len(spans))), "chapters": []}
    edl |= {"reject": [], "warnings": []}
    write_artifact(ctx.w("edl.json"), "edl", edl)
    faces = _face_rows(duration, present)
    have = [f for f in faces if f["box"]]
    rush = {"rush": main.name, "offset": 0.0, "samples": len(faces), "size": [160, 90], "face_engine": "face/fake"}
    rush |= {
        "face_reason": None,
        "faces": faces,
        "scenes": [],
        "activity": [{"t": float(s), "value": 0.01} for s in range(int(duration))],
    }
    rush["face_stats"] = {
        "samples": len(faces),
        "found": len(have) / len(faces),
        "present": len(have) / len(faces),
        "median_box": BOX if have else None,
        "jitter": 0.0 if have else None,
    }
    rush["frontal"] = {"share": len(have) / len(faces), "of_faces": 1.0 if have else 0.0, "yaw_max": 0.35, "pitch_max": 0.5}
    write_artifact(ctx.w("analysis.json"), "analysis", {"fps": 5.0, "width": 160, "rushes": {"main": rush}})
    return ctx, edl


@pytest.fixture
def fake_matte():
    engines = []

    def make(**kw):
        eng = fake_engine(**kw)
        MATTE.register(eng)
        engines.append(eng)
        return eng

    yield make
    for eng in engines:
        MATTE._engines.pop(eng.manifest.id, None)


def test_stage_is_registered_in_the_picture_layer():
    assert LAYERS["matte"] == "picture"
    assert STAGE_NAMES.index("audio") < STAGE_NAMES.index("moves") < STAGE_NAMES.index("matte") < STAGE_NAMES.index("render")
    st = load_stages()["matte"]
    assert st.engine == "matte" and "matte" in st.reads and st.outputs == ["work/matte.json"]


def test_scoped_matte_consumers_cannot_read_outside_the_plan(ctx_factory):
    from rushes.stages.matte import matte_asset

    ctx = ctx_factory()
    path = ctx.w("matte/0000-000010-000020.mkv")
    path.parent.mkdir(parents=True)
    path.touch()
    doc = {
        "role": "main",
        "scope_version": 1,
        "pieces": {
            "0000-000010-000020": {
                "piece": 0,
                "out": [10, 20],
                "frames": 10,
            }
        },
    }
    assert matte_asset(ctx, doc, "main", 0, 12, 18, 0, 30) == (path, 2, None)
    with pytest.raises(AssertionError, match="outside the planned ranges"):
        matte_asset(ctx, doc, "main", 0, 9, 18, 0, 30)


@ffmpeg_only
def test_remote_piece_pipeline_overlaps_post_and_respects_its_byte_budget(ctx_factory, tmp_path, monkeypatch):
    """Infer for N+1 starts during post N, while frames x resolution keeps no more pieces live than the budget."""
    import threading
    import time
    from types import SimpleNamespace

    from rushes.engines import Engines
    from rushes.engines.matte import MatteRes, write_alpha
    from rushes.stages import matte as stage_matte

    main = _ramp_clip(tmp_path / "take.mp4", seconds=2.0)
    ctx, _ = _ctx(ctx_factory, main, 2.0, [(0.0, 0.2), (0.3, 0.5), (0.6, 0.8)])
    piece_bytes = stage_matte._pipeline_bytes(6, 160, 90)
    monkeypatch.setattr(stage_matte, "matte_budget", lambda: 2 * piece_bytes)
    marks: list[tuple[str, int, float]] = []
    lock = threading.Lock()
    live = peak = 0

    class Client:
        def cancel_all(self):
            return None

    class Bound:
        backend = "remote:cuda"
        engine = SimpleNamespace(client=Client())
        manifest = SimpleNamespace(id="matte/pipeline-fake", overlap_s=0.0)

        def run(self, req, run_ctx):
            nonlocal live, peak
            weight = stage_matte._pipeline_bytes(req.f1 - req.f0, 160, 90)
            with lock:
                live += weight
                peak = max(peak, live)
                marks.append(("infer", req.f0, time.monotonic()))
            time.sleep(0.04)
            with lock:
                marks.append(("post-start", req.f0, time.monotonic()))
            time.sleep(0.12)
            out = run_ctx.w("scratch") / f"pipeline-{req.f0}.mkv"
            out.parent.mkdir(parents=True, exist_ok=True)
            write_alpha(out, [np.zeros((90, 160), np.float32)] * (req.f1 - req.f0), (160, 90), FPS)
            with lock:
                marks.append(("post-end", req.f0, time.monotonic()))
                live -= weight
            return MatteRes(out, req.f1 - req.f0)

    monkeypatch.setattr(Engines, "select", lambda self, family, **kw: Bound())
    stage_matte.matte(ctx)
    times = {(kind, f0): at for kind, f0, at in marks}
    starts = sorted(f0 for kind, f0, _ in marks if kind == "infer")
    assert times[("infer", starts[1])] < times[("post-end", starts[0])]
    assert peak <= 2 * piece_bytes
    assert list(read_artifact(ctx.w("matte.json"), "matte")["pieces"]) == ["0000", "0001", "0002"]


@ffmpeg_only
def test_remote_piece_failure_cancels_peers_and_restarts_every_piece_once_locally(ctx_factory, tmp_path, monkeypatch):
    import threading
    import time

    from rushes.engines import BoundEngine, EngineError, Engines, Manifest
    from rushes.engines.matte import MatteRes, read_alpha, write_alpha
    from rushes.stages import matte as stage_matte

    main = _ramp_clip(tmp_path / "take.mp4", seconds=2.0)
    ctx, _ = _ctx(ctx_factory, main, 2.0, [(0.0, 0.2), (0.3, 0.5), (0.6, 0.8)])
    fake_manifest = Manifest("matte/concurrent-fake", "matte", "1", "MIT", "inproc", ("cuda", "cpu"), {})
    started = threading.Barrier(3)
    cancelled = threading.Event()
    local_calls: list[int] = []
    constructed = 0

    class Client:
        def cancel_all(self):
            cancelled.set()

    class Remote:
        client = Client()
        manifest = fake_manifest

        def cancel_all(self):
            self.client.cancel_all()

        def run(self, req, ectx):
            started.wait(2)
            if req.f0 == 9:
                time.sleep(0.03)
                raise EngineError("unavailable", "worker failed")
            if req.f0 != 0:
                assert cancelled.wait(2)
                raise EngineError("failed", "cancelled peer")
            out = ectx.scratch / "remote.mkv"
            write_alpha(out, [np.full((90, 160), 0.2, np.float32)] * (req.f1 - req.f0), (160, 90), FPS)
            return MatteRes(out, req.f1 - req.f0)

    class Local:
        manifest = fake_manifest

        def run(self, req, ectx):
            nonlocal constructed
            if not local_calls:
                constructed += 1
            local_calls.append(req.f0)
            out = ectx.scratch / "local.mkv"
            write_alpha(out, [np.full((90, 160), 0.8, np.float32)] * (req.f1 - req.f0), (160, 90), FPS)
            return MatteRes(out, req.f1 - req.f0)

    remote = BoundEngine(Remote(), ("remote:cuda",))
    local = BoundEngine(Local(), ("cpu",))
    selections = []

    def select(_self, _family, **kwargs):
        selections.append(kwargs.get("remote"))
        return local if kwargs.get("remote") == "off" else remote

    monkeypatch.setattr(Engines, "select", select)
    stage_matte.matte(ctx)

    assert cancelled.is_set() and selections == [None, "off"]
    assert constructed == 1 and local_calls == [0, 9, 18]
    record = ctx.state["stages"]["matte"]
    assert [(e["engine"], e["backend"]) for e in record["engines"]] == [(fake_manifest.id, "cpu")]
    assert record["fallbacks"] == [
        {"from": f"{fake_manifest.id}:remote:cuda", "to": f"{fake_manifest.id}:cpu", "kind": "unavailable"}
    ]
    doc = read_artifact(ctx.w("matte.json"), "matte")
    assert {piece["backend"] for piece in doc["pieces"].values()} == {"cpu"}
    for key in doc["pieces"]:
        assert float(next(read_alpha(ctx.w(f"matte/{key}.mkv"))).mean()) > 0.7


@ffmpeg_only
def test_matte_with_fake_engine_writes_exact_frames(ctx_factory, tmp_path, fake_matte):
    fake_matte(pattern="luma")  # alpha = the frame's luma: frame k of the piece shows its source index
    main = _ramp_clip(tmp_path / "take.mp4")
    ctx, edl = _ctx(ctx_factory, main, 2.0, [(0.2, 0.8), (1.0, 1.9)])
    assert run_stage(ctx, load_stages()["matte"])
    doc = read_artifact(ctx.w("matte.json"), "matte")
    pieces = from_dicts(edl["pieces"], FPS)
    assert sorted(doc["pieces"]) == ["0000", "0001"]
    for k, p in enumerate(pieces):
        rec = doc["pieces"][f"{k:04d}"]
        f = ctx.w("matte") / f"{k:04d}.mkv"
        vs = video_stream(probe(f))
        assert (vs["codec_name"], vs["pix_fmt"]) == ("ffv1", "gray16le")
        assert (vs["width"], vs["height"]) == (160, 90)
        assert count_frames(f) == p.frames == rec["frames"]
        assert rec["engine"] == "matte/fake" and rec["backend"] == "cpu"
        assert rec["stability"] is not None and 0 <= rec["stability"] <= 1 and 0 <= rec["area"] <= 1
        s0, s1 = piece_range(p, FPS, FPS)
        first = next(read_alpha(f))  # the piece starts on its own source frame, not on the padded range
        assert round(float(first.mean()) * 219 / 3) == s0  # full-range RGB: 3 video levels = 3 * 255 / 219
        assert s1 - s0 == p.frames
    state = json.loads((ctx.outdir / "state.json").read_text())["stages"]["matte"]
    assert state["status"] == "done" and state["engines"][0]["engine"] == "matte/fake"
    assert state["range_cache"]["misses"] == 2


@ffmpeg_only
def test_matte_skips_pieces_without_face(ctx_factory, tmp_path, fake_matte):
    """Review focus 2: a piece where the camera shows nobody is skipped with a reason, never an empty subject."""
    fake_matte()
    main = _ramp_clip(tmp_path / "take.mp4")
    ctx, _ = _ctx(ctx_factory, main, 2.0, [(0.2, 0.8), (1.2, 1.9)], present=lambda t: t < 1.0)
    assert run_stage(ctx, load_stages()["matte"])
    doc = read_artifact(ctx.w("matte.json"), "matte")
    assert doc["pieces"]["0000"]["frames"] > 0 and "skipped" not in doc["pieces"]["0000"]
    skipped = doc["pieces"]["0001"]
    assert "no face" in skipped["skipped"] and skipped["stability"] is None and skipped["area"] is None
    assert not (ctx.w("matte") / "0001.mkv").exists()
    assert (ctx.w("matte") / "0000.mkv").exists()


@ffmpeg_only
def test_matte_disabled_writes_an_empty_record(ctx_factory, tmp_path, fake_matte):
    fake_matte()
    main = _ramp_clip(tmp_path / "take.mp4")
    ctx, _ = _ctx(ctx_factory, main, 2.0, [(0.2, 0.8)], **{"matte.enabled": False})
    assert run_stage(ctx, load_stages()["matte"])
    doc = read_artifact(ctx.w("matte.json"), "matte")
    assert doc["pieces"] == {} and doc["reason"] == "matte.enabled = false"


@ffmpeg_only
def test_matte_with_no_alpha_consumer_selects_no_engine(ctx_factory, tmp_path, fake_matte):
    fake_matte()
    main = _ramp_clip(tmp_path / "take.mp4")
    ctx, _ = _ctx(ctx_factory, main, 2.0, [(0.2, 0.8)], **{"bokeh.enabled": False})
    assert run_stage(ctx, load_stages()["matte"])
    doc = read_artifact(ctx.w("matte.json"), "matte")
    assert doc["pieces"] == {} and doc["reason"] == "no planned picture range consumes the matte"
    assert "engines" not in ctx.state["stages"].get("matte", {})


def test_birefnet_never_uses_rembg_default_model():
    from rushes.engines import EngineCtx, EngineError
    from rushes.engines.matte_birefnet import birefnet

    model = birefnet.manifest.params_schema["properties"]["model"]
    assert "bria-rmbg" not in model["enum"] and "u2net" not in model["enum"] and "" not in model["enum"]
    assert model["default"] == "auto" and {"hr-matting", "portrait", "general-lite"} <= set(model["enum"])
    req = MatteReq(rush=Path("x.mp4"), f0=0, f1=1, fps=FPS, seed_mask=None)
    for bad in ("", "bria-rmbg"):
        with pytest.raises(EngineError) as e:
            birefnet.fn(req, EngineCtx(backend="cpu", scratch=Path("."), params={"model": bad, "temporal": 0.6}, log=print))
        assert e.value.kind == "bad_input" and "model" in e.value.message


def _flicker_alpha(path: Path, n: int, flicker: bool) -> Path:
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:90, 0:160]
    disc = (((xx - 80) / 30.0) ** 2 + ((yy - 45) / 35.0) ** 2 <= 1).astype(np.float32)
    frames = []
    for i in range(n):
        a = disc.copy()
        if flicker and i % 2:
            a = np.where(rng.random(a.shape) < 0.05, 1 - a, a)  # 5 % of pixels flip every other frame
        frames.append(a)
    write_alpha(path, iter(frames), (160, 90), FPS)
    return path


@ffmpeg_only
def test_stability_gate_fails_on_flicker(tmp_path):
    from rushes.stages.matte import alpha_stats, matte_gates

    steady = alpha_stats(_flicker_alpha(tmp_path / "steady.mkv", 20, False), [True] * 20, [True] * 20)
    noisy = alpha_stats(_flicker_alpha(tmp_path / "noisy.mkv", 20, True), [True] * 20, [True] * 20)
    assert steady["stability"] == 0.0 and noisy["stability"] > 0.03
    assert steady["area"] == pytest.approx(np.pi * 30 * 35 / (160 * 90), abs=0.01)
    doc = {"pieces": {"0000": {"engine": "matte/fake", "backend": "cpu", "frames": 20, **steady}}}
    g, _ = matte_gates(doc, max_flicker=0.010, min_area=0.02)
    assert g == {"matte_stability": True, "matte_empty": True}
    doc["pieces"]["0001"] = {"engine": "matte/fake", "backend": "cpu", "frames": 20, **noisy}
    g, info = matte_gates(doc, max_flicker=0.010, min_area=0.02)
    assert g["matte_stability"] is False and info["matte"]["unstable"] == ["0001"]
    # moving-camera frames do not count towards stability; frames without a face do not count towards area
    moving = alpha_stats(tmp_path / "noisy.mkv", [False] * 20, [True] * 20)
    assert moving["stability"] is None
    faceless = alpha_stats(tmp_path / "steady.mkv", [True] * 20, [False] * 20)
    assert faceless["area"] is None
    empty = {"pieces": {"0000": {"engine": "matte/fake", "backend": "cpu", "frames": 20, "stability": 0.0, "area": 0.005}}}
    assert matte_gates(empty, max_flicker=0.010, min_area=0.02)[0]["matte_empty"] is False


def test_static_foreground_mask_keeps_an_attached_microphone_but_not_room_texture():
    from rushes.stages.matte import static_foreground_mask

    samples = []
    for i in range(8):
        alpha = np.zeros((90, 160), np.float32)
        alpha[18:86, 55:105] = 1.0  # seated presenter
        alpha[57:61, 100:145] = 0.18 if i % 2 else 0.72  # microphone arm touches the presenter and flickers
        alpha[50:54, 10:30] = 0.4  # stationary false positive, detached in the room
        samples.append(alpha)
    mask = static_foreground_mask(samples)
    assert mask[59, 135] > 0.5
    assert mask[52, 20] < 0.1


@ffmpeg_only
def test_static_foreground_region_is_clamped_without_alpha_flicker(tmp_path):
    from rushes.stages.matte import _stabilize_foreground, static_foreground_mask

    frames = []
    for i in range(10):
        alpha = np.zeros((90, 160), np.float32)
        alpha[18:86, 55:105] = 1.0
        alpha[57:61, 100:145] = 0.15 if i % 2 else 0.75
        frames.append(alpha)
    mask = static_foreground_mask(frames)
    src, dst = tmp_path / "raw.mkv", tmp_path / "stable.mkv"
    write_alpha(src, frames, (160, 90), FPS)
    stats = _stabilize_foreground(src, dst, mask, (160, 90), FPS, [True] * 10, [True] * 10)
    arm = [float(a[59, 135]) for a in read_alpha(dst)]
    assert stats["frames"] == 10 and stats["foreground_flicker"] == 0.0
    assert stats["foreground_coverage"] == 1.0 and stats["foreground_dropout"] == 0.0
    assert min(arm) > 0.5 and max(arm) - min(arm) < 1e-6

    empty = _stabilize_foreground(src, tmp_path / "empty.mkv", np.zeros_like(mask), (160, 90), FPS, [True] * 10, [True] * 10)
    assert empty["foreground_pixels"] == 0
    assert empty["foreground_coverage"] == 0.0 and empty["foreground_dropout"] == 1.0


def _sample_clip(tmp_path: Path) -> Path:
    return _ramp_clip(tmp_path / "sample.mp4", 0.2)


@pytest.mark.slow
@ffmpeg_only
def test_mediapipe_engine_contract(tmp_path):
    from rushes.engines.matte_mediapipe import mediapipe_matte, unavailable_reason

    why = unavailable_reason()
    if why:
        pytest.skip(why)
    engine_contract(mediapipe_matte, MatteReq(rush=_sample_clip(tmp_path), f0=0, f1=4, fps=FPS, seed_mask=None))


@pytest.mark.slow
@ffmpeg_only
def test_birefnet_engine_contract(tmp_path):
    from rushes.engines.matte_birefnet import birefnet, unavailable_reason

    why = unavailable_reason("general-lite")  # the default model "auto" is general-lite on CPU
    if why:
        pytest.skip(why)
    engine_contract(birefnet, MatteReq(rush=_sample_clip(tmp_path), f0=0, f1=2, fps=FPS, seed_mask=None))


def test_piece_ranges_follow_the_rush_role_and_sync_offset(ctx_factory, tmp_path):
    """Pieces carry the ingest role ("primary" in old EDLs reads as "main"); a camera rush's range is shifted by its
    sync offset, as render shifts it."""
    from rushes.timeline import Piece, load_pieces

    assert from_dicts([{"rush": "primary", "src0": 1.0, "src1": 2.0, "out0": 0.0, "out1": 1.0}], FPS)[0].rush == "main"
    p = Piece("main", 1.0, 2.0, 0.0, 1.0, 0, 30)
    assert piece_range(p, FPS, FPS) == (30, 60)
    assert piece_range(p, FPS, FPS, offset=0.5) == (45, 75)
    assert piece_range(p, FPS, FPS, offset=-2.0) == (0, 30)  # never before the rush starts
    ctx, _ = _ctx(ctx_factory, tmp_path / "missing.mp4", 2.0, [(0.2, 0.8)])
    ing = read_artifact(ctx.w("ingest.json"), "ingest") | {"cam": str(tmp_path / "cam.mp4"), "offsets": {"cam": 0.25}}
    write_artifact(ctx.w("ingest.json"), "ingest", ing)
    [(piece, rush, off)] = load_pieces(ctx, "cam")
    assert (piece.rush, rush.name, off) == ("main", "cam.mp4", 0.25)


def test_short_engine_name_resolves_to_the_family_id(ctx_factory, fake_matte):
    from rushes.engines import select

    fake_matte(id="matte/fakeshort")
    ctx = ctx_factory(**{"matte.engine": "fakeshort", "matte.params.temporal": 0.5})
    assert select("matte", ctx).manifest.id == "matte/fakeshort"


@ffmpeg_only
def test_matte_pipeline_streams_frames(tmp_path):
    """Memory does not grow with the range: frames stream from the decoder into the FFV1 pipe, at most a bounded window
    of them in flight (the pipeline's look-ahead), so both ranges are longer than the window."""
    import tracemalloc

    from rushes.engines import EngineCtx

    graph = "testsrc2=size=480x270:rate=30"
    clip = tmp_path / "long.mp4"
    _ff("-f", "lavfi", "-i", graph, "-t", 5, "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", clip)
    eng = fake_engine()
    peaks = []
    for n in (48, 144):
        scratch = tmp_path / f"s{n}"
        scratch.mkdir()
        tracemalloc.start()
        res = eng.fn(MatteReq(clip, 0, n, FPS), EngineCtx("cpu", scratch, {"temporal": 0.6}, lambda s: None))
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
        assert res.frames == n
    frame = 480 * 270 * 4  # one float32 alpha
    assert peaks[1] < peaks[0] + 4 * frame, peaks  # 96 more frames would add 96 alphas (and lumas) if kept


@ffmpeg_only
def test_4k_matte_frames_in_flight_stay_within_one_budget(tmp_path, monkeypatch):
    """At 4K every queue of the pipeline together holds at most `MATTE_FRAME_BUDGET` bytes of frames (one RGB frame is
    25 MB): with 8 threads and three parallel models (MediaPipe's setup), the traced peak stays far below the 1 GiB a
    MediaPipe matte plans with, model memory aside."""
    import tracemalloc

    from rushes.engines import EngineCtx
    from rushes.engines import matte as mt

    monkeypatch.setenv("RUSHES_MATTE_THREADS", "8")
    clip = tmp_path / "uhd.mp4"
    _ff("-f", "lavfi", "-i", "testsrc2=size=3840x2160:rate=30", "-t", 1.5, "-c:v", "libx264", "-preset", "ultrafast", clip)

    def run(x):
        h, w = x.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        return ((((xx - w / 2) / (0.2 * w)) ** 2 + ((yy - h / 2) / (0.4 * h)) ** 2) <= 1).astype(np.float32)

    model = mt.Model(run=run, parallel=3)
    tracemalloc.start()
    try:
        res = mt.run_matte(MatteReq(clip, 0, 45, FPS), EngineCtx("cpu", tmp_path, {"temporal": 0.6}, lambda s: None),
                           model, 640, in_size=lambda w, h: (640, 360))  # fmt: skip
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert res.frames == 45
    frame = 3840 * 2160 * 3
    assert mt.MATTE_FRAME_BUDGET // frame <= 16
    assert peak < 640 * 2**20, peak / 2**20  # the frame budget plus the post-processing's few full-size planes


_PEAK = """
import json, resource, sys
from pathlib import Path
from rushes.engines.ports import EngineCtx
from rushes.engines.matte import MatteReq
from rushes.engines.matte_birefnet import birefnet
clip, scratch, model = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
res = birefnet.fn(MatteReq(clip, 0, 3, 30.0), EngineCtx("cpu", scratch, {"model": model, "temporal": 0.6}, print))
print(json.dumps({"frames": res.frames, "peak_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2}))
"""


@pytest.mark.slow
@ffmpeg_only
def test_birefnet_peak_memory_within_manifest(tmp_path):
    """The manifest's mem_gb (what workers_for and doctor plan with) covers a real run of a 1024 px model."""
    import sys

    from rushes.engines.matte_birefnet import birefnet, unavailable_reason

    model = next((m for m in ("general-lite", "portrait") if not unavailable_reason(m)), None)
    if model is None:
        pytest.skip(unavailable_reason("portrait"))
    clip = tmp_path / "mem.mp4"
    _ff("-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30", "-t", 0.2, "-c:v", "libx264", "-preset", "ultrafast", clip)
    out = subprocess.run([sys.executable, "-c", _PEAK, clip, tmp_path, model], capture_output=True, text=True, check=True)
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got["frames"] == 3 and got["peak_gb"] <= birefnet.manifest.mem_gb, got


def test_mediapipe_confidence_floor_is_removed():
    from rushes.engines.matte_mediapipe import levels

    out = levels(np.array([0.0, 0.08, 0.12, 0.5, 0.88, 0.98, 1.0]))
    assert out[:3].max() == 0.0 and out[-3:].min() == 1.0 and out[3] == pytest.approx(0.5)


def test_birefnet_auto_model_follows_backend_and_gpu_memory(ctx_factory, monkeypatch):
    """ADR 0009 addendum: CPU or a GPU under 10 GB -> general-lite, >= 10 GB -> portrait, >= 24 GB -> hr-matting; an
    explicit model always wins; BoundEngine.params (cache keys, records) sees the resolved model."""
    from rushes import hardware
    from rushes.engines import BoundEngine
    from rushes.engines.matte_birefnet import auto_model, birefnet

    assert auto_model("cpu")[0] == "general-lite"
    assert [auto_model("cuda", v)[0] for v in (None, 6.0, 12.0, 30.0)] == [
        "general-lite",
        "general-lite",
        "portrait",
        "hr-matting",
    ]
    assert auto_model("metal", 32.0)[0] == "hr-matting"  # metal means coreml for models
    monkeypatch.setattr(hardware, "gpu_vram_gb", lambda b: 16.0)
    ctx = ctx_factory(**{"matte.params.model": "auto"})
    gpu = BoundEngine(birefnet, ("cuda", "cpu"))
    assert gpu.params(ctx)["model"] == "portrait"
    assert "16 GB >= 10 GB" in ctx.state["stages"]["matte"]["resolved"]["matte/birefnet"]["why"]
    assert BoundEngine(birefnet, ("cpu",)).params(ctx)["model"] == "general-lite"
    explicit = ctx_factory(**{"matte.params.model": "hr-matting"})
    assert BoundEngine(birefnet, ("cpu",)).params(explicit)["model"] == "hr-matting"


def test_doctor_plan_shows_resolved_matte_model(tmp_path):
    from rushes import hardware
    from rushes.engines import builtin_ports
    from rushes.profiles import Profile

    builtin_ports()
    prof = Profile(
        name="t",
        path=tmp_path / "t.toml",
        values={"hardware.accel": "cpu", "plugins.allow": [], "matte.engine": "matte/birefnet"},
    )
    caps = {"cpu_count": 8, "onnxruntime_providers": ["CPUExecutionProvider"], "gpus": {}}
    m = hardware.stage_plan(prof, caps).get("matte")
    if m is None or m["engine"] is None:
        pytest.skip("onnxruntime is not installed")
    assert m["params"] == {"model": "general-lite", "precision": "fp32"} and "auto on CPU" in m["why"]


def test_auto_model_is_resolved_once_per_backend_and_again_on_fallback(ctx_factory, monkeypatch):
    """The GPU memory probe answers 12 GB, then 4 GB (another job started): every piece keeps the first choice; a
    fallback from cuda to cpu re-resolves with the CPU rule. The device asked is the one ONNX Runtime uses."""
    from rushes import hardware
    from rushes.engines import BoundEngine, EngineError, FnEngine
    from rushes.engines.matte_birefnet import _resolve, birefnet

    vram = iter([12.0, 4.0, 4.0])
    probes: list[str] = []
    monkeypatch.setattr(hardware, "gpu_vram_gb", lambda b: probes.append(b) or next(vram))
    seen: list[tuple[str, str]] = []
    gpu_gone = []

    def run(req, ectx):  # noqa: ANN001, ANN202
        seen.append((ectx.backend, ectx.params["model"]))
        if ectx.backend == "cuda" and gpu_gone:
            raise EngineError("unavailable", "the GPU went away")
        return req

    eng = FnEngine(birefnet.manifest, run)
    eng.resolver(_resolve)
    ctx = ctx_factory(**{"matte.params.model": "auto"})
    bound = BoundEngine(eng, ("cuda", "cpu"))
    for piece in range(2):
        bound.attempt(piece, ctx)
    assert seen == [("cuda", "portrait"), ("cuda", "portrait")] and probes == ["cuda"]
    rec = ctx.state["stages"]["matte"]["resolved"]["matte/birefnet"]
    assert rec["backend"] == "cuda" and rec["params"]["model"] == "portrait" and "device 0" in rec["why"]
    gpu_gone.append(True)
    seen.clear()
    _, used, _ = bound.attempt(2, ctx)
    assert used == "cpu" and seen == [("cuda", "portrait"), ("cpu", "general-lite")]
    assert ctx.state["stages"]["matte"]["resolved"]["matte/birefnet"]["backend"] == "cpu"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,1")
    assert hardware.ort_device("cuda") == "3" and hardware.ort_device("cpu") == "0"


def test_key_time_resolution_writes_no_record(ctx_factory, monkeypatch):
    """resolved_changes (stage keys) and check_params (select) resolve "auto" without recording it; the
    record appears when the engine runs, with the same choice."""
    from rushes import hardware
    from rushes.engines import BoundEngine, FnEngine, builtin_ports
    from rushes.engines.matte_birefnet import _effective_precision, _resolve, birefnet
    from rushes.engines.ports import PORTS
    from rushes.engines.select import check_params

    builtin_ports()
    monkeypatch.setattr(hardware, "gpu_vram_gb", lambda b: 16.0)
    eng = FnEngine(birefnet.manifest, lambda req, ectx: req)
    eng.resolver(_resolve)
    ctx = ctx_factory(**{"matte.params.model": "auto"})
    ctx.stage = "matte"
    bound = BoundEngine(eng, ("cuda", "cpu"))
    assert bound.resolved_changes(ctx) == {"model": "portrait", "precision": _effective_precision("auto", "cuda")}
    check_params(PORTS["matte"], bound, ctx)
    assert "resolved" not in ctx.state.get("stages", {}).get("matte", {})
    bound.attempt(0, ctx)
    assert ctx.state["stages"]["matte"]["resolved"]["matte/birefnet"]["params"]["model"] == "portrait"


def test_static_flags_use_activity_without_a_face_track():
    """No face engine: faces are ignored (every frame counts as having one) but a pan still is not static."""
    from rushes.stages.matte import _frame_flags

    rush = {"offset": 0.0, "face_engine": None, "faces": [], "scenes": []}
    rush["activity"] = [{"t": 0.0, "value": 0.01}, {"t": 1.0, "value": 0.30}, {"t": 2.0, "value": 0.01}]
    static, face = _frame_flags(rush, 0, 90, FPS, 0.0)
    assert face == [True] * 90
    assert all(static[:30]) and not any(static[30:60]) and all(static[60:])
    # a camera rush 0.5 s ahead of the Take (offset +0.5): the activity of rush second 1 covers rush frames 30..59
    shifted = dict(rush, offset=0.5, activity=[{"t": s - 0.5, "value": a["value"]} for s, a in enumerate(rush["activity"])])
    static, _ = _frame_flags(shifted, 0, 90, FPS, 0.5)
    assert all(static[:30]) and not any(static[30:60]) and all(static[60:])


def test_auto_stride_uses_analyze_motion_and_face_speed_thresholds():
    from rushes.stages.matte import resolve_stride

    base = {"activity": [{"t": 0.0, "value": 0.02}], "faces": [{"t": 0.0, "box": BOX}, {"t": 1.0, "box": BOX}]}
    assert resolve_stride("auto", base, 0.0, 2.0) == 2
    assert resolve_stride("auto", base | {"activity": [{"t": 0.0, "value": 0.005}]}, 0.0, 2.0) == 3
    assert resolve_stride("auto", base | {"activity": [{"t": 0.0, "value": 0.2}]}, 0.0, 2.0) == 1
    moving = dict(base, faces=[{"t": 0.0, "box": BOX}, {"t": 1.0, "box": [0.6, 0.2, 0.2, 0.3]}])
    assert resolve_stride("auto", moving, 0.0, 2.0) == 1
    assert resolve_stride("auto", None, 0.0, 2.0) == 2
    assert resolve_stride(3, base, 0.0, 2.0) == 3


def _ramp(path: Path, seconds: float, rate: int, vfr: bool = False) -> Path:
    """Like _ramp_clip at ``rate`` (2 levels a frame); ``vfr`` drops every fourth frame and keeps the timestamps (gaps:
    a VFR file)."""
    graph = f"nullsrc=s=160x90:r={rate},geq=lum='min(16+N*2\\,250)':cb=128:cr=128"
    if vfr:
        graph += ",select='not(eq(mod(n\\,4)\\,3))'"
    args = ["-f", "lavfi", "-i", graph, "-t", seconds, "-c:v", "libx264", "-preset", "ultrafast", "-qp", 0]
    _ff(*args, *(["-fps_mode", "vfr"] if vfr else []), "-pix_fmt", "yuv420p", path)
    return path


def _render_means(rush: Path, start: int, frames: int, fps: float, tail_clone: int = 2) -> list[float]:
    """Mean luma per frame of exactly what render's run_chain cuts for ``frames`` from index ``start`` (no seek)."""
    from rushes.engines.matte import luma
    from rushes.render.compose import run_chain

    graph = run_chain("0:v", start, frames, fps, "o", tail_clone=tail_clone)
    cmd = ["ffmpeg", "-v", "error", "-i", str(rush), "-filter_complex", graph, "-map", "[o]", "-fps_mode", "passthrough"]
    raw = subprocess.run([*cmd, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    n = len(raw) // (160 * 90 * 3)
    return [float(luma(np.frombuffer(raw, np.uint8)[i * 43200 : (i + 1) * 43200].reshape(90, 160, 3)).mean()) for i in range(n)]


@ffmpeg_only
@pytest.mark.parametrize(("fps", "rate"), [(30.0, "30"), (30000 / 1001, "30000/1001")])
@pytest.mark.parametrize("delay_ms", [300, -300])
def test_end_of_rush_decoders_hold_for_picture_delay(tmp_path, fps, rate, delay_ms):
    from rushes.engines.matte import decode_range
    from rushes.picture.yuv import layout, planar_fmt
    from rushes.stages.bokeh import _planes
    from rushes.stages.skin import _vf
    from rushes.timeline import video_tail_clone_frames

    rush = _ramp_clip(tmp_path / "take.mp4", seconds=2.0, rate=rate)
    ing = {"video_delays": {"main": {"video_delay_ms": delay_ms, "source": "override"}}}
    tail_clone = video_tail_clone_frames(ing, "main", fps)
    frames = round(0.1 * fps)  # shorter than the positive shift: its first requested frame is already past EOF
    start = round((1.9 + delay_ms / 1000.0) * fps)

    assert len(_render_means(rush, start, frames, fps, tail_clone)) == frames
    assert len(list(decode_range(rush, start, start + frames, fps, tail_clone=tail_clone))) == frames
    assert f"tpad=stop_mode=clone:stop={tail_clone}" in _vf(fps, start, start + frames, "null", tail_clone=tail_clone)[1]
    vs = video_stream(probe(rush))
    lay = layout(planar_fmt(str(vs["pix_fmt"])))
    size = (int(vs["width"]), int(vs["height"]))
    assert len(list(_planes(rush, start, start + frames, fps, lay, size, tail_clone=tail_clone))) == frames


@ffmpeg_only
@pytest.mark.parametrize(("fps", "rate"), [(30.0, "30"), (30000 / 1001, "30000/1001")])
@pytest.mark.parametrize("delay_ms", [300, -300])
def test_matte_last_piece_at_rush_end_survives_picture_delay(ctx_factory, tmp_path, fake_matte, fps, rate, delay_ms):
    rush = _ramp_clip(tmp_path / "take.mp4", seconds=2.0, rate=rate)
    ctx, edl = _ctx(ctx_factory, rush, 2.0, [(1.9, 2.0)], fps=fps)
    ing = read_artifact(ctx.w("ingest.json"), "ingest")
    ing["video_delays"] = {"main": {"video_delay_ms": delay_ms, "source": "override"}}
    write_artifact(ctx.w("ingest.json"), "ingest", ing)
    fake_matte(pattern="luma")

    assert run_stage(ctx, load_stages()["matte"])
    rec = read_artifact(ctx.w("matte.json"), "matte")["pieces"]["0000"]
    want = from_dicts(edl["pieces"], fps)[0].frames
    assert "skipped" not in rec
    assert rec["frames"] == want == count_frames(ctx.w("matte/0000.mkv"))


def _set_rates(ctx, rush_fps: float, out_fps: float, spans) -> list:  # noqa: ANN001
    """Re-time the EDL of a _ctx run folder: the rush at ``rush_fps``, pieces cut at ``out_fps``."""
    from rushes.stages.cut import timeline

    ing = read_artifact(ctx.w("ingest.json"), "ingest") | {"fps": rush_fps}
    write_artifact(ctx.w("ingest.json"), "ingest", ing)
    edl = read_artifact(ctx.w("edl.json"), "edl")
    edl |= {"fps": out_fps, "out_fps": out_fps, "runtime": timeline(edl["pieces"], out_fps)}
    write_artifact(ctx.w("edl.json"), "edl", edl)
    return from_dicts(edl["pieces"], out_fps)


@ffmpeg_only
@pytest.mark.parametrize("rate,vfr", [(25, False), (30, True)], ids=["25fps-rush-at-30", "vfr-rush-at-30"])
def test_alpha_is_at_the_output_rate_on_render_frames(ctx_factory, tmp_path, fake_matte, rate, vfr):
    """Ruling: matte at the output rate. A 25 fps rush cut at 30 fps and a VFR rush: alpha frame i of a piece is the
    picture render shows on output frame piece.f0 + i (the luma engine makes alpha = that frame's brightness)."""
    fake_matte(pattern="luma")
    main = _ramp(tmp_path / "take.mp4", 3.4, rate, vfr)
    spans = [(0.1, 0.7), (1.13, 1.9), (2.3, 3.1)]  # the last one decodes after an input seek
    ctx, _ = _ctx(ctx_factory, main, 3.4, spans)
    pieces = _set_rates(ctx, float(rate), 30.0, spans)
    assert run_stage(ctx, load_stages()["matte"])
    doc = read_artifact(ctx.w("matte.json"), "matte")
    for k, p in enumerate(pieces):
        rec = doc["pieces"][f"{k:04d}"]
        f = ctx.w("matte") / f"{k:04d}.mkv"
        assert rec["fps"] == 30.0 and rec["frames"] == p.frames == count_frames(f)
        assert video_stream(probe(f))["r_frame_rate"] == "30/1"
        s0 = round(p.src0 * 30)
        assert rec["src"] == [s0, s0 + p.frames]
        got = [float(a.mean()) for a in read_alpha(f)]
        want = _render_means(main, s0, p.frames, 30.0)
        assert len(want) == p.frames
        assert np.allclose(got, want, atol=0.5 / 255), (k, got[:5], want[:5])


@ffmpeg_only
def test_last_piece_ending_on_the_final_frame_clones_the_tail(ctx_factory, tmp_path, fake_matte):
    """A piece that ends on (or up to 2 frames past) the rush's last frame is matted, its tail cloned like render's
    tpad; one that needs more is skipped with a coverage reason, not failed."""
    fake_matte(pattern="luma")
    main = _ramp_clip(tmp_path / "take.mp4")  # 60 frames
    ctx, edl = _ctx(ctx_factory, main, 2.0, [(1.0, 2.0), (1.0, 2.05), (1.5, 2.5)])
    assert run_stage(ctx, load_stages()["matte"])
    doc = read_artifact(ctx.w("matte.json"), "matte")
    pieces = from_dicts(edl["pieces"], FPS)
    for k in (0, 1):
        p, rec = pieces[k], doc["pieces"][f"{k:04d}"]
        assert "skipped" not in rec and rec["frames"] == p.frames == count_frames(ctx.w("matte") / f"{k:04d}.mkv")
        got = [float(a.mean()) for a in read_alpha(ctx.w("matte") / f"{k:04d}.mkv")]
        assert np.allclose(got, _render_means(main, 30, p.frames, FPS), atol=0.5 / 255)
    assert pieces[1].frames > 30 and doc["pieces"]["0001"]["src"][1] > 60  # past the end: cloned frames
    assert "outside the main rush" in doc["pieces"]["0002"]["skipped"]
    assert not (ctx.w("matte") / "0002.mkv").exists()


@ffmpeg_only
def test_camera_that_starts_late_skips_the_pieces_before_it(ctx_factory, tmp_path, fake_matte):
    """A cam rush that starts 1 s into the Take: only its usable overlay piece is planned and matted."""
    fake_matte(pattern="luma")
    main = _ramp_clip(tmp_path / "take.mp4", 3.0)
    cam = _ramp_clip(tmp_path / "cam.mp4", 2.0)
    ctx, edl = _ctx(
        ctx_factory,
        main,
        3.0,
        [(0.2, 0.8), (1.2, 1.8)],
        **{"camoverlay.enabled": True, "camoverlay.style": "cutout", "camoverlay.corner": "left"},
    )
    ing = read_artifact(ctx.w("ingest.json"), "ingest") | {"cam": str(cam), "offsets": {"cam": -1.0}}
    write_artifact(ctx.w("ingest.json"), "ingest", ing)
    assert run_stage(ctx, load_stages()["matte"])
    doc = read_artifact(ctx.w("matte.json"), "matte")
    assert doc["role"] == "cam" and doc["rush"] == "cam.mp4"
    assert "0000" not in doc["pieces"]
    rec = doc["pieces"]["0001"]
    p = from_dicts(edl["pieces"], FPS)[1]
    assert "skipped" not in rec and rec["src"] == [6, 6 + p.frames]
    got = [float(a.mean()) for a in read_alpha(ctx.w("matte") / "0001.mkv")]
    assert np.allclose(got, _render_means(cam, 6, p.frames, FPS), atol=0.5 / 255)


@pytest.mark.slow
@ffmpeg_only
def test_mediapipe_selfie_variant(tmp_path):
    """The single-class selfie segmenter runs too (mediapipe_model = "selfie"): exact frames, deterministic."""
    from rushes.engines import EngineCtx
    from rushes.engines.matte_mediapipe import mediapipe_matte, unavailable_reason

    why = unavailable_reason("selfie")
    if why:
        pytest.skip(why)
    clip = _sample_clip(tmp_path)
    outs = []
    for k in ("a", "b"):
        scratch = tmp_path / k
        scratch.mkdir()
        params = {"mediapipe_model": "selfie", "temporal": 0.6}
        res = mediapipe_matte.fn(MatteReq(clip, 0, 4, FPS), EngineCtx("cpu", scratch, params, lambda s: None))
        assert res.frames == 4 == count_frames(res.alpha)
        outs.append([a.tobytes() for a in read_alpha(res.alpha, raw=True)])
    assert outs[0] == outs[1]


def test_release_models_clears_the_birefnet_session():
    from rushes.engines.matte import release_models
    from rushes.engines.matte_birefnet import INPUT_SIZE, _session

    assert INPUT_SIZE == {"hr-matting": 2048, "portrait": 1024, "general-lite": 1024}
    _session.cache_clear()
    with pytest.MonkeyPatch.context() as mp:
        from rushes import hardware

        mp.setattr(hardware, "ort_session", lambda *a, **k: object())
        _session("m.onnx", "cpu")
        assert _session.cache_info().currsize == 1
        release_models()
        assert _session.cache_info().currsize == 0


@pytest.mark.parametrize(("backend", "low"), [("cpu", True), ("cuda", False), ("rocm", False), ("directml", False)])
def test_birefnet_low_memory_session_only_on_cpu(backend, low):
    # low-memory options save RAM on CPU but cost about 2.3x per inference on CUDA (540 vs 230 ms); a remote worker
    # runs the same engine with its local GPU backend, so it gets the GPU rule too
    from rushes.engines.matte_birefnet import _session

    seen = {}
    _session.cache_clear()
    with pytest.MonkeyPatch.context() as mp:
        from rushes import hardware

        mp.setattr(hardware, "ort_session", lambda model, providers, **k: seen.update(providers=providers, **k))
        _session("m.onnx", backend)
    _session.cache_clear()
    assert seen["providers"] == [backend]
    assert seen["low_memory"] is low


# ------------------------------------------------------------------------------------------------- refine (M1)
def test_resolve_refine_auto_is_off_over_a_fine_engine():
    from rushes.stages.matte import resolve_refine

    assert resolve_refine("auto", "matte/birefnet") == "off"
    assert resolve_refine("auto", "matte/fake") == "off"
    assert resolve_refine("auto", "matte/mediapipe") == "colour"
    assert resolve_refine("off", "matte/mediapipe") == "off"
    assert resolve_refine("colour", "matte/birefnet") == "colour"  # asked for by name: kept
    assert resolve_refine(None, "matte/mediapipe") == "off"  # unset reads as the default, off


def test_refine_is_off_by_default():
    """Experimental: the shipped profile leaves every engine's alpha as it is (docs/stages/matte.md says why)."""
    from rushes import profiles

    assert profiles.load("base").get("matte.refine") == "off"


def test_matte_stage_key_holds_the_resolved_refine(ctx_factory, fake_matte):
    """Over a fine engine "auto" resolves to "off", and an "off" refine leaves the stage key exactly as it was without
    the key; asking for a method by name changes the key."""
    from rushes.pipeline import cache_key

    fake_matte()
    st = load_stages()["matte"]
    base = {"matte.enabled": True, "matte.engine": "matte/fake", "bokeh.enabled": True}
    k_auto = cache_key(ctx_factory(**base, **{"matte.refine": "auto"}), st)
    k_off = cache_key(ctx_factory(**base, **{"matte.refine": "off"}), st)
    bare = ctx_factory(**base)
    bare.profile.values.pop("matte.refine", None)
    assert k_auto == k_off == cache_key(bare, st)
    assert cache_key(ctx_factory(**base, **{"matte.refine": "colour"}), st) != k_off


def _two_colour_clip(path: Path, seconds: float = 1.0) -> Path:
    """A beige wall with a blue block in the middle (the subject)."""
    graph = f"color=c=0xE0D8C8:s=160x90:r={int(FPS)},drawbox=x=60:y=20:w=40:h=70:color=0x3C466E:t=fill"
    _ff(
        "-f",
        "lavfi",
        "-i",
        graph,
        "-t",
        seconds,
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-qp",
        0,
        "-pix_fmt",
        "yuv444p",
        path,
    )
    return path


@pytest.fixture
def soft_matte():
    """A coarse engine stand-in: the block's true mask blurred wide (as an upsampled low-resolution matte looks)."""
    from scipy import ndimage as ndi

    from rushes.engines.matte import run_matte
    from rushes.engines.ports import FnEngine, Manifest

    def run(req, ectx):
        def infer(rgb):
            h, w = rgb.shape[:2]
            m = np.zeros((h, w), np.float32)
            m[20:90, 60:100] = 1.0
            return np.clip(ndi.gaussian_filter(m, 4.0), 0, 1)

        return run_matte(req, ectx, infer, work_width=160)

    m = Manifest(
        id="matte/softfake", family="matte", version="1", licence="MIT", isolation="inproc", backends=("cpu",),
        params_schema={"type": "object", "additionalProperties": False, "properties": {"temporal": {"type": "number"}}},
        unit="range", overlap_s=0.0, mem_gb=0.1,
    )  # fmt: skip
    eng = FnEngine(m, run)
    MATTE.register(eng)
    yield eng
    MATTE._engines.pop(m.id, None)


def _error(path: Path) -> float:
    truth = np.zeros((90, 160), np.float32)
    truth[20:90, 60:100] = 1.0
    return float(np.mean([np.abs(a - truth).mean() for a in read_alpha(path)]))


def _band(path: Path) -> int:
    return sum(int(((a > 0.02) & (a < 0.98)).sum()) for a in read_alpha(path))


@ffmpeg_only
def test_matte_refines_pieces_when_asked_and_caches_them(ctx_factory, tmp_path, soft_matte):
    """matte.refine = "colour" re-estimates the band against the frame: a narrower band, recorded per piece and in
    the stage record; the engine's own range is served from the cache when only the refine changes, and a refined
    piece is served from the range cache on a forced re-run."""
    main = _two_colour_clip(tmp_path / "take.mp4")
    st = load_stages()["matte"]
    ctx, _ = _ctx(ctx_factory, main, 1.0, [(0.0, 0.9)], **{"matte.engine": "matte/softfake", "matte.refine": "off"})
    assert run_stage(ctx, st)
    off = ctx.w("matte") / "0000.mkv"
    band_off = _band(off)
    _error_off = _error(off)
    doc = read_artifact(ctx.w("matte.json"), "matte")
    assert "refine" not in doc["pieces"]["0000"]  # an off refine leaves the record as it was

    ctx2, _ = _ctx(ctx_factory, main, 1.0, [(0.0, 0.9)], **{"matte.engine": "matte/softfake", "matte.refine": "colour"})
    ctx2.outdir = ctx.outdir
    assert run_stage(ctx2, st)
    doc = read_artifact(ctx2.w("matte.json"), "matte")
    assert doc["pieces"]["0000"]["refine"] == "colour"
    assert doc["pieces"]["0000"]["refine_area_loss"] <= 0.01 and doc["pieces"]["0000"]["refine_blockiness"] <= 1.5
    refined = ctx2.w("matte") / "0000.mkv"
    assert _band(refined) < band_off and _error(refined) < _error_off  # closer to the block's true edge
    state = json.loads((ctx2.outdir / "state.json").read_text())["stages"]["matte"]
    assert state["range_cache"]["hits"] == 1  # the engine range: unchanged by the refine
    assert state["refine_cache"] == {"hits": 0, "misses": 1}
    assert run_stage(ctx2, st, force=True)
    state = json.loads((ctx2.outdir / "state.json").read_text())["stages"]["matte"]
    assert state["refine_cache"] == {"hits": 1, "misses": 0}


def test_refine_harm_gates():
    """A refined piece that lost subject area or gained block structure fails qa, whatever bokeh's band gate says; no
    refine gates when nothing was refined."""
    from rushes.stages.matte import matte_gates

    base = {"engine": "matte/mediapipe", "backend": "cpu", "fps": 30.0, "frames": 10, "stability": 0.001, "area": 0.3}
    plain = {"pieces": {"0000": dict(base)}}
    gates, _ = matte_gates(plain, 0.01, 0.02)
    assert "matte_refine_area" not in gates and "matte_refine_blocks" not in gates
    good = {"pieces": {"0000": base | {"refine": "colour", "refine_area_loss": 0.001, "refine_blockiness": 1.05}}}
    gates, _ = matte_gates(good, 0.01, 0.02)
    assert gates["matte_refine_area"] and gates["matte_refine_blocks"]
    cut = {"pieces": {"0000": base | {"refine": "colour", "refine_area_loss": 0.08, "refine_blockiness": 1.05}}}
    gates, info = matte_gates(cut, 0.01, 0.02)
    assert not gates["matte_refine_area"] and info["matte"]["refine_area_lost"] == ["0000"]
    tiles = {"pieces": {"0000": base | {"refine": "colour", "refine_area_loss": 0.0, "refine_blockiness": 3.2}}}
    gates, info = matte_gates(tiles, 0.01, 0.02)
    assert not gates["matte_refine_blocks"] and info["matte"]["refine_blocky"] == ["0000"]


# ------------------------------------------------------------------------------------------------- W43: fast path
def _old_run_matte(req, infer, work_width, strength, q16=False):
    """`run_matte` as it was before 0.3.0rc2 (whole frames, one at a time), as the reference for the fast path."""
    from rushes.engines.face import display_size
    from rushes.engines.matte import FEATHER_PX_AT_1080P, GUIDED_EPS, GUIDED_R_DIV, decode_range, low_size, luma, resize
    from rushes.picture.alpha import feather, guided_upsample, temporal_filter

    W, H = display_size(req.rush)
    lo = low_size((W, H), work_width)
    r = max(2, round(lo[0] / GUIDED_R_DIV))
    px = FEATHER_PX_AT_1080P * W / 1920.0
    ups, ys = [], []
    for rgb in decode_range(req.rush, req.f0, req.f1, req.fps):
        y = luma(rgb)
        a = np.clip(resize(infer(rgb), lo), 0.0, 1.0)
        if q16:  # the 16-bit grid the fast path puts it on
            a = np.rint(a * 65535.0).astype("<u2").astype(np.float32) / np.float32(65535)
        ups.append(guided_upsample(a, y, r, GUIDED_EPS))
        ys.append(y)
    return [np.rint(np.clip(feather(a, px), 0.0, 1.0) * 65535.0).astype("<u2") for a in temporal_filter(ups, ys, strength)]


@ffmpeg_only
@pytest.mark.parametrize("pattern", ["disc", "luma", "noisy"])
def test_fast_run_matte_matches_the_old_path(tmp_path, monkeypatch, pattern):
    """The pipelined, tiled `run_matte` against the old whole-frame loop on a synthetic clip. Two deliberate changes:
    the low-resolution alpha on the 16-bit grid (as it crosses the wire to and from a remote worker) moves an output
    sample by at most 10 16-bit levels (1.5e-4; the guided filter amplifies a 7.6e-6 step by at most
    1 + 1 / (2 sqrt(eps)) = 16.8), and the near-constant fill (`FILL_NEAR`, 4 levels) by at most 2 x 4 + 1; the tiled
    post-processing adds at most 1 level. ``noisy`` (a disc with 0-3 levels of model noise, like BiRefNet's) makes the
    near fill happen, so the whole bound, 19 levels, is checked end to end."""
    import re

    from rushes.engines import EngineCtx
    from rushes.engines import matte as mt
    from rushes.engines.matte import luma

    monkeypatch.setenv("RUSHES_MATTE_THREADS", "3")
    clip = tmp_path / "c.mp4"
    _ff("-f", "lavfi", "-i", "testsrc2=size=480x270:rate=30", "-t", 1, "-c:v", "libx264", "-preset", "ultrafast", clip)
    req = MatteReq(clip, 2, 26, FPS)

    def run(sub: str) -> tuple[list, float]:
        logs: list[str] = []
        res = fake_engine(pattern).fn(req, EngineCtx("cpu", tmp_path / sub, {"temporal": 0.6}, logs.append))
        pct = [float(m.group(1)) for s in logs for m in [re.search(r"(\d+) % of tiles computed", s)] if m]
        return list(read_alpha(res.alpha, raw=True)), pct[0]

    (tmp_path / "a").mkdir()
    got, pct = run("a")

    def disc(rgb):
        h, w = rgb.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        return ((((xx - w / 2) / (0.2 * w)) ** 2 + ((yy - h / 2) / (0.4 * h)) ** 2) <= 1).astype(np.float32)

    infer = {"luma": luma, "disc": disc, "noisy": mt._noisy_disc(disc)}[pattern]
    old = _old_run_matte(req, infer, 160, 0.6)
    if pattern == "noisy":
        infer = mt._noisy_disc(disc)
    q16 = _old_run_matte(req, infer, 160, 0.6, q16=True)
    assert len(got) == len(old) == 24
    bound, qbound = (19, 9) if pattern == "noisy" else (10, 1)
    for g, o, q in zip(got, old, q16):
        assert np.abs(g.astype(np.int32) - o.astype(np.int32)).max() <= bound
        assert np.abs(g.astype(np.int32) - q.astype(np.int32)).max() <= qbound
    if pattern == "noisy":  # the near fill really happened: without it, more tiles are computed
        monkeypatch.setattr(mt, "FILL_NEAR", 0.0)
        (tmp_path / "b").mkdir()
        _, exact_pct = run("b")
        assert pct < exact_pct, (pct, exact_pct)


@ffmpeg_only
def test_stride_three_reconstructs_slow_synthetic_motion_close_to_stride_one(tmp_path):
    pytest.importorskip("cv2")
    from rushes.engines import EngineCtx
    from rushes.engines import matte as mt

    frames = []
    yy, xx = np.mgrid[:90, :160]
    for i in range(12):
        disc = (xx - (55 + i)) ** 2 + (yy - 45) ** 2 <= 22**2
        frames.append(np.repeat(np.where(disc[..., None], 220, 20).astype(np.uint8), 3, axis=2))
    clip = tmp_path / "slow.mkv"
    mt.write_rgb(clip, frames, FPS)

    def run(stride: int, name: str):
        scratch = tmp_path / name
        scratch.mkdir()
        calls = []

        def infer(rgb):
            calls.append(1)
            return (mt.luma(rgb) > 0.5).astype(np.float32)

        req = MatteReq(clip, 0, len(frames), FPS, stride=stride)
        result = mt.run_matte(req, EngineCtx("cpu", scratch, {"temporal": 0.0}, lambda s: None), infer, work_width=80)
        return result, calls

    exact, exact_calls = run(1, "exact")
    reconstructed, stride_calls = run(3, "stride")
    errors = [float(np.abs(a - b).mean()) for a, b in zip(read_alpha(exact.alpha), read_alpha(reconstructed.alpha), strict=True)]
    assert max(errors) < 0.03
    assert len(stride_calls) < len(exact_calls) == len(frames)


@ffmpeg_only
def test_stride_adaptively_infers_frames_when_warped_neighbours_disagree(tmp_path):
    pytest.importorskip("cv2")
    from rushes.engines import EngineCtx
    from rushes.engines import matte as mt

    frames = [np.full((90, 160, 3), value, np.uint8) for value in (0, 0, 255, 255, 255)]
    clip = tmp_path / "fast.mkv"
    mt.write_rgb(clip, frames, FPS)

    def run(stride: int, name: str):
        scratch = tmp_path / name
        scratch.mkdir()
        calls = []

        def infer(rgb):
            calls.append(1)
            return np.full(rgb.shape[:2], float(rgb[0, 0, 0] > 127), np.float32)

        req = MatteReq(clip, 0, len(frames), FPS, stride=stride)
        result = mt.run_matte(req, EngineCtx("cpu", scratch, {"temporal": 0.0}, lambda s: None), infer, work_width=80)
        return result, calls

    exact, _ = run(1, "exact")
    adaptive, calls = run(3, "adaptive")
    assert len(calls) > len(mt._keyframes(len(frames), 3))
    for a, b in zip(read_alpha(exact.alpha, raw=True), read_alpha(adaptive.alpha, raw=True), strict=True):
        assert np.array_equal(a, b)


def test_stride_is_part_of_request_engine_fingerprint(ctx_factory, tmp_path):
    from rushes.engines import BoundEngine

    engine = fake_engine()
    bound = BoundEngine(engine, ("cpu",))
    ctx = ctx_factory(**{"matte.engine": engine.manifest.id})
    clip = tmp_path / "clip.mkv"
    clip.write_bytes(b"fingerprint only")
    one = MatteReq(clip, 0, 3, FPS, stride=1)
    three = MatteReq(clip, 0, 3, FPS, stride=3)
    assert one.engine_cache_material() == {"stride": 1, "tail_clone": 2}
    assert bound.fingerprint(ctx=ctx, req=one) != bound.fingerprint(ctx=ctx, req=three)


@pytest.mark.parametrize(
    ("H", "W", "lo"), [(2160, 3840, (360, 640)), (90, 160, (45, 80)), (100, 150, (37, 64)), (64, 64, (64, 64))]
)
def test_luma_lo_is_the_block_mean_of_the_whole_frame_luma(H, W, lo):
    """`luma_lo` (in cache-sized bands, no full-resolution luma kept) is the block mean of `_luma_rgb`, bit for bit;
    `_luma_rgb` (element by element, so a tile's luma equals the frame's) is `luma` to float32 rounding."""
    from rushes.engines.matte import luma, luma_lo
    from rushes.picture.alpha import _block_mean, _luma_rgb

    rgb = np.random.default_rng(1).integers(0, 256, (H, W, 3), dtype=np.uint8)
    ref = _luma_rgb(rgb)
    assert np.array_equal(luma_lo(rgb, lo), _block_mean(ref, lo))
    assert np.abs(ref - luma(rgb)).max() <= 2e-7
    tile = rgb[5:30, 7:40]
    assert np.array_equal(_luma_rgb(tile), ref[5:30, 7:40])


@ffmpeg_only
def test_mediapipe_parallel_segmenters_match_one(tmp_path, monkeypatch):
    """The segmenters run in IMAGE mode (no state between frames), so three in parallel give exactly the frames, in
    order, that one gives."""
    from rushes.engines import EngineCtx
    from rushes.engines import matte_mediapipe as mm

    if mm.unavailable_reason():
        pytest.skip(mm.unavailable_reason())
    clip = tmp_path / "moving.mp4"
    _ff("-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30", "-t", 1, "-c:v", "libx264", "-preset", "ultrafast", clip)
    outs = []
    for n in (1, 3):
        monkeypatch.setattr(mm, "SEGMENTERS", n)
        scratch = tmp_path / f"n{n}"
        scratch.mkdir()
        res = mm.mediapipe_matte.fn(MatteReq(clip, 0, 24, FPS), EngineCtx("cpu", scratch, {"temporal": 0.6}, lambda s: None))
        outs.append([a.tobytes() for a in read_alpha(res.alpha, raw=True)])
    assert len(outs[0]) == 24 and outs[0] == outs[1]


def test_timings_line_round_trips_through_the_bench_parser():
    """`Timings.line` carries wall seconds, bytes and CPU ms per frame; `rushes.matte_bench.parse` reads them back."""
    from rushes.engines.matte import Timings
    from rushes.matte_bench import parse, table

    t = Timings()
    t.add("decode", 1.5)
    t.add("luma", 2.0, 0.5)
    with t.span("feather"):
        sum(range(1000))
    t.bytes["upload"] = 2_000_000
    t.note = "26 % of tiles computed, 8 threads"
    got = parse("remote: " + t.line(10, 4.0))
    assert got is not None and got["frames"] == 10 and got["wall"] == 4.0
    assert got["stages"]["decode"] == 1.5 and got["stages"]["luma"] == 2.0 and "feather" in got["stages"]
    assert got["cpu"]["luma"] == 50.0 and "decode" not in got["cpu"] and "feather" in got["cpu"]
    assert got["bytes"] == {"upload": 2.0}
    assert "cpu ms/frame" in table(got, None)


@ffmpeg_only
def test_the_worker_half_refuses_requests_outside_the_models_geometry(tmp_path, monkeypatch):
    """An authenticated client is still not trusted with sizes (protocol 3): the proxy must be the model's input size,
    the low-resolution alpha no wider than it and of a sane shape, the rate finite, the frame count bounded."""
    from rushes.engines import EngineCtx
    from rushes.engines import matte as mt

    proxy = tmp_path / "p.mkv"
    mt.write_rgb(proxy, [np.zeros((32, 32, 3), np.uint8)] * 3, 30.0)
    ctx = EngineCtx("cpu", tmp_path, {}, lambda s: None)

    def low(**kw):
        return mt.run_matte_low(mt.MatteLowReq(**{"proxy": proxy, "width": 32, "height": 18, "fps": 30.0, **kw}),
                                ctx, lambda x: np.zeros(x.shape[:2], np.float32), in_size=(32, 32))  # fmt: skip

    assert low().frames == 3
    for bad in ({"width": 64}, {"width": 1}, {"height": 32 * 9}, {"fps": float("nan")}, {"fps": 0.0}, {"fps": 1e9}):
        with pytest.raises(EngineError) as e:
            low(**bad)
        assert e.value.kind == "bad_input", bad
    big = tmp_path / "big.mkv"
    mt.write_rgb(big, [np.zeros((48, 48, 3), np.uint8)], 30.0)
    with pytest.raises(EngineError) as e:
        low(proxy=big)
    assert e.value.kind == "bad_input" and "48x48" in e.value.message
    monkeypatch.setattr(mt, "MAX_LOW_FRAMES", 2)
    with pytest.raises(EngineError) as e:
        low()
    assert e.value.kind == "bad_input" and "frames" in e.value.message


@settings(deadline=None, max_examples=200)
@given(st.integers(16, 16384), st.integers(16, 16384), st.integers(1, 4), st.integers(1, 16), st.integers(0, 64))
def test_matte_plan_fits_its_byte_budget_or_refuses(W, H, parallel, nthreads, free_gib):
    """Every queue of a matte together holds at most its byte budget of full-resolution frames, at any size: the queues
    shrink to one frame each; a size whose smallest pipeline exceeds `matte_budget()` gets exactly that pipeline's
    bytes when they fit a quarter of the free memory (`rushes.hardware.mem_headroom_bytes`), and only otherwise is
    refused (no floor of frames regardless of their size, which held about 1.3 GB at 8K)."""
    from rushes import hardware
    from rushes.engines import matte as mt

    frame = W * H * 3
    saved = hardware.mem_headroom_bytes
    hardware.mem_headroom_bytes = lambda: free_gib * 2**30
    try:
        plan = mt._plan(W, H, parallel, nthreads)
    except EngineError as e:
        assert e.kind == "bad_input" and "RUSHES_MATTE_BUDGET_MB" in (e.fix or "")
        assert mt.MIN_FRAMES * frame > max(mt.matte_budget(), free_gib * 2**30 // 4)
        return
    finally:
        hardware.mem_headroom_bytes = saved
    assert plan.frames * frame <= plan.budget
    assert plan.budget == mt.matte_budget() or plan.budget == mt.MIN_FRAMES * frame <= free_gib * 2**30 // 4
    assert min(plan.decode, plan.ahead, plan.parallel, plan.lift, plan.post) >= 1 and plan.parallel <= parallel
    assert plan.ahead <= nthreads + 2


def test_matte_plan_at_4k_8k_and_with_a_bigger_budget(monkeypatch):
    """8K at the default budget runs at the smallest pipeline when the machine has the memory (logged as a raised
    budget), and is refused only when a quarter of the free memory cannot hold it either."""
    from rushes import hardware
    from rushes.engines import matte as mt

    monkeypatch.delenv("RUSHES_MATTE_BUDGET_MB", raising=False)
    monkeypatch.setattr(hardware, "mem_headroom_bytes", lambda: 64 * 2**30)
    p4 = mt._plan(3840, 2160, 3, 8)
    assert p4.frames <= 16 and p4.parallel == 3 and not p4.raised
    p8 = mt._plan(7680, 4320, 3, 8)  # 95 MiB a frame: the smallest pipeline is 9 of them, 890 MiB
    assert p8.raised and p8.frames == mt.MIN_FRAMES and p8.budget == mt.MIN_FRAMES * 7680 * 4320 * 3
    monkeypatch.setattr(hardware, "mem_headroom_bytes", lambda: 2 * 2**30)  # a quarter is 512 MiB: too little
    with pytest.raises(EngineError) as e:
        mt._plan(7680, 4320, 3, 8)
    assert e.value.kind == "bad_input" and "7680x4320" in e.value.message
    monkeypatch.setenv("RUSHES_MATTE_BUDGET_MB", "1024")  # an explicit budget is the starting point
    p8 = mt._plan(7680, 4320, 3, 8)
    assert not p8.raised and p8.frames * 7680 * 4320 * 3 <= 1024 * 2**20


def test_mem_headroom_is_the_lowest_of_memavailable_and_the_cgroup(tmp_path):
    from rushes import hardware

    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       32000000 kB\nMemAvailable:   8000000 kB\n")
    (tmp_path / "cg" / "job").mkdir(parents=True)
    proc = tmp_path / "cgroup"
    proc.write_text("0::/job\n")
    assert hardware.mem_headroom_bytes(str(meminfo), str(proc), str(tmp_path / "cg")) == 8000000 * 1024
    (tmp_path / "cg" / "job" / "memory.max").write_text(str(3 * 2**30))
    (tmp_path / "cg" / "job" / "memory.current").write_text(str(2 * 2**30))
    assert hardware.mem_headroom_bytes(str(meminfo), str(proc), str(tmp_path / "cg")) == 2**30


@ffmpeg_only
def test_worker_batches_frames_and_splits_tiny_pieces_byte_identically(tmp_path, monkeypatch):
    from rushes.engines import EngineCtx
    from rushes.engines import matte as mt

    proxies = []
    for piece in range(2):
        proxy = tmp_path / f"proxy-{piece}.mkv"
        frames = [np.full((32, 32, 3), piece * 40 + i * 10, np.uint8) for i in range(2)]
        mt.write_rgb(proxy, frames, 30.0)
        proxies.append(proxy)
    calls: list[tuple[int, ...]] = []

    def run(x):
        return np.asarray(x, np.float32).mean(axis=2) / np.float32(255)

    def batch(xs):
        composition = tuple(int(np.asarray(x)[0, 0, 0]) for x in xs)
        calls.append(composition)
        delta = np.float32(sum(composition) / 1000.0)
        return [np.clip(run(x) + delta, 0.0, 1.0) for x in xs]

    monkeypatch.setenv("RUSHES_MATTE_BATCH", "4")
    batched_dir = tmp_path / "batched"
    batched_dir.mkdir()
    reqs = [mt.MatteLowReq(proxy, 32, 32, 30.0) for proxy in proxies]
    got = mt.run_matte_low_batch(
        mt.MatteLowBatchReq(reqs), EngineCtx("cuda", batched_dir, {}, lambda s: None), mt.Model(run=run, batch=batch)
    )
    assert calls == [(0, 10), (40, 50)] and [r.frames for r in got.results] == [2, 2]
    for i, req in enumerate(reqs):
        serial_dir = tmp_path / f"serial-{i}"
        serial_dir.mkdir()
        solo_calls = []

        def solo_batch(xs, _solo_calls=solo_calls):
            before = len(calls)
            ys = batch(xs)
            _solo_calls.extend(calls[before:])
            return ys

        want = mt.run_matte_low(req, EngineCtx("cuda", serial_dir, {}, lambda s: None), mt.Model(run=run, batch=solo_batch))
        assert solo_calls == [calls[i]]
        got_bytes = [frame.tobytes() for frame in mt.read_alpha(got.results[i].alpha, raw=True)]
        want_bytes = [frame.tobytes() for frame in mt.read_alpha(want.alpha, raw=True)]
        assert got_bytes == want_bytes


@pytest.mark.slow
def test_real_birefnet_portrait_batch_four_is_reproducible_and_drift_is_within_one_8bit_code():
    """The real CPU ONNX export repeats batch-four bytes and bounds its deliberate difference from serial inference."""
    from rushes.engines.matte_birefnet import INPUT_SIZE, _model, _session, birefnet_model, unavailable_reason

    why = unavailable_reason("portrait", "cpu")
    if why:
        pytest.skip(why)
    size = INPUT_SIZE["portrait"]
    yy, xx = np.mgrid[:size, :size]
    frames = [
        np.stack(
            ((xx + i * 17) % 256, (yy * 3 + i * 29) % 256, ((xx // 2 + yy // 3) + i * 41) % 256),
            axis=2,
        ).astype(np.uint8)
        for i in range(4)
    ]
    model, _ = birefnet_model(_session(str(_model("portrait")), "cpu"), size)
    prepared = [model.pre(frame) for frame in frames]
    serial = np.stack([model.post(model.run(frame)) for frame in prepared])
    assert model.batch is not None
    batched = np.stack([model.post(out) for out in model.batch(prepared)])
    repeated = np.stack([model.post(out) for out in model.batch(prepared)])
    assert batched.tobytes() == repeated.tobytes()
    drift = np.abs(serial - batched) * np.float32(255)
    max_drift, mean_drift = float(drift.max()), float(drift.mean())
    assert max_drift <= 1.0, f"maximum drift was {max_drift:.6f} 8-bit code values"
    assert mean_drift <= 0.05, f"mean drift was {mean_drift:.6f} 8-bit code values"


def test_remote_birefnet_batch_size_is_not_in_fingerprint_but_is_in_run_record(ctx_factory):
    """The inference batch is a performance setting (review 12-10): batch widths may move alpha by at most about one
    8-bit code (test_real_birefnet_portrait_batch_four...), and the cache treats them as one result."""
    from rushes.engines import BoundEngine
    from rushes.engines import remote as rm
    from rushes.engines.matte_birefnet import birefnet

    class BatchClient(rm.Client):
        def __init__(self, batch):
            super().__init__(rm.RemoteConfig("http://worker.invalid"))
            self.batch = batch

        def health(self, max_age=float("inf"), *, wait_s=0):
            return {
                "engines": {
                    birefnet.manifest.id: {
                        "version": birefnet.manifest.version,
                        "backends": ["cuda"],
                        "cache_material": {"cuda": {"inference_batch": self.batch}},
                    }
                }
            }

    four = BoundEngine(rm.RemoteEngine(birefnet, BatchClient(4)), ("remote:cuda",))
    eight = BoundEngine(rm.RemoteEngine(birefnet, BatchClient(8)), ("remote:cuda",))
    assert four.fingerprint() == eight.fingerprint()
    ctx = ctx_factory()
    ctx.stage = "matte"
    four.note_engine(ctx, "remote:cuda")
    assert ctx.state["stages"]["matte"]["engines"][0]["cache_material"] == {"inference_batch": 4}


@ffmpeg_only
def test_remote_birefnet_effective_batch_is_recorded_but_keeps_the_range_fingerprint(ctx_factory, tmp_path):
    from rushes.engines import BoundEngine
    from rushes.engines import remote as rm
    from rushes.engines.matte import MATTE_FRAME_BUDGET, MatteReq
    from rushes.engines.matte_birefnet import birefnet
    from rushes.engines.ports import engine_cache_material

    class BatchClient(rm.Client):
        def __init__(self, budget):
            super().__init__(rm.RemoteConfig("http://worker.invalid"))
            self.budget = budget

        def health(self, max_age=float("inf"), *, wait_s=0):
            return {
                "engines": {
                    birefnet.manifest.id: {
                        "version": birefnet.manifest.version,
                        "backends": ["cuda"],
                        "cache_material": {"cuda": {"inference_batch_limit": 8, "frame_budget": self.budget}},
                    }
                }
            }

    clip = _ramp_clip(tmp_path / "take.mp4")
    req = MatteReq(clip, 0, 6, FPS)
    ctx = ctx_factory(**{"matte.params.model": "hr-matting"})
    ctx.stage = "matte"
    small = BoundEngine(rm.RemoteEngine(birefnet, BatchClient(64 * 2**20)), ("remote:cuda",))
    normal = BoundEngine(rm.RemoteEngine(birefnet, BatchClient(MATTE_FRAME_BUDGET)), ("remote:cuda",))
    small_material = engine_cache_material(small.engine, "remote:cuda", params=small.params(ctx), req=req)
    normal_material = engine_cache_material(normal.engine, "remote:cuda", params=normal.params(ctx), req=req)
    assert small_material["inference_batch"] == 1 and normal_material["inference_batch"] == 4
    assert small_material["stride"] == normal_material["stride"] == 1
    assert small_material["precision"] in ("fp16", "fp32") and normal_material["precision"] == small_material["precision"]
    assert small.fingerprint(ctx=ctx, req=req) == normal.fingerprint(ctx=ctx, req=req)  # batch 1 and 4: one key
    normal.note_engine(ctx, "remote:cuda", req)
    recorded = ctx.state["stages"]["matte"]["engines"][0]["cache_material"]
    assert recorded["inference_batch"] == 4 and recorded["stride"] == 1 and recorded["precision"] in ("fp16", "fp32")


def test_worker_plan_takes_the_smallest_pipeline_when_memory_allows(monkeypatch):
    from rushes import hardware
    from rushes.engines import matte as mt

    monkeypatch.setenv("RUSHES_MATTE_BUDGET_MB", "64")
    b = mt._low_bytes(2048, 2048 * 4096)
    monkeypatch.setattr(hardware, "mem_headroom_bytes", lambda: 16 * 2**30)
    assert mt._low_plan(b, 8) == (1, 1, 1, 1)
    monkeypatch.setattr(hardware, "mem_headroom_bytes", lambda: 2**28)
    with pytest.raises(EngineError) as e:
        mt._low_plan(b, 8)
    assert e.value.kind == "bad_input"


def test_worker_alpha_geometry_has_a_pixel_limit(tmp_path):
    """Protocol 2: the low-resolution alpha a client may ask for is capped in pixels (`MAX_LO_PIXELS`), so one frame
    of it is at most 16 MiB as uint16; an hr-matting request of 2048 x 16384 is refused."""
    from rushes.engines import matte as mt

    req = mt.MatteLowReq(proxy=tmp_path / "none.mkv", width=2048, height=16384, fps=30.0)
    with pytest.raises(EngineError) as e:
        mt._check_low(req, None)
    assert e.value.kind == "bad_input" and "pixels" in e.value.message
    assert mt.MAX_LO_PIXELS * 2 <= 16 * 2**20


@ffmpeg_only
def test_worker_half_memory_at_the_largest_accepted_geometry(tmp_path, monkeypatch):
    """At the largest geometry a worker accepts (hr-matting's 2048 x 2048 input, a 2048 x 4096 alpha) its queues are
    sized in bytes: the traced peak stays within the byte budget plus one frame's working set."""
    import tracemalloc

    from rushes.engines import EngineCtx
    from rushes.engines import matte as mt

    monkeypatch.setenv("RUSHES_MATTE_THREADS", "8")
    monkeypatch.delenv("RUSHES_MATTE_BUDGET_MB", raising=False)
    S, lo = 2048, (2048, 4096)
    assert lo[0] * lo[1] <= mt.MAX_LO_PIXELS
    proxy = tmp_path / "p.mkv"
    mt.write_rgb(proxy, [np.full((S, S, 3), i * 20, np.uint8) for i in range(10)], 30.0)
    model = mt.Model(
        run=lambda x: x[0].mean(axis=0),
        pre=lambda x: np.ascontiguousarray(x.transpose(2, 0, 1)[None], np.float32) / np.float32(255),
    )
    tracemalloc.start()
    try:
        res = mt.run_matte_low(mt.MatteLowReq(proxy, lo[0], lo[1], 30.0), EngineCtx("cpu", tmp_path, {}, lambda s: None),
                               model, in_size=(S, S))  # fmt: skip
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert res.frames == 10
    assert peak <= mt.matte_budget() + mt._low_bytes(S, lo[0] * lo[1]).frame, peak / 2**20


def test_scope_counts_camera_bokeh_full_frame_bodies(monkeypatch):
    from types import SimpleNamespace

    from rushes.stages import bokeh as B
    from rushes.stages import matte as M

    values = {"stages.skip": [], "bokeh.enabled": True, "camoverlay.enabled": False}
    ctx = SimpleNamespace(p=lambda k, d=None: values.get(k, d))
    placed = [(SimpleNamespace(f0=0, f1=30), None, 0.0), (SimpleNamespace(f0=30, f1=60), None, 0.0)]
    monkeypatch.setattr(B, "output_ranges", lambda ctx: [(35, 50)])

    ranges = M._scope_ranges(ctx, "cam", placed, 30.0, None)

    assert [(r["piece"], r["f0"], r["f1"], r["consumers"]) for r in ranges] == [(1, 30, 60, ["bokeh"])]


def test_precision_stays_in_the_remote_fingerprint_while_batch_does_not(ctx_factory):
    from rushes.engines import BoundEngine
    from rushes.engines import remote as rm
    from rushes.engines.matte_birefnet import birefnet

    class Client(rm.Client):
        def __init__(self, material):
            super().__init__(rm.RemoteConfig("http://worker.invalid"))
            self.material = material

        def health(self, max_age=float("inf"), *, wait_s=0):
            m = birefnet.manifest
            return {"engines": {m.id: {"version": m.version, "backends": ["cuda"], "cache_material": {"cuda": self.material}}}}

    def fp(material):
        return BoundEngine(rm.RemoteEngine(birefnet, Client(material)), ("remote:cuda",)).fingerprint()

    assert fp({"precision": "fp16", "inference_batch_limit": 1}) == fp({"precision": "fp16", "inference_batch_limit": 4})
    assert fp({"precision": "fp16", "inference_batch": 1}) == fp({"precision": "fp16", "inference_batch": 4})
    assert fp({"precision": "fp16", "frame_budget": 1}) == fp({"precision": "fp16", "frame_budget": 2})
    assert fp({"precision": "fp16"}) != fp({"precision": "fp32"})


def test_the_stage_engine_record_keeps_the_worker_batches_used(ctx_factory):
    from rushes.engines import BoundEngine

    class Eng:
        class manifest:  # noqa: N801
            family, id, version, licence, isolation, terms = "matte", "matte/diag", "1", "MIT", "inproc", None

        def __init__(self):
            self.used = {4}

        def run_diagnostics(self):
            return {"worker_inference_batches": sorted(self.used, reverse=True)}

    eng = Eng()
    b = BoundEngine.__new__(BoundEngine)
    b.engine, b.manifest = eng, Eng.manifest
    ctx = ctx_factory()
    ctx.stage = "matte"
    b.note_engine(ctx, "remote:cuda")
    eng.used |= {2, 1}
    b.note_engine(ctx, "remote:cuda")
    (entry,) = ctx.state["stages"]["matte"]["engines"]
    assert entry["worker_inference_batches"] == [4, 2, 1]
