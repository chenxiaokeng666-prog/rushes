"""analyze: face track (behind the face port) and screen activity per rush (DESIGN 10.2)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from rushes.artifacts import read_artifact, write_artifact
from rushes.engines.face import FACE, FaceReq, fake_engine
from rushes.engines.testing import engine_contract
from rushes.pipeline import LAYERS, STAGE_NAMES, load_stages, run_stage

from .conftest import SAMPLE, has_ffmpeg

pytestmark = pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")

BOX = [0.4, 0.2, 0.2, 0.3]  # x, y, w, h (normalised)


def _ff(*args) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True, capture_output=True)


def _clip(path: Path, graph: str, seconds: float) -> Path:
    """A short H.264 clip from a lavfi filter graph, with a tone so ingest-shaped takes stay realistic."""
    _ff(
        *("-f", "lavfi", "-i", graph, "-f", "lavfi", "-i", "sine=f=330:sample_rate=48000"),
        *("-t", seconds, "-c:v", "libx264", "-preset", "ultrafast", "-g", "30", "-pix_fmt", "yuv420p"),
        *("-c:a", "aac", "-shortest", path),
    )
    return path


def _ctx(ctx_factory, main: Path, duration: float, **values):
    ctx = ctx_factory(**{"analyze.fps": 5, "analyze.width": 320, "face.engine": "auto", "stages.skip": [], **values})
    ing = {"main": str(main), "cam": None, "audio_file": None, "duration": duration, "width": 320, "height": 180}
    ing |= {"fps": 30.0, "codec": "h264", "rotation": 0, "audio_streams": 1, "offsets": {}, "warnings": []}
    write_artifact(ctx.w("ingest.json"), "ingest", ing)
    return ctx


@pytest.fixture
def fake_face():
    eng = fake_engine(BOX, outlier_every=7)
    FACE.register(eng)
    yield eng
    FACE._engines.pop(eng.manifest.id, None)


def test_stage_is_registered_in_the_source_layer():
    assert STAGE_NAMES.index("analyze") == STAGE_NAMES.index("ingest") + 1
    assert LAYERS["analyze"] == "source"
    st = load_stages()["analyze"]
    assert st.engine == "face" and "analyze" in st.reads and "face" in st.reads


def test_analyze_with_fake_face_engine(ctx_factory, tmp_path, fake_face):
    main = _clip(tmp_path / "take.mp4", "testsrc2=size=320x180:rate=30", 3)
    ctx = _ctx(ctx_factory, main, 3.0, **{"face.engine": "face/fake"})
    assert run_stage(ctx, load_stages()["analyze"])
    doc = read_artifact(ctx.w("analysis.json"), "analysis")  # validates against the schema
    r = doc["rushes"]["main"]
    assert r["face_engine"] == "face/fake" and r["face_reason"] is None
    assert len(r["faces"]) == 15  # 3 s at 5 fps
    # the median filter removes the fake's single-frame outliers: every sample of the track is the fake box
    assert all(s["box"] == pytest.approx(BOX) for s in r["faces"])
    assert r["face_stats"]["median_box"] == pytest.approx(BOX)
    assert r["face_stats"]["found"] == 1.0 and r["face_stats"]["present"] == 1.0
    assert r["frontal"]["share"] == 1.0 and all(s["frontal"] for s in r["faces"])
    assert [a["t"] for a in r["activity"]] == [0.0, 1.0, 2.0]
    assert all(a["value"] > 0 for a in r["activity"])  # testsrc2 moves
    assert r["scenes"] == []
    state = json.loads((ctx.outdir / "state.json").read_text())["stages"]["analyze"]
    assert state["status"] == "done" and state["engines"][0]["engine"] == "face/fake"
    assert not list((ctx.work / "scratch").glob("face-fake-*"))  # engine scratch cleaned up


def test_activity_detects_scene_change(ctx_factory, tmp_path, fake_face):
    graph = "testsrc2=size=320x180:rate=30:d=2[a];smptebars=size=320x180:rate=30:d=2[b];[a][b]concat=n=2:v=1:a=0"
    main = _clip(tmp_path / "cut.mp4", graph, 4)
    ctx = _ctx(ctx_factory, main, 4.0, **{"face.engine": "face/fake"})
    assert run_stage(ctx, load_stages()["analyze"])
    r = read_artifact(ctx.w("analysis.json"), "analysis")["rushes"]["main"]
    assert len(r["scenes"]) == 1, r["scenes"]
    cut = r["scenes"][0]
    assert abs(cut["t"] - 2.0) <= 1 / 30 + 1e-6 and abs(cut["frame"] - 60) <= 1
    by_s = {a["t"]: a["value"] for a in r["activity"]}
    assert by_s[2.0] > by_s[1.0] and by_s[2.0] > by_s[3.0]  # the cut is the busiest second


def test_take_without_face_engine_records_reason(ctx_factory, tmp_path, monkeypatch):
    """Review focus 2: no face extra installed (or no face visible) must not fail the stage."""
    monkeypatch.setattr(FACE, "_engines", {})
    main = _clip(tmp_path / "take.mp4", "testsrc2=size=320x180:rate=30", 2)
    ctx = _ctx(ctx_factory, main, 2.0)
    assert run_stage(ctx, load_stages()["analyze"])
    r = read_artifact(ctx.w("analysis.json"), "analysis")["rushes"]["main"]
    assert r["face_engine"] is None and r["face_reason"] and r["faces"] == []
    assert r["face_stats"]["found"] == 0.0 and r["face_stats"]["median_box"] is None
    assert r["frontal"]["share"] == 0.0 and len(r["activity"]) == 2


def test_track_bridges_dropouts_and_drops_single_false_hits():
    from rushes.stages.analyze import build_track

    b = [*BOX, 0.9]
    rows = [{"t": i / 5, "boxes": [b] if i not in (4, 12) else [], "yaw": 0.0, "pitch": 0.0} for i in range(10)]
    rows += [
        {"t": i / 5, "boxes": [[0.1, 0.1, 0.1, 0.1, 0.8]] if i == 12 else [], "yaw": 0.0, "pitch": 0.0} for i in range(10, 16)
    ]
    tr = build_track(rows, fps=5)
    assert tr[4]["box"] == pytest.approx(BOX)  # one missed frame inside a run is bridged
    assert tr[12]["box"] is None  # one isolated detection is not a face track
    assert tr[15]["box"] is None


def test_track_window_stops_at_scene_cuts():
    """Same person reframed by a cut: the sample at the cut takes the new framing, not a blend of the two."""
    from rushes.stages.analyze import build_track

    a, b = [0.40, 0.2, 0.2, 0.3, 0.9], [0.46, 0.2, 0.2, 0.3, 0.9]  # close enough to be gated as one face
    rows = [{"t": i / 5, "boxes": [a] if i < 10 else ([b] if i != 10 else []), "yaw": 0.0, "pitch": 0.0} for i in range(20)]
    tr = build_track(rows, fps=5, cuts=[10])
    assert tr[9]["box"] == pytest.approx(a[:4]) and tr[10]["box"] == pytest.approx(b[:4])
    blended = build_track(rows, fps=5)  # without the cut the window mixes both framings
    assert blended[10]["box"] != pytest.approx(b[:4])


def test_track_does_not_merge_two_faces():
    """Two people seen in turn: every sample keeps its own face, never a box between them."""
    from rushes.stages.analyze import build_track

    p, q = [0.1, 0.2, 0.15, 0.25, 0.9], [0.7, 0.2, 0.15, 0.25, 0.9]
    rows = [{"t": i / 5, "boxes": [p if i % 2 == 0 else q], "yaw": 0.0, "pitch": 0.0} for i in range(12)]
    tr = build_track(rows, fps=5)
    for i, s in enumerate(tr):
        assert s["box"] == pytest.approx((p if i % 2 == 0 else q)[:4]), i


def test_explicit_unavailable_face_engine_fails_with_fix(ctx_factory, tmp_path):
    dead = fake_engine(BOX, id="face/dead")
    dead.prober(lambda backend: False)
    FACE.register(dead)
    try:
        main = _clip(tmp_path / "take.mp4", "testsrc2=size=320x180:rate=30", 1)
        ctx = _ctx(ctx_factory, main, 1.0, **{"face.engine": "face/dead"})
        assert not run_stage(ctx, load_stages()["analyze"])
        st = json.loads((ctx.outdir / "state.json").read_text())["stages"]["analyze"]
        assert st["status"] == "failed" and st["kind"] == "engine_unavailable" and st["fix"]
        assert not ctx.w("analysis.json").exists()
    finally:
        FACE._engines.pop("face/dead", None)


def test_doctor_reports_the_face_engine_key(ctx_factory, fake_face):
    from rushes.hardware import stage_plan

    ctx = ctx_factory(**{"face.engine": "face/fake"})
    plan = stage_plan(ctx.profile, {"onnxruntime_providers": [], "cpu_count": 2})
    assert plan["face"]["engine"] == "face/fake" and plan["face"]["backend"] == "cpu"


def test_nonzero_stream_start(ctx_factory, tmp_path, fake_face):
    """A rush whose first frame is not at pts 0: samples and the cut still count from its first frame."""
    graph = "testsrc2=size=320x180:rate=30:d=2[a];smptebars=size=320x180:rate=30:d=2[b];[a][b]concat=n=2:v=1:a=0"
    src = _clip(tmp_path / "cut.mp4", graph, 4)
    main = tmp_path / "late.mkv"
    _ff("-i", src, "-c", "copy", "-output_ts_offset", 1.5, main)
    ctx = _ctx(ctx_factory, main, 4.0, **{"face.engine": "face/fake"})
    assert run_stage(ctx, load_stages()["analyze"])
    r = read_artifact(ctx.w("analysis.json"), "analysis")["rushes"]["main"]
    assert r["faces"][0]["t"] == 0.0 and abs(len(r["faces"]) - 20) <= 1
    assert len(r["scenes"]) == 1 and abs(r["scenes"][0]["frame"] - 60) <= 1


def test_analysis_schema_ties_reason_to_missing_engine(tmp_path):
    from rushes.contract import RushesError

    rush = {"rush": "a.mp4", "offset": 0.0, "samples": 1, "face_engine": None, "face_reason": None, "faces": []}
    rush |= {"face_stats": {"found": 0.0, "present": 0.0, "median_box": None}, "frontal": {"share": 0.0}}
    rush |= {"activity": [], "scenes": []}
    with pytest.raises(RushesError):
        write_artifact(tmp_path / "analysis.json", "analysis", {"fps": 5.0, "width": 960, "rushes": {"main": rush}})
    rush["face_reason"] = "face/yunet needs onnxruntime"
    write_artifact(tmp_path / "analysis.json", "analysis", {"fps": 5.0, "width": 960, "rushes": {"main": rush}})


def test_fake_face_engine_passes_engine_contract(tmp_path):
    main = _clip(tmp_path / "c.mp4", "testsrc2=size=160x90:rate=10", 1)
    engine_contract(fake_engine(BOX), FaceReq(rush=main, fps=5.0, width=160))


def test_analysis_schema_rejects_bad_box(tmp_path):
    from rushes.contract import RushesError

    bad = {"fps": 5.0, "width": 960, "rushes": {"main": {"faces": [{"t": 0.0, "box": [0.1, 0.2], "frontal": False}]}}}
    with pytest.raises(RushesError):
        write_artifact(tmp_path / "analysis.json", "analysis", bad)


def _face_rows(engine_id: str, clip: Path, fps: float = 5.0, width: int = 960) -> list[dict]:
    from rushes.engines.ports import EngineCtx

    eng = FACE.engines()[engine_id]
    if not eng.probe("cpu"):
        pytest.skip(f"{engine_id} unavailable (install the face extra and run `rushes models fetch`)")
    scratch = clip.parent / f"scratch-{engine_id.replace('/', '-')}"
    scratch.mkdir(exist_ok=True)
    ectx = EngineCtx(backend="cpu", scratch=scratch, params=eng.manifest.param_defaults(), log=lambda s: None)
    res = eng.run(FaceReq(rush=clip, fps=fps, width=width), ectx)
    return [json.loads(line) for line in Path(res.path).read_text().splitlines()]


def _check_engine_on_sample(engine_id: str, tmp_path: Path) -> None:
    """The CC0 sample take is a synthetic picture with no person: the engine runs end to end and finds no face.

    RUSHES_FACE_CLIP may point at a local clip with one person facing the camera (never committed): then at least
    80 % of the samples must hold a face.
    """
    clip = tmp_path / "sample.mp4"
    _ff("-i", SAMPLE / "take.mp4", "-t", 6, "-c", "copy", clip)
    rows = _face_rows(engine_id, clip)
    _check_rows(rows, 6.0)
    assert sum(bool(r["boxes"]) for r in rows) == 0
    person = os.environ.get("RUSHES_FACE_CLIP")
    if person:
        local = tmp_path / "person.mp4"
        _ff("-i", person, "-t", 10, "-an", "-c", "copy", local)
        rows = _face_rows(engine_id, local)
        _check_rows(rows, 10.0)
        assert sum(bool(r["boxes"]) for r in rows) / len(rows) >= 0.8


def _check_rows(rows: list[dict], seconds: float, fps: float = 5.0) -> None:
    assert abs(len(rows) - seconds * fps) <= 1
    for r in rows:
        assert set(r) >= {"t", "boxes", "yaw", "pitch"}
        for b in r["boxes"]:
            assert len(b) == 5 and all(0.0 <= v <= 1.0 for v in b)


@pytest.mark.slow
def test_mediapipe_engine_on_sample(tmp_path):
    _check_engine_on_sample("face/mediapipe", tmp_path)


@pytest.mark.slow
def test_yunet_engine_on_sample(tmp_path):
    _check_engine_on_sample("face/yunet", tmp_path)


def test_engine_present_but_no_face_visible(ctx_factory, tmp_path):
    """Review focus 2: a face engine that runs and finds nobody (screen-only take): a track of empty samples, no
    reason (the engine ran), and the matte stage reads it as "no face" for every piece."""
    import dataclasses

    from rushes.engines.face import _write_rows
    from rushes.engines.ports import FnEngine
    from rushes.stages.matte import _has_face

    base = fake_engine(BOX, id="face/blind")
    eng = FnEngine(dataclasses.replace(base.manifest), lambda req, ctx: _write_rows(req, ctx, lambda rgb: []))
    FACE.register(eng)
    try:
        main = _clip(tmp_path / "take.mp4", "testsrc2=size=320x180:rate=30", 2)
        ctx = _ctx(ctx_factory, main, 2.0, **{"face.engine": "face/blind"})
        assert run_stage(ctx, load_stages()["analyze"])
    finally:
        FACE._engines.pop("face/blind", None)
    r = read_artifact(ctx.w("analysis.json"), "analysis")["rushes"]["main"]
    assert r["face_engine"] == "face/blind" and r["face_reason"] is None
    assert len(r["faces"]) == 10 and all(s["box"] is None for s in r["faces"])
    assert r["face_stats"]["found"] == 0.0 and r["face_stats"]["median_box"] is None
    assert r["frontal"]["share"] == 0.0 and len(r["activity"]) == 2
    assert _has_face(r, 0.0, 2.0) is False  # matte, skin, bokeh skip such pieces with a reason


# ------------------------------------------------------------------------------------------------ AN1: progress, speed


def _events_of(ctx, stage: str = "analyze") -> list[dict]:
    import io

    from rushes.events import Events, check_sequence

    buf = io.StringIO()
    ctx.events = Events(sinks=[buf], throttle_s=0.0, work_file=False)
    ctx.events.start_run(ctx.outdir, [stage], take=str(ctx.take), profile="t")
    assert run_stage(ctx, load_stages()[stage])
    ctx.events.end_run(True, None)
    evs = [json.loads(x) for x in buf.getvalue().splitlines()]
    assert check_sequence(evs) == []
    return evs


def test_analyze_reports_progress_per_rush_and_step(ctx_factory, tmp_path, fake_face, monkeypatch):
    """AN1: a long analyze is never silent: decode and face steps of every rush report samples done, with the rush
    and step in the message; the fraction never runs backwards (two rushes run side by side)."""
    import rushes.events as E

    monkeypatch.setattr(E, "PIECE_EVERY_S", 0.0)
    main = _clip(tmp_path / "take.mp4", "testsrc2=size=320x180:rate=30", 4)
    cam = _clip(tmp_path / "cam.mp4", "testsrc=size=320x180:rate=30", 4)
    ctx = _ctx(ctx_factory, main, 4.0, **{"face.engine": "face/fake"})
    ing = read_artifact(ctx.w("ingest.json"), "ingest") | {"cam": str(cam), "offsets": {"cam": 0.0}}
    write_artifact(ctx.w("ingest.json"), "ingest", ing)
    prog = [e for e in _events_of(ctx) if e["type"] == "progress"]
    msgs = {e.get("message", "").split(" ")[0] + " " + e.get("message", "").split(" ")[1] for e in prog if e.get("message")}
    assert {"main: face", "cam: face"} <= msgs, msgs
    fr = [e["fraction"] for e in prog]
    assert fr == sorted(fr) and 0 < fr[-1] <= 1.0
    doc = read_artifact(ctx.w("analysis.json"), "analysis")
    assert set(doc["rushes"]) == {"main", "cam"} and len(doc["rushes"]["cam"]["faces"]) == 20


def test_decoder_choice_follows_hardware(monkeypatch):
    from rushes.stages import analyze as A

    monkeypatch.setattr(A, "_pci_vendors", lambda: {"0x10de"})
    monkeypatch.setattr(A, "render_node", lambda: "/dev/dri/renderD128")
    assert A.decoders("auto") == ["cuda", "vaapi", "cpu"]
    assert A.decoders("cpu") == ["cpu"] and A.decoders("auto", rotated=True) == ["cpu"]
    assert A.decoders("cuda") == ["cuda", "cpu"] and A.decoders("vaapi") == ["vaapi", "cpu"]
    assert A.decoders("auto", pix_fmt="yuv444p") == ["cpu"] and A.decoders("auto", pix_fmt="yuv420p10le")[0] == "cuda"
    monkeypatch.setattr(A, "_pci_vendors", lambda: set())
    monkeypatch.setattr(A, "render_node", lambda: None)
    assert A.decoders("auto") == ["cpu"]


def test_proxy_falls_back_to_cpu_when_a_hardware_decoder_fails(ctx_factory, tmp_path, fake_face, monkeypatch):
    from rushes.stages import analyze as A

    monkeypatch.setattr(A, "decoders", lambda accel, rotated=False, pix_fmt=None: ["vaapi", "cpu"])
    monkeypatch.setattr(A, "render_node", lambda: str(tmp_path / "no-such-render-node"))
    main = _clip(tmp_path / "take.mp4", "testsrc2=size=320x180:rate=30", 2)
    ctx = _ctx(ctx_factory, main, 2.0, **{"face.engine": "face/fake"})
    assert run_stage(ctx, load_stages()["analyze"])
    state = json.loads((ctx.outdir / "state.json").read_text())["stages"]["analyze"]
    assert state["decode"] == {"main": "cpu"}
    assert len(read_artifact(ctx.w("analysis.json"), "analysis")["rushes"]["main"]["faces"]) == 10


def _vaapi_works() -> bool:
    from rushes.hardware import render_node

    node = render_node()
    if not node:
        return False
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-hwaccel", "vaapi", "-hwaccel_device", node, "-hwaccel_output_format", "vaapi",
         "-f", "lavfi", "-i", "testsrc=size=64x64:rate=5:d=0.2", "-f", "null", "-"],
        capture_output=True,
    )  # fmt: skip
    return r.returncode == 0


@pytest.mark.skipif(not _vaapi_works(), reason="needs a working VAAPI device")
def test_vaapi_proxy_samples_match_the_cpu_proxy(tmp_path):
    """The hardware proxy has the same samples as the CPU one (same timestamps), and nearly the same pixels."""
    import numpy as np

    from rushes.engines.face import decode
    from rushes.stages import analyze as A

    src = _clip(tmp_path / "src.mp4", "testsrc2=size=1280x720:rate=60", 3)
    outs = {}
    for dec in ("cpu", "vaapi"):
        out = tmp_path / f"{dec}.mkv"
        r = subprocess.run(A.proxy_args(src, out, 5.0, (640, 360), dec), capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        outs[dec] = list(decode(out, 5.0, 640, "gray"))
    assert len(outs["cpu"]) == len(outs["vaapi"]) == 15
    diff = [float(np.abs(a.astype(int) - b.astype(int)).mean()) for a, b in zip(outs["cpu"], outs["vaapi"])]
    assert max(diff) < 6.0, diff  # scaler and colour rounding only
