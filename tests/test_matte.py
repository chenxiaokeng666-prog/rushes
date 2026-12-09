"""matte: soft subject alpha per camera piece, behind the matte port (DESIGN 10.6, ADR 0009)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from rushes.artifacts import read_artifact, write_artifact
from rushes.engines.matte import MATTE, MatteReq, fake_engine, read_alpha, write_alpha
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


def _ramp_clip(path: Path, seconds: float = 2.0) -> Path:
    """Luma rises 3 video levels per frame (lossless), so a frame's brightness tells its source index."""
    graph = f"nullsrc=s=160x90:r={int(FPS)},geq=lum='min(16+N*3\\,250)':cb=128:cr=128"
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


def _ctx(ctx_factory, main: Path, duration: float, spans, present=lambda t: True, **values):  # noqa: ANN001
    from rushes.stages.cut import timeline

    vals = {"matte.enabled": True, "matte.engine": "matte/fake", "matte.params.temporal": 0.0, "stages.skip": []}
    ctx = ctx_factory(**{**vals, **values})
    ing = {"main": str(main), "cam": None, "audio_file": None, "duration": duration, "width": 160, "height": 90}
    ing |= {"fps": FPS, "codec": "h264", "rotation": 0, "audio_streams": 0, "offsets": {}, "warnings": []}
    write_artifact(ctx.w("ingest.json"), "ingest", ing)
    pieces = [{"src0": a, "src1": b, "sids": [i]} for i, (a, b) in enumerate(spans)]
    runtime = timeline(pieces, FPS)
    edl = {"engine": "words", "fps": FPS, "out_fps": FPS, "source": str(main), "pieces": pieces, "runtime": runtime}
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
    assert STAGE_NAMES.index("audio") < STAGE_NAMES.index("matte") < STAGE_NAMES.index("render")
    st = load_stages()["matte"]
    assert st.engine == "matte" and "matte" in st.reads and st.outputs == ["work/matte.json"]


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
    """Memory does not grow with the range: frames go one by one from the decoder into the FFV1 pipe."""
    import tracemalloc

    from rushes.engines import EngineCtx

    graph = "testsrc2=size=480x270:rate=30"
    clip = tmp_path / "long.mp4"
    _ff("-f", "lavfi", "-i", graph, "-t", 2, "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", clip)
    eng = fake_engine()
    peaks = []
    for n in (8, 56):
        scratch = tmp_path / f"s{n}"
        scratch.mkdir()
        tracemalloc.start()
        res = eng.fn(MatteReq(clip, 0, n, FPS), EngineCtx("cpu", scratch, {"temporal": 0.6}, lambda s: None))
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
        assert res.frames == n
    frame = 480 * 270 * 4  # one float32 alpha
    assert peaks[1] < peaks[0] + 4 * frame, peaks  # 48 more frames would add 48 alphas (and lumas) if kept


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


def test_birefnet_auto_model_follows_backend_and_free_vram(ctx_factory, monkeypatch):
    """ADR 0009 addendum: CPU or < 10 GB free -> general-lite, >= 10 GB -> portrait, >= 24 GB -> hr-matting; an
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
    monkeypatch.setattr(hardware, "gpu_free_vram_gb", lambda b: 16.0)
    ctx = ctx_factory(**{"matte.params.model": "auto"})
    gpu = BoundEngine(birefnet, ("cuda", "cpu"))
    assert gpu.params(ctx)["model"] == "portrait"
    assert "16 GB free" in ctx.state["stages"]["matte"]["resolved"]["matte/birefnet"]["why"]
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
    assert m["params"] == {"model": "general-lite"} and "auto on CPU" in m["why"]
