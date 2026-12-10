"""skin: deterministic frequency-separation skin evening (DESIGN 10.7, ADR 0010: never generative)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from rushes.artifacts import read_artifact, write_artifact
from rushes.media import count_frames
from rushes.picture.skin import FEATURES, IRIS, OVAL, SWS_FLAGS, retouch, rgb_in_filter, rgb_out_filter, skin_mask
from rushes.pipeline import LAYERS, MEZZANINE_STAGES, STAGE_NAMES, load_stages, run_stage
from rushes.timeline import from_dicts

from .conftest import has_ffmpeg

ffmpeg_only = pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
SIZE = 240
FW = 120.0  # face width in px of the synthetic face
SKIN = np.array([200.0, 150.0, 125.0])


# ------------------------------------------------------------------------------------------------- synthetic face
def _ellipse(cx: float, cy: float, rx: float, ry: float, n: int) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([cx + rx * np.cos(a), cy + ry * np.sin(a)], 1)


def _landmarks(cx: float = SIZE / 2, cy: float = SIZE / 2 + 10) -> np.ndarray:
    """A 478-point MediaPipe-shaped mesh: the oval on an ellipse FW wide, eyes, brows and lips on small ellipses."""
    lm = np.tile([cx, cy], (478, 1)).astype(np.float32)
    lm[OVAL] = _ellipse(cx, cy, FW / 2, FW * 0.65, len(OVAL))
    eye_l, eye_r = (cx + 0.2 * FW, cy - 0.12 * FW), (cx - 0.2 * FW, cy - 0.12 * FW)
    parts = {
        "eye_l": (*eye_l, 0.1 * FW, 0.04 * FW),
        "eye_r": (*eye_r, 0.1 * FW, 0.04 * FW),
        "brow_l": (eye_l[0], eye_l[1] - 0.12 * FW, 0.12 * FW, 0.025 * FW),
        "brow_r": (eye_r[0], eye_r[1] - 0.12 * FW, 0.12 * FW, 0.025 * FW),
        "lips": (cx, cy + 0.3 * FW, 0.17 * FW, 0.06 * FW),
        "nostrils": (cx, cy + 0.12 * FW, 0.08 * FW, 0.03 * FW),
    }
    for name, idx in FEATURES.items():
        x, y, rx, ry = parts[name]
        lm[idx] = _ellipse(x, y, rx, ry, len(idx))
    lm[IRIS[0]], lm[IRIS[1]] = eye_r, eye_l
    return lm


def _face(blotch: float = 18.0, texture: float = 3.0, seed: int = 0) -> np.ndarray:
    """Background grey, a skin-coloured face with pore-scale noise and a soft red blotch on the left cheek."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float64)
    img = np.full((SIZE, SIZE, 3), 90.0)
    cx, cy = SIZE / 2, SIZE / 2 + 10
    inside = ((xx - cx) / (FW / 2)) ** 2 + ((yy - cy) / (FW * 0.65)) ** 2 <= 1
    img[inside] = SKIN
    bx, by = _cheek()
    spot = np.exp(-((xx - bx) ** 2 + (yy - by) ** 2) / (2 * 5.0**2))
    img += (spot * inside)[..., None] * np.array([blotch, -blotch / 3, -blotch / 3])
    img += rng.normal(0, texture, (SIZE, SIZE, 1))  # luminance pores
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def _cheek() -> tuple[float, float]:
    return SIZE / 2 + 0.25 * FW, SIZE / 2 + 10 + 0.1 * FW


def _disc_mask(cx: float, cy: float, r: float) -> np.ndarray:
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    return (((xx - cx) ** 2 + (yy - cy) ** 2) <= r * r).astype(np.float32)


def _laplacian_var(img: np.ndarray, m: np.ndarray) -> float:
    from scipy import ndimage as ndi

    y = img.astype(np.float64) @ [0.299, 0.587, 0.114]
    return float(ndi.laplace(y)[m].var())


def _redness(img: np.ndarray, core: np.ndarray, ring: np.ndarray) -> float:
    a = img[..., 0].astype(np.float64) - img[..., 1]
    return float(a[core].mean() - a[ring].mean())


# ------------------------------------------------------------------------------------------------- the retouch
@settings(max_examples=40, deadline=None)
@given(
    frame=hnp.arrays(np.uint8, (24, 32, 3)),
    mask=hnp.arrays(np.float32, (24, 32), elements=st.floats(0, 1, width=32)),
    face_w=st.floats(8, 400),
    redness=st.floats(0, 1),
)
def test_strength_zero_is_identity(frame, mask, face_w, redness):
    out = retouch(frame, mask, face_w, 0.0, redness)
    assert out.dtype == frame.dtype and np.array_equal(out, frame)


def test_high_frequency_texture_preserved():
    img = _face()
    m = _disc_mask(SIZE / 2, SIZE / 2 + 10, 0.4 * FW)
    out = retouch(img, m, FW, 1.0, 0.7)
    core = _disc_mask(SIZE / 2, SIZE / 2 + 10, 0.35 * FW) > 0
    assert _laplacian_var(out, core) >= 0.98 * _laplacian_var(img, core)


def test_low_frequency_blotch_reduced():
    img = _face()
    bx, by = _cheek()
    m = _disc_mask(SIZE / 2, SIZE / 2 + 10, 0.45 * FW)
    core = _disc_mask(bx, by, 3) > 0
    ring = (_disc_mask(bx, by, 16) > 0) & ~(_disc_mask(bx, by, 11) > 0)
    before = _redness(img, core, ring)
    full = _redness(retouch(img, m, FW, 1.0, 0.7), core, ring)
    default = _redness(retouch(img, m, FW, 0.5, 0.7), core, ring)
    assert before > 10
    assert full <= 0.7 * before  # the spot calms at full strength ...
    assert full < default < before  # ... and less at the default: strength is a blend
    clean = _disc_mask(SIZE / 2 - 0.25 * FW, SIZE / 2 + 10, 8) > 0  # the other cheek: no spot, no change in colour
    out = retouch(img, m, FW, 1.0, 0.7).astype(np.float64)
    assert np.abs(out[clean].mean(0) - img[clean].astype(np.float64).mean(0)).max() < 0.5


def test_no_change_outside_mask():
    img = _face()
    m = _disc_mask(SIZE / 2, SIZE / 2 + 10, 0.45 * FW)
    m[:, : SIZE // 2] = 0  # half the face is off limits
    out = retouch(img, m, FW, 1.0, 1.0)
    assert np.array_equal(out[m == 0], img[m == 0])
    assert np.abs(out.astype(int) - img).sum() > 0
    # the landmark mask never covers the eyes, brows, lips or nostrils, and nothing outside the face
    lm = _landmarks()
    mk = skin_mask(img, lm, None, None)
    assert mk.shape == (SIZE, SIZE, 2) and mk.dtype == np.float32
    tone, red = mk[..., 0], mk[..., 1]
    for name, idx in FEATURES.items():
        x, y = lm[idx].mean(0)
        assert tone[round(y), round(x)] == 0 and red[round(y), round(x)] == 0, name
    bx, by = _cheek()
    assert tone[round(by), round(bx)] > 0.5 and red[round(by), round(bx)] > 0.5
    assert tone[5, 5] == 0 and red[5, 5] == 0 and tone[SIZE - 3, SIZE // 2] == 0
    out = retouch(img, mk, FW, 1.0, 1.0)
    zero = (tone == 0) & (red == 0)
    assert np.array_equal(out[zero], img[zero])


def test_capped_work_resolution_matches_full_resolution_retouch():
    """Skin/5 changes only the smooth correction field; on a large face it stays within one stored 8-bit level."""
    from rushes.picture.skin import retouch_layer, retouch_layer_reference

    height, width, face_w = 640, 960, 600.0
    yy, xx = np.ogrid[:height, :width]
    rng = np.random.default_rng(17)
    frame = np.empty((height, width, 3), np.float32)
    frame[..., 0] = 120 + 25 * xx / width + 8 * yy / height
    frame[..., 1] = 92 + 18 * xx / width
    frame[..., 2] = 78 + 10 * yy / height
    frame += rng.normal(0, 4, frame.shape).astype(np.float32)
    stored = np.clip(np.rint(frame), 0, 255).astype(np.uint8)
    mask = np.clip(
        1 - ((xx - width / 2) / (face_w * 0.52)) ** 2 - ((yy - height / 2) / (face_w * 0.62)) ** 2,
        0,
        1,
    ).astype(np.float32)
    mask = np.dstack([mask, mask])
    reference = retouch_layer_reference(stored, mask, face_w, 0.5, 0.7)[0]
    current = retouch_layer(stored, mask, face_w, 0.5, 0.7)[0]
    delta = np.abs(reference.astype(np.int16) - current.astype(np.int16))
    assert delta.max() <= 1
    assert np.percentile(delta, 99.9) == 0


def test_protect_beard_keeps_the_lower_face_out_of_tone_evening():
    img = _face()
    lm = _landmarks()
    free = skin_mask(img, lm, None, None)
    kept = skin_mask(img, lm, None, None, protect_beard=True)
    chin = (round(SIZE / 2 + 10 + 0.5 * FW), round(SIZE / 2))
    assert free[chin][0] > 0.3 and kept[chin][0] < 0.05
    bx, by = _cheek()
    assert kept[round(by - 0.15 * FW), round(bx)][0] > 0.5  # upper cheek unaffected


def test_mask_follows_the_previous_frame_half_way():
    img = _face()
    lm = _landmarks()
    cur = skin_mask(img, lm, None, None)
    prev = np.zeros_like(cur)
    eased = skin_mask(img, lm, None, prev)
    half = 0.5 * cur
    half[half < 1.0 / 512] = 0  # the floor holds after the blend too
    assert np.allclose(eased, half, atol=1e-6)


def test_mask_floor_applies_after_the_temporal_blend():
    """Half of a faint previous mask is below the floor: zero again, so the far area is exactly untouched."""
    img = _face()
    lm = _landmarks()
    prev = np.full((SIZE, SIZE, 2), 1.5 / 512, np.float32)
    eased = skin_mask(img, lm, None, prev)
    assert eased[2, 2, 0] == 0 and eased[2, 2, 1] == 0 and eased[SIZE - 2, 2, 0] == 0
    assert (eased[eased > 0] >= 1.0 / 512).all()


def _layers(carry: float, n: int = 8) -> list[np.ndarray]:
    from rushes.picture.skin import retouch_layer

    lm = _landmarks()
    m = skin_mask(_face(seed=0), lm, None, None)
    state, out = None, []
    for i in range(n):
        _, layer, box, state = retouch_layer(_face(seed=i, texture=6.0), m, FW, 1.0, 0.7, prev=state, carry=carry)
        out.append(layer)
    return out


def test_carried_change_layer_calms_frame_to_frame_shimmer():
    """The change layer is blended with the previous frame's (as the mask is): grain-driven flicker of the evening
    drops, and the frames where the mask is 0 are still exact."""

    def shimmer(layers: list[np.ndarray]) -> float:
        return float(np.mean([np.abs(b - a).mean() for a, b in zip(layers, layers[1:], strict=False)]))

    raw, carried = shimmer(_layers(0.0)), shimmer(_layers(0.5))
    assert carried < 0.75 * raw
    from rushes.picture.skin import retouch_layer

    lm = _landmarks()
    m = skin_mask(_face(), lm, None, None)
    _, _, _, state = retouch_layer(_face(seed=1), m, FW, 1.0, 0.7)
    out, _, _, _ = retouch_layer(_face(seed=2), m, FW, 1.0, 0.7, prev=state, carry=0.5)
    zero = m.max(-1) == 0
    assert np.array_equal(out[zero], _face(seed=2)[zero])


# ------------------------------------------------------------------------------------------------- colour
@ffmpeg_only
def test_color_conversion_roundtrip_error_small(tmp_path):
    """yuv -> rgb -> yuv -> rgb with the accurate flags stays within 0.1 level on natural (smooth) content; swscale's
    default rounding shifts it by more than a level (the predecessor's darkening)."""
    W, H = 320, 180
    src = tmp_path / "s.mkv"
    graph = f"nullsrc=s={W}x{H}:r=30,geq=lum='40+X/2':cb='100+Y/4':cr='150-X/8'"
    _ff("-f", "lavfi", "-i", graph, "-frames:v", 3, "-pix_fmt", "yuv420p", "-c:v", "ffv1", src)
    assert "accurate_rnd" in SWS_FLAGS and "full_chroma_int" in SWS_FLAGS and "full_chroma_inp" in SWS_FLAGS

    def dec(f: Path, vf: str) -> np.ndarray:
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", f, "-vf", vf, "-f", "rawvideo", "-"], capture_output=True, check=True
        ).stdout
        return np.frombuffer(raw, np.uint8).astype(np.float64)

    def enc(rgb: np.ndarray, vf: str, dst: Path) -> None:
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30"]
        subprocess.run([*cmd, "-i", "-", "-vf", vf, "-c:v", "ffv1", dst], input=rgb.astype(np.uint8).tobytes(), check=True)

    r1 = dec(src, rgb_in_filter("bt709", "tv", "rgb24"))
    enc(r1, rgb_out_filter("bt709", "tv", "yuv420p"), tmp_path / "o.mkv")
    r2 = dec(tmp_path / "o.mkv", rgb_in_filter("bt709", "tv", "rgb24"))
    assert np.abs(r2 - r1).mean() < 0.1
    naive = lambda vf: vf.replace(f"flags={SWS_FLAGS}", "flags=bicubic")  # noqa: E731
    enc(r1, naive(rgb_out_filter("bt709", "tv", "yuv420p")), tmp_path / "n.mkv")
    r3 = dec(tmp_path / "n.mkv", naive(rgb_in_filter("bt709", "tv", "rgb24")))
    assert np.abs(r3 - r1).mean() > 0.5


# ------------------------------------------------------------------------------------------------- the stage
FPS = 30.0


def _ff(*args) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True, capture_output=True)


def _face_clip(path: Path, n: int, blank_from: int | None = None) -> Path:
    """n frames of the synthetic face (fresh pore noise per frame, as a camera's), lossless; from ``blank_from`` on an
    empty grey picture (nobody in front of the camera)."""
    blank = np.full((SIZE, SIZE, 3), 90, np.uint8)
    frames = b"".join((_face(seed=i) if blank_from is None or i < blank_from else blank).tobytes() for i in range(n))
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE}x{SIZE}", "-r", "30"]
    cmd += ["-i", "-", "-vf", rgb_out_filter("bt709", "tv", "yuv420p"), "-c:v", "ffv1", "-colorspace", "bt709", str(path)]
    subprocess.run(cmd, input=frames, check=True, capture_output=True)
    return path


class FakeLandmarker:
    """The synthetic face's mesh on every frame (scaled to the frame it is given)."""

    calls = 0

    def detect(self, rgb: np.ndarray, ts_ms: int) -> np.ndarray | None:
        FakeLandmarker.calls += 1
        if rgb[rgb.shape[0] // 2, rgb.shape[1] // 2].mean() < 100:  # the grey of an empty picture: nobody there
            return None
        return _landmarks() * (rgb.shape[1] / SIZE)

    def close(self) -> None:
        pass


def _ctx(ctx_factory, main: Path, duration: float, spans, present=lambda t: True, **values):  # noqa: ANN001
    from rushes.stages.cut import timeline

    vals = {"skin.enabled": True, "skin.strength": 0.5, "skin.redness": 0.7, "skin.protect_beard": False}
    ctx = ctx_factory(**{**vals, "stages.skip": [], **values})
    ing = {"main": str(main), "cam": None, "audio_file": None, "duration": duration, "width": SIZE, "height": SIZE}
    ing |= {"fps": FPS, "codec": "ffv1", "rotation": 0, "audio_streams": 0, "offsets": {}, "warnings": []}
    write_artifact(ctx.w("ingest.json"), "ingest", ing)
    pieces = [{"src0": a, "src1": b, "sids": [i]} for i, (a, b) in enumerate(spans)]
    runtime = timeline(pieces, FPS)
    edl = {"engine": "words", "fps": FPS, "out_fps": FPS, "source": str(main), "pieces": pieces, "runtime": runtime}
    edl |= {"source_duration": duration, "cut_sentences": [], "kept_sentences": list(range(len(spans))), "chapters": []}
    edl |= {"reject": [], "warnings": []}
    write_artifact(ctx.w("edl.json"), "edl", edl)
    box = [0.25, 0.2, 0.5, 0.6]
    faces = [
        {"t": round(i / 5, 4), "box": box if present(i / 5) else None, "score": 0.9 if present(i / 5) else None}
        | {"yaw": 0.0, "pitch": 0.0, "frontal": present(i / 5), "n": int(present(i / 5))}
        for i in range(int(duration * 5))
    ]
    for f in faces:
        if f["box"] is None:
            f["yaw"] = f["pitch"] = None
    have = [f for f in faces if f["box"]]
    rush = {"rush": main.name, "offset": 0.0, "samples": len(faces), "size": [SIZE, SIZE], "face_engine": "face/fake"}
    rush |= {"face_reason": None, "faces": faces, "scenes": [], "activity": []}
    rush["face_stats"] = {
        "samples": len(faces),
        "found": len(have) / len(faces),
        "present": len(have) / len(faces),
        "median_box": box if have else None,
        "jitter": 0.0 if have else None,
    }
    rush["frontal"] = {"share": len(have) / len(faces), "of_faces": 1.0 if have else 0.0, "yaw_max": 0.35, "pitch_max": 0.5}
    write_artifact(ctx.w("analysis.json"), "analysis", {"fps": 5.0, "width": SIZE, "rushes": {"main": rush}})
    return ctx, edl


@pytest.fixture
def fake_models(monkeypatch):
    import rushes.stages.skin as mod

    FakeLandmarker.calls = 0
    monkeypatch.setattr(mod, "open_models", lambda ctx: (FakeLandmarker, None, {"landmarker": "fake", "segmenter": None}))


@pytest.fixture(autouse=True)
def user_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("RUSHES_CACHE", str(tmp_path / "usercache"))


def test_stage_is_registered_before_bokeh_in_the_picture_layer():
    assert LAYERS["skin"] == "picture"
    assert STAGE_NAMES.index("matte") < STAGE_NAMES.index("skin") < STAGE_NAMES.index("render")
    assert MEZZANINE_STAGES.index("skin") < MEZZANINE_STAGES.index("bokeh")
    s = load_stages()["skin"]
    assert "skin" in s.reads and s.outputs == ["work/skin.json"]


@ffmpeg_only
def test_skin_disabled_writes_an_empty_record(ctx_factory, tmp_path, fake_models):
    main = _face_clip(tmp_path / "take.mkv", 12)
    ctx, _ = _ctx(ctx_factory, main, 0.4, [(0.0, 0.4)], **{"skin.enabled": False})
    assert run_stage(ctx, load_stages()["skin"])
    doc = read_artifact(ctx.w("skin.json"), "skin")
    assert doc["pieces"] == {} and doc["reason"] == "skin.enabled = false"
    assert FakeLandmarker.calls == 0 and not ctx.w("mezz.json").exists()


@ffmpeg_only
def test_skin_skips_pieces_without_face(ctx_factory, tmp_path, fake_models):
    """Review focus 2: a piece where the camera shows nobody passes through with a reason; the stage never fails."""
    main = _face_clip(tmp_path / "take.mkv", 30)
    ctx, edl = _ctx(ctx_factory, main, 1.0, [(0.0, 0.4), (0.6, 1.0)], present=lambda t: t < 0.5)
    assert run_stage(ctx, load_stages()["skin"])
    doc = read_artifact(ctx.w("skin.json"), "skin")
    assert "skipped" not in doc["pieces"]["0000"] and "no face" in doc["pieces"]["0001"]["skipped"]
    man = read_artifact(ctx.w("mezz.json"), "mezz")
    assert man["writer"] == "skin" and "no face" in man["pieces"]["0001"]["skipped"]
    assert (ctx.w("mezz") / "0000.mkv").exists() and not (ctx.w("mezz") / "0001.mkv").exists()


@ffmpeg_only
def test_skin_stage_writes_exact_frames_and_gates(ctx_factory, tmp_path, fake_models):
    from rushes.stages.skin import skin_gates

    main = _face_clip(tmp_path / "take.mkv", 30)
    ctx, edl = _ctx(ctx_factory, main, 1.0, [(0.1, 0.5), (0.6, 0.9)])
    assert run_stage(ctx, load_stages()["skin"])
    doc = read_artifact(ctx.w("skin.json"), "skin")
    assert doc["role"] == "main"  # a single-camera talking head keeps the original main-rush behavior
    for k, p in enumerate(from_dicts(edl["pieces"], FPS)):
        rec = doc["pieces"][f"{k:04d}"]
        f = ctx.w("mezz") / f"{k:04d}.mkv"
        assert count_frames(f) == p.frames == rec["frames"]
        assert count_frames(ctx.w("skin") / f"{k:04d}.mkv") == p.frames
        assert rec["face_frames"] == p.frames
        assert 0 < rec["change_mean"] <= 1.0 / 255 and rec["texture"] >= 0.98
        assert rec["shimmer"] <= 0.25 / 255 and rec["outside_changed"] == 0
    g, info = skin_gates(doc)
    assert g == {"skin_change_mean": True, "skin_texture": True, "skin_shimmer": True, "skin_outside": True}
    assert info["skin"]["pieces"] == 2

    # the corner of the picture (never skin) is the source's, within the colour round trip
    def first(f: Path) -> np.ndarray:
        raw = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                f,
                "-vf",
                rgb_in_filter("bt709", "tv", "rgb24"),
                "-frames:v",
                "1",
                "-f",
                "rawvideo",
                "-",
            ],
            capture_output=True,
            check=True,
        ).stdout
        return np.frombuffer(raw, np.uint8).reshape(SIZE, SIZE, 3).astype(np.float64)

    a = first(ctx.w("mezz") / "0001.mkv")
    src = tmp_path / "src.mkv"
    _ff("-i", main, "-vf", "trim=start_frame=18:end_frame=19", "-c:v", "ffv1", src)
    b = first(src)
    assert np.abs(a[:40, :40] - b[:40, :40]).mean() < 0.1
    state = json.loads((ctx.outdir / "state.json").read_text())["stages"]["skin"]
    assert state["status"] == "done"


@ffmpeg_only
def test_screen_camera_skin_retouches_cam_and_leaves_main_mezzanine_alone(ctx_factory, tmp_path, fake_models):
    from rushes.engines.matte import write_alpha

    screen = _face_clip(tmp_path / "screen.mkv", 12, blank_from=0)
    cam = _face_clip(tmp_path / "cam.mkv", 12)
    ctx, edl = _ctx(
        ctx_factory,
        screen,
        0.4,
        [(0.0, 0.4)],
        **{"skin.strength": 0.35, "skin.protect_beard": True},
    )
    ing = read_artifact(ctx.w("ingest.json"), "ingest")
    ing["cam"] = str(cam)
    write_artifact(ctx.w("ingest.json"), "ingest", ing)
    analysis = read_artifact(ctx.w("analysis.json"), "analysis")
    analysis["rushes"]["cam"] = analysis["rushes"]["main"] | {"rush": cam.name}
    write_artifact(ctx.w("analysis.json"), "analysis", analysis)
    p = from_dicts(edl["pieces"], FPS)[0]
    ctx.w("matte").mkdir(parents=True)
    write_alpha(ctx.w("matte") / "0000.mkv", [np.ones((SIZE, SIZE), np.float32)] * p.frames, (SIZE, SIZE), FPS)
    mrec = {"engine": "matte/fake", "backend": "cpu", "fps": FPS, "frames": p.frames, "src": [0, p.frames]}
    mrec |= {"stability": 0.0, "area": 1.0}
    matte = {
        "rush": cam.name,
        "role": "cam",
        "engine": "matte/fake",
        "reason": None,
        "face_track": True,
        "pieces": {"0000": mrec},
    }
    write_artifact(ctx.w("matte.json"), "matte", matte)

    assert run_stage(ctx, load_stages()["skin"])
    doc = read_artifact(ctx.w("skin.json"), "skin")
    assert doc["role"] == "cam" and doc["rush"] == cam.name
    assert doc["params"] == {"strength": 0.35, "redness": 0.7, "protect_beard": True}
    assert doc["pieces"]["0000"]["matte"] is True
    assert count_frames(ctx.w("skin") / "cam" / "0000.mkv") == p.frames
    assert not (ctx.w("skin") / "0000.mkv").exists()
    man = read_artifact(ctx.w("mezz.json"), "mezz")
    assert "camera rush" in man["pieces"]["0000"]["skipped"] and not (ctx.w("mezz") / "0000.mkv").exists()


def test_skin_gates_fail_on_a_bad_piece():
    from rushes.stages.skin import skin_gates

    ok = {"frames": 10, "face_frames": 10, "change_mean": 0.002, "texture": 1.0, "shimmer": 0.0004, "outside_changed": 0}
    doc = {"pieces": {"0000": ok, "0001": ok | {"texture": 0.9, "shimmer": 0.01}, "0002": {"frames": 5, "skipped": "x"}}}
    g, info = skin_gates(doc)
    assert g == {"skin_change_mean": True, "skin_texture": False, "skin_shimmer": False, "skin_outside": True}
    assert info["skin"]["failing"] == ["0001"]
    assert skin_gates({"pieces": {"0000": {"frames": 5, "skipped": "x"}}}) == ({}, {})
    # the change limit is stated at the default strength (0.5) and scales above it; the shimmer limit is absolute
    loud = {"pieces": {"0000": ok | {"change_mean": 1.6 / 255, "shimmer": 0.4 / 255}}}
    assert not skin_gates(loud)[0]["skin_shimmer"] and not skin_gates(loud)[0]["skin_change_mean"]
    at_full = skin_gates(loud | {"params": {"strength": 1.0, "redness": 0.7, "protect_beard": False}})
    assert at_full[0]["skin_change_mean"] and not at_full[0]["skin_shimmer"]
    assert at_full[1]["skin"]["limits"]["shimmer"] == 0.25 / 255
    # a lossy mezzanine (ProRes) cannot be compared byte for byte: recorded as None, not a failure
    assert skin_gates({"pieces": {"0000": ok | {"outside_changed": None}}})[0]["skin_outside"]
    assert not skin_gates({"pieces": {"0000": ok | {"outside_changed": 3}}})[0]["skin_outside"]


def _yuv(f: Path, first: int, n: int) -> np.ndarray:
    """Frames ``[first, first + n)`` of ``f`` as raw yuv420p bytes, (n, SIZE * SIZE * 3 // 2) uint8."""
    vf = f"trim=start_frame={first}:end_frame={first + n},setpts=PTS-STARTPTS"
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", f, "-vf", vf, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(n, SIZE * SIZE * 3 // 2)


@ffmpeg_only
def test_written_piece_is_source_bytes_outside_the_mask(ctx_factory, tmp_path, fake_models):
    """The delivered file, decoded, is byte-identical to the source decode wherever the (grown) mask is 0: luma
    outside the reach of the mask, chroma in every 2x2 cell entirely outside it."""
    from rushes.picture.skin import FEATHER, OVAL_GROW

    main = _face_clip(tmp_path / "take.mkv", 30)
    ctx, _ = _ctx(ctx_factory, main, 1.0, [(0.6, 0.9)])
    assert run_stage(ctx, load_stages()["skin"])
    rec = read_artifact(ctx.w("skin.json"), "skin")["pieces"]["0000"]
    assert rec["outside_changed"] == 0
    out, src = _yuv(ctx.w("skin") / "0000.mkv", 0, 9), _yuv(main, 18, 9)
    g = (OVAL_GROW + 3 * FEATHER) * FW + 2  # the farthest the mask reaches past the face oval
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    reach = ((xx - SIZE / 2) / (FW / 2 + g)) ** 2 + ((yy - SIZE / 2 - 10) / (FW * 0.65 + g)) ** 2 <= 1
    cells = reach.reshape(SIZE // 2, 2, SIZE // 2, 2).any((1, 3))
    n = SIZE * SIZE
    for a, b in zip(out, src, strict=True):
        assert np.array_equal(a[:n].reshape(SIZE, SIZE)[~reach], b[:n].reshape(SIZE, SIZE)[~reach])
        for c in range(2):
            pa = a[n + c * n // 4 : n + (c + 1) * n // 4].reshape(SIZE // 2, SIZE // 2)
            pb = b[n + c * n // 4 : n + (c + 1) * n // 4].reshape(SIZE // 2, SIZE // 2)
            assert np.array_equal(pa[~cells], pb[~cells])
    assert (out != src).any()  # the face itself was retouched


class DriftingLandmarker(FakeLandmarker):
    """A tracker with memory: its answer drifts with the frames it has seen since it was created."""

    def __init__(self):
        self.seen = 0

    def detect(self, rgb: np.ndarray, ts_ms: int) -> np.ndarray | None:
        self.seen += 1
        return _landmarks(cx=SIZE / 2 + 0.4 * self.seen) * (rgb.shape[1] / SIZE)


@ffmpeg_only
def test_piece_pixels_do_not_depend_on_earlier_pieces(ctx_factory, tmp_path, monkeypatch):
    """Landmark tracking starts fresh for every piece, so a piece retouched alone equals the same piece retouched
    after another one (the range cache key cannot see what ran before)."""
    import shutil

    import rushes.stages.skin as mod

    monkeypatch.setattr(mod, "open_models", lambda ctx: (DriftingLandmarker, None, {"landmarker": "drift", "segmenter": None}))
    main = _face_clip(tmp_path / "take.mkv", 30)
    ctx, _ = _ctx(ctx_factory, main, 1.0, [(0.1, 0.5), (0.6, 0.9)])
    assert run_stage(ctx, load_stages()["skin"])
    after = _yuv(ctx.w("skin") / "0001.mkv", 0, 9)
    shutil.rmtree(ctx.outdir)
    monkeypatch.setenv("RUSHES_CACHE", str(tmp_path / "usercache2"))
    ctx, _ = _ctx(ctx_factory, main, 1.0, [(0.6, 0.9)])
    assert run_stage(ctx, load_stages()["skin"])
    alone = _yuv(ctx.w("skin") / "0000.mkv", 0, 9)
    assert np.array_equal(after, alone)


@ffmpeg_only
def test_pooled_skin_stage_is_bit_identical_to_one_worker(ctx_factory, tmp_path, fake_models, monkeypatch):
    """The frame pool changes scheduling only: ordered carry, splice and encode preserve every stored sample."""
    import shutil

    main = _face_clip(tmp_path / "take.mkv", 12)
    monkeypatch.setenv("RUSHES_FRAME_THREADS", "1")
    ctx, _ = _ctx(ctx_factory, main, 0.4, [(0.0, 0.4)])
    assert run_stage(ctx, load_stages()["skin"])
    serial = _yuv(ctx.w("skin") / "0000.mkv", 0, 12)

    shutil.rmtree(ctx.outdir)
    monkeypatch.setenv("RUSHES_CACHE", str(tmp_path / "pooled-cache"))
    monkeypatch.setenv("RUSHES_FRAME_THREADS", "4")
    ctx, _ = _ctx(ctx_factory, main, 0.4, [(0.0, 0.4)])
    assert run_stage(ctx, load_stages()["skin"])
    pooled = _yuv(ctx.w("skin") / "0000.mkv", 0, 12)
    assert np.array_equal(pooled, serial)


@ffmpeg_only
def test_second_run_serves_every_piece_from_the_range_cache(ctx_factory, tmp_path, fake_models):
    """Retouched pieces and pieces where the landmarker found no face are both cached: a forced re-run reads no
    frame through the landmarker and records the same pieces."""
    main = _face_clip(tmp_path / "take.mkv", 30, blank_from=15)
    ctx, _ = _ctx(ctx_factory, main, 1.0, [(0.1, 0.4), (0.6, 0.9)])
    st = load_stages()["skin"]
    assert run_stage(ctx, st)
    first = read_artifact(ctx.w("skin.json"), "skin")["pieces"]
    assert "skipped" not in first["0000"] and "no face landmarks" in first["0001"]["skipped"]
    calls = FakeLandmarker.calls
    assert calls > 0
    assert run_stage(ctx, st, force=True)
    assert FakeLandmarker.calls == calls
    assert read_artifact(ctx.w("skin.json"), "skin")["pieces"] == first
    assert (ctx.w("skin") / "0000.mkv").exists() and not (ctx.w("skin") / "0001.mkv").exists()


# ------------------------------------------------------------------------------------------------- shimmer meter
def _smooth_layer(seed: int = 3, amp: float = 8.0) -> np.ndarray:
    """A face-attached change layer: smooth, a few levels, like the evening's (frame units, 3 channels)."""
    from scipy import ndimage as ndi

    rng = np.random.default_rng(seed)
    f = ndi.gaussian_filter(rng.normal(0, 1, (SIZE, SIZE, 3)), (6, 6, 0))
    return (amp * f / np.abs(f).max()).astype(np.float32)


def _meter_run(shifts: list[tuple[float, float]], flicker: float = 0.0) -> dict:
    """The skin meter on frames whose change layer moves with the face by ``shifts`` (sub-pixel), plus optional
    per-frame random flicker of ``flicker`` levels (real temporal instability)."""
    from scipy import ndimage as ndi

    from rushes.stages.skin import _Meter

    base, lm = _smooth_layer(), _landmarks()
    mask = np.zeros((SIZE, SIZE, 2), np.float32)
    mask[40:200, 50:190] = 1
    rng = np.random.default_rng(7)
    meter = _Meter(255.0)
    frame = np.full((SIZE, SIZE, 3), 128, np.uint8)
    for dx, dy in shifts:
        layer = ndi.shift(base, (dy, dx, 0), order=1, mode="nearest")
        if flicker:
            layer = layer + rng.normal(0, flicker, layer.shape).astype(np.float32)
        meter.add(frame, frame, mask, layer, (0, 0, SIZE, SIZE), lm + np.float32([dx, dy]))
    return meter.result()


def test_shimmer_is_measured_motion_compensated():
    """A change layer that only moves with the face (sub-pixel steps) is stable: compensated shimmer well under the
    limit, while the fixed-position number (kept as ``shimmer_static``) is not."""
    shifts = [(1.37 * i, 0.61 * i) for i in range(8)]
    r = _meter_run(shifts)
    assert r["shimmer"] < 0.25 / 255 / 4
    assert r["shimmer_static"] > 0.25 / 255


def test_real_flicker_still_fails_the_compensated_gate():
    from rushes.stages.skin import skin_gates

    shifts = [(1.37 * i, 0.61 * i) for i in range(8)]
    r = _meter_run(shifts, flicker=0.6)
    assert r["shimmer"] > 0.25 / 255
    ok = {"frames": 8, "face_frames": 8, "change_mean": 0.002, "texture": 1.0, "outside_changed": 0}
    g, info = skin_gates({"pieces": {"0000": ok | r}})
    assert not g["skin_shimmer"] and info["skin"]["worst_shimmer_static"] == r["shimmer_static"]


def test_strength_is_capped_where_the_shimmer_gate_holds():
    """skin.strength stops at 0.8: on the NASA interview, compensated shimmer is 0.221/255 at 0.8, 0.249/255 at 0.9
    (no margin) and 0.276/255 at 1.0, against the absolute 0.25/255 limit."""
    from rushes.schema import json_schema
    from rushes.stages.skin import STRENGTH_MAX

    props = json_schema()["properties"]["skin"]["properties"]["strength"]
    assert STRENGTH_MAX == 0.8 and props["maximum"] == STRENGTH_MAX


def _disc_matte(ctx, edl) -> None:  # noqa: ANN001
    """A subject matte (a disc over the synthetic face) for every piece, as the matte stage records it."""
    from rushes.engines.matte import write_alpha
    from rushes.range_cache import piece_range

    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    disc = (((xx - SIZE / 2) ** 2 + (yy - SIZE / 2 - 10) ** 2) <= (FW * 0.6) ** 2).astype(np.float64)
    ctx.w("matte").mkdir(parents=True, exist_ok=True)
    recs = {}
    for k, p in enumerate(from_dicts(edl["pieces"], FPS)):
        s0, s1 = piece_range(p, FPS, FPS)
        write_alpha(ctx.w("matte") / f"{k:04d}.mkv", (disc for _ in range(s0, s1)), (SIZE, SIZE), FPS)
        recs[f"{k:04d}"] = {"engine": "matte/fake", "backend": "cpu", "fps": FPS, "frames": p.frames, "src": [s0, s1]}
        recs[f"{k:04d}"] |= {"stability": 0.0, "area": float(disc.mean())}
    doc = {"rush": Path(edl["source"]).name, "role": "main", "engine": "matte/fake", "reason": None, "face_track": True}
    write_artifact(ctx.w("matte.json"), "matte", doc | {"pieces": recs})


FINISH = {"matte.enabled": True, "bokeh.enabled": True, "bokeh.strength": 0.8, "bokeh.keep_sharp": 0.1}
FINISH |= {"bokeh.grain": False, "bokeh.face_sharpen": 0.0, "depth.engine": "depth/flat", "hardware.remote": "off"}


@ffmpeg_only
def test_matte_skin_and_bokeh_compose_into_one_mezzanine(ctx_factory, tmp_path, fake_models):
    """All three finishes on (the presenter setup): skin retouches, bokeh blurs skin's output (not the raw rush), and
    only bokeh, the last enabled pixel stage, owns work/mezz; the render resolves every piece from it."""
    from rushes import mezzanine
    from rushes.pipeline import mezzanine_writer

    main = _face_clip(tmp_path / "take.mkv", 30)
    ctx, edl = _ctx(ctx_factory, main, 1.0, [(0.1, 0.5), (0.6, 0.9)], **FINISH)
    _disc_matte(ctx, edl)
    assert mezzanine_writer(ctx) == "bokeh"
    assert run_stage(ctx, load_stages()["skin"])
    assert not ctx.w("mezz.json").exists()  # skin is not the writer: it leaves the mezzanine to bokeh
    skin_doc = read_artifact(ctx.w("skin.json"), "skin")
    assert all("skipped" not in r for r in skin_doc["pieces"].values())
    assert run_stage(ctx, load_stages()["bokeh"])
    bokeh_doc = read_artifact(ctx.w("bokeh.json"), "bokeh")
    assert [r["base"] for r in bokeh_doc["pieces"].values()] == ["skin", "skin"]
    man = read_artifact(ctx.w("mezz.json"), "mezz")
    assert man["writer"] == "bokeh" and set(man["pieces"]) == {"0000", "0001"}
    placed = from_dicts(edl["pieces"], FPS)
    files = mezzanine.resolve(ctx, "bokeh", placed, FPS)
    assert sorted(files) == [0, 1]
    for k, p in enumerate(placed):
        assert count_frames(files[k]) == p.frames
        y_out = _yuv(files[k], 0, 1)[0][: SIZE * SIZE].reshape(SIZE, SIZE).astype(float)
        y_skin = _yuv(ctx.w("skin") / f"{k:04d}.mkv", 0, 1)[0][: SIZE * SIZE].reshape(SIZE, SIZE).astype(float)
        face = (slice(SIZE // 2 - 10 + 10, SIZE // 2 + 10 + 10), slice(SIZE // 2 - 10, SIZE // 2 + 10))
        assert np.abs(y_out[face] - y_skin[face]).mean() < 2  # the face inside the matte keeps skin's retouch
    # a re-run of skin with all three on still leaves bokeh's mezzanine alone
    assert run_stage(ctx, load_stages()["skin"], force=True)
    assert read_artifact(ctx.w("mezz.json"), "mezz")["writer"] == "bokeh"


@ffmpeg_only
def test_skin_without_its_model_passes_through_and_the_chain_still_renders(ctx_factory, tmp_path, monkeypatch):
    """A default-on skin whose landmarker is not downloaded never stops a hands-off run: every piece passes through
    with the reason and the fix, and bokeh still owns the mezzanine (blurring the source)."""
    import rushes.stages.skin as mod
    from rushes.pipeline import StageFailed

    def missing(ctx):  # noqa: ANN001, ANN202
        raise StageFailed("skin needs the mediapipe-face-landmarker model", fix="rushes models fetch mediapipe-face-landmarker")

    monkeypatch.setattr(mod, "open_models", missing)
    main = _face_clip(tmp_path / "take.mkv", 30)
    ctx, edl = _ctx(ctx_factory, main, 1.0, [(0.1, 0.5), (0.6, 0.9)], **FINISH)
    _disc_matte(ctx, edl)
    assert run_stage(ctx, load_stages()["skin"])
    doc = read_artifact(ctx.w("skin.json"), "skin")
    assert all("skin unavailable" in r["skipped"] for r in doc["pieces"].values())
    assert run_stage(ctx, load_stages()["bokeh"])
    assert [r["base"] for r in read_artifact(ctx.w("bokeh.json"), "bokeh")["pieces"].values()] == ["source", "source"]
    assert read_artifact(ctx.w("mezz.json"), "mezz")["writer"] == "bokeh"


@ffmpeg_only
def test_screen_camera_with_matte_skin_and_bokeh(ctx_factory, tmp_path, fake_models):
    """The presenter setup on a screen recording: cam skin, cam matte (the cutout card) and full-frame camera bokeh.
    The card keeps skin's unblurred camera; the full-frame body gets bokeh over skin; the screen's mezzanine is bokeh's
    and leaves every main piece unchanged."""
    from types import SimpleNamespace

    from rushes.stages.bokeh import bokeh_piece
    from rushes.stages.layout import cam_sources

    screen = _face_clip(tmp_path / "screen.mkv", 24, blank_from=0)
    cam = _face_clip(tmp_path / "cam.mkv", 24)
    ctx, edl = _ctx(ctx_factory, screen, 0.8, [(0.0, 0.3), (0.4, 0.7)], **FINISH | {"render.width": SIZE, "render.height": SIZE})
    ing = read_artifact(ctx.w("ingest.json"), "ingest")
    ing["cam"] = str(cam)
    write_artifact(ctx.w("ingest.json"), "ingest", ing)
    analysis = read_artifact(ctx.w("analysis.json"), "analysis")
    analysis["rushes"]["cam"] = analysis["rushes"]["main"] | {"rush": cam.name}
    write_artifact(ctx.w("analysis.json"), "analysis", analysis)
    _disc_matte(ctx, edl | {"source": str(cam)})
    matte = read_artifact(ctx.w("matte.json"), "matte")
    write_artifact(ctx.w("matte.json"), "matte", matte | {"role": "cam"})
    placed = from_dicts(edl["pieces"], FPS)
    p0 = placed[0]
    face = ctx.w("layout") / "face-0000.mkv"
    appearance = {"id": "layout:test", "key": [0], "f0": p0.f0, "f1": p0.f1, "out0": p0.out0, "out1": p0.out1}
    appearance |= {"src": p0.src0, "reason": "test", "body": [p0.f0, p0.f1], "clip": str(face)}
    write_artifact(
        ctx.w("layout.json"), "layout", {"reason": None, "timeline": [], "appearances": [appearance], "crop": [0, 0, SIZE, SIZE]}
    )

    assert run_stage(ctx, load_stages()["skin"])
    assert all("skipped" not in r for r in read_artifact(ctx.w("skin.json"), "skin")["pieces"].values())
    assert not ctx.w("mezz.json").exists()
    assert run_stage(ctx, load_stages()["bokeh"])
    doc = read_artifact(ctx.w("bokeh.json"), "bokeh")
    assert doc["role"] == "cam" and doc["pieces"]["0000"]["base"] == "skin"
    assert "not full frame" in doc["pieces"]["0001"]["skipped"]
    man = read_artifact(ctx.w("mezz.json"), "mezz")
    assert man["writer"] == "bokeh" and all("skipped" in p for p in man["pieces"].values())
    # full-frame body: bokeh over skin; the card span (piece 1): skin's camera, unblurred
    col = SimpleNamespace(matrix="bt709", src_range="tv")
    body = cam_sources([(p, cam, 0.0) for p in placed], p0.f0, p0.f1, FPS, cam, 0.0, col, ctx=ctx, prefer="bokeh")
    card = cam_sources([(p, cam, 0.0) for p in placed], placed[1].f0, placed[1].f1, FPS, cam, 0.0, col, ctx=ctx, prefer="skin")
    assert Path(body[0]["path"]) == bokeh_piece(ctx, "cam", "0000")
    assert Path(card[0]["path"]) == ctx.w("skin") / "cam" / "0001.mkv"
    assert face.exists() and count_frames(face) == p0.frames
