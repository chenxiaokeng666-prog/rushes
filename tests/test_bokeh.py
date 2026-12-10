"""bokeh: clean-plate layered background blur with edge decontamination (DESIGN 10.8, ADR 0009, ADR 0010)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rushes.artifacts import read_artifact, write_artifact
from rushes.engines.matte import write_alpha
from rushes.engines.testing import engine_contract
from rushes.media import count_frames
from rushes.pipeline import LAYERS, MEZZANINE_STAGES, STAGE_NAMES, load_stages, run_stage
from rushes.timeline import from_dicts

from .conftest import has_ffmpeg

ffmpeg_only = pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
W, H = 160, 96
FPS = 30.0
RED = np.array([210.0, 40.0, 40.0])
R = 18.0  # subject disc radius (px)


# ------------------------------------------------------------------------------------------------- synthetic scene
def _background(seed: int = 0) -> np.ndarray:
    """A grey scene with fine texture (high frequencies the blur must remove), float 0..255."""
    rng = np.random.default_rng(1000 + seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    check = 30.0 * (((xx // 3) + (yy // 3)) % 2)  # 3 px checker: pure high frequency
    img = 100.0 + check[..., None] + rng.normal(0, 2.0, (H, W, 1))  # camera noise, fresh per frame
    return np.repeat(img, 3, axis=2)


def _disc_alpha(cx: float, cy: float, r: float = R) -> np.ndarray:
    """Exact soft alpha of a disc: 1 inside, a 1.5 px linear ramp at the edge, 0 outside."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    d = np.hypot(xx - cx, yy - cy)
    return np.clip((r - d) / 1.5 + 0.5, 0.0, 1.0)


def _centre(i: int) -> tuple[float, float]:
    """The subject drifts left to right (so the background behind it is seen on other frames)."""
    return 40.0 + 2.5 * i, H / 2


def _frame(i: int) -> tuple[np.ndarray, np.ndarray]:
    a = _disc_alpha(*_centre(i))
    img = a[..., None] * RED + (1 - a[..., None]) * _background(i)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8), a


def _clip(path: Path, n: int) -> Path:
    from rushes.picture.skin import rgb_out_filter

    frames = b"".join(_frame(i)[0].tobytes() for i in range(n))
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30"]
    cmd += ["-i", "-", "-vf", rgb_out_filter("bt709", "tv", "yuv420p"), "-c:v", "ffv1", "-colorspace", "bt709"]
    cmd += ["-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", str(path)]
    subprocess.run(cmd, input=frames, check=True, capture_output=True)
    return path


def _yuv(path: Path, n: int, start: int = 0) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The stored yuv420p planes of frames [start, start + n) of a file, untouched by any conversion."""
    vf = f"trim=start_frame={start}:end_frame={start + n},setpts=PTS-STARTPTS"
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            vf,
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    size = W * H * 3 // 2
    out = []
    for k in range(len(raw) // size):
        b = np.frombuffer(raw[k * size : (k + 1) * size], np.uint8)
        y = b[: W * H].reshape(H, W)
        u = b[W * H : W * H + W * H // 4].reshape(H // 2, W // 2)
        v = b[W * H + W * H // 4 :].reshape(H // 2, W // 2)
        out.append((y, u, v))
    return out


def _ctx(ctx_factory, main: Path, duration: float, spans, *, face=lambda t: True, matte=True, skin=None, **values):  # noqa: ANN001
    """A run folder with ingest, edl, analysis (face track per ``face``), matte (exact disc alphas per piece) and,
    with ``skin`` (a callable piece index -> clip path or None), a skin record and its piece files."""
    from rushes.range_cache import piece_range
    from rushes.stages.cut import timeline

    vals = {"bokeh.enabled": True, "bokeh.strength": 0.8, "bokeh.keep_sharp": 0.1, "bokeh.grain": True}
    vals |= {"bokeh.face_sharpen": 0.0, "depth.engine": "depth/flat", "skin.enabled": skin is not None}
    vals |= {"matte.enabled": matte, "hardware.remote": "off", "stages.skip": []}
    ctx = ctx_factory(**{**vals, **values})
    ing = {"main": str(main), "cam": None, "audio_file": None, "duration": duration, "width": W, "height": H}
    ing |= {"fps": FPS, "codec": "ffv1", "rotation": 0, "audio_streams": 0, "offsets": {}, "warnings": []}
    write_artifact(ctx.w("ingest.json"), "ingest", ing)
    pieces = [{"src0": a, "src1": b, "sids": [i]} for i, (a, b) in enumerate(spans)]
    runtime = timeline(pieces, FPS)
    edl = {"engine": "words", "fps": FPS, "out_fps": FPS, "source": str(main), "pieces": pieces, "runtime": runtime}
    edl |= {"source_duration": duration, "cut_sentences": [], "kept_sentences": list(range(len(spans))), "chapters": []}
    edl |= {"reject": [], "warnings": []}
    write_artifact(ctx.w("edl.json"), "edl", edl)
    box = [0.1, 0.2, 0.4, 0.6]
    faces = [
        {"t": round(i / 5, 4), "box": box if face(i / 5) else None, "score": 0.9 if face(i / 5) else None}
        | {"yaw": 0.0 if face(i / 5) else None, "pitch": 0.0 if face(i / 5) else None}
        | {"frontal": face(i / 5), "n": int(face(i / 5))}
        for i in range(int(duration * 5))
    ]
    have = [f for f in faces if f["box"]]
    rush = {"rush": main.name, "offset": 0.0, "samples": len(faces), "size": [W, H], "face_engine": "face/fake"}
    rush |= {"face_reason": None, "faces": faces, "scenes": [], "activity": []}
    rush["face_stats"] = {
        "samples": len(faces),
        "found": len(have) / len(faces),
        "present": len(have) / len(faces),
        "median_box": box if have else None,
        "jitter": 0.0 if have else None,
    }
    rush["frontal"] = {"share": len(have) / len(faces), "of_faces": 1.0, "yaw_max": 0.35, "pitch_max": 0.5}
    write_artifact(ctx.w("analysis.json"), "analysis", {"fps": 5.0, "width": W, "rushes": {"main": rush}})
    placed = from_dicts(edl["pieces"], FPS)
    if matte:
        recs = {}
        ctx.w("matte").mkdir(parents=True, exist_ok=True)
        for k, p in enumerate(placed):
            s0, s1 = piece_range(p, FPS, FPS)
            key = f"{k:04d}"
            if not any(face(t / FPS) for t in range(s0, s1)):
                recs[key] = {"engine": None, "backend": None, "fps": FPS, "frames": p.frames, "src": [s0, s1]}
                recs[key] |= {"stability": None, "area": None, "skipped": "no face in the face track"}
                continue
            write_alpha(ctx.w("matte") / f"{key}.mkv", (_frame(i)[1] for i in range(s0, s1)), (W, H), FPS)
            recs[key] = {"engine": "matte/fake", "backend": "cpu", "fps": FPS, "frames": p.frames, "src": [s0, s1]}
            recs[key] |= {"stability": 0.0, "area": 0.1}
        doc = {"rush": main.name, "role": "main", "engine": "matte/fake", "reason": None, "face_track": True, "pieces": recs}
    else:
        doc = {"rush": None, "role": None, "engine": None, "reason": "matte.enabled = false", "pieces": {}}
    write_artifact(ctx.w("matte.json"), "matte", doc)
    if skin is not None:
        recs = {}
        ctx.w("skin").mkdir(parents=True, exist_ok=True)
        for k, p in enumerate(placed):
            s0, s1 = piece_range(p, FPS, FPS)
            key = f"{k:04d}"
            src = skin(k)
            if src is None:
                recs[key] = {"frames": p.frames, "src": [s0, s1], "skipped": "no face"}
                continue
            _ff(
                "-i",
                src,
                "-vf",
                f"trim=start_frame={s0}:end_frame={s1},setpts=PTS-STARTPTS",
                "-c:v",
                "ffv1",
                ctx.w("skin") / f"{key}.mkv",
            )
            recs[key] = {"frames": p.frames, "src": [s0, s1], "face_frames": p.frames, "change_mean": 0.001}
            recs[key] |= {"texture": 1.0, "shimmer": 0.0, "outside_changed": 0}
        params = {"strength": 0.5, "redness": 0.7, "protect_beard": False}
        write_artifact(ctx.w("skin.json"), "skin", {"rush": main.name, "reason": None, "params": params, "pieces": recs})
    return ctx, edl


def _ff(*args) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True, capture_output=True)


@pytest.fixture(autouse=True)
def user_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("RUSHES_CACHE", str(tmp_path / "usercache"))


# ------------------------------------------------------------------------------------------------- picture units
def test_no_subject_colour_in_plate():
    """A red disc moving over grey: the clean plate holds no red within 3 px of the disc's edge on any frame (the
    subject never bleeds into the background); a disc that never moves is filled from around it, also without red."""
    from scipy import ndimage as ndi

    from rushes.picture.plate import clean_plate

    frames, alphas = zip(*(_frame(i) for i in range(24)))
    plate = clean_plate([f.astype(np.float32) for f in frames], list(alphas))
    assert plate.shape == (H, W, 3)
    redness = plate[..., 0] - plate[..., 1:].mean(-1)
    for a in alphas:
        on = a >= 0.5
        ring = ndi.binary_dilation(on, iterations=3) & ~ndi.binary_erosion(on, iterations=3)
        assert redness[ring].max() < 12.0  # grey background: R == G == B up to the texture and noise
    assert redness.max() < 12.0
    # never uncovered: push-pull fill from the surrounding background
    still = _frame(0)
    plate2 = clean_plate([still[0].astype(np.float32)] * 6, [still[1]] * 6)
    red2 = plate2[..., 0] - plate2[..., 1:].mean(-1)
    assert red2.max() < 12.0
    assert abs(float(plate2[still[1] >= 0.5].mean()) - 115.0) < 12.0  # filled with the scene's grey level


def test_background_high_frequency_drops():
    """The 3 px checker loses most of its high-frequency energy at the default strength, flat or with depth; a pixel
    at defocus 0 (in focus) keeps it."""
    from rushes.picture.bokeh import layered_blur

    plate = (_background()[..., :] / 255.0).astype(np.float32)

    def hf(img: np.ndarray) -> float:
        g = img.mean(-1)
        return float(
            np.abs(g - (np.roll(g, 1, 0) + np.roll(g, -1, 0) + np.roll(g, 1, 1) + np.roll(g, -1, 1)) / 4)[8:-8, 8:-8].mean()
        )

    max_coc = 0.8 * 0.0125 * W  # the default strength: 2.5 % of the width is the largest disc's diameter
    flat = layered_blur(plate, None, max_coc)
    assert flat.shape == plate.shape and flat.dtype == np.float32
    assert hf(flat) < 0.2 * hf(plate)
    assert abs(float(flat.mean()) - float(plate.mean())) < 0.02  # blur moves no brightness
    far = np.ones((H, W), np.float32)
    assert hf(layered_blur(plate, far, max_coc)) < 0.2 * hf(plate)
    focus = np.zeros((H, W), np.float32)
    assert np.allclose(layered_blur(plate, focus, max_coc), plate, atol=1e-4)  # defocus 0: sharp


def test_composite_identity_and_decontamination():
    """alpha 1 -> the frame exactly; alpha below 0.02 (a matte's faint floor) -> the blurred plate; from alpha 0.10 an
    edge pixel that saw a*F + (1-a)*B_old becomes a*F + (1-a)*B_new (no halo of the old background); in between a
    smoothstep, never a hard contour."""
    from rushes.picture.bokeh import composite

    rng = np.random.default_rng(3)
    F = np.full((16, 16, 3), 0.8, np.float32)
    B_old = rng.random((16, 16, 3)).astype(np.float32)
    B_new = np.full((16, 16, 3), 0.2, np.float32)
    a = np.linspace(0, 1, 256, dtype=np.float32).reshape(16, 16)
    I = a[..., None] * F + (1 - a[..., None]) * B_old
    out = composite(I, a, B_new, B_old)
    assert np.array_equal(out[a == 1], I[a == 1])
    assert np.allclose(out[a < 0.02], B_new[a < 0.02])
    band = a >= 0.10
    assert np.allclose(out[band], (a[..., None] * F + (1 - a[..., None]) * B_new)[band], atol=1e-6)
    # continuous in alpha: no step anywhere along the ramp
    assert np.abs(np.diff(out.reshape(-1, 3)[:, 0])).max() < 0.05


def test_composite_is_bounded_when_the_old_background_is_wrong():
    """A dark pixel at low alpha whose old-background estimate is a bright wall: the identity I + (1-a)(B_new - B_old)
    would go below black. The foreground share is clamped to [0, a], so the result stays between the subject's
    possible colours and the blurred background: at least (1-a) * B_new, at most a + (1-a) * B_new."""
    from rushes.picture.bokeh import composite

    a = np.full((4, 4), 0.15, np.float32)
    I = np.full((4, 4, 3), 0.03, np.float32)
    B_old = np.full((4, 4, 3), 0.9, np.float32)
    B_new = np.full((4, 4, 3), 0.85, np.float32)
    out = composite(I, a, B_new, B_old)
    assert (out >= 0.85 * 0.85 - 1e-6).all() and (out <= 0.15 + 0.85 * 0.85 + 1e-6).all()


def test_planar_composite_matches_bokeh2_with_stated_soft_edge_tolerance():
    """bokeh/3 deliberately moves the edge equation into stored YUV and omits bokeh/2's RGB clamp/refinement.  On a
    small synthetic speaker it stays within 14 stored 8-bit levels at the soft edge; 99 % of all samples are exact."""
    from rushes.picture.bokeh import composite_yuv, edge_composite_reference, layered_blur
    from rushes.picture.yuv import layout, rgb_to_yuv, splice

    frame8, a = _frame(8)
    frame = frame8.astype(np.float32) / 255.0
    plate = (_background(8) / 255.0).astype(np.float32)
    blurred = layered_blur(plate, None, 0.8 * 0.0125 * W)
    lay = layout("yuv420p")
    assert lay is not None
    base = rgb_to_yuv(frame, "bt709", "tv", lay)
    reference, _ = edge_composite_reference(frame, a, blurred, plate)
    old = splice(rgb_to_yuv(reference, "bt709", "tv", lay), base, a >= 1.0, lay)
    new = composite_yuv(base, a, blurred, plate, (W, H), "bt709", "tv", lay, keep=a >= 1.0)
    delta = np.concatenate([np.abs(x.astype(np.int16) - y.astype(np.int16)).ravel() for x, y in zip(old, new)])
    assert delta.max() <= 14
    assert np.percentile(delta, 99) == 0


@settings(max_examples=30, deadline=None)
@given(
    alpha=st.floats(min_value=0.1, max_value=0.95, allow_nan=False, allow_infinity=False),
    foreground=st.floats(min_value=0.15, max_value=0.85, allow_nan=False, allow_infinity=False),
    old_bg=st.floats(min_value=0.1, max_value=0.9, allow_nan=False, allow_infinity=False),
    new_bg=st.floats(min_value=0.1, max_value=0.9, allow_nan=False, allow_infinity=False),
)
def test_planar_composite_edge_band_recovers_the_premultiplied_foreground(alpha, foreground, old_bg, new_bg):
    """On every soft-band alpha, the YUV fast path obeys I=aF+(1-a)Bold -> aF+(1-a)Bnew to quantisation."""
    from rushes.picture.bokeh import composite_yuv
    from rushes.picture.yuv import layout, rgb_to_yuv

    shape = (8, 8, 3)
    a = np.full(shape[:2], alpha, np.float32)
    old = np.full(shape, old_bg, np.float32)
    new = np.full(shape, new_bg, np.float32)
    source = np.full(shape, alpha * foreground + (1.0 - alpha) * old_bg, np.float32)
    expected = np.full(shape, alpha * foreground + (1.0 - alpha) * new_bg, np.float32)
    lay = layout("yuv444p")
    assert lay is not None
    base = rgb_to_yuv(source, "bt709", "tv", lay)
    got = composite_yuv(base, a, new, old, (8, 8), "bt709", "tv", lay)
    want = rgb_to_yuv(expected, "bt709", "tv", lay)
    assert max(int(np.abs(x.astype(np.int16) - y.astype(np.int16)).max()) for x, y in zip(got, want)) <= 2


def test_planar_composite_keeps_constant_regions_exact():
    from rushes.picture.bokeh import composite_yuv
    from rushes.picture.yuv import layout, rgb_to_yuv

    a = np.zeros((16, 32), np.float32)
    a[:, 12:20] = np.linspace(0.02, 0.99, 8, dtype=np.float32)
    a[:, 20:] = 1.0
    frame = np.full((16, 32, 3), [0.7, 0.3, 0.2], np.float32)
    old = np.full_like(frame, [0.2, 0.4, 0.6])
    new = np.full_like(frame, [0.1, 0.2, 0.3])
    lay = layout("yuv444p")
    assert lay is not None
    base = rgb_to_yuv(frame, "bt709", "tv", lay)
    out, background = composite_yuv(base, a, new, old, (32, 16), "bt709", "tv", lay, keep=a >= 1.0, return_background=True)
    assert np.array_equal(out[0][a < 0.02], background[0][a < 0.02])
    assert np.array_equal(out[0][a >= 1.0], base[0][a >= 1.0])


def test_planar_composite_clamps_changed_samples_to_tv_range():
    """A limited-range composite may not create superblack/superwhite luma or chroma in its changed region."""
    from rushes.picture.bokeh import composite_yuv
    from rushes.picture.yuv import layout

    lay = layout("yuv444p")
    assert lay is not None
    shape = (8, 8)
    alpha = np.full(shape, 0.5, np.float32)
    base = tuple(np.full(shape, value, np.uint8) for value in (255, 255, 0))
    new = tuple(np.full(shape, value, np.uint8) for value in (235, 240, 16))
    old = tuple(np.full(shape, value, np.uint8) for value in (16, 16, 240))
    y, u, v = composite_yuv(
        base, alpha, np.zeros((*shape, 3)), np.zeros((*shape, 3)), (8, 8), "bt709", "tv", lay, backgrounds=(new, old)
    )
    assert 16 <= int(y.min()) <= int(y.max()) <= 235
    assert 16 <= int(u.min()) <= int(u.max()) <= 240
    assert 16 <= int(v.min()) <= int(v.max()) <= 240


def test_grain_clamps_luma_to_tv_range():
    from rushes.picture.yuv import layout
    from rushes.stages.bokeh import _grain_luma

    lay = layout("yuv420p")
    assert lay is not None
    y = np.array([[16, 235]], np.uint8)
    grain = np.array([[-100.0, 100.0]], np.float32)
    got = _grain_luma(y, grain, "tv", lay)
    assert got.tolist() == [[16, 235]]


def _pocket_scene():
    """A bright wall (0.9), a mid-grey subject (alpha 1, 0.5) on the right, a 3 px dark chair strip (0.05) in the
    background right next to the subject's soft edge, and a dark pocket in the edge band: alpha 0.15 over the chair."""
    H, W = 48, 96
    x = np.arange(W, dtype=np.float32)[None, :].repeat(H, 0)
    a = np.clip((x - 50) / 8.0, 0.0, 1.0).astype(np.float32)  # soft band x 51..57
    a[20:30, 50:54] = 0.15  # the pocket
    B_true = np.full((H, W, 3), 0.9, np.float32)
    B_true[:, 47:54] = 0.05  # the chair strip behind the band
    F = np.full((H, W, 3), 0.5, np.float32)
    I = a[..., None] * F + (1 - a[..., None]) * B_true
    B_new = np.full((H, W, 3), 0.85, np.float32)  # the blurred background: the strip is smeared into the wall
    plate_bg = np.full((H, W, 3), 0.9, np.float32)  # the clean plate under the hole: the wall around it
    return I, a, B_new, plate_bg


def test_band_range_gate_catches_a_dark_pocket():
    """bokeh_band_range: a band pixel fails when its output lies outside the local range of subject and blurred
    background luma by more than 0.05. The old identity with the wall as the old background (what an eroded,
    thresholded edge fill gives next to a 3 px chair strip) leaves a near-black pocket and fails; the bounded,
    refined edge composite passes."""
    from rushes.picture.bokeh import band_range, edge_composite

    I, a, B_new, plate_bg = _pocket_scene()
    old = I + (1 - a[..., None]) * (B_new - plate_bg)
    old = np.where(a[..., None] < 0.02, B_new, np.where(a[..., None] >= 1, I, old))
    bad, total, clipped = band_range(np.clip(old, 0, 1), a, B_new, raw=old, frame=I)
    assert total > 0 and (bad + clipped) / total > 1e-4
    out, _ = edge_composite(I, a, B_new, plate_bg)
    bad, total, clipped = band_range(out, a, B_new, raw=out, frame=I)
    assert (bad + clipped) / total <= 1e-4


def test_band_range_luma_accounts_for_stored_luma_rounding_only():
    """A code-value tie is not a range failure, but a real excursion beyond that rounding uncertainty still is."""
    from rushes.picture.bokeh import EDGE_LO, RANGE_TOL, band_range_luma

    a = np.full((32, 64), EDGE_LO, np.float32)
    source = np.full_like(a, 0.4)
    blurred = np.full_like(a, 0.4)
    quantum = 1.0 / 219.0
    tied = np.full_like(a, 0.4 + RANGE_TOL + quantum)
    assert band_range_luma(tied, a, blurred, source, quantum=quantum)[0] == 0
    outside = tied + np.float32(1e-4)
    assert band_range_luma(outside, a, blurred, source, quantum=quantum)[0] == a.size


def test_band_range_luma_reports_clipped_band_pixels():
    from rushes.picture.bokeh import EDGE_LO, band_range_luma

    a = np.full((32, 64), EDGE_LO, np.float32)
    luma = np.full_like(a, 0.4)
    clipped = np.zeros_like(a, bool)
    clipped[10:12, 20:23] = True
    bad, total, n_clipped = band_range_luma(luma, a, luma, luma, clipped=clipped)
    assert total == a.size and bad == n_clipped == 6


def test_band_range_proxy_uses_the_stored_matrix_luma():
    """BT.601 red is about 0.299 luma, not Rec.709's 0.213; QA uses the already matrix-coded background plane."""
    from rushes.picture.bokeh import composite_yuv_backgrounds
    from rushes.picture.yuv import layout
    from rushes.stages.bokeh import _qa_luma_planes

    lay = layout("yuv444p")
    assert lay is not None
    red = np.zeros((8, 16, 3), np.float32)
    red[..., 0] = 1.0
    backgrounds = composite_yuv_backgrounds(red, red, (16, 8), "bt601", "tv", lay)
    alpha = np.full((8, 16), 0.5, np.float32)
    out, source, background, qa_alpha, qa_clipped = _qa_luma_planes(
        backgrounds[0][0], backgrounds[0][0], backgrounds[0][0], alpha, None, (8, 4), "tv", lay
    )
    assert np.allclose(out, (81 - 16) / 219, atol=1 / 219)
    assert np.array_equal(source, out) and np.array_equal(background, out)
    assert qa_alpha.shape == qa_clipped.shape == (4, 8) and not qa_clipped.any()


def test_bokeh_pool_pending_count_scales_with_frame_layout(monkeypatch):
    from rushes.picture.yuv import layout
    from rushes.stages import bokeh

    yuv420 = layout("yuv420p")
    yuv444 = layout("yuv444p10le")
    assert yuv420 is not None and yuv444 is not None
    monkeypatch.setattr(bokeh, "frame_workers", lambda: 6)
    monkeypatch.setattr(bokeh.hardware, "mem_headroom_bytes", lambda: 64 * 2**30)
    assert bokeh._pool_limits((1920, 1080), (960, 540), yuv420) == (6, 12)
    assert bokeh._pool_limits((7680, 4320), (960, 540), yuv444) == (6, 1)


def test_refine_alpha_keeps_a_dark_edge_the_matte_missed():
    """A dark sleeve edge the matte gave alpha 0.05 over a bright background: the pixel cannot be 95 % background
    (it is darker than every background estimate by far), so the consistency clamp raises its alpha; alpha 1 stays 1
    and pixels that match the background are left alone."""
    from rushes.picture.bokeh import refine_alpha

    H, W = 32, 64
    a = np.zeros((H, W), np.float32)
    a[:, 40:] = 1.0
    a[:, 36:40] = 0.05  # the missed dark edge
    I = np.full((H, W, 3), 0.8, np.float32)
    I[:, 36:] = 0.02
    bgs = [np.full((H, W, 3), 0.8, np.float32)]
    r = refine_alpha(I, a, bgs)
    assert (r[:, 40:] == 1.0).all()
    assert (r[:, 36:40] > 0.9).all()
    assert (r[:, :30] < 0.02).all()


def test_grain_sigma_measures_camera_noise():
    from rushes.picture.bokeh import grain_sigma

    rng = np.random.default_rng(0)
    flat = np.clip(np.rint(120 + rng.normal(0, 3.0, (200, 300, 1)).repeat(3, 2)), 0, 255).astype(np.uint8)
    alpha = np.zeros((200, 300), np.float32)
    s = grain_sigma(flat, alpha)
    assert 2.4 < s < 3.6
    assert grain_sigma(flat, np.ones((200, 300), np.float32)) == 0.0  # no background to measure: no grain


def test_defocus_keeps_near_objects_sharp():
    """Disparity: subject 0.6, wall 0.2, a microphone in front at 0.9. Behind the subject the defocus grows with
    distance; the microphone (nearer than the subject by more than keep_sharp of the span) stays sharp."""
    from rushes.picture.bokeh import defocus

    d = np.full((40, 60), 0.2, np.float32)
    a = np.zeros((40, 60), np.float32)
    a[10:30, 20:40] = 1.0
    d[10:30, 20:40] = 0.6
    d[32:40, 25:35] = 0.9  # the microphone
    d[0:5, :] = 0.4  # a shelf between the subject and the wall
    t, near, focus = defocus(d, a, keep_sharp=0.1)
    assert abs(focus - 0.6) < 1e-6
    assert float(t[20, 5]) > float(t[2, 5]) > 0.0  # the wall blurs more than the shelf
    assert float(near[36, 30]) == 1.0 and float(near[20, 5]) == 0.0
    assert float(t[20, 30]) < float(t[2, 5])  # the focus plane blurs least (behind the subject: at least FLOOR)


# ------------------------------------------------------------------------------------------------- depth engines
@ffmpeg_only
def test_flat_depth_engine_contract(tmp_path):
    from rushes.engines.depth import DepthReq, flat

    clip = _clip(tmp_path / "c.mkv", 6)
    engine_contract(flat, DepthReq(rush=clip, f0=0, f1=4, fps=FPS))
    m = flat.manifest
    assert m.family == "depth" and m.backends == ("cpu",)
    from rushes.engines.ports import EngineCtx

    res = flat(DepthReq(rush=clip, f0=0, f1=4, fps=FPS), EngineCtx("cpu", tmp_path, {}, lambda s: None))
    assert res.depth is None and res.frames == 4  # no depth: the bokeh is a flat blur of the clean plate


def test_vda_windows_stitch_to_one_scale():
    """Windows of 32 frames, 10 overlapping: each window's arbitrary scale and shift is fitted to the previous one on
    the overlap, so a scene whose true disparity is constant comes back constant over the whole range."""
    from rushes.engines.depth import stitch_windows

    truth = np.linspace(0.2, 1.0, 12, dtype=np.float32).reshape(3, 4)
    calls = []

    def window(frames: list[int]) -> np.ndarray:
        k = len(calls)
        calls.append(frames)
        s, b = 1.0 + 0.5 * k, 0.3 * k  # every window comes back at its own scale and shift
        return np.stack([s * truth + b for _ in frames])

    out = stitch_windows(75, window)
    assert out.shape == (75, 3, 4)
    assert all(len(f) == 32 for f in calls) and calls[0][0] == 0 and calls[-1][-1] == 74
    ref = out[0]
    assert np.allclose(out, ref[None], atol=1e-4)
    short = stitch_windows(5, lambda f: np.stack([truth for _ in f]))
    assert short.shape == (5, 3, 4)


@pytest.mark.slow
@ffmpeg_only
def test_vda_small_engine_contract(tmp_path):
    from rushes.engines.depth import DepthReq, read_depth, unavailable_reason, vda_small

    why = unavailable_reason()
    if why:
        pytest.skip(why)
    assert "cuda" in vda_small.manifest.backends and vda_small.manifest.backends[-1] == "cpu"
    clip = _clip(tmp_path / "c.mkv", 8)
    engine_contract(vda_small, DepthReq(rush=clip, f0=0, f1=6, fps=FPS))
    from rushes.engines.ports import EngineCtx

    res = vda_small(
        DepthReq(rush=clip, f0=0, f1=6, fps=FPS), EngineCtx("cpu", tmp_path, vda_small.manifest.param_defaults(), print)
    )
    maps = list(read_depth(res.depth))
    assert res.frames == len(maps) == 6
    assert all(0.0 <= m.min() and m.max() <= 1.0 for m in maps)


# ------------------------------------------------------------------------------------------------- the stage
def test_stage_is_registered_after_skin():
    assert LAYERS["bokeh"] == "picture"
    assert STAGE_NAMES.index("matte") < STAGE_NAMES.index("skin") < STAGE_NAMES.index("bokeh") < STAGE_NAMES.index("render")
    assert MEZZANINE_STAGES[-1] == "bokeh"
    s = load_stages()["bokeh"]
    assert {"bokeh", "depth"} <= set(s.reads) and s.outputs == ["work/bokeh.json"]
    from rushes.profiles import load
    from rushes.schema import json_schema

    props = json_schema()["properties"]
    assert "depth_engine" not in props["bokeh"]["properties"]  # one engine key per family: depth.engine
    assert "engine" in props["depth"]["properties"]
    base = load("base")
    assert base.get("depth.engine") in ("flat", "depth/flat") and base.get("bokeh.enabled") is False
    assert base.get("bokeh.strength") == 0.8 and base.get("bokeh.keep_sharp") == 0.1
    assert base.get("bokeh.grain") is True and base.get("bokeh.face_sharpen") == 0.0


@ffmpeg_only
def test_bokeh_disabled_writes_an_empty_record(ctx_factory, tmp_path):
    main = _clip(tmp_path / "take.mkv", 12)
    ctx, _ = _ctx(ctx_factory, main, 0.4, [(0.0, 0.4)], **{"bokeh.enabled": False})
    assert run_stage(ctx, load_stages()["bokeh"])
    doc = read_artifact(ctx.w("bokeh.json"), "bokeh")
    assert doc["pieces"] == {} and doc["reason"] == "bokeh.enabled = false"
    assert not ctx.w("mezz.json").exists()


@ffmpeg_only
def test_bokeh_writes_mezzanine_per_piece(ctx_factory, tmp_path):
    from rushes.stages.bokeh import bokeh_gates

    main = _clip(tmp_path / "take.mkv", 30)
    ctx, edl = _ctx(ctx_factory, main, 1.0, [(0.1, 0.5), (0.6, 0.9)])
    assert run_stage(ctx, load_stages()["bokeh"])
    doc = read_artifact(ctx.w("bokeh.json"), "bokeh")
    man = read_artifact(ctx.w("mezz.json"), "mezz")
    assert man["writer"] == "bokeh" and man["rate"] == "30/1"
    for k, p in enumerate(from_dicts(edl["pieces"], FPS)):
        key = f"{k:04d}"
        rec = doc["pieces"][key]
        assert "skipped" not in rec and rec["base"] == "source" and rec["depth"] == "depth/flat"
        assert count_frames(ctx.w("mezz") / f"{key}.mkv") == p.frames == rec["frames"]
        assert man["pieces"][key]["frames"] == p.frames
        assert rec["subject_changed"] == 0
        assert rec["plate_flicker"] <= rec["source_flicker"]
        assert rec["halo"] is not None and rec["halo_source"] is not None
        assert rec["band_bad_share"] <= 1e-4 and rec["band_clipped"] == 0
    g, info = bokeh_gates(doc)
    assert all(g.values()) and set(g) >= {"bokeh_halo", "bokeh_band_range", "bokeh_halo_p90", "bokeh_subject"}
    assert info["bokeh"]["pieces"] == 2
    # the background really is blurred: the checker's high frequencies are gone far from the subject
    out = _yuv(ctx.w("mezz") / "0001.mkv", 1)[0][0].astype(np.float64)
    src = _yuv(main, 1, start=18)[0][0].astype(np.float64)

    def hf(y: np.ndarray) -> float:
        z = y[:, 110:]  # the right side: background on every frame of the piece
        return float(
            np.abs(z - (np.roll(z, 1, 0) + np.roll(z, -1, 0) + np.roll(z, 1, 1) + np.roll(z, -1, 1)) / 4)[4:-4, 4:-4].mean()
        )

    assert hf(out) < 0.35 * hf(src)
    state = json.loads((ctx.outdir / "state.json").read_text())["stages"]["bokeh"]
    assert state["status"] == "done"


@ffmpeg_only
def test_subject_pixels_unchanged_where_alpha_one(ctx_factory, tmp_path):
    """In the delivered file (decoded, no colour conversion): every luma sample where the alpha is 1, and every chroma
    sample whose block holds such a pixel, is the source's exactly (YUV splice); the background did change."""
    main = _clip(tmp_path / "take.mkv", 20)
    ctx, _ = _ctx(ctx_factory, main, 0.6, [(0.1, 0.5)])
    assert run_stage(ctx, load_stages()["bokeh"])
    out = _yuv(ctx.w("mezz") / "0000.mkv", 12)
    src = _yuv(main, 12, start=3)
    assert len(out) == len(src) == 12
    for i, ((yo, uo, vo), (ys, us, vs)) in enumerate(zip(out, src)):
        a = _disc_alpha(*_centre(3 + i))
        one = a >= 1.0
        assert one.sum() > 500
        assert np.array_equal(yo[one], ys[one])
        block = one.reshape(H // 2, 2, W // 2, 2).any(axis=(1, 3))
        assert np.array_equal(uo[block], us[block]) and np.array_equal(vo[block], vs[block])
        assert np.abs(yo[a == 0].astype(int) - ys[a == 0]).mean() > 2.0  # the background did change


@ffmpeg_only
def test_bokeh_composites_over_skin_output(ctx_factory, tmp_path):
    """With skin on, bokeh's base for a retouched piece is work/skin/<piece>.mkv: the delivered subject is the
    retouched one, not the source's (neither stage's output is lost)."""
    main = _clip(tmp_path / "take.mkv", 20)
    retouched = tmp_path / "skin-src.mkv"
    _ff("-i", main, "-vf", "lutyuv=y=val+6", "-c:v", "ffv1", retouched)  # a visible stand-in for the skin retouch
    ctx, _ = _ctx(ctx_factory, main, 0.6, [(0.1, 0.5)], skin=lambda k: retouched)
    assert run_stage(ctx, load_stages()["bokeh"])
    doc = read_artifact(ctx.w("bokeh.json"), "bokeh")
    assert doc["pieces"]["0000"]["base"] == "skin"
    out = _yuv(ctx.w("mezz") / "0000.mkv", 12)
    base = _yuv(retouched, 12, start=3)
    for i, ((yo, _, _), (yb, _, _)) in enumerate(zip(out, base)):
        one = _disc_alpha(*_centre(3 + i)) >= 1.0
        assert np.array_equal(yo[one], yb[one])


@ffmpeg_only
def test_bokeh_skips_pieces_without_face_or_matte(ctx_factory, tmp_path):
    """Review focus 2: a piece with no face (so no matte) passes through with a recorded reason and the stage never
    fails; when skin retouched that piece, its retouched file still reaches the mezzanine. Without any matte, every
    piece passes through with the reason."""
    main = _clip(tmp_path / "take.mkv", 30)
    retouched = tmp_path / "skin-src.mkv"
    _ff("-i", main, "-vf", "lutyuv=y=val+6", "-c:v", "ffv1", retouched)
    ctx, _ = _ctx(ctx_factory, main, 1.0, [(0.0, 0.4), (0.6, 1.0)], face=lambda t: t < 0.5, skin=lambda k: retouched)
    assert run_stage(ctx, load_stages()["bokeh"])
    doc = read_artifact(ctx.w("bokeh.json"), "bokeh")
    assert "skipped" not in doc["pieces"]["0000"] and "no face" in doc["pieces"]["0001"]["skipped"]
    man = read_artifact(ctx.w("mezz.json"), "mezz")
    assert man["writer"] == "bokeh" and "skipped" not in man["pieces"]["0001"]  # skin's piece is delivered
    assert man["pieces"]["0001"]["passthrough"] == "skin"
    y_out = _yuv(ctx.w("mezz") / "0001.mkv", 1)[0][0]
    assert np.array_equal(y_out, _yuv(retouched, 1, start=18)[0][0])

    ctx2, _ = _ctx(ctx_factory, main, 1.0, [(0.0, 0.4)], matte=False)
    ctx2.w("mezz.json").unlink(missing_ok=True)
    assert run_stage(ctx2, load_stages()["bokeh"])
    doc2 = read_artifact(ctx2.w("bokeh.json"), "bokeh")
    assert "needs matte" in doc2["reason"] and "matte" in doc2["pieces"]["0000"]["skipped"]
    man2 = read_artifact(ctx2.w("mezz.json"), "mezz") if ctx2.w("mezz.json").exists() else None
    assert man2 is None or man2["writer"] != "bokeh"  # without a matte bokeh never owns the mezzanine


@ffmpeg_only
def test_screen_camera_bokeh_only_feeds_full_frame_face_spans(ctx_factory, tmp_path):
    """The camera card keeps its unblurred skin source; only layout's full-frame body consumes camera bokeh."""
    from rushes.stages.bokeh import output_ranges

    main = _clip(tmp_path / "screen.mkv", 24)
    cam = _clip(tmp_path / "cam.mkv", 24)
    ctx, edl = _ctx(
        ctx_factory,
        main,
        0.8,
        [(0.0, 0.3), (0.4, 0.7)],
        **{"render.width": W, "render.height": H},
    )
    ing = read_artifact(ctx.w("ingest.json"), "ingest")
    ing["cam"] = str(cam)
    write_artifact(ctx.w("ingest.json"), "ingest", ing)
    analysis = read_artifact(ctx.w("analysis.json"), "analysis")
    analysis["rushes"]["cam"] = analysis["rushes"]["main"] | {"rush": cam.name}
    write_artifact(ctx.w("analysis.json"), "analysis", analysis)
    matte = read_artifact(ctx.w("matte.json"), "matte")
    matte |= {"rush": cam.name, "role": "cam"}
    write_artifact(ctx.w("matte.json"), "matte", matte)
    p0 = from_dicts(edl["pieces"], FPS)[0]
    face = ctx.w("layout") / "face-0000.mkv"
    appearance = {
        "id": "layout:test",
        "key": [0],
        "f0": p0.f0,
        "f1": p0.f1,
        "out0": p0.out0,
        "out1": p0.out1,
        "src": p0.src0,
        "reason": "test",
        "body": [p0.f0, p0.f1],
        "clip": str(face),
    }
    layout = {"reason": None, "timeline": [], "appearances": [appearance], "crop": [0, 0, W, H]}
    write_artifact(ctx.w("layout.json"), "layout", layout)

    assert output_ranges(ctx) == [(p0.f0, p0.f1)]
    assert run_stage(ctx, load_stages()["bokeh"])
    doc = read_artifact(ctx.w("bokeh.json"), "bokeh")
    assert doc["role"] == "cam" and doc["ranges"] == [[p0.f0, p0.f1]]
    assert "skipped" not in doc["pieces"]["0000"]
    assert "not full frame" in doc["pieces"]["0001"]["skipped"]
    assert face.exists() and count_frames(face) == p0.frames
    man = read_artifact(ctx.w("mezz.json"), "mezz")
    assert all("skipped" in p for p in man["pieces"].values())  # the main screen is never replaced by camera bokeh


def test_bokeh_gates_fail_on_a_bad_piece():
    from rushes.stages.bokeh import bokeh_gates

    ok = {"frames": 10, "halo": 0.10, "halo_source": 0.09, "plate_flicker": 0.001, "source_flicker": 0.004}
    ok |= {"subject_changed": 0, "band_bad_share": 0.0, "halo_p90": 0.5, "halo_p90_source": 0.45}
    doc = {
        "params": {"face_sharpen": 0.0},
        "pieces": {
            "0000": ok,
            "0001": ok | {"halo": 0.30, "plate_flicker": 0.01},
            "0002": {"frames": 5, "skipped": "x"},
        },
    }
    g, info = bokeh_gates(doc)
    assert g == {
        "bokeh_halo": False,
        "bokeh_plate_flicker": False,
        "bokeh_subject": True,
        "bokeh_band_range": True,
        "bokeh_halo_p90": True,
    }
    assert info["bokeh"]["failing"] == ["0001"]
    assert not bokeh_gates({"pieces": {"0000": ok | {"band_bad_share": 2e-4}}})[0]["bokeh_band_range"]
    assert not bokeh_gates({"pieces": {"0000": ok | {"halo_p90": 0.8}}})[0]["bokeh_halo_p90"]
    # a ProRes mezzanine is not checked bit-exact: recorded as null and the subject gate is skipped, not passed as 0
    g, info = bokeh_gates({"pieces": {"0000": ok | {"subject_changed": None}}})
    assert "bokeh_subject" not in g and info["bokeh"]["subject_unchecked"] == ["0000"]
    assert bokeh_gates({"pieces": {"0000": {"frames": 5, "skipped": "x"}}}) == ({}, {})
    assert not bokeh_gates({"pieces": {"0000": ok | {"subject_changed": 3}}})[0]["bokeh_subject"]
    # no halo measurable (no edge with a visible step): the halo gate passes
    assert bokeh_gates({"pieces": {"0000": ok | {"halo": None, "halo_source": None}}})[0]["bokeh_halo"]


@pytest.fixture
def fake_depth():
    from rushes.engines.depth import DEPTH, fake_engine

    eng = fake_engine()
    DEPTH.register(eng)
    try:
        yield eng
    finally:
        DEPTH._engines.pop(eng.manifest.id, None)


@ffmpeg_only
def test_bokeh_with_a_depth_engine_grades_the_blur(ctx_factory, tmp_path, fake_depth):
    """With a depth engine (a floor receding upwards: near at the bottom), the far top of the frame is blurred and
    the bottom, nearer than the subject by more than keep_sharp, stays sharp; the depth result goes through the range
    cache, the subject stays bit-exact."""
    main = _clip(tmp_path / "take.mkv", 20)
    ctx, edl = _ctx(ctx_factory, main, 0.6, [(0.1, 0.5)], **{"depth.engine": "depth/fake", "bokeh.grain": False})
    assert run_stage(ctx, load_stages()["bokeh"])
    doc = read_artifact(ctx.w("bokeh.json"), "bokeh")
    rec = doc["pieces"]["0000"]
    assert doc["depth"] == "depth/fake" and rec["depth"] == "depth/fake" and rec["subject_changed"] == 0
    out = _yuv(ctx.w("mezz") / "0000.mkv", 1)[0][0].astype(np.float64)
    src = _yuv(main, 1, start=3)[0][0].astype(np.float64)

    def hf(z: np.ndarray) -> float:
        return float(
            np.abs(z - (np.roll(z, 1, 0) + np.roll(z, -1, 0) + np.roll(z, 1, 1) + np.roll(z, -1, 1)) / 4)[1:-1, 1:-1].mean()
        )

    top, bottom = (slice(2, 14), slice(110, 158)), (slice(82, 94), slice(110, 158))
    assert hf(out[top]) < 0.35 * hf(src[top])
    assert hf(out[bottom]) > 0.9 * hf(src[bottom])  # in front of the subject: kept sharp
    state = json.loads((ctx.outdir / "state.json").read_text())["stages"]["bokeh"]
    assert state["range_cache"]["misses"] == 1


def test_grain_sigma_ignores_fine_background_texture():
    """A 3 px checker reads as noise spatially; with the frame before, the temporal estimate finds the real noise."""
    from rushes.picture.bokeh import grain_sigma

    a, b = _background(1), _background(2)  # same checker, fresh noise (sigma 2)
    alpha = np.zeros((H, W), np.float32)
    assert grain_sigma(a, alpha) > 4.0
    assert 1.6 < grain_sigma(a, alpha, prev=b) < 2.5


def test_matte_reason_follows_the_presenter_role():
    from rushes.stages.bokeh import _matte_reason

    assert _matte_reason({"role": "cam", "reason": None, "pieces": {}}, "cam") is None
    why = _matte_reason({"role": "main", "reason": None, "pieces": {}}, "cam")
    assert "needs matte" in why and "cam" in why


def test_clean_plate_raises_no_warning_and_touches_no_warning_filters(monkeypatch):
    """Review (ADR 0020): stages overlap, so the plate never swaps the process-wide warning filters; a pixel the
    subject never left gives no all-NaN warning either."""
    import warnings

    import numpy as np

    from rushes.picture.plate import clean_plate

    frames = [np.full((8, 8, 3), v, np.float32) for v in (0.2, 0.4)]
    alphas = [np.zeros((8, 8), np.float32) for _ in frames]
    for a in alphas:
        a[2:6, 2:6] = 1.0  # the subject covers the middle on every frame: never seen there
    before = list(warnings.filters)
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        # a swap of the process-wide filters is a bug here: the plate module gets no warnings module to swap with
        monkeypatch.setattr("rushes.picture.plate.warnings", None, raising=False)
        plate = clean_plate(frames, alphas)
    assert not got and plate.shape == (8, 8, 3) and np.isfinite(plate).all()
    assert list(warnings.filters) == before
