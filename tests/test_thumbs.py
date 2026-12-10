"""thumbnails v2: frame picker, cut-out, HTML templates, feed-size scorecard (DESIGN 10.17, ADR 0010)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from rushes.artifacts import read_artifact, write_artifact
from rushes.contract import RushesError
from rushes.engines import PORTS
from rushes.engines.matte import MATTE
from rushes.engines.matte import fake_engine as fake_matte
from rushes.engines.ports import BoundEngine
from rushes.engines.thumbnail_render import THUMBS, ThumbReq, decode_words
from rushes.templates import BUILTIN_DIR, FONTS_DIR
from rushes.templates.lint import lint_template
from rushes.thumbs.context import chrome_present, salient_crop
from rushes.thumbs.cutout import choke, cutout, decontaminate, even_skin_tone, upscale
from rushes.thumbs.layout import draw_mask, keep_head_inside, occlusion
from rushes.thumbs.pick import pick_frames
from rushes.thumbs.score import hash_distance, head_margin, layout_distance, layout_signature, perceptual_hash, scorecard

from .conftest import has_ffmpeg

ffmpeg_only = pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
FONT = str(FONTS_DIR / "Inter-700.woff2")
TEMPLATES = ("split", "text-behind", "screen-callout")
W, H = 1280, 720


def _text_image(text: str, size: int, xy: tuple[int, int], bg=(18, 20, 24), fg=(255, 255, 255), patch=None):  # noqa: ANN001, ANN202
    """A synthetic thumbnail: ``text`` at ``size`` px, optionally on a ``patch`` colour just behind the glyphs."""
    im = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(FONT, size)
    x0, y0, x1, y1 = d.textbbox(xy, text, font=font)
    if patch is not None:
        d.rectangle((x0 - 6, y0 - 6, x1 + 6, y1 + 6), fill=patch)
    words, x = [], xy[0]
    for w in text.split():
        b = d.textbbox((x, xy[1]), w, font=font)
        words.append({"text": w, "box": list(b), "color": list(fg)})
        x += d.textlength(w + " ", font=font)
    d.text(xy, text, font=font, fill=fg)
    return im, words


def _spec(text: str, **kw) -> dict:  # noqa: ANN003
    return {"text": text, "max_words": 4, "min_contrast": 4.5, "face_range": [0.20, 0.55], "face_box": None, **kw}


# ------------------------------------------------------------------------------------------------- scorecard
def test_scorecard_fails_unreadable_small_text(tmp_path):
    text = "Readable Words Here"
    small, words = _text_image(text, 12, (80, 80))
    small.save(tmp_path / "small.png")
    card = scorecard(tmp_path / "small.png", words, _spec(text))
    assert card["ocr_320"] < 1
    assert card["pass"] is False

    big, words = _text_image(text, 110, (60, 80))
    big.save(tmp_path / "big.png")
    card = scorecard(tmp_path / "big.png", words, _spec(text))
    assert card["ocr_320"] == 1 and card["ocr_168"] == 1
    assert card["contrast_min"] >= 4.5 and card["corner_clear"] and card["greyscale_ok"]
    assert card["words"] == 3 and card["pass"] is True
    for k in (
        "ocr_320",
        "ocr_168",
        "contrast_min",
        "words",
        "face_h",
        "corner_clear",
        "greyscale_ok",
        "clutter",
        "pass",
        "score",
    ):
        assert k in card


def test_salient_screen_crop_removes_synthetic_browser_and_taskbar(monkeypatch):
    import rushes.thumbs.context as context

    monkeypatch.setattr(context, "tesseract_available", lambda: False)
    im = Image.new("RGB", (1280, 720), (25, 29, 36))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 1279, 92), fill=(224, 226, 230))
    d.line((0, 92, 1279, 92), fill=(0, 0, 0), width=5)
    for x in range(24, 800, 92):
        d.rectangle((x, 22, x + 64, 66), fill=(70, 75, 82))
    d.rectangle((0, 672, 1279, 719), fill=(12, 15, 20))
    d.line((0, 671, 1279, 671), fill=(245, 245, 245), width=4)
    for x in range(24, 440, 58):
        d.rectangle((x, 684, x + 28, 712), fill=(185, 190, 198))
    d.rectangle((310, 180, 1030, 580), fill=(243, 245, 248))
    for y in range(225, 530, 45):
        d.rectangle((360, y, 930, y + 15), fill=(35, 42, 55))
    crop, info = salient_crop(im, zoom=2.4)
    x, y, w, h = info["region"]
    assert 2.0 <= info["zoom"] <= 3.0 and y >= 90 and y + h <= 674
    assert crop.size == (w, h) and info["chrome_present"] is False
    assert info["grade"]["bright"] and info["grade"]["high_contrast"]


def test_salient_screen_crop_rejects_system_readouts(monkeypatch):
    import rushes.thumbs.context as context

    im = Image.new("RGB", (1200, 675), (28, 31, 38))
    d = ImageDraw.Draw(im)
    for y in range(80, 600, 34):
        d.rectangle((650, y, 1120, y + 12), fill=(225, 230, 238))
    boxes = [
        {"text": "CPU 94%", "box": [40, 80, 130, 30], "confidence": 99.0},
        {"text": "RAM 15 GB", "box": [40, 120, 160, 30], "confidence": 99.0},
        {"text": "Useful result", "box": [760, 210, 220, 45], "confidence": 99.0},
    ]
    monkeypatch.setattr(context, "ocr_boxes", lambda _im: (boxes, "synthetic"))
    crop, info = salient_crop(im, zoom=2.0)
    assert info["region"][0] >= 500 and info["system_readouts"] == [] and not info["chrome_present"]
    assert crop.size[0] <= im.width // 2
    bad, reasons = chrome_present(im, boxes)
    assert bad and any("system readout" in r for r in reasons)


def test_perceptual_hash_distinguishes_different_concepts():
    a = Image.new("RGB", (320, 180), "black")
    b = a.copy()
    ImageDraw.Draw(b).ellipse((40, 20, 260, 170), fill="white")
    ah, _ = perceptual_hash(a)
    bh, _ = perceptual_hash(b)
    assert hash_distance(ah, ah) == 0 and hash_distance(ah, bh) >= 10


def test_pattern_gate_combines_pixels_with_face_and_text_geometry():
    left = layout_signature([120, 100, 360, 430], {"x": 0.56, "y": 0.08, "w": 0.39, "h": 0.68}, W, H)
    same = layout_signature([125, 100, 360, 430], {"x": 0.55, "y": 0.08, "w": 0.39, "h": 0.68}, W, H)
    mirrored = layout_signature([800, 100, 360, 430], {"x": 0.04, "y": 0.08, "w": 0.48, "h": 0.68}, W, H)
    assert layout_distance(left, same) < 0.02 and layout_distance(left, mirrored) > 0.5


def test_head_margin_rejects_cropped_crown_side_and_chin():
    assert head_margin([330, 170, 260, 330], W, H)["pass"]
    assert not head_margin([330, 40, 260, 330], W, H)["pass"]
    assert not head_margin([-5, 170, 260, 330], W, H)["pass"]
    assert not head_margin([330, 410, 260, 280], W, H)["pass"]


def test_contrast_measured_behind_glyphs(tmp_path):
    text = "Grey Patch"
    # a dark frame overall, but a light grey patch right behind the white words: unreadable, whatever the frame average
    im, words = _text_image(text, 120, (60, 120), bg=(10, 10, 10), patch=(205, 205, 205))
    im.save(tmp_path / "a.png")
    card = scorecard(tmp_path / "a.png", words, _spec(text))
    assert card["contrast_min"] < 2.0 and card["pass"] is False

    # a white frame overall, but a dark plate behind the white words: readable
    im, words = _text_image(text, 120, (60, 120), bg=(250, 250, 250), patch=(20, 22, 26))
    im.save(tmp_path / "b.png")
    card = scorecard(tmp_path / "b.png", words, _spec(text))
    assert card["contrast_min"] >= 4.5


def test_corner_text_fails(tmp_path):
    text = "Corner Text"
    im, words = _text_image(text, 70, (W - 470, H - 110))
    im.save(tmp_path / "c.png")
    card = scorecard(tmp_path / "c.png", words, _spec(text))
    assert card["corner_clear"] is False and card["pass"] is False

    im, words = _text_image(text, 70, (60, 60))
    im.save(tmp_path / "d.png")
    assert scorecard(tmp_path / "d.png", words, _spec(text))["corner_clear"] is True


def test_scorecard_face_share_and_words(tmp_path):
    text = "One Two Three Four Five"
    im, words = _text_image(text, 80, (40, 60))
    im.save(tmp_path / "e.png")
    card = scorecard(tmp_path / "e.png", words, _spec(text, face_box=[600, 300, 200, 90]))
    assert card["words"] == 5 and card["face_h"] == pytest.approx(0.125, abs=1e-3)
    assert card["pass"] is False  # five words and a face too small


# ------------------------------------------------------------------------------------------------- no generated faces
GENERATIVE = re.compile(r"diffus|stable|sdxl|flux|gan\b|esrgan|upscal|restor|gfpgan|codeformer|relight|ic-?light|swap", re.I)


def test_never_calls_generative_or_upscale_on_face():
    ids = set(THUMBS.engines())
    # no stub that always reports unavailable: a second browser stack is not registered (see the stage page)
    assert ids == {"thumbnails/hyperframes-still", "thumbnails/pillow"}
    for port in PORTS.values():
        for eid in port.engines():
            assert not GENERATIVE.search(eid), eid

    shot = Image.new("RGB", (200, 120), (40, 40, 40))
    with pytest.raises(RushesError) as e:
        upscale(shot, 2.0, detect=lambda im: [[0.4, 0.3, 0.2, 0.3, 0.9]])
    assert "face" in e.value.message
    with pytest.raises(RushesError):
        upscale(shot, 2.0, detect=lambda im: None)  # no face detector: cannot prove there is no face, so no upscale
    out = upscale(shot, 2.0, detect=lambda im: [])
    assert out.size == (400, 240)


# ------------------------------------------------------------------------------------------------- picker
def _analysis(rows: list[dict], offset: float = 0.0) -> dict:
    rush = {"rush": "take.mp4", "offset": offset, "samples": len(rows), "size": [320, 180], "faces": rows}
    rush |= {"face_engine": "face/fake", "face_reason": None, "scenes": [], "activity": []}
    return {"fps": 2.0, "width": 320, "rushes": {"main": rush}}


def _row(t: float, yaw: float | None, pitch: float | None, box=(0.4, 0.2, 0.2, 0.36)) -> dict:  # noqa: ANN001
    return {"t": t, "box": list(box) if yaw is not None else None, "score": 0.9, "yaw": yaw, "pitch": pitch, "frontal": True}


@ffmpeg_only
def test_pick_frames_eye_contact_relative_to_median_pose(tmp_path):
    rush = tmp_path / "take.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=10:duration=40",
            "-pix_fmt",
            "yuv420p",
            rush,
        ],
        check=True,
    )
    # this speaker's camera sits off-axis: their "looking at the lens" pose is yaw 0.3, not 0. Seconds 10-14 look
    # elsewhere (yaw -0.4: reading a screen); 30-31 have no face.
    rows = []
    for i in range(80):
        t = i / 2
        if 30 <= t < 32:
            rows.append(_row(t, None, None))
        elif 10 <= t < 15:
            rows.append(_row(t, -0.4, 0.1))
        else:
            rows.append(_row(t, 0.3 + 0.02 * np.sin(i), 0.05))
    picks = pick_frames(_analysis(rows, offset=1.5), rush, 3, measure=None)
    assert len(picks) == 3
    for p in picks:
        take_t = p - 1.5  # pick_frames answers in rush time
        assert not 10 <= take_t < 15 and not 30 <= take_t < 32
    assert min(abs(a - b) for i, a in enumerate(picks) for b in picks[i + 1 :]) >= 2.0

    none = pick_frames(_analysis([_row(i / 2, None, None) for i in range(80)]), rush, 2)
    assert len(none) == 2  # no face anywhere: sharp, well-exposed frames instead


def _clip(tmp_path: Path, seconds: int = 40) -> Path:
    rush = tmp_path / "take.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size=320x180:rate=10:duration={seconds}"]
        + ["-pix_fmt", "yuv420p", rush],
        check=True,
    )
    return rush


def test_expression_ear_and_mar_from_landmarks():
    from rushes.thumbs.pick import LEFT_EYE, RIGHT_EYE, expression, expression_distance

    p = np.zeros((478, 2), np.float32)

    def eye(idx, x0, open_):  # noqa: ANN001, ANN202
        p1, p2, p3, p4, p5, p6 = idx
        p[p1], p[p4] = (x0, 0), (x0 + 30, 0)
        p[p2], p[p3] = (x0 + 10, -open_ / 2), (x0 + 20, -open_ / 2)
        p[p6], p[p5] = (x0 + 10, open_ / 2), (x0 + 20, open_ / 2)

    eye(LEFT_EYE, 0, 9)
    eye(RIGHT_EYE, 60, 3)  # the more closed eye decides
    p[468:473] = (15, 0)
    p[473:478] = (75, 0)
    p[78], p[308], p[13], p[14] = (0, 80), (50, 80), (25, 78), (25, 83)
    m = expression(p, {"mouthSmileLeft": 0.4, "mouthSmileRight": 0.6, "cheekSquintLeft": 0.7, "cheekSquintRight": 0.5})
    assert m["ear"] == pytest.approx(3 / 30) and m["mar"] == pytest.approx(5 / 50) and m["smile"] == pytest.approx(0.5)
    assert m["gaze"] < 0.02 and m["cheek"] == pytest.approx(0.6)
    assert m["smile_method"] == "blendshape"
    assert m["brow_distance"] >= 0 and m["brow_height"] == pytest.approx(0.0)
    q = p.copy()
    q[13, 1] -= 4
    q[14, 1] += 4
    surprised = expression(q, {"eyeWideLeft": 0.9, "eyeWideRight": 0.9, "browInnerUp": 0.8, "jawOpen": 0.8})
    assert surprised["surprise"] > 0.8 and expression_distance(m, surprised) > 0.08
    q[61, 1] = q[291, 1] = 72
    geometric = expression(q)
    assert geometric["smile_method"] == "geometry" and geometric["smile"] > 0.8


def test_eye_contact_rejects_side_gaze_and_expression_energy_beats_brow_only():
    from rushes.thumbs.pick import expression_score, eye_contact

    assert eye_contact({"gaze": 0.12, "eye_symmetry": 0.95}, 0.9)["pass"]
    assert not eye_contact({"gaze": 0.75, "eye_symmetry": 0.95}, 0.9)["pass"]
    assert eye_contact({"gaze": None, "eye_symmetry": 0.9}, 0.8)["pass"]
    assert not eye_contact({"gaze": None, "eye_symmetry": 0.3}, 0.8)["pass"]
    ear, mar = (0.30, 0.02), (0.04, 0.01)
    brow = {"brow_distance": (0.62, 0.02), "brow_height": (0.24, 0.02)}
    neutral = expression_score({"ear": 0.30, "mar": 0.04}, ear, mar, brow)
    brow_only = expression_score({"ear": 0.30, "mar": 0.04, "brow_raise": 1.0}, ear, mar, brow)
    smile = expression_score({"ear": 0.30, "mar": 0.04, "smile": 0.9, "cheek": 0.8}, ear, mar, brow)
    furrow = expression_score(
        {"ear": 0.30, "mar": 0.04, "brow_down": 0.8, "brow_distance": 0.50, "brow_height": 0.15}, ear, mar, brow
    )
    open_pause = expression_score({"ear": 0.30, "mar": 0.20}, ear, mar, brow, between_words=True)
    open_midword = expression_score({"ear": 0.30, "mar": 0.20}, ear, mar, brow, between_words=False)
    assert smile["score"] > neutral["score"] == brow_only["score"]
    assert not furrow["pass"] and furrow["reason"] == "brow_furrow"
    assert not open_pause["pass"] and not open_midword["pass"]
    assert open_pause["reason"] == open_midword["reason"] == "open_mouth"


@ffmpeg_only
def test_pick_frames_rejects_blinks_and_open_mouths_and_prefers_pauses(tmp_path):
    rush = _clip(tmp_path)
    rows = [_row(i / 2, 0.3, 0.05) for i in range(80)]

    def measure(t, rgb):  # noqa: ANN001, ANN202 - rush time; blinks 0-20 s, mouth wide open 20-30 s
        return {"ear": 0.12 if t < 20 else 0.30, "mar": 0.6 if 20 <= t < 30 else 0.05, "smile": None}

    picks = pick_frames(_analysis(rows), rush, 2, measure=measure)
    assert len(picks) == 2 and all(p >= 30 for p in picks), picks  # eyes open and mouth at rest only after 30 s
    words = [{"w": "a", "t0": 0.0, "t1": 35.0}, {"w": "b.", "t0": 35.6, "t1": 40.0}]  # one pause: 35.0-35.6
    one = pick_frames(_analysis(rows), rush, 1, words=words, measure=lambda t, rgb: {"ear": 0.3, "mar": 0.05, "smile": None})
    assert 34.9 <= one[0] <= 35.7, one  # the pause between words wins (mouth at rest)


@ffmpeg_only
def test_pause_search_never_returns_mid_syllable_and_records_brow_metrics(tmp_path):
    from rushes.thumbs.pick import pick_frame_scores

    rush = _clip(tmp_path, seconds=12)
    rows = [_row(i / 2, 0.1, 0.02) for i in range(24)]
    words = [{"w": "first", "t0": 0.0, "t1": 5.0}, {"w": "second.", "t0": 5.6, "t1": 11.5}]

    def measure(t, rgb):  # noqa: ANN001, ANN202
        closed = 5.05 <= t <= 5.55
        return {
            "ear": 0.3,
            "mar": 0.035 if closed else 0.22,
            "jaw_open": 0.05 if closed else 0.65,
            "smile": 0.75 if closed else 0.0,
            "brow_down": 0.05,
            "brow_raise": 0.0,
            "brow_distance": 0.62,
            "brow_height": 0.24,
        }

    (picked,) = pick_frame_scores(_analysis(rows), rush, 1, words=words, measure=measure)
    assert 5.0 <= picked["t"] <= 5.6
    assert picked["expression"]["mar"] < 0.12 and not picked["expression"]["mouth_open"]
    assert picked["expression"]["smile"] == pytest.approx(0.75) and picked["expression"]["brow"]["pass"]

    def furrowed(t, rgb):  # noqa: ANN001, ANN202
        return measure(5.2, rgb) | {"smile": 0.0, "brow_down": 0.85}

    (fallback,) = pick_frame_scores(_analysis(rows), rush, 1, words=words, measure=furrowed)
    assert fallback["expression"]["fallback_closed_mouth"] is True
    assert fallback["expression"]["mouth_open"] is False

    def closed_only_while_blinking(t, rgb):  # noqa: ANN001, ANN202
        result = measure(t, rgb)
        if result["mar"] < 0.12:
            result |= {"ear": 0.03, "smile": 0.0, "brow_down": 0.85}
        return result

    (last_resort,) = pick_frame_scores(_analysis(rows), rush, 1, words=words, measure=closed_only_while_blinking)
    assert last_resort["expression"]["fallback_closed_mouth"] is True
    assert last_resort["expression"]["mouth_open"] is False and last_resort["expression"]["eyes"] < 0.75


# ------------------------------------------------------------------------------------------------- cut-out
@ffmpeg_only
def test_cutout_rgba_and_face_box(tmp_path):
    frame = tmp_path / "frame.png"
    Image.new("RGB", (640, 360), (90, 120, 150)).save(frame)
    eng = fake_matte("disc", id="matte/fake-thumbs")
    MATTE.register(eng)
    try:
        png, info = cutout(frame, BoundEngine(eng, ("cpu",)))
    finally:
        MATTE._engines.pop(eng.manifest.id, None)  # noqa: SLF001
    im = Image.open(png)
    assert im.mode == "RGBA" and im.size == (640, 360)
    a = np.asarray(im)[..., 3]
    assert a[180, 320] > 240 and a[5, 5] < 10  # the ellipse in the middle is the subject
    assert 0.1 < info["coverage"] < 0.4
    x0, y0, x1, y1 = info["bbox"]
    assert x0 > 150 and x1 < 490 and y0 >= 0
    assert "face" in info and info["engine"] == "matte/fake-thumbs"


def test_thumbnail_skin_finish_stays_faint_and_protects_features_without_a_rim():
    from rushes.picture.skin import _lab
    from rushes.thumbs.cutout import finish_subject

    rgb = np.full((180, 240, 3), (172, 126, 108), np.uint8)
    rgb[60:66, 95:145] = (80, 55, 48)  # synthetic eye detail that must survive
    alpha = np.zeros((180, 240), np.float32)
    yy, xx = np.mgrid[:180, :240]
    alpha[((xx - 120) / 70) ** 2 + ((yy - 100) / 95) ** 2 <= 1] = 1.0
    out, finished_alpha, info = finish_subject(rgb, alpha, [75, 20, 90, 125], 0.18, "#5965f2")
    delta = np.abs(out.astype(int) - rgb.astype(int))
    assert info["skin_strength"] == 0.18 and info["skin_method"] == "frequency-separation-plus-local-lab-evening"
    assert info["tone_evening"] == "lab-L-a-local-65pct" and info["relight"] == "soft-front-key-4.5pct"
    assert 0 < delta[alpha > 0.5].mean() < 18 and out[62, 120].mean() < out[90, 120].mean()
    before_a = _lab(rgb[85:115, 105:135].astype(np.float32) / 255.0)[..., 1].mean()
    after_a = _lab(out[85:115, 105:135].astype(np.float32) / 255.0)[..., 1].mean()
    assert abs(float(after_a - before_a)) < 1.5 and np.array_equal(out[160, 120], rgb[160, 120])
    assert np.array_equal(finished_alpha, alpha) and info["rim"] == "off"


def test_local_lab_evening_halves_red_blotches_and_keeps_fine_texture():
    from scipy import ndimage as ndi

    from rushes.picture.skin import _lab

    H, W = 240, 320
    yy, xx = np.mgrid[:H, :W]
    texture = (4 * np.sin(2.1 * xx) + 3 * np.sin(2.7 * yy))[..., None]
    rgb = np.clip(np.full((H, W, 3), (172, 126, 108), np.float32) + texture, 0, 255).astype(np.uint8)
    skin = ((((xx - 160) / 105) ** 2 + ((yy - 125) / 118) ** 2) <= 1).astype(np.float32)
    blotches = ((xx - 125) ** 2 + (yy - 105) ** 2 < 9**2) | ((xx - 195) ** 2 + (yy - 128) ** 2 < 11**2)
    rgb[blotches] = np.clip(rgb[blotches].astype(int) + (34, -12, -10), 0, 255)
    out = even_skin_tone(rgb, skin, 160, 0.68)
    before, after = _lab(rgb.astype(np.float32) / 255), _lab(out.astype(np.float32) / 255)
    reference = (skin > 0.5) & ~ndi.binary_dilation(blotches, iterations=15)
    contrast_before = abs(float(before[..., 1][blotches].mean() - before[..., 1][reference].mean()))
    contrast_after = abs(float(after[..., 1][blotches].mean() - after[..., 1][reference].mean()))
    high_before = rgb.astype(np.float32) - ndi.gaussian_filter(rgb.astype(np.float32), (1.2, 1.2, 0))
    high_after = out.astype(np.float32) - ndi.gaussian_filter(out.astype(np.float32), (1.2, 1.2, 0))
    texture_kept = float(np.mean(np.abs(high_after)[skin > 0.5]) / np.mean(np.abs(high_before)[skin > 0.5]))
    assert contrast_after <= 0.50 * contrast_before
    assert texture_kept >= 0.85


def test_edge_decontamination_removes_light_fringe_on_dark_composite():
    H = W = 240
    yy, xx = np.mgrid[:H, :W]
    alpha = np.clip((88 - np.hypot(xx - 120, yy - 120)) / 5, 0, 1).astype(np.float32)
    subject = np.array([52, 72, 92], np.float32)
    light = np.array([236, 236, 236], np.float32)
    rgb = np.rint(alpha[..., None] * subject + (1 - alpha[..., None]) * light).astype(np.uint8)
    fringe = (alpha > 0.08) & (alpha < 0.96)
    rgb[fringe] = np.clip(rgb[fringe].astype(int) + 65, 0, 255)  # explicit light spill left by the source background
    clean = decontaminate(rgb, alpha, 5.0)
    final_alpha = choke(alpha, 1.0)
    dark = np.array([12, 12, 12], np.float32)
    composite = clean * final_alpha[..., None] + dark * (1 - final_alpha[..., None])
    raw_composite = rgb * final_alpha[..., None] + dark * (1 - final_alpha[..., None])
    ring = (final_alpha >= 0.55) & (final_alpha <= 0.85)
    assert abs(float(composite[ring].mean()) - float(subject.mean())) < 18
    assert abs(float(composite[ring].mean()) - float(subject.mean())) < abs(
        float(raw_composite[ring].mean()) - float(subject.mean())
    )


def test_free_subject_face_is_shifted_fully_inside_the_thumbnail():
    face = [900.0, 90.0, 300.0, 400.0]
    ox, oy = keep_head_inside(face, 1.0, 100.0, -80.0, W, H)
    placed = [face[0] + ox, face[1] + oy, face[2], face[3]]
    assert head_margin(placed, W, H)["pass"]


# ------------------------------------------------------------------------------------------------- templates + engines
@pytest.mark.parametrize("name", TEMPLATES)
def test_thumbnail_templates_lint_clean(name):
    d = BUILTIN_DIR / "thumbnail" / name
    assert lint_template(d) == []
    spec = json.loads((d / "params.json").read_text())
    assert spec["kind"] == "thumbnail"
    for v in (spec.get("params") or {}).values():
        assert "://" not in v["default"]


def test_thumbnail_template_lint_rejects_remote_asset(tmp_path):
    import shutil

    d = tmp_path / "t"
    shutil.copytree(BUILTIN_DIR / "thumbnail" / "split", d)
    (d / "index.html").write_text((d / "index.html").read_text().replace("</body>", '<img src="https://x.example/a.png"></body>'))
    assert any("remote" in e for e in lint_template(d))


def _scene(tmp_path: Path, depth: str = "flat") -> tuple[dict, dict]:
    from rushes.thumbs.layout import build

    frame = Image.new("RGB", (1920, 1080), (70, 90, 110))
    subject = Image.new("RGBA", (1920, 1080), (0, 0, 0, 0))
    ImageDraw.Draw(subject).ellipse((800, 300, 1120, 1080), fill=(200, 160, 140, 255))
    spec = json.loads((BUILTIN_DIR / "thumbnail" / "text-behind" / "params.json").read_text())
    return build(spec, frame, subject, [880, 380, 160, 200], "Placeholder headline", tmp_path, W, H, font=FONT, accent="#d9dde3")


def test_pillow_engine_renders_png_and_word_mask(tmp_path):
    scene, assets = _scene(tmp_path)
    eng = THUMBS.engines()["thumbnails/pillow"]
    from rushes.engines.ports import EngineCtx

    ectx = EngineCtx(backend="cpu", scratch=tmp_path / "s", params={}, log=lambda s: None)
    ectx.scratch.mkdir()
    res = eng.run(ThumbReq(BUILTIN_DIR / "thumbnail" / "text-behind", scene, assets, W, H), ectx)
    im = Image.open(res.png)
    assert im.size == (W, H) and im.mode == "RGB"
    words = decode_words(res.mask, scene)
    assert [w["text"] for w in words] == ["Placeholder", "headline"]
    for w in words:
        x0, y0, x1, y1 = w["box"]
        assert 0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H
        assert w["letters"][0]["char"] == w["text"][0] and len(w["letters"]) == len(w["text"])


def _person(top: int, size: tuple[int, int] = (1920, 1080)) -> tuple[Image.Image, Image.Image, list[float]]:
    """A synthetic speaker: hair-and-head ellipse from ``top``, shoulders below, the face box inside the head."""
    frame = Image.new("RGB", size, (70, 90, 110))
    sub = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(sub)
    cx = size[0] // 2
    d.ellipse((cx - 120, top, cx + 120, top + 300), fill=(200, 160, 140, 255))
    d.rectangle((cx - 260, top + 280, cx + 260, size[1]), fill=(60, 60, 160, 255))
    return frame, sub, [cx - 90, top + 70, 180, 210]


def _behind(tmp_path: Path, top: int, size: tuple[int, int] = (1920, 1080)) -> dict:
    from rushes.thumbs.layout import build

    frame, sub, face = _person(top, size)
    spec = json.loads((BUILTIN_DIR / "thumbnail" / "text-behind" / "params.json").read_text())
    spec["layout"]["depth"] = "behind"
    return build(spec, frame, sub, face, "Placeholder headline", tmp_path, W, H, font=FONT, accent="#d9dde3")[0]


def _glyphs_off_face(scene: dict) -> bool:
    from rushes.thumbs.layout import letter_masks

    fx, fy, fw, fh = scene["face_box"]
    for _wi, _li, x0, y0, cov in letter_masks(scene["lines"], FONT):
        ys, xs = np.nonzero(cov >= 128)
        if len(xs) and ((xs + x0 >= fx) & (xs + x0 < fx + fw) & (ys + y0 >= fy) & (ys + y0 < fy + fh)).any():
            return False
    return True


def test_text_behind_occlusion_rules(tmp_path):
    scene = _behind(tmp_path / "low", top=300)  # a low head: plenty of room above the crown
    occ = scene["occlusion"]
    if scene["depth"] == "behind":
        assert 0.05 <= occ["max_letter_hidden"] <= 0.25 and occ["max_word_height_hidden"] <= 0.25
        assert occ["first_letter_hidden"] == 0.0
    else:
        assert "word-height 5-25" in scene["reasons"]["depth"]
    assert _glyphs_off_face(scene)  # crown and shoulders only, never the face
    words = decode_words(draw_mask(scene, FONT), scene)  # the rendered mask agrees with the search
    rendered = occlusion(words, _subject_alpha(tmp_path / "low"))
    assert rendered["max_letter_hidden"] <= 0.251 and rendered["max_word_height_hidden"] <= 0.251


def test_occlusion_measure_rejects_more_than_a_quarter_of_a_word_height():
    a = np.zeros((240, 320), np.float32)
    first = np.zeros_like(a, bool)
    last = np.zeros_like(a, bool)
    first[80:180, 60:105] = True
    last[80:180, 115:160] = True
    words = [
        {
            "box": [60, 80, 160, 180],
            "letters": [
                {"px": int(first.sum()), "_mask": first},
                {"px": int(last.sum()), "_mask": last},
            ],
        }
    ]
    a[160:180, 115:160] = 1.0
    safe = occlusion(words, a)
    assert safe["max_letter_hidden"] == 0.2 and safe["max_word_height_hidden"] < 0.1
    a[140:180, 115:160] = 1.0
    assert occlusion(words, a)["max_letter_hidden"] == 0.4


def _subject_alpha(d: Path) -> np.ndarray:
    return np.asarray(Image.open(d / "subject.png"))[..., 3].astype(np.float32) / 255.0


def test_text_behind_reaches_behind_on_a_high_head_by_shrinking_or_zooming(tmp_path):
    scene = _behind(tmp_path / "high", top=60)  # the fitted size has no room over this crown
    if scene["depth"] == "behind":
        t = scene["tuck"]
        assert t["size"] < t["fit_size"] or t["zoom"] > 1.0
        assert 0.05 <= scene["occlusion"]["max_letter_hidden"] <= 0.25 and _glyphs_off_face(scene)
        assert t["where"] in {"crown", "shoulder-left", "shoulder-right"}
    else:
        assert scene["tuck"] is None and _glyphs_off_face(scene)
    top = _behind(tmp_path / "top", top=0)  # the crown is cut by the frame: the last letters go behind a shoulder
    if top["depth"] == "behind":
        assert top["tuck"]["where"].startswith("shoulder")
        assert 0.05 <= top["occlusion"]["max_letter_hidden"] <= 0.25
    assert _glyphs_off_face(top)


def test_text_behind_falls_back_flat_with_a_reason(tmp_path):
    from rushes.thumbs.layout import build

    frame = Image.new("RGB", (1920, 1080), (70, 90, 110))
    sub = Image.new("RGBA", (1920, 1080), (0, 0, 0, 0))
    ImageDraw.Draw(sub).rectangle((0, 0, 1920, 1080), fill=(60, 60, 160, 255))  # the subject fills the frame
    spec = json.loads((BUILTIN_DIR / "thumbnail" / "text-behind" / "params.json").read_text())
    spec["layout"]["depth"] = "behind"
    scene, _ = build(spec, frame, sub, [880, 300, 180, 210], "Placeholder headline", tmp_path, W, H, font=FONT)
    assert scene["depth"] == "flat" and "flat" in scene["reasons"]["depth"] and scene["tuck"] is None


def test_face_frames_are_not_enlarged_past_one_and_a_half(tmp_path):
    from rushes.thumbs.layout import MAX_ENLARGE, build

    frame, sub, face = _person(40, size=(640, 360))  # 2x to cover 1280x720
    spec = json.loads((BUILTIN_DIR / "thumbnail" / "split" / "params.json").read_text())
    scene, assets = build(spec, frame, sub, face, "Placeholder headline", tmp_path, W, H, font=FONT)
    assert scene["layout"] == "text" and scene["subject"] is None and "enlarged" in scene["reasons"]["layout"]
    ok, _ = build(spec, *_person(200, size=(960, 540)), "Placeholder headline", tmp_path / "ok", W, H, font=FONT)
    assert ok["layout"] == "subject" and ok["zoom"] <= MAX_ENLARGE + 1e-6


def test_text_behind_gets_the_pick_with_the_most_headroom():
    from rushes.stages.thumbnails import assign_frames

    track = [{"t": t, "box": [0.4, top, 0.2, 0.3]} for t, top in ((1.0, 0.05), (5.0, 0.30), (9.0, 0.15))]
    flat, behind = {"layout": {}}, {"layout": {"depth": "behind"}}
    got = assign_frames([flat, behind, flat], [1.0, 9.0, 5.0], track, 0.0)
    assert got == [1.0, 5.0, 9.0]  # text-behind takes 5.0 (face lowest in frame), the rest keep rank order


@pytest.mark.node
def test_hyperframes_still_renders_split(tmp_path):
    from rushes import tools
    from rushes.engines.ports import EngineCtx
    from rushes.thumbs.layout import build

    if not tools.hyperframes_status()["ok"]:
        pytest.skip("HyperFrames is not installed (rushes tools install hyperframes)")
    spec = json.loads((BUILTIN_DIR / "thumbnail" / "split" / "params.json").read_text())
    frame = Image.new("RGB", (1920, 1080), (70, 90, 110))
    scene, assets = build(spec, frame, None, None, "Placeholder headline", tmp_path, W, H, font=FONT, accent="#d9dde3")
    eng = THUMBS.engines()["thumbnails/hyperframes-still"]
    ectx = EngineCtx(backend="cpu", scratch=tmp_path / "s", params={}, log=lambda s: None)
    ectx.scratch.mkdir()
    res = eng.run(ThumbReq(BUILTIN_DIR / "thumbnail" / "split", scene, assets, W, H), ectx)
    assert Image.open(res.png).size == (W, H)
    words = decode_words(res.mask, scene)
    assert [w["text"] for w in words] == ["Placeholder", "headline"]
    card = scorecard(res.png, words, _spec("Placeholder headline"))
    assert card["ocr_320"] == 1 and card["corner_clear"]


# ------------------------------------------------------------------------------------------------- the stage
def test_thumbnail_text_options_keep_model_tiers_and_one_configured_override(ctx_factory):
    from rushes.stages.thumbnails import _text_options

    ctx = ctx_factory(**{"thumbnails.text": "Configured hook", "thumbnails.max_words": 4})
    write_artifact(ctx.w("thumb_text.json"), "thumb_text", ["Hidden change", "Watch this detail", "3 steps needed"])
    rows = [
        {"text": "Hidden change", "source": "local"},
        {"text": "Watch this detail", "source": "local"},
        {"text": "3 steps needed", "source": "local"},
    ]
    write_artifact(
        ctx.w("copy.json"),
        "copy",
        {"thumb_scores": rows, "thumb_source": {"tier": "local", "why": "test", "llm_configured": True}},
    )
    options, configured = _text_options(ctx, ctx.profile.section("thumbnails"), "A separate video title")
    assert configured == "Configured hook" and options[0] == {"text": configured, "source": "configured"}
    assert [x["source"] for x in options[1:4]] == ["local", "local", "local"]
    assert len(options) == 4  # no rules/transcript fallback once a model tier is configured
    assert len({x["text"].lower() for x in options}) == len(options)


def _stage_ctx(ctx_factory, tmp_path: Path, face: bool, **values):  # noqa: ANN001, ANN202
    from rushes.stages.cut import timeline

    vals = {"thumbnails.count": 3, "thumbnails.width": W, "thumbnails.height": H, "thumbnails.text": "Placeholder headline"}
    vals |= {"thumbnails.max_words": 4, "thumbnails.engine": "thumbnails/pillow", "thumbnails.min_contrast": 4.5}
    vals |= {"thumbnails.face_range": [0.40, 0.68], "matte.engine": "auto"}
    vals |= {"thumbnails.templates": [f"thumbnail/{t}" for t in TEMPLATES], "stages.skip": []}
    ctx = ctx_factory(**{**vals, **values})
    main = ctx.take / "take.mp4"
    runtime = 12.0
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size=960x540:rate=10:duration={runtime}"]
        + ["-pix_fmt", "yuv420p", main],
        check=True,
    )
    ing = {"main": str(main), "cam": None, "audio_file": None, "duration": runtime, "width": 960, "height": 540}
    ing |= {"fps": 10.0, "codec": "h264", "rotation": 0, "audio_streams": 0, "offsets": {}, "warnings": []}
    write_artifact(ctx.w("ingest.json"), "ingest", ing)
    pieces = [{"src0": 0.0, "src1": runtime, "sids": []}]
    timeline(pieces, 10.0)
    edl = {"engine": "words", "fps": 10.0, "out_fps": 10.0, "source": str(main), "pieces": pieces, "runtime": runtime}
    edl |= {"source_duration": runtime, "cut_sentences": [], "kept_sentences": [], "chapters": [], "reject": [], "warnings": []}
    write_artifact(ctx.w("edl.json"), "edl", edl)
    box = [0.4, 0.15, 0.2, 0.4] if face else None
    rows = [
        {"t": t / 2, "box": box, "score": 0.9 if face else None, "yaw": 0.0 if face else None}
        | {"pitch": 0.0 if face else None, "frontal": face, "n": int(face)}
        for t in range(int(runtime * 2))
    ]
    rush = {"rush": main.name, "offset": 0.0, "samples": len(rows), "size": [320, 180], "faces": rows, "scenes": []}
    rows = rows if face else []  # analyze with no face engine: an empty track, a reason, screen activity per second
    act = [{"t": float(t), "value": 0.01} for t in range(int(runtime))]
    rush["faces"], rush["samples"] = rows, int(runtime * 2)
    rush |= {"face_engine": "face/fake" if face else None, "face_reason": None if face else "no face engine", "activity": act}
    rush["face_stats"] = {"samples": len(rows), "found": float(face), "present": float(face), "median_box": box, "jitter": 0.0}
    rush["frontal"] = {"share": float(face), "of_faces": float(face), "yaw_max": 0.35, "pitch_max": 0.5}
    write_artifact(ctx.w("analysis.json"), "analysis", {"fps": 2.0, "width": 320, "rushes": {"main": rush}})
    write_artifact(
        ctx.w("words.json"),
        "words",
        [
            {"w": "Only", "t0": 1.0, "t1": 1.2},
            {"w": "3", "t0": 1.3, "t1": 1.4},
            {"w": "steps", "t0": 1.5, "t1": 1.8},
            {"w": "needed.", "t0": 1.9, "t1": 2.2},
        ],
    )
    return ctx


@ffmpeg_only
def test_thumbnails_without_face_use_text_layout(ctx_factory, tmp_path):
    from rushes.pipeline import load_stages, run_stage

    ctx = _stage_ctx(ctx_factory, tmp_path, face=False)
    assert run_stage(ctx, load_stages()["thumbnails"])
    cards = read_artifact(ctx.o("thumbnails.json"), "thumbnails")
    assert len(cards) == 3
    assert {c["template"] for c in cards} == {f"thumbnail/{t}" for t in TEMPLATES}  # different templates
    for c in cards:
        assert c["layout"] == "text" and c["face_h"] is None and c["cutout"] is None
        assert c["face_reason"]
        assert Path(c["file"]).is_file() and Path(c["feed"]).is_file()
        assert Path(c["phone"]).is_file() and Image.open(c["phone"]).size[0] == 168
        assert Image.open(c["feed"]).size[0] == 320
        assert c["engine"] == "thumbnails/pillow"
        assert len(c["attempts"]) == 6 and c["regenerated"] == 5
        assert c["warning"].startswith("all 6 hands-off attempts failed")
        assert {"ocr_320", "ocr_168", "contrast_min", "corner_clear", "greyscale_ok", "clutter", "score"} <= set(c)
        assert {"face_present", "face_size", "depth_layered", "no_os_chrome", "text_unique", "distinct_pattern"} <= set(
            c["gates"]
        )
    assert [c["file"] for c in cards] == [str(ctx.o(f"thumbnail_{i}.jpg")) for i in (1, 2, 3)]
    scores = [(c["pass"], c["score"]) for c in cards]
    assert scores == sorted(scores, reverse=True)  # ranked: thumbnail_1 is the best candidate


@ffmpeg_only
def test_thumbnails_with_face_and_fake_matte_use_subject(ctx_factory, tmp_path):
    from rushes.pipeline import load_stages, run_stage

    eng = fake_matte("disc", id="matte/fake-stage")
    MATTE.register(eng)
    try:
        ctx = _stage_ctx(ctx_factory, tmp_path, face=True, **{"matte.engine": "matte/fake-stage"})
        assert run_stage(ctx, load_stages()["thumbnails"])
    finally:
        MATTE._engines.pop(eng.manifest.id, None)  # noqa: SLF001
    cards = read_artifact(ctx.o("thumbnails.json"), "thumbnails")
    assert len(cards) == 3
    for c in cards:
        assert c["layout"] == "subject" and c["cutout"] is not None
        assert c["face_h"] is not None and 0.0 < c["face_h"] < 1.0


@ffmpeg_only
def test_screen_main_thumbnails_use_the_camera_presenter_over_screen_context(ctx_factory, tmp_path):
    """A screen-only main never wins over the analyzed presenter rush: all three templates keep the real cam face."""
    from rushes.pipeline import load_stages, run_stage

    ctx = _stage_ctx(ctx_factory, tmp_path, face=False, **{"matte.engine": "matte/fake-screen-cam"})
    cam = ctx.take / "take-cam.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0x5070a0:size=640x360:rate=10:duration=12"]
        + ["-pix_fmt", "yuv420p", cam],
        check=True,
    )
    ing = read_artifact(ctx.w("ingest.json"), "ingest") | {"cam": str(cam), "offsets": {"cam": 0.0}}
    write_artifact(ctx.w("ingest.json"), "ingest", ing)
    ana = read_artifact(ctx.w("analysis.json"), "analysis")
    faces = [
        {"t": t / 2, "box": [0.38, 0.12, 0.24, 0.46], "score": 0.95, "yaw": 0.0, "pitch": 0.0, "frontal": True, "n": 1}
        for t in range(24)
    ]
    cam_track = dict(ana["rushes"]["main"])
    cam_track |= {
        "rush": cam.name,
        "faces": faces,
        "samples": len(faces),
        "face_engine": "face/fake",
        "face_reason": None,
        "face_stats": {"samples": len(faces), "found": 1.0, "present": 1.0, "median_box": faces[0]["box"], "jitter": 0.0},
        "frontal": {"share": 1.0, "of_faces": 1.0, "yaw_max": 0.35, "pitch_max": 0.5},
    }
    ana["rushes"]["cam"] = cam_track
    write_artifact(ctx.w("analysis.json"), "analysis", ana)
    model_text = ["Hidden change", "Watch this detail", "3 steps needed"]
    write_artifact(ctx.w("thumb_text.json"), "thumb_text", model_text)
    write_artifact(
        ctx.w("copy.json"),
        "copy",
        {
            "thumb_scores": [{"text": text, "source": "local"} for text in model_text],
            "thumb_source": {"tier": "local", "why": "synthetic model tier", "llm_configured": True},
        },
    )
    eng = fake_matte("disc", id="matte/fake-screen-cam")
    MATTE.register(eng)
    try:
        assert run_stage(ctx, load_stages()["thumbnails"])
    finally:
        MATTE._engines.pop(eng.manifest.id, None)  # noqa: SLF001
    cards = read_artifact(ctx.o("thumbnails.json"), "thumbnails")
    assert {c["template"] for c in cards} == {f"thumbnail/{t}" for t in TEMPLATES}
    assert {c["concept"] for c in cards} == {"screen-grid", "screen-callout", "reaction-stat"}
    assert all(c["layout"] == "subject" and c["subject_role"] == "cam" for c in cards)
    assert all(c["source_t"] is not None and c["cutout"] for c in cards)
    assert len({c["text"].lower() for c in cards}) == 3
    assert sum(c["text_source"] == "configured" for c in cards) <= 1
    assert all(c["text_source"] in ("configured", "local") and c["gates"]["text_from_llm_tier"] for c in cards)
    assert all(c["frame_scores"]["eye_contact"]["pass"] and "expression" in c["frame_scores"] for c in cards)
    by_concept = {c["concept"]: c["layout_signature"] for c in cards}
    assert by_concept["screen-grid"]["face"][0] < 0.5 < by_concept["screen-grid"]["text"][0]
    assert by_concept["screen-callout"]["face"][0] > 0.62 > by_concept["screen-callout"]["text"][0]
    assert by_concept["reaction-stat"]["face"][0] > 0.58 > by_concept["reaction-stat"]["text"][0]
    assert all(c["gates"]["head_margin"] and c["gates"]["concept_layout"] for c in cards)
    screen = next(c for c in cards if c["concept"] == "screen-callout")
    grid = next(c for c in cards if c["concept"] == "screen-grid")
    stat = next(c for c in cards if c["concept"] == "reaction-stat")
    assert all(c["context_t"] is not None and 2.0 <= c["context"]["zoom"] <= 3.0 for c in cards)
    assert screen["gates"]["no_os_chrome"] and screen["marker"]
    assert grid["context"]["backdrop"]["kind"] == "screen-grid"
    assert stat["context"]["backdrop"]["kind"] == "stat"
    assert stat["text"].startswith("3 ") and stat["gates"]["stat_grounded"]


def test_still_templates_are_exempt_from_the_exit_rule(tmp_path):
    import shutil

    for name in TEMPLATES:  # stills have no exit: no data-exit wrapper, and the lint does not ask for one
        d = BUILTIN_DIR / "thumbnail" / name
        assert "data-exit" not in (d / "index.html").read_text() and lint_template(d) == []
    g = tmp_path / "g"
    shutil.copytree(BUILTIN_DIR / "lower-third" / "clean", g)  # a motion template still needs it
    (g / "index.html").write_text((g / "index.html").read_text().replace("data-exit", "data-gone"))
    assert any("data-exit" in e for e in lint_template(g))


def _redact(ctx, windows: list[tuple[float, float]]) -> None:  # noqa: ANN001
    boxes = [{"rush": "main", "t0": a, "t1": b, "x": 0.1, "y": 0.1, "w": 0.2, "h": 0.1} for a, b in windows]
    ctx.w("redact.json").write_text(json.dumps({"schema": "rushes.redact/1", "boxes": boxes}))


@ffmpeg_only
def test_thumbnails_never_pick_a_redacted_frame(ctx_factory, tmp_path):
    from rushes.pipeline import load_stages, run_stage

    ctx = _stage_ctx(ctx_factory, tmp_path, face=False)
    _redact(ctx, [(0.0, 7.0)])  # output seconds 0-7 show a secret
    assert run_stage(ctx, load_stages()["thumbnails"])
    cards = read_artifact(ctx.o("thumbnails.json"), "thumbnails")
    assert cards and all(c["source_t"] is not None and c["source_t"] > 7.0 for c in cards)

    ctx2 = _stage_ctx(ctx_factory, tmp_path / "b", face=False)
    _redact(ctx2, [(0.0, 12.0)])  # everything: no frame may be shown
    assert run_stage(ctx2, load_stages()["thumbnails"]), json.loads((ctx2.outdir / "state.json").read_text())["stages"][
        "thumbnails"
    ].get("error")
    cards = read_artifact(ctx2.o("thumbnails.json"), "thumbnails")
    assert len(cards) == 3
    for c in cards:
        assert c["source_t"] is None and c["layout"] == "text" and "redaction" in c["face_reason"]


@ffmpeg_only
def test_thumbnails_redaction_across_a_cut_gap(ctx_factory, tmp_path):
    from rushes.pipeline import load_stages, run_stage
    from rushes.stages.cut import timeline
    from rushes.stages.thumbnails import redaction_windows, usable

    ctx = _stage_ctx(ctx_factory, tmp_path, face=False)
    pieces = [{"src0": 0.0, "src1": 4.0, "sids": []}, {"src0": 8.0, "src1": 12.0, "sids": []}]
    timeline(pieces, 10.0)  # src 0-4 -> out 0-4, src 8-12 -> out 4-8
    edl = read_artifact(ctx.w("edl.json"), "edl") | {"pieces": pieces, "runtime": 8.0}
    write_artifact(ctx.w("edl.json"), "edl", edl)
    _redact(ctx, [(4.0, 6.0)])  # output 4-6 = source 8-10
    win = redaction_windows(ctx, pieces)
    assert win == [(pytest.approx(8.0), pytest.approx(10.0))]
    assert not usable(9.0, pieces, win) and usable(11.0, pieces, win) and not usable(6.0, pieces, win)
    assert run_stage(ctx, load_stages()["thumbnails"])
    for c in read_artifact(ctx.o("thumbnails.json"), "thumbnails"):
        t = c["source_t"]
        assert t is not None and not 8.0 <= t <= 10.0 and not 4.0 < t < 8.0, t
        assert json.loads(json.dumps(c)) == c  # plain JSON types only


def test_scorecard_is_plain_json_from_numpy_results(tmp_path):
    from rushes.thumbs.score import plain

    im, words = _text_image("Placeholder", 96, (60, 60))
    png = tmp_path / "t.png"
    im.save(png)
    words = [w | {"box": [np.int64(v) for v in w["box"]], "color": np.array(w["color"], np.uint8)} for w in words]
    card = scorecard(png, words, _spec("Placeholder") | {"face_box": [np.float32(500), np.float32(300), 200.0, 260.0]})
    json.dumps(card)  # no numpy bool / float32 left anywhere
    assert type(card["pass"]) is bool and type(card["corner_clear"]) is bool
    assert plain({"a": np.bool_(True), "b": [np.float32(1.5)], "c": np.arange(2)}) == {"a": True, "b": [1.5], "c": [0, 1]}


def test_expression_weight_strongly_prefers_energy_and_rejects_blinks():
    from rushes.thumbs.pick import expression_weight

    ear, mar = (0.30, 0.02), (0.04, 0.01)
    neutral = expression_weight({"ear": 0.30, "mar": 0.04, "smile": None}, ear, mar)
    smile = expression_weight({"ear": 0.30, "mar": 0.04, "smile": 0.9, "cheek": 0.8}, ear, mar)
    open_pause = expression_weight({"ear": 0.30, "mar": 0.40}, ear, mar, between_words=True)
    assert smile > 2 * neutral and open_pause == 0.0
    assert expression_weight({"ear": 0.20, "mar": 0.05, "smile": None}, ear, mar) == 0.0  # under 0.75 x median: blink


def test_thumbnails_key_follows_brand_fonts_and_the_cutout_matte_engine(ctx_factory, tmp_path):
    """The cut-out runs the matte engine and the text uses the brand fonts: both are part of the stage key."""
    from dataclasses import replace

    from rushes.pipeline import cache_key, load_stages

    fonts = tmp_path / "brandfonts"
    fonts.mkdir()
    (fonts / "Brand.ttf").write_bytes(b"font v1")
    eng = fake_matte("disc", id="matte/fake-key")
    MATTE.register(eng)
    try:
        ctx = ctx_factory(**{"thumbnails.count": 1, "matte.engine": "matte/fake-key", "brand_values.font_dir": str(fonts)})
        ctx.w("analysis.json").parent.mkdir(parents=True, exist_ok=True)  # a face in the take: the cut-out can run
        ctx.w("analysis.json").write_text(json.dumps({"rushes": {"main": {"faces": [{"t": 1.0, "box": [0.4, 0.2, 0.2, 0.3]}]}}}))
        st = load_stages()["thumbnails"]
        k1 = cache_key(ctx, st)
        assert cache_key(ctx, st) == k1  # stable
        eng.manifest = replace(eng.manifest, version="2")
        k2 = cache_key(ctx, st)
        assert k2 != k1  # a new matte engine version cuts the subject out differently
        (fonts / "Brand.ttf").write_bytes(b"font v2")
        assert cache_key(ctx, st) != k2  # a changed brand font file
    finally:
        MATTE._engines.pop(eng.manifest.id, None)  # noqa: SLF001


# ------------------------------------------------------------------------------------------------- the cut-out's key
class _Bound:
    def __init__(self, fp: str, changed: dict):
        self.fp, self.changed = fp, changed

    def fingerprint(self) -> str:
        return self.fp

    def resolved_changes(self, ctx) -> dict:  # noqa: ANN001
        return self.changed


def _key_ctx(ctx_factory, monkeypatch, faces: list, **values):
    from rushes.engines.select import Engines
    from rushes.stages import thumbnails as T

    ctx = ctx_factory(**{"thumbnails.count": 3, "matte.enabled": False, **values})
    ctx.w("analysis.json").parent.mkdir(parents=True, exist_ok=True)
    ctx.w("analysis.json").write_text(json.dumps({"rushes": {"main": {"faces": faces}}}))
    calls: list[dict] = []
    bound = [_Bound("fp1", {})]

    def spy(self, family, **kw):  # noqa: ANN001, ANN202
        calls.append({"family": family, **kw})
        return bound[0]

    monkeypatch.setattr(Engines, "select", spy)
    return T, ctx, calls, bound


def test_thumbs_key_selects_no_matte_when_no_cutout_can_run(ctx_factory, monkeypatch):
    """No face in the take: the cut-out never runs, so the key neither selects a matte engine nor asks a worker."""
    T, ctx, calls, _ = _key_ctx(ctx_factory, monkeypatch, faces=[{"t": 0.0, "box": None}])
    T._inputs(ctx)
    assert calls == [] and ctx.w(T.MATTE_FP).read_text().startswith("matte unused")


def test_thumbs_cutout_can_use_configured_remote_when_matte_stage_is_off(ctx_factory, monkeypatch):
    """The portrait cut-out always lets the matte selector consult a configured remote quality engine."""
    face = [{"t": 1.0, "box": [0.4, 0.2, 0.2, 0.3]}]
    T, ctx, calls, _ = _key_ctx(ctx_factory, monkeypatch, faces=face)
    T._inputs(ctx)
    assert calls == [{"family": "matte", "remote": None}]
    T, ctx, calls, _ = _key_ctx(ctx_factory, monkeypatch, faces=face, **{"matte.enabled": True})
    T._inputs(ctx)
    assert calls == [{"family": "matte", "remote": None}]


def test_thumbs_matte_fp_names_the_resolved_model(ctx_factory, monkeypatch):
    """Two machines whose "auto" resolves to different models never share the thumbnails key."""
    face = [{"t": 1.0, "box": [0.4, 0.2, 0.2, 0.3]}]
    T, ctx, _, bound = _key_ctx(ctx_factory, monkeypatch, faces=face)
    bound[0] = _Bound("fp1", {"model": "portrait"})
    T._inputs(ctx)
    a = ctx.w(T.MATTE_FP).read_text()
    bound[0] = _Bound("fp1", {"model": "general-lite"})
    T._inputs(ctx)
    b = ctx.w(T.MATTE_FP).read_text()
    assert "portrait" in a and "general-lite" in b and a != b


def _local_birefnet(ctx_factory, monkeypatch, **values):
    """A ctx whose cut-out would run BiRefNet on this machine's CPU, with onnxruntime there and no model downloaded."""
    import io

    from rushes.engines import matte_birefnet as MB
    from rushes.events import Events
    from rushes.stages import thumbnails as T

    biref = MATTE.engines()["matte/birefnet"]
    monkeypatch.setattr(biref, "_probe", lambda b: b == "cpu")
    real = MB.importlib.util.find_spec
    monkeypatch.setattr(MB.importlib.util, "find_spec", lambda n, *a: object() if n == "onnxruntime" else real(n, *a))
    ctx = ctx_factory(**{"matte.engine": "matte/birefnet", "matte.enabled": False, **values})
    sink = io.StringIO()
    ctx.events = Events(sinks=[sink], throttle_s=0.0, work_file=False)
    ctx.events.start_run(ctx.outdir, ["thumbnails"], take="take", profile="t")
    ctx.events.stage_start("thumbnails")
    ctx.stage = "thumbnails"
    return T, ctx, sink


def test_thumbs_cutout_without_its_model_degrades_with_a_notice(ctx_factory, monkeypatch):
    from rushes import models

    logs: list[str] = []
    monkeypatch.setattr(models, "log", logs.append)
    T, ctx, sink = _local_birefnet(ctx_factory, monkeypatch)
    matte, reason = T._cutout_engine(ctx)
    assert matte is None and reason == "model birefnet-portrait is not downloaded"
    evs = [json.loads(x) for x in sink.getvalue().splitlines()]
    (n,) = [e for e in evs if e["type"] == "notice"]
    assert n["fix"] == "rushes models fetch birefnet-portrait" and n["models"] == ["birefnet-portrait"]
    assert any(x.startswith("WARNING: thumbnails: no subject cut-out") for x in logs)


def test_thumbs_cutout_fetches_its_model_under_auto_fetch_core(ctx_factory, monkeypatch):
    from rushes import models

    fetched: list[str] = []
    monkeypatch.setattr(models, "fetch", lambda mid, **k: fetched.append(mid) or Path("/x"))
    T, ctx, sink = _local_birefnet(ctx_factory, monkeypatch, **{"models.auto_fetch_core": True})
    matte, reason = T._cutout_engine(ctx)
    assert reason is None and matte.manifest.id == "matte/birefnet" and fetched == ["birefnet-portrait"]
    assert not [x for x in sink.getvalue().splitlines() if '"notice"' in x]


@ffmpeg_only
def test_cutout_moves_to_the_local_choice_when_a_worker_only_engine_refuses(tmp_path):
    """Review round 1 (#26): the cut-out's engine was chosen because only the worker can run it; the worker refuses
    (busy) at run time, so the cut-out uses the local choice instead of losing the subject."""
    from rushes.engines import EngineError

    class Refuses:
        manifest = fake_matte("disc", id="matte/worker-only").manifest

        def probe(self, b):  # noqa: ANN001, ANN201
            return True

        def run(self, req, ctx):  # noqa: ANN001, ANN201
            raise EngineError("unavailable", "remote worker busy: a game is running")

    frame = tmp_path / "frame.png"
    Image.new("RGB", (640, 360), (90, 120, 150)).save(frame)
    local = fake_matte("disc", id="matte/local-choice")
    bound = BoundEngine(Refuses(), ("remote:cuda",))
    bound.local = BoundEngine(local, ("cpu",))
    png, info = cutout(frame, bound)
    assert info["engine"] == "matte/local-choice" and info["backend"] == "cpu" and Image.open(png).mode == "RGBA"
    bound.local = None
    with pytest.raises(EngineError):
        cutout(frame, bound)
