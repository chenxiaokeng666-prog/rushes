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
from rushes.thumbs.cutout import cutout, upscale
from rushes.thumbs.pick import pick_frames
from rushes.thumbs.score import scorecard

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
    assert card["ocr_320"] == 1
    assert card["contrast_min"] >= 4.5 and card["corner_clear"] and card["greyscale_ok"]
    assert card["words"] == 3 and card["pass"] is True
    for k in ("ocr_320", "contrast_min", "words", "face_h", "corner_clear", "greyscale_ok", "clutter", "pass", "score"):
        assert k in card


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
    assert ids == {"thumbnails/hyperframes-still", "thumbnails/pillow", "thumbnails/playwright"}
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
    picks = pick_frames(_analysis(rows, offset=1.5), rush, 3)
    assert len(picks) == 3
    for p in picks:
        take_t = p - 1.5  # pick_frames answers in rush time
        assert not 10 <= take_t < 15 and not 30 <= take_t < 32
    assert min(abs(a - b) for i, a in enumerate(picks) for b in picks[i + 1 :]) >= 2.0

    none = pick_frames(_analysis([_row(i / 2, None, None) for i in range(80)]), rush, 2)
    assert len(none) == 2  # no face anywhere: sharp, well-exposed frames instead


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


def test_text_behind_occlusion_rules(tmp_path):
    scene, _ = _scene(tmp_path)
    occ = scene["occlusion"]
    if scene["depth"] == "behind":
        assert occ["max_letter_hidden"] <= 0.30
        assert occ["first_letter_hidden"] == 0.0
    else:
        assert scene["depth"] == "flat"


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
def _stage_ctx(ctx_factory, tmp_path: Path, face: bool, **values):  # noqa: ANN001, ANN202
    from rushes.stages.cut import timeline

    vals = {"thumbnails.count": 3, "thumbnails.width": W, "thumbnails.height": H, "thumbnails.text": "Placeholder headline"}
    vals |= {"thumbnails.max_words": 4, "thumbnails.engine": "thumbnails/pillow", "thumbnails.min_contrast": 4.5}
    vals |= {"thumbnails.face_range": [0.20, 0.55], "matte.engine": "auto"}
    vals |= {"thumbnails.templates": [f"thumbnail/{t}" for t in TEMPLATES], "stages.skip": []}
    ctx = ctx_factory(**{**vals, **values})
    main = ctx.take / "take.mp4"
    runtime = 12.0
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size=640x360:rate=10:duration={runtime}"]
        + ["-pix_fmt", "yuv420p", main],
        check=True,
    )
    ing = {"main": str(main), "cam": None, "audio_file": None, "duration": runtime, "width": 640, "height": 360}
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
        assert Image.open(c["feed"]).size[0] == 320
        assert c["engine"] == "thumbnails/pillow"
        assert {"ocr_320", "contrast_min", "corner_clear", "greyscale_ok", "clutter", "score"} <= set(c)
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
