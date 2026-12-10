"""graphics: HTML templates rendered as alpha clips by a pinned, telemetry-free HyperFrames (DESIGN 10.13, ADR 0008)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from rushes import overlays, tools
from rushes.artifacts import read_artifact, write_artifact
from rushes.engines.graphics import GRAPHICS, GraphicsReq, fake_engine
from rushes.media import count_frames, probe, video_stream
from rushes.pipeline import LAYERS, STAGE_NAMES, load_stages, run_stage
from rushes.templates import BUILTIN_DIR, resolve
from rushes.templates.lint import lint_template

from .conftest import has_ffmpeg

ffmpeg_only = pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
GOLDEN = Path(__file__).parent / "golden"
FPS = 30.0
KINDS = ("lower-third", "link-card", "chapter-card", "end-card", "source-card", "subscribe")


@pytest.fixture
def fake_graphics():
    eng = fake_engine()
    GRAPHICS.register(eng)
    yield eng
    GRAPHICS._engines.pop(eng.manifest.id, None)  # noqa: SLF001


def _copy(name: str, tmp_path: Path) -> Path:
    dst = tmp_path / name.replace("/", "-")
    shutil.copytree(resolve(name), dst)
    return dst


# ------------------------------------------------------------------------------------------------- template lint
@pytest.mark.parametrize("kind", KINDS)
def test_builtin_templates_lint_clean(kind):
    assert lint_template(BUILTIN_DIR / kind / "clean") == []


def test_surface_and_text_reveal_within_two_frames():
    from rushes.engines.graphics import schedule
    from rushes.templates import load_spec

    starts = [x[0] for x in schedule(load_spec(resolve("link-card/clean")), ["heavy", "normal", "light"], FPS)]
    assert max(starts) - min(starts) <= 2 / FPS + 1e-9


def test_template_lint_rejects_remote_url(tmp_path):
    d = _copy("lower-third/clean", tmp_path)
    html = d / "index.html"
    html.write_text(html.read_text().replace("</body>", '<img src="https://cdn.example.com/logo.png"></body>'))
    errs = lint_template(d)
    assert any("remote" in e and "https://cdn.example.com/logo.png" in e for e in errs), errs

    d2 = _copy("lower-third/clean", tmp_path / "b")
    css = "<style>@font-face { font-family: X; src: url(http://fonts.example.org/x.woff2); }</style></head>"
    (d2 / "index.html").write_text((d2 / "index.html").read_text().replace("</head>", css))
    assert any("remote" in e for e in lint_template(d2))


def test_template_lint_rejects_linear_ease(tmp_path):
    d = _copy("lower-third/clean", tmp_path)
    spec = json.loads((d / "params.json").read_text())
    spec["motion"]["arrive"]["ease"] = "linear"
    (d / "params.json").write_text(json.dumps(spec))
    errs = lint_template(d)
    assert any("linear" in e and "arrive" in e for e in errs), errs

    d2 = _copy("lower-third/clean", tmp_path / "b")
    css = "<style>.x { background: linear-gradient(#000, #111); transition: transform 0.2s linear; }</style></head>"
    (d2 / "index.html").write_text((d2 / "index.html").read_text().replace("</head>", css))
    errs2 = lint_template(d2)
    assert len([e for e in errs2 if "linear" in e]) == 1, errs2  # the gradient is fine, the timing function is not

    d3 = _copy("lower-third/clean", tmp_path / "c")
    spec = json.loads((d3 / "params.json").read_text())
    spec["motion"]["exit"]["ease"] = "power4.out"  # an exit must mirror the arrival: power4.in
    spec["motion"]["weights"]["heavy"]["travel"] = 0.3  # over 12 % of the frame
    (d3 / "params.json").write_text(json.dumps(spec))
    errs3 = lint_template(d3)
    assert any("exit" in e and "power4.in" in e for e in errs3), errs3
    assert any("travel" in e for e in errs3), errs3


# ------------------------------------------------------------------------------------------------- cues and placement
def _ctx(ctx_factory, *, words=(), sentences=(), chapters=(), runtime=60.0, face=None, **values):  # noqa: ANN001
    from rushes.stages.cut import timeline

    vals = {"graphics.enabled": True, "graphics.engine": "graphics/fake", "render.width": 1280, "render.height": 720}
    vals |= {"stages.skip": [], "graphics.min_gap": 20.0, "graphics.hold": 5.0, "graphics.style": "clean"}
    vals |= {"graphics.link_cards": False, "graphics.chapter_cards": False, "graphics.links": {}}
    vals |= {"graphics.lower_third": {"template": "", "at": "first_sentence", "title": "", "subtitle": ""}}
    vals |= {"graphics.end_card": {"template": "", "title": "", "subtitle": ""}}
    ctx = ctx_factory(**{**vals, **values})
    main = ctx.take / "take.mp4"
    main.write_bytes(b"")
    ing = {"main": str(main), "cam": None, "audio_file": None, "duration": runtime, "width": 1280, "height": 720}
    ing |= {"fps": FPS, "codec": "h264", "rotation": 0, "audio_streams": 0, "offsets": {}, "warnings": []}
    write_artifact(ctx.w("ingest.json"), "ingest", ing)
    pieces = [{"src0": 0.0, "src1": runtime, "sids": [s["id"] for s in sentences]}]
    timeline(pieces, FPS)
    edl = {"engine": "words", "fps": FPS, "out_fps": FPS, "source": str(main), "pieces": pieces, "runtime": runtime}
    edl |= {"source_duration": runtime, "cut_sentences": [], "kept_sentences": [s["id"] for s in sentences]}
    edl |= {"chapters": list(chapters), "reject": [], "warnings": []}
    write_artifact(ctx.w("edl.json"), "edl", edl)
    write_artifact(ctx.w("words.json"), "words", list(words))
    write_artifact(ctx.w("sentences.json"), "sentences", list(sentences))
    if face is not None:
        rows = [
            {"t": float(t), "box": face, "score": 0.9, "yaw": 0.0, "pitch": 0.0, "frontal": True, "n": 1}
            for t in range(int(runtime))
        ]
        rush = {"rush": main.name, "offset": 0.0, "samples": len(rows), "size": [1280, 720], "face_engine": "face/fake"}
        rush |= {"face_reason": None, "faces": rows, "scenes": [], "activity": []}
        rush["face_stats"] = {"samples": len(rows), "found": 1.0, "present": 1.0, "median_box": face, "jitter": 0.0}
        rush["frontal"] = {"share": 1.0, "of_faces": 1.0, "yaw_max": 0.35, "pitch_max": 0.5}
        write_artifact(ctx.w("analysis.json"), "analysis", {"fps": 1.0, "width": 320, "rushes": {"main": rush}})
    return ctx


def _said(text: str, t0: float, step: float = 0.3) -> list[dict]:
    return [{"w": w, "t0": round(t0 + i * step, 3), "t1": round(t0 + i * step + 0.25, 3)} for i, w in enumerate(text.split())]


def test_link_card_once_per_link_and_min_gap(ctx_factory):
    from rushes.stages.graphics import cues

    words = (
        _said("see the example docs page", 5.0)
        + _said("and the sample repo too", 12.0)
        + _said("again the sample repo here", 30.0)
        + _said("the example docs once more", 40.0)
    )
    links = {
        "example docs": {"label": "Example docs", "url": "https://example.org/docs"},
        "sample repo": {"label": "Sample repo", "url": "https://example.org/repo"},
    }
    ctx = _ctx(ctx_factory, words=words, runtime=60.0, **{"graphics.link_cards": True, "graphics.links": links})
    got = [(c["params"]["label"], round(c["out0"], 2)) for c in cues(ctx) if c["kind"] == "link-card"]
    # example docs at 5.6 s; sample repo first said 7 s later (< min_gap), so its next mention (30.6 s); never twice
    assert got == [("Example docs", 5.6), ("Sample repo", 30.6)]
    for c in cues(ctx):
        assert "://" not in c["params"]["url"]  # shown without the scheme
        assert c["template"] == "link-card/clean"
        assert c["f1"] - c["f0"] == round(c["out1"] * FPS) - round(c["out0"] * FPS)  # on the output frame grid


def test_link_mention_that_cannot_show_does_not_use_up_the_link(ctx_factory, monkeypatch):
    from rushes.stages import graphics as gs

    real, calls = gs.load_spec, {"n": 0}

    def first_link_card_cannot_fit(d):  # noqa: ANN001
        spec = real(d)
        if spec["kind"] == "link-card":
            calls["n"] += 1
            if calls["n"] == 1:  # the first mention is skipped (its card cannot be shown)
                spec = {**spec, "hold": {"min": 59.0, "max": 60.0}}
        return spec

    monkeypatch.setattr(gs, "load_spec", first_link_card_cannot_fit)
    words = _said("see the example docs page", 5.0) + _said("the example docs again", 30.0)
    links = {"example docs": {"label": "Example docs", "url": "https://example.org/docs"}}
    ctx = _ctx(ctx_factory, words=words, runtime=60.0, **{"graphics.link_cards": True, "graphics.links": links})
    got = [round(c["out0"], 2) for c in gs.cues(ctx) if c["kind"] == "link-card"]
    assert got == [30.3]  # neither marked shown nor counted for min_gap by the skipped mention


def test_subscribe_uses_first_salient_sentence_end_after_twenty_percent(ctx_factory):
    from rushes.stages.graphics import cues

    sents = [
        {"id": 0, "t0": 17.0, "t1": 19.0, "text": "Setup."},
        {"id": 1, "t0": 22.0, "t1": 24.0, "text": "Useful, but not the key point."},
        {"id": 2, "t0": 27.0, "t1": 29.0, "text": "The first key point."},
        {"id": 3, "t0": 34.0, "t1": 36.0, "text": "A later key point."},
    ]
    ctx = _ctx(ctx_factory, sentences=sents, runtime=100.0, **{"graphics.subscribe": True})
    ctx.w("salience.json").write_text(
        json.dumps({"sentences": [{"sid": 1, "score": 0.69}, {"sid": 2, "score": 0.8}, {"sid": 3, "score": 0.95}]})
    )
    got = [c for c in cues(ctx) if c["kind"] == "subscribe"]
    assert len(got) == 1
    assert got[0]["out0"] == pytest.approx(29.0)
    assert got[0]["out1"] == pytest.approx(32.0)
    assert got[0]["anchor"] == {"sid": 2}
    assert "salience 0.80" in got[0]["why"]


def test_subscribe_without_salience_snaps_thirty_percent_to_sentence_end(ctx_factory):
    from rushes.stages.graphics import cues

    sents = [
        {"id": 0, "t0": 22.0, "t1": 27.0, "text": "Before the target."},
        {"id": 1, "t0": 28.0, "t1": 31.0, "text": "Nearest the target."},
        {"id": 2, "t0": 38.0, "t1": 40.0, "text": "Later."},
    ]
    ctx = _ctx(ctx_factory, sentences=sents, runtime=100.0, **{"graphics.subscribe": True})
    (cue,) = [c for c in cues(ctx) if c["kind"] == "subscribe"]
    assert cue["out0"] == pytest.approx(31.0)
    assert cue["anchor"] == {"sid": 1}
    assert "30%" in cue["why"]


def test_subscribe_ignores_cut_sentences(ctx_factory):
    from rushes.stages.graphics import cues

    sents = [
        {"id": 0, "t0": 27.0, "t1": 30.0, "text": "This sentence is cut."},
        {"id": 1, "t0": 37.0, "t1": 40.0, "text": "This sentence is kept."},
    ]
    ctx = _ctx(ctx_factory, sentences=sents, runtime=100.0, **{"graphics.subscribe": True})
    edl = read_artifact(ctx.w("edl.json"), "edl")
    edl["cut_sentences"] = [0]
    edl["kept_sentences"] = [1]
    write_artifact(ctx.w("edl.json"), "edl", edl)

    (cue,) = [c for c in cues(ctx) if c["kind"] == "subscribe"]
    assert cue["out0"] == pytest.approx(40.0)
    assert cue["anchor"] == {"sid": 1}


def test_subscribe_requires_pause_after_sentence_end(ctx_factory):
    from rushes.stages.graphics import cues

    sents = [
        {"id": 0, "t0": 27.0, "t1": 30.0, "text": "A sentence boundary without a pause."},
        {"id": 1, "t0": 30.05, "t1": 34.0, "text": "Speech continues immediately."},
        {"id": 2, "t0": 38.0, "t1": 40.0, "text": "Then there is a pause."},
    ]
    words = [
        {"w": "boundary", "t0": 29.7, "t1": 30.0},
        {"w": "speech", "t0": 30.05, "t1": 30.3},
        {"w": "immediately", "t0": 33.7, "t1": 34.0},
        {"w": "pause", "t0": 39.7, "t1": 40.0},
    ]
    ctx = _ctx(ctx_factory, words=words, sentences=sents, runtime=100.0, **{"graphics.subscribe": True})

    (cue,) = [c for c in cues(ctx) if c["kind"] == "subscribe"]
    assert cue["out0"] == pytest.approx(34.0)
    assert cue["anchor"] == {"sid": 1}


def test_subscribe_moves_past_broll_and_other_graphics(ctx_factory):
    from rushes.stages.graphics import cues

    sents = [
        {"id": 0, "t0": 26.0, "t1": 30.0, "text": "Target under B-roll."},
        {"id": 1, "t0": 32.0, "t1": 35.0, "text": "Target under a chapter card."},
        {"id": 2, "t0": 39.0, "t1": 42.0, "text": "First clear sentence."},
    ]
    ctx = _ctx(
        ctx_factory,
        sentences=sents,
        chapters=[{"t": 0.0, "title": "Opening"}, {"t": 35.0, "title": "Next"}],
        runtime=100.0,
        **{"graphics.subscribe": True, "graphics.chapter_cards": True},
    )
    span = {
        "id": "broll:0123456789",
        "key": ["insert", 28000],
        "insert": "insert",
        "phrase": "target",
        "src": 28.0,
        "f0": 840,
        "f1": 990,
        "out0": 28.0,
        "out1": 33.0,
        "layout": "screen",
        "playback": "restart",
        "overrun": "hold",
        "reason": "test span",
    }
    write_artifact(ctx.w("broll.json"), "broll", {"spans": [span], "dropped": []})
    (cue,) = [c for c in cues(ctx) if c["kind"] == "subscribe"]
    assert cue["out0"] == pytest.approx(42.0)
    assert cue["anchor"] == {"sid": 0}  # decision id stays tied to the value point when collision avoidance moves it
    assert "clear" in cue["why"]


def test_subscribe_short_video_is_skipped_with_reason(ctx_factory):
    from rushes.stages.graphics import _cues

    sents = [{"id": 0, "t0": 17.0, "t1": 20.0, "text": "A point."}]
    ctx = _ctx(ctx_factory, sentences=sents, runtime=32.0, **{"graphics.subscribe": True})
    todo, skipped = _cues(ctx)
    assert not [c for c in todo if c["kind"] == "subscribe"]
    (reason,) = [s["reason"] for s in skipped if s["kind"] == "subscribe"]
    assert "first and last 15 s" in reason


def test_subscribe_feedback_time_override_moves_same_anchor(ctx_factory):
    from rushes.stages.graphics import cues

    sents = [
        {"id": 0, "t0": 26.0, "t1": 30.0, "text": "The value point."},
        {"id": 1, "t0": 44.0, "t1": 47.0, "text": "Later."},
    ]
    ctx = _ctx(ctx_factory, sentences=sents, runtime=100.0, **{"graphics.subscribe": True})
    (ctx.take / "edits.json").write_text(
        json.dumps({"schema": "rushes.edits/2", "graphics": [{"kind": "subscribe", "sid": 0, "time": 42.5}]})
    )
    (cue,) = [c for c in cues(ctx) if c["kind"] == "subscribe"]
    assert cue["out0"] == pytest.approx(42.5)
    assert cue["anchor"] == {"sid": 0}


def test_subscribe_edits_overlay_suppresses_automatic_cue(ctx_factory):
    from rushes.stages.graphics import cues

    sents = [
        {"id": 0, "t0": 18.0, "t1": 22.0, "text": "An explicit subscribe point."},
        {"id": 1, "t0": 27.0, "t1": 30.0, "text": "The automatic target."},
        {"id": 2, "t0": 38.0, "t1": 40.0, "text": "A later point."},
    ]
    ctx = _ctx(ctx_factory, sentences=sents, runtime=100.0, **{"graphics.subscribe": True})
    (ctx.take / "edits.json").write_text(
        json.dumps(
            {
                "schema": "rushes.edits/2",
                "overlays": [{"sid": 0, "kind": "subscribe", "params": {}}],
            }
        )
    )

    got = [c for c in cues(ctx) if c["kind"] == "subscribe"]
    assert len(got) == 1
    assert got[0]["anchor"] == {"sid": 0, "k": 0}


@ffmpeg_only
def test_subscribe_template_renders_and_registers_for_caption_avoidance(ctx_factory, fake_graphics):
    sents = [
        {"id": 0, "t0": 15.5, "t1": 18.0, "text": "The first useful point."},
        {"id": 1, "t0": 25.0, "t1": 27.0, "text": "More detail."},
    ]
    ctx = _ctx(ctx_factory, sentences=sents, runtime=60.0, **{"graphics.subscribe": True})
    assert run_stage(ctx, load_stages()["graphics"])
    doc = read_artifact(ctx.w("graphics.json"), "graphics")
    (cue,) = doc["cues"]
    assert cue["kind"] == "subscribe" and cue["template"] == "subscribe/clean"
    assert cue["frames"] == round(3.0 * FPS) and cue["reason"]
    (overlay,) = [o for o in overlays.load(ctx) if o["owner"] == "graphics"]
    assert overlay["id"] == cue["id"] and overlay["out0"] == cue["out0"] and overlay["out1"] == cue["out1"]


def test_graphic_avoids_face_and_camoverlay(ctx_factory, fake_graphics):
    from rushes.stages.graphics import place

    cue = {"kind": "lower-third", "size": (0.4, 0.2), "anchors": ["bottom-left", "bottom-right", "top-left", "top-right"]}
    face = (0.02, 0.6, 0.3, 0.38)  # bottom-left
    cam = (0.66, 0.66, 0.3, 0.3)  # a camera picture-in-picture, bottom-right
    box = place(cue, [face], [cam], 1280, 720)
    assert box is not None
    assert not _overlap(box, face) and not _overlap(box, cam)
    assert box[1] < 0.5  # both bottom corners are taken: a top corner
    assert place(cue, [(0, 0, 1, 1)], [], 1280, 720) is None  # nowhere clear

    if not has_ffmpeg():
        pytest.skip("needs ffmpeg")
    sents = [{"id": 0, "t0": 1.0, "t1": 4.0, "text": "Hello there."}, {"id": 1, "t0": 4.5, "t1": 9.0, "text": "More."}]
    lt = {"template": "lower-third/clean", "at": "first_sentence", "title": "Lower third title", "subtitle": "Subtitle"}
    ctx = _ctx(ctx_factory, sentences=sents, runtime=12.0, face=list(face), **{"graphics.lower_third": lt})
    ctx.stage = "camoverlay"  # V6 is not built yet: a registered box stands in for it
    overlays.register(ctx, "cam-0000", "camoverlay", 0.0, 12.0, cam, None, 10)
    ctx.stage = None
    stages = load_stages()
    assert run_stage(ctx, stages["graphics"])
    doc = read_artifact(ctx.w("graphics.json"), "graphics")
    assert [c["kind"] for c in doc["cues"]] == ["lower-third"]
    assert doc["cues"][0]["anchor"] == {"sid": 0}  # kept for the review pack's decision id
    mine = [o for o in overlays.load(ctx) if o["owner"] == "graphics"]
    assert len(mine) == 1
    b = mine[0]["box"]
    placed = (b["x"], b["y"], b["w"], b["h"])
    assert not _overlap(placed, face) and not _overlap(placed, cam)
    assert mine[0]["out0"] == pytest.approx(1.0) and Path(mine[0]["clip"]).is_file()
    assert any(o["owner"] == "camoverlay" for o in overlays.load(ctx))  # the other stage's file is untouched


def _overlap(a, b) -> bool:  # noqa: ANN001
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def test_graphics_stage_sits_before_captions_and_is_off_by_default(ctx_factory):
    assert STAGE_NAMES.index("skin") < STAGE_NAMES.index("graphics") < STAGE_NAMES.index("captions")
    assert LAYERS["graphics"] == "picture"
    ctx = _ctx(ctx_factory, **{"graphics.enabled": False})
    ctx.stage = "graphics"
    overlays.register(ctx, "gfx-old", "graphic", 0.0, 1.0, (0, 0, 0.1, 0.1), None, 20)  # left from an earlier run
    ctx.stage = None
    assert run_stage(ctx, load_stages()["graphics"])
    doc = read_artifact(ctx.w("graphics.json"), "graphics")
    assert doc["cues"] == [] and "graphics.enabled" in doc["reason"]
    assert overlays.load(ctx) == []  # the stage owns its file: cleared at start


def test_graphics_ignores_corrupt_later_overlay_manifest(ctx_factory):
    from rushes.stages.graphics import _overlay_boxes

    ctx = _ctx(ctx_factory, **{"chapters.strip": True})
    manifest = ctx.w("overlays") / "chapterstrip.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("{not valid json")

    assert _overlay_boxes(ctx, 0.0, 10.0) == []


# ------------------------------------------------------------------------------------------------- engines
@ffmpeg_only
def test_fake_engine_clip_has_alpha_and_exact_frames(tmp_path):
    from rushes.engines.ports import EngineCtx

    eng = fake_engine()
    fps = 30000 / 1001
    req = GraphicsReq(resolve("lower-third/clean"), {"title": "Lower third title"}, 1.3, fps, 320, 96)
    res = eng.run(req, EngineCtx(backend="cpu", scratch=tmp_path, params={}, log=lambda s: None))
    assert res.frames == round(1.3 * fps) == 39
    assert count_frames(res.clip) == 39
    vs = video_stream(probe(res.clip))
    assert vs["pix_fmt"] in ("yuva444p10le", "yuva444p12le", "yuva420p") and (vs["width"], vs["height"]) == (320, 96)
    first, mid, last = _rgba(res.clip, 0), _rgba(res.clip, 20), _rgba(res.clip, 38)
    assert mid[..., 3].max() == 255 and mid[0, 0, 3] == 0  # the card is on, its surroundings stay transparent
    top = lambda a: int(np.argmax(a[..., 3].max(axis=1) > 0)) if a[..., 3].any() else a.shape[0]
    assert top(first) > top(mid)  # it arrives from below (binary opacity: on, displaced, at its first frame)
    assert top(last) <= top(mid)  # and exits onward, upward


@ffmpeg_only
def test_conform_pads_short_render_with_transparent_frame_and_fails_beyond(tmp_path):
    from rushes.engines.graphics import conform
    from rushes.engines.ports import EngineCtx, EngineError

    req = GraphicsReq(resolve("lower-third/clean"), {"title": "T"}, 1.0, FPS, 160, 64)
    res = fake_engine().run(req, EngineCtx(backend="cpu", scratch=tmp_path, params={}, log=lambda s: None))
    assert res.frames == 30 and _rgba(res.clip, 29)[..., 3].max() == 255  # the card is visible on its last frame
    assert conform(res.clip, 31, FPS) == 30
    assert count_frames(res.clip) == 31
    assert _rgba(res.clip, 30)[..., 3].max() == 0  # the added frame is transparent, not a clone of the card
    with pytest.raises(EngineError) as e:
        conform(res.clip, 34, FPS)  # 3 frames short
    assert e.value.envelope_kind == "gate_failed"


def test_template_lint_checks_accent_text_contrast_and_exit_wrapper(tmp_path):
    d = _copy("chapter-card/clean", tmp_path)
    spec = json.loads((d / "params.json").read_text())
    spec["colors"]["accent"] = "#2a2d33"  # dark accent on a dark surface: the eyebrow text vanishes
    (d / "params.json").write_text(json.dumps(spec))
    assert any("accent contrast" in e for e in lint_template(d))
    d2 = _copy("lower-third/clean", tmp_path / "b")
    spec = json.loads((d2 / "params.json").read_text())
    spec["colors"]["accent"] = "#2a2d33"  # the lower third uses the accent only for its bar: allowed
    (d2 / "params.json").write_text(json.dumps(spec))
    assert lint_template(d2) == []
    (d2 / "index.html").write_text((d2 / "index.html").read_text().replace(" data-exit", ""))
    assert any("data-exit" in e for e in lint_template(d2))


def test_status_asks_for_reinstall_when_lockfile_changed(tmp_path, monkeypatch):
    d = tmp_path / "hf"
    (d / "node_modules" / "hyperframes" / "bin").mkdir(parents=True)
    (d / "node_modules" / "hyperframes" / "package.json").write_text(json.dumps({"version": tools.HYPERFRAMES_PIN}))
    tools.hyperframes_bin(d).write_text("")
    exe = d / "chrome" / "chrome-headless-shell"
    exe.parent.mkdir()
    exe.write_text("")
    man = {"chrome": str(exe), "lock_sha256": "0" * 64}
    (d / tools.MANIFEST).write_text(json.dumps(man))
    monkeypatch.setenv("RUSHES_HYPERFRAMES_DIR", str(d))
    monkeypatch.setattr(tools, "find_node", lambda d=None: ("/usr/bin/node", ""))
    st = tools.hyperframes_status()
    assert not st["ok"] and "reinstall" in st["reason"]
    man["lock_sha256"] = tools._sha256(tools.LOCK_DIR / "package-lock.json")  # noqa: SLF001
    (d / tools.MANIFEST).write_text(json.dumps(man))
    assert tools.hyperframes_status()["ok"]


def _rgba(clip: Path, n: int) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(clip), "-vf", f"select=eq(n\\,{n})", "-frames:v", "1"]
        + ["-f", "rawvideo", "-pix_fmt", "rgba", "-"],
        capture_output=True,
        check=True,
    ).stdout
    vs = video_stream(probe(clip))
    return np.frombuffer(raw, np.uint8).reshape(int(vs["height"]), int(vs["width"]), 4)


def test_hyperframes_env_disables_telemetry(tmp_path, monkeypatch):
    from rushes.engines import graphics as g
    from rushes.engines.ports import EngineCtx

    inst = tmp_path / "hf"
    monkeypatch.setattr(
        tools, "hyperframes_status", lambda: {"ok": True, "dir": str(inst), "node": "/usr/bin/node", "reason": ""}
    )
    env = tools.hyperframes_env(inst)
    assert env["HYPERFRAMES_NO_TELEMETRY"] == "1" and env["DO_NOT_TRACK"] == "1"
    seen = {}

    class Captured(Exception):
        pass

    real_run = subprocess.run

    def fake_run(cmd, **kw):  # noqa: ANN001, ANN003
        if "render" not in [str(c) for c in cmd]:  # node --version probes and the like
            return real_run(cmd, **kw)
        seen["cmd"], seen["env"] = [str(c) for c in cmd], kw.get("env") or {}
        raise Captured

    monkeypatch.setattr(g.subprocess, "run", fake_run)
    req = GraphicsReq(resolve("lower-third/clean"), {"title": "T"}, 2.0, FPS, 320, 96)
    with pytest.raises(Captured):
        g.hyperframes.run(req, EngineCtx(backend="cpu", scratch=tmp_path / "s", params={}, log=lambda s: None))
    assert seen["env"]["HYPERFRAMES_NO_TELEMETRY"] == "1" and seen["env"]["DO_NOT_TRACK"] == "1"
    assert "render" in seen["cmd"]
    for arg in seen["cmd"]:
        assert "@latest" not in arg and "npx" not in Path(arg).name
        assert arg not in ("cloud", "auto", "share", "publish", "upload", "login")
    assert str(inst) in seen["cmd"][1]  # the pinned install's binary, never a global one


# ------------------------------------------------------------------------------------------------- golden (node)
def _ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Mean SSIM over channels (7x7 box windows), on 0..255 arrays of the same shape."""
    from scipy.ndimage import uniform_filter

    a, b = a.astype(np.float64), b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    out = []
    for ch in range(a.shape[2]):
        x, y = a[..., ch], b[..., ch]
        mx, my = uniform_filter(x, 7), uniform_filter(y, 7)
        vx, vy = uniform_filter(x * x, 7) - mx * mx, uniform_filter(y * y, 7) - my * my
        cxy = uniform_filter(x * y, 7) - mx * my
        s = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
        out.append(float(s.mean()))
    return float(np.mean(out))


@pytest.mark.node
def test_hyperframes_lower_third_golden(tmp_path):
    st = tools.hyperframes_status()
    if not st["ok"] or not has_ffmpeg():
        pytest.skip(f"HyperFrames not installed ({st['reason'] or 'no ffmpeg'}): rushes tools install hyperframes")
    from rushes.engines.graphics import hyperframes
    from rushes.engines.ports import EngineCtx

    params = {"title": "Lower third title", "subtitle": "Subtitle line", "scale": 0.5}
    req = GraphicsReq(resolve("lower-third/clean"), params, 2.0, FPS, 384, 112)
    res = hyperframes.run(req, EngineCtx(backend="cpu", scratch=tmp_path, params={}, log=lambda s: None))
    assert res.frames == 60 and count_frames(res.clip) == 60
    assert "a" in video_stream(probe(res.clip))["pix_fmt"].removeprefix("yuv")[:2]  # yuva...
    still = _rgba(res.clip, 30)
    golden = GOLDEN / "graphics_lower_third.png"
    if not golden.exists():  # first run on a new pin: write it, review it by eye, commit it
        golden.parent.mkdir(exist_ok=True)
        Image.fromarray(still, "RGBA").save(golden)
    ref = np.asarray(Image.open(golden).convert("RGBA"))
    assert ref.shape == still.shape
    score = _ssim(ref, still)
    assert score >= 0.98, f"SSIM {score:.4f} against {golden.name}"


def test_cues_record_their_take_time_anchor(ctx_factory):
    from rushes.stages.graphics import cues

    words = _said("hello and welcome all", 1.0) + _said("um so", 10.0) + _said("see the example docs page", 20.0)
    sents = [
        {"id": 0, "t0": 1.0, "t1": 2.2, "text": "Hello."},
        {"id": 1, "t0": 10.0, "t1": 10.6, "text": "Um so."},
        {"id": 2, "t0": 20.0, "t1": 21.5, "text": "Docs."},
    ]
    links = {"example docs": {"label": "Example docs", "url": "https://example.org/docs"}}
    lt = {"template": "lower-third/clean", "at": "first_sentence", "title": "T", "subtitle": ""}
    ec = {"template": "end-card/clean", "title": "Bye", "subtitle": ""}
    ctx = _ctx(
        ctx_factory,
        words=words,
        sentences=sents,
        # the plan put "Docs" at sentence 1; it was cut, so the cut stage opened the chapter on sentence 2
        chapters=[{"t": 0.0, "title": "Intro", "id": 0}, {"t": 19.75, "title": "Docs", "id": 2}],
        runtime=60.0,
        **{"graphics.link_cards": True, "graphics.links": links, "graphics.chapter_cards": True},
        **{"graphics.lower_third": lt, "graphics.end_card": ec},
    )
    edl = read_artifact(ctx.w("edl.json"), "edl")
    write_artifact(ctx.w("edl.json"), "edl", {**edl, "kept_sentences": [0, 2], "cut_sentences": [1]})
    write_artifact(ctx.w("plan.json"), "plan", {"chapters": [{"id": 0, "title": "Intro"}, {"id": 1, "title": "Docs"}]})
    two = [{"sid": 2, "kind": "lower-third", "params": {"title": f"Card {k}"}} for k in range(2)]
    (ctx.take / "edits.json").write_text(json.dumps({"schema": "rushes.edits/2", "overlays": two}))
    got = [(c["kind"], c.get("anchor")) for c in cues(ctx)]
    assert ("lower-third", {"sid": 0}) in got
    assert ("chapter-card", {"sid": 1}) in got  # the plan's sentence, as the review pack's chapter entry
    assert ("link-card", {"t": pytest.approx(20.6)}) in got  # take time of the mention's first word
    assert ("end-card", {"end": True}) in got
    assert [a for k, a in got if a and "k" in a] == [{"sid": 2, "k": 0}, {"sid": 2, "k": 1}]  # edits.json order


def test_chapter_card_without_a_sentence_has_no_anchor(ctx_factory):
    from rushes.stages.graphics import cues

    ctx = _ctx(
        ctx_factory,
        chapters=[{"t": 0.0, "title": "Intro"}, {"t": 19.75, "title": "Later"}],
        runtime=60.0,
        **{"graphics.chapter_cards": True},
    )
    cards = [c for c in cues(ctx) if c["kind"] == "chapter-card"]
    assert cards and "anchor" not in cards[0]


# ------------------------------------------------------------------------------------------------- HyperFrames missing
def test_graphics_on_without_hyperframes_is_a_loud_notice_not_silence(ctx_factory, monkeypatch):
    """Clean-install finding 32: graphics enabled, cues to draw, HyperFrames not ready (Node 20): a `notice` event (kind
    warning) with the fix, a WARNING, and the record says why; never a silent empty result."""
    import io

    from rushes.events import Events
    from rushes.stages import graphics as gstage

    monkeypatch.setattr(tools, "node_candidates", lambda d=None: [("/usr/bin/node", (20, 19, 2))])
    logs: list[str] = []
    monkeypatch.setattr(gstage, "log", logs.append)
    sents = [{"id": 0, "t0": 1.0, "t1": 4.0, "text": "Hello there."}]
    lt = {"template": "lower-third/clean", "at": "first_sentence", "title": "Title", "subtitle": ""}
    ctx = _ctx(ctx_factory, sentences=sents, runtime=12.0, **{"graphics.engine": "auto", "graphics.lower_third": lt})
    sink = io.StringIO()
    ctx.events = Events(sinks=[sink], throttle_s=0.0, work_file=False)
    ctx.events.start_run(ctx.outdir, ["graphics"], take="take", profile="t")
    ctx.events.stage_start("graphics")
    ctx.stage = "graphics"
    gstage.graphics(ctx)
    evs = [json.loads(x) for x in sink.getvalue().splitlines() if x.strip()]
    (n,) = [e for e in evs if e["type"] == "notice"]
    assert n["kind"] == "warning" and n["fix"] == "rushes tools install hyperframes"
    assert "Node 20 is too old (need 22.19+)" in n["message"]
    assert any(x.startswith("WARNING") and "rushes tools install hyperframes" in x for x in logs)
    doc = read_artifact(ctx.w("graphics.json"), "graphics")
    assert doc["cues"] == [] and "Node 20 is too old" in doc["reason"]
    assert [s["kind"] for s in doc["skipped"]] == ["lower-third"]


def test_graphics_other_engine_unavailable_is_not_blamed_on_hyperframes(ctx_factory, monkeypatch):
    from rushes.stages import graphics as gstage

    eng = fake_engine("graphics/nope")
    eng.prober(lambda b: False)  # registered, but no backend passes here
    GRAPHICS.register(eng)
    try:
        sents = [{"id": 0, "t0": 1.0, "t1": 4.0, "text": "Hello there."}]
        lt = {"template": "lower-third/clean", "at": "first_sentence", "title": "Title", "subtitle": ""}
        ctx = _ctx(ctx_factory, sentences=sents, runtime=12.0, **{"graphics.engine": "graphics/nope", "graphics.lower_third": lt})
        ctx.stage = "graphics"
        with pytest.raises(Exception) as e:
            gstage.graphics(ctx)
        assert "graphics/nope" in str(e.value) and "Node" not in str(e.value)
    finally:
        GRAPHICS._engines.pop("graphics/nope", None)  # noqa: SLF001
