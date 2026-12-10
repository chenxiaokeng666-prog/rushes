"""Chapter strip: understated current-chapter labels in output time."""

from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from rushes import overlays
from rushes.artifacts import write_artifact
from rushes.stages.cut import timeline


def _ctx(ctx_factory, *, chapters=(), runtime=30.0, **values):  # noqa: ANN001
    ctx = ctx_factory(
        **{
            "chapters.strip": True,
            "chapters.strip_duration": 3.5,
            "chapters.strip_corner": "top-left",
            "chapters.strip_screen_corner": "bottom-left",
            "chapters.strip_style": "pill",
            "picture.layout": "single",
            "captions.position": 0.915,
            "captions.size": 0.05,
            "render.width": 1920,
            "render.height": 1080,
            "platforms": ["youtube"],
            **values,
        }
    )
    pieces = [{"rush": "main", "src0": 0.0, "src1": runtime, "sids": []}]
    timeline(pieces, 30.0)
    edl = {
        "engine": "words",
        "fps": 30.0,
        "out_fps": 30.0,
        "source": "take.mp4",
        "pieces": pieces,
        "runtime": runtime,
        "source_duration": runtime,
        "cut_sentences": [],
        "kept_sentences": [],
        "chapters": list(chapters),
        "reject": [],
        "warnings": [],
    }
    write_artifact(ctx.w("edl.json"), "edl", edl)
    return ctx


def test_strip_timing_follows_output_chapter_boundaries_and_registers_overlays(ctx_factory):
    from rushes.pipeline import LAYERS, STAGE_NAMES, load_stages

    ctx = _ctx(
        ctx_factory,
        chapters=[
            {"t": 0.0, "title": "Opening", "id": 0},
            {"t": 8.5, "title": "Method", "id": 2},
            {"t": 19.25, "title": "Result", "id": 5},
        ],
        runtime=30.0,
    )
    ctx.stage = "chapterstrip"
    load_stages()["chapterstrip"].fn(ctx)

    got = overlays.load(ctx)
    assert [(o["out0"], o["out1"]) for o in got] == [(0.0, 3.5), (8.5, 12.0), (19.25, 22.75)]
    assert [o["kind"] for o in got] == ["chapter-strip"] * 3
    assert all(o["owner"] == "chapterstrip" and o["clip"] and o["fade"] == {"in": 0.2, "out": 0.2, "ease": "smooth"} for o in got)
    assert all(o["box"]["x"] < 0.1 and o["box"]["y"] < 0.1 for o in got)
    assert STAGE_NAMES.index("graphics") < STAGE_NAMES.index("chapterstrip") < STAGE_NAMES.index("captions")
    assert LAYERS["chapterstrip"] == "picture"


def test_strip_hides_for_hook_cards_and_full_screen_broll(ctx_factory):
    ctx = _ctx(
        ctx_factory,
        chapters=[{"t": 0.0, "title": "Opening"}, {"t": 10.0, "title": "Next"}],
        runtime=24.0,
    )
    ctx.stage = "broll"
    overlays.register(ctx, "broll-0", "broll", 4.0, 6.0, (0.0, 0.0, 1.0, 1.0), None, 5, layer="base")
    ctx.stage = "graphics"
    # Production graphics manifests use the generic overlay kind; the cue kind lives in graphics.json.
    overlays.register(ctx, "card-0", "graphic", 12.0, 15.0, (0.2, 0.2, 0.6, 0.5), None, 20)
    ctx.stage = "chapterstrip"

    from rushes.stages.chapterstrip import chapterstrip

    chapterstrip(ctx)
    assert [(o["out0"], o["out1"]) for o in overlays.load(ctx) if o["owner"] == "chapterstrip"] == [
        (0.0, 3.5),
        (10.0, 12.0),
    ]


def test_strip_is_off_by_default_and_hidden_in_vertical_master(ctx_factory):
    from rushes.profiles import load
    from rushes.stages.chapterstrip import chapterstrip

    for name in ("base", "talking-head", "screen-tutorial", "podcast-2cam", "vlog", "gameplay", "short-vertical"):
        assert load(name).get("chapters.strip") is False
    off = _ctx(ctx_factory, chapters=[{"t": 0.0, "title": "Opening"}], **{"chapters.strip": False})
    off.stage = "chapterstrip"
    chapterstrip(off)
    assert overlays.load(off) == [] and not off.w("chapterstrip").exists()

    short = _ctx(
        ctx_factory,
        chapters=[{"t": 0.0, "title": "Opening"}],
        platforms=["shorts"],
        **{"render.width": 1080, "render.height": 1920},
    )
    short.stage = "chapterstrip"
    chapterstrip(short)
    assert overlays.load(short) == []


def test_long_form_master_keeps_strip_when_shorts_is_also_a_target(ctx_factory):
    from rushes.stages.chapterstrip import chapterstrip

    ctx = _ctx(
        ctx_factory,
        chapters=[{"t": 0.0, "title": "Opening"}],
        platforms=["youtube", "shorts"],
    )
    ctx.stage = "chapterstrip"
    chapterstrip(ctx)

    assert [(o["out0"], o["out1"]) for o in overlays.load(ctx)] == [(0.0, 3.5)]


def test_overlay_dependencies_are_forward_only_and_second_run_is_cached(ctx_factory):
    from dataclasses import replace

    from rushes.pipeline import load_stages, run_stage
    from rushes.stages import graphics as graphics_stage

    ctx = _ctx(ctx_factory, chapters=[{"t": 0.0, "title": "Opening"}])
    stages = load_stages()
    ran = []
    ctx.stage = "camoverlay"
    overlays.register(ctx, "cam-0", "camoverlay", 0.0, 30.0, (0.7, 0.7, 0.2, 0.2), None, 10)
    ctx.stage = None

    def fake_graphics(c):  # noqa: ANN001
        ran.append("graphics")
        write_artifact(c.w("graphics.json"), "graphics", {"engine": None, "reason": "test", "cues": [], "skipped": []})
        overlays.register(c, "graphic-0", "graphic", 5.0, 8.0, (0.1, 0.7, 0.4, 0.2), None, 20)

    def fake_chapterstrip(c):  # noqa: ANN001
        ran.append("chapterstrip")
        overlays.register(c, "chapter-strip-0", "chapter-strip", 3.0, 30.0, (0.03, 0.03, 0.2, 0.05), None, 25)

    graphics = replace(
        stages["graphics"],
        fn=fake_graphics,
        engine=None,
        tool=None,
    )
    chapterstrip = replace(stages["chapterstrip"], fn=fake_chapterstrip)

    assert run_stage(ctx, graphics) and run_stage(ctx, chapterstrip)
    strip_manifest = ctx.w("overlays") / "chapterstrip.json"
    assert strip_manifest not in graphics.input_paths(ctx)
    assert graphics_stage._overlay_boxes(ctx, 3.0, 30.0) == [(0.7, 0.7, 0.2, 0.2)]

    ran.clear()
    assert run_stage(ctx, graphics) and run_stage(ctx, chapterstrip)
    assert ran == []


def test_missing_strip_png_reruns_chapterstrip(ctx_factory):
    from rushes.pipeline import load_stages, load_state, run_stage

    ctx = _ctx(ctx_factory, chapters=[{"t": 0.0, "title": "Opening"}])
    stage = load_stages()["chapterstrip"]
    clip = ctx.w("chapterstrip") / "strip-0000.png"

    assert run_stage(ctx, stage)
    assert clip.is_file()
    assert load_state(ctx)["stages"]["chapterstrip"]["made"] == ["work/chapterstrip/strip-0000.png"]
    clip.unlink()

    assert run_stage(ctx, stage)
    assert clip.is_file()


def test_chapter_strip_font_content_is_part_of_stage_key(ctx_factory, tmp_path, monkeypatch):
    from rushes.pipeline import cache_key, load_stages
    from rushes.stages import chapterstrip as chapterstrip_stage

    ctx = _ctx(ctx_factory, chapters=[{"t": 0.0, "title": "Opening"}])
    font = tmp_path / "Inter-400.woff2"
    font.write_bytes(b"font version one")
    monkeypatch.setattr(chapterstrip_stage, "FONT", font)
    stage = load_stages()["chapterstrip"]

    first = cache_key(ctx, stage)
    font.write_bytes(b"font version two, changed")

    assert font in stage.input_paths(ctx)
    assert cache_key(ctx, stage) != first


def test_chapter_strip_keys_are_gui_settable():
    from rushes.setkeys import SAFE_SET_KEYS

    assert {
        "chapters.strip",
        "chapters.strip_duration",
        "chapters.strip_corner",
        "chapters.strip_screen_corner",
        "chapters.strip_style",
    } <= SAFE_SET_KEYS


@given(st.lists(st.floats(min_value=3.01, max_value=120.0, allow_nan=False, allow_infinity=False), unique=True, max_size=8))
def test_visible_spans_start_at_every_chapter_and_stay_brief(times):
    from rushes.stages.chapterstrip import spans

    edges = [0.0, *sorted(times)]
    runtime = max(edges[-1] + 1.0, 4.0)
    got = spans([{"t": t, "title": str(i)} for i, t in enumerate(edges)], runtime, [])
    expected = [(a, min(a + 3.5, b)) for a, b in zip(edges, [*edges[1:], runtime])]
    assert [(x["out0"], x["out1"]) for x in got] == [(a, b) for a, b in expected if b - a >= 0.05]


def test_consecutive_duplicate_titles_merge_into_one_label():
    from rushes.stages.chapterstrip import spans

    got = spans(
        [
            {"t": 0.0, "title": "Setup"},
            {"t": 8.0, "title": " setup  "},
            {"t": 16.0, "title": "Demo"},
        ],
        30.0,
        [],
    )
    assert [(x["out0"], x["title"]) for x in got] == [(0.0, "Setup"), (16.0, "Demo")]


def test_screen_layout_uses_a_lower_safe_area_above_captions(ctx_factory):
    from rushes.stages.chapterstrip import chapterstrip

    ctx = _ctx(
        ctx_factory,
        chapters=[{"t": 0.0, "title": "Setup"}],
        **{"picture.layout": "pip"},
    )
    ctx.stage = "camoverlay"
    overlays.register(ctx, "cam-0", "camera", 0.0, 10.0, (0.02, 0.65, 0.28, 0.3), None, 10)
    ctx.stage = "chapterstrip"
    chapterstrip(ctx)
    [label] = [o for o in overlays.load(ctx) if o["owner"] == "chapterstrip"]
    assert label["corner"] == "bottom-right"
    assert label["box"]["y"] + label["box"]["h"] <= 0.915 - 2.2 * 0.05 + 1e-6
