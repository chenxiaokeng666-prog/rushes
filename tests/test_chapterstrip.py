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
            "chapters.strip_corner": "top-left",
            "chapters.strip_style": "pill",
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
    assert [(o["out0"], o["out1"]) for o in got] == [(3.0, 8.5), (8.5, 19.25), (19.25, 30.0)]
    assert [o["kind"] for o in got] == ["chapter-strip"] * 3
    assert all(o["owner"] == "chapterstrip" and o["clip"] and o["fade"] == {"in": 0.2, "out": 0.2} for o in got)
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
    overlays.register(ctx, "card-0", "chapter-card", 12.0, 15.0, (0.2, 0.2, 0.6, 0.5), None, 20)
    ctx.stage = "chapterstrip"

    from rushes.stages.chapterstrip import chapterstrip

    chapterstrip(ctx)
    assert [(o["out0"], o["out1"]) for o in overlays.load(ctx) if o["owner"] == "chapterstrip"] == [
        (3.0, 4.0),
        (6.0, 10.0),
        (10.0, 12.0),
        (15.0, 24.0),
    ]


def test_strip_is_off_by_default_and_hidden_in_shorts(ctx_factory):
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
    )
    short.stage = "chapterstrip"
    chapterstrip(short)
    assert overlays.load(short) == []


def test_chapter_strip_keys_are_gui_settable():
    from rushes.setkeys import SAFE_SET_KEYS

    assert {"chapters.strip", "chapters.strip_corner", "chapters.strip_style"} <= SAFE_SET_KEYS


@given(st.lists(st.floats(min_value=3.01, max_value=120.0, allow_nan=False, allow_infinity=False), unique=True, max_size=8))
def test_visible_spans_keep_every_chapter_boundary(times):
    from rushes.stages.chapterstrip import spans

    edges = [0.0, *sorted(times)]
    runtime = max(edges[-1] + 1.0, 4.0)
    got = spans([{"t": t, "title": str(i)} for i, t in enumerate(edges)], runtime, [])
    expected = [(3.0, edges[1] if len(edges) > 1 else runtime)] + [(a, b) for a, b in zip(edges[1:], [*edges[2:], runtime])]
    assert [(x["out0"], x["out1"]) for x in got] == [(a, b) for a, b in expected if b - a >= 0.05]
