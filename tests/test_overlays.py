"""Overlay manifests (work/overlays/<stage>.json) and the v2 edits file."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess

import numpy as np
import pytest

from rushes import overlays as O
from rushes.artifacts import read_artifact
from rushes.contract import RushesError
from rushes.engines import EngineError

from .conftest import has_ffmpeg


def test_register_and_query_overlap(ctx_factory):
    ctx = ctx_factory()
    ctx.stage = "graphics"
    O.register(ctx, "a", "graphic", 1.0, 3.0, (0.0, 0.0, 0.2, 0.2), None, 0)
    O.register(ctx, "b", "camera", 2.0, 4.0, (0.5, 0.5, 0.25, 0.25), None, 2)
    O.register(ctx, "c", "graphic", 2.5, 3.5, (0.1, 0.1, 0.2, 0.2), None, 1)
    doc = read_artifact(ctx.w("overlays") / "graphics.json", "overlays")
    assert doc["schema"] == "rushes.overlays/1"
    assert doc["overlays"][0]["box"] == {"x": 0.0, "y": 0.0, "w": 0.2, "h": 0.2}  # the shape render reads
    assert [o["id"] for o in O.active(ctx, 0.5)] == []
    assert [o["id"] for o in O.active(ctx, 1.0)] == ["a"]  # out0 inclusive
    assert [o["id"] for o in O.active(ctx, 2.7)] == ["a", "c", "b"]  # bottom to top: z, then id
    assert [o["id"] for o in O.active(ctx, 3.0)] == ["c", "b"]  # out1 exclusive
    assert O.boxes_between(ctx, 0.0, 1.0) == []
    assert O.boxes_between(ctx, 3.4, 5.0) == [(0.1, 0.1, 0.2, 0.2), (0.5, 0.5, 0.25, 0.25)]
    assert O.boxes_between(ctx, 0.0, 1.0001) == [(0.0, 0.0, 0.2, 0.2)]
    # re-registering an id replaces it, and the file stays one valid artifact
    O.register(ctx, "a", "graphic", 5.0, 6.0, (0.0, 0.0, 0.3, 0.3), None, 0)
    assert [o["id"] for o in O.active(ctx, 1.5)] == []
    assert [o["id"] for o in O.active(ctx, 5.5)] == ["a"]
    assert len(json.loads((ctx.w("overlays") / "graphics.json").read_text())["overlays"]) == 3
    assert not list(ctx.work.glob("*.tmp")) and not list(ctx.work.glob("*.part*"))


def test_register_keeps_the_visible_content_box(ctx_factory):
    from rushes import overlays as O

    ctx = ctx_factory()
    ctx.stage = "camoverlay"
    O.register(ctx, "cam", "camera", 0.0, 2.0, (0.7, 0.6, 0.3, 0.4), None, 10, content=(0.73, 0.65, 0.24, 0.3))
    (o,) = O.load(ctx)
    assert o["content"] == {"x": 0.73, "y": 0.65, "w": 0.24, "h": 0.3}
    O.register(ctx, "cam2", "camera", 0.0, 2.0, (0.0, 0.0, 0.2, 0.2), None, 10)
    assert "content" not in [x for x in O.load(ctx) if x["id"] == "cam2"][0]
    with pytest.raises(RushesError, match="content"):
        O.register(ctx, "cam3", "camera", 0.0, 2.0, (0.7, 0.6, 0.3, 0.4), None, 10, content=(0.6, 0.65, 0.24, 0.3))


@pytest.mark.parametrize(
    "out0,out1,box",
    [
        (2.0, 1.0, (0, 0, 0.5, 0.5)),
        (1.0, 1.0, (0, 0, 0.5, 0.5)),
        (0, 1, (-0.1, 0, 0.5, 0.5)),
        (0, 1, (0.6, 0, 0.5, 0.5)),
        (0, 1, (0, 0, 0, 0.5)),
    ],
)
def test_register_rejects_bad_ranges_and_boxes(ctx_factory, out0, out1, box):
    ctx = ctx_factory()
    ctx.stage = "graphics"
    with pytest.raises(RushesError):
        O.register(ctx, "x", "graphic", out0, out1, box, None, 0)
    assert not O.files(ctx)


def test_each_stage_owns_its_overlays(ctx_factory):
    """One file per stage: a stage re-running drops only its own stale entries and never rewrites another's file."""
    from rushes.pipeline import Stage, run_stage

    ids = {"camoverlay": ["cam1", "cam2"], "graphics": ["lt1"]}

    def make(name):
        def fn(ctx):
            for i, oid in enumerate(ids[name]):
                O.register(ctx, oid, name, float(i), float(i) + 1, (0, 0, 0.2, 0.2), None, 0)

        return Stage(name, fn, [f"{name}.n"], [], [f"work/overlays/{name}.json"], "", module="rushes.pipeline")

    ctx = ctx_factory(**{"camoverlay.n": 2, "graphics.n": 1})
    cam, gfx = make("camoverlay"), make("graphics")
    assert run_stage(ctx, cam) and run_stage(ctx, gfx)
    assert sorted(o["id"] for o in O.load(ctx)) == ["cam1", "cam2", "lt1"]
    assert {o["owner"] for o in O.load(ctx)} == {"camoverlay", "graphics"}
    gfx_file = ctx.w("overlays") / "graphics.json"
    before = gfx_file.stat().st_mtime_ns
    ids["camoverlay"] = ["cam1"]  # the camera stage now places one overlay: cam2 is stale and must vanish
    ctx.profile.values["camoverlay.n"] = 1
    assert run_stage(ctx, cam)
    assert sorted(o["id"] for o in O.load(ctx)) == ["cam1", "lt1"]
    assert gfx_file.stat().st_mtime_ns == before  # graphics' file untouched: its consumers' keys do not move
    assert O.active(ctx, 0.5) and O.boxes_between(ctx, 0, 1)


def test_skipped_stage_overlays_vanish(ctx_factory):
    from rushes.pipeline import Stage, run_stage

    def fn(ctx):
        O.register(ctx, "g", "graphic", 0.0, 1.0, (0, 0, 0.2, 0.2), None, 0)

    st = Stage("graphics", fn, [], [], ["work/overlays/graphics.json"], "", module="rushes.pipeline")
    ctx = ctx_factory()
    assert run_stage(ctx, st) and O.load(ctx)
    ctx.profile.values["stages.skip"] = ["graphics"]
    assert run_stage(ctx, st) and O.load(ctx) == []


def test_overlays_of_stages_not_run_in_this_config_are_ignored(ctx_factory):
    """--from render / --only render never re-run camoverlay or graphics: files they left from an earlier config must
    not be composited (or keyed, or avoided) once the stage is disabled or listed in stages.skip."""
    from rushes.stages.render import load_overlays

    ctx = ctx_factory(**{"camoverlay.enabled": True, "graphics.enabled": True})
    for owner, oid in (("camoverlay", "cam1"), ("graphics", "lt1")):
        ctx.stage = owner
        O.register(ctx, oid, owner, 0.0, 1.0, (0, 0, 0.2, 0.2), None, 0)
    ctx.stage = None
    assert sorted(o["id"] for o in load_overlays(ctx)) == ["cam1", "lt1"]
    ctx.profile.values["camoverlay.enabled"] = False  # turned off; its stage has not run since
    assert [o["id"] for o in load_overlays(ctx)] == ["lt1"]
    assert [f.stem for f in O.files(ctx)] == ["graphics"]
    assert [o["id"] for o in O.active(ctx, 0.5)] == ["lt1"] and len(O.boxes_between(ctx, 0, 1)) == 1
    ctx.profile.values["stages.skip"] = ["graphics"]
    assert load_overlays(ctx) == [] and O.files(ctx) == []
    ctx.profile.values.update({"camoverlay.enabled": True, "stages.skip": []})
    assert len(load_overlays(ctx)) == 2  # the files themselves are kept: turning the stage back on re-runs it anyway


def test_register_outside_a_stage_is_an_error(ctx_factory):
    with pytest.raises(RushesError):
        O.register(ctx_factory(), "x", "graphic", 0.0, 1.0, (0, 0, 0.2, 0.2), None, 0)


def test_edits_v2_fields_validate(ctx_factory):
    ctx = ctx_factory()
    good = {
        "schema": "rushes.edits/2",
        "cut": [1],
        "redact": [{"rush": "a.mp4", "t0": 1.0, "t1": 2.0, "x": 0.1, "y": 0.1, "w": 0.3, "h": 0.1}],
        "overlays": [{"sid": 4, "kind": "lower-third", "params": {"text": "hi"}}],
        "thumbnail": {"text": "Title", "frame": 12.5},
        "shorts": [{"from": 2, "to": 5}],
    }
    (ctx.take / "edits.json").write_text(json.dumps(good))
    ed = ctx.edits()
    assert ed["thumbnail"]["frame"] == 12.5 and ed["shorts"] == [{"from": 2, "to": 5}]
    for field, bad in [
        ("redact", [{"t0": 1, "t1": 2, "x": 2.0, "y": 0, "w": 0.1, "h": 0.1}]),  # x outside [0,1]
        ("redact", [{"t0": 3, "t1": 2, "x": 0, "y": 0, "w": 0.1, "h": 0.1}]),  # t1 before t0
        ("overlays", [{"kind": "lower-third"}]),  # no sid
        ("thumbnail", {"text": 5}),
        ("shorts", [{"from": 2}]),
        ("shorts", [{"from": 5, "to": 2}]),
    ]:
        (ctx.take / "edits.json").write_text(json.dumps({**good, field: bad}))
        with pytest.raises(RushesError) as e:
            ctx.edits()
        assert e.value.kind == "usage", (field, bad)
    # v1 files still load
    (ctx.take / "edits.json").write_text(json.dumps({"cut": [3]}))
    assert ctx.edits()["cut"] == [3] and ctx.edits()["schema"] == "rushes.edits/2"


def test_edits_unknown_field_rejected_with_did_you_mean(ctx_factory, monkeypatch):
    monkeypatch.setattr("rushes.util.QUIET", False)
    ctx = ctx_factory()
    (ctx.take / "edits.json").write_text(json.dumps({"schema": "rushes.edits/2", "chapter": [], "thumbnial": {}}))
    with pytest.raises(RushesError) as e:
        ctx.edits()
    assert e.value.kind == "usage"
    assert "chapter" in e.value.message and "thumbnial" in e.value.message
    assert "did you mean 'chapters'?" in e.value.fix and "did you mean 'thumbnail'?" in e.value.fix
    # a v1 file (no schema) keeps loading: unknown keys are dropped with a warning
    for body, hint in [({"cutt": [1], "cut": [2]}, "did you mean 'cut'?"), ({"cut": [3], "note": "x"}, None)]:
        (ctx.take / "edits.json").write_text(json.dumps(body))
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            ed = ctx.edits()
        assert ed["cut"] == body["cut"] and "cutt" not in ed and "note" not in ed
        assert "ignoring unknown field" in buf.getvalue() and (hint is None or hint in buf.getvalue())
    (ctx.take / "edits.json").write_text(json.dumps({"schema": "rushes.edits/2", "zzzzzz": 1}))
    with pytest.raises(RushesError) as e:
        ctx.edits()
    assert "zzzzzz" in e.value.message and "known fields" in e.value.fix


def test_typo_section_did_you_mean_in_validate_and_select(tmp_path, ctx_factory):
    from rushes import profiles as P
    from rushes.engines.select import select

    (tmp_path / "typo.toml").write_text('extends = "talking-head"\n[facee]\nengine = "yunet"\n')
    errs = P.validate(P.load("typo", [str(tmp_path)], validate_it=False))
    assert any("facee" in e and "did you mean 'face'?" in e for e in errs), errs
    # a genuine plugin family section (not close to a core section) is still accepted
    (tmp_path / "ok.toml").write_text('extends = "talking-head"\n[matte]\nengine = "auto"\n')
    assert not any("matte" in e for e in P.validate(P.load("ok", [str(tmp_path)], validate_it=False)))
    ctx = ctx_factory(**{"facee.engine": "yunet"})
    with pytest.raises(EngineError) as e:
        select("facee", ctx)
    assert "did you mean 'face'?" in (e.value.fix or "")


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_still_png_overlay_composes_frame_exact(tmp_path):
    from rushes.hardware import mezzanine_encoder
    from rushes.media import count_frames
    from rushes.render.compose import Source, WindowSources, compose_window
    from rushes.render.windows import split_windows

    def ff(*a):
        subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, a)], check=True, capture_output=True)

    base, png = tmp_path / "base.mkv", tmp_path / "logo.png"
    ff("-f", "lavfi", "-i", "color=c=gray:s=320x180:r=30:d=3", "-c:v", "ffv1", base)
    ff("-f", "lavfi", "-i", "color=c=white:s=64x64", "-frames:v", "1", png)
    ov = {
        "id": "p",
        "kind": "graphic",
        "out0": 1.0,
        "out1": 2.0,
        "box": {"x": 0, "y": 0, "w": 0.5, "h": 0.5},
        "clip": str(png),
        "z": 0,
    }
    src = WindowSources(30.0, "30", 320, 180, "yuv420p", [(0, Source(str(base), 0, 90))], {"p": ov})
    ws = split_windows(3.0, 30, [ov])
    assert [(w.f0, w.f1, w.overlays) for w in ws] == [(0, 30, ()), (30, 60, ("p",)), (60, 90, ())]
    enc = mezzanine_encoder("ffv1", "yuv420p")
    dst = tmp_path / "w.mkv"
    compose_window(ws[1], src, None, enc, dst)
    assert count_frames(dst) == 30
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(dst), "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True
    ).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, 180, 320)
    assert fr[:, 20:60, 20:100].mean(axis=(1, 2)).min() > 200  # white in the box on every frame
    assert fr[:, 120:170, 200:300].mean() < 150  # gray outside
