"""Stages that place things against the face or the picture see the zoom of the moves (captions, graphics, camoverlay)."""

import pytest

from rushes.render.camera import Seg, cover_region, moved_box
from rushes.timeline import Piece

FACE = [0.45, 0.25, 0.1, 0.2]
PUSH = Seg(0, 30, 1.2, 1.2, (0.3, 0.3), (0.3, 0.3), "hold")


def test_moved_box_follows_the_zoom_and_is_clipped_to_the_frame():
    assert moved_box(FACE, [], 5) == pytest.approx(FACE)
    x, y, w, h = moved_box(FACE, [PUSH], 5)
    assert w == pytest.approx(0.12) and h == pytest.approx(0.24)
    assert x > FACE[0] and y > FACE[1]  # the crop sits up-left of the face, so it moves right and down
    edge = moved_box([0.9, 0.9, 0.1, 0.1], [PUSH], 5)  # cropped away entirely
    assert edge is None or (0 <= edge[0] <= 1 and edge[0] + edge[2] <= 1 + 1e-9)


def test_cover_region_is_the_union_over_the_moves():
    r = (0.7, 0.7, 0.3, 0.3)
    assert cover_region(r, []) == pytest.approx(r)
    x, y, w, h = cover_region(r, [Seg(0, 30, 1.0, 1.25, (0.5, 0.5), (0.5, 0.5), "linear")])
    assert x < 0.7 and y < 0.7 and x + w == pytest.approx(1.0) and y + h == pytest.approx(1.0)


def test_captions_faces_in_output_map_through_the_moves():
    from rushes.stages.captions import faces_in_output

    an = {"rushes": {"main": {"faces": [{"t": 1.5, "box": FACE}]}}}
    pieces = [Piece("main", 1.0, 2.0, 0.0, 1.0, 0, 30)]
    plain = faces_in_output(an, pieces)["samples"][0]["box"]
    moved = faces_in_output(an, pieces, segs=[PUSH])["samples"][0]["box"]
    assert plain == FACE and moved == pytest.approx(moved_box(FACE, [PUSH], 15))


def test_graphics_faces_map_through_the_moves(tmp_path):
    from rushes.pipeline import Ctx
    from rushes.profiles import load
    from rushes.stages.graphics import _faces

    ctx = Ctx(take=tmp_path, outdir=tmp_path / "run", profile=load("talking-head"))
    rush = {"faces": [{"t": 1.5, "box": FACE}]}
    ctx.w("analysis.json").write_text(__import__("json").dumps({"rushes": {"main": rush}}))
    pieces = [Piece("main", 1.0, 2.0, 0.0, 1.0, 0, 30)]
    assert _faces(ctx, pieces, 0.0, 1.0) == [tuple(FACE)]
    assert list(_faces(ctx, pieces, 0.0, 1.0, segs=[PUSH])[0]) == pytest.approx(moved_box(FACE, [PUSH], 15))


@pytest.mark.parametrize("stage", ["captions", "graphics", "camoverlay"])
def test_consumers_key_on_moves_json_only_when_moves_are_placed(tmp_path, stage):
    import importlib

    from rushes.artifacts import write_artifact
    from rushes.pipeline import Ctx
    from rushes.profiles import load

    mod = importlib.import_module(f"rushes.stages.{stage}")
    ctx = Ctx(take=tmp_path, outdir=tmp_path / "run", profile=load("talking-head"))
    assert ctx.w("moves.json") not in mod._inputs(ctx)
    doc = {"style": "off", "over_headroom": "cap", "max_upscale": 1.1, "max_per_min": 3, "headroom": 1.0, "fps": 30.0}
    doc |= {"frames": 90, "moves": [], "cuts": [], "warnings": []}
    write_artifact(ctx.w("moves.json"), "moves", doc)
    assert ctx.w("moves.json") not in mod._inputs(ctx)  # moves.style = off: the key stays as it was
    m = {"id": "move:0123456789", "kind": "punch-in", "out0": 1.0, "out1": 2.0, "f0": 30, "f1": 60, "scale0": 1.1}
    m |= {"scale1": 1.1, "centre": [[0.5, 0.45], [0.5, 0.45]], "ease": "hold", "reason": "test"}
    write_artifact(ctx.w("moves.json"), "moves", doc | {"style": "subtle", "moves": [m]})
    assert ctx.w("moves.json") in mod._inputs(ctx)


@pytest.mark.parametrize("stage", ["captions", "graphics", "camoverlay", "render"])
def test_stages_after_the_moves_do_not_key_on_the_planner(stage):
    """They read work/moves.json through rushes.render.moves_io, never the planner or the moves stage, so editing the
    planner (or the moves stage) does not re-key them with moves off."""
    from rushes.cache import fingerprint_modules

    mods = set(fingerprint_modules(f"rushes.stages.{stage}"))
    assert "rushes.render.moves_io" in mods
    assert not mods & {"rushes.picture.moves", "rushes.stages.moves"}


def test_moves_io_is_light():
    from rushes.cache import fingerprint_modules

    io = set(fingerprint_modules("rushes.render.moves_io"))
    base = set(fingerprint_modules("rushes.artifacts"))
    assert io - base <= {"rushes.render", "rushes.render.camera", "rushes.render.moves_io"}
