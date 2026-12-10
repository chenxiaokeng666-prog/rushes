"""Feedback on camera moves: move: ids are review-pack decisions a reviewer can reject (veto), and the stage honours it."""

import json

import pytest

from rushes import feedback as fb
from rushes.artifacts import read_artifact
from rushes.contract import RushesError
from rushes.pipeline import load_stages

from .test_moves import FPS, make_pieces, run
from .test_moves_stage import _events, _run_folder


@pytest.fixture(autouse=True)
def _validate(monkeypatch):
    monkeypatch.setenv("RUSHES_VALIDATE_ARTIFACTS", "1")


def _pack(ctx, tmp_path):
    from rushes.review_pack import KINDS, build

    assert "moves" in KINDS
    return build(ctx.outdir, tmp_path / "pack")


def test_reject_a_move_writes_a_veto_and_applying_twice_changes_nothing(tmp_path):
    ctx = _run_folder(tmp_path)
    _events(ctx)
    p = _pack(ctx, tmp_path)
    m = next(e for e in p["moves"] if e["kind"] == "push-in")
    doc = {"schema": "rushes.feedback/1", "decisions": [{"id": m["id"], "action": "reject", "rev": m["rev"]}]}
    r = fb.apply(p, doc, {}, graphics_anchors={})
    assert r["edits"]["moves"] == [{"kind": "push-in", "t": round(m["src"], 3), "hide": True}]
    assert fb.apply(p, doc, r["edits"], graphics_anchors={})["edits"] == r["edits"]


def test_vetoing_one_source_card_split_fragment_keeps_the_other():
    from rushes.review_pack import pack

    pieces = make_pieces([12.0])
    whole = run(pieces).moves[0]
    third = (whole["f1"] - whole["f0"]) // 3
    card = [whole["f0"] + third, whole["f0"] + 2 * third, "card:source", 0]
    first = run(pieces, covered=[card])
    fragments = [m for m in first.moves if "split around source card" in m["reason"]]
    assert len(fragments) == 2
    assert len({m["src0"] for m in fragments}) == len({tuple(m["key"]) for m in fragments}) == 2

    edl = {"out_fps": FPS, "runtime": pieces[-1]["out1"], "source_duration": pieces[-1]["src1"], "pieces": pieces}
    review = pack(edl, moves=first.moves)
    victim = next(e for e in review["moves"] if e["ref"] == fragments[1]["id"])
    result = fb.apply(
        review,
        {"decisions": [{"id": victim["id"], "action": "reject", "rev": victim["rev"], "key": victim["key"]}]},
        {},
    )
    assert result["edits"]["moves"] == [{"kind": victim["key"][0], "t": victim["key"][2] / 1000, "hide": True}]

    again = run(pieces, covered=[card], vetoes=result["edits"]["moves"])
    assert {(m["id"], m["rev"]) for m in again.moves} == {(m["id"], m["rev"]) for m in first.moves if m["id"] != victim["id"]}


def test_a_move_change_takes_only_its_framing(tmp_path):
    ctx = _run_folder(tmp_path)
    _events(ctx)
    p = _pack(ctx, tmp_path)
    m = p["moves"][0]
    idx = fb._index(p)
    assert fb.check_entry({"id": m["id"], "action": "change", "params": {"scale": 1.2, "centre": [0.4, 0.5]}}, idx) == []
    for bad in ({"zoom": 2}, {"scale": 0.5}, {"scale": 9}, {"centre": [0.5]}, {"centre": [2, 0.5]}, {"scale": True}, {}):
        errs = fb.check_entry({"id": m["id"], "action": "change", "params": bad}, idx)
        assert errs, bad
    with pytest.raises(RushesError):
        fb.apply(p, {"schema": "rushes.feedback/1", "decisions": [{"id": m["id"], "action": "change", "params": {}}]}, {})
    assert fb.check_entry({"id": m["id"], "action": "change", "text": "x"}, idx)  # text is not a move's field


def test_a_framing_maps_to_edits_and_replaces_a_veto(tmp_path):
    ctx = _run_folder(tmp_path)
    _events(ctx)
    p = _pack(ctx, tmp_path)
    m = next(e for e in p["moves"] if e["kind"] == "punch-in")
    assert m["centre"] and len(m["centre"]) == 2  # the pack carries the framing the studio draws
    t = round(m["src"], 3)
    veto = {"schema": "rushes.feedback/1", "decisions": [{"id": m["id"], "action": "reject"}]}
    r = fb.apply(p, veto, {}, graphics_anchors={})
    doc = {
        "schema": "rushes.feedback/1",
        "decisions": [{"id": m["id"], "action": "change", "params": {"centre": [0.4, 0.45], "scale": 1.3}}],
    }
    r = fb.apply(p, doc, r["edits"], graphics_anchors={})
    assert r["edits"]["moves"] == [{"kind": "punch-in", "t": t, "centre": [0.4, 0.45], "scale": 1.3}]
    assert r["changes"][0]["source"] == m["id"]
    assert fb.apply(p, doc, r["edits"], graphics_anchors={})["edits"] == r["edits"]


def test_the_stage_honours_a_framing_within_the_headroom(tmp_path):
    ctx = _run_folder(tmp_path)
    _events(ctx)
    before = read_artifact(ctx.w("moves.json"), "moves")
    punch = next(m for m in before["moves"] if m["kind"] == "punch-in")
    edit = {"kind": "punch-in", "t": round(punch["src0"], 3), "centre": [0.0, 0.0], "scale": 3.0}
    (ctx.take / "edits.json").write_text(json.dumps({"schema": "rushes.edits/2", "moves": [edit]}))
    _events(ctx)
    after = {m["id"]: m for m in read_artifact(ctx.w("moves.json"), "moves")["moves"]}
    m = after[punch["id"]]  # the same id: a framing changes the move, not which move it is
    assert m["scale0"] == m["scale1"] and 1.0 <= m["scale1"] <= 3.0  # 3x asked: capped by the headroom
    assert m["rev"] != punch["rev"] and "framed in review" in m["reason"]
    h = 0.5 / m["scale1"]
    assert m["centre"][0] == m["centre"][1] and abs(m["centre"][1][0] - h) < 1e-3 and abs(m["centre"][1][1] - h) < 1e-3
    others = {k: v for k, v in after.items() if k != punch["id"]}
    assert all(before_m["rev"] == others[before_m["id"]]["rev"] for before_m in before["moves"] if before_m["id"] in others)


def test_reframe_keeps_the_crop_inside_and_the_push_start_wide():
    from rushes.picture.moves import reframe

    push = {"kind": "push-in", "scale0": 1.0, "scale1": 1.1, "centre": [[0.5, 0.5], [0.5, 0.45]], "reason": "r"}
    reframe(push, {"kind": "push-in", "t": 1.0, "scale": 1.4, "centre": [0.9, 0.1]}, cap=1.25, head=2.0)
    assert push["scale0"] == 1.0 and push["scale1"] == 1.25 and push["centre"][0] == [0.5, 0.5]
    assert push["centre"][1] == [1 - 0.4, 0.4] and push["upscale"] == 0.625
    punch = {"kind": "punch-in", "scale0": 1.2, "scale1": 1.2, "centre": [[0.5, 0.4], [0.5, 0.4]], "reason": "r"}
    reframe(punch, {"kind": "punch-in", "t": 1.0, "centre": [0.3, 0.55]}, cap=2.0, head=2.0)
    assert punch["scale0"] == punch["scale1"] == 1.2 and punch["centre"][0] == punch["centre"][1]
    assert punch["centre"][1] == pytest.approx([0.5 / 1.2, 0.55], abs=1e-6)  # x pulled in so the crop stays inside


def test_the_stage_honours_a_veto_and_keeps_the_other_ids(tmp_path):
    ctx = _run_folder(tmp_path)
    _events(ctx)
    before = read_artifact(ctx.w("moves.json"), "moves")["moves"]
    push = next(m for m in before if m["kind"] == "push-in")
    (ctx.take / "edits.json").write_text(
        json.dumps({"schema": "rushes.edits/2", "moves": [{"kind": "push-in", "t": round(push["src0"], 3), "hide": True}]})
    )
    evs = _events(ctx)
    after = read_artifact(ctx.w("moves.json"), "moves")["moves"]
    assert push["id"] not in {m["id"] for m in after}
    assert {m["id"] for m in before if m["kind"] == "punch-in"} <= {m["id"] for m in after}
    assert any(e["type"] == "decided" and "vetoed in review" in e["reason"] for e in evs)


def test_moves_key_follows_only_the_move_vetoes(tmp_path):
    from rushes.pipeline import _input_fps

    st = load_stages()["moves"]
    ctx = _run_folder(tmp_path)
    a = _input_fps(ctx, st.input_paths(ctx), "moves")
    (ctx.take / "edits.json").write_text(json.dumps({"schema": "rushes.edits/2", "cut": [1]}))
    assert _input_fps(ctx, st.input_paths(ctx), "moves") == a
    (ctx.take / "edits.json").write_text(
        json.dumps({"schema": "rushes.edits/2", "cut": [1], "moves": [{"kind": "push-in", "t": 1.0, "hide": True}]})
    )
    assert _input_fps(ctx, st.input_paths(ctx), "moves") != a


@pytest.mark.parametrize("stage", ["plan", "cut", "scan", "graphics", "thumbnails", "shorts", "render"])
def test_a_move_veto_rekeys_no_stage_that_reads_edits_json(tmp_path, stage):
    """edits.json is keyed without its moves section: a veto reaches only the moves stage (work/edits_moves.json),
    and through work/moves.json the stages after it; any other edit still re-keys the stages that read the file."""
    from rushes.pipeline import _input_fps

    st = load_stages()[stage]
    ctx = _run_folder(tmp_path)
    ed = ctx.take / "edits.json"
    ed.write_text(json.dumps({"schema": "rushes.edits/2", "cut": [1]}))
    paths = [p for p in st.input_paths(ctx) if p == ed]
    assert paths, stage
    a = _input_fps(ctx, paths, stage)
    ed.write_text(json.dumps({"schema": "rushes.edits/2", "cut": [1], "moves": [{"kind": "push-in", "t": 1.0, "hide": True}]}))
    assert _input_fps(ctx, paths, stage) == a
    ed.write_text(json.dumps({"schema": "rushes.edits/2", "cut": [1, 2]}))
    assert _input_fps(ctx, paths, stage) != a
