"""Feedback on camera moves: move: ids are review-pack decisions a reviewer can reject (veto), and the stage honours it."""

import json

import pytest

from rushes import feedback as fb
from rushes.artifacts import read_artifact
from rushes.contract import RushesError
from rushes.pipeline import load_stages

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


def test_a_move_takes_approve_or_reject_not_change(tmp_path):
    ctx = _run_folder(tmp_path)
    _events(ctx)
    p = _pack(ctx, tmp_path)
    m = p["moves"][0]
    errs = fb.check_entry({"id": m["id"], "action": "change", "params": {"scale": 1.2}}, fb._index(p))
    assert errs and "approve or reject" in " ".join(errs)
    with pytest.raises(RushesError):
        fb.apply(p, {"schema": "rushes.feedback/1", "decisions": [{"id": m["id"], "action": "change", "params": {}}]}, {})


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
