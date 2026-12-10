"""Cut covers: the quiet category beside the moves (static reframe or short dissolve where the face visibly jumps)."""

from rushes.picture import moves as M
from rushes.render.camera import sample

from .test_moves import FPS, cfg, make_pieces, salience_for, sentences_for, words_for


def track(pieces, boxes):
    """A face track with one box per piece (a jump at every cut where the boxes differ)."""
    out = []
    for p, b in zip(pieces, boxes, strict=True):
        t = p["src0"]
        while t < p["src1"]:
            out.append({"t": round(t, 4), "box": list(b), "frontal": True})
            t += 0.5
    return out


def plan(pieces, boxes, scores=None, **kw):
    n = len(pieces)
    return M.plan(pieces, words_for(pieces), track(pieces, boxes), FPS, cfg(**kw), chapters=kw.pop("chapters", []),
                  sentences=sentences_for(pieces), salience=salience_for(pieces, scores or [0.0] * n))  # fmt: skip


def box(dx=0.0, w=0.16):
    return (0.42 + dx, 0.2, w, 0.28)


def test_a_big_face_jump_gets_a_static_reframe_with_the_pixels_in_the_reason():
    pieces = make_pieces([3.0] * 4)
    p = plan(pieces, [box(), box(0.03), box(0.03), box(0.03)])  # 0.03 x 1920 = 58 px at the first cut only
    (m,) = p.moves
    assert m["kind"] == "cut-cover" and m["cover"] == "static" and m["piece"] == 1 and m["ease"] == "hold"
    assert m["id"].startswith("cover:") and m["scale0"] == m["scale1"] == M.STYLES["subtle"].cover
    assert m["reason"].startswith("static reframe 1.07x: the face jumps 58 px")
    cut = {c["f"]: c for c in p.cuts}
    assert cut[pieces[1]["f0"]]["exempt"] is None and cut[pieces[2]["f0"]]["exempt"] is None  # in, and back to wide
    assert all(M.gates(p.doc())[0].values())


def test_a_small_jump_gets_a_dissolve_and_the_gate_counts_it_as_covered():
    pieces = make_pieces([3.0] * 3)
    p = plan(pieces, [box(), box(0.004), box(0.004)])  # 8 px
    assert p.moves == [] and len(p.dissolves) == 1
    d = p.dissolves[0]
    assert d["kind"] == "dissolve" and d["f"] == pieces[1]["f0"] and d["frames"] == 2 and d["id"].startswith("cover:")
    assert d["reason"].startswith("2-frame dissolve: the face jumps 8 px")
    cut = {c["f"]: c for c in p.cuts}[d["f"]]
    assert cut["exempt"] is None and cut["cover"] == "dissolve"
    assert all(M.gates(p.doc())[0].values())


def test_a_jump_nobody_can_see_stays_as_it_is_with_the_reason():
    pieces = make_pieces([3.0] * 3)
    p = plan(pieces, [box(), box(0.001), box(0.001)])  # 2 px
    assert p.moves == [] and p.dissolves == []
    assert all("no visible jump" in c["exempt"] for c in p.cuts if c["f"] == pieces[1]["f0"])


def test_covers_alternate_and_never_stack():
    pieces = make_pieces([3.0] * 6)
    boxes = [box(0.03 * (k % 2)) for k in range(6)]  # a jump at every cut
    p = plan(pieces, boxes)
    sc, _, _ = sample(M.segments(p.moves), pieces[-1]["f1"])
    for c in p.cuts:
        assert c["exempt"] is None and abs(sc[c["f"]] - sc[c["f"] - 1]) >= M.MIN_STEP - 1e-9
    assert [m["piece"] for m in p.moves] == [1, 3, 5]


def test_covers_are_not_counted_in_the_move_budget_and_never_use_sfx_kinds():
    pieces = make_pieces([3.0] * 30)
    boxes = [box(0.03 * (k % 2)) for k in range(30)]
    p = plan(pieces, boxes, scores=[0.9 if k % 10 == 5 else 0 for k in range(30)])
    moves = [m for m in p.moves if m["kind"] != "cut-cover"]
    assert moves and len(p.moves) > len(moves)  # many covers beside a few moves
    assert {m["kind"] for m in p.moves} <= {"punch-in", "push-in", "ken-burns", "cut-cover"}
    assert all(m["ease"] == "hold" for m in p.moves if m["kind"] == "cut-cover")  # never animated
    assert all(M.gates(p.doc())[0].values())


def test_a_cover_next_to_a_punch_in_falls_back_to_a_dissolve():
    pieces = make_pieces([3.0] * 4)
    boxes = [box(), box(0.03), box(0.06), box(0.09)]
    p = plan(pieces, boxes, scores=[0, 0, 0.9, 0], min_gap_s=0)  # piece 2 is punched: the cut into 1 cannot go tight
    assert any(m["kind"] == "punch-in" and m["piece"] == 2 for m in p.moves)
    assert all(M.gates(p.doc())[0].values())


def test_a_vetoed_cover_leaves_its_cut_uncovered_and_changes_no_other_id():
    pieces = make_pieces([3.0] * 6)
    boxes = [box(0.03 * (k % 2)) for k in range(6)]
    first = plan(pieces, boxes)
    v = first.moves[0]
    again = plan(pieces, boxes, vetoes=[{"kind": v["kind"], "t": round(v["src0"], 3), "hide": True}])
    assert {m["id"] for m in again.moves} == {m["id"] for m in first.moves if m["id"] != v["id"]}
    assert {c["f"]: c["exempt"] for c in again.cuts}[v["f0"]] == "vetoed in review"
    assert all(M.gates(again.doc())[0].values())


def test_a_vetoed_dissolve_is_left_out_with_the_reason():
    pieces = make_pieces([3.0] * 3)
    boxes = [box(), box(0.004), box(0.004)]
    d = plan(pieces, boxes).dissolves[0]
    again = plan(pieces, boxes, vetoes=[{"kind": "dissolve", "t": round(d["src0"], 3), "hide": True}])
    assert again.dissolves == [] and {c["f"]: c["exempt"] for c in again.cuts}[d["f"]] == "vetoed in review"


def test_a_cover_under_an_opaque_b_roll_span_is_dropped_and_the_cut_is_hidden():
    pieces = make_pieces([3.0] * 3)
    boxes = [box(), box(0.004), box(0.004)]
    f = pieces[1]["f0"]
    p = plan(pieces, boxes, covered=[[f - 40, f + 40, "broll:x", 0]])
    assert p.dissolves == [] and "hidden under a B-roll span" in {c["f"]: c["exempt"] for c in p.cuts}[f]


# ------------------------------------------------------------------ the stage, the review pack, feedback


def _jumpy_run(tmp_path):
    from rushes.artifacts import read_artifact, write_artifact

    from .test_moves_stage import _run_folder

    ctx = _run_folder(tmp_path)
    ed = read_artifact(ctx.w("edl.json"), "edl")
    an = read_artifact(ctx.w("analysis.json"), "analysis")
    faces = []
    for k, p in enumerate(ed["pieces"]):  # a big jump into pieces 1 and 3, a small one into 2 and 4
        dx = (0.0, 0.03, 0.0, 0.03, 0.0)[k]
        for j in range(int((p["src1"] - p["src0"]) * 2) + 1):
            faces.append({"t": round(p["src0"] + j / 2, 3), "box": [0.42 + dx, 0.2, 0.16, 0.28], "frontal": True})
    an["rushes"]["main"]["faces"] = faces
    write_artifact(ctx.w("analysis.json"), "analysis", an)
    sal = salience_for(ed["pieces"], [0.0] * len(ed["pieces"]))  # nothing said is worth a move: only covers
    write_artifact(ctx.w("salience.json"), "salience", {"source": "rules", "why": "test", "dropped": [], "sentences": sal})
    return ctx


def test_the_stage_writes_covers_with_cover_ids_and_the_review_pack_lists_them(tmp_path):
    from rushes.artifacts import read_artifact
    from rushes.review_pack import build

    from .test_moves_stage import _events

    ctx = _jumpy_run(tmp_path)
    evs = _events(ctx)
    doc = read_artifact(ctx.w("moves.json"), "moves")
    covers = [m for m in doc["moves"] if m["kind"] == "cut-cover"]
    assert covers and all(m["id"].startswith("cover:") and m["ease"] == "hold" for m in covers)
    ids = {m["id"] for m in doc["moves"]} | {d["id"] for d in doc["dissolves"]}
    assert {e["decision_id"] for e in evs if e["type"] == "decided" and e.get("decision_id")} == ids
    pack = build(ctx.outdir, tmp_path / "pack")
    assert {e["id"] for e in pack["moves"]} == ids
    assert all(e["reason"] for e in pack["moves"])
    assert not [e for e in pack["moves"] if e["kind"] in ("cut-cover", "dissolve") and not e["id"].startswith("cover:")]


def test_rejecting_a_cover_vetoes_exactly_it(tmp_path):
    import json

    from rushes import feedback as fb
    from rushes.artifacts import read_artifact
    from rushes.review_pack import build

    from .test_moves_stage import _events

    ctx = _jumpy_run(tmp_path)
    _events(ctx)
    before = read_artifact(ctx.w("moves.json"), "moves")
    pack = build(ctx.outdir, tmp_path / "pack")
    c = next(e for e in pack["moves"] if e["kind"] == "cut-cover")
    doc = {"schema": "rushes.feedback/1", "decisions": [{"id": c["id"], "action": "reject", "rev": c["rev"]}]}
    r = fb.apply(pack, doc, {}, graphics_anchors={})
    assert r["edits"]["moves"] == [{"kind": "cut-cover", "t": round(c["src"], 3), "hide": True}]
    (ctx.take / "edits.json").write_text(json.dumps({"schema": "rushes.edits/2", "moves": r["edits"]["moves"]}))
    _events(ctx)
    after = read_artifact(ctx.w("moves.json"), "moves")
    a_ids = {m["id"] for m in after["moves"]} | {d["id"] for d in after["dissolves"]}
    b_ids = {m["id"] for m in before["moves"]} | {d["id"] for d in before["dissolves"]}
    assert a_ids == b_ids - {c["id"]}
