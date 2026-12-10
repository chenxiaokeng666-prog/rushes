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


def test_screen_cuts_alternate_zoom_and_camera_pop_outside_the_decorative_budget():
    pieces = make_pieces([3.0] * 8)
    faces = [{"t": i / 2, "box": None} for i in range(60)]
    cuts = [int(p["f0"]) for p in pieces[1:]]
    p = M.plan(
        pieces,
        words_for(pieces),
        faces,
        FPS,
        cfg(max_per_min=1, min_gap_s=60, cover_screen_cuts=True, cam_cuts=cuts, transition_s=0.4),
        chapters=[],
        sentences=sentences_for(pieces),
        salience=salience_for(pieces, [0.0] * len(pieces)),
    )
    assert all(c["exempt"] is None and c["coverage"] == "cam-overlay-pop+screen-zoom" for c in p.cuts)
    assert all(c["overlay_pop"] == {"scale": 1.06, "duration_s": 0.3} for c in p.cuts)
    assert [m["piece"] for m in p.moves if m.get("cover") == "screen-zoom"] == [1, 3, 5, 7]
    assert all(M.gates(p.doc())[0].values())


def test_screen_cuts_crossfade_for_the_layout_transition_when_no_zoom_fits():
    pieces = make_pieces([3.0] * 4)
    faces = [{"t": i / 2, "box": None} for i in range(40)]
    p = M.plan(
        pieces,
        words_for(pieces),
        faces,
        FPS,
        cfg(headroom=1.0, max_upscale=1.02, cover_screen_cuts=True, transition_s=0.4),
        chapters=[],
        sentences=sentences_for(pieces),
        salience=salience_for(pieces, [0.0] * len(pieces)),
    )
    assert not p.moves
    assert len(p.dissolves) == len(pieces) - 1
    assert all(d["frames"] == 12 and d["f1"] - d["f0"] == 12 for d in p.dissolves)
    assert all(c["exempt"] is None and c["coverage"] == "crossfade" for c in p.cuts)
    assert all(M.gates(p.doc())[0].values())


def test_screen_cut_safety_stays_on_when_decorative_moves_are_off():
    pieces = make_pieces([3.0] * 4)
    p = M.plan(
        pieces,
        words_for(pieces),
        [],
        FPS,
        cfg(style="off", screen_main=True, cover_screen_cuts=True),
        chapters=[],
        sentences=sentences_for(pieces),
        salience=salience_for(pieces, [0.9] * len(pieces)),
    )
    assert p.style == "off"
    assert {m["kind"] for m in p.moves} == {"cut-cover"}
    assert all(c["exempt"] is None for c in p.cuts)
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


# ------------------------------------------------------------------ review findings


def test_a_cut_after_a_retake_is_always_covered_whatever_the_density():
    """The retake cover is a cut cover, not a move: min_gap_s and the per-minute cap never drop it."""
    pieces = make_pieces([3.0] * 6)
    flags = {"90": ["retake"], "91": ["retake"]}
    sents = [*sentences_for(pieces), {"id": 90, "t0": pieces[1]["src0"] - 0.8, "t1": pieces[1]["src0"] - 0.1},
             {"id": 91, "t0": pieces[3]["src0"] - 0.8, "t1": pieces[3]["src0"] - 0.1}]  # fmt: skip
    p = M.plan(pieces, words_for(pieces), track(pieces, [box()] * 6), FPS, cfg(min_gap_s=60, max_per_min=1), chapters=[],
               flags=flags, sentences=sents, cut_sids=[90, 91], salience=salience_for(pieces, [0] * 6))  # fmt: skip
    cut = {c["f"]: c for c in p.cuts}
    for k in (1, 3):  # the face did not even move: a retake was cut here, so it is covered anyway
        c = cut[pieces[k]["f0"]]
        assert c["exempt"] is None, c
    covers = [m for m in p.moves if m["kind"] == "cut-cover"] + p.dissolves
    assert len(covers) == 2 and all("retake" in x["reason"] for x in covers)
    assert all(M.gates(p.doc())[0].values())


def test_missing_salience_and_missing_faces_still_record_every_cut():
    pieces = make_pieces([3.0] * 4)
    p = M.plan(pieces, words_for(pieces), track(pieces, [box(), box(0.03), box(0.03), box(0.03)]), FPS, cfg(), chapters=[])
    assert [m["kind"] for m in p.moves] == ["cut-cover"] and len(p.cuts) == 3  # covers need no salience
    assert any("salience" in w for w in p.warnings)
    q = M.plan(pieces, words_for(pieces), None, FPS, cfg(), chapters=[])
    assert len(q.cuts) == 3 and all(c["exempt"] and "no face" in c["exempt"] for c in q.cuts)
    assert all(M.gates(q.doc())[0].values())


def test_the_gate_fails_a_visible_jump_that_claims_to_be_invisible():
    pieces = make_pieces([3.0] * 3)
    doc = plan(pieces, [box(), box(0.03), box(0.03)]).doc()
    assert all(M.gates(doc)[0].values())
    doc["moves"], doc["dissolves"] = [], []  # the cover is gone, the cut now says nothing visible happened
    doc["cuts"][0]["exempt"] = "no visible jump (the face moves 1 px at 1080p)"
    assert not M.gates(doc)[0]["moves_jump_cuts"]  # its recorded jump is 58 px


def test_ken_burns_follows_an_early_salient_sentence():
    pieces = make_pieces([20.0])
    fz = [{"t": i / 2, "box": None} for i in range(60)]
    sents = sentences_for(pieces)
    sents[0] |= {"t0": pieces[0]["src0"] + 0.2, "t1": pieces[0]["src0"] + 1.2}
    p = M.plan(pieces, words_for(pieces), fz, FPS, cfg(), chapters=[], sentences=sents, salience=salience_for(pieces, [0.9]))
    (m,) = [m for m in p.moves if m["kind"] == "ken-burns"]
    assert m["out0"] <= 0.2 + 1.0 + 1e-6  # it starts at the point, not 12 s before the cut
    assert m["f1"] == pieces[0]["f1"]


def test_ken_burns_on_a_sentence_split_across_a_cut():
    pieces = make_pieces([10.0, 10.0])
    fz = [{"t": i / 2, "box": None} for i in range(80)]
    sents = sentences_for(pieces)
    sents[0] |= {"t0": pieces[1]["src0"] - 1.0, "t1": pieces[1]["src0"] + 3.0}  # starts in piece 0, ends in piece 1
    p = M.plan(pieces, words_for(pieces), fz, FPS, cfg(min_gap_s=0), chapters=[], sentences=sents,
               salience=salience_for(pieces, [0.9, 0]))  # fmt: skip
    for m in (m for m in p.moves if m["kind"] == "ken-burns"):
        assert pieces[m["piece"]]["f0"] <= m["f0"] < m["f1"] <= pieces[m["piece"]]["f1"]
        assert m["f1"] - m["f0"] >= 6 * FPS - 1


def test_the_gate_wants_a_dissolve_record_behind_a_dissolve_cut_and_a_jump_figure_behind_an_invisible_one():
    pieces = make_pieces([3.0] * 3)
    p = plan(pieces, [box(), box(0.004), box(0.004)])
    doc = p.doc()
    assert all(M.gates(doc)[0].values())
    bare = {**doc, "dissolves": []}  # cover: "dissolve" with nothing drawn behind it
    assert not M.gates(bare)[0]["moves_jump_cuts"]
    q = plan(pieces, [box(), box(0.001), box(0.001)]).doc()
    assert all(M.gates(q)[0].values())
    for c in q["cuts"]:
        c.pop("jump_px", None)  # an "invisible" claim with no measurement
    assert not M.gates(q)[0]["moves_jump_cuts"]


def test_a_covered_cut_inside_a_presenter_card_is_tagged_and_the_gate_wants_the_card_dissolve():
    pieces = make_pieces([3.0] * 4)
    span = [pieces[1]["f0"] - 10, pieces[2]["f1"] + 10, "broll:card"]
    p = plan(pieces, [box(), box(0.03), box(0.03), box(0.03)], cards=[span])
    doc = p.doc()
    tagged = {c["f"]: c.get("card") for c in doc["cuts"]}
    assert tagged[pieces[1]["f0"]] == "broll:card" and tagged[pieces[2]["f0"]] == "broll:card"
    assert tagged[pieces[3]["f0"]] is None  # outside the span
    assert not M.gates(doc)[0]["moves_jump_cuts"]  # the card still shows the raw jump
    dissolves = [{"f": pieces[1]["f0"], "broll": "broll:card"}, {"f": pieces[2]["f0"], "broll": "broll:card"}]
    assert M.gates({**doc, "_camoverlay": {"dissolves": dissolves}})[0]["moves_jump_cuts"]
    assert not M.gates({**doc, "_camoverlay": {"dissolves": dissolves[:1]}})[0]["moves_jump_cuts"]
