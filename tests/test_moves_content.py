"""Moves are intentional (MOV): driven by what is said (salience) and how (prosody), few, each with a readable reason."""

import pytest

from rushes.picture import moves as M
from rushes.render.camera import sample

from .test_moves import FPS, cfg, face_track, make_pieces, salience_for, sentences_for, words_for


def plan(pieces, scores, reasons=None, texts=None, prosody=None, **kw):
    sents = sentences_for(pieces, texts)
    sal = salience_for(pieces, scores, reasons)
    return M.plan(pieces, words_for(pieces), face_track(pieces), FPS, cfg(**kw), chapters=[], sentences=sents,
                  salience=sal, prosody=prosody)  # fmt: skip


def test_no_salient_sentence_means_no_moves_and_a_still_face_needs_no_cover():
    pieces = make_pieces([3.0] * 6)
    p = plan(pieces, [0.0] * 6)
    assert p.moves == [] and p.dissolves == []
    assert all(str(c["exempt"]).startswith("no visible jump") for c in p.cuts)
    assert all(M.gates(p.doc())[0].values())


def test_no_salience_file_places_nothing_and_says_why():
    pieces = make_pieces([3.0] * 4)
    p = M.plan(pieces, words_for(pieces), face_track(pieces), FPS, cfg(), chapters=[])
    assert p.moves == [] and any("salience" in w for w in p.warnings)


def test_a_key_point_after_a_cut_gets_a_punch_in_with_its_words_as_the_reason():
    pieces = make_pieces([3.0] * 4)
    texts = {2: "The key thing to take away is that the ice is going."}
    p = plan(pieces, [0, 0, 0.8, 0], reasons={2: "key_point"}, texts=texts)
    (m,) = p.moves
    assert m["kind"] == "punch-in" and m["piece"] == 2
    assert m["reason"].startswith("punch-in on a key point: 'The key thing to take away...'")
    assert m["moment"]["sid"] == 2 and m["moment"]["reason"] == "key_point" and m["moment"]["score"] == pytest.approx(0.8)
    assert {c["f"]: c["exempt"] for c in p.cuts}[pieces[2]["f0"]] is None  # cut into it is covered
    assert {c["f"]: c["exempt"] for c in p.cuts}[pieces[3]["f0"]] is None  # and the cut back to wide


def test_a_number_gets_a_push_in_before_it_naming_the_figure():
    pieces = make_pieces([2.0, 10.0])
    texts = {1: "So we are about 1.5 degrees warmer than before."}
    words = words_for(pieces)
    # the figure is said 6 s into the long piece: the push (the last 6-12 s) builds toward it
    words += [{"i": 99, "w": "1.5", "t0": pieces[1]["src0"] + 6.0, "t1": pieces[1]["src0"] + 6.4},
              {"i": 100, "w": "degrees", "t0": pieces[1]["src0"] + 6.4, "t1": pieces[1]["src0"] + 7.0}]  # fmt: skip
    sents = sentences_for(pieces, texts)
    sents[1]["t0"] = pieces[1]["src0"] + 5.0
    sal = salience_for(pieces, [0, 0.7], {1: "number"}, cues={1: ["number: 1.5", "number: degrees"]})
    p = M.plan(pieces, words, face_track(pieces), FPS, cfg(), chapters=[], sentences=sents, salience=sal)
    (m,) = p.moves
    assert m["kind"] == "push-in"
    assert m["reason"].startswith("push-in before the number '1.5 degrees'")
    assert m["f1"] == pieces[1]["f1"]


def test_delivery_tips_a_borderline_sentence_over_the_threshold_and_is_named():
    pieces = make_pieces([3.0] * 3)
    pr = {1: {"lift": 1.0, "cues": ["after a 0.9 s pause", "pitch peak"]}}
    assert plan(pieces, [0, 0.4, 0]).moves == []  # said flat: under min_salience
    (m,) = plan(pieces, [0, 0.4, 0], prosody=pr).moves
    assert "after a 0.9 s pause" in m["reason"] and "pitch peak" in m["reason"] and m["piece"] == 1


def test_delivery_never_makes_a_flat_sentence_a_point():
    pieces = make_pieces([3.0] * 3)
    pr = {1: {"lift": 1.0, "cues": ["pitch peak"]}}
    assert plan(pieces, [0, 0.1, 0], prosody=pr).moves == []


def test_density_is_capped_per_minute_with_a_minimum_gap():
    pieces = make_pieces([3.0] * 60)  # 3 minutes, every sentence a point
    p = plan(pieces, [0.9] * 60, min_gap_s=0)
    starts = sorted(m["out0"] for m in p.moves)
    assert starts
    for a in starts:
        assert sum(a <= b < a + 60 for b in starts) <= M.STYLES["subtle"].max_per_min
    q = plan(pieces, [0.9] * 60)  # the style's own gap
    s = sorted(m["out0"] for m in q.moves)
    assert all(b - a >= M.STYLES["subtle"].min_gap_s - 1e-9 for a, b in zip(s, s[1:]))
    assert len(q.moves) / 3.0 <= M.STYLES["subtle"].max_per_min
    assert all(M.gates(q.doc())[0].values())


def test_the_best_moments_win_the_slots():
    pieces = make_pieces([3.0] * 8)
    scores = [0, 0.55, 0, 0.95, 0, 0.6, 0, 0.9]
    p = plan(pieces, scores, min_gap_s=0, max_per_min=2)
    assert sorted(m["piece"] for m in p.moves) == [3, 7]  # two per minute: the 0.95 and the 0.9
    assert any("per minute" in c["reason"] for c in p.considered)


def test_two_neighbouring_punch_ins_never_happen():
    pieces = make_pieces([3.0] * 6)
    p = plan(pieces, [0, 0.9, 0.9, 0.9, 0.9, 0], min_gap_s=0, max_per_min=10)
    ks = sorted(m["piece"] for m in p.moves if m["kind"] == "punch-in")
    assert all(b - a > 1 for a, b in zip(ks, ks[1:]))
    sc, _, _ = sample(M.segments(p.moves), pieces[-1]["f1"])
    assert all(c["exempt"] is not None or abs(sc[c["f"]] - sc[c["f"] - 1]) >= M.MIN_STEP for c in p.cuts)


def test_a_vetoed_content_move_keeps_every_other_move():
    pieces = make_pieces([3.0] * 8)
    first = plan(pieces, [0, 0.9, 0, 0, 0.9, 0, 0, 0.9], min_gap_s=0)
    v = first.moves[1]
    again = plan(pieces, [0, 0.9, 0, 0, 0.9, 0, 0, 0.9], min_gap_s=0,
                 vetoes=[{"kind": v["kind"], "t": round(v["src0"], 3), "hide": True}])  # fmt: skip
    assert {m["id"] for m in again.moves} == {m["id"] for m in first.moves if m["id"] != v["id"]}
    assert all(M.gates(again.doc())[0].values())


def test_every_move_has_a_decision_with_the_moment():
    pieces = make_pieces([3.0] * 6)
    p = plan(pieces, [0, 0.9, 0, 0, 0.7, 0], min_gap_s=0, reasons={1: "emphasis", 4: "turn"})
    assert len(p.moves) == 2
    dec = {c["decision_id"]: c for c in p.considered if c.get("decision_id")}
    assert set(dec) == {m["id"] for m in p.moves}
    assert "an emphasis line" in p.moves[0]["reason"] and "a turn in the argument" in p.moves[1]["reason"]


def test_a_quantity_word_is_called_a_quantity_not_a_number():
    pieces = make_pieces([3.0] * 3)
    sal = salience_for(pieces, [0, 0.7, 0], {1: "number"}, cues={1: ["number: decades"]})
    p = M.plan(pieces, words_for(pieces), face_track(pieces), FPS, cfg(), chapters=[], sentences=sentences_for(pieces),
               salience=sal)  # fmt: skip
    assert "on the quantity 'decades'" in p.moves[0]["reason"]


def test_a_push_in_next_to_a_wide_piece_is_not_blocked():
    pieces = make_pieces([2.0, 10.0, 3.0])
    sents = sentences_for(pieces, {1: "So the answer is about 1.5 degrees."})
    sents[1]["t0"] = pieces[1]["src0"] + 5.0  # said mid-piece, so the cut does not land on it
    p = M.plan(pieces, words_for(pieces), face_track(pieces), FPS, cfg(), chapters=[], sentences=sents,
               salience=salience_for(pieces, [0, 0.8, 0], {1: "number"}))  # fmt: skip
    assert [m["kind"] for m in p.moves] == ["push-in"] and 1.03 <= p.moves[0]["scale1"] <= 1.05


def test_one_moment_gets_one_move():
    pieces = make_pieces([12.0, 3.0])
    sents = sentences_for(pieces)
    sents[0]["t1"] = pieces[1]["src0"] + 2.0  # one long sentence runs across the cut
    p = M.plan(pieces, words_for(pieces), face_track(pieces), FPS, cfg(), chapters=[], sentences=sents,
               salience=salience_for(pieces, [0.9, 0]))  # fmt: skip
    assert len(p.moves) == 1
