"""B-roll placement: phrase matching, span rules, spacing, vetoes (rushes.broll)."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rushes import broll as B
from rushes.timeline import Piece, frame_pieces

FPS = 30.0
GIS = {"phrases": ["temperature anomal", "the map"], "min_s": 4.0, "max_s": 10.0}


def _words(text: str, start: float = 0.0, step: float = 0.4) -> list[dict]:
    return [{"w": w, "t0": start + k * step, "t1": start + k * step + 0.3, "i": k} for k, w in enumerate(text.split())]


def _sents(words: list[dict], ends: list[int]) -> list[dict]:
    out, a = [], 0
    for s, e in enumerate(ends):
        out.append({"id": s, "w0": a, "w1": e, "t0": words[a]["t0"], "t1": words[e]["t1"]})
        a = e + 1
    return out


def _plan(words, sents, spans, inserts=None, **cfg):  # noqa: ANN001
    pieces = frame_pieces(spans, FPS)
    return B.plan(words, sents, pieces, [], pieces[-1].out1, FPS, inserts or {"gis": GIS}, cfg)


def test_phrase_matching_is_case_insensitive_with_a_prefix_last_word():
    assert B.matches(["temperature", "anomal"], ["temperature", "anomalies"])
    assert B.matches(B.phrase_tokens("Temperature Anomal"), [B.norm("TEMPERATURE"), B.norm("anomalies,")])
    assert not B.matches(["temperature", "anomal"], ["temperatures", "anomalies"])  # only the last is a prefix
    assert not B.matches(["the", "map"], ["there", "map"])
    assert B.matches(["the", "map"], ["the", "maps"])
    assert not B.matches(["warming"], [])


def test_span_runs_from_the_word_to_the_end_of_its_sentence():
    text = "so we use temperature anomalies to compare stations across the whole globe today . next one here"
    w = _words(text)
    s = _sents(w, [13, 16])
    p = _plan(w, s, [(0.0, 10.0)], lead_s=0.2)
    assert len(p.spans) == 1
    sp = p.spans[0]
    assert sp["f0"] == round((w[3]["t0"] - 0.2) * FPS)  # lead before "temperature"
    assert abs(sp["out1"] - w[13]["t1"]) <= 1 / FPS  # the sentence's last word ("."), 4.4 s span: within [4, 10]
    assert sp["id"].startswith("broll:") and sp["key"] == ["gis", round(w[3]["t0"] * 1000)]
    assert sp["clip_f0"] == 0 and sp["layout"] == "screen+cam"


def test_span_is_clamped_to_min_and_max():
    w = _words("temperature anomalies . " + " ".join(["word"] * 60))
    s = _sents(w, [2, len(w) - 1])
    short = _plan(w, s, [(0.0, 30.0)])
    assert short.spans[0]["f1"] - short.spans[0]["f0"] == round(4.0 * FPS)  # the sentence is 1 s: min_s
    w2 = _words("temperature anomalies " + " ".join(["word"] * 60))
    long_ = _plan(w2, _sents(w2, [len(w2) - 1]), [(0.0, 30.0)])
    assert long_.spans[0]["f1"] - long_.spans[0]["f0"] == round(10.0 * FPS)  # the sentence is 25 s: max_s


def test_span_never_starts_next_to_a_join_and_stops_at_the_chapter():
    w = _words("aa bb temperature anomalies " + " ".join(["word"] * 40))
    s = _sents(w, [len(w) - 1])
    # a cut right before "temperature" (take 0.8 s): the join sits on the output at 0.7 s
    pieces = frame_pieces([(0.0, 0.7), (0.8, 20.0)], FPS)
    p = B.plan(w, s, pieces, [{"t": 0.0}, {"t": 5.5}], pieces[-1].out1, FPS, {"gis": GIS}, {"join_guard_s": 0.3})
    sp = p.spans[0]
    assert sp["out0"] >= 0.7 + 0.3 - 1e-9  # pushed after the join
    assert sp["out1"] <= 5.5 + 1e-9  # the next chapter starts at 5.5 s


def test_nearby_spans_of_one_insert_merge_and_spacing_drops_the_rest():
    words = _words("temperature anomalies a b c d e the map f g . " + " ".join(["x"] * 30) + " the map again")
    s = _sents(words, [11, len(words) - 1])
    p = _plan(words, s, [(0.0, 40.0)], merge_gap_s=2.0, min_gap_s=15.0, max_per_min=4)
    assert len(p.spans) == 1 and p.spans[0].get("merged")  # "the map" 2.8 s later merged into the first span
    assert any("min_gap_s" in d["reason"] for d in p.dropped)  # "the map again" 17 s in: too close after the span


def test_sting_edges_stop_spans_and_prevent_merging_across_the_gap():
    words = [
        {"w": "warming", "t0": 4.0, "t1": 4.3, "i": 0},
        {"w": "warming", "t0": 5.1, "t1": 5.4, "i": 1},
    ]
    sents = _sents(words, [0, 1])
    pieces = [
        Piece("main", 0.0, 5.0, 0.0, 5.0, 0, 150),
        Piece("main", 5.0, 10.0, 6.5, 11.5, 195, 345),
    ]
    inserts = {"w": {"phrases": ["warming"], "min_s": 1.0, "max_s": 4.0}}
    got = B.plan(
        words,
        sents,
        pieces,
        [],
        11.5,
        FPS,
        inserts,
        {"merge_gap_s": 2.0, "min_gap_s": 0.0, "max_per_min": 10, "join_guard_s": 0.0, "lead_s": 0.0},
    )
    assert [(s["f0"], s["f1"]) for s in got.spans] == [(120, 150), (198, 228)]
    assert all(not (s["f0"] < 150 and s["f1"] > 150) for s in got.spans)
    assert all(not (s["f0"] < 195 and s["f1"] > 195) for s in got.spans)


def test_max_per_min():
    words = _words(" ".join((["warming"] + ["x"] * 25) * 4), step=0.5)
    s = _sents(words, [len(words) - 1])
    ins = {"w": {"phrases": ["warming"], "min_s": 4.0, "max_s": 4.0}}
    p = _plan(words, s, [(0.0, 60.0)], ins, min_gap_s=1.0, max_per_min=2)
    assert len(p.spans) == 2 and any("max_per_min" in d["reason"] for d in p.dropped)


def test_veto_removes_exactly_that_span_and_keeps_every_other_id():
    words = _words(" ".join((["warming"] + ["x"] * 59) * 3), step=0.5)  # a mention every 30 s
    s = _sents(words, [len(words) - 1])
    ins = {"w": {"phrases": ["warming"], "min_s": 4.0, "max_s": 6.0}}
    pieces = frame_pieces([(0.0, 90.0)], FPS)
    base = B.plan(words, s, pieces, [], 90.0, FPS, ins, {"min_gap_s": 5.0, "max_per_min": 4})
    assert len(base.spans) == 3
    victim = base.spans[1]
    vetoed = B.plan(
        words,
        s,
        pieces,
        [],
        90.0,
        FPS,
        ins,
        {"min_gap_s": 5.0, "max_per_min": 4},
        [{"insert": "w", "t": round(victim["src"], 3), "hide": True}],
    )
    assert [x["id"] for x in vetoed.spans] == [x["id"] for x in base.spans if x["id"] != victim["id"]]
    assert [(x["f0"], x["f1"]) for x in vetoed.spans] == [(x["f0"], x["f1"]) for x in base.spans if x is not victim]
    assert any(d["reason"].startswith("vetoed in review") for d in vetoed.dropped)


def test_continue_playback_carries_the_clip_position():
    words = _words(" ".join((["warming"] + ["x"] * 59) * 3), step=0.5)
    s = _sents(words, [len(words) - 1])
    ins = {"w": {"phrases": ["warming"], "min_s": 4.0, "max_s": 4.0, "playback": "continue"}}
    pieces = frame_pieces([(0.0, 90.0)], FPS)
    p = B.plan(words, s, pieces, [], 90.0, FPS, ins, {"min_gap_s": 5.0, "max_per_min": 4}, clip_frames={"w": 300})
    assert [x["clip_f0"] for x in p.spans] == [0, 120, 240]
    p2 = B.plan(words, s, pieces, [], 90.0, FPS, ins, {"min_gap_s": 5.0, "max_per_min": 4}, clip_frames={"w": 200})
    assert [x["clip_f0"] for x in p2.spans] == [0, 120, 0]  # past the clip's end: from the start again
    ins["w"]["playback"] = "restart"
    p3 = B.plan(words, s, pieces, [], 90.0, FPS, ins, {"min_gap_s": 5.0, "max_per_min": 4}, clip_frames={"w": 300})
    assert [x["clip_f0"] for x in p3.spans] == [0, 0, 0]


def test_no_inserts_or_no_match_places_nothing():
    w = _words("nothing to see here")
    assert _plan(w, _sents(w, [3]), [(0.0, 3.0)]).spans == []
    pieces = frame_pieces([(0.0, 3.0)], FPS)
    assert B.plan(w, [], pieces, [], 3.0, FPS, {}, {}).spans == []


@settings(max_examples=60, deadline=None)
@given(
    cuts=st.lists(st.floats(0.05, 2.0), min_size=1, max_size=12),
    hits=st.lists(st.integers(0, 150), min_size=1, max_size=10),
    min_s=st.floats(1.0, 5.0),
    extra=st.floats(0.0, 8.0),
    gap=st.floats(0.0, 20.0),
    per_min=st.integers(0, 4),
)
def test_span_invariants(cuts, hits, min_s, extra, gap, per_min):
    toks = ["x"] * 160
    for h in hits:
        toks[h] = "warming"
    words = _words(" ".join(toks), step=0.25)
    sents = _sents(words, sorted({min(159, h + 9) for h in hits} | {159}))
    # kept pieces with small holes between them (joins on the output)
    spans, t = [], 0.0
    for c in cuts:
        spans.append((t, t + 3.0))
        t += 3.0 + c
    pieces = frame_pieces(spans, FPS)
    runtime = pieces[-1].out1
    ins = {"w": {"phrases": ["warming"], "min_s": min_s, "max_s": min_s + extra}}
    cfg = {"min_gap_s": gap, "max_per_min": per_min, "join_guard_s": 0.3}
    p = B.plan(words, sents, pieces, [], runtime, FPS, ins, cfg)
    joins = [q.out0 for q in pieces[1:]]
    prev = None
    for k, sp in enumerate(p.spans):
        n = sp["f1"] - sp["f0"]
        assert round(min_s * FPS) <= n <= round((min_s + extra) * FPS) + 1
        assert 0 <= sp["f0"] and sp["f1"] <= round(runtime * FPS)
        assert all(abs(sp["out0"] - j) >= 0.3 - 1 / FPS for j in joins), (sp, joins)
        if prev is not None:
            assert sp["f0"] >= prev["f1"] and (sp["f0"] - prev["f1"]) / FPS >= gap - 1e-6
        if per_min:
            assert sum(0 <= sp["f0"] - q["f0"] < 60 * FPS for q in p.spans[: k + 1]) <= per_min
        prev = sp
    assert len({sp["id"] for sp in p.spans}) == len(p.spans)


def test_bokeh_skips_only_pieces_hidden_by_the_opaque_part_of_a_span():
    from rushes.stages.bokeh import _hidden_by_broll

    spans = [{"id": "broll:x", "f0": 100, "f1": 400, "fade": 0.4}]  # 12 fade frames at 30 fps each side
    assert _hidden_by_broll(spans, 112, 388, 30.0) == "broll:x"
    assert _hidden_by_broll(spans, 105, 300, 30.0) is None  # shows through the crossfade in
    assert _hidden_by_broll(spans, 300, 395, 30.0) is None  # and the crossfade out
    assert _hidden_by_broll([], 0, 10, 30.0) is None


def _mv_plan(covered=None):  # noqa: ANN001, ANN202
    """Three back-to-back pieces of 360 frames in one sentence: push-in, punch-in (cut 360), push-in (cut 720)."""
    from rushes.picture import moves as M

    pieces = [
        {"src0": k * 13.0, "src1": k * 13.0 + 12.0, "out0": k * 12.0, "out1": (k + 1) * 12.0, "f0": k * 360,
         "f1": (k + 1) * 360, "rush": "main", "sids": [0]}
        for k in range(3)
    ]  # fmt: skip
    words = [{"w": f"w{k}", "t0": k * 0.5, "t1": k * 0.5 + 0.4, "i": k} for k in range(80)]
    faces = [{"t": t / 2, "box": [0.4, 0.2, 0.2, 0.3], "frontal": True} for t in range(80)]
    cfg = {"style": "subtle", "max_per_min": 0.0, "max_upscale": 0.0, "over_headroom": "cap", "headroom": 2.0, "vetoes": []}
    p = M.plan(pieces, words, faces, 30.0, cfg | ({"covered": covered} if covered is not None else {}))
    return p, M.gates(p.doc())[0]


def _sig(p):  # noqa: ANN001, ANN202
    return [(m["id"], m["kind"], m["f0"], m["f1"]) for m in p.moves]


def test_moves_fixture_places_a_punch_in_on_the_first_cut():
    base, gates = _mv_plan()
    assert [m["kind"] for m in base.moves] == ["push-in", "punch-in", "push-in"]
    assert all(c["exempt"] is None for c in base.cuts) and gates["moves_jump_cuts"]


def test_a_span_strictly_inside_one_piece_exempts_no_cut_and_keeps_every_move():
    """Both cuts (360, 720) are on screen: their framing must still change, and the punch-in under the span is
    invisible anyway, so nothing is left out."""
    base, _ = _mv_plan()
    p, gates = _mv_plan([[600, 700, "broll:x", 12]])
    assert _sig(p) == _sig(base)
    assert all(c["exempt"] is None for c in p.cuts), p.cuts
    assert gates["moves_jump_cuts"]


@pytest.mark.parametrize("span", [[360, 700, "broll:x", 12], [400, 720, "broll:x", 12], [350, 600, "broll:x", 12],
                                  [360, 720, "broll:x", 0]])  # fmt: skip
def test_a_cut_at_a_span_edge_or_in_its_crossfade_is_visible_and_stays_covered(span):
    base, _ = _mv_plan()
    p, gates = _mv_plan([span])
    assert _sig(p) == _sig(base)  # every move is (partly) on screen
    assert all(c["exempt"] is None for c in p.cuts), p.cuts
    assert gates["moves_jump_cuts"]


def test_a_span_hiding_a_whole_piece_drops_its_move_and_exempts_only_its_hidden_cuts():
    base, _ = _mv_plan()
    p, gates = _mv_plan([[300, 800, "broll:x", 12]])  # opaque 312..788: cuts 360 and 720 hidden, punch-in inside
    punch = next(m for m in base.moves if m["kind"] == "punch-in")
    assert _sig(p) == [s for s in _sig(base) if s[0] != punch["id"]]  # other ids unchanged
    assert all(c["exempt"] and "hidden under a B-roll span (broll:x)" in c["exempt"] for c in p.cuts), p.cuts
    assert any("under a B-roll span (broll:x)" in c["reason"] for c in p.considered)
    assert gates["moves_jump_cuts"]


def test_a_hidden_cut_whose_punch_in_is_kept_is_not_marked_uncovered():
    base, _ = _mv_plan()
    p, gates = _mv_plan([[300, 600, "broll:x", 0]])  # cut 360 hidden, its punch-in runs on screen past 600
    assert _sig(p) == _sig(base)
    assert all(c["exempt"] is None for c in p.cuts), p.cuts
    assert not any("jump cut left uncovered" in c["reason"] for c in p.considered)
    assert gates["moves_jump_cuts"]


def test_hidden_frames_are_the_opaque_part_only():
    from rushes.picture.moves import hidden_cut

    opaque = [(312, 788, "broll:x")]
    assert hidden_cut(opaque, 360) == "broll:x"
    assert hidden_cut(opaque, 312) is None  # frame 311 is in the crossfade
    assert hidden_cut(opaque, 313) == "broll:x"
    assert hidden_cut(opaque, 788) is None and hidden_cut(opaque, 787) == "broll:x"


def test_example_nasa_interview_profile_loads_and_validates():
    from pathlib import Path

    from rushes.profiles import load

    ex = Path(__file__).resolve().parents[1] / "examples" / "profiles"
    p = load("nasa-interview", extra=[str(ex)], hardware="cpu")
    assert p.values["ingest.main"] == "cam*" and p.values["camoverlay.enabled"] is True
    ins = p.values["broll.inserts"]["gistemp"]
    assert ins["layout"] == "screen+cam" and "temperature anomal" in ins["phrases"]
    assert p.values["graphics.links"]["temperature anomalies"]["label"] == "GISTEMP data"
    assert p.values["graphics.lower_third"]["template"] == ""
    assert "NASA does not endorse Rushes" in p.values["package.description"]


def test_captions_see_no_aroll_face_under_a_broll_span():
    from rushes.stages.captions import faces_in_output

    pieces = frame_pieces([(0.0, 10.0)], FPS)
    an = {"rushes": {"main": {"faces": [{"t": t / 2, "box": [0.4, 0.2, 0.2, 0.4]} for t in range(20)]}}}
    all_ = faces_in_output(an, pieces)["samples"]
    some = faces_in_output(an, pieces, hidden=[(3.0, 6.0)])["samples"]  # the opaque part (stage trims the fades)
    assert len(all_) == 20 and all(not 3.0 <= s["t"] < 6.0 for s in some) and len(some) == 14


def test_captions_hide_the_face_only_in_the_opaque_part_of_a_span():
    from rushes.stages.captions import broll_hidden

    assert broll_hidden([{"out0": 3.0, "out1": 9.0, "fade": 0.4}]) == [(3.4, 8.6)]
    assert broll_hidden([{"out0": 3.0, "out1": 3.6, "fade": 0.4}]) == []  # all fade: the face always shows
    assert broll_hidden([{"out0": 3.0, "out1": 9.0}]) == [(3.0, 9.0)]
