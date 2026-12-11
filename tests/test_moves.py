"""The moves planner and its gates (rushes.picture.moves): push-ins, jump-cut punch-ins (PF1), Ken Burns, headroom."""

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from rushes.picture import moves as M
from rushes.render.camera import rect, sample

FPS = 30.0


def make_pieces(durs: list[float], gaps: list[float] | None = None) -> list[dict]:
    """Back-to-back output pieces cut from a take with a source gap before each (a jump cut), one sentence each."""
    out, t_src, t_out = [], 0.0, 0.0
    gaps = gaps or [1.0] * len(durs)
    for k, d in enumerate(durs):
        t_src += gaps[k]
        p = {"rush": "main", "src0": round(t_src, 6), "src1": round(t_src + d, 6), "out0": round(t_out, 6)}
        p["out1"] = round(t_out + d, 6)
        p["f0"], p["f1"], p["sids"] = round(t_out * FPS), round((t_out + d) * FPS), [k]
        out.append(p)
        t_src += d
        t_out += d
    return out


def face_track(pieces: list[dict], box=(0.42, 0.2, 0.16, 0.28)) -> list[dict]:
    end = pieces[-1]["src1"] + 1 if pieces else 1
    return [{"t": i / 2, "box": list(box), "frontal": True} for i in range(int(end * 2) + 1)]


def words_for(pieces: list[dict], first: dict[int, str] | None = None) -> list[dict]:
    ws, i = [], 0
    for k, p in enumerate(pieces):
        t = p["src0"] + 0.1
        texts = [(first or {}).get(k, "so"), "we", "can", "see"]
        for w in texts:
            ws.append({"i": i, "w": w, "t0": t, "t1": t + 0.2})
            i, t = i + 1, t + 0.3
    return ws


def sentences_for(pieces: list[dict], texts: dict[int, str] | None = None) -> list[dict]:
    """One sentence per piece (id = piece index), starting 0.1 s into it."""
    return [
        {"id": k, "t0": round(p["src0"] + 0.1, 6), "t1": round(p["src1"] - 0.1, 6), "text": (texts or {}).get(k, "so we can see")}
        for k, p in enumerate(pieces)
    ]


def salience_for(pieces, scores, reasons=None, cues=None) -> list[dict]:
    """rushes.salience/1 sentences: score per piece's sentence, reason ``key_point`` unless given."""
    return [
        {"id": k, "score": float(s), "reason": (reasons or {}).get(k, "key_point" if s >= 0.15 else "none"),
         "cues": (cues or {}).get(k, []), "source": "rules"}
        for k, s in enumerate(scores)
    ]  # fmt: skip


def cfg(style="subtle", headroom=2.0, **kw) -> dict:
    c = {"style": style, "max_per_min": 0, "max_upscale": 0, "over_headroom": "cap", "headroom": headroom}
    c.update(kw)
    return c


def plan_(pieces, words, faces, fps, c, **kw):
    """``M.plan`` on an edit where every piece's sentence is a point (so moves depend on the geometry under test),
    with no minimum gap unless the test sets one."""
    kw.setdefault("sentences", sentences_for(pieces))
    kw.setdefault("salience", salience_for(pieces, [0.9] * len(pieces)))
    return M.plan(pieces, words, faces, fps, {"min_gap_s": 0} | c, **kw)


def run(pieces, faces="track", words=None, chapters=None, **kw):
    fz = face_track(pieces) if faces == "track" else faces
    return plan_(pieces, words if words is not None else words_for(pieces), fz, FPS, cfg(**kw), chapters=chapters or [])


def scale_track(plan: M.Plan, pieces: list[dict]) -> list[float]:
    sc, _, _ = sample(M.segments(plan.moves), pieces[-1]["f1"])
    return sc


durs = st.lists(st.floats(0.6, 20.0, allow_nan=False), min_size=1, max_size=25)
styles = st.sampled_from(["subtle", "energetic"])


@given(d=durs, style=styles, head=st.floats(0.5, 3.0))
@example(d=[5.0], style="energetic", head=0.9140625)  # a capped scale once rounded to 6 decimals above the cap
@example(d=[5.0], style="energetic", head=0.9163054641723685)
@example(d=[1.0, 1.0], style="energetic", head=0.9375)  # a capped punch-in pair sits below the preset (>= 1 + MIN_STEP)
@settings(max_examples=60, deadline=None)
def test_properties_on_random_edits(d, style, head):
    pieces = make_pieces(d)
    plan = run(pieces, style=style, headroom=head)
    S = M.STYLES[style]
    cap = head * S.max_upscale
    sc, cx, cy = sample(M.segments(plan.moves), pieces[-1]["f1"])
    for k in range(len(sc)):  # never off-frame
        x, y, w, h = rect(sc[k], cx[k], cy[k])
        assert x >= -1e-9 and y >= -1e-9 and x + w <= 1 + 1e-9 and y + h <= 1 + 1e-9
    for m in plan.moves:
        lo, hi = {"push-in": (S.push[0], S.push[1]), "punch-in": (1.0 + M.MIN_STEP, S.punch[1]), "ken-burns": (1.0, S.kb)}[
            m["kind"]
        ]
        assert lo - 1e-9 <= m["scale1"] <= hi + 1e-9 and m["scale1"] <= max(1.0, cap) + 1e-9  # style bounds, cap
        assert m["scale1"] >= m["scale0"]  # eased scale is monotonic per move (pushes go in)
    # the per-minute cap on push-ins and Ken Burns: every 60 s window
    starts = sorted(m["out0"] for m in plan.moves if m["kind"] not in ("punch-in", "cut-cover"))
    for a in starts:
        assert sum(a <= b < a + 60 for b in starts) <= S.max_per_min
    # no two consecutive punch-ins at one scale
    tights = [m["scale0"] for m in sorted(plan.moves, key=lambda m: m["f0"]) if m["kind"] == "punch-in"]
    assert all(a != b for a, b in zip(tights, tights[1:]))
    # every jump cut that is not exempt changes framing, and the gates agree
    for c in plan.cuts:
        if c["exempt"] is None:
            assert abs(sc[c["f"]] - sc[c["f"] - 1]) >= M.MIN_STEP - 1e-9
    gates, _info = M.gates(plan.doc())
    assert all(gates.values()), gates


def test_jump_cuts_alternate_and_reset_at_chapters():
    pieces = make_pieces([3.0] * 6)
    plan = run(pieces, chapters=[{"t": pieces[3]["out0"], "title": "two"}])
    sc = scale_track(plan, pieces)
    first = [sc[p["f0"]] for p in pieces]
    assert first[0] == 1.0 and first[1] > 1.0 and first[2] == 1.0
    assert first[3] == 1.0  # chapter start resets to wide
    assert first[4] > 1.0
    ex = {c["f"]: c["exempt"] for c in plan.cuts}
    assert ex[pieces[3]["f0"]] == "chapter start"


def test_a_strong_moment_takes_the_larger_punch_and_two_in_a_row_differ():
    pieces = make_pieces([3.0] * 5)
    sal = salience_for(pieces, [0, 0.9, 0, 0.9, 0])
    plan = plan_(pieces, words_for(pieces), face_track(pieces), FPS, cfg(), chapters=[], salience=sal)
    punch = {m["piece"]: m for m in plan.moves if m["kind"] == "punch-in"}
    assert punch[1]["scale0"] == M.STYLES["subtle"].punch[1]
    assert punch[3]["scale0"] != punch[1]["scale0"]  # never the same scale twice in a row
    weak = plan_(pieces, words_for(pieces), face_track(pieces), FPS, cfg(), chapters=[],
                 salience=salience_for(pieces, [0, 0.6, 0, 0, 0]))  # fmt: skip
    assert weak.moves[0]["scale0"] == M.STYLES["subtle"].punch[0]


def test_a_visible_cut_after_a_retake_is_covered_even_with_nothing_salient_said():
    pieces = make_pieces([3.0] * 3)
    flags = {"9": ["retake"]}
    sents = [*sentences_for(pieces), {"id": 9, "t0": pieces[1]["src0"] - 0.8, "t1": pieces[1]["src0"] - 0.1}]
    plan = plan_(pieces, words_for(pieces), face_track(pieces), FPS, cfg(), chapters=[], flags=flags, sentences=sents,
                 cut_sids=[9], salience=salience_for(pieces, [0, 0, 0]))  # fmt: skip
    assert not [m for m in plan.moves if m["kind"] == "punch-in"]  # not a move: a cut cover (quiet, always placed)
    (c,) = [*plan.dissolves, *(m for m in plan.moves if m["kind"] == "cut-cover")]
    assert "retake" in c["reason"] and c["id"].startswith("cover:")


def test_push_in_on_long_wide_piece_toward_the_face():
    pieces = make_pieces([12.0])
    plan = run(pieces)
    (m,) = plan.moves
    assert m["kind"] == "push-in" and m["ease"] == "ease-in-out"
    S = M.STYLES["subtle"]
    assert S.push[0] <= m["scale1"] <= S.push[1] and m["scale0"] == 1.0
    assert m["f1"] == pieces[0]["f1"]  # ends at the cut (resets there)
    (cx1, cy1) = m["centre"][1]
    assert cy1 < 0.5  # toward the face in the upper part of the frame


def test_no_face_engine_places_nothing_and_says_why():
    pieces = make_pieces([12.0, 3.0])
    plan = run(pieces, faces=None)
    assert plan.moves == [] and any("face" in w for w in plan.warnings)


def test_screen_pieces_get_ken_burns_with_text_cap():
    pieces = make_pieces([10.0, 10.0])
    fz = [{"t": i / 2, "box": None} for i in range(60)]
    plan = plan_(pieces, words_for(pieces), fz, FPS, cfg(text_cap=1.02), chapters=[])
    kb = [m for m in plan.moves if m["kind"] == "ken-burns"]
    assert kb and all(m["scale1"] <= 1.02 + 1e-9 for m in kb)
    assert all(c["exempt"] is None and c["screen"] and c["coverage"] in {"screen-zoom", "crossfade"} for c in plan.cuts)
    assert M.gates(plan.doc())[0]["moves_jump_cuts"]


def test_4k_to_1080_reports_no_upscale():
    pieces = make_pieces([12.0, 3.0, 3.0])
    plan = run(pieces, headroom=2.0)
    gates, info = M.gates(plan.doc())
    assert plan.moves and info["moves"]["max_upscale"] <= 1.0 and gates["moves_softness"]


def test_1080_on_1080_caps_at_max_upscale_and_warn_keeps_it():
    pieces = make_pieces([3.0] * 4)
    capped = run(pieces, style="energetic", headroom=1.0, max_upscale=1.12)
    assert max(m["scale0"] for m in capped.moves) <= 1.12 + 1e-9
    kept = run(pieces, style="energetic", headroom=1.0, max_upscale=1.12, over_headroom="warn")
    assert max(m["scale0"] for m in kept.moves) == M.STYLES["energetic"].punch[1]


def test_softness_info_below_max_fails_above():
    pieces = make_pieces([3.0] * 4)
    plan = run(pieces, headroom=1.0)
    gates, info = M.gates(plan.doc())
    assert 1.0 < info["moves"]["max_upscale"] <= 1.10 and gates["moves_softness"]
    doc = run(pieces, style="energetic", headroom=1.0, max_upscale=1.05, over_headroom="warn").doc()
    gates, info = M.gates(doc)
    assert not gates["moves_softness"] and info["moves"]["max_upscale"] == pytest.approx(1.15)


def test_cap_too_small_for_punch_ins_still_dissolves_the_visible_jumps():
    """No room to punch in is no reason to leave a visible jump bare: a dissolve needs no scale headroom."""
    from .test_moves_covers import box, plan  # noqa: PLC0415

    pieces = make_pieces([3.0] * 4)
    p = plan(pieces, [box(), box(0.03), box(), box(0.03)], headroom=1.0, max_upscale=1.03)
    assert not [m for m in p.moves if m["kind"] == "punch-in"]
    assert not any(c["exempt"] == "no headroom" for c in p.cuts)
    assert {d["piece"] for d in p.dissolves} == {1, 2, 3} and all(c["exempt"] is None for c in p.cuts)
    assert all(M.gates(p.doc())[0].values())


def test_jitter_gate_catches_stepped_path():
    """A zoompan-style path: the crop width snaps to whole pixels, so the scale moves in steps (0, step, 0, ...)."""
    W, n = 1920, 240
    path = []
    for f in range(n):
        s = 1.0 + 0.05 * f / (n - 1)
        path.append([f, W / round(W / s / 8) / 8, 0.5, 0.5])  # 8 px steps, like an integer crop
    doc = {"moves": [{"id": "move:x", "kind": "push-in", "f0": 0, "f1": n, "path": path}], "cuts": [], "headroom": 2.0,
           "max_upscale": 1.1}  # fmt: skip
    gates, info = M.gates(doc)
    assert not gates["moves_smooth"] and "move:x" in info["moves"]["jitter"]
    smooth = [[f, 1.0 + 0.05 * f / (n - 1), 0.5, 0.5] for f in range(n)]
    doc["moves"][0]["path"] = smooth
    assert M.gates(doc)[0]["moves_smooth"]


def test_jump_cut_gate_fails_when_framing_repeats():
    pieces = make_pieces([3.0] * 3)
    doc = run(pieces).doc()
    doc["moves"] = []  # cover removed: every cut keeps the same framing
    assert not M.gates(doc)[0]["moves_jump_cuts"]


def test_ids_are_r2_decision_ids_and_stable():
    pieces = make_pieces([12.0, 3.0, 3.0])
    a, b = run(pieces), run(pieces)
    ids = [m["id"] for m in a.moves]
    assert ids == [m["id"] for m in b.moves] and len(set(ids)) == len(ids)
    for i in ids:
        kind, _, h = i.partition(":")
        assert kind == "move" and len(h) >= 10 and all(c in "0123456789abcdef" for c in h)


def test_considerations_name_candidates_and_the_decision():
    pieces = make_pieces([12.0, 3.0, 3.0])
    plan = run(pieces)
    ids = {m["id"] for m in plan.moves}
    decided = [c for c in plan.considered if c.get("decision_id")]
    assert {c["decision_id"] for c in decided} == ids
    for c in decided:
        assert c["candidates"] and c["criteria"] and c["chosen"] is not None and c["reason"]


def test_off_plans_nothing():
    pieces = make_pieces([12.0, 3.0])
    plan = run(pieces, style="off")
    assert plan.moves == [] and plan.cuts == []


def test_screen_without_ocr_evidence_gets_no_ken_burns_at_headroom_1():
    pieces = make_pieces([10.0, 10.0])
    fz = [{"t": i / 2, "box": None} for i in range(60)]
    plan = plan_(pieces, words_for(pieces), fz, FPS, cfg(headroom=1.0), chapters=[])
    assert not [m for m in plan.moves if m["kind"] == "ken-burns"]
    assert any(c["reason"].startswith("no ken-burns") for c in plan.considered)


def test_screen_without_ocr_evidence_moves_losslessly_with_headroom():
    pieces = make_pieces([10.0, 10.0])
    fz = [{"t": i / 2, "box": None} for i in range(60)]
    plan = plan_(pieces, words_for(pieces), fz, FPS, cfg(headroom=1.333), chapters=[])  # 1440p into 1080p
    kb = [m for m in plan.moves if m["kind"] == "ken-burns"]
    assert kb and all(m["upscale"] <= 1.0 + 1e-9 and m["scale1"] <= M.STYLES["subtle"].kb + 1e-9 for m in kb)


def test_exempt_jump_cuts_are_recorded_as_decisions():
    pieces = make_pieces([3.0] * 4)
    plan = run(pieces, chapters=[{"t": pieces[2]["out0"], "title": "two"}])
    ex = [c for c in plan.considered if "jump cut" in c["subject"] and c["chosen"] is None]
    assert len(ex) == sum(c["exempt"] is not None for c in plan.cuts) == 1
    assert "chapter start" in ex[0]["reason"] and ex[0]["decision_id"] is None


edge = st.floats(0.0, 1.0, allow_nan=False)


@st.composite
def edits(draw):
    d = draw(st.lists(st.floats(0.6, 16.0, allow_nan=False), min_size=1, max_size=18))
    has_face = draw(st.lists(st.booleans(), min_size=len(d), max_size=len(d)))
    w, h = draw(st.floats(0.05, 0.25)), draw(st.floats(0.08, 0.35))
    x, y = draw(edge) * (1 - w), draw(edge) * (1 - h)  # anywhere, edges included
    return d, has_face, [x, y, w, h]


def mixed_track(pieces, has_face, box):
    out = []
    for p, f in zip(pieces, has_face):
        t = p["src0"]
        while t < p["src1"]:
            out.append({"t": round(t, 4), "box": list(box) if f else None, "frontal": True})
            t += 0.5
    return out


@given(e=edits(), style=styles, head=st.floats(0.5, 2.5), per_min=st.integers(0, 10), max_up=st.sampled_from([0, 1.0, 1.05, 1.2]),
       text_cap=st.sampled_from([None, 1.0, 1.02, 1.1]))  # fmt: skip
@example(e=([1.0] * 4, [True] * 4, [0.0, 0.0, 0.25, 0.25]), style="energetic", head=1.1171875, per_min=0, max_up=1.0,
         text_cap=None)  # a headroom rounded up once let the cap pass the true headroom  # fmt: skip
@settings(max_examples=80, deadline=None)
def test_properties_mixed_face_and_screen_with_overrides(e, style, head, per_min, max_up, text_cap):
    from rushes.render.camera import transform_at, zoom_box

    d, has_face, box = e
    pieces = make_pieces(d)
    c = cfg(style=style, headroom=head, max_per_min=per_min, max_upscale=max_up, text_cap=text_cap)
    plan = plan_(pieces, words_for(pieces), mixed_track(pieces, has_face, box), FPS, c, chapters=[])
    S = M.STYLES[style]
    allowed = max_up or S.max_upscale
    cap_n = per_min or S.max_per_min
    segs = M.segments(plan.moves)
    for m in plan.moves:
        p = pieces[m["piece"]]
        assert p["f0"] <= m["f0"] < m["f1"] <= p["f1"]  # every move inside its piece
        assert m["scale1"] <= max(1.0, head * allowed) + 1e-9 and m["upscale"] <= max(1.0 / head, allowed) + 1e-9
        if m["kind"] == "ken-burns":
            assert not has_face[m["piece"]] and m["scale1"] <= S.kb + 1e-9
            assert m["scale1"] <= (text_cap if text_cap else max(1.0, head)) + 1e-9  # no OCR evidence: lossless only
        elif m["kind"] == "cut-cover" and m.get("cover") == "screen-zoom":
            assert not has_face[m["piece"]]
        else:
            assert has_face[m["piece"]]
            for f in range(m["f0"], m["f1"], 7):  # the face stays inside the crop, edges included
                zx, zy, zw, zh = zoom_box(box, *transform_at(segs, f))
                assert zx >= -1e-5 and zy >= -1e-5 and zx + zw <= 1 + 1e-5 and zy + zh <= 1 + 1e-5, (f, m)  # 6-decimal centres
    starts = sorted(m["out0"] for m in plan.moves if m["kind"] not in ("punch-in", "cut-cover"))
    for a in starts:
        assert sum(a <= b < a + 60 for b in starts) <= cap_n
    gates, _ = M.gates(plan.doc())
    assert all(gates.values()), gates


def test_a_vetoed_punch_in_leaves_its_cut_uncovered_with_the_reason():
    pieces = make_pieces([3.0] * 3)
    first = run(pieces)
    punch = next(m for m in first.moves if m["kind"] == "punch-in")
    plan = run(pieces, vetoes=[{"kind": "punch-in", "t": round(punch["src0"], 3), "hide": True}])
    assert punch["id"] not in {m["id"] for m in plan.moves}
    assert {c["f"]: c["exempt"] for c in plan.cuts}[punch["f0"]] == "vetoed in review"
    assert all(M.gates(plan.doc())[0].values())


def test_vetoing_one_of_three_punch_ins_keeps_the_others():
    """The reviewer's probe: 7 pieces, punch-ins on 1, 3, 5; vetoing the first leaves 3 and 5 exactly as they were."""
    pieces = make_pieces([3.0] * 7)
    first = run(pieces)
    punches = [m for m in first.moves if m["kind"] == "punch-in"]
    assert [m["piece"] for m in punches] == [1, 3, 5]
    v = punches[0]
    plan = run(pieces, vetoes=[{"kind": "punch-in", "t": round(v["src0"], 3), "hide": True}])
    assert {(m["id"], m["rev"]) for m in plan.moves} == {(m["id"], m["rev"]) for m in first.moves if m is not v}
    ex = {c["f"]: c["exempt"] for c in plan.cuts}
    assert ex[pieces[1]["f0"]] == "vetoed in review" and ex[pieces[2]["f0"]] == "after a vetoed punch-in"
    assert all(M.gates(plan.doc())[0].values())


@given(e=edits(), style=styles, head=st.floats(0.8, 2.5), per_min=st.integers(0, 4), pick=st.integers(0, 1000))
@settings(max_examples=60, deadline=None)
def test_rejecting_any_one_move_removes_exactly_that_id(e, style, head, per_min, pick):
    d, has_face, box = e
    pieces = make_pieces(d)
    track = mixed_track(pieces, has_face, box)
    c = cfg(style=style, headroom=head, max_per_min=per_min)
    first = plan_(pieces, words_for(pieces), track, FPS, c, chapters=[])
    if not first.moves:
        return
    v = first.moves[pick % len(first.moves)]
    veto = [{"kind": v["kind"], "t": round(v["src0"], 3), "hide": True}]
    plan = plan_(pieces, words_for(pieces), track, FPS, c | {"vetoes": veto}, chapters=[])
    assert {(m["id"], m["rev"]) for m in plan.moves} == {(m["id"], m["rev"]) for m in first.moves if m["id"] != v["id"]}
    assert all(M.gates(plan.doc())[0].values())
