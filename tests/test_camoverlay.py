"""camoverlay: the camera over the screen in a corner that keeps clear of the action (DESIGN 10.9, property 12)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rushes.picture import camoverlay as C

CFG = {"busy": 0.05, "calm_ratio": 0.5, "min_dwell": 4.0, "hide_busy": 0.25, "morph_s": 0.35, "shadow": True}


def _track(box, n=20, missing=()):  # noqa: ANN001
    return {"faces": [{"t": i / 5, "box": None if i in missing else list(box)} for i in range(n)], "face_engine": "face/fake"}


# ------------------------------------------------------------------------------------------------- framing
def test_framing_is_a_static_crop_round_the_median_face():
    box = [0.45, 0.2, 0.1, 0.2]  # x, y, w, h of 1920 x 1080
    tr = _track(box)
    tr["faces"][3]["box"] = [0.9, 0.9, 0.05, 0.05]  # one outlier never moves the median
    x, y, w, h = C.framing(tr, "rounded", 1920, 1080)
    assert abs(w / h - 16 / 9) < 0.01
    assert abs((x + w / 2) - 0.5 * 1920) <= 1  # centred on the face
    assert abs(h - 0.2 * 1080 / C.ROUNDED_FACE_SHARE) <= 2
    x, y, w, h = C.framing(tr, "circle", 1920, 1080)
    assert w == h and 0 <= x and x + w <= 1920 and 0 <= y and y + h <= 1080
    x, y, w, h = C.framing(tr, "cutout", 1920, 1080)
    assert y + h == 1080  # the body runs off the bottom of the crop
    assert y < 0.2 * 1080  # head room above the face


def test_framing_stays_inside_the_frame_and_without_a_face_takes_the_whole_picture():
    x, y, w, h = C.framing(_track([0.0, 0.0, 0.3, 0.6]), "rounded", 1280, 720)
    assert 0 <= x and 0 <= y and x + w <= 1280 and y + h <= 720 and abs(w / h - 16 / 9) < 0.01
    x, y, w, h = C.framing({"faces": [{"t": 0, "box": None}]}, "rounded", 1280, 720)
    assert (x, y, w, h) == (0, 0, 1280, 720)
    x, y, w, h = C.framing({"faces": []}, "circle", 1280, 720)
    assert w == h == 720 and x == 280


# ------------------------------------------------------------------------------------------------- groups
def test_sentence_groups_join_pieces_that_share_a_sentence():
    pieces = [
        {"out0": 0.0, "out1": 1.0, "sids": [0]},
        {"out0": 1.0, "out1": 2.0, "sids": [0, 1]},  # sentence 0 continues: same group
        {"out0": 2.0, "out1": 3.0, "sids": [2]},
        {"out0": 3.0, "out1": 3.5, "sids": []},  # no sentence (silence engine): a group of its own
        {"out0": 3.5, "out1": 4.0, "sids": []},
    ]
    g = C.sentence_groups(pieces)
    assert [x["pieces"] for x in g] == [[0, 1], [2], [3], [4]]
    assert [(x["t0"], x["t1"]) for x in g] == [(0.0, 2.0), (2.0, 3.0), (3.0, 3.5), (3.5, 4.0)]


# ------------------------------------------------------------------------------------------------- corner choice
def test_moves_to_the_calmer_corner_only_when_its_own_is_busy():
    groups = [{"t0": float(i * 5), "t1": float(i * 5 + 5)} for i in range(4)]
    calm = {"right": [0.01] * 4, "left": [0.01] * 4}
    assert C.choose_corners(groups, calm, CFG) == ["right"] * 4
    busy_right = {"right": [0.01, 0.2, 0.2, 0.01], "left": [0.01, 0.02, 0.02, 0.2]}
    assert C.choose_corners(groups, busy_right, CFG) == ["right", "left", "left", "right"]
    not_calmer = {"right": [0.01, 0.2, 0.2, 0.2], "left": [0.01, 0.15, 0.15, 0.15]}  # other side not < 0.5 x
    assert C.choose_corners(groups, not_calmer, CFG) == ["right"] * 4
    first_busy = {"right": [0.2, 0.01], "left": [0.01, 0.01]}  # the first group may start on the calmer side
    assert C.choose_corners(groups[:2], first_busy, CFG) == ["left", "left"]


def _groups(durs: list[float]) -> list[dict]:
    t, out = 0.0, []
    for d in durs:
        out.append({"t0": round(t, 6), "t1": round(t + d, 6)})
        t += d
    return out


score = st.floats(min_value=0.0, max_value=0.6, allow_nan=False)


@st.composite
def plans(draw):  # noqa: ANN001, ANN201
    n = draw(st.integers(1, 25))
    durs = draw(st.lists(st.floats(min_value=0.2, max_value=9.0), min_size=n, max_size=n))
    right = draw(st.lists(score, min_size=n, max_size=n))
    left = draw(st.lists(score, min_size=n, max_size=n))
    cfg = dict(CFG)
    cfg["min_dwell"] = draw(st.floats(min_value=0.0, max_value=12.0))
    cfg["busy"] = draw(st.floats(min_value=0.0, max_value=0.2))
    cfg["hide_busy"] = draw(st.floats(min_value=0.05, max_value=0.6))
    cfg["calm_ratio"] = draw(st.floats(min_value=0.1, max_value=1.0))
    return _groups(durs), {"right": right, "left": left}, cfg


@settings(max_examples=300, deadline=None)
@given(plans())
def test_no_move_within_min_dwell(plan):
    groups, scores, cfg = plan
    corners = C.choose_corners(groups, scores, cfg)
    assert corners == C.choose_corners(groups, scores, cfg)  # deterministic
    assert len(corners) == len(groups) and set(corners) <= {"right", "left", "hidden"}
    shown = [(g["t0"], c) for g, c in zip(groups, corners) if c != "hidden"]
    if not shown:
        return
    placed, side = shown[0]  # the first appearance picks its corner freely (no visible move)
    for t, c in shown[1:]:
        if c != side:
            assert t - placed >= cfg["min_dwell"] - 1e-9, (t, placed, corners)
            placed, side = t, c


@st.composite
def sentence_pieces(draw):  # noqa: ANN001, ANN201
    """Pieces back to back on the output; a sentence may span several pieces (kept around a cut retake)."""
    n = draw(st.integers(1, 30))
    pieces, t, sid = [], 0.0, 0
    for _ in range(n):
        d = draw(st.floats(min_value=0.2, max_value=6.0))
        cont = bool(pieces) and draw(st.booleans())  # continue the previous piece's last sentence
        sids = [pieces[-1]["sids"][-1]] if cont and pieces[-1]["sids"] else []
        for _ in range(draw(st.integers(0 if sids else 1, 2))):
            sid += 1
            sids.append(sid)
        pieces.append({"out0": round(t, 6), "out1": round(t + d, 6), "sids": sids})
        t += d
    return pieces


@settings(max_examples=300, deadline=None)
@given(sentence_pieces(), st.data())
def test_never_moves_mid_sentence(pieces, data):
    groups = C.sentence_groups(pieces)
    n = len(groups)
    scores = {s: data.draw(st.lists(score, min_size=n, max_size=n)) for s in ("right", "left")}
    cfg = dict(CFG, min_dwell=data.draw(st.floats(min_value=0.0, max_value=5.0)))
    corners = C.choose_corners(groups, scores, cfg)
    per_piece = {}
    for g, c in zip(groups, corners):
        for k in g["pieces"]:
            per_piece[k] = c
    assert sorted(per_piece) == list(range(len(pieces)))  # groups cover every piece once, in order
    # every sentence shows one corner state from its first word to its last
    by_sid: dict[int, set] = {}
    for k, p in enumerate(pieces):
        for s in p["sids"]:
            by_sid.setdefault(s, set()).add(per_piece[k])
    assert all(len(v) == 1 for v in by_sid.values()), by_sid
    # and the spans the render draws change only at group edges
    edges = {g["t0"] for g in groups}
    for a, b in zip(C.spans(groups, corners, ["rounded"] * n), C.spans(groups, corners, ["rounded"] * n)[1:]):
        assert a["t1"] in edges and b["t0"] in edges


@settings(max_examples=300, deadline=None)
@given(plans())
def test_hides_when_both_busy(plan):
    groups, scores, cfg = plan
    corners = C.choose_corners(groups, scores, cfg)
    for i, c in enumerate(corners):
        both = min(scores["right"][i], scores["left"][i]) > cfg["hide_busy"]
        assert (c == "hidden") == both
    assert not any(sp["corner"] == "hidden" for sp in C.spans(groups, corners, ["rounded"] * len(groups)))


def test_spans_merge_groups_on_one_corner_and_style_and_mark_their_animations():
    groups = _groups([2, 2, 2, 2, 2])
    corners = ["right", "right", "hidden", "left", "left"]
    styles = ["rounded", "rounded", "rounded", "rounded", "circle"]
    sp = C.spans(groups, corners, styles)
    assert [(s["t0"], s["t1"], s["corner"], s["style"], s["groups"]) for s in sp] == [
        (0.0, 4.0, "right", "rounded", [0, 1]),
        (6.0, 8.0, "left", "rounded", [3]),
        (8.0, 10.0, "left", "circle", [4]),
    ]
    assert all(s["enter"] and s["exit"] for s in sp)  # every change pops (no face piece to morph from in v0.2)


@pytest.mark.parametrize("t,expect", [(0.0, 0.0), (0.35, 1.0), (1.0, 1.0), (1.999, 0.0)])
def test_visibility_pops_in_and_out_over_morph_s(t, expect):
    v = C.visibility(t, 2.0, True, True, 0.35)
    assert v == pytest.approx(expect, abs=0.02)
    assert C.visibility(0.0, 2.0, False, False, 0.35) == 1.0
    assert C.visibility(0.1, 0.3, True, True, 0.35) <= 1.0  # short spans: the pops shrink to a third each


def test_corner_geometry():
    w, h = C.corner_size("rounded", (0, 0, 1600, 900), 0.22, 1920, 1080)
    assert (w, h) == (422, 238) and w % 2 == 0 and h % 2 == 0
    assert C.corner_size("circle", (0, 0, 500, 500), 0.15, 1920, 1080) == (288, 288)
    x, y = C.corner_xy("rounded", "right", 422, 238, 0.025, 1920, 1080)
    assert (x, y) == (1920 - 48 - 422, 1080 - 48 - 238)
    assert C.corner_xy("rounded", "left", 422, 238, 0.025, 1920, 1080) == (48, 1080 - 48 - 238)
    assert C.corner_xy("cutout", "left", 422, 400, 0.025, 1920, 1080)[1] == 1080 - 400  # runs off the bottom
    bx, by, bw, bh = C.overlay_box(1450, 794, 422, 238, 1920, 1080)
    assert bw % 2 == 0 and bh % 2 == 0 and bx >= 0 and by >= 0 and bx + bw <= 1920 and by + bh <= 1080
    assert bx < 1450 and by < 794 and bx + bw > 1450 + 422  # the shadow is part of the box


def test_corner_scores_find_the_busy_corner():
    rng = np.random.default_rng(1)
    frames = []
    for _ in range(5):  # noisy, changing texture in the bottom-right; flat elsewhere
        f = np.full((270, 480), 40, np.uint8)
        f[180:, 330:] = rng.integers(0, 255, (90, 150), dtype=np.uint8)
        frames.append(f)
    regions = {"right": (0.65, 0.6, 0.35, 0.4), "left": (0.0, 0.6, 0.35, 0.4)}
    s = C.region_scores(frames, regions)
    assert s["right"] > 0.25 and s["left"] < 0.01
