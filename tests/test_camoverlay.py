"""camoverlay: the camera over the screen in a corner that keeps clear of the action (DESIGN 10.9, property 12)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rushes.engines.face import pose
from rushes.media import count_frames, probe, video_stream
from rushes.picture import camoverlay as C

from .conftest import has_ffmpeg

ffmpeg_only = pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")

CFG = {
    "corner": "auto",
    "busy": 0.05,
    "calm_ratio": 0.5,
    "min_dwell": 4.0,
    "hide_busy": 0.25,
    "morph_s": 0.35,
    "shadow": True,
}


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
    assert abs(h - 0.2 * 1080 / 0.5) <= 2  # default face_share 0.50
    _, _, w2, h2 = C.framing(tr, "rounded", 1920, 1080, face_share=0.4)
    assert abs(h2 - 0.2 * 1080 / 0.4) <= 2 and h2 > h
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
@pytest.mark.parametrize(("yaw", "side"), [(-0.4, "left"), (0.4, "right")])
def test_speaker_yaw_sets_the_auto_corner(yaw, side):
    track = _track([0.4, 0.2, 0.2, 0.4])
    for face in track["faces"]:
        face["yaw"] = yaw
    groups = [{"t0": 0.0, "t1": 3.0}]
    calm = {"right": [0.01], "left": [0.01]}
    decisions = C.corner_decisions(groups, calm, CFG, track, [[(0.0, 3.0)]])
    assert decisions[0]["corner"] == side
    assert f"yaw {yaw:+.2f}" in decisions[0]["reason"]


def test_landmark_yaw_sign_maps_image_left_nose_to_left_corner():
    yaw, _pitch, _eyes = pose((0.3, 0.3), (0.7, 0.3), (0.4, 0.5), (0.5, 0.7))
    track = _track([0.4, 0.2, 0.2, 0.4], n=1)
    track["faces"][0]["yaw"] = yaw
    decisions = C.corner_decisions([{"t0": 0.0, "t1": 2.0}], {"right": [0.0], "left": [0.0]}, CFG, track, [[(0.0, 2.0)]])
    assert yaw < 0 and decisions[0]["corner"] == "left"


def test_auto_corner_follows_group_yaw_over_time_and_uses_source_spans():
    track = _track([0.4, 0.2, 0.2, 0.4], n=60)
    for face in track["faces"]:
        face["yaw"] = 0.4 if face["t"] < 3.0 else (-0.4 if 6.0 <= face["t"] < 9.0 else 0.0)
    groups = _groups([3.0, 3.0])
    calm = {"right": [0.01, 0.01], "left": [0.01, 0.01]}
    decisions = C.corner_decisions(groups, calm, {**CFG, "min_dwell": 2.0}, track, [[(6, 9)], [(0, 3)]])
    assert [d["corner"] for d in decisions] == ["left", "right"]


def test_confident_gaze_beats_busyness_and_gaze_move_obeys_min_dwell():
    track = _track([0.4, 0.2, 0.2, 0.4], n=40)
    for face in track["faces"]:
        face["yaw"] = -0.4 if face["t"] < 1.0 else 0.4
    groups = _groups([1.0, 3.0, 2.0])
    scores = {"left": [0.2, 0.2, 0.2], "right": [0.01, 0.01, 0.01]}
    spans = [[(0, 1)], [(1, 4)], [(4, 6)]]
    decisions = C.corner_decisions(groups, scores, {**CFG, "min_dwell": 4.0}, track, spans)
    assert [d["corner"] for d in decisions] == ["left", "left", "right"]


def test_yaw_deadband_does_not_jitter_and_no_face_preserves_side():
    track = _track([0.4, 0.2, 0.2, 0.4], n=20)
    yaws = [-0.4] * 5 + [0.07] * 5 + [None] * 5 + [0.4] * 5
    for face, yaw in zip(track["faces"], yaws):
        face["yaw"] = yaw
        if yaw is None:
            face["box"] = None
    groups = _groups([1.0, 1.0, 1.0, 1.0])
    # Busyness would move left -> right in the hysteresis and missing-pose groups if it were allowed to override gaze.
    scores = {"left": [0.0, 0.2, 0.2, 0.0], "right": [0.0, 0.0, 0.0, 0.0]}
    spans = [[(i, i + 1)] for i in range(4)]
    decisions = C.corner_decisions(groups, scores, {**CFG, "min_dwell": 0.0}, track, spans)
    assert [d["corner"] for d in decisions] == ["left", "left", "left", "right"]


def test_frontal_yaw_uses_busyness_as_tiebreak():
    track = _track([0.4, 0.2, 0.2, 0.4], n=5)
    for face in track["faces"]:
        face["yaw"] = 0.0
    decisions = C.corner_decisions([{"t0": 0.0, "t1": 1.0}], {"right": [0.2], "left": [0.01]}, CFG, track, [[(0.0, 1.0)]])
    assert decisions[0]["corner"] == "left"


@pytest.mark.parametrize(
    ("configured", "corner"),
    [("left", "bottom-left"), ("right", "bottom-right"), ("top-left", "top-left"), ("top-right", "top-right")],
)
def test_explicit_corner_is_never_moved_or_hidden_by_busyness(configured, corner):
    groups = [{"t0": float(i * 5), "t1": float(i * 5 + 5)} for i in range(3)]
    scores = {"right": [1.0, 0.0, 1.0], "left": [0.0, 1.0, 1.0]}
    decisions = C.corner_decisions(groups, scores, {**CFG, "corner": configured}, {})
    assert [d["corner"] for d in decisions] == [corner] * 3
    assert all(d["reason"] == f"camoverlay.corner = {configured!r} pins {corner}" for d in decisions)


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


def test_consistent_geometry_holds_short_salience_and_records_only_a_long_eased_move():
    groups = _groups([30.0, 10.0, 10.0, 5.0])
    scores = {"right": [0.01, 0.2, 0.2, 0.2], "left": [0.2, 0.01, 0.01, 0.01]}
    decisions = C.corner_decisions(groups, scores, {**CFG, "consistent": True})
    assert [d["corner"] for d in decisions] == ["right", "right", "right", "left"]
    assert not any("transition" in d for d in decisions[:3])
    assert decisions[3]["transition"] == {
        "from": "bottom-right",
        "to": "bottom-left",
        "at": 50.0,
        "duration_s": 0.35,
        "ease": "cubic-in-out",
    }


def test_consistent_geometry_does_not_count_a_gap_toward_sustained_salience():
    groups = [{"t0": 0.0, "t1": 30.0}, {"t0": 45.0, "t1": 55.0}, {"t0": 55.0, "t1": 65.0}]
    scores = {"right": [0.01, 0.2, 0.2], "left": [0.2, 0.01, 0.01]}
    decisions = C.corner_decisions(groups, scores, {**CFG, "consistent": True})
    assert [d["corner"] for d in decisions] == ["right", "right", "right"]
    assert not any("transition" in d for d in decisions)


def test_geometry_and_static_alpha_qa_gates_reject_unplanned_changes_and_flicker():
    from rushes.stages.camoverlay import camoverlay_gates

    overlay = {
        "id": "cam-0",
        "out0": 0.0,
        "box_px": [0, 0, 140, 100],
        "overlay_px": [20, 10, 100, 80],
    }
    doc = {
        "reason": None,
        "fps": 30.0,
        "overlays": [overlay, {**overlay, "id": "cam-1", "out0": 25.0, "box_px": [300, 0, 140, 100]}],
        "geometry_changes": [],
        "alpha_stability": {"max_flicker": 0.01, "min_foreground_coverage": 0.0, "max_foreground_dropout": 1.0},
    }
    gates, info = camoverlay_gates(doc)
    assert gates == {"overlay_geometry_stable": False, "overlay_alpha_stable": False}
    assert info["overlay_geometry"]["unplanned"]
    doc["geometry_changes"] = [{"at": 25.0, "duration_s": 0.35, "ease": "cubic-in-out"}]
    doc["alpha_stability"]["max_flicker"] = 0.0
    assert camoverlay_gates(doc)[0]["overlay_alpha_stable"] is False
    doc["alpha_stability"]["min_foreground_coverage"] = 1.0
    doc["alpha_stability"]["max_foreground_dropout"] = 0.0
    assert all(camoverlay_gates(doc)[0].values())
    doc["consistent"] = False
    assert camoverlay_gates(doc)[0] == {"overlay_alpha_stable": True}


def test_corner_geometry():
    w, h = C.corner_size("rounded", (0, 0, 1600, 900), 0.22, 1920, 1080)
    assert (w, h) == (422, 238) and w % 2 == 0 and h % 2 == 0
    assert C.corner_size("circle", (0, 0, 500, 500), 0.22, 1920, 1080) == (296, 296)  # 0.7 x size: about the
    # rounded overlay's area (pi/4 x 296^2 = 68.8k px against 422 x 238 = 100k px), no longer ~1.8x it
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


# ------------------------------------------------------------------------------------------------- styles
GOLDEN = Path(__file__).parent / "golden" / "camoverlay_rounded.png"


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Mean SSIM of two RGB images on luma (Gaussian window, sigma 1.5; Wang et al. 2004)."""
    from scipy.ndimage import gaussian_filter

    def luma(x: np.ndarray) -> np.ndarray:
        return x[..., :3].astype(np.float64) @ np.array([0.299, 0.587, 0.114])

    x, y = luma(a), luma(b)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mx, my = gaussian_filter(x, 1.5), gaussian_filter(y, 1.5)
    vx = gaussian_filter(x * x, 1.5) - mx * mx
    vy = gaussian_filter(y * y, 1.5) - my * my
    cxy = gaussian_filter(x * y, 1.5) - mx * my
    s = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    return float(s.mean())


def synthetic_camera(w: int, h: int) -> np.ndarray:
    """A camera-like picture with no person in it: a warm gradient wall, a dark disc and a bright stripe."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([120 + 80 * xx / w, 90 + 60 * yy / h, 70 + 40 * (1 - xx / w)], -1)
    disc = (xx - 0.5 * w) ** 2 + (yy - 0.45 * h) ** 2 < (0.22 * h) ** 2
    img[disc] = (60, 50, 45)
    img[int(0.8 * h) : int(0.86 * h), :] = (230, 225, 210)
    return np.clip(img, 0, 255).astype(np.uint8)


def synthetic_screen(w: int, h: int) -> np.ndarray:
    """A screen-like frame: dark editor background with rows of light text bars."""
    img = np.full((h, w, 3), (30, 32, 38), np.uint8)
    for r in range(int(0.08 * h), h - 10, 22):
        img[r : r + 8, 40 : 40 + (r * 37) % (w - 80)] = (180, 190, 200)
    return img


def over(base: np.ndarray, rgba: np.ndarray, x: int, y: int) -> np.ndarray:
    out = base.astype(np.float32).copy()
    h, w = rgba.shape[:2]
    a = rgba[..., 3:4].astype(np.float32) / 255
    out[y : y + h, x : x + w] = out[y : y + h, x : x + w] * (1 - a) + rgba[..., :3].astype(np.float32) * a
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def golden_scene() -> np.ndarray:
    W, H = 640, 360
    crop = (0, 0, 320, 180)
    w, h = C.corner_size("rounded", crop, 0.22, W, H)
    x, y = C.corner_xy("rounded", "right", w, h, 0.025, W, H)
    bx, by, bw, bh = C.overlay_box(x, y, w, h, W, H)
    rgba = C.render_frame(synthetic_camera(w, h), "rounded", (bw, bh), (x - bx, y - by), W)
    return over(synthetic_screen(W, H), rgba, bx, by)


def test_rounded_style_golden_still():
    from PIL import Image

    got = golden_scene()
    if os.environ.get("RUSHES_UPDATE_GOLDEN") == "1":
        GOLDEN.parent.mkdir(exist_ok=True)
        Image.fromarray(got).save(GOLDEN)
    want = np.asarray(Image.open(GOLDEN).convert("RGB"))
    assert want.shape == got.shape
    assert ssim(got, want) >= 0.99
    assert ssim(got[180:, 320:], want[180:, 320:]) >= 0.99  # the quarter holding the overlay, so it is not diluted


def test_shapes_ring_and_shadow():
    a = C.shape_alpha("rounded", 200, 112)
    assert a[56, 100] == 1.0 and a[0, 0] == 0.0 and 0 < a[0, 100] <= 1.0  # corners cut, edges anti-aliased
    c = C.shape_alpha("circle", 100, 100)
    assert c[50, 50] == 1.0 and c[2, 2] == 0.0 and c[0, 50] < 1.0
    ring = C.ring_alpha("rounded", 422, 238, 1920)
    row = ring[119]
    assert 0 < row.max() <= C.RING_ALPHA + 1e-6
    assert np.count_nonzero(row[:211] > 0.01) <= 3  # the border is at most 2 px wide at 1080p (+1 px anti-aliasing)
    assert C.ring_alpha("cutout", 100, 100, 1920) is None
    cam = np.full((112, 200, 3), 200, np.uint8)
    fr = C.render_frame(cam, "rounded", (260, 172), (30, 30), 1920)
    assert fr.shape == (172, 260, 4)
    assert fr[86, 130, 3] == 255 and tuple(fr[86, 130, :3]) == (200, 200, 200)  # the picture itself is untouched
    assert 0 < fr[145, 130, 3] < 255  # soft shadow below
    assert fr[2, 2, 3] <= 2  # the shadow has faded out by the canvas edge
    flat = C.render_frame(cam, "rounded", (260, 172), (30, 30), 1920, shadow=False)
    assert flat[145, 130, 3] == 0
    assert C.render_frame(cam, "rounded", (260, 172), (30, 30), 1920, vis=0.0)[..., 3].max() == 0
    half = C.render_frame(cam, "rounded", (260, 172), (30, 30), 1920, vis=0.5)
    assert 0 < half[86, 130, 3] < 255


def test_deliberate_corner_transition_changes_only_position_not_card_size():
    cam = np.full((40, 60, 3), 120, np.uint8)
    styler = C.Styler("rounded", (60, 40), (180, 80), (110, 20), 640, shadow=False)
    frames = [styler.frame(cam, at=(x, 20.0)) for x in (10.0, 60.0, 110.0)]
    boxes = []
    for frame in frames:
        yy, xx = np.where(frame[..., 3] > 127)
        boxes.append((xx.min(), yy.min(), xx.max() - xx.min(), yy.max() - yy.min()))
    assert [b[:2] for b in boxes] == [(10, 20), (60, 20), (110, 20)]
    assert len({b[2:] for b in boxes}) == 1


def test_cutout_frame_follows_the_matte():
    cam = np.full((100, 80, 3), 150, np.uint8)
    matte = np.zeros((100, 80), np.float32)
    matte[30:, 20:60] = 1.0
    fr = C.render_frame(cam, "cutout", (80, 130), (0, 30), 1920, matte=matte, shadow=False)
    assert fr[30 + 60, 40, 3] == 255 and fr[30 + 60, 5, 3] == 0
    assert fr[30 + 10, 40, 3] == 0  # no matte, no picture: the room is gone
    with pytest.raises(ValueError):
        C.render_frame(cam, "cutout", (80, 130), (0, 30), 1920)


def _ff(*args) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True, capture_output=True)


def _alpha_of(path: Path, w: int, h: int, frame: int) -> np.ndarray:
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            f"select=eq(n\\,{frame})",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-",
        ],
        check=True,
        capture_output=True,
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(h, w, 4)[..., 3]


@ffmpeg_only
def test_render_run_writes_exact_alpha_frames(tmp_path):
    cam = tmp_path / "cam.mp4"
    _ff("-f", "lavfi", "-i", "testsrc2=s=320x180:r=30", "-t", 2, "-pix_fmt", "yuv420p", cam)
    run = {
        "style": "rounded",
        "size": [640, 360],
        "fps": 30.0,
        "box": [400, 230, 220, 120],
        "overlay": [20, 20, 140, 80],
        "crop": [40, 0, 240, 136],
        "sources": [{"path": str(cam), "f0": 5, "frames": 20}, {"path": str(cam), "f0": 40, "frames": 13}],
        "enter": True,
        "exit": True,
    }
    dst = tmp_path / "cam-0000.mov"
    C.render_run(run, CFG, dst)
    assert count_frames(dst) == 33
    vs = video_stream(probe(dst))
    assert vs["codec_name"] == "prores" and "a" in vs["pix_fmt"].removeprefix("yuv")  # an alpha plane
    a = _alpha_of(dst, 220, 120, 16)
    assert a[60, 90] > 250 and a[2, 2] < 3  # mid-span: opaque picture, clear outside the shadow
    assert _alpha_of(dst, 220, 120, 0).max() < 3  # pops in from nothing


@ffmpeg_only
def test_render_run_gives_a_one_frame_duration_two_eased_transition_frames(tmp_path, monkeypatch):
    cam = tmp_path / "cam.mp4"
    _ff("-f", "lavfi", "-i", "color=c=white:s=40x24:r=30", "-frames:v", 4, "-pix_fmt", "yuv420p", cam)
    run = {
        "style": "rounded",
        "size": [160, 90],
        "fps": 30.0,
        "box": [0, 0, 320, 180],
        "overlay": [0, 20, 160, 90],
        "crop": [0, 0, 40, 24],
        "sources": [{"path": str(cam), "f0": 0, "frames": 4}],
        "enter": False,
        "exit": False,
        "move": {"from": [0, 20], "to": [100, 20], "frames": 1, "ease": "cubic-in-out"},
    }
    positions = []
    original = C.Styler.frame

    def capture(self, cam, vis=1.0, matte=None, scale=1.0, at=None):  # noqa: ANN001,ANN202
        positions.append(at)
        return original(self, cam, vis, matte, scale, at)

    monkeypatch.setattr(C.Styler, "frame", capture)
    C.render_run(run, {**CFG, "morph_s": 0.0, "shadow": False}, tmp_path / "move.mov")
    assert [round(p[0]) for p in positions[:3]] == [0, 50, 100]


# ------------------------------------------------------------------------------------------------- the stage
SFPS = 30.0
FACE = [0.4, 0.25, 0.2, 0.35]


def _busy_right_screen(path: Path, start: float = 0.0) -> Path:
    """A calm grey screen whose bottom-right corner flickers with noise from ``start`` s (lossless, 6 s at 30 fps)."""
    rng = np.random.default_rng(3)
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-s",
            "320x180",
            "-r",
            "30",
            "-i",
            "-",
            "-c:v",
            "ffv1",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )
    for i in range(180):
        f = np.full((180, 320), 90, np.uint8)
        if i / 30 >= start:
            f[110:, 220:] = rng.integers(0, 255, (70, 100), dtype=np.uint8)
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
    return path


def _stage_ctx(
    ctx_factory, tmp_path, *, cam=True, present=lambda t: True, style="rounded", spans=None, sids=None, busy=None, **values
):  # noqa: ANN001
    from rushes.artifacts import write_artifact
    from rushes.stages.cut import timeline

    if busy is not None:
        main = _busy_right_screen(tmp_path / "screen.mkv", busy)
    else:
        main = tmp_path / "screen.mp4"
        _ff("-f", "lavfi", "-i", "color=c=gray:s=320x180:r=30", "-t", 6, "-pix_fmt", "yuv420p", main)
    camf = tmp_path / "cam.mp4"
    _ff("-f", "lavfi", "-i", "smptebars=s=320x180:r=30", "-t", 6, "-pix_fmt", "yuv420p", camf)
    vals = {"camoverlay.enabled": True, "camoverlay.style": style, "camoverlay.size": 0.22, "camoverlay.margin": 0.025}
    vals |= {"camoverlay.busy": 0.05, "camoverlay.calm_ratio": 0.5, "camoverlay.min_dwell": 4.0}
    vals |= {"camoverlay.hide_busy": 0.25, "camoverlay.morph_s": 0.35, "camoverlay.shadow": True}
    vals |= {"camoverlay.face_share": 0.5}
    vals |= {"render.width": 640, "render.height": 360, "picture.fit": "pad", "stages.skip": []}
    ctx = ctx_factory(**{**vals, **values})
    ctx.stage = "camoverlay"
    ing = {"main": str(main), "cam": str(camf) if cam else None, "audio_file": None, "duration": 6.0, "width": 320}
    ing |= {"height": 180, "fps": SFPS, "codec": "h264", "rotation": 0, "audio_streams": 0, "offsets": {}, "warnings": []}
    write_artifact(ctx.w("ingest.json"), "ingest", ing)
    spans = spans or [(0.0, 2.0), (2.5, 4.0), (4.0, 5.5)]
    sids = sids or [[0], [1], [1, 2]]
    pieces = [{"src0": a, "src1": b, "sids": s} for (a, b), s in zip(spans, sids)]
    runtime = timeline(pieces, SFPS)
    edl = {"engine": "words", "fps": SFPS, "out_fps": SFPS, "source": str(main), "pieces": pieces, "runtime": runtime}
    edl |= {"source_duration": 6.0, "cut_sentences": [], "kept_sentences": [0, 1, 2], "chapters": []}
    edl |= {"reject": [], "warnings": []}
    write_artifact(ctx.w("edl.json"), "edl", edl)
    faces = [{"t": i / 5, "box": FACE if present(i / 5) else None} for i in range(30)]
    for f in faces:
        f |= {
            "score": 0.9 if f["box"] else None,
            "yaw": 0.0 if f["box"] else None,
            "pitch": 0.0 if f["box"] else None,
            "frontal": bool(f["box"]),
            "n": int(bool(f["box"])),
        }
    rec = {"rush": "x", "offset": 0.0, "samples": 30, "size": [320, 180], "face_engine": "face/fake", "face_reason": None}
    rec |= {"faces": faces, "scenes": [], "activity": [{"t": float(s), "value": 0.01} for s in range(6)]}
    rec["face_stats"] = {"samples": 30, "found": 1.0, "present": 1.0, "median_box": FACE, "jitter": 0.0}
    rec["frontal"] = {"share": 1.0, "of_faces": 1.0, "yaw_max": 0.35, "pitch_max": 0.5}
    write_artifact(ctx.w("analysis.json"), "analysis", {"fps": 5.0, "width": 320, "rushes": {("cam" if cam else "main"): rec}})
    return ctx, edl


def _run(ctx) -> dict:  # noqa: ANN001
    from rushes.artifacts import read_artifact
    from rushes.stages.camoverlay import camoverlay

    camoverlay(ctx)
    return read_artifact(ctx.w("camoverlay.json"), "camoverlay")


def test_stage_is_registered_in_the_picture_layer():
    from rushes.pipeline import LAYERS, STAGE_NAMES, load_stages

    assert LAYERS["camoverlay"] == "picture"
    assert STAGE_NAMES.index("skin") < STAGE_NAMES.index("camoverlay") < STAGE_NAMES.index("captions")
    st = load_stages()["camoverlay"]
    assert "camoverlay" in st.reads and st.outputs == ["work/camoverlay.json"]


@ffmpeg_only
def test_matte_plan_contains_only_visible_overlay_spans(ctx_factory, tmp_path):
    from rushes.artifacts import write_artifact
    from rushes.stages.camoverlay import planned_matte_ranges
    from rushes.timeline import load_pieces

    ctx, _ = _stage_ctx(
        ctx_factory,
        tmp_path,
        style="cutout",
        **{
            "camoverlay.corner": "left",
            "camoverlay.morph_s": 0.0,
            "layout.transition_s": 0.0,
        },
    )
    appearance = {
        "id": "layout:face",
        "key": [],
        "f0": 60,
        "f1": 105,
        "out0": 2.0,
        "out1": 3.5,
        "src": 2.5,
        "reason": "test face beat",
    }
    write_artifact(
        ctx.w("layout.json"),
        "layout",
        {
            "timeline": [
                {"layout": "screen", "f0": 0, "f1": 60, "out0": 0.0, "out1": 2.0},
                {"layout": "face", "f0": 60, "f1": 105, "out0": 2.0, "out1": 3.5},
                {"layout": "screen", "f0": 105, "f1": 150, "out0": 3.5, "out1": 5.0},
            ],
            "appearances": [appearance],
        },
    )
    planned = planned_matte_ranges(ctx, "cam", load_pieces(ctx, "cam"), SFPS)
    assert [(r["piece"], r["f0"], r["f1"]) for r in planned] == [(0, 0, 60), (2, 105, 150)]


@ffmpeg_only
def test_overlay_registered_for_caption_avoidance(ctx_factory, tmp_path):
    from rushes import overlays as O

    ctx, edl = _stage_ctx(ctx_factory, tmp_path)
    doc = _run(ctx)
    assert doc["role"] == "cam" and doc["style"] == "rounded"
    assert [g["pieces"] for g in doc["groups"]] == [[0], [1, 2]]  # pieces 1 and 2 share sentence 1
    ovs = O.load(ctx)
    assert ovs and all(o["owner"] == "camoverlay" and o["kind"] == "camera" for o in ovs)
    o = ovs[0]
    assert o["out0"] == 0.0 and abs(o["out1"] - edl["runtime"]) < 1e-6  # calm synthetic screen: one span, one corner
    b = o["box"]
    assert b["y"] > 0.5 and b["y"] + b["h"] <= 1.0 + 1e-9 and (b["x"] > 0.5 or b["x"] + b["w"] < 0.5)
    assert O.boxes_between(ctx, 1.0, 2.0) == [(b["x"], b["y"], b["w"], b["h"])]  # what captions ask
    assert o["style"] == "rounded"  # qa's overlay_safe reads it (a cut-out may stand on the bottom edge)
    c = o["content"]  # the visible card, inside the box, clear of the frame edge by the profile margin
    assert b["x"] <= c["x"] and b["y"] <= c["y"] and c["x"] + c["w"] <= b["x"] + b["w"] + 1e-9
    assert c["y"] + c["h"] <= b["y"] + b["h"] + 1e-9
    m = float(ctx.p("camoverlay.margin"))
    assert min(c["x"], c["y"], 1 - c["x"] - c["w"], 1 - c["y"] - c["h"]) >= m - 1 / 640
    clip = Path(o["clip"])
    assert clip.exists() and count_frames(clip) == round(edl["runtime"] * SFPS)
    vs = video_stream(probe(clip))
    assert (int(vs["width"]), int(vs["height"])) == (round(b["w"] * 640), round(b["h"] * 360))
    assert all(not p.get("skipped") for p in doc["pieces"].values())


@ffmpeg_only
def test_overlay_source_uses_audio_offset_plus_picture_delay(ctx_factory, tmp_path, monkeypatch):
    from rushes.artifacts import read_artifact, write_artifact

    ctx, _ = _stage_ctx(ctx_factory, tmp_path)
    ing = read_artifact(ctx.w("ingest.json"), "ingest")
    ing["offsets"] = {"cam": 0.1}
    ing["video_delays"] = {"cam": {"video_delay_ms": 200, "source": "override"}}
    write_artifact(ctx.w("ingest.json"), "ingest", ing)
    runs = []

    def capture(run, _cfg, dst):  # noqa: ANN001
        runs.append(run)
        dst.touch()

    monkeypatch.setattr("rushes.picture.camoverlay.render_run", capture)
    _run(ctx)
    assert runs[0]["sources"][0]["f0"] == round((0.0 + 0.1 + 0.2) * SFPS) == 9
    assert runs[0]["sources"][0]["tail_clone"] == 2 + 6


@ffmpeg_only
def test_overlay_sources_are_the_skinned_camera_pieces(ctx_factory, tmp_path, monkeypatch):
    from rushes.artifacts import read_artifact, write_artifact
    from rushes.range_cache import piece_range
    from rushes.timeline import from_dicts

    ctx, edl = _stage_ctx(ctx_factory, tmp_path, **{"skin.enabled": True})
    ing = read_artifact(ctx.w("ingest.json"), "ingest")
    skin_dir = ctx.w("skin") / "cam"
    skin_dir.mkdir(parents=True)
    pieces = {}
    for k, p in enumerate(from_dicts(edl["pieces"], SFPS)):
        s0, s1 = piece_range(p, SFPS, SFPS)
        dst = skin_dir / f"{k:04d}.mkv"
        _ff("-i", ing["cam"], "-vf", f"trim=start_frame={s0}:end_frame={s1},setpts=PTS-STARTPTS", "-c:v", "ffv1", dst)
        pieces[f"{k:04d}"] = {"frames": p.frames, "src": [s0, s1], "face_frames": p.frames}
    write_artifact(
        ctx.w("skin.json"),
        "skin",
        {"rush": Path(ing["cam"]).name, "role": "cam", "reason": None, "pieces": pieces},
    )
    seen = []
    original = C.render_run

    def capture(run, cfg, dst):  # noqa: ANN001,ANN202
        seen.extend(str(s["path"]) for s in run["sources"])
        return original(run, cfg, dst)

    monkeypatch.setattr(C, "render_run", capture)
    _run(ctx)
    assert seen and all(str(skin_dir) in path for path in seen)


@ffmpeg_only
def test_busy_screen_corner_sends_the_overlay_to_the_calm_one(ctx_factory, tmp_path):
    from rushes import overlays as O

    ctx, _ = _stage_ctx(ctx_factory, tmp_path, busy=0.0)
    doc = _run(ctx)
    g = doc["groups"][0]
    assert g["scores"]["right"] > 0.25 > 0.05 > g["scores"]["left"]
    assert {x["corner"] for x in doc["groups"]} == {"left"}  # first group starts on the calm side, then stays
    assert all(o["box"]["x"] + o["box"]["w"] < 0.5 for o in O.load(ctx))


@ffmpeg_only
def test_hidden_groups_register_no_box(ctx_factory, tmp_path):
    from rushes import overlays as O

    ctx, _ = _stage_ctx(
        ctx_factory,
        tmp_path,
        **{"camoverlay.consistent": False, "camoverlay.hide_busy": -1.0, "camoverlay.busy": 10.0},
    )
    doc = _run(ctx)
    assert {g["corner"] for g in doc["groups"]} == {"hidden"} and O.load(ctx) == []


@ffmpeg_only
def test_cutout_style_uses_matte(ctx_factory, tmp_path):
    from rushes.artifacts import write_artifact
    from rushes.engines.matte import write_alpha

    ctx, edl = _stage_ctx(ctx_factory, tmp_path, style="cutout", **{"camoverlay.consistent": False})
    md = ctx.w("matte")
    md.mkdir(parents=True)
    pieces = {}
    for k, p in enumerate(edl["pieces"][:2]):  # piece 0002 has no matte
        n = round(p["out1"] * SFPS) - round(p["out0"] * SFPS)
        a = np.zeros((180, 320), np.float32)
        a[:, 160:] = 1.0  # the subject is the right half of the camera picture
        write_alpha(md / f"{k:04d}.mkv", [a] * n, (320, 180), SFPS)
        pieces[f"{k:04d}"] = {"engine": "matte/fake", "backend": "cpu", "fps": SFPS, "frames": n, "src": [0, n]}
        pieces[f"{k:04d}"] |= {"stability": 0.0, "area": 0.5}
    doc = {"rush": "cam.mp4", "role": "cam", "engine": "matte/fake", "reason": None, "face_track": True, "pieces": pieces}
    write_artifact(ctx.w("matte.json"), "matte", doc)
    out = _run(ctx)
    assert out["pieces"]["0000"]["style"] == "cutout" and out["pieces"]["0001"]["style"] == "rounded"
    assert "matte" in out["pieces"]["0001"]["fallback"]  # its group holds a piece without a matte
    assert out["pieces"]["0002"]["style"] == "rounded" and "no matte" in out["pieces"]["0002"]["fallback"]
    cut = next(o for o in out["overlays"] if o["style"] == "cutout")
    clip = Path(cut["clip"])
    w, h = cut["box_px"][2], cut["box_px"][3]
    ox, oy, ow, oh = cut["overlay_px"]
    a = _alpha_of(clip, w, h, 20)
    row = oy + oh // 2
    assert a[row, ox + int(0.8 * ow)] > 250 and a[row, ox + int(0.2 * ow)] < 30  # follows the matte, not a box
    assert oy + oh == h  # stands on the bottom edge


@ffmpeg_only
def test_cutout_without_any_matte_falls_back_to_rounded(ctx_factory, tmp_path):
    ctx, _ = _stage_ctx(ctx_factory, tmp_path, style="cutout")
    doc = _run(ctx)
    assert {p["style"] for p in doc["pieces"].values()} == {"rounded"}
    assert all("no matte" in p["fallback"] for p in doc["pieces"].values())


@ffmpeg_only
def test_consistent_cutout_uses_one_fallback_geometry_for_the_take(ctx_factory, tmp_path):
    from rushes.artifacts import write_artifact
    from rushes.engines.matte import write_alpha

    ctx, edl = _stage_ctx(ctx_factory, tmp_path, style="cutout")
    p = edl["pieces"][0]
    n = round((p["out1"] - p["out0"]) * SFPS)
    md = ctx.w("matte")
    md.mkdir(parents=True)
    write_alpha(md / "0000.mkv", [np.ones((180, 320), np.float32)] * n, (320, 180), SFPS)
    write_artifact(
        ctx.w("matte.json"),
        "matte",
        {
            "rush": "cam.mp4",
            "role": "cam",
            "engine": "matte/fake",
            "reason": None,
            "pieces": {
                "0000": {"engine": "matte/fake", "backend": "cpu", "fps": SFPS, "frames": n, "stability": 0.0, "area": 1.0}
            },
        },
    )
    doc = _run(ctx)
    assert {g["style"] for g in doc["groups"]} == {"rounded"}
    assert len({tuple(o["overlay_px"][2:]) for o in doc["overlays"]}) == 1


@ffmpeg_only
def test_pieces_without_a_face_are_skipped_with_a_reason(ctx_factory, tmp_path):
    from rushes import overlays as O

    ctx, edl = _stage_ctx(ctx_factory, tmp_path, present=lambda t: t < 2.2)
    doc = _run(ctx)
    assert not doc["pieces"]["0000"].get("skipped")
    assert "no face" in doc["pieces"]["0001"]["skipped"] and "no face" in doc["pieces"]["0002"]["skipped"]
    ovs = O.load(ctx)
    assert len(ovs) == 1 and ovs[0]["out1"] == edl["pieces"][0]["out1"]


@ffmpeg_only
def test_no_face_at_all_skips_the_stage_with_a_reason(ctx_factory, tmp_path):
    from rushes import overlays as O

    ctx, _ = _stage_ctx(ctx_factory, tmp_path, present=lambda t: False)
    doc = _run(ctx)
    assert all("no face" in p["skipped"] for p in doc["pieces"].values()) and O.load(ctx) == []


def test_disabled_writes_an_empty_record(ctx_factory, tmp_path):
    from rushes import overlays as O

    ctx = ctx_factory(**{"camoverlay.enabled": False})
    ctx.stage = "camoverlay"
    doc = _run(ctx)
    assert doc["reason"] == "camoverlay.enabled = false" and doc["overlays"] == [] and O.load(ctx) == []


@pytest.mark.parametrize("on,layout", [(True, "single"), (False, "pip")])
def test_camera_overlay_replaces_the_pip_layout(ctx_factory, on, layout):
    from rushes.artifacts import read_artifact, write_artifact
    from rushes.stages.picture import picture

    vals = {"picture.layout": "pip", "picture.pip_corner": "bottom-right", "picture.pip_size": 0.2}
    vals |= {"picture.pip_margin": 0.02, "picture.fit": "pad", "picture.denoise": "off", "picture.lut": ""}
    vals |= {"picture.eq": "", "picture.plugins": [], "render.width": 640, "render.height": 360}
    ctx = ctx_factory(**vals, **{"camoverlay.enabled": on})
    ing = {"main": "s.mp4", "cam": "c.mp4", "audio_file": None, "duration": 6.0, "width": 320, "height": 180}
    ing |= {"fps": 30.0, "codec": "h264", "rotation": 0, "audio_streams": 0, "offsets": {}, "warnings": []}
    write_artifact(ctx.w("ingest.json"), "ingest", ing)
    picture(ctx)
    assert read_artifact(ctx.w("picture.json"), "picture")["layout"] == layout


@ffmpeg_only
def test_render_composites_the_camera_overlay_frame_exact(tmp_path):
    """camoverlay then render (window path) on the screen-tutorial profile: the master keeps every frame and shows the
    camera (solid red here) in the bottom-right corner over the screen, the screen everywhere else."""
    from rushes.artifacts import write_artifact
    from rushes.pipeline import Ctx
    from rushes.profiles import load
    from rushes.stages.camoverlay import camoverlay
    from rushes.stages.cut import timeline
    from rushes.stages.render import render

    take = tmp_path / "take"
    take.mkdir()
    _ff(
        *("-f", "lavfi", "-i", "color=c=gray:s=320x180:r=30", "-f", "lavfi", "-i", "sine=f=330:sample_rate=48000"),
        *("-t", 4, "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest"),
        take / "screen.mp4",
    )
    _ff("-f", "lavfi", "-i", "color=c=red:s=320x180:r=30", "-t", 4, "-pix_fmt", "yuv420p", take / "cam.mp4")
    prof = load(
        "screen-tutorial",
        hardware="cpu",
        overrides=[
            "render.width=320",
            "render.height=180",
            "matte.enabled=false",
            "skin.enabled=false",
            "bokeh.enabled=false",
        ],
    )
    ctx = Ctx(take=take, outdir=tmp_path / "run", profile=prof)
    ing = {"main": str(take / "screen.mp4"), "cam": str(take / "cam.mp4"), "duration": 4.0, "fps": 30.0, "offsets": {}}
    ing |= {"width": 320, "height": 180, "codec": "h264", "rotation": 0, "audio_streams": 1, "audio_file": None, "warnings": []}
    write_artifact(ctx.w("ingest.json"), "ingest", ing)
    pieces = [{"src0": 0.2, "src1": 1.5, "sids": [0]}, {"src0": 2.0, "src1": 3.6, "sids": [1]}]
    runtime = timeline(pieces, 30.0)
    edl = {"engine": "words", "fps": 30.0, "out_fps": 30.0, "source": ing["main"], "pieces": pieces, "runtime": runtime}
    edl |= {"source_duration": 4.0, "cut_sentences": [], "kept_sentences": [0, 1], "chapters": [], "reject": [], "warnings": []}
    write_artifact(ctx.w("edl.json"), "edl", edl)
    plan = {"layout": "single", "fit": "pad", "pre": [], "width": 320, "height": 180, "pip": None, "plugins_skipped": []}
    write_artifact(ctx.w("picture.json"), "picture", plan)
    _ff("-f", "lavfi", "-i", f"sine=f=220:sample_rate=48000:d={runtime}", "-c:a", "pcm_f32le", ctx.w("mix.wav"))
    ctx.stage = "camoverlay"
    camoverlay(ctx)  # no analysis.json: no face track, the whole camera picture is framed
    ctx.stage = "render"
    render(ctx)
    master = ctx.o("master.mp4")
    n = sum(p["f1"] - p["f0"] for p in edl["pieces"])
    assert count_frames(master) == n
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(master),
            "-vf",
            "select=eq(n\\,30)",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        check=True,
        capture_output=True,
    ).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(180, 320, 3).astype(int)
    w, h = C.corner_size("rounded", (0, 0, 320, 180), 0.22, 320, 180)
    x, y = C.corner_xy("rounded", "right", w, h, 0.025, 320, 180)
    r, g, b = fr[y + h // 2, x + w // 2]
    assert r > 200 and g < 60 and b < 60  # the camera
    assert abs(fr[40, 40] - fr[40, 40].mean()).max() < 8 and 100 < fr[40, 40].mean() < 160  # the grey screen


# ------------------------------------------------------------------------------------------------- fix round 1
def test_no_camera_rush_skips_the_stage_with_a_reason(tmp_path):
    """screen-tutorial on a take with no camera file: the screen is never drawn over itself."""
    from rushes import overlays as O
    from rushes.artifacts import read_artifact, write_artifact
    from rushes.pipeline import Ctx
    from rushes.profiles import load
    from rushes.stages.camoverlay import camoverlay

    take = tmp_path / "take"
    take.mkdir()
    prof = load("screen-tutorial", hardware="cpu")
    assert prof.get("camoverlay.enabled") is True
    ctx = Ctx(take=take, outdir=tmp_path / "run", profile=prof)
    ctx.stage = "camoverlay"
    ing = {"main": str(take / "screen.mp4"), "cam": None, "duration": 4.0, "fps": 30.0, "offsets": {}, "warnings": []}
    ing |= {"width": 320, "height": 180, "codec": "h264", "rotation": 0, "audio_streams": 1, "audio_file": None}
    write_artifact(ctx.w("ingest.json"), "ingest", ing)
    camoverlay(ctx)
    doc = read_artifact(ctx.w("camoverlay.json"), "camoverlay")
    assert "needs a camera rush" in doc["reason"] and doc["overlays"] == [] and O.load(ctx) == []


@ffmpeg_only
@pytest.mark.parametrize("dwell,second", [(10.0, "right"), (0.0, "left")])
def test_dwell_holds_across_a_skipped_piece(ctx_factory, tmp_path, dwell, second):
    """Two runs split by a piece without a face; the second run's right corner is busy. The corner state (side and
    placement time) carries through the gap, so with min_dwell 10 s the overlay may not jump left after it."""
    ctx, _ = _stage_ctx(
        ctx_factory,
        tmp_path,
        busy=3.8,
        present=lambda t: not 2.2 <= t < 4.0,
        **{"camoverlay.consistent": False, "camoverlay.min_dwell": dwell},
    )
    doc = _run(ctx)
    assert doc["pieces"]["0001"].get("skipped"), doc["pieces"]
    assert [(g["pieces"], g["corner"]) for g in doc["groups"]] == [([0], "right"), ([2], second)]
    assert len(doc["overlays"]) == 2  # never one span across the gap


@ffmpeg_only
def test_corner_scoring_decodes_the_screen_once_and_stops_early(ctx_factory, tmp_path, monkeypatch):
    from rushes.stages import camoverlay as S

    calls = []
    real = S.screen_samples

    def spy(path, offset, last_t):  # noqa: ANN001
        calls.append(last_t)
        yield from real(path, offset, last_t)

    monkeypatch.setattr(S, "screen_samples", spy)
    ctx, _ = _stage_ctx(ctx_factory, tmp_path, present=lambda t: not 2.2 <= t < 4.0)  # two runs
    _run(ctx)
    assert len(calls) == 1 and calls[0] < 5.6
    frames = list(real(tmp_path / "screen.mp4", 0.0, 1.0))  # a 6 s screen, samples up to 1 s only
    assert 4 <= len(frames) <= 6 and frames[0].shape[1] <= S.SCORE_WIDTH


@ffmpeg_only
def test_unreadable_screen_is_recorded(ctx_factory, tmp_path, monkeypatch):
    from rushes.stages import camoverlay as S

    def broken(path, offset, last_t):  # noqa: ANN001
        raise RuntimeError("cannot decode")
        yield  # pragma: no cover

    monkeypatch.setattr(S, "screen_samples", broken)
    ctx, _ = _stage_ctx(ctx_factory, tmp_path)
    doc = _run(ctx)
    assert "cannot decode" in doc["score_error"] and doc["overlays"]


@ffmpeg_only
def test_mostly_lost_camera_warns_and_qa_notices_it(ctx_factory, tmp_path):
    from rushes.stages.camoverlay import notices

    ctx, _ = _stage_ctx(ctx_factory, tmp_path, present=lambda t: t < 1.0)  # only the first piece has a face
    doc = _run(ctx)
    assert "1 of 3" in doc["warning"]
    assert notices(doc) == [f"camoverlay: {doc['warning']}"]
    (tmp_path / "b").mkdir()
    ok, _ = _stage_ctx(ctx_factory, tmp_path / "b")
    assert notices(_run(ok)) == [] and "warning" not in _run(ok)


def test_qa_reports_camoverlay_notices_without_failing(ctx_factory):
    from pathlib import Path

    from rushes.artifacts import write_artifact
    from rushes.pipeline import load_stages
    from rushes.stages import qa

    ctx = ctx_factory()
    assert ctx.w("camoverlay.json") in load_stages()["qa"].input_paths(ctx)
    doc = {"reason": None, "style": None, "rush": None, "role": None, "framing": {}, "pieces": {}, "groups": [], "overlays": []}
    write_artifact(ctx.w("camoverlay.json"), "camoverlay", doc | {"warning": "camera lost for 80 % of the edit"})
    r = qa.QARun(ctx=ctx, Q={}, master=Path("unused.mp4"), probe={})
    qa.notice_family(r)
    assert r.notices == ["camoverlay: camera lost for 80 % of the edit"] and r.gates == {}


# ------------------------------------------------------------------------------------------------- card dissolves
def test_joins_with_the_flag_mix_the_two_frames_around_the_cut_and_keep_the_count():
    def run(v, n):  # a run of n identical frames of value v
        return iter([np.full((2, 2, 3), v, np.uint8) for _ in range(n)])

    out = list(C.dissolve_joins([(run(0, 5), False), (run(90, 4), True), (run(90, 3), False), (run(30, 3), True)]))
    assert len(out) == 15  # nothing added or lost
    vals = [int(f[0, 0, 0]) for f in out]
    assert vals[:4] == [0, 0, 0, 0] and vals[4] == 30 and vals[5] == 60  # 2/3 old + 1/3 new, then 1/3 old + 2/3 new
    assert vals[6:11] == [90, 90, 90, 90, 90]  # the unflagged join is a plain cut
    assert vals[11] == 70 and vals[12] == 50 and vals[13:] == [30, 30]


@ffmpeg_only
def test_render_run_dissolves_a_flagged_join_and_keeps_the_frame_count(tmp_path):
    cam = tmp_path / "cam.mp4"
    _ff("-f", "lavfi", "-i", "testsrc2=s=320x180:r=30", "-t", 2, "-pix_fmt", "yuv420p", cam)
    run = {
        "style": "rounded", "size": [640, 360], "fps": 30.0, "box": [400, 230, 220, 120], "overlay": [20, 20, 140, 80],
        "crop": [40, 0, 240, 136], "enter": True, "exit": True,
        "sources": [{"path": str(cam), "f0": 5, "frames": 20}, {"path": str(cam), "f0": 40, "frames": 13, "dissolve": True}],
    }  # fmt: skip
    dst = tmp_path / "cam-0000.mov"
    C.render_run(run, CFG, dst)
    assert count_frames(dst) == 33


def test_styled_rgba_frames_dissolve_alpha_and_colour_with_the_same_weights():
    """A cut-out's silhouette (alpha) and shadow move with the picture: the mix is of premultiplied RGBA."""

    def run(rgb, alpha, n):
        f = np.zeros((2, 2, 4), np.uint8)
        f[..., :3], f[..., 3] = rgb, alpha
        return iter([f.copy() for _ in range(n)])

    out = list(C.dissolve_joins([(run((200, 0, 0), 255, 3), False), (run((0, 0, 200), 0, 3), True)]))
    assert len(out) == 6
    a2, b0 = out[2], out[3]  # the last frame before and the first after the cut
    assert int(a2[0, 0, 3]) == 170 and int(b0[0, 0, 3]) == 85  # alpha: 2/3 * 255 + 1/3 * 0, then 1/3 * 255 + 2/3 * 0
    assert tuple(int(v) for v in a2[0, 0, :3]) == (200, 0, 0)  # colour stays the visible picture's, not darkened
    assert int(b0[0, 0, 0]) == 200 and int(b0[0, 0, 2]) == 0
    assert int(out[1][0, 0, 3]) == 255 and int(out[4][0, 0, 3]) == 0  # the frames either side are untouched

    both = list(C.dissolve_joins([(run((90, 90, 90), 255, 2), False), (run((30, 30, 30), 255, 2), True)]))
    assert [int(f[0, 0, 0]) for f in both] == [90, 70, 50, 30] and all(int(f[0, 0, 3]) == 255 for f in both)


@ffmpeg_only
def test_a_cutout_card_dissolves_its_silhouette_across_a_covered_cut(tmp_path):
    cam = tmp_path / "cam.mp4"
    _ff("-f", "lavfi", "-i", "color=c=gray:s=320x180:r=30", "-t", 2, "-pix_fmt", "yuv420p", cam)
    left, right = tmp_path / "left.mkv", tmp_path / "right.mkv"
    for path, x in ((left, 0), (right, 160)):
        _ff("-f", "lavfi", "-i", f"color=c=black:s=320x180:r=30:d=2,drawbox=x={x}:y=0:w=160:h=180:color=white:t=fill",
            "-c:v", "ffv1", path)  # fmt: skip
    run = {
        "style": "cutout", "size": [640, 360], "fps": 30.0, "box": [0, 0, 160, 90], "overlay": [0, 0, 160, 90],
        "crop": [0, 0, 320, 180], "enter": False, "exit": False,
        "sources": [{"path": str(cam), "f0": 0, "frames": 10, "alpha": str(left)},
                    {"path": str(cam), "f0": 10, "frames": 10, "alpha": str(right), "dissolve": True}],
    }  # fmt: skip
    dst = tmp_path / "cut.mov"
    C.render_run(run, {**CFG, "shadow": False}, dst)
    assert count_frames(dst) == 20
    left_px = [int(_alpha_of(dst, 160, 90, f)[45, 40]) for f in (8, 9, 10, 11)]  # inside the left half of the card
    assert left_px[0] > 250 and left_px[3] < 5  # silhouette: there, then gone
    assert 150 < left_px[1] < 190 and 75 < left_px[2] < 95  # 2/3 and 1/3, not a hard switch
