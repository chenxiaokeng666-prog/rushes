"""camoverlay: the camera over the screen in a corner that keeps clear of the action (DESIGN 10.9, property 12)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rushes.media import count_frames, probe, video_stream
from rushes.picture import camoverlay as C

from .conftest import has_ffmpeg

ffmpeg_only = pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")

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
