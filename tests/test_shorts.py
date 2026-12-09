"""PF6: Shorts from the master (face-centred 9:16 reframe, safe zones, loudness, review ids)."""

from __future__ import annotations

import math

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from rushes.shorts_reframe import crop_path, crop_size, face_frames, sendcmd_lines

FPS = 30.0
SRC_W, SRC_H = 1920, 1080


def moving_face(n: int, fps: float, x0: float, speed: float, w: float, wobble: float = 0.0, rate: float = 5.0):
    """A face track sampled at ``rate`` fps (normalised boxes), moving at ``speed`` frame widths per second."""
    out = []
    for k in range(int(n / fps * rate) + 1):
        t = k / rate
        cx = x0 + speed * t + wobble * math.sin(2 * t)
        cx = min(max(cx, w / 2), 1 - w / 2)
        out.append({"t": t, "box": [cx - w / 2, 0.3, w, w * 16 / 9]})
    return out


def inside_every_frame(path, samples, n) -> bool:
    left, right = face_frames(samples, n, FPS, SRC_W)
    cw, _ = path.crop
    x = path.x
    ok = np.isnan(left) | ((x <= np.floor(left) + 1e-9) & (x + cw >= np.ceil(right) - 1e-9))
    return bool(ok.all())


def test_crop_size_is_nine_by_sixteen_full_height():
    assert crop_size(1920, 1080) == (608, 1080)
    assert crop_size(3840, 2160) == (1216, 2160)
    w, h = crop_size(1080, 1920)  # already vertical: the whole frame
    assert (w, h) == (1080, 1920)


def test_static_face_gives_a_static_centred_crop():
    n = 300
    samples = moving_face(n, FPS, 0.3, 0.0, 0.1)
    p = crop_path(n, FPS, SRC_W, SRC_H, samples, bounds=[0, 150])
    assert len(set(p.x.tolist())) == 1
    cw, _ = p.crop
    assert abs(p.x[0] + cw / 2 - 0.3 * SRC_W) <= 2


def test_no_face_holds_the_centre_and_says_why():
    p = crop_path(90, FPS, SRC_W, SRC_H, [], bounds=[0])
    cw, _ = p.crop
    assert set(p.x.tolist()) == {(SRC_W - cw) // 2}
    assert p.groups[0]["reason"].startswith("no face")


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    n=st.integers(30, 600),
    x0=st.floats(0.05, 0.95),
    speed=st.floats(-0.15, 0.15),
    w=st.floats(0.04, 0.25),
    wobble=st.floats(0.0, 0.1),
    groups=st.lists(st.integers(1, 599), max_size=6),
)
def test_face_box_inside_crop_on_every_frame(n, x0, speed, w, wobble, groups):
    samples = moving_face(n, FPS, x0, speed, w, wobble)
    bounds = sorted({0, *[g for g in groups if g < n]})
    p = crop_path(n, FPS, SRC_W, SRC_H, samples, bounds=bounds)
    assert len(p.x) == n
    cw, _ = p.crop
    assert (p.x >= 0).all() and (p.x + cw <= SRC_W).all()
    assert inside_every_frame(p, samples, n)


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    n=st.integers(60, 600),
    x0=st.floats(0.05, 0.95),
    speed=st.floats(-0.1, 0.1),
    w=st.floats(0.04, 0.2),
    groups=st.lists(st.integers(1, 599), max_size=6),
)
def test_moves_are_static_eased_or_cut_and_bounded(n, x0, speed, w, groups):
    """Between moves the crop holds still; an eased move is monotonic, no longer than its planned length and never
    faster than max_speed; anything else is an instant reframe on a segment boundary."""
    max_speed = 0.6
    samples = moving_face(n, FPS, x0, speed, w)
    bounds = sorted({0, *[g for g in groups if g < n]})
    p = crop_path(n, FPS, SRC_W, SRC_H, samples, bounds=bounds, move_s=0.5, max_speed=max_speed)
    moving = np.zeros(n, bool)
    for m in p.moves:
        a, b = m["f0"], m["f1"]
        if m["kind"] == "ease":
            seg = p.x[a - 1 : b + 1] if a > 0 else p.x[a : b + 1]
            d = np.diff(seg)
            assert (d >= 0).all() or (d <= 0).all(), m
            assert np.abs(d).max() <= max_speed * SRC_W / FPS * 1.0 + 1, m  # one pixel of rounding
            moving[a:b] = True
        else:
            assert m["kind"] == "cut" and b == a
    starts = {g["f0"] for g in p.groups}
    for f in range(1, n):
        if p.x[f] != p.x[f - 1] and not moving[f] and not moving[f - 1]:
            assert f in starts, f  # a jump only where a group starts


def test_an_ease_is_smoothstep_shaped():
    n = 120
    samples = [{"t": t / 5, "box": [0.35 if t < 10 else 0.43, 0.3, 0.1, 0.18]} for t in range(int(n / FPS * 5) + 1)]
    p = crop_path(n, FPS, SRC_W, SRC_H, samples, bounds=[0, 60], move_s=0.5)
    eases = [m for m in p.moves if m["kind"] == "ease"]
    assert eases, p.moves
    m = eases[0]
    seg = p.x[m["f0"] : m["f1"]].astype(float)
    d = np.abs(np.diff(seg))
    assert d[len(d) // 2] >= d[0] and d[len(d) // 2] >= d[-1]  # slow in, fast middle, slow out


def test_reframe_lands_on_an_edit_cut_instantly():
    n = 120
    samples = [{"t": t / 5, "box": [0.35 if t < 10 else 0.43, 0.3, 0.1, 0.18]} for t in range(int(n / FPS * 5) + 1)]
    p = crop_path(n, FPS, SRC_W, SRC_H, samples, bounds=[0, 60], cuts=[60])
    assert [m["kind"] for m in p.moves] == ["cut"] and p.moves[0]["f0"] == 60
    assert "edit cut" in p.moves[0]["reason"]


def test_sendcmd_lines_reproduce_the_path():
    x = np.array([10, 10, 12, 14, 14, 20])
    text = sendcmd_lines(x, 30.0, "crop@rf")
    rows = [r.strip().rstrip(";").split() for r in text.strip().splitlines()]
    assert rows[0][1:] == ["crop@rf", "x", "10"]
    times = [float(r[0]) for r in rows]
    frames = [math.ceil(t * 30.0) for t in times]
    assert frames == [0, 2, 3, 5]
    assert [int(r[3]) for r in rows] == [10, 12, 14, 20]


# ---- layout: safe zones, re-placed overlays, the caption band ----------------------------------------------------------

from rushes.shorts_layout import caption_band, place_overlays, safe_box  # noqa: E402

PLATS = [
    {"aspect": "9:16", "safe_bottom_px": 420, "safe_right_px": 120, "safe_top_px": 150},
    {"aspect": "9:16", "safe_bottom_px": 300, "safe_right_px": 140},
    {"aspect": "16:9"},
]


def test_safe_box_takes_the_strictest_vertical_platform():
    x0, y0, x1, y1 = safe_box(1080, 1920, PLATS, margin=0.05)
    assert (x0, y0) == (54, 150)
    assert x1 == 1080 - 140 and y1 == 1920 - 420
    assert 0.20 <= 420 / 1920 <= 0.25  # the bottom zone is in the 20-25 % band


def test_caption_band_sits_above_the_bottom_zone_and_left_of_the_right_zone():
    sb = safe_box(1080, 1920, PLATS)
    band = caption_band(sb, 1080, 1920, size=0.045, lines=2)
    assert band["baseline"] * 1920 <= sb[3]
    assert band["top"] >= sb[1]
    assert band["cx"] - band["max_w"] / 2 >= sb[0] and band["cx"] + band["max_w"] / 2 <= sb[2]


boxes = st.tuples(st.floats(0, 0.9), st.floats(0, 0.9), st.floats(0.05, 1.0), st.floats(0.05, 1.0)).map(
    lambda b: (b[0], b[1], min(b[2], 1 - b[0]), min(b[3], 1 - b[1]))
)


@settings(max_examples=80, deadline=None)
@given(
    ovs=st.lists(
        st.tuples(boxes, st.sampled_from(["camera", "graphic"]), st.floats(0, 20), st.floats(0.5, 10)), min_size=1, max_size=4
    )
)
def test_replaced_overlays_stay_out_of_the_safe_zones_and_keep_their_side(ovs):
    W, H = 1080, 1920
    sb = safe_box(W, H, PLATS)
    band = caption_band(sb, W, H, size=0.045, lines=2)
    src = [
        {"id": f"o{i}", "kind": k, "out0": t, "out1": t + d, "box": {"x": b[0], "y": b[1], "w": b[2], "h": b[3]}}
        for i, (b, k, t, d) in enumerate(ovs)
    ]
    placed = place_overlays(src, (1920, 1080), W, H, sb, band["top"])
    assert [p["id"] for p in placed] == [o["id"] for o in src]
    for p, o in zip(placed, src):
        x, y, w, h = p["px"]
        assert w >= 2 and h >= 2 and w % 2 == 0 and h % 2 == 0
        assert x >= sb[0] and y >= sb[1] and x + w <= sb[2] and y + h <= sb[3], (p, sb)
        assert y + h <= band["top"]  # never over the captions
        if o["box"]["w"] < 0.6:  # a corner element keeps its side
            left = o["box"]["x"] + o["box"]["w"] / 2 < 0.5
            assert (x + w / 2 < W / 2) == left or w >= (sb[2] - sb[0]) - 2
        if p["kind"] == "camera":
            assert w <= 0.45 * W + 2
