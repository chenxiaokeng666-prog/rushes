"""Camera overlay: framing, corner choice, timeline states and the three styles (DESIGN 10.9, property 12).

Pure functions the ``camoverlay`` stage strings together; no profile or run folder access here.

- **Framing** is a static crop of the camera round the median face box of the analyze track (a camera framing, not a
  tracker, so it never wobbles), sized relative to the face: the face fills ``ROUNDED_FACE_SHARE`` of a 16:9 rounded
  frame, ``CIRCLE_FACE_SHARE`` of a circle; the cut-out takes a wide crop from above the head to the frame bottom.
- **Corners**: pieces are joined into sentence groups (a new group starts where a piece shares no sentence with the one
  before), and the corner choice is made per group only, so the overlay never moves mid-sentence. Each group's two
  bottom corners get a score (edge density plus 4 x frame difference of the screen under the overlay); the overlay
  moves to the other corner when its own is busier than ``busy`` and the other is calmer than ``calm_ratio`` of it, at
  least ``min_dwell`` seconds after it was last placed, and it ducks out for a group where both corners are busier than
  ``hide_busy``.
- **Spans**: consecutive groups on one corner in one style are one overlay clip; each span pops in and out over
  ``morph_s`` (box styles scale 92 -> 100 % and fade, the cut-out rises from and sinks below the bottom edge). The
  full-frame face morph needs face pieces in the edit, which arrive with multicam.
- **Styles**: ``rounded`` (analytic anti-aliased rounded rectangle, a faint inset ring, two-layer soft shadow),
  ``circle`` (same, as a circle) and ``cutout`` (the matte stage's alpha; no ring). The camera picture is only cropped
  and scaled, never generated or altered (ADR 0010).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np

STYLES = ("rounded", "circle", "cutout")
SIDES = ("right", "left")
DEFAULT_SIDE = "right"

# Framing, relative to the median face box (so it fits any person, camera and distance).
ROUNDED_ASPECT = 16 / 9
ROUNDED_FACE_SHARE = 0.40  # face height / crop height in the rounded frame
ROUNDED_FACE_Y = 0.45  # the face centre sits this far down the rounded crop
CIRCLE_FACE_SHARE = 0.42
CIRCLE_FACE_Y = 0.46
CUTOUT_WIDTH = 5.2  # crop width in face widths: the shoulders curve away inside the crop (no straight side cut)
CUTOUT_HEAD = 1.15  # head room above the face centre, in face heights
CUTOUT_MAX_H = 0.5  # the cut-out stands at most half the frame tall

# Look, at 1080p (scaled with the frame width).
RADIUS = 0.045  # rounded corner radius, share of the overlay width
RING_PX = 1.5  # inset ring width (the border gate allows 2 px)
RING_ALPHA = 0.22  # white ring opacity
SHADOW = 0.35  # shadow opacity
SHADOW_PAD = 60  # px of room round the overlay for its shadow (part of the registered box)
POP_SCALE = 0.92  # box styles pop in from 92 % of their size

# Corner scoring: a gradient step above this (0..1 of full scale) is an edge pixel.
EDGE_STEP = 0.16
DIFF_WEIGHT = 4.0
SCORE_TRIM = 0.15  # s trimmed off both ends of a group before scoring (the cut's own change is not activity)


# ------------------------------------------------------------------------------------------------- framing
def _median_face(face_track: dict) -> tuple[float, float, float, float] | None:
    boxes = [s["box"] for s in face_track.get("faces") or [] if s.get("box")]
    if not boxes:
        return None
    a = np.asarray(boxes, float)
    x, y, w, h = (float(v) for v in np.median(a, axis=0))
    return x + w / 2, y + h / 2, w, h


def _fit(cx: float, top: float, w: float, h: float, src_w: int, src_h: int) -> tuple[int, int, int, int]:
    """A w x h crop with its centre column at ``cx`` and its top at ``top``, scaled down (aspect kept) to fit the frame
    and moved inside it. Even sizes."""
    s = min(1.0, src_w / w, src_h / h)
    w, h = w * s, h * s
    wi, hi = max(2, int(w) // 2 * 2), max(2, int(h) // 2 * 2)
    x = int(round(min(max(0.0, cx - wi / 2), src_w - wi)))
    y = int(round(min(max(0.0, top), src_h - hi)))
    return x, y, wi, hi


def framing(face_track: dict, style: str, src_w: int, src_h: int) -> tuple[int, int, int, int]:
    """Static crop ``(x, y, w, h)`` in camera pixels round the median face box of an analyze rush record
    (``{"faces": [{"t", "box": [x, y, w, h] (0..1) | None}]}``). Without any face box: the whole picture for
    ``rounded`` and ``cutout``, a centred square for ``circle``."""
    if style not in STYLES:
        raise ValueError(f"unknown camera overlay style {style!r} (known: {', '.join(STYLES)})")
    face = _median_face(face_track)
    if face is None:
        if style == "circle":
            s = min(src_w, src_h) // 2 * 2
            return (src_w - s) // 2, (src_h - s) // 2, s, s
        return 0, 0, src_w, src_h
    fx, fy, fw, fh = face[0] * src_w, face[1] * src_h, face[2] * src_w, face[3] * src_h
    if style == "cutout":
        top = max(0.0, fy - CUTOUT_HEAD * fh)
        w = min(float(src_w), CUTOUT_WIDTH * fw)
        x, _, wi, _ = _fit(fx, 0, w, 2, src_w, src_h)
        y = int(round(top))
        return x, y, wi, src_h - y
    if style == "circle":
        s = fh / CIRCLE_FACE_SHARE
        return _fit(fx, fy - CIRCLE_FACE_Y * s, s, s, src_w, src_h)
    h = fh / ROUNDED_FACE_SHARE
    return _fit(fx, fy - ROUNDED_FACE_Y * h, h * ROUNDED_ASPECT, h, src_w, src_h)


# ------------------------------------------------------------------------------------------------- geometry (output px)
def _even(v: float) -> int:
    return max(2, int(round(v / 2)) * 2)


def corner_size(style: str, crop: Sequence[float], size: float, W: int, H: int) -> tuple[int, int]:
    """Overlay size on the output: ``size`` of the frame width, the crop's aspect (a circle is square). Even."""
    w = _even(size * W)
    if style == "circle":
        return w, w
    h = _even(w * float(crop[3]) / float(crop[2]))
    if style == "cutout" and h > CUTOUT_MAX_H * H:
        h = _even(CUTOUT_MAX_H * H)
        w = _even(h * float(crop[2]) / float(crop[3]))
    return w, h


def corner_xy(style: str, side: str, w: int, h: int, margin: float, W: int, H: int) -> tuple[int, int]:
    """Top-left of the overlay in a bottom corner, ``margin`` of the frame width from the edges; the cut-out stands on
    the bottom edge."""
    m = int(round(margin * W))
    x = W - m - w if side == "right" else m
    y = H - h if style == "cutout" else H - m - h
    return x, y


def shadow_pad(W: int) -> int:
    return int(round(SHADOW_PAD * W / 1920))


def overlay_box(x: int, y: int, w: int, h: int, W: int, H: int) -> tuple[int, int, int, int]:
    """The registered box in pixels: the overlay plus room for its shadow, inside the frame, even sizes."""
    p = shadow_pad(W)
    x0, y0 = max(0, x - p), max(0, y - p)
    x1, y1 = min(W, x + w + p), min(H, y + h + p)
    bw, bh = (x1 - x0) // 2 * 2, (y1 - y0) // 2 * 2
    return x0, y0, bw, bh


# ------------------------------------------------------------------------------------------------- groups and corners
def sentence_groups(pieces: Sequence[dict]) -> list[dict]:
    """Pieces (``{out0, out1, sids}``, back to back on the output) -> groups ``{t0, t1, pieces}``: a new group starts
    where a piece shares no sentence with the one before (a piece without sentences is a group of its own)."""
    groups: list[dict] = []
    for k, p in enumerate(pieces):
        sids = set(p.get("sids") or [])
        if groups and sids & set(pieces[groups[-1]["pieces"][-1]].get("sids") or []):
            groups[-1]["t1"] = float(p["out1"])
            groups[-1]["pieces"].append(k)
        else:
            groups.append({"t0": float(p["out0"]), "t1": float(p["out1"]), "pieces": [k]})
    return groups


def choose_corners(groups: list[dict], scores: dict[str, list[float]], cfg: dict) -> list[str]:
    """Per sentence group: ``"right"``, ``"left"`` or ``"hidden"``.

    Hidden when both corners score above ``hide_busy``. Otherwise the overlay stays where it is unless its corner
    scores above ``busy`` and the other below ``calm_ratio`` of it; then the first shown group simply starts there (no
    visible move), and a later group moves there only ``min_dwell`` seconds or more after the last placement. The
    corner held while hidden is kept, so reappearing never skips the dwell."""
    busy, calm = float(cfg["busy"]), float(cfg["calm_ratio"])
    hide, dwell = float(cfg["hide_busy"]), float(cfg["min_dwell"])
    side, placed = DEFAULT_SIDE, None  # placed: output time of the last placement (None before the first shown group)
    out: list[str] = []
    for i, g in enumerate(groups):
        s = {sd: float(scores[sd][i]) for sd in SIDES}
        if min(s.values()) > hide:
            out.append("hidden")
            continue
        other = "left" if side == "right" else "right"
        wants = s[side] > busy and s[other] < calm * s[side]
        if placed is None:
            side = other if wants else side
            placed = float(g["t0"])
        elif wants and float(g["t0"]) - placed >= dwell:
            side, placed = other, float(g["t0"])
        out.append(side)
    return out


def spans(groups: list[dict], corners: list[str], styles: list[str]) -> list[dict]:
    """Consecutive shown groups on one corner in one style -> spans ``{t0, t1, corner, style, groups, enter, exit}``
    (one overlay clip each). Every span pops in and out: the full-frame morph needs a face piece next to it, which v0.2
    edits do not have."""
    out: list[dict] = []
    for i, (g, c, s) in enumerate(zip(groups, corners, styles)):
        if c == "hidden":
            continue
        last = out[-1] if out else None
        if last and last["corner"] == c and last["style"] == s and last["groups"][-1] == i - 1:
            last["t1"] = float(g["t1"])
            last["groups"].append(i)
        else:
            out.append({"t0": float(g["t0"]), "t1": float(g["t1"]), "corner": c, "style": s, "groups": [i]})
    for sp in out:
        sp["enter"] = sp["exit"] = True
    return out


def _ease(x: float) -> float:
    """Cubic ease in-out on 0..1."""
    x = min(1.0, max(0.0, x))
    return 4 * x**3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def visibility(t: float, dur: float, enter: bool, exit_: bool, morph_s: float) -> float:
    """0..1 at ``t`` seconds into a span of ``dur`` seconds: eased in over ``morph_s`` from its start and out over the
    last ``morph_s`` (each at most a third of the span)."""
    d = min(float(morph_s), dur / 3)
    if d <= 0:
        return 1.0
    v = 1.0
    if enter:
        v = min(v, _ease(t / d))
    if exit_:
        v = min(v, _ease((dur - t) / d))
    return v


# ------------------------------------------------------------------------------------------------- corner scoring
def frame_edges(gray: np.ndarray) -> np.ndarray:
    """Edge pixels of a grey frame (uint8): the larger forward difference across or down above ``EDGE_STEP``."""
    g = gray.astype(np.float32) / 255
    dx = np.zeros_like(g)
    dy = np.zeros_like(g)
    dx[:, :-1] = np.abs(np.diff(g, axis=1))
    dy[:-1, :] = np.abs(np.diff(g, axis=0))
    return np.maximum(dx, dy) > EDGE_STEP


def _slice(region: Sequence[float], shape: tuple[int, ...]) -> tuple[slice, slice]:
    h, w = shape[:2]
    x, y, rw, rh = region
    x0, y0 = max(0, int(x * w)), max(0, int(y * h))
    x1, y1 = min(w, int(math.ceil((x + rw) * w))), min(h, int(math.ceil((y + rh) * h)))
    return slice(y0, max(y0, y1)), slice(x0, max(x0, x1))


def frame_measures(prev: np.ndarray | None, gray: np.ndarray, regions: dict[str, Sequence[float]]) -> dict[str, tuple]:
    """Per region of one grey frame: (edge density, mean absolute difference to ``prev`` or None), both 0..1."""
    e = frame_edges(gray)
    out = {}
    for name, r in regions.items():
        sl = _slice(r, gray.shape)
        if e[sl].size == 0:
            out[name] = (0.0, None if prev is None else 0.0)
            continue
        d = None
        if prev is not None:
            d = float(np.abs(gray[sl].astype(np.int16) - prev[sl].astype(np.int16)).mean() / 255)
        out[name] = (float(e[sl].mean()), d)
    return out


def combine(measures: Iterable[dict[str, tuple]], names: Iterable[str]) -> dict[str, float]:
    """Score per region over a group's frame measures: mean edge density + ``DIFF_WEIGHT`` x mean frame difference."""
    ms = list(measures)
    out = {}
    for n in names:
        ed = [m[n][0] for m in ms]
        df = [m[n][1] for m in ms if m[n][1] is not None]
        e = float(np.mean(ed)) if ed else 0.0
        d = float(np.mean(df)) if df else 0.0
        out[n] = round(e + DIFF_WEIGHT * d, 5)
    return out


def region_scores(frames: Iterable[np.ndarray], regions: dict[str, Sequence[float]]) -> dict[str, float]:
    """Corner score per region (normalised ``(x, y, w, h)`` of the frame) over consecutive grey frames."""
    prev, ms = None, []
    for f in frames:
        ms.append(frame_measures(prev, f, regions))
        prev = f
    return combine(ms, regions)
