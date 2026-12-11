"""Camera overlay: framing, corner choice, timeline states and the three styles (DESIGN 10.9, property 12).

Pure functions the ``camoverlay`` stage strings together; no profile or run folder access here.

- **Framing** is a static crop of the camera round the median face box of the analyze track (a camera framing, not a
  tracker, so it never wobbles), sized relative to the face: the face fills ``face_share`` (profile key) of a 16:9
  rounded frame, ``CIRCLE_FACE_SHARE`` of a circle; the cut-out takes a wide crop from above the head to the frame bottom.
- **Corners**: consistent mode chooses one duration-weighted calmer corner for the take and ignores short salience;
  only at least 20 seconds of continuous obstruction can make a recorded cubic-eased move. Legacy per-group yaw,
  busyness, dwell and hiding remain available with ``consistent = false``.
- **Spans**: consecutive groups on one corner in one style are one overlay clip; each span pops in and out over
  ``morph_s`` (box styles scale 92 -> 100 % and fade, the cut-out rises from and sinks below the bottom edge), except
  next to a presenter appearance (the layout stage), where the card grows into the full frame instead
  (``render_morph``) and shrinks back out of it.
- **Styles**: ``rounded`` (analytic anti-aliased rounded rectangle, a faint inset ring, two-layer soft shadow),
  ``circle`` (same, as a circle) and ``cutout`` (the matte stage's alpha; no ring). The camera picture is only cropped
  and scaled, never generated or altered (ADR 0010).
"""

from __future__ import annotations

import math
import subprocess
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

import numpy as np

from ..ffpipe import Pipe

STYLES = ("rounded", "circle", "cutout")
SIDES = ("right", "left")
CORNER_VALUES = ("auto", "bottom-left", "bottom-right", "top-left", "top-right", "left", "right")
CORNERS = ("bottom-left", "bottom-right", "top-left", "top-right")
DEFAULT_SIDE = "right"
GAZE_YAW = 0.1  # enter the left/right gaze state only past this magnitude
GAZE_RELEASE = 0.05  # leave that state only on returning this close to frontal (hysteresis against pose jitter)
CONSISTENT_HOLD_S = 20.0  # sustained obstruction before an automatic take-wide placement may change

# Framing, relative to the median face box (so it fits any person, camera and distance).
ROUNDED_ASPECT = 16 / 9
DEFAULT_FACE_SHARE = 0.50  # face height / crop height in the rounded frame (profile key camoverlay.face_share)
ROUNDED_FACE_Y = 0.45  # the face centre sits this far down the rounded crop
CIRCLE_FACE_SHARE = 0.42
CIRCLE_SIZE = 0.7  # circle diameter / rounded width: about the rounded overlay's area, not ~1.8x it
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
def _median_face(
    face_track: dict, spans: Sequence[tuple[float, float]] | None = None
) -> tuple[float, float, float, float] | None:
    """One robust face box for the take (or its visible overlay spans).

    Analyze already smooths the track. Collapsing all eligible samples to one median box is the overlay crop's
    dead-zone: ordinary tracking motion never changes the crop at all, while an outlier cannot move it.
    """
    boxes = [
        s["box"]
        for s in face_track.get("faces") or []
        if s.get("box") and (not spans or any(float(a) <= float(s["t"]) < float(b) for a, b in spans))
    ]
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


def framing(
    face_track: dict,
    style: str,
    src_w: int,
    src_h: int,
    face_share: float = DEFAULT_FACE_SHARE,
    spans: Sequence[tuple[float, float]] | None = None,
) -> tuple[int, int, int, int]:
    """Static crop ``(x, y, w, h)`` in camera pixels round the median face box of an analyze rush record
    (``{"faces": [{"t", "box": [x, y, w, h] (0..1) | None}]}``). Without any face box: the whole picture for
    ``rounded`` and ``cutout``, a centred square for ``circle``. ``face_share``: face height / crop height of the
    rounded frame."""
    if style not in STYLES:
        raise ValueError(f"unknown camera overlay style {style!r} (known: {', '.join(STYLES)})")
    face = _median_face(face_track, spans)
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
    h = fh / max(0.05, float(face_share))
    return _fit(fx, fy - ROUNDED_FACE_Y * h, h * ROUNDED_ASPECT, h, src_w, src_h)


# ------------------------------------------------------------------------------------------------- geometry (output px)
def _even(v: float) -> int:
    return max(2, int(round(v / 2)) * 2)


def corner_size(style: str, crop: Sequence[float], size: float, W: int, H: int) -> tuple[int, int]:
    """Overlay size on the output: ``size`` of the frame width, the crop's aspect; a circle is ``CIRCLE_SIZE`` x that
    across (about the same area as the rounded frame). Even."""
    if style == "circle":
        d = _even(CIRCLE_SIZE * size * W)
        return d, d
    w = _even(size * W)
    h = _even(w * float(crop[3]) / float(crop[2]))
    if style == "cutout" and h > CUTOUT_MAX_H * H:
        h = _even(CUTOUT_MAX_H * H)
        w = _even(h * float(crop[2]) / float(crop[3]))
    return w, h


def normalise_corner(corner: str) -> str:
    """Canonical explicit corner; the short aliases mean bottom-left / bottom-right."""
    return {"left": "bottom-left", "right": "bottom-right"}.get(str(corner), str(corner))


def corner_xy(style: str, corner: str, w: int, h: int, margin: float, W: int, H: int) -> tuple[int, int]:
    """Top-left of the overlay in a corner, ``margin`` of the frame width from the edges. ``left`` / ``right`` are
    bottom-corner aliases kept for callers and artifacts written before ``camoverlay.corner`` existed."""
    corner = normalise_corner(corner)
    if corner not in CORNERS:
        raise ValueError(f"unknown camera overlay corner {corner!r}")
    m = int(round(margin * W))
    x = W - m - w if corner.endswith("right") else m
    y = m if corner.startswith("top") else (H - h if style == "cutout" else H - m - h)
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


def _group_yaw(face_track: dict, spans: Sequence[tuple[float, float]]) -> float | None:
    """Median smoothed analyze yaw in a sentence group's take-time source spans."""
    yaws = [
        float(s["yaw"])
        for s in face_track.get("faces") or []
        if s.get("box") is not None and s.get("yaw") is not None and any(float(a) <= float(s["t"]) < float(b) for a, b in spans)
    ]
    if not yaws:
        return None
    return float(np.median(np.asarray(yaws, float)))


def _gaze_side(yaw: float, previous: str | None) -> str | None:
    """Hysteretic horizontal look. Negative yaw is image-left, positive is image-right."""
    if yaw <= -GAZE_YAW:
        return "left"
    if yaw >= GAZE_YAW:
        return "right"
    if abs(yaw) <= GAZE_RELEASE:
        return None
    return previous


def corner_decisions(
    groups: list[dict],
    scores: dict[str, list[float]],
    cfg: dict,
    face_track: dict | None = None,
    source_spans: Sequence[Sequence[tuple[float, float]]] | None = None,
) -> list[dict]:
    """Per-group corner plus an auditable reason. Explicit corners are pinned: busyness never moves or hides them.

    In ``auto``, each group's median yaw is read from its take-time source spans. Directional yaw owns the side;
    frontal yaw lets deterministic screen busyness break the tie. Hysteresis suppresses pose jitter, missing pose
    preserves the previous side, and every gaze- or busyness-driven move observes ``min_dwell``.
    """
    configured = str(cfg.get("corner", "auto"))
    if configured != "auto":
        corner = normalise_corner(configured)
        if corner not in CORNERS:
            raise ValueError(f"unknown camera overlay corner {configured!r}")
        reason = f"camoverlay.corner = {configured!r} pins {corner}"
        return [{"corner": corner, "reason": reason} for _ in groups]

    if bool(cfg.get("consistent", False)):
        return _consistent_corner_decisions(groups, scores, cfg)

    busy, calm = float(cfg["busy"]), float(cfg["calm_ratio"])
    hide, dwell = float(cfg["hide_busy"]), float(cfg["min_dwell"])
    side, gaze_state = DEFAULT_SIDE, None
    placed = None
    out: list[dict] = []
    for i, g in enumerate(groups):
        spans = source_spans[i] if source_spans is not None else [(float(g["t0"]), float(g["t1"]))]
        yaw = _group_yaw(face_track, spans) if face_track is not None else None
        missing = face_track is not None and yaw is None
        if yaw is not None:
            gaze_state = _gaze_side(yaw, gaze_state)
        s = {sd: float(scores[sd][i]) for sd in SIDES}
        if min(s.values()) > hide:
            out.append({"corner": "hidden", "reason": f"both sides are busier than hide_busy ({hide:g})"})
            continue
        other = "left" if side == "right" else "right"
        busyness_wants = s[side] > busy and s[other] < calm * s[side]
        if missing:
            wanted = side
            reason = f"no usable face yaw in this group; preserves {side}"
        elif gaze_state is not None:
            wanted = gaze_state
            reason = f"group face yaw {yaw:+.2f} looks {gaze_state}"
        else:
            wanted = other if busyness_wants else side
            pose = "no face track" if yaw is None else f"group face yaw {yaw:+.2f} is frontal"
            reason = f"{pose}; screen busyness {'chooses ' + other if busyness_wants else 'keeps ' + side}"
        if placed is None:
            side = wanted
            placed = float(g["t0"])
            reason += f"; starts on the {side}"
        elif wanted != side:
            elapsed = float(g["t0"]) - placed
            if elapsed >= dwell:
                reason += f"; moves {side} to {wanted} after {elapsed:g} s dwell"
                side, placed = wanted, float(g["t0"])
            else:
                reason += f"; holds {side} until min_dwell ({elapsed:g} < {dwell:g} s)"
        out.append({"corner": side, "reason": reason})
    return out


def _consistent_corner_decisions(groups: list[dict], scores: dict[str, list[float]], cfg: dict) -> list[dict]:
    """Take-wide automatic placement with only sustained, recorded changes.

    The duration-weighted calmer side wins once for the take. A change is possible only after the current side has
    been obstructed continuously for at least 20 seconds (and the placement has been held that long); the decision
    records the eased transition consumed by the renderer and QA. Short-lived salience can therefore never twitch the
    card, and a busy group never makes it disappear.
    """
    if not groups:
        return []
    weights = [max(0.0, float(g["t1"]) - float(g["t0"])) for g in groups]
    totals = {side: sum(float(scores[side][i]) * weights[i] for i in range(len(groups))) for side in SIDES}
    side = min(SIDES, key=lambda s: (totals[s], s != DEFAULT_SIDE))
    hold = max(CONSISTENT_HOLD_S, float(cfg.get("min_dwell", 0.0)))
    busy, calm = float(cfg["busy"]), float(cfg["calm_ratio"])
    placed = float(groups[0]["t0"])
    obstructed_since: float | None = None
    previous_t1: float | None = None
    out: list[dict] = []
    for i, g in enumerate(groups):
        t0, t1 = float(g["t0"]), float(g["t1"])
        if previous_t1 is not None and t0 > previous_t1 + 1e-6:
            obstructed_since = None  # a hidden/gapped card cannot prove continuous screen obstruction
        other = "left" if side == "right" else "right"
        wants_move = float(scores[side][i]) > busy and float(scores[other][i]) < calm * float(scores[side][i])
        if obstructed_since is not None and t0 - obstructed_since >= hold and t0 - placed >= hold and wants_move:
            old = side
            side, placed, obstructed_since = other, t0, None
            duration = min(float(cfg.get("morph_s", 0.35)), max(0.0, (t1 - t0) / 2))
            out.append(
                {
                    "corner": side,
                    "reason": f"sustained screen salience moves {old} to {side} after at least {hold:g} s",
                    "transition": {
                        "from": normalise_corner(old),
                        "to": normalise_corner(side),
                        "at": t0,
                        "duration_s": duration,
                        "ease": "cubic-in-out",
                    },
                }
            )
            previous_t1 = t1
            continue
        if wants_move:
            obstructed_since = t0 if obstructed_since is None else obstructed_since
            detail = f"screen salience has held for {t1 - obstructed_since:g} of {hold:g} s"
        else:
            obstructed_since = None
            detail = "no sustained obstruction"
        out.append(
            {
                "corner": side,
                "reason": f"consistent take-wide placement chooses {side} (weighted scores {totals}); {detail}",
            }
        )
        previous_t1 = t1
    return out


def choose_corners(
    groups: list[dict],
    scores: dict[str, list[float]],
    cfg: dict,
    face_track: dict | None = None,
    source_spans: Sequence[Sequence[tuple[float, float]]] | None = None,
) -> list[str]:
    """Per sentence group: ``"right"``, ``"left"`` or ``"hidden"``.

    Hidden when both corners score above ``hide_busy``. Otherwise the overlay stays where it is unless its corner
    scores above ``busy`` and the other below ``calm_ratio`` of it; then the first shown group simply starts there (no
    visible move), and a later group moves there only ``min_dwell`` seconds or more after the last placement. The
    corner held while hidden is kept, so reappearing never skips the dwell."""
    return [d["corner"] for d in corner_decisions(groups, scores, cfg, face_track, source_spans)]


def spans(groups: list[dict], corners: list[str], styles: list[str]) -> list[dict]:
    """Consecutive shown groups on one corner in one style, back to back in output time (a skipped piece between two
    groups ends the span) -> spans ``{t0, t1, corner, style, groups, enter, exit}`` (one overlay clip each). Every span pops in and out: the full-frame morph needs a face piece next to it, which v0.2
    edits do not have."""
    out: list[dict] = []
    for i, (g, c, s) in enumerate(zip(groups, corners, styles)):
        if c == "hidden":
            continue
        last = out[-1] if out else None
        joined = last and last["groups"][-1] == i - 1 and abs(last["t1"] - float(g["t0"])) < 1e-6
        if joined and last["corner"] == c and last["style"] == s:
            last["t1"] = float(g["t1"])
            last["groups"].append(i)
        else:
            out.append({"t0": float(g["t0"]), "t1": float(g["t1"]), "corner": c, "style": s, "groups": [i]})
    for sp in out:
        sp["enter"] = sp["exit"] = True
    return out


def subtract(span: tuple[int, int], holes: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Frame range ``span`` ``[a, z)`` without the ``holes`` (face beats): the parts left, in order."""
    out = [tuple(span)]
    for h0, h1 in sorted(holes):
        nxt = []
        for a, z in out:
            if h1 <= a or z <= h0:
                nxt.append((a, z))
                continue
            if a < h0:
                nxt.append((a, h0))
            if h1 < z:
                nxt.append((h1, z))
        out = nxt
    return [(int(a), int(z)) for a, z in out if z > a]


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


# ------------------------------------------------------------------------------------------------- styles
def _rrect(w: int, h: int, r: float, inset: float = 0.0) -> np.ndarray:
    """Coverage 0..1 of a rounded rectangle filling w x h (corner radius ``r``), shrunk by ``inset`` px: an analytic
    signed distance per pixel centre, anti-aliased over one pixel."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx += 0.5
    yy += 0.5
    hw, hh = w / 2 - inset, h / 2 - inset
    r = max(0.0, min(r - inset, hw, hh))
    qx = np.abs(xx - w / 2) - (hw - r)
    qy = np.abs(yy - h / 2) - (hh - r)
    d = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r
    return np.clip(0.5 - d, 0, 1).astype(np.float32)


def _radius(style: str, w: int, h: int) -> float:
    return min(w, h) / 2 if style == "circle" else RADIUS * w


def shape_alpha(style: str, w: int, h: int, matte: np.ndarray | None = None) -> np.ndarray:
    """The overlay's coverage at w x h: the rounded rectangle or circle, or for ``cutout`` the matte (body carried to
    the bottom edge, so the person never floats)."""
    if style == "cutout":
        if matte is None:
            raise ValueError("the cutout style needs the matte's alpha")
        a = np.clip(np.asarray(matte, np.float32), 0, 1).copy()
        band = max(2, h // 60)
        a[-band:, :] = np.maximum(a[-band:, :], a[-band - 1, :])
        return a
    return _rrect(w, h, _radius(style, w, h))


def ring_alpha(style: str, w: int, h: int, W: int) -> np.ndarray | None:
    """The faint white inset ring of the box styles (``RING_PX`` at 1080p, scaled with the frame width); None for the
    cut-out."""
    if style == "cutout":
        return None
    px = RING_PX * W / 1920
    r = _radius(style, w, h)
    return ((_rrect(w, h, r) - _rrect(w, h, r, inset=px)) * RING_ALPHA).astype(np.float32)


def _resize(a: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    from PIL import Image  # noqa: PLC0415

    if (a.shape[1], a.shape[0]) == size:
        return a
    if a.ndim == 2:
        return np.asarray(Image.fromarray(a.astype(np.float32), "F").resize(size, Image.BILINEAR), np.float32)
    chans = [np.asarray(Image.fromarray(a[..., c].astype(np.float32), "F").resize(size, Image.BILINEAR)) for c in range(3)]
    return np.stack(chans, -1).astype(np.float32)


def _shadow(A: np.ndarray, W: int) -> np.ndarray:
    """Two-layer soft shadow from a coverage map: a wide soft lift and a tight contact shadow, both offset downwards.
    Blurred at half resolution (the blur dominates the cost; a soft shadow loses nothing)."""
    from scipy.ndimage import gaussian_filter, shift  # noqa: PLC0415

    S = W / 1920
    h, w = A.shape
    small = _resize(A, (max(1, w // 2), max(1, h // 2)))
    wide = gaussian_filter(shift(small, (3 * S, 0), order=1), 11 * S, truncate=3.0) * SHADOW
    tight = gaussian_filter(shift(small, (1 * S, 0), order=1), 2 * S, truncate=3.0) * SHADOW * 0.5
    sh = 1 - (1 - np.clip(wide, 0, 1)) * (1 - np.clip(tight, 0, 1))
    return _resize(sh.astype(np.float32), (w, h))


class Styler:
    """Renders one span's frames: an RGBA canvas (the registered box) with the overlay at ``at``. The box styles'
    shape, ring and full-visibility shadow are made once."""

    def __init__(
        self, style: str, size: tuple[int, int], canvas: tuple[int, int], at: tuple[int, int], W: int, shadow: bool = True
    ):
        if style not in STYLES:
            raise ValueError(f"unknown camera overlay style {style!r}")
        self.style, self.size, self.canvas, self.at, self.W, self.shadow = style, size, canvas, at, W, shadow
        w, h = size
        self.shape = None if style == "cutout" else shape_alpha(style, w, h)
        self.ring = ring_alpha(style, w, h, W)
        self._full: tuple[np.ndarray, np.ndarray] | None = None  # (A, shadow) at vis 1, box styles

    def frame(
        self,
        cam: np.ndarray,
        vis: float = 1.0,
        matte: np.ndarray | None = None,
        scale: float = 1.0,
        at: tuple[float, float] | None = None,
    ) -> np.ndarray:
        cw, ch = self.canvas
        out = np.zeros((ch, cw, 4), np.uint8)
        if vis <= 0.002:
            return out
        w, h = self.size
        if cam.shape[:2] != (h, w):
            raise ValueError(f"camera frame is {cam.shape[1]}x{cam.shape[0]}, the overlay is {w}x{h}")
        img = cam.astype(np.float32)
        a = self.shape if self.shape is not None else shape_alpha("cutout", w, h, matte)
        ring = self.ring
        x, y = (float(v) for v in (at or self.at))
        draw_scale = max(0.01, float(scale))
        if self.style == "cutout":
            y += (1 - vis) * (h * 1.06 + 40 * self.W / 1920)  # sinks below the bottom edge
        elif vis < 1:  # box styles: 92 -> 100 % about the centre, fading in
            draw_scale *= POP_SCALE + (1 - POP_SCALE) * vis
        if abs(draw_scale - 1.0) > 1e-6:
            nw, nh = max(1, round(w * draw_scale)), max(1, round(h * draw_scale))
            x += (w - nw) / 2
            y += (h - nh) / 2
            img, a = _resize(img, (nw, nh)), _resize(a, (nw, nh))
            ring = _resize(ring, (nw, nh)) if ring is not None else None
        if self.style != "cutout" and vis < 1:
            a = a * vis
            if ring is not None:
                ring = ring * vis
        if ring is not None:
            img = img * (1 - ring[..., None]) + 255 * ring[..., None]
        xi, yi = int(round(x)), int(round(y))
        A = np.zeros((ch, cw), np.float32)
        col = np.zeros((ch, cw, 3), np.float32)
        hh, ww = a.shape
        x0, y0, x1, y1 = max(0, xi), max(0, yi), min(cw, xi + ww), min(ch, yi + hh)
        if x1 > x0 and y1 > y0:
            A[y0:y1, x0:x1] = a[y0 - yi : y1 - yi, x0 - xi : x1 - xi]
            col[y0:y1, x0:x1] = img[y0 - yi : y1 - yi, x0 - xi : x1 - xi]
        if self.shadow:
            fixed_at = at is None or all(abs(float(v) - float(base)) <= 1e-6 for v, base in zip(at, self.at, strict=True))
            if self.shape is not None and vis >= 1 and abs(draw_scale - 1.0) <= 1e-6 and fixed_at:
                if self._full is None:
                    self._full = (A, _shadow(A, self.W))
                sh = self._full[1]
            else:
                sh = _shadow(A, self.W)
            Ao = A + sh * (1 - A)
        else:
            Ao = A
        col = col * (A / np.maximum(Ao, 1e-4))[..., None]  # straight alpha: the picture over a black shadow
        out[..., :3] = np.clip(col + 0.5, 0, 255).astype(np.uint8)
        out[..., 3] = np.clip(Ao * 255 + 0.5, 0, 255).astype(np.uint8)
        return out


def render_frame(
    cam: np.ndarray,
    style: str,
    canvas: tuple[int, int],
    at: tuple[int, int],
    W: int,
    vis: float = 1.0,
    matte: np.ndarray | None = None,
    shadow: bool = True,
) -> np.ndarray:
    """One RGBA frame (straight alpha, ``canvas`` w x h) with the overlay-sized camera picture ``cam`` drawn at ``at``
    in ``style``; ``W`` is the output frame width (ring and shadow scale with it)."""
    return Styler(style, (cam.shape[1], cam.shape[0]), canvas, at, W, shadow).frame(cam, vis, matte)


# ------------------------------------------------------------------------------------------------- clips
def _decode(src: dict, crop: Sequence[int], size: tuple[int, int], fps: float, pix: str) -> Iterator[np.ndarray]:
    """``src["frames"]`` frames of ``src["path"]`` from frame ``src["f0"]`` on the file conformed to ``fps`` (render's
    grid, as `rushes.engines.matte.decode_range`), cropped to ``crop`` and scaled to ``size``: RGB uint8 (``rgb24``,
    converted with ``src["matrix"]``/``src["range"]``) or alpha float 0..1 (``gray16le``). ``hold`` repeats the one
    selected frame for the requested count."""
    if src.get("hold"):
        one = {**src, "frames": 1}
        one.pop("hold")
        frame = next(_decode(one, crop, size, fps, pix))
        for _ in range(int(src["frames"])):
            yield frame
        return

    from ..engines.matte import PREROLL_S, TAIL_CLONE  # noqa: PLC0415
    from ..media import cfr_filter  # noqa: PLC0415
    from .skin import SWS_FLAGS  # noqa: PLC0415

    f0, n = int(src["f0"]), int(src["frames"])
    tail_clone = max(0, int(src.get("tail_clone", TAIL_CLONE)))
    w, h = size
    cx, cy, cw, chh = (int(v) for v in crop)
    ss = max(0.0, f0 / fps - PREROLL_S)
    seek = ["-ss", f"{ss:.6f}"] if ss > 0 else []
    vf = f"setpts=PTS+{ss:.6f}/TB," if ss > 0 else ""
    vf += f"{cfr_filter(fps)},tpad=stop_mode=clone:stop={tail_clone},trim=start_pts={f0}:end_pts={f0 + n},setpts=PTS-STARTPTS,"
    vf += f"crop={cw}:{chh}:{cx}:{cy},"
    if pix == "rgb24":
        m, r = src.get("matrix") or "bt709", src.get("range") or "tv"
        vf += f"scale={w}:{h}:in_color_matrix={m}:in_range={r}:flags=area+{SWS_FLAGS},format=rgb24"
        nbytes, dt, shape = w * h * 3, np.uint8, (h, w, 3)
    else:
        vf += f"scale={w}:{h}:flags=area,format=gray16le"
        nbytes, dt, shape = w * h * 2, np.dtype("<u2"), (h, w)
    cmd = ["ffmpeg", "-v", "error", "-nostdin", *seek, "-i", str(src["path"]), "-map", "0:v:0", "-an", "-vf", vf]
    cmd += ["-fps_mode", "passthrough", "-frames:v", str(n), "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdout is not None
    last = None
    k = 0
    try:
        while k < n:
            buf = proc.stdout.read(nbytes)
            if len(buf) < nbytes:
                break
            a = np.frombuffer(buf, dt).reshape(shape)
            last = a if pix == "rgb24" else a.astype(np.float32) / 65535
            k += 1
            yield last
    finally:
        proc.stdout.close()
        if proc.poll() is None:
            proc.kill()
        proc.wait()
    while k < n:  # a short source (rush end): hold its last frame, or nothing at all
        k += 1
        yield last if last is not None else (np.zeros(shape, np.uint8) if pix == "rgb24" else np.zeros(shape, np.float32))


DISSOLVE_FRAMES = 2  # the cut cover's length (rushes.picture.moves.DISSOLVE_FRAMES)


def _mix(a: np.ndarray, b: np.ndarray, wa: float) -> np.ndarray:
    """``wa`` of ``a`` and the rest of ``b``: RGB frames plainly, straight-alpha RGBA frames as premultiplied colour (so a
    silhouette and its shadow mix like the picture, and a clear pixel does not darken the colour)."""
    x, y = a.astype(np.float32), b.astype(np.float32)
    if x.shape[-1] != 4:
        return np.rint(x * wa + y * (1 - wa)).astype(np.uint8)
    pa, pb = x[..., 3:] / 255, y[..., 3:] / 255
    alpha = pa * wa + pb * (1 - wa)
    col = (x[..., :3] * pa * wa + y[..., :3] * pb * (1 - wa)) / np.maximum(alpha, 1e-6)
    out = np.empty(x.shape, np.uint8)
    out[..., :3] = np.clip(np.rint(col), 0, 255)
    out[..., 3:] = np.rint(alpha * 255)
    return out


def dissolve_joins(streams: Iterable[tuple[Iterator[np.ndarray], bool]]) -> Iterator[np.ndarray]:
    """The frames (RGB, or the styled RGBA frames of a card) of consecutive ``(frames, dissolve)`` runs as one stream;
    where ``dissolve`` is set the last frame of the run before and the first of this one are mixed 2/3 + 1/3 and
    1/3 + 2/3 (the base picture's cut cover), so no frame is added or lost."""
    held = None
    for frames, flag in streams:
        first = True
        for f in frames:
            if first and flag and held is not None:
                yield _mix(held, f, 2 / 3)
                held = _mix(held, f, 1 / 3)
            else:
                if held is not None:
                    yield held
                held = f
            first = False
    if held is not None:
        yield held


def render_run(run: dict, cfg: dict, dst: Path) -> None:
    """Write one span as an alpha clip: ProRes 4444 (10-bit 4:4:4 with a 16-bit alpha plane, BT.709 tagged) with
    exactly ``sum(source frames)`` frames at ``run["fps"]``, the size of the registered box.

    ``run``: ``style``; ``size`` [W, H] of the output frame; ``fps``; ``box`` [x, y, w, h] (output px, the clip's
    extent); ``overlay`` [x, y, w, h] (the camera picture inside the box); ``crop`` [x, y, w, h] (camera px);
    ``sources`` [{path, f0, frames, matrix?, range?, alpha?, alpha_f0?, dissolve?}] in output order (``alpha``: the matte file
    for the cut-out, read from its frame ``alpha_f0``, default 0; ``dissolve``: a cut cover, the join with the source before is mixed); ``enter`` / ``exit`` (pop in / out). ``cfg``: ``morph_s``, ``shadow``."""
    from ..media import count_frames, fps_rational  # noqa: PLC0415

    W = int(run["size"][0])
    fps = float(run["fps"])
    _, _, bw, bh = (int(v) for v in run["box"])
    ox, oy, ow, oh = (int(v) for v in run["overlay"])
    style = run["style"]
    n = sum(int(s["frames"]) for s in run["sources"])
    styler = Styler(style, (ow, oh), (bw, bh), (ox, oy), W, bool(cfg.get("shadow", True)))
    r = fps_rational(fps)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.part{dst.suffix}")
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{bw}x{bh}"]
    cmd += ["-framerate", f"{r.numerator}/{r.denominator}", "-i", "-"]
    cmd += ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuva444p10le", "-c:v", "prores_ks", "-profile:v", "4444"]
    cmd += ["-alpha_bits", "16", "-vendor", "apl0", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
    cmd += ["-color_range", "tv", "-an", str(tmp)]
    enc = Pipe(cmd, stdin=True)  # stderr to a file: it can never fill a pipe and stall the stream
    assert enc.stdin is not None
    dur, k = n / fps, 0
    try:
        starts, at = [], 0
        for src in run["sources"]:
            starts.append(at)
            at += int(src["frames"])
        morph = float(cfg.get("morph_s", 0.35))

        def styled(src: dict, base: int) -> Iterator[np.ndarray]:
            """The source's frames drawn in the style (pop-in by the span's frame number), RGBA."""
            mattes = None
            if style == "cutout":
                alpha = {"path": src["alpha"], "f0": int(src.get("alpha_f0", 0)), "frames": src["frames"]}
                mattes = _decode(alpha, run["crop"], (ow, oh), fps, "gray16le")
            for j, cam in enumerate(_decode(src, run["crop"], (ow, oh), fps, "rgb24")):
                vis = visibility((base + j) / fps, dur, bool(run.get("enter")), bool(run.get("exit")), morph)
                at = None
                if move := run.get("move"):
                    move_frames = max(2, int(move["frames"]))
                    q = _ease(min(1.0, (base + j) / move_frames))
                    at = tuple(float(a) + q * (float(b) - float(a)) for a, b in zip(move["from"], move["to"], strict=True))
                yield styler.frame(cam, vis, next(mattes) if mattes is not None else None, at=at)

        # a covered cut is dissolved on the styled RGBA frames, so the silhouette and shadow mix with the picture
        for fr in dissolve_joins((styled(src, base), bool(src.get("dissolve"))) for src, base in zip(run["sources"], starts)):
            enc.stdin.write(fr.tobytes())
            k += 1
    except BaseException:
        enc.abort()
        tmp.unlink(missing_ok=True)
        raise
    code, err = enc.finish()
    if code != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"camera overlay encode failed: {err[-500:]}")
    got = count_frames(tmp)
    if got != n:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"camera overlay clip has {got} frames, the span needs {n}")
    tmp.replace(dst)


def score_region(x: int, y: int, w: int, h: int, W: int, H: int) -> tuple[float, float, float, float]:
    """The screen area a corner is scored on: the overlay plus 8 % of its width round it, normalised to the frame."""
    p = 0.08 * w
    x0, y0 = max(0.0, x - p), max(0.0, y - p)
    x1, y1 = min(float(W), x + w + p), min(float(H), y + h + p)
    return x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H


# ------------------------------------------------------------------------------------------------- the face morph
def _lerp(a: Sequence[float], b: Sequence[float], e: float) -> list[float]:
    return [float(x) + (float(y) - float(x)) * e for x, y in zip(a, b)]


def morph_frame(cam: np.ndarray, e: float, full_crop: Sequence[int], size: tuple[int, int], card: dict | None) -> np.ndarray:
    """One RGBA frame (straight alpha, the full ``size``) of the card -> full-frame morph at progress ``e`` (0 = the
    card, 1 = the full-frame face). ``cam`` is the whole camera picture (RGB); ``full_crop`` the full-frame face's
    camera crop; ``card`` ``{style, crop, rect}`` (camera px and output px) or None: then the full-frame face simply
    fades in (alpha ``e``). The card's corner radius, ring and shadow fade out as it grows."""
    W, H = size
    out = np.zeros((H, W, 4), np.uint8)
    if card is None or card.get("style") == "cutout":
        x, y, w, h = (int(v) for v in full_crop)
        img = _resize(cam[y : y + h, x : x + w].astype(np.float32), (W, H))
        out[..., :3] = np.clip(img + 0.5, 0, 255).astype(np.uint8)
        out[..., 3] = int(round(255 * min(1.0, max(0.0, e))))
        return out
    ch_, cw_ = cam.shape[:2]
    cx, cy, cw, chh = _lerp(card["crop"], full_crop, e)
    x0, y0 = max(0, int(round(cx))), max(0, int(round(cy)))
    x1, y1 = min(cw_, int(round(cx + cw))), min(ch_, int(round(cy + chh)))
    dx, dy, dw, dh = _lerp(card["rect"], (0, 0, W, H), e)
    dwi, dhi = max(2, int(round(dw))), max(2, int(round(dh)))
    img = _resize(cam[y0:y1, x0:x1].astype(np.float32), (dwi, dhi))
    r0 = _radius(card["style"], int(card["rect"][2]), int(card["rect"][3]))
    a = _rrect(dwi, dhi, r0 * (1 - e))
    ring = ring_alpha("rounded", dwi, dhi, W)
    if ring is not None:
        ring = ring * (1 - e)
        img = img * (1 - ring[..., None]) + 255 * ring[..., None]
    xi, yi = int(round(dx)), int(round(dy))
    A = np.zeros((H, W), np.float32)
    col = np.zeros((H, W, 3), np.float32)
    X0, Y0, X1, Y1 = max(0, xi), max(0, yi), min(W, xi + dwi), min(H, yi + dhi)
    A[Y0:Y1, X0:X1] = a[Y0 - yi : Y1 - yi, X0 - xi : X1 - xi]
    col[Y0:Y1, X0:X1] = img[Y0 - yi : Y1 - yi, X0 - xi : X1 - xi]
    if card.get("shadow", True) and e < 0.98:
        sh = _shadow(A, W) * (1 - e)
        Ao = A + sh * (1 - A)
    else:
        Ao = A
    col = col * (A / np.maximum(Ao, 1e-4))[..., None]
    out[..., :3] = np.clip(col + 0.5, 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(Ao * 255 + 0.5, 0, 255).astype(np.uint8)
    return out


def morph_progress(k: int, n: int, direction: str) -> float:
    """Eased progress of frame ``k`` of an ``n``-frame morph: rising for ``in`` (the card grows), falling for ``out``;
    never exactly 0 or 1, so the frames next to it (the card, the full-frame clip) are not repeated."""
    x = (k + 1) / (n + 1)
    return _ease(x if direction == "in" else 1 - x)


def render_morph(run: dict, dst: Path) -> None:
    """Write one card <-> full-frame morph as an alpha clip (ProRes 4444, the full frame, exactly ``run["frames"]``).

    ``run``: ``size`` [W, H]; ``fps``; ``frames``; ``direction`` (``in``: card -> face, ``out``: face -> card);
    ``sources`` (camera ``{path, f0, frames, matrix?, range?, hold?}`` in output order); ``cam_size`` [w, h];
    ``full_crop`` [x, y, w, h] (camera px); ``card`` ``{style, crop, rect, shadow}`` or None (a fade)."""
    from ..media import count_frames, fps_rational  # noqa: PLC0415

    W, H = (int(v) for v in run["size"])
    fps, n = float(run["fps"]), int(run["frames"])
    sw, sh = (int(v) for v in run["cam_size"])
    r = fps_rational(fps)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.part{dst.suffix}")
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}"]
    cmd += ["-framerate", f"{r.numerator}/{r.denominator}", "-i", "-"]
    cmd += ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuva444p10le", "-c:v", "prores_ks", "-profile:v", "4444"]
    cmd += ["-alpha_bits", "16", "-vendor", "apl0", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
    cmd += ["-color_range", "tv", "-an", str(tmp)]
    enc = Pipe(cmd, stdin=True)
    assert enc.stdin is not None
    k = 0
    try:
        for src in run["sources"]:
            for cam in _decode(src, (0, 0, sw, sh), (sw, sh), fps, "rgb24"):
                e = morph_progress(k, n, run["direction"])
                enc.stdin.write(morph_frame(cam, e, run["full_crop"], (W, H), run.get("card")).tobytes())
                k += 1
    except BaseException:
        enc.abort()
        tmp.unlink(missing_ok=True)
        raise
    code, err = enc.finish()
    if code != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"face morph encode failed: {err[-500:]}")
    got = count_frames(tmp)
    if got != n:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"face morph clip has {got} frames, it needs {n}")
    tmp.replace(dst)
