"""Caption placement (DESIGN 10.14): per cue, the first baseline whose box is clear of faces, overlays and busy UI.

All times are output time and all boxes are normalised ``(x, y, w, h)`` of the frame. Candidates are the default
baseline (``captions.position``) then ``captions.candidates``. A candidate is *clear* when its box misses every face
sample and every registered overlay (``rushes.overlays``) active during the cue. Among clear candidates the first one
not sitting on busy UI wins (the busy rule is for screen content: it is skipped while a face is on screen); if every
clear candidate is busy the first clear one is used, because overlays and faces matter more than a busy backdrop. With
no clear candidate the least-overlapping one is chosen and the cue carries a ``warning`` for qa. A bright background
behind the glyphs (mean luma above ``captions.halo_above``) selects the ``halo`` style (soft dark glow, never a box).

``activity(t0, t1, box)`` returns ``{"busy": edge share 0..1, "luma": mean luma 0..255 or None}`` for the region of
the base picture; ``None`` means no picture information (no busy or halo decisions).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

CHAR_W = 0.58  # average glyph advance as a share of the font size (a wide sans)
WIDTH_MARGIN = 1.08  # safety margin on the estimated text width (real glyph advances vary by font)
BOLD_W = 1.14  # a bold weight's advance over the regular one (DejaVu Sans Bold / Book, measured on running text)
LINE_H = 1.2  # line pitch as a share of the font size
DESCENT = 0.22  # below the baseline, as a share of the font size
SOFT_BLUR = 0.04  # plain outline/shadow blur, as a share of the font size (captions.build_subs)
HALO_OUTLINE = 0.2  # bright-background glow outline, as a share of the font size
HALO_BLUR = 0.15  # bright-background glow blur, as a share of the font size
BOX_PAD = 0.22  # libass BorderStyle 3 padding, as a share of the font size
FACE_PAD = 0.01  # a face box is grown by this much of the frame on every side
FACE_SLACK = 0.25  # a face sample counts for a cue within this many seconds of it
EPS = 1e-9
SIDE = 0.05  # a cue shifted sideways keeps this much of the frame width clear at the edge
GAP = 0.01  # and this much between it and the overlay it steps around
NARROW = (0.8, 0.65, 0.5)  # a pinned cue that cannot step aside rewraps at these shares of its longest row
EDGE_STRONG = 32  # gradient magnitude (0..255) that counts as an edge pixel in the busy-UI measure

Box = tuple[float, float, float, float]


def _lines(cue: dict) -> list[str]:
    if cue.get("lines"):
        return [str(x) for x in cue["lines"]]
    return str(cue.get("text", "")).split("\n")


def cue_box(cue: dict, baseline: float, cfg: dict, W: int, H: int, cx: float = 0.5) -> Box:
    """Rendered box of ``cue`` with its last baseline at ``baseline`` (share of frame height), centred on ``cx`` (share
    of the frame width; the middle by default). It includes the largest outline, shadow, blur, halo or box padding that
    the configured ASS styles can draw."""
    fs = float(cfg["size"])  # share of H
    lines = _lines(cue)
    cw = CHAR_W * (BOLD_W if cfg.get("bold") else 1.0)
    w = min(0.98, max(len(x) for x in lines) * fs * cw * WIDTH_MARGIN * H / W) if lines else 0.0
    top = baseline - (len(lines) - 1) * fs * LINE_H - fs
    bottom = baseline + fs * DESCENT
    if float(cfg.get("box", 0.0) or 0.0) > 0:
        effect = BOX_PAD
    else:
        plain = max(float(cfg.get("outline", 0.0)), float(cfg.get("shadow", 0.0))) + SOFT_BLUR
        effect = max(plain, HALO_OUTLINE + HALO_BLUR)
    py, px = fs * effect, fs * effect * H / W
    x0, x1 = max(0.0, cx - w / 2 - px), min(1.0, cx + w / 2 + px)
    y0, y1 = max(0.0, top - py), min(1.0, bottom + py)
    return (round(x0, 6), round(y0, 6), round(x1 - x0, 6), round(y1 - y0, 6))


def intersection(a: Box, b: Box) -> float:
    return max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])) * max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))


def _face_boxes(faces: dict | None, t0: float, t1: float) -> list[Box]:
    out = []
    for s in (faces or {}).get("samples") or []:
        b = s.get("box")
        if b and t0 - FACE_SLACK <= float(s["t"]) <= t1 + FACE_SLACK:
            x, y, w, h = (float(v) for v in b[:4])
            x0, y0 = max(0.0, x - FACE_PAD), max(0.0, y - FACE_PAD)
            out.append((x0, y0, min(1.0, x + w + FACE_PAD) - x0, min(1.0, y + h + FACE_PAD) - y0))
    return out


def _overlay_boxes(overlays: list[dict], t0: float, t1: float) -> list[Box]:
    return [
        (o["box"]["x"], o["box"]["y"], o["box"]["w"], o["box"]["h"])
        for o in overlays
        if o.get("box") and float(o["out0"]) < t1 and t0 < float(o["out1"])
    ]


def _shifts(box: Box, hits: list[Box]) -> list[float]:
    """Centres that move ``box`` sideways clear of each box in ``hits`` (left or right of it), inside the side
    margins, nearest the middle first."""
    w = box[2]
    xs = set()
    for b in hits:
        xs.add(round(b[0] - GAP - w / 2, 6))
        xs.add(round(b[0] + b[2] + GAP + w / 2, 6))
    return sorted((x for x in xs if x - w / 2 >= SIDE - EPS and x + w / 2 <= 1 - SIDE + EPS), key=lambda x: abs(x - 0.5))


def _pinned(c: dict, ci: int, base: float, ov_boxes: list[Box], face_boxes: list[Box], cfg, W, H, rewrap) -> dict:  # noqa: ANN001
    """A cue over a B-roll span: the bottom baseline only (the picture is the content). Centred if clear, else stepped
    sideways, else rewrapped narrower (``rewrap``) and centred or stepped. Clear of overlays and of the A-roll face
    still showing through a crossfade first; failing that, clear of overlays alone (a qa gate, so it ranks above the
    face; with a warning); else centred with a warning."""
    t0, t1 = float(c["t0"]), float(c["t1"])
    layouts = [(None, c)]
    if rewrap is not None:
        longest = max((len(x) for x in _lines(c)), default=0)
        for f in NARROW:
            m = max(1, int(longest * f))
            lines = rewrap(ci, m)
            if len(lines) <= max(1, int(cfg.get("lines", 1))) + 1:
                layouts.append((m, {**c, "lines": list(lines)}))
    for blockers, note in ((ov_boxes + face_boxes, None), (ov_boxes, "the face")):
        if note and not face_boxes:
            break
        hit = lambda box: sum(intersection(box, b) for b in blockers)  # noqa: E731,B023
        for m, cc in layouts:
            box = cue_box(cc, base, cfg, W, H)
            xs = [0.5] + (_shifts(box, [b for b in blockers if intersection(box, b) > EPS]) if hit(box) > EPS else [])
            for x in xs:
                bx = cue_box(cc, base, cfg, W, H, x)
                if hit(bx) <= EPS:
                    d = {"baseline": base, "box": bx, "cx": x}
                    if m is not None:
                        d |= {"wrap": m, "lines": cc["lines"]}
                    if note:
                        d["warning"] = (
                            f"no clear caption position at {t0:.2f}-{t1:.2f} s over a B-roll span: clear of the "
                            "overlays, over the face showing through the crossfade"
                        )
                    return d
    box = cue_box(c, base, cfg, W, H)
    area = max(box[2] * box[3], EPS)
    ov = sum(intersection(box, b) for b in ov_boxes)
    return {
        "baseline": base,
        "box": box,
        "cx": 0.5,
        "warning": f"no clear caption position at {t0:.2f}-{t1:.2f} s over a B-roll span: kept at the bottom, "
        f"{ov / area:.0%} of the caption box over an overlay",
    }


def place_cues(
    cues: list[dict],
    faces: dict | None,
    overlays: list[dict],
    activity: Callable | None,
    cfg: dict,
    W: int,
    H: int,
    pinned: list[tuple[float, float]] | None = None,
    rewrap: Callable[[int, int], list[str]] | None = None,
) -> list[dict]:
    """Copies of ``cues`` (``t0``, ``t1``, ``text`` or ``lines``) with ``baseline`` (share of H), ``cx`` (centre, share
    of W), ``style`` (``plain`` or ``halo``), ``box`` and, when nothing was clear, ``warning``. ``place = "off"`` keeps
    the fixed position.

    ``pinned``: output intervals (B-roll spans) where the picture is the content: a cue touching one keeps the
    default (bottom) baseline and steps sideways around overlays, or rewraps narrower via ``rewrap(cue index,
    max_chars) -> lines`` (then ``wrap`` and ``lines`` are set), never moving up over the visual."""
    default = float(cfg["position"])
    cands = [default] + [float(c) for c in cfg.get("candidates") or [] if float(c) != default]
    auto = str(cfg.get("place", "auto")) == "auto"
    busy_max, halo_above = float(cfg.get("busy", 0.06)), float(cfg.get("halo_above", 150))
    out = []
    for ci, c in enumerate(cues):
        t0, t1 = float(c["t0"]), float(c["t1"])
        ov_boxes, face_boxes = _overlay_boxes(overlays, t0, t1), _face_boxes(faces, t0, t1)
        if auto and any(a < t1 and t0 < b for a, b in pinned or []):
            p = _pinned(c, ci, default, ov_boxes, face_boxes, cfg, W, H, rewrap)
            info = activity(t0, t1, p["box"]) if activity is not None else {}
            luma = info.get("luma")
            d = dict(c) | p
            d |= {"luma": luma, "style": "halo" if luma is not None and luma > halo_above else "plain", "pinned": True}
            out.append(d)
            continue
        has_face = bool(face_boxes)
        rows = []
        for base in cands if auto else cands[:1]:
            box = cue_box(c, base, cfg, W, H)
            area = max(box[2] * box[3], EPS)
            ov_hit = sum(intersection(box, b) for b in ov_boxes) / area
            face_hit = sum(intersection(box, b) for b in face_boxes) / area
            info = activity(t0, t1, box) if activity is not None else {}
            busy = float(info.get("busy") or 0.0)
            rows.append((base, box, ov_hit + face_hit, busy, info.get("luma"), ov_hit, face_hit))
        warning = None
        if not auto:
            pick = rows[0]
        else:
            clear = [r for r in rows if r[2] <= EPS]
            calm = [r for r in clear if has_face or r[3] <= busy_max]
            if calm:
                pick = calm[0]
            elif clear:
                pick = clear[0]
            else:
                # an overlay hit (a qa gate: overlay_captions) ranks strictly above a face hit; then least face
                # overlap, then the calmer picture; ties keep candidate order
                pick = min(rows, key=lambda r: (r[5] > EPS, r[5], r[6], r[3]))
                what = "an overlay" if pick[5] > EPS else "the face"
                warning = (
                    f"no clear caption position at {t0:.2f}-{t1:.2f} s: least overlap {pick[2]:.0%} of the caption box ({what})"
                )
        base, box, hit, busy, luma = pick[:5]
        d = dict(c)
        d.update(
            {
                "baseline": base,
                "cx": 0.5,
                "box": box,
                "luma": luma,
                "style": "halo" if luma is not None and luma > halo_above else "plain",
            }
        )
        if warning:
            d["warning"] = warning
        out.append(d)
    return out


# ------------------------------------------------------------------------------------------------ picture probe
def region_stats(gray: np.ndarray, box: Box) -> dict:
    """``busy`` (share of strong-edge pixels, the busy-UI measure) and ``luma`` (mean, 0..255) of a box in a gray frame."""
    h, w = gray.shape
    x0, x1 = int(box[0] * w), max(int(box[0] * w) + 1, int(np.ceil((box[0] + box[2]) * w)))
    y0, y1 = int(box[1] * h), max(int(box[1] * h) + 1, int(np.ceil((box[1] + box[3]) * h)))
    reg = gray[y0:y1, x0:x1].astype(np.int16)
    if reg.size == 0:
        return {"busy": 0.0, "luma": None}
    gx = np.abs(np.diff(reg, axis=1))[:-1] if reg.shape[0] > 1 and reg.shape[1] > 1 else np.zeros((1, 1))
    gy = np.abs(np.diff(reg, axis=0))[:, :-1] if reg.shape[0] > 1 and reg.shape[1] > 1 else np.zeros((1, 1))
    busy = float(((gx + gy) > EDGE_STRONG).mean())
    return {"busy": busy, "luma": float(reg.mean())}


def frame_activity(frames: dict[int, np.ndarray], fps: float, to_frame: Callable[[float], float | None]) -> Callable:
    """An ``activity`` callable over pre-decoded gray frames ``{sample index: frame}`` sampled at ``fps`` from the rush;
    ``to_frame(t_out)`` gives the rush time of an output instant (None when cut). The frame at the cue's middle is used."""

    def activity(t0: float, t1: float, box: Box) -> dict:
        t = to_frame((t0 + t1) / 2)
        if t is None:
            return {}
        i = int(round(t * fps))
        g = frames.get(i)
        if g is None and frames:
            g = frames[min(frames, key=lambda k: abs(k - i))]
        return region_stats(g, box) if g is not None else {}

    return activity
