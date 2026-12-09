"""Where things go in a 9:16 Short: the platform safe zones, the caption band and the long-form overlays re-placed.

Long-form overlays (camera card, lower thirds, callouts) are placed for 16:9. A face-centred 9:16 crop would cut most of
them in half or drop them, so the Short re-places each one instead of cropping it:

- **Size.** Scaled like the picture (the crop is full height, so by ``H / H_master``), then capped: a camera card at
  ``CAMERA_MAX_W`` of the width, anything else at the safe width, and never taller than the room above the captions.
- **Side.** It keeps its side (its centre left or right of the master's middle), pinned to that edge of the safe box.
- **Band.** An overlay from the master's top half goes under the top safe zone, one from the bottom half sits just above
  the caption band; overlays shown at the same time in one band stack instead of overlapping (when there is room).

All in pixels of the Short. Pure functions; the render composites at these boxes.
"""

from __future__ import annotations

CAMERA_MAX_W = 0.45  # share of the Short's width a re-placed camera card may take
GAP = 16  # px between stacked overlays and above the caption band
MIN_H = 40  # px: below this a stacked overlay goes back to the band edge rather than shrink further
REF_W, REF_H = 1080, 1920  # platform safe zones are stated at this size


def safe_box(W: int, H: int, platforms: list[dict], margin: float = 0.05) -> tuple[int, int, int, int]:
    """``(x0, y0, x1, y1)`` in pixels clear of every vertical (9:16) platform's UI: ``safe_bottom_px``,
    ``safe_right_px`` and ``safe_top_px`` (stated at 1080x1920, scaled to ``W x H``), and ``margin`` of the width on
    every side."""
    m = round(margin * W)
    bottom = right = top = 0.0
    for p in platforms:
        if p.get("aspect") != "9:16":
            continue
        bottom = max(bottom, float(p.get("safe_bottom_px") or 0) * H / REF_H)
        right = max(right, float(p.get("safe_right_px") or 0) * W / REF_W)
        top = max(top, float(p.get("safe_top_px") or 0) * H / REF_H)
    return m, max(m, round(top)), W - max(m, round(right)), H - max(m, round(bottom))


def caption_band(safe: tuple[int, int, int, int], W: int, H: int, size: float, lines: int) -> dict:
    """The caption block: ``baseline`` (bottom, a share of H, for ASS ``\\an2``) on the safe box's bottom, ``top`` (px,
    the block's top with a little line spacing), ``cx`` (px, the centre of the safe width) and ``max_w`` (px)."""
    x0, y0, x1, y1 = safe
    fs = H * size
    top = round(y1 - lines * fs * 1.25)
    return {"baseline": y1 / H, "top": max(y0, top), "cx": (x0 + x1) // 2, "max_w": x1 - x0, "font_px": round(fs)}


def _even(v: float) -> int:
    return max(2, int(v) // 2 * 2)


def place_overlays(
    overlays: list[dict], master: tuple[int, int], W: int, H: int, safe: tuple[int, int, int, int], band_top: int
) -> list[dict]:
    """Each long-form overlay (``box`` normalised to the master, ``out0``/``out1``, ``kind``) re-placed in the Short:
    the input dicts plus ``px`` ``(x, y, w, h)``, in input order."""
    MW, MH = master
    x0, y0, x1, y1 = safe
    sw = x1 - x0
    floor = min(band_top - GAP, y1)
    room = max(MIN_H, floor - y0)
    scale = H / MH
    placed: list[dict] = []
    for o in overlays:
        b = o.get("box") or {"x": 0, "y": 0, "w": 1, "h": 1}
        bx, by, bw0, bh0 = (float(b[k]) for k in ("x", "y", "w", "h"))
        bw, bh = bw0 * MW * scale, bh0 * MH * scale
        cap = CAMERA_MAX_W * W if str(o.get("kind")) == "camera" else sw
        f = min(1.0, cap / bw, sw / bw, room / bh)
        top = by + bh0 / 2 < 0.5
        t0, t1 = float(o.get("out0", 0)), float(o.get("out1", 0))
        same = [p for p in placed if p["_top"] == top and p["out0"] < t1 and t0 < p["out1"]]
        if top:
            edge = max([y0, *[p["px"][1] + p["px"][3] + GAP for p in same]])
            free = floor - edge
        else:
            edge = min([floor, *[p["px"][1] - GAP for p in same]])
            free = edge - y0
        if free < MIN_H:  # no room to stack: back to the band edge (overlap rather than shrink to nothing)
            edge, free = (y0, room) if top else (floor, room)
        f = min(f, free / bh)
        w, h = min(_even(bw * f), sw // 2 * 2), min(_even(bh * f), max(2, free) // 2 * 2)
        left = bx + bw0 / 2 < 0.5
        x = x0 if left else x1 - w
        y = edge if top else edge - h
        y = min(max(y, y0), floor - h)
        placed.append({**o, "px": (int(x), int(y), int(w), int(h)), "_top": top})
    for p in placed:
        p.pop("_top")
    return placed
