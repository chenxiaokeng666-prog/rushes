"""Redaction boxes (``work/redact.json``, ``rushes.redact/1``): blur boxes the render applies, in output time.

The scan stage writes them from on-screen OCR hits and from the ``redact`` boxes of ``edits.json``. A box is stored as
normalised ``(x, y, w, h)`` of the *source* frame, with its time window already mapped through the EDL to output
seconds (a hit that spans a cut is split into one box per kept piece). The render maps the box through the picture fit
(pad, crop, blur) to the output frame and blurs it per window: downscale 24x, upscale, Gaussian, before captions, so
captions stay the last burned layer. Redaction boxes are not registered in the overlay manifest: captions may sit over
a blurred region (the blur is part of the picture, not a layer captions must avoid).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .artifacts import read_artifact

if TYPE_CHECKING:
    from .pipeline import Ctx
    from .timeline import Piece

DOWN = 24  # the region is shrunk this many times, then scaled back up: detail is gone before the Gaussian
SIGMA = 6.0
MAIN_NAMES = ("main", "primary")


def pad_box(box: dict, pad: float) -> dict:
    """Grow a normalised box by ``pad`` (a share of the frame) on every side, kept inside the frame."""
    x0, y0 = max(0.0, box["x"] - pad), max(0.0, box["y"] - pad)
    x1, y1 = min(1.0, box["x"] + box["w"] + pad), min(1.0, box["y"] + box["h"] + pad)
    return {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0}


def to_output_windows(pieces: list[Piece], s0: float, s1: float) -> list[tuple[float, float]]:
    """Source seconds ``[s0, s1)`` -> output second windows, one per kept piece it overlaps (cut parts drop out)."""
    out = []
    for p in pieces:
        a, b = max(s0, p.src0), min(s1, p.src1)
        if b > a:
            out.append((round(p.out0 + (a - p.src0), 6), round(p.out0 + (b - p.src0), 6)))
    return out


def map_box_fit(box: dict, sw: int, sh: int, w: int, h: int, fit: str) -> dict | None:
    """A box normalised to the source frame -> normalised to the ``w`` x ``h`` output after the picture fit; None when
    nothing of it remains in frame (cropped away)."""
    if not (sw > 0 and sh > 0):
        return dict(box)
    s = max(w / sw, h / sh) if fit == "crop" else min(w / sw, h / sh)
    dw, dh = sw * s, sh * s
    ox, oy = (w - dw) / 2, (h - dh) / 2
    x0, y0 = max(0.0, box["x"] * dw + ox), max(0.0, box["y"] * dh + oy)
    x1, y1 = min(float(w), (box["x"] + box["w"]) * dw + ox), min(float(h), (box["y"] + box["h"]) * dh + oy)
    if x1 - x0 <= 0 or y1 - y0 <= 0:
        return None
    return {"x": x0 / w, "y": y0 / h, "w": (x1 - x0) / w, "h": (y1 - y0) / h}


def pixel_box(box: dict, w: int, h: int) -> tuple[int, int, int, int]:
    """Normalised box -> even pixel ``(x, y, w, h)`` inside the frame (even for 4:2:0 chroma alignment)."""
    x0, y0 = int(box["x"] * w) // 2 * 2, int(box["y"] * h) // 2 * 2
    x1, y1 = -(-round((box["x"] + box["w"]) * w) // 2) * 2, -(-round((box["y"] + box["h"]) * h) // 2) * 2
    x1, y1 = min(x1, w // 2 * 2), min(y1, h // 2 * 2)
    return x0, y0, max(2, x1 - x0), max(2, y1 - y0)


def blur_filters(inp: str, out: str, box: dict, w: int, h: int, tag: str) -> list[str]:
    """Filtergraph lines blurring ``box`` of ``[inp]`` into ``[out]``: crop, downscale 24x, upscale, Gaussian, put back."""
    x, y, bw, bh = pixel_box(box, w, h)
    dw, dh = max(2, round(bw / DOWN)), max(2, round(bh / DOWN))
    return [
        f"[{inp}]split[{tag}a][{tag}b]",
        f"[{tag}b]crop={bw}:{bh}:{x}:{y},scale={dw}:{dh}:flags=area,scale={bw}:{bh}:flags=bicubic,gblur=sigma={SIGMA}[{tag}c]",
        f"[{tag}a][{tag}c]overlay={x}:{y}:format=auto[{out}]",
    ]


def load(ctx: Ctx) -> list[dict]:
    """The boxes of ``work/redact.json`` (empty when the file is missing)."""
    f = ctx.w("redact.json")
    return list(read_artifact(f, "redact").get("boxes") or []) if f.exists() else []


def as_windows(boxes: list[dict], sw: int, sh: int, w: int, h: int, fit: str) -> list[dict]:
    """Boxes -> pseudo-overlay entries (``redact-NNNN``, ``out0 < out1``, box in the output frame) for ``split_windows``
    and the compose step; boxes cropped out of frame by the fit are dropped."""
    out = []
    for i, b in enumerate(boxes):
        mapped = map_box_fit(b, sw, sh, w, h, fit)
        if mapped is None or not b["t1"] > b["t0"]:
            continue
        out.append({"id": f"redact-{i:04d}", "kind": "redact", "out0": b["t0"], "out1": b["t1"], "box": mapped, "z": -100})
    return out
