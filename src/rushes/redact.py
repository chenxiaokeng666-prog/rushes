"""Redaction boxes (``work/redact.json``, ``rushes.redact/1``): blur boxes the render applies, in output time.

The scan stage writes them from on-screen OCR hits and from the ``redact`` boxes of ``edits.json``. A box is stored as
normalised ``(x, y, w, h)`` of the *source* frame, with its time window already mapped through the EDL to output
seconds (a hit that spans a cut is split into one box per kept piece). The render blurs it on the source picture, before the picture fit (so pad, crop and the blurred-fill background
carry it), per window: downscale 24x, upscale, Gaussian, before captions, so captions stay the last burned layer.
Shorts apply the same boxes on their own frames. Redaction boxes are not registered in the overlay manifest: captions may sit over
a blurred region (the blur is part of the picture, not a layer captions must avoid).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .artifacts import read_artifact
from .contract import RushesError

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


def pixel_box(box: dict, w: int, h: int) -> tuple[int, int, int, int]:
    """Normalised box -> even pixel ``(x, y, w, h)`` kept inside the ``w`` x ``h`` frame (even for 4:2:0 chroma alignment)."""
    fw, fh = w // 2 * 2, h // 2 * 2
    if fw < 2 or fh < 2:
        raise RushesError("internal", f"redaction needs a frame of at least 2x2 pixels, got {w}x{h}")
    x0, y0 = min(int(box["x"] * w) // 2 * 2, fw - 2), min(int(box["y"] * h) // 2 * 2, fh - 2)
    x1, y1 = -(-round((box["x"] + box["w"]) * w) // 2) * 2, -(-round((box["y"] + box["h"]) * h) // 2) * 2
    return x0, y0, max(2, min(x1, fw) - x0), max(2, min(y1, fh) - y0)


def blur_filters(inp: str, out: str, box: dict, w: int, h: int, tag: str, enable: str | None = None) -> list[str]:
    """Filtergraph lines blurring ``box`` of ``[inp]`` (a ``w`` x ``h`` frame) into ``[out]``: crop, downscale 24x,
    upscale, Gaussian, put back (only where ``enable`` holds, when given)."""
    x, y, bw, bh = pixel_box(box, w, h)
    dw, dh = max(2, round(bw / DOWN)), max(2, round(bh / DOWN))
    en = f":enable='{enable}'" if enable else ""
    return [
        f"[{inp}]split[{tag}a][{tag}b]",
        f"[{tag}b]crop={bw}:{bh}:{x}:{y},scale={dw}:{dh}:flags=area,scale={bw}:{bh}:flags=bicubic,gblur=sigma={SIGMA}[{tag}c]",
        f"[{tag}a][{tag}c]overlay={x}:{y}:format=auto{en}[{out}]",
    ]


def frame_size(path) -> tuple[int, int]:
    """The size the boxes are normalised to: the source frame as ffmpeg decodes it, after its automatic rotation (the
    OCR stills and the render's decode are both rotated; ingest's stored width and height are not)."""
    from pathlib import Path  # noqa: PLC0415

    from .engines.face import display_size  # noqa: PLC0415

    return display_size(Path(path))


def load(ctx: Ctx) -> list[dict]:
    """The boxes of ``work/redact.json`` (empty when the file is missing)."""
    f = ctx.w("redact.json")
    return list(read_artifact(f, "redact").get("boxes") or []) if f.exists() else []


def as_windows(boxes: list[dict], sw: int, sh: int) -> list[dict]:
    """Boxes -> pseudo-overlay entries (``redact-NNNN``, ``out0 < out1``) for ``split_windows`` and the compose step.
    Boxes stay in source-frame coordinates: the blur runs on the source picture before the fit, so every fit (pad, crop,
    blur background) carries it. An unknown source size fails closed: nothing is blurred by guessing."""
    if boxes and not (sw > 0 and sh > 0):
        raise RushesError(
            "internal",
            "redaction boxes exist but the source size is unknown; they cannot be placed",
            fix="re-run the ingest stage",
        )
    return [
        {"id": f"redact-{i:04d}", "kind": "redact", "out0": b["t0"], "out1": b["t1"], "box": {k: b[k] for k in "xywh"}, "z": -100}
        for i, b in enumerate(boxes)
        if b["t1"] > b["t0"]
    ]


def short_graph(boxes: list[dict], inp: str, out: str, sw: int, sh: int, t0: float, t1: float, fps: float) -> list[str]:
    """Blur lines for a clip that shows master output time ``[t0, t1)`` at ``fps``: ``[inp]`` -> ``[out]`` on source
    frames, each box enabled on its own frames (counted from the clip's first frame). ``[]`` when none applies."""
    lines, cur = [], inp
    hits = [(b, max(0.0, b["t0"] - t0), min(t1, b["t1"]) - t0) for b in boxes if b["t0"] < t1 and b["t1"] > t0]
    if hits and not (sw > 0 and sh > 0):
        raise RushesError("internal", "redaction boxes exist but the source size is unknown", fix="re-run the ingest stage")
    for k, (b, a, e) in enumerate(hits):
        nxt = out if k == len(hits) - 1 else f"sb{k}"
        f0, f1 = round(a * fps), round(e * fps)
        lines += blur_filters(cur, nxt, b, sw, sh, f"sr{k}", f"between(n,{f0},{f1 - 1})")
        cur = nxt
    return lines
