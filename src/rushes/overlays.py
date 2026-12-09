"""The overlay manifest (``work/overlays.json``, ``rushes.overlays/1``): every picture laid over the base in output time.

Stages that add an overlay (camera picture-in-picture, graphics, caption placement) call ``register``; the render
reads the manifest (windows split where the active set changes) and later stages ask ``active`` / ``boxes_between``
where overlays sit, e.g. to keep captions clear of them. Boxes are normalised ``(x, y, w, h)`` of the frame.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

from .artifacts import read_artifact, write_artifact
from .contract import RushesError

if TYPE_CHECKING:
    from .pipeline import Ctx

FILE = "overlays.json"


def _load(ctx: "Ctx") -> list[dict]:
    f = ctx.w(FILE)
    return list(read_artifact(f, "overlays").get("overlays") or []) if f.exists() else []


def register(
    ctx: "Ctx",
    id: str,  # noqa: A002
    kind: str,
    out0: float,
    out1: float,
    box: tuple[float, float, float, float],
    clip: Path | None,
    z: int,
) -> None:
    """Add (or replace, by ``id``) an overlay shown from output time ``out0`` to ``out1`` in ``box`` (x, y, w, h, each
    0..1 of the frame). ``clip`` is a video or a still image, or None when the file comes later. A still is told apart
    by file extension (.png .jpg .jpeg .webp .bmp) and looped at the output rate by the render.

    Read-modify-write without a lock: not thread-safe, one stage registers at a time."""
    if not id:
        raise RushesError("internal", "overlay id must not be empty")
    if not (math.isfinite(out0) and math.isfinite(out1) and 0 <= out0 < out1):
        raise RushesError("internal", f"overlay {id!r}: needs 0 <= out0 < out1, got {out0} and {out1}")
    x, y, w, h = (float(v) for v in box)
    if not (0 <= x and 0 <= y and w > 0 and h > 0 and x + w <= 1 + 1e-9 and y + h <= 1 + 1e-9):
        raise RushesError("internal", f"overlay {id!r}: box {box} must lie inside the frame (x, y, w, h in 0..1, w and h > 0)")
    entry = {
        "id": id,
        "kind": kind,
        "out0": float(out0),
        "out1": float(out1),
        "box": {"x": x, "y": y, "w": w, "h": h},
        "clip": str(clip) if clip is not None else None,
        "z": int(z),
    }
    items = [o for o in _load(ctx) if o.get("id") != id] + [entry]
    write_artifact(ctx.w(FILE), "overlays", {"overlays": items})


def active(ctx: "Ctx", t: float) -> list[dict]:
    """Overlays shown at output time ``t`` (``out0 <= t < out1``), bottom to top (z, then id)."""
    on = [o for o in _load(ctx) if o["out0"] <= t < o["out1"]]
    return sorted(on, key=lambda o: (int(o.get("z", 0) or 0), str(o["id"])))


def boxes_between(ctx: "Ctx", t0: float, t1: float) -> list[tuple]:
    """Boxes ``(x, y, w, h)`` of overlays visible at any time in ``[t0, t1)``, bottom to top."""
    on = [o for o in _load(ctx) if o["out0"] < t1 and t0 < o["out1"] and o.get("box")]
    on.sort(key=lambda o: (int(o.get("z", 0) or 0), str(o["id"])))
    return [(o["box"]["x"], o["box"]["y"], o["box"]["w"], o["box"]["h"]) for o in on]
