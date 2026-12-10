"""Overlay manifests (``work/overlays/<stage>.json``, ``rushes.overlays/1``): every picture laid over the base, plus
caption-layer timing/box metadata, in output time, one file per owning stage.

Stages that add an overlay (camera picture-in-picture, graphics, caption placement) call ``register`` while they run;
the entry's owner is the running stage (``ctx.stage``) and it lands in that stage's own file. The pipeline clears a
stage's file when the stage starts (and when it is skipped), so an overlay the stage no longer places vanishes, and
one stage re-running never rewrites another's file (its consumers keep their cache keys). Files of a stage that is
disabled or skipped in the current profile are ignored even when no run has cleared them yet (`live`). The render reads the merged
set (windows split where the active set changes) and later stages ask ``active`` / ``boxes_between`` where overlays
sit, e.g. to keep captions clear of them. Boxes are normalised ``(x, y, w, h)`` of the frame.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

from .artifacts import read_artifact, write_artifact
from .contract import RushesError

if TYPE_CHECKING:
    from .pipeline import Ctx

DIR = "overlays"  # work/overlays/<owner>.json


def _file(ctx: "Ctx", owner: str) -> Path:
    return ctx.w(DIR) / f"{owner}.json"


def live(ctx: "Ctx", owner: str) -> bool:
    """True when ``owner``'s overlays belong to this config: the stage is not in ``stages.skip`` and not switched off
    (``<owner>.enabled = false``; the chapter strip uses ``chapters.strip``). A run that starts after it
    (``--from render``, ``--only render``) never re-runs, so never clears, a stage that was turned off: its old file
    stays on disk but is not composited, keyed or avoided."""
    enabled = ctx.p("chapters.strip", False) if owner == "chapterstrip" else ctx.p(f"{owner}.enabled", True)
    return owner not in (ctx.p("stages.skip") or []) and enabled is not False


def files(ctx: "Ctx") -> list[Path]:
    """The overlay files of the stages live in this config (`live`), in owner order (what the render is keyed on)."""
    d = ctx.w(DIR)
    return sorted(f for f in d.glob("*.json") if live(ctx, f.stem)) if d.is_dir() else []


def _read(f: Path) -> list[dict]:
    return list(read_artifact(f, "overlays").get("overlays") or [])


def load(ctx: "Ctx", owners: set[str] | frozenset[str] | None = None) -> list[dict]:
    """Registered overlays from ``owners`` (all owners by default), merged in owner order.

    Owner filtering happens before manifests are opened, so a stage only parses the manifests it declares as inputs.
    Ids are unique across stages (a stage prefixes its own, e.g. ``cam-0003``); a clash is an internal error, never a
    silent replacement.
    """
    selected = (f for f in files(ctx) if owners is None or f.stem in owners)
    out = [o for f in selected for o in _read(f)]
    seen: dict[str, str] = {}
    for o in out:
        if o["id"] in seen:
            raise RushesError("internal", f"overlay id {o['id']!r} registered by both {seen[o['id']]} and {o.get('owner')}")
        seen[o["id"]] = str(o.get("owner"))
    return out


def clear(ctx: "Ctx", owner: str) -> None:
    """Drop every overlay ``owner`` registered (the pipeline calls this when the stage starts or is skipped)."""
    _file(ctx, owner).unlink(missing_ok=True)


def register(
    ctx: "Ctx",
    id: str,  # noqa: A002
    kind: str,
    out0: float,
    out1: float,
    box: tuple[float, float, float, float],
    clip: Path | None,
    z: int,
    content: tuple[float, float, float, float] | None = None,
    style: str | None = None,
    layer: str | None = None,
    fade: tuple[float, float] | None = None,
    plate: dict | None = None,
    corner: str | None = None,
    reason: str | None = None,
    params: dict | None = None,
    ease: str | None = None,
) -> None:
    """Add (or replace, by ``id``) an overlay of the running stage shown from output time ``out0`` to ``out1`` in ``box``
    (x, y, w, h, each 0..1 of the frame). ``clip`` is a video or a still image, or None when the file comes later. A
    still is told apart by file extension (.png .jpg .jpeg .webp .bmp) and looped at the output rate by the render.
    ``content`` is the visible element inside ``box`` when the box also holds transparent room (a camera card's soft
    shadow); qa's safe zone holds ``content``, while caption avoidance and overlap keep using the whole ``box``.
    ``style`` is the element's look (a camera's ``rounded``, ``circle`` or ``cutout``); qa lets a ``cutout`` camera stand
    on the bottom edge.

    Read-modify-write of the stage's own file: one stage registers at a time."""
    owner = ctx.stage
    if not owner:
        raise RushesError("internal", "overlays.register is called by a running stage (ctx.stage is not set)")
    if not id:
        raise RushesError("internal", "overlay id must not be empty")
    if not (math.isfinite(out0) and math.isfinite(out1) and 0 <= out0 < out1):
        raise RushesError("internal", f"overlay {id!r}: needs 0 <= out0 < out1, got {out0} and {out1}")
    x, y, w, h = (float(v) for v in box)
    if not (0 <= x and 0 <= y and w > 0 and h > 0 and x + w <= 1 + 1e-9 and y + h <= 1 + 1e-9):
        raise RushesError("internal", f"overlay {id!r}: box {box} must lie inside the frame (x, y, w, h in 0..1, w and h > 0)")
    extra = {}
    if content is not None:
        cx, cy, cw, ch = (float(v) for v in content)
        e = 1e-9
        if not (cw > 0 and ch > 0 and x - e <= cx and y - e <= cy and cx + cw <= x + w + e and cy + ch <= y + h + e):
            raise RushesError("internal", f"overlay {id!r}: content {content} must lie inside its box {box}")
        extra["content"] = {"x": cx, "y": cy, "w": cw, "h": ch}
    if style is not None:
        extra["style"] = str(style)
    if layer is not None:
        # base: part of the picture; captions: rendered by libass, registered only for timing/box consumers.
        extra["layer"] = str(layer)
    if fade:
        extra["fade"] = {"in": max(0.0, float(fade[0])), "out": max(0.0, float(fade[1]))}  # alpha fades, seconds
    if plate:
        extra["plate"] = {
            "blur": max(0.0, min(100.0, float(plate.get("blur", 18.0)))),
            "dim": max(0.0, min(1.0, float(plate.get("dim", 0.45)))),
        }
    if ease and ease != "linear" and "fade" in extra:
        extra["fade"]["ease"] = ease  # smoothstep instead of a straight line
    if corner is not None:
        extra["corner"] = str(corner)
    if reason is not None:
        extra["reason"] = str(reason)
    if params is not None:
        extra["params"] = dict(params)
    entry = {
        "id": id,
        "kind": kind,
        "owner": owner,
        "out0": float(out0),
        "out1": float(out1),
        "box": {"x": x, "y": y, "w": w, "h": h},
        "clip": str(clip) if clip is not None else None,
        "z": int(z),
    } | extra
    f = _file(ctx, owner)
    items = [o for o in (_read(f) if f.exists() else []) if o.get("id") != id] + [entry]
    write_artifact(f, "overlays", {"owner": owner, "overlays": items})


def floating(ovs: list[dict]) -> list[dict]:
    """The overlays that float over the picture (camera card, graphics): base-layer ones (``layer = "base"``, a
    B-roll replacing the picture) and caption metadata (drawn by libass, not a second clip) are left out."""
    return [o for o in ovs if o.get("layer") not in {"base", "caption"}]


def composited(ovs: list[dict]) -> list[dict]:
    """Overlays the renderer composites as clips. Caption-layer entries describe libass events and have no clip."""
    return [o for o in ovs if o.get("layer") != "caption"]


def active(ctx: "Ctx", t: float) -> list[dict]:
    """Floating overlays shown at output time ``t`` (``out0 <= t < out1``), bottom to top (z, then id)."""
    on = [o for o in floating(load(ctx)) if o["out0"] <= t < o["out1"]]
    return sorted(on, key=lambda o: (int(o.get("z", 0) or 0), str(o["id"])))


def boxes_between(ctx: "Ctx", t0: float, t1: float, owners: set[str] | frozenset[str] | None = None) -> list[tuple]:
    """Boxes ``(x, y, w, h)`` of floating overlays visible at any time in ``[t0, t1)``, bottom to top."""
    on = [o for o in floating(load(ctx, owners=owners)) if o["out0"] < t1 and t0 < o["out1"] and o.get("box")]
    on.sort(key=lambda o: (int(o.get("z", 0) or 0), str(o["id"])))
    return [(o["box"]["x"], o["box"]["y"], o["box"]["w"], o["box"]["h"]) for o in on]
