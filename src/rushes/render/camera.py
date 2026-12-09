"""The camera renderer shared by moves (DESIGN 10.10b) and zoom (10.10): a per-frame sub-pixel crop, then one scale.

A move is a list of segments on the output frame grid. Each segment eases the scale ``s`` (1 = the whole picture) and
the crop centre ``(cx, cy)`` (source-normalised, 0..1) from their start to their end values. The crop rectangle is
``1/s`` of the picture on each axis, centred on ``(cx, cy)`` and clamped inside the picture, so it is never off-frame.

``sample`` is the reference path (qa's jitter and softness gates read it). ``move_filter`` renders the same path as one
ffmpeg ``perspective`` filter (sense ``source``, ``eval=frame``, cubic interpolation): the four corners of the crop
rectangle become per-frame expressions of the run's frame index, so the crop is sub-pixel accurate and is resampled to
the full picture in one step. It runs at source resolution before the picture fit, so the fit's lanczos scale is the
only other resample (none when the source is already the master size) and a source larger than the master keeps its
headroom. Integer ``crop`` positions and ``zoompan`` step whole pixels and judder; neither is used. Zoom (T9) passes
its sampled spring path as short ``linear`` segments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

EASES = ("linear", "ease-in-out", "ease-out", "hold")
IDENTITY = (1.0, 0.5, 0.5)


def ease(name: str, u: float) -> float:
    """Eased progress 0..1 at ``u`` (0..1). ``hold`` stays at the start (a punch-in holds its scale)."""
    u = min(1.0, max(0.0, float(u)))
    if name == "linear":
        return u
    if name == "ease-in-out":
        return 0.5 - 0.5 * math.cos(math.pi * u)
    if name == "ease-out":
        return 1.0 - (1.0 - u) ** 2
    if name == "hold":
        return 0.0
    raise ValueError(f"unknown ease {name!r} (known: {', '.join(EASES)})")


def _ease_expr(name: str, u: str) -> str:
    if name == "linear":
        return f"({u})"
    if name == "ease-in-out":
        return f"(0.5-0.5*cos(PI*{u}))"
    if name == "ease-out":
        return f"(1-pow(1-{u},2))"
    if name == "hold":
        return "0"
    raise ValueError(f"unknown ease {name!r}")


def clamp_centre(c: tuple[float, float], s: float) -> tuple[float, float]:
    """The nearest centre whose ``1/s`` rectangle lies inside the picture."""
    h = 0.5 / max(1.0, float(s))
    return (min(1.0 - h, max(h, float(c[0]))), min(1.0 - h, max(h, float(c[1]))))


def rect(s: float, cx: float, cy: float) -> tuple[float, float, float, float]:
    """The crop rectangle ``(x, y, w, h)``, normalised, for scale ``s`` (>= 1) and centre ``(cx, cy)``: always inside."""
    w = 1.0 / max(1.0, float(s))
    return min(1.0 - w, max(0.0, cx - w / 2)), min(1.0 - w, max(0.0, cy - w / 2)), w, w


@dataclass(frozen=True)
class Seg:
    """Output frames ``[f0, f1)``: scale ``s0 -> s1`` and centre ``c0 -> c1`` along ``ease``. The last frame reaches the
    end values. Centres should be clamped for the smaller scale (``clamp_centre``); then every frame is inside."""

    f0: int
    f1: int
    s0: float
    s1: float
    c0: tuple[float, float] = (0.5, 0.5)
    c1: tuple[float, float] = (0.5, 0.5)
    ease: str = "ease-in-out"

    @property
    def span(self) -> int:
        return max(1, self.f1 - 1 - self.f0)

    def at(self, f: int) -> tuple[float, float, float]:
        e = ease(self.ease, (f - self.f0) / self.span)
        return (
            self.s0 + (self.s1 - self.s0) * e,
            self.c0[0] + (self.c1[0] - self.c0[0]) * e,
            self.c0[1] + (self.c1[1] - self.c0[1]) * e,
        )


def sample(segs: list[Seg], n: int) -> tuple[list[float], list[float], list[float]]:
    """The reference path for output frames ``0..n-1``: scale and crop centre (the clamped rectangle's centre) per
    frame; frames outside every segment show the whole picture."""
    sc, cx, cy = [1.0] * n, [0.5] * n, [0.5] * n
    for g in segs:
        for f in range(max(0, g.f0), min(n, g.f1)):
            s, x, y = g.at(f)
            rx, ry, w, h = rect(s, x, y)
            sc[f], cx[f], cy[f] = s, rx + w / 2, ry + h / 2
    return sc, cx, cy


def _num(v: float) -> str:
    return f"{float(v):.9g}"


def _param_expr(segs: list[Seg], at: int, which: str) -> str:
    """One perspective corner value as an expression of the run's frame index ``N = in - 1`` (perspective counts
    ``in`` from 1; output frame = at + N). ``test_move_filter_matches_reference_path`` pins this per ffmpeg build."""
    expr = {"x0": "0", "y0": "0", "x1": "W", "y1": "0", "x2": "0", "y2": "H", "x3": "W", "y3": "H"}[which]
    for g in reversed(segs):
        u = f"clip((in-1+{at - g.f0})/{g.span},0,1)"
        e = _ease_expr(g.ease, u)
        s = f"({_num(g.s0)}+{_num(g.s1 - g.s0)}*{e})"
        axis = "x" if which[0] == "x" else "y"
        c0, c1 = (g.c0[0], g.c1[0]) if axis == "x" else (g.c0[1], g.c1[1])
        c = f"({_num(c0)}+{_num(c1 - c0)}*{e})"
        size = "W" if axis == "x" else "H"
        lo = f"clip({c}-0.5/{s},0,1-1/{s})"
        far = which in ("x1", "x3") if axis == "x" else which in ("y2", "y3")
        val = f"{size}*({lo}+1/{s})" if far else f"{size}*{lo}"
        expr = f"if(between(in-1,{g.f0 - at},{g.f1 - 1 - at}),{val},{expr})"
    return expr


def move_filter(segs: list[Seg], at: int, frames: int) -> str:
    """The ``perspective`` filter for a run that shows output frames ``[at, at + frames)``, or ``""`` when no segment
    touches it (the graph then stays exactly as without moves)."""
    mine = [g for g in segs if g.f1 > at and g.f0 < at + frames and not (g.s0 == g.s1 == 1.0)]
    if not mine:
        return ""
    corners = ("x0", "y0", "x1", "y1", "x2", "y2", "x3", "y3")
    opts = ":".join(f"{k}='{_param_expr(mine, at, k)}'" for k in corners)
    return f"perspective={opts}:interpolation=cubic:sense=source:eval=frame"
