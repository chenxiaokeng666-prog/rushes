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


def _width_share(s0: float, s1: float, s: float, e: float) -> float:
    """How much of the crop-width change ``1/s0 -> 1/s1`` is done at scale ``s`` (``e`` when the scale holds)."""
    d = 1.0 / s0 - 1.0 / s1
    return e if abs(d) < 1e-12 else (1.0 / s0 - 1.0 / s) / d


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
        """Scale and centre of frame ``f``. The centre follows the share of the crop-width change done (``v``), not
        the ease itself: every in-between rectangle is then a mix of the start and end ones, so whatever both show
        (the face) stays in frame all the way, even at the picture's edge."""
        e = ease(self.ease, (f - self.f0) / self.span)
        s = self.s0 + (self.s1 - self.s0) * e
        v = _width_share(self.s0, self.s1, s, e)
        return s, self.c0[0] + (self.c1[0] - self.c0[0]) * v, self.c0[1] + (self.c1[1] - self.c0[1]) * v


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


def move_segments(moves: list[dict]) -> list[Seg]:
    """The renderer's segments for a move list: eased moves as one segment, an explicit ``path`` (``[[frame, scale,
    cx, cy], ...]``, e.g. a zoom spring or a drawn path) as linear pieces between its keyframes."""
    segs: list[Seg] = []
    for m in moves:
        path = m.get("path")
        if path:
            pts = sorted(path, key=lambda q: q[0])
            for a, b in zip(pts, pts[1:]):
                segs.append(Seg(int(a[0]), int(b[0]) + 1, float(a[1]), float(b[1]), (a[2], a[3]), (b[2], b[3]), "linear"))
            continue
        c0, c1 = m["centre"]
        segs.append(Seg(int(m["f0"]), int(m["f1"]), float(m["scale0"]), float(m["scale1"]), tuple(c0), tuple(c1), m["ease"]))
    return segs


def transform_at(segs: list[Seg], f: int) -> tuple[float, float, float]:
    """Scale and crop centre (the clamped rectangle's centre) of output frame ``f``, as ``sample`` has it: the last
    segment covering ``f`` wins; ``(1, 0.5, 0.5)`` outside every segment."""
    out = (1.0, 0.5, 0.5)
    for g in segs:
        if g.f0 <= f < g.f1:
            s, x, y = g.at(f)
            rx, ry, w, h = rect(s, x, y)
            out = (s, rx + w / 2, ry + h / 2)
    return out


def zoom_box(box, s: float, cx: float, cy: float) -> list[float]:  # noqa: ANN001
    """A box ``[x, y, w, h]`` (normalised to the source picture) where it lands in the moved picture (scale ``s``,
    crop centre ``(cx, cy)``); it may reach outside 0..1 when the move crops it."""
    x0, y0, _, _ = rect(s, cx, cy)
    x, y, w, h = (float(v) for v in box[:4])
    return [(x - x0) * s, (y - y0) * s, w * s, h * s]


def unzoom_region(region, s: float, cx: float, cy: float) -> tuple[float, float, float, float]:  # noqa: ANN001
    """The inverse of ``zoom_box``: a region of the moved picture -> the source area it shows."""
    x0, y0, _, _ = rect(s, cx, cy)
    x, y, w, h = (float(v) for v in region[:4])
    return x0 + x / s, y0 + y / s, w / s, h / s


def moved_box(box, segs: list[Seg], f: int) -> list[float] | None:  # noqa: ANN001
    """A face box (normalised to the source picture) as output frame ``f`` shows it after the moves, clipped to the
    frame; None when the move crops it away. Without a move on ``f`` it is the box itself."""
    s, cx, cy = transform_at(segs, f)
    if s == 1.0:
        return [float(v) for v in box[:4]]
    x, y, w, h = zoom_box(box, s, cx, cy)
    x0, y0, x1, y1 = max(0.0, x), max(0.0, y), min(1.0, x + w), min(1.0, y + h)
    return [x0, y0, x1 - x0, y1 - y0] if x1 > x0 and y1 > y0 else None


def cover_region(region, segs: list[Seg]) -> tuple[float, float, float, float]:  # noqa: ANN001
    """The source area a fixed output region (normalised to the moved picture) can show over the moves: the union of
    the region without a move and under each move's first and last frame (scale and centre are monotonic per move)."""
    rs = [tuple(float(v) for v in region[:4])]
    for g in segs:
        for f in (g.f0, g.f1 - 1):
            rs.append(unzoom_region(region, *transform_at([g], f)))
    x0, y0 = min(r[0] for r in rs), min(r[1] for r in rs)
    x1, y1 = max(r[0] + r[2] for r in rs), max(r[1] + r[3] for r in rs)
    return x0, y0, x1 - x0, y1 - y0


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
        d = 1.0 / g.s0 - 1.0 / g.s1
        v = e if abs(d) < 1e-12 else f"(({_num(1.0 / g.s0)}-1/{s})/{_num(d)})"  # Seg.at: the crop-width share
        axis = "x" if which[0] == "x" else "y"
        c0, c1 = (g.c0[0], g.c1[0]) if axis == "x" else (g.c0[1], g.c1[1])
        c = f"({_num(c0)}+{_num(c1 - c0)}*{v})"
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
    # timeline: only the frames a segment covers are resampled; the rest pass through untouched
    on = "+".join(f"between(n,{max(0, g.f0 - at)},{min(frames, g.f1 - at) - 1})" for g in mine)
    return f"perspective={opts}:interpolation=cubic:sense=source:eval=frame:enable='{on}'"
