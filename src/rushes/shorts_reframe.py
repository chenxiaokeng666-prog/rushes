"""The 9:16 crop path of a Short: face-centred, static per sentence group, eased between groups (DESIGN 10.17, PF6).

Pure numpy. Input: the Short's length in frames, the base picture's size, the face track in Short time (normalised
``{t, box}`` samples, ``captions.faces_in_output`` shifted to the Short's start), the frames where sentence groups start
and the frames where the edit cuts. Output (`CropPath`): an integer crop x per frame (the crop is full height and
9:16 wide, so only x moves), the segments it holds still on and the moves between them.

Rules, in order:

- **Segments.** Each sentence group is one segment unless one static crop cannot keep the face inside on every frame
  (the subject walks): then it is split at the first frame that would leave the crop.
- **Target.** The median face centre of the segment, nudged so the face (plus a small margin when it fits) stays
  inside on every frame. A segment without a face holds the previous crop (the frame centre at the start).
- **Moves.** A segment boundary on an edit cut reframes instantly (the jump cut hides it). Otherwise an eased move
  (smoothstep) centred on the boundary, at least ``move_s`` long and slow enough that no frame-to-frame step is faster
  than ``max_speed`` frame widths per second. If the ease has no room or would lose the face on any of its frames, the
  reframe is an instant cut on the boundary instead.

The render applies the path with ``sendcmd`` on a ``crop`` (exact integers, no expression rounding), then one scale
(``stages.shorts``). The shared crop+scale renderer of moves (MV1) is the place this should end up.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

MAX_GAP_S = 0.5  # face samples further apart than this are not interpolated across
PAD = 0.15  # margin kept around the face, a share of its width on each side, when the crop allows it


@dataclass
class CropPath:
    x: np.ndarray  # int crop x per frame
    crop: tuple[int, int]  # crop (w, h) in base-picture pixels
    groups: list[dict] = field(default_factory=list)  # held segments: f0, f1, x, face, reason, group
    moves: list[dict] = field(default_factory=list)  # kind ease|cut, f0, f1, x0, x1, reason


def crop_size(src_w: int, src_h: int, aspect: tuple[int, int] = (9, 16)) -> tuple[int, int]:
    """The largest ``aspect`` crop of the frame, even-sized: full height for a landscape frame."""
    aw, ah = aspect
    w = int(round(src_h * aw / ah / 2)) * 2
    if w <= src_w:
        return max(2, w), src_h
    return src_w, min(src_h, int(round(src_w * ah / aw / 2)) * 2)


def face_frames(samples: list[dict], n: int, fps: float, src_w: int, max_gap: float = MAX_GAP_S, cuts: list[int] | tuple = ()):  # noqa: ANN201
    """Per-frame face ``(left, right)`` in base pixels (NaN where no face): linear between samples at most ``max_gap``
    apart, the nearest sample held for ``max_gap / 2`` at the ends of a run. Never across an edit cut (``cuts``, frame
    indices, also at or outside ``[0, n)`` so samples just before or after the Short belong to their own piece): a
    frame only reads samples of its own piece, so a face that jumps at a cut jumps on the cut frame."""
    left = np.full(n, np.nan)
    right = np.full(n, np.nan)
    pts = sorted((float(s["t"]), s["box"]) for s in samples if s.get("box"))
    if not pts or n <= 0:
        return left, right
    edges = sorted({int(c) for c in cuts})
    ts = np.array([p[0] for p in pts])
    lx = np.array([float(p[1][0]) * src_w for p in pts])
    rx = np.array([(float(p[1][0]) + float(p[1][2])) * src_w for p in pts])
    piece_s = np.searchsorted(edges, np.floor(ts * fps + 1e-6), side="right")  # the piece each sample was seen in
    t = np.arange(n) / fps
    i = np.searchsorted(ts, t)
    for f in range(n):
        own = int(np.searchsorted(edges, f, side="right"))
        k = int(i[f])
        a, b = k - 1, k
        same = lambda j, own=own: 0 <= j < len(ts) and piece_s[j] == own  # noqa: E731
        if same(a) and same(b) and ts[b] - ts[a] <= max_gap:
            u = 0.0 if ts[b] == ts[a] else (t[f] - ts[a]) / (ts[b] - ts[a])
            left[f] = lx[a] + u * (lx[b] - lx[a])
            right[f] = rx[a] + u * (rx[b] - rx[a])
            continue
        if b < len(ts) and ts[b] == t[f]:
            a = b
        near = [j for j in (a, b) if same(j) and abs(ts[j] - t[f]) <= max_gap / 2]
        if near:
            j = min(near, key=lambda j: abs(ts[j] - t[f]))
            left[f], right[f] = lx[j], rx[j]
    return left, right


def _bounds_per_frame(left, right, cw: int, max_x: int, pad: float = 0.0):  # noqa: ANN001, ANN202
    """Per frame the crop x range that keeps the face (widened by ``pad`` of its width) inside; NaN without a face."""
    m = pad * (right - left)
    lo = np.ceil(right + m) - cw
    hi = np.floor(left - m)
    return np.maximum(lo, 0), np.minimum(hi, max_x)


def _split(a: int, b: int, lo, hi) -> list[tuple[int, int, str | None]]:  # noqa: ANN001
    """``[a, b)`` cut wherever the running intersection of the frames' crop ranges would become empty."""
    out, s, L, H = [], a, -math.inf, math.inf
    for f in range(a, b):
        if math.isnan(lo[f]) or lo[f] > hi[f]:
            continue  # no face, or a face wider than the crop: it cannot constrain the hold
        nl, nh = max(L, lo[f]), min(H, hi[f])
        if nl > nh:
            out.append((s, f, "face moved: split so it stays inside"))
            s, L, H = f, lo[f], hi[f]
        else:
            L, H = nl, nh
    out.append((s, b, None))
    return out


def _smooth(u: float) -> float:
    return u * u * (3 - 2 * u)


def crop_path(
    n: int,
    fps: float,
    src_w: int,
    src_h: int,
    samples: list[dict],
    bounds: list[int],
    cuts: list[int] | tuple = (),
    move_s: float = 0.5,
    max_speed: float = 0.6,
    pad: float = PAD,
    centre: float = 0.5,
) -> CropPath:
    """The crop path of an ``n``-frame Short. ``bounds``: frames where sentence groups start (0 implied); ``cuts``:
    frames where the edit cuts; ``max_speed``: frame widths per second; ``centre``: where across the crop the face
    centre is aimed (a share of its width: the middle of the platform's safe width, clear of side buttons)."""
    cw, ch = crop_size(src_w, src_h)
    max_x = src_w - cw
    x = np.zeros(n, np.int64)
    if n <= 0:
        return CropPath(x, (cw, ch))
    edges = sorted({int(c) for c in cuts if 0 < int(c) < n})
    left, right = face_frames(samples, n, fps, src_w, cuts=cuts)  # every boundary, the Short's ends too
    lo, hi = _bounds_per_frame(left, right, cw, max_x)
    plo, phi = _bounds_per_frame(left, right, cw, max_x, pad)
    starts = sorted({0, *[int(b) for b in bounds if 0 < int(b) < n]})
    segs: list[dict] = []
    for g, (a, b) in enumerate(zip(starts, [*starts[1:], n])):
        inner = [a, *[c for c in edges if a < c < b], b]  # every piece of the edit is its own hold first
        for p0, p1 in zip(inner, inner[1:]):
            for s0, s1, why in _split(p0, p1, lo, hi):
                segs.append({"f0": s0, "f1": s1, "group": g, "split": why, "cut": s0 == p0 and p0 != a})
    prev = int(min(max(round(src_w / 2 - cw * centre), 0), max_x))  # no face yet: the frame centre on the aim
    for s in segs:
        a, b = s["f0"], s["f1"]
        has = ~np.isnan(left[a:b])
        if not has.any():
            s.update(x=int(prev), face=False, reason="no face: holds the previous crop" if a else "no face: centred")
            continue
        fit = has & (lo[a:b] <= hi[a:b])
        if s["cut"] and a and fit.any() and float(np.max(lo[a:b][fit])) <= prev <= float(np.min(hi[a:b][fit])):
            s.update(x=int(prev), face=True, reason="face-centred (held across the edit cut)")
            continue
        want = float(np.median((left[a:b][has] + right[a:b][has]) / 2)) - cw * centre
        L = float(np.max(lo[a:b][fit])) if fit.any() else 0.0
        H = float(np.min(hi[a:b][fit])) if fit.any() else float(max_x)
        pL = float(np.max(plo[a:b][fit])) if fit.any() else L
        pH = float(np.min(phi[a:b][fit])) if fit.any() else H
        if pL <= pH:
            L, H = max(L, pL), min(H, pH)
        xi = int(round(min(max(want, L), H)))
        xi = int(min(max(xi, math.ceil(L)), math.floor(H)))
        s.update(x=min(max(xi, 0), max_x), face=True, reason=s["split"] or "face-centred")
        prev = s["x"]
    merged: list[dict] = []
    for s in segs:  # neighbours that hold the same crop are one hold (across an edit cut too)
        if merged and merged[-1]["x"] == s["x"] and not s["split"]:
            merged[-1]["f1"] = s["f1"]
            continue
        merged.append(dict(s))
    for s in merged:
        x[s["f0"] : s["f1"]] = s["x"]
    vmax = max_speed * src_w / fps  # px per frame
    cutset = {int(c) for c in cuts}
    moves: list[dict] = []
    busy_until = 0
    for i in range(1, len(merged)):
        p, s = merged[i - 1], merged[i]
        b, x0, x1 = s["f0"], p["x"], s["x"]
        if x0 == x1:
            continue
        mv = {"f0": b, "f1": b, "x0": x0, "x1": x1, "kind": "cut"}
        if b in cutset:
            moves.append(mv | {"reason": "reframe on the edit cut"})
            continue
        d = abs(x1 - x0)
        T = max(round(move_s * fps), math.ceil(1.5 * d / vmax) - 1, 2)
        a = b - T // 2
        e = a + T
        nxt = merged[i + 1]["f0"] - 1 if i + 1 < len(merged) else n  # it lands before the next segment starts
        if a < max(p["f0"] + 1, busy_until) or e > nxt:
            moves.append(mv | {"reason": "no room to ease: instant reframe"})
            continue
        vals = np.array([round(x0 + (x1 - x0) * _smooth((k + 1) / (T + 1))) for k in range(T)], np.int64)
        fr = np.arange(a, e)
        lo_e, hi_e = lo[fr], hi[fr]
        ok = np.isnan(lo_e) | (lo_e > hi_e) | ((vals >= lo_e) & (vals <= hi_e))
        if not ok.all():
            moves.append(mv | {"reason": "an ease would lose the face: instant reframe"})
            continue
        x[a:e] = vals
        busy_until = e
        moves.append({"f0": a, "f1": e, "x0": x0, "x1": x1, "kind": "ease", "reason": f"eased over {T / fps:.2f} s"})
    groups = [{k: s[k] for k in ("f0", "f1", "x", "face", "reason", "group")} for s in merged]
    return CropPath(x, (cw, ch), groups, moves)


def crop_y(samples: list[dict], src_h: int, ch: int, aim: float = 0.4) -> int:
    """The crop's top for a source taller than 9:16 (the crop is then shorter than the frame): the face centre at
    ``aim`` of the crop height (a little headroom), the whole face kept inside when it fits, the crop inside the frame.
    The frame's middle without a face. Static for the whole Short (only x moves)."""
    room = src_h - ch
    if room <= 0:
        return 0
    boxes = [s["box"] for s in samples if s.get("box")]
    if not boxes:
        return room // 2
    tops = np.array([float(b[1]) * src_h for b in boxes])
    bots = np.array([(float(b[1]) + float(b[3])) * src_h for b in boxes])
    y = float(np.median((tops + bots) / 2)) - aim * ch
    lo, hi = float(np.max(bots)) - ch, float(np.min(tops))  # keeps every sampled face inside
    if lo <= hi:
        y = min(max(y, lo), hi)
    return int(min(max(round(y), 0), room))


def sendcmd_lines(x: np.ndarray, fps: float, target: str) -> str:
    """A ``sendcmd`` script that sets ``target``'s x on every frame where it changes (half a frame early, so the
    command lands on that frame and not the one before)."""
    out = []
    last = None
    for f, v in enumerate(np.asarray(x).tolist()):
        if v != last:
            t = max(0.0, (f - 0.5) / fps)
            out.append(f"{t:.6f} {target} x {int(v)};")
            last = v
    return "\n".join(out) + "\n"
