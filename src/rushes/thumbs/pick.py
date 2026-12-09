"""Which real frames become thumbnails (ADR 0010).

``pick_frames(analysis, rush, n) -> list[float]``: up to ``n`` times **in the rush's own time** (the analysis track is
in take time; the rush's ``offset`` is added back), at least ``MIN_GAP_S`` apart.

With a face track (the ``analyze`` stage): every sample with a face gets an eye-contact score relative to **this
take's median pose**: a camera beside the screen gives a speaker a constant yaw, so "looking at the viewer" is the
pose the speaker holds most, not yaw 0. The distance from the median yaw and pitch is measured in units of the take's
own spread (median absolute deviation, floored at ``POSE_FLOOR``) and turned into ``look`` (1 = the usual pose,
falling off as a Gaussian); samples under ``MIN_LOOK`` are dropped. The best ``CANDIDATES`` by look and face size are
then decoded once each and ranked by ``look`` x sharpness x exposure (Laplacian variance, mean luma). Without any
face sample the picker falls back to sharp, well-exposed frames over the track's time span.

The landmark blendshapes (smile, blink) of the design are not in the analysis track yet; the face size and sharpness
stand in, and a blink costs sharpness at the eyes only, so it is not detected.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

MIN_GAP_S = 2.0
POSE_FLOOR = 0.06  # pose proxies are 0..1: at least this much spread before a deviation counts
LOOK_SIGMAS = 2.5  # a sample this many spreads from the median pose has look ~ exp(-2.5^2 / 2) = 0.04
MIN_LOOK = 0.3
CANDIDATES = 24
SCORE_W = 320  # sharpness is measured at this width


def frame_scores(src: Path | str, times: list[float], w: int = SCORE_W) -> dict[float, dict]:
    """Sharpness (Laplacian variance) and exposure (1 = mean luma at mid-grey) of the frame at each rush time."""
    out: dict[float, dict] = {}
    for t in times:
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{max(0.0, t):.3f}", "-i", str(src), "-frames:v", "1"]
        cmd += ["-vf", f"scale={w}:-2,format=gray", "-f", "rawvideo", "-"]
        raw = subprocess.run(cmd, capture_output=True).stdout
        h = len(raw) // w
        if h < 3:
            continue
        g = np.frombuffer(raw[: h * w], np.uint8).reshape(h, w).astype(np.float32)
        lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
        expo = max(0.05, 1.0 - abs(float(g.mean()) - 120.0) / 120.0)
        out[t] = {"sharpness": float(lap.var()), "exposure": expo, "q": float(np.log1p(lap.var()) * expo)}
    return out


def _rush_entry(analysis: dict, rush: Path) -> dict:
    rushes = analysis.get("rushes") or {}
    for r in rushes.values():
        if r.get("rush") == Path(rush).name:
            return r
    return rushes.get("main") or {}


def _spread(v: np.ndarray) -> float:
    return max(POSE_FLOOR, 1.4826 * float(np.median(np.abs(v - np.median(v)))))


def look_scores(faces: list[dict]) -> list[float]:
    """Eye contact per face sample relative to the take's median pose (1 = the usual pose)."""
    yaws = np.array([s["yaw"] for s in faces if s.get("yaw") is not None], float)
    pitches = np.array([s["pitch"] for s in faces if s.get("pitch") is not None], float)
    my, sy = (float(np.median(yaws)), _spread(yaws)) if len(yaws) else (0.0, 1.0)
    mp, sp = (float(np.median(pitches)), _spread(pitches)) if len(pitches) else (0.0, 1.0)
    out = []
    for s in faces:
        dy = 0.0 if s.get("yaw") is None else (s["yaw"] - my) / (LOOK_SIGMAS * sy)
        dp = 0.0 if s.get("pitch") is None else (s["pitch"] - mp) / (LOOK_SIGMAS * sp)
        out.append(float(np.exp(-(dy * dy + dp * dp) * LOOK_SIGMAS**2 / 2)))
    return out


def _spaced(ranked: list[float], n: int, gap: float) -> list[float]:
    out: list[float] = []
    for t in ranked:
        if all(abs(t - q) >= gap for q in out):
            out.append(t)
        if len(out) == n:
            break
    return out


def pick_frames(analysis: dict, rush: Path, n: int) -> list[float]:
    """Up to ``n`` rush times of expressive, sharp, eyes-to-camera real frames (see the module doc)."""
    if n <= 0:
        return []
    r = _rush_entry(analysis, rush)
    off = float(r.get("offset") or 0.0)
    track = list(r.get("faces") or [])
    faces = [s for s in track if s.get("box")]
    if faces:
        looks = look_scores(faces)
        cand = [(lk, s) for lk, s in zip(looks, faces) if lk >= MIN_LOOK]
        cand.sort(key=lambda c: -(c[0] + min(float(c[1]["box"][3]), 0.6)))
        cand = cand[:CANDIDATES]
        scores = frame_scores(rush, [round(s["t"] + off, 3) for _, s in cand])
        ranked = sorted(
            ((lk * scores[t]["q"], t) for lk, s in cand if (t := round(s["t"] + off, 3)) in scores),
            key=lambda x: -x[0],
        )
        picks = _spaced([t for _, t in ranked], n, MIN_GAP_S)
        if picks:
            return picks
    # no face anywhere: sharp, well-exposed frames over the analysed span
    times = sorted(
        {round(float(s["t"]) + off, 3) for s in track} | {round(float(a["t"]) + off, 3) for a in r.get("activity") or []}
    )
    if not times:
        return []
    step = max(1, len(times) // CANDIDATES)
    scores = frame_scores(rush, times[::step])
    ranked = sorted(scores, key=lambda t: -scores[t]["q"])
    return _spaced(ranked, n, MIN_GAP_S) or ranked[:1]
