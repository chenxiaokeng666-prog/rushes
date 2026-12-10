"""analyze: per rush with picture, a face track and screen activity, shared by later stages (DESIGN 10.2).

One decode of each rush makes a low-rate proxy (``[analyze] fps`` frames per second, at most ``width`` px wide); the
``face`` port runs on it, and the same proxy at half width gives screen activity (mean absolute luma difference between
samples, 0..1) per second and hard cuts (refined to the source frame). Everything is in **Take time**
(rush time minus the rush's sync offset from ingest).

The face track follows the largest face per sample, median-filtered over about one second that never crosses a scene
cut: a sample counts as having a face when most of its window does (one missed detection inside a run is bridged, one
isolated hit is dropped); the window's boxes are gated to one face (two people seen in turn are never averaged) and
its box, score, yaw and pitch are their per-value medians. With ``face.engine = "auto"`` and no face engine available
(the ``face`` extra or its model missing) the rush gets an empty track and ``face_reason`` says why and how to fix it;
an engine named explicitly that cannot run fails the stage with that fix.

Writes ``work/analysis.json`` (``rushes.analysis/1``). Informational: no gates; ``face_stats`` and ``frontal`` give
coverage numbers. Consumers: plan (face share), matte (skip pieces without a face), camoverlay (framing, corners),
captions (placement), thumbnails (frame picking), shorts (reframe).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from ..artifacts import read_artifact, write_artifact
from ..contract import RushesError
from ..engines.face import FaceReq, decode, display_size, missing_models, proxy_size, unavailable_reason
from ..media import fps_of, fps_rational, probe, video_stream
from ..models import degraded
from ..pipeline import Ctx, StageFailed, stage
from ..util import log, run

ROLES = ("main", "cam")
# Frontal: nose within this share of the half eye span from the eyes' midpoint, and the pitch proxy within its bound.
YAW_FRONTAL = 0.35
PITCH_FRONTAL = 0.5
# Hard cut: the luma difference between two samples is at least SCENE_MIN (0..1) and SCENE_RATIO times the median
# difference of the samples around it (so steady motion such as scrolling is not a cut).
SCENE_MIN = 0.08
SCENE_RATIO = 3.0
SCENE_CONTEXT = 5  # samples on each side for that median
# Two boxes in one track window are the same face when their centres are within GATE x the larger box side.
GATE = 0.5


def _inputs(ctx: Ctx) -> list[Path]:
    f = ctx.w("ingest.json")
    paths = [f]
    try:
        ing = json.loads(f.read_text())
    except (OSError, ValueError):
        return paths
    return paths + [Path(ing[r]) for r in ROLES if ing.get(r) and Path(ing[r]).is_file()]


# ------------------------------------------------------------------------------------------------- face track
def _window(fps: float) -> int:
    return max(1, int(round(fps))) | 1  # odd, about one second


def _centre(b) -> np.ndarray:  # noqa: ANN001
    return np.array([b[0] + b[2] / 2, b[1] + b[3] / 2])


def same_face(a, b) -> bool:  # noqa: ANN001
    """Two boxes are the same face when their centres are closer than half the larger box side."""
    return float(np.linalg.norm(_centre(a) - _centre(b))) <= GATE * max(a[2], a[3], b[2], b[3])


def _scene_bounds(n: int, cuts: list[int]) -> list[tuple[int, int]]:
    """Per sample: [start, end) of the scene it belongs to (a cut index starts a new scene)."""
    edges = [0, *sorted(c for c in set(cuts) if 0 < c < n), n]
    out: list[tuple[int, int]] = []
    for a, b in zip(edges, edges[1:]):
        out += [(a, b)] * (b - a)
    return out


def build_track(rows: list[dict], fps: float, cuts: list[int] | None = None) -> list[dict]:
    """Median-filtered track of the largest face: one entry per sample, ``box`` None where there is no face.

    The window (about one second) never crosses a scene cut. A sample has a face when most of its window does. The
    window's boxes are gated to one face before the median: the anchor is the box that the most other boxes in the
    window agree with (`same_face`), ties to the one nearest in time, so two people seen in turn are never averaged.
    """
    k = _window(fps) // 2
    prim = []
    for r in rows:
        b = r["boxes"][0] if r.get("boxes") else None
        prim.append(None if b is None else (b, r.get("yaw"), r.get("pitch")))
    bounds = _scene_bounds(len(rows), cuts or [])
    out = []
    for i, r in enumerate(rows):
        lo, hi = bounds[i]
        idx = range(max(lo, i - k), min(hi, i + k + 1))
        hits = [(j, prim[j]) for j in idx if prim[j] is not None]
        n = int(r.get("n", len(r.get("boxes") or [])))
        if 2 * len(hits) <= len(idx):
            out.append({"t": r["t"], "box": None, "score": None, "yaw": None, "pitch": None, "frontal": False, "n": n})
            continue
        support = [sum(same_face(h[0], o[0]) for _, o in hits) for _, h in hits]
        best = max(range(len(hits)), key=lambda q: (support[q], -abs(hits[q][0] - i)))
        anchor = hits[best][1][0]
        hits = [(j, h) for j, h in hits if same_face(anchor, h[0])]
        box = np.median(np.array([h[0][:4] for _, h in hits], float), axis=0)
        score = float(np.median([h[0][4] for _, h in hits]))
        yaws = [h[1] for _, h in hits if h[1] is not None]
        pitches = [h[2] for _, h in hits if h[2] is not None]
        yaw = round(float(np.median(yaws)), 4) if yaws else None
        pitch = round(float(np.median(pitches)), 4) if pitches else None
        frontal = yaw is not None and pitch is not None and abs(yaw) <= YAW_FRONTAL and abs(pitch) <= PITCH_FRONTAL
        out.append(
            {
                "t": r["t"],
                "box": [round(float(v), 5) for v in box],
                "score": round(score, 4),
                "yaw": yaw,
                "pitch": pitch,
                "frontal": bool(frontal),
                "n": n,
            }
        )
    return out


def face_stats(rows: list[dict], track: list[dict]) -> dict:
    """Coverage: raw detection share, track share, median box and how much the track's centre moves per sample."""
    n = len(track)
    have = [s for s in track if s["box"]]
    med = [round(float(v), 5) for v in np.median(np.array([s["box"] for s in have]), axis=0)] if have else None
    moves = [
        float(np.linalg.norm(_centre(b["box"]) - _centre(a["box"]))) for a, b in zip(track, track[1:]) if a["box"] and b["box"]
    ]
    return {
        "samples": n,
        "found": round(sum(bool(r["boxes"]) for r in rows) / n, 4) if n else 0.0,
        "present": round(len(have) / n, 4) if n else 0.0,
        "median_box": med,
        "jitter": round(float(np.median(moves)), 5) if moves else None,
    }


def read_rows(path: Path) -> list[dict]:
    """Stream the engine's JSONL, keeping only what the track needs (the largest face, its pose, the face count)."""
    rows = []
    with open(path) as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                b = r.get("boxes") or []
                rows.append({"t": r["t"], "boxes": b[:1], "yaw": r.get("yaw"), "pitch": r.get("pitch"), "n": len(b)})
    return rows


# ------------------------------------------------------------------------------------------------- activity
def frame_diffs(frames) -> np.ndarray:  # noqa: ANN001
    """Mean absolute luma difference to the previous frame, 0..1 (0 for the first frame)."""
    out, prev = [], None
    for g in frames:
        f = g.astype(np.int16)
        out.append(0.0 if prev is None else float(np.abs(f - prev).mean()) / 255.0)
        prev = f
    return np.array(out, float)


def activity_per_second(diffs: np.ndarray, fps: float) -> list[float]:
    """Mean sample difference within each whole second of the rush (a sample's difference belongs to its own time)."""
    if not len(diffs):
        return []
    secs = (np.arange(len(diffs)) / fps).astype(int)
    n = int(secs[-1]) + 1
    tot = np.bincount(secs, weights=diffs, minlength=n)
    cnt = np.bincount(secs, minlength=n)
    return [round(float(v), 5) for v in np.divide(tot, np.maximum(cnt, 1))]


def cut_samples(diffs: np.ndarray) -> list[int]:
    """Sample indices that start a new scene (hard cuts)."""
    cuts = []
    for i in range(1, len(diffs)):
        ctxv = np.concatenate([diffs[max(1, i - SCENE_CONTEXT) : i], diffs[i + 1 : i + 1 + SCENE_CONTEXT]])
        base = float(np.median(ctxv)) if len(ctxv) else 0.0
        if diffs[i] >= SCENE_MIN and diffs[i] >= SCENE_RATIO * base:
            cuts.append(i)
    return cuts


def _ffmpeg(cmd: list) -> bytes:
    try:
        return run(["ffmpeg", "-v", "error", "-nostdin", *map(str, cmd)], capture_output=True).stdout
    except subprocess.CalledProcessError as e:
        err = (e.stderr or b"").decode(errors="replace").strip()[-400:]
        raise StageFailed(f"ffmpeg failed in analyze: {err}", fix="check that the rush plays; re-run ingest") from e


def refine_cut(rush: Path, t0: float, t1: float, src_fps: float, size: tuple[int, int]) -> tuple[int, float]:
    """The source frame where the picture changes most between sample times ``t0`` and ``t1``: (frame index, diff).

    Times count from the rush's first frame (ffmpeg's input seek adds the stream start). Decodes only that stretch (an
    accurate input seek to one frame before ``t0``) at 160 px, grey. ``size`` is the rush's display size."""
    f0 = max(0, int(np.floor(t0 * src_fps)) - 1)
    f1 = int(np.ceil(t1 * src_fps)) + 1
    w, h = proxy_size(size, 160)
    ss = max(0.0, (f0 - 0.25) / src_fps)
    vf = f"scale={w}:{h}:flags=area,format=gray"
    raw = _ffmpeg(
        ["-ss", f"{ss:.6f}", "-i", rush, "-map", "0:v:0", "-an", "-vf", vf, "-frames:v", f1 - f0 + 1, "-f", "rawvideo", "-"]
    )
    n = len(raw) // (w * h)
    if n < 2:
        return int(round(t1 * src_fps)), 0.0
    d = frame_diffs(np.frombuffer(raw[: n * w * h], np.uint8).reshape(n, h, w))
    k = int(np.argmax(d[1:])) + 1
    return f0 + k, float(d[k])


# ------------------------------------------------------------------------------------------------- the stage
def _select_face(ctx: Ctx):  # noqa: ANN202
    """(bound engine, None) or (None, reason).

    Under ``face.engine = "auto"`` a machine without any face engine gets a recorded reason, not a failure. An engine
    named explicitly that cannot run fails the stage with the fix; profile errors always fail."""
    try:
        return ctx.engines.select("face"), None
    except RushesError as e:
        if e.kind not in ("engine_unavailable", "unavailable", "missing_tool"):
            raise
        choice = ctx.p("face.engine", "auto") or "auto"
        if choice != "auto":
            e.fix = unavailable_reason(choice) or e.fix
            raise
        return None, unavailable_reason()


def _proxy(ctx: Ctx, rush: Path, role: str, fps: float, size: tuple[int, int]) -> Path:
    """One decode of the rush: ``fps`` samples at ``size``, MJPEG 4:2:0 at high quality (about 50-100 kB a sample at
    960 px, so a one-hour rush needs 1-2 GB in the run folder while the stage runs; removed after)."""
    w, h = size
    r = fps_rational(fps)
    out = ctx.w("analyze") / f"{role}.mkv"
    out.parent.mkdir(parents=True, exist_ok=True)
    vf = f"fps={r.numerator}/{r.denominator},scale={w}:{h}:flags=area,format=yuvj420p"
    _ffmpeg(["-y", "-i", rush, "-map", "0:v:0", "-an", "-vf", vf, "-c:v", "mjpeg", "-q:v", 2, out])
    return out


def analyze_rush(ctx: Ctx, rush: Path, role: str, offset: float, bound, reason: str | None) -> dict:  # noqa: ANN001
    fps, width = float(ctx.p("analyze.fps")), int(ctx.p("analyze.width"))
    vs = video_stream(probe(rush))
    if vs is None:
        raise StageFailed(f"{rush.name} has no video stream")
    src_fps = fps_of(vs)
    disp = display_size(rush)
    size = proxy_size(disp, width)
    proxy = _proxy(ctx, rush, role, fps, size)
    try:
        rows: list[dict] = []
        if bound is not None:
            res = bound.run(FaceReq(rush=proxy, fps=fps, width=width), ctx)
            try:
                rows = read_rows(Path(res.path))
            finally:
                scratch = Path(res.path).parent
                if scratch.parent == ctx.work / "scratch":
                    shutil.rmtree(scratch, ignore_errors=True)
        diffs = frame_diffs(decode(proxy, fps, max(2, width // 2), "gray"))
    finally:
        proxy.unlink(missing_ok=True)
    cuts = cut_samples(diffs)
    track = build_track(rows, fps, cuts)
    for s in track:
        s["t"] = round(s["t"] - offset, 4)
    stats = face_stats(rows, track)
    fr = [s for s in track if s["box"]]
    scenes = []
    for i in cuts:
        frame, score = refine_cut(rush, (i - 1) / fps, i / fps, src_fps, disp)
        scenes.append({"t": round(frame / src_fps - offset, 4), "frame": frame, "score": round(max(score, float(diffs[i])), 4)})
    act = activity_per_second(diffs, fps)
    return {
        "rush": rush.name,
        "offset": offset,
        "samples": len(diffs),
        "size": list(size),
        "face_engine": bound.manifest.id if bound is not None else None,
        "face_reason": reason,
        "faces": track,
        "face_stats": stats,
        "frontal": {
            "share": round(sum(s["frontal"] for s in fr) / len(track), 4) if track else 0.0,
            "of_faces": round(sum(s["frontal"] for s in fr) / len(fr), 4) if fr else 0.0,
            "yaw_max": YAW_FRONTAL,
            "pitch_max": PITCH_FRONTAL,
        },
        "activity": [{"t": round(s - offset, 4), "value": v} for s, v in enumerate(act)],
        "scenes": scenes,
    }


@stage(
    "analyze",
    reads=[
        "analyze",
        "face",
        "plugins.allow",
        "hardware.accel",
        "hardware.remote",
        "hardware.remote_families",
        "models.auto_fetch_core",
    ],
    inputs=_inputs,
    outputs=["work/analysis.json"],
    tool="ffmpeg",
    engine="face",
    needs=["work/ingest.json"],
    writes=["work/analyze/**"],
    share=True,
)
def analyze(ctx: Ctx) -> None:
    """Face track (face port) and screen activity per rush with picture, on a low-rate proxy."""
    ing = read_artifact(ctx.w("ingest.json"), "ingest")
    bound, reason = _select_face(ctx)
    if reason and (ctx.p("face.engine", "auto") or "auto") == "auto":
        need = missing_models()
        if need and degraded(ctx, need, "analyze: no face engine, face tracks stay empty"):
            bound, reason = _select_face(ctx)  # models.auto_fetch_core fetched them
    if reason:
        log(f"analyze: no face engine ({reason}); face tracks stay empty")
        ctx.state.setdefault("stages", {}).setdefault("analyze", {})["face_reason"] = reason
    offsets = ing.get("offsets") or {}
    out: dict[str, dict] = {}
    for role in ROLES:
        p = ing.get(role)
        if not p:
            continue
        r = analyze_rush(ctx, Path(p), role, float(offsets.get(role, 0.0) or 0.0), bound, reason)
        out[role] = r
        st = r["face_stats"]
        log(
            f"analyze: {role} {r['samples']} samples, face {st['present']:.0%} (raw {st['found']:.0%}),"
            f" frontal {r['frontal']['share']:.0%}, {len(r['scenes'])} cut(s)"
        )
    shutil.rmtree(ctx.w("analyze"), ignore_errors=True)
    doc = {"fps": float(ctx.p("analyze.fps")), "width": int(ctx.p("analyze.width")), "rushes": out}
    write_artifact(ctx.w("analysis.json"), "analysis", doc)
