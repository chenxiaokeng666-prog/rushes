"""matte: a soft subject alpha for every kept piece that shows a face (DESIGN 10.6, ADR 0009).

Runs the ``matte`` port (``matte.engine``; ``birefnet`` by default, ``mediapipe`` for speed) on the camera rush (the
take's ``cam`` file when it has one, else ``main``), one EDL piece at a time. Each request is the piece's **source**
frame range (`rushes.range_cache.piece_range`, after the rush's sync offset), so the range cache serves every piece an
edit did not touch. Writes ``work/matte/<piece>.mkv`` (FFV1 gray16le, exactly the piece's frames, the rush's size) and
``work/matte.json`` (``rushes.matte/1``).

Pieces where the analyze face track has no face at any sample are skipped with a recorded reason (a screen-only piece
or a camera pointed away gets no matte, never an empty subject). Without a face track (analyze skipped or no face
engine) every piece is matted. Off by default (``matte.enabled = false``): then only an empty record is written.

Two measurements per piece feed the qa gates (`matte_gates`): ``stability``, the mean share of pixels whose alpha
crosses 0.5 between consecutive frames, counted only where the camera is static (no scene cut between the two frames
and the analyze activity of that second at most ``STATIC_ACTIVITY``), and ``area``, the mean share of the frame with
alpha >= 0.5 over frames whose face track sample has a face.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np

from ..artifacts import read_artifact, write_artifact
from ..engines.matte import MatteReq, read_alpha
from ..media import fps_of, probe, video_stream
from ..pipeline import Ctx, StageFailed, stage
from ..range_cache import piece_range
from ..timeline import load_pieces
from ..util import log

DIR = "matte"
# Mean luma difference per second (analyze activity, 0..1) above which the camera counts as moving. A seated talking
# head measures about 0.005-0.03 on the benchmark clip; a pan or a handheld camera far more.
STATIC_ACTIVITY = 0.04


def _inputs(ctx: Ctx) -> list[Path]:
    paths = [ctx.w("ingest.json"), ctx.w("edl.json"), ctx.w("analysis.json")]
    try:
        ing = json.loads(ctx.w("ingest.json").read_text())
    except (OSError, ValueError):
        return paths
    role = _role(ing)
    return paths + ([Path(ing[role])] if ing.get(role) and Path(ing[role]).is_file() else [])


def _role(ing: dict) -> str:
    return "cam" if ing.get("cam") else "main"


# ------------------------------------------------------------------------------------------------- measurements
def alpha_stats(path: Path, static: list[bool], face: list[bool]) -> dict:
    """``stability`` (pixels crossing 0.5 per frame, over consecutive pairs of static frames) and ``area`` (share with
    alpha >= 0.5, over frames with a face) of an alpha file; None where no frame qualifies. Rounded to 5 places."""
    flips: list[float] = []
    areas: list[float] = []
    prev = None
    for i, a in enumerate(read_alpha(path)):
        on = a >= 0.5
        if i < len(face) and face[i]:
            areas.append(float(on.mean()))
        if prev is not None and i < len(static) and static[i] and static[i - 1]:
            flips.append(float(np.count_nonzero(on != prev)) / on.size)
        prev = on
    return {
        "stability": round(float(np.mean(flips)), 5) if flips else None,
        "area": round(float(np.mean(areas)), 5) if areas else None,
    }


def matte_gates(doc: dict, max_flicker: float, min_area: float) -> tuple[dict[str, bool], dict]:
    """qa gates on ``matte.json``: ``matte_stability`` (every measured piece at most ``max_flicker``) and ``matte_empty``
    (every piece with a face covers at least ``min_area`` of the frame). No gates when no piece was matted."""
    done = {k: p for k, p in (doc.get("pieces") or {}).items() if not p.get("skipped")}
    if not done:
        return {}, {}
    unstable = sorted(k for k, p in done.items() if p.get("stability") is not None and p["stability"] > max_flicker)
    empty = sorted(k for k, p in done.items() if p.get("area") is not None and p["area"] < min_area)
    stab = [p["stability"] for p in done.values() if p.get("stability") is not None]
    info = {
        "matte": {
            "pieces": len(done),
            "skipped": sorted(k for k, p in (doc.get("pieces") or {}).items() if p.get("skipped")),
            "worst_stability": max(stab) if stab else None,
            "max_stability": max_flicker,
            "min_area": min_area,
            "unstable": unstable,
            "empty": empty,
        }
    }
    return {"matte_stability": not unstable, "matte_empty": not empty}, info


# ------------------------------------------------------------------------------------------------- the stage
def _frame_flags(rush: dict | None, s0: int, n: int, fps: float, offset: float) -> tuple[list[bool], list[bool]]:
    """Per frame of a range: (static camera, face present), from the analyze record of the rush (Take time)."""
    if not rush:
        return [True] * n, [True] * n
    faces = rush.get("faces") or []
    act = {int(round(a["t"])): float(a["value"]) for a in rush.get("activity") or []}
    cuts = sorted(float(s["t"]) for s in rush.get("scenes") or [])
    times = [(s0 + i) / fps - offset for i in range(n)]
    if faces:
        ft = np.array([s["t"] for s in faces], float)
        has = np.array([s["box"] is not None for s in faces], bool)
        j = np.clip(np.searchsorted(ft, times), 1, len(ft) - 1) if len(ft) > 1 else np.zeros(n, int)
        if len(ft) > 1:
            j = np.where(np.abs(ft[j - 1] - times) <= np.abs(ft[j] - times), j - 1, j)
        face = [bool(has[q]) for q in j]
    else:
        face = [True] * n
    static = []
    for i, t in enumerate(times):
        moving = act.get(int(np.floor(t)), 0.0) > STATIC_ACTIVITY
        cut = i > 0 and any(times[i - 1] < c <= t for c in cuts)
        static.append(not moving and not cut)
    return static, face


def _has_face(rush: dict | None, t0: float, t1: float) -> bool | None:
    """Whether any face track sample in [t0, t1) (Take time) has a face; None without a face track."""
    if not rush or not rush.get("face_engine"):
        return None
    inside = [s for s in rush.get("faces") or [] if t0 <= s["t"] < t1]
    if not inside:  # a piece shorter than the sample spacing: the nearest sample decides
        faces = rush.get("faces") or []
        if not faces:
            return False
        inside = [min(faces, key=lambda s: abs(s["t"] - (t0 + t1) / 2))]
    return any(s["box"] is not None for s in inside)


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    tmp.unlink(missing_ok=True)
    try:
        os.link(src, tmp)
    except OSError:
        shutil.copy2(src, tmp)
    os.replace(tmp, dst)


@stage(
    "matte",
    reads=["matte", "plugins.allow", "hardware.accel", "cache.range_max_gb"],
    inputs=_inputs,
    outputs=["work/matte.json"],
    tool="ffmpeg",
    engine="matte",
)
def matte(ctx: Ctx) -> None:
    """Soft subject alpha per kept piece with a face (matte port), cached per source range."""
    out_dir = ctx.w(DIR)
    if not ctx.p("matte.enabled", False):
        shutil.rmtree(out_dir, ignore_errors=True)
        doc = {"rush": None, "role": None, "engine": None, "reason": "matte.enabled = false", "pieces": {}}
        write_artifact(ctx.w("matte.json"), "matte", doc)
        log("matte: disabled (matte.enabled = false)")
        return
    ing = read_artifact(ctx.w("ingest.json"), "ingest")
    edl = read_artifact(ctx.w("edl.json"), "edl")
    role = _role(ing)
    placed = load_pieces(ctx, role)
    rush_path, offset = (placed[0][1], placed[0][2]) if placed else (Path(ing[role]), 0.0)
    vs = video_stream(probe(rush_path))
    if vs is None:
        raise StageFailed(f"matte: {rush_path.name} has no video stream", fix="check the camera file; re-run ingest")
    fps = fps_of(vs)
    out_fps = float(edl.get("out_fps") or edl.get("fps") or fps)
    analysis = read_artifact(ctx.w("analysis.json"), "analysis") if ctx.w("analysis.json").exists() else None
    rush = ((analysis or {}).get("rushes") or {}).get(role)
    face_track = bool(rush and rush.get("face_engine"))
    if not face_track:
        log("matte: no face track for this rush (analyze skipped or no face engine); matting every piece")
    bound = ctx.engines.select("matte")
    out_dir.mkdir(parents=True, exist_ok=True)
    recs: dict[str, dict] = {}
    for k, (p, _, _) in enumerate(placed):
        key = f"{k:04d}"
        s0, s1 = piece_range(p, fps, out_fps, offset=offset)
        dst = out_dir / f"{key}.mkv"
        if _has_face(rush, p.src0, p.src1) is False:
            dst.unlink(missing_ok=True)
            reason = f"no face in the face track for {p.src0:.2f}-{p.src1:.2f} s"
            recs[key] = {"engine": None, "backend": None, "frames": s1 - s0, "src": [s0, s1]}
            recs[key] |= {"stability": None, "area": None, "skipped": reason}
            log(f"matte: piece {key} skipped ({reason})")
            continue
        res = bound.run(MatteReq(rush=rush_path, f0=s0, f1=s1, fps=fps, seed_mask=None), ctx)
        if int(res.frames) != s1 - s0:
            raise StageFailed(f"matte: piece {key} has {res.frames} alpha frames, {s1 - s0} needed")
        _link(Path(res.alpha), dst)
        static, face = _frame_flags(rush if face_track else None, s0, s1 - s0, fps, offset)
        stats = alpha_stats(dst, static, face)
        recs[key] = {"engine": bound.manifest.id, "backend": bound.backend, "frames": s1 - s0}
        recs[key] |= {"src": [s0, s1], **stats}
        log(f"matte: piece {key} {s1 - s0} frames, stability {stats['stability']}, area {stats['area']}")
    for f in out_dir.glob("*.mkv"):
        if f.stem not in recs or recs[f.stem].get("skipped"):
            f.unlink(missing_ok=True)
    doc = {"rush": rush_path.name, "role": role, "engine": bound.manifest.id, "reason": None, "face_track": face_track}
    doc["pieces"] = recs
    write_artifact(ctx.w("matte.json"), "matte", doc)
    done = sum(1 for r in recs.values() if not r.get("skipped"))
    log(f"matte: {done}/{len(recs)} piece(s) matted with {bound.manifest.id}")
