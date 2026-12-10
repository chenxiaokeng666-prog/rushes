"""matte: a soft subject alpha for every kept piece that shows a face (DESIGN 10.6, ADR 0009).

Runs the ``matte`` port (``matte.engine``; ``birefnet`` by default, ``mediapipe`` for speed) on the camera rush (the
take's ``cam`` file when it has one, else ``main``), one EDL piece at a time, **at the output rate**: each request is
the piece's frames on the rush conformed to ``out_fps`` from its start (`rushes.range_cache.piece_range(piece, out_fps,
out_fps, offset)`, after the rush's sync offset), the grid render cuts on, so alpha frame ``i`` is the picture of output
frame ``piece.f0 + i`` for any rush rate or VFR source. Rush positions do not move when an earlier piece changes, so the
range cache serves every piece an edit did not touch. Writes ``work/matte/<piece>.mkv`` (FFV1 gray16le, exactly
``piece.frames`` frames at ``out_fps``, the rush's size) and ``work/matte.json`` (``rushes.matte/1``, with the rate).

Skipped with a recorded reason, never matted as an empty subject:

- pieces outside the rush's coverage: starting before the rush does (a camera started late) or ending more than
  ``TAIL_CLONE`` frames after its last frame (render clones at most that many);
- pieces where the analyze face track has no face at any sample (screen-only pieces, a camera pointed away). Without a
  face track (analyze skipped or no face engine) every covered piece is matted.

Off by default (``matte.enabled = false``): then only an empty record is written.

``matte.refine`` (`resolve_refine`), experimental and ``off`` by default (on the benchmark clip it narrows the band
but leaves visible seams and carved holes; docs/stages/matte.md): ``auto`` refines the alpha of a coarse engine
(``COARSE_MATTES``: ``matte/mediapipe``) with `rushes.picture.refine.refine` (``colour``: the soft band re-estimated from the frame's
local subject and background colours) before it is stored and measured, and leaves every other engine's alpha alone
(``off``). The engine's range cache never sees the setting (its alpha is refined after), a refined piece is cached in
the range cache in its own right (``matte-refine``), and the stage key holds the resolved value, dropped when it is
``off``, so a BiRefNet run keys exactly as it did before the setting existed.

Two measurements per piece feed the qa gates (`matte_gates`): ``stability``, the mean share of pixels whose alpha
crosses 0.5 between consecutive frames, counted only over **static** pairs (no scene cut between the two frames and
the analyze activity of the rush second holding the frame at most ``STATIC_ACTIVITY``; with no analyze record every
frame counts as static), and ``area``, the mean share of the frame with alpha >= 0.5 over frames whose nearest face
track sample has a face (every frame without a face track).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import shutil
import threading
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from pathlib import Path

import numpy as np

from ..artifacts import read_artifact, write_artifact
from ..cache import hashes_memo, rush_hash
from ..engines import BoundEngine, EngineError
from ..engines.matte import (
    MIN_FRAMES,
    TAIL_CLONE,
    MatteReq,
    decode_range,
    frame_budget,
    matte_budget,
    read_alpha,
    release_models,
    write_alpha,
)
from ..engines.ports import FALLBACK_KINDS
from ..media import fps_rational, probe, video_stream
from ..pipeline import Ctx, StageFailed, stage
from ..pipeline import cancelled as run_cancelled
from ..profiles import COARSE_MATTES
from ..range_cache import DEFAULT_MAX_GB, RangeCache, default_root, piece_range
from ..timeline import load_pieces, output_fps
from ..util import log

DIR = "matte"
# Mean luma difference per second (analyze activity, 0..1) above which the camera counts as moving. A seated talking
# head measures about 0.005-0.03 on the benchmark clip; a pan or a handheld camera far more.
STATIC_ACTIVITY = 0.04
CHECK_EVERY = 5  # the refinement's blockiness is measured on every 5th frame (its area loss on every frame)
REFINE_ALGO = "matte-refine/2"  # bump when picture.refine changes its pixels (range cache key of refined pieces)
PIPELINE_AHEAD = 2  # the piece being posted plus at most two upload/infer pieces
PIPELINE_FRAMES = 16  # useful queue depth per concurrent piece; each task's internal plan is capped to its share


def _pipeline_bytes(frames: int, width: int, height: int, overlap: int = 0) -> int:
    """Conservative bytes represented by a queued piece: its RGB frames, including range-cache overlap."""
    queued = max(MIN_FRAMES, min(PIPELINE_FRAMES, frames + 2 * overlap))
    return queued * max(1, width) * max(1, height) * 3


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
    (every piece with a face covers at least ``min_area`` of the frame). With a refined piece also
    ``matte_refine_area`` (the refinement lost at most `picture.refine.MAX_AREA_LOSS` of the coarse subject) and
    ``matte_refine_blocks`` (it added no block structure: blockiness at most ``MAX_BLOCKINESS``). No gates when no piece
    was matted."""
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
    gates = {"matte_stability": not unstable, "matte_empty": not empty}
    refined = {k: p for k, p in done.items() if p.get("refine")}
    if refined:  # a refinement must not cut the subject away or draw blocks, whatever the blur's band gate says
        from ..picture.refine import MAX_AREA_LOSS, MAX_BLOCKINESS  # noqa: PLC0415

        lost = sorted(k for k, p in refined.items() if float(p.get("refine_area_loss") or 0.0) > MAX_AREA_LOSS)
        blocky = sorted(k for k, p in refined.items() if float(p.get("refine_blockiness") or 1.0) > MAX_BLOCKINESS)
        gates |= {"matte_refine_area": not lost, "matte_refine_blocks": not blocky}
        info["matte"] |= {
            "refine_area_loss_max": MAX_AREA_LOSS,
            "refine_blockiness_max": MAX_BLOCKINESS,
            "refine_area_lost": lost,
            "refine_blocky": blocky,
        }
    return gates, info


# ------------------------------------------------------------------------------------------------- the stage
def _frame_flags(rush: dict | None, s0: int, n: int, fps: float, offset: float) -> tuple[list[bool], list[bool]]:
    """Per frame of a range on the rush at ``fps`` (frames ``s0 .. s0 + n``): (static camera, face present).

    Static: the analyze activity of the rush second holding the frame (``floor(rush time)``) is at most
    ``STATIC_ACTIVITY`` and no scene cut falls since the previous frame. Activity and cuts are used whenever there is
    an analyze record; the face samples only when the record has a face track (``face_engine``), else every frame
    counts as having a face. Without a record every frame is static and has a face."""
    if not rush:
        return [True] * n, [True] * n
    roff = float(rush.get("offset", offset) or 0.0)
    act = {int(round(float(a["t"]) + roff)): float(a["value"]) for a in rush.get("activity") or []}  # rush seconds
    cuts = sorted(float(s["t"]) for s in rush.get("scenes") or [])  # Take time
    rush_t = [(s0 + i) / fps for i in range(n)]
    times = [t - offset for t in rush_t]  # Take time
    faces = (rush.get("faces") or []) if rush.get("face_engine") else []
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
        moving = act.get(int(np.floor(rush_t[i] + 1e-9)), 0.0) > STATIC_ACTIVITY
        cut = i > 0 and any(times[i - 1] < c <= t for c in cuts)
        static.append(not moving and not cut)
    return static, face


def rush_frames(path: Path, fps: float) -> int:
    """Frames of a rush conformed to ``fps`` from its start: its video's end time (relative to the file's start, as
    ffmpeg's timestamps are) times ``fps``, rounded."""
    info = probe(path)
    vs = video_stream(info) or {}
    fmt = info.get("format") or {}
    start = float(fmt.get("start_time") or 0.0)
    v0 = float(vs.get("start_time") or start)
    dur = vs.get("duration") or fmt.get("duration") or 0.0
    return max(0, round((v0 - start + float(dur)) * fps))


def _coverage(p, raw0: int, n_rush: int, role: str, fps: float) -> str | None:  # noqa: ANN001
    """Why a piece's frames ``raw0 .. raw0 + p.frames`` (rush frames at ``fps``, before clamping) are not all on the
    rush, or None. Up to ``TAIL_CLONE`` frames past its end are fine: render clones the last frame."""
    if raw0 < 0:
        return f"before the {role} rush starts ({raw0 / fps:+.2f} s on the rush; the take begins earlier than it)"
    if raw0 + p.frames > n_rush + TAIL_CLONE:
        return (
            f"outside the {role} rush: needs frames {raw0}-{raw0 + p.frames} at {fps:g} fps, the rush has {n_rush}"
            f" (+{TAIL_CLONE} cloned)"
        )
    return None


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


# ------------------------------------------------------------------------------------------------- refine
def resolve_refine(value: str | None, engine_id: str) -> str:
    """``matte.refine`` as it runs: ``off`` (the default, also when unset) and a method named outright are kept;
    ``auto`` is ``colour`` over a coarse engine (``COARSE_MATTES``) and ``off`` over every other."""
    v = str(value or "off")
    if v != "auto":
        return v
    return "colour" if engine_id in COARSE_MATTES else "off"


def _key_values(ctx: Ctx, values: dict) -> dict:
    """The stage key's profile values with ``matte.refine`` resolved for the engine in front; dropped when ``off``."""
    raw = values.get("matte.refine")
    if raw in (None, "off") or not values.get("matte.enabled"):
        # off (the default) never selects an engine: key computation stays free and never touches a remote worker
        return {k: v for k, v in values.items() if k != "matte.refine"}
    if raw != "auto":
        return values  # a method named outright runs whatever the engine
    try:
        engine_id = ctx.engines.select("matte", probe=True).manifest.id
    except Exception:  # noqa: BLE001 - no engine here: the stage fails at run time; keep the raw value in the key
        return values
    method = resolve_refine(values["matte.refine"], engine_id)
    out = {k: v for k, v in values.items() if k != "matte.refine"}
    return out if method == "off" else out | {"matte.refine": method}


def _sha(path: Path) -> str:
    h = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _refine_piece(
    ctx: Ctx, cache: RangeCache, rhash: str, rush: Path, s0: int, s1: int, fps: float, dst: Path, method: str
) -> tuple[bool, dict]:
    """Refine the alpha at ``dst`` (the engine's, frames ``s0 .. s1`` of ``rush`` at ``fps``) in place, from the range
    cache when the same alpha was refined before. Returns ``(hit, checks)``: the harm checks against the coarse alpha
    (`picture.refine.refine_checks`, the worst ``area_loss`` over every frame and the worst ``blockiness`` over every
    ``CHECK_EVERY``-th frame), stored with the cached piece."""
    from ..engines.face import display_size  # noqa: PLC0415
    from ..picture.refine import refine, refine_checks  # noqa: PLC0415

    material = {"algo": REFINE_ALGO, "method": method, "alpha": _sha(dst), "fps": str(fps_rational(fps))}
    key = cache.key(rhash, s0, s1, REFINE_ALGO, material, engine="matte-refine")
    hit = cache.get(key)
    meta = ((cache.record(key) or {}).get("meta") or {}) if hit is not None else {}
    if hit is not None and "area_loss" in meta:
        _link(hit, dst)
        return True, {"area_loss": meta["area_loss"], "blockiness": meta["blockiness"]}
    tmp = ctx.w("scratch") / f"matte-refine-{os.getpid()}-{dst.stem}.mkv"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    worst = {"area_loss": 0.0, "blockiness": 1.0}

    from ..compute import split  # noqa: PLC0415

    # source decode, alpha decode and alpha encode run at once: they split the stage's share, not each take all of it
    dec_t, alpha_t, enc_t = split((2, 1, 1))

    def refined():  # noqa: ANN202
        for i, (f, a) in enumerate(zip(decode_range(rush, s0, s1, fps, threads_=dec_t), read_alpha(dst, threads_=alpha_t))):
            out = refine(f, a, method)
            c = refine_checks(a, out, blocks=i % CHECK_EVERY == 0)
            worst["area_loss"] = max(worst["area_loss"], c["area_loss"])
            worst["blockiness"] = max(worst["blockiness"], c["blockiness"])
            yield out

    n = write_alpha(tmp, refined(), display_size(rush), fps, threads_=enc_t)
    if n != s1 - s0:
        tmp.unlink(missing_ok=True)
        raise StageFailed(f"matte: refining piece {dst.stem} gave {n} frames; the piece has {s1 - s0}")
    _link(tmp, dst)
    cache.put(key, tmp, meta=dict(worst))
    return False, worst


@stage(
    "matte",
    reads=[
        "matte",
        "plugins.allow",
        "hardware.accel",
        "hardware.remote",
        "hardware.remote_families",
        "cache.range_max_gb",
    ],
    inputs=_inputs,
    outputs=["work/matte.json"],
    tool="ffmpeg",
    engine="matte",
    key_values=_key_values,
    needs=["work/ingest.json", "work/edl.json", "work/analysis.json"],
    writes=["work/matte/**"],
    cpu_cost=4,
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
    stream = video_stream(probe(rush_path))
    if stream is None:
        raise StageFailed(f"matte: {rush_path.name} has no video stream", fix="check the camera file; re-run ingest")
    out_fps = output_fps(edl, ing)
    n_rush = rush_frames(rush_path, out_fps)
    analysis = read_artifact(ctx.w("analysis.json"), "analysis") if ctx.w("analysis.json").exists() else None
    rush = ((analysis or {}).get("rushes") or {}).get(role)
    face_track = bool(rush and rush.get("face_engine"))
    if not face_track:
        log("matte: no face track for this rush (analyze skipped or no face engine); matting every covered piece")
    bound = ctx.engines.select("matte")
    method = resolve_refine(ctx.p("matte.refine", "off"), bound.manifest.id)
    cache = rhash = None
    if method != "off":
        cap = ctx.p("cache.range_max_gb")
        cache = RangeCache(default_root(), DEFAULT_MAX_GB if cap is None else float(cap))
        rhash = rush_hash(rush_path, hashes_memo(ctx.outdir))
        counts = bound.record(ctx).setdefault("refine_cache", {"hits": 0, "misses": 0})
        log(f"matte: refine {method} over {bound.manifest.id} (matte.refine = {ctx.p('matte.refine', 'off')})")
    out_dir.mkdir(parents=True, exist_ok=True)
    recs: dict[str, dict] = {}
    total = sum(q.frames for q, _, _ in placed)
    work = []
    before = 0
    for k, (p, _, _) in enumerate(placed):
        raw0 = round((p.src0 + offset) * out_fps)
        s0, s1 = piece_range(p, out_fps, out_fps, offset=offset)
        reason = _coverage(p, raw0, n_rush, role, out_fps)
        if reason is None and _has_face(rush, p.src0, p.src1) is False:
            reason = f"no face in the face track for {p.src0:.2f}-{p.src1:.2f} s"
        work.append((k, p, raw0, s0, s1, reason, before))
        before += p.frames

    runnable = [item for item in work if item[5] is None]
    width, height = int(stream["width"]), int(stream["height"])
    fallback_lock = threading.Lock()

    def run_all(active: BoundEngine) -> None:
        nonlocal counts
        recs.clear()
        if cache is not None:
            counts = active.record(ctx).setdefault("refine_cache", {"hits": 0, "misses": 0})
        client = getattr(active.engine, "client", None) if active.backend.startswith("remote:") else None
        cancel_remote = getattr(active.engine, "cancel_all", None) or (client.cancel_all if client is not None else None)
        cancel_hooks = None
        if cancel_remote is not None:
            cancel_hooks = ctx._shared.setdefault("cancel_hooks", set())
            cancel_hooks.add(cancel_remote)
        executor = ThreadPoolExecutor(1 + PIPELINE_AHEAD, thread_name_prefix="rushes-matte-piece") if client else None
        futures: dict[int, Future] = {}
        weights: dict[int, int] = {}
        active_ranges: set[tuple[int, int]] = set()
        submit_at = used = 0
        failed = threading.Event()
        failure_lock = threading.Lock()
        fallback_errors: list[EngineError] = []
        overlap = math.ceil(active.manifest.overlap_s * out_fps - 1e-9)

        def run_piece(item):  # noqa: ANN001,ANN202
            k, p, _, s0, s1, _, before_piece = item
            if failed.is_set() or run_cancelled(ctx):
                raise KeyboardInterrupt("matte run cancelled before the remote call")
            with ctx.events.stage_thread(ctx.stage):
                with ctx.events.piece(
                    piece=k,
                    pieces=len(placed),
                    before=before_piece,
                    frames=p.frames,
                    total=total,
                    t_out0=p.out0,
                    fps=out_fps,
                    kind="matte",
                    source=rush_path,
                    src_t0=s0 / out_fps,
                ):
                    limit = _pipeline_bytes(p.frames, width, height, overlap) if client is not None else matte_budget()
                    with frame_budget(limit):
                        req = MatteReq(rush=rush_path, f0=s0, f1=s1, fps=out_fps, seed_mask=None)
                        return active.run(req, ctx)

        def stop_peers(future: Future) -> None:
            if future.cancelled():
                return
            try:
                error = future.exception()
            except BaseException:
                error = True
            if error is not None:
                if isinstance(error, EngineError) and error.kind in FALLBACK_KINDS and error.fallback:
                    with failure_lock:
                        if not fallback_errors:
                            fallback_errors.append(error)
                failed.set()
                if cancel_remote is not None:
                    cancel_remote()

        def fill() -> None:
            nonlocal submit_at, used
            if executor is None:
                return
            budget = matte_budget()
            while submit_at < len(runnable) and len(futures) < 1 + PIPELINE_AHEAD and not failed.is_set():
                item = runnable[submit_at]
                k, p = item[0], item[1]
                span = (item[3], item[4])
                weight = _pipeline_bytes(p.frames, width, height, overlap)
                if futures and (used + weight > budget or span in active_ranges):
                    break
                future = executor.submit(run_piece, item)
                future.add_done_callback(stop_peers)
                futures[k], weights[k] = future, weight
                active_ranges.add(span)
                used += weight
                submit_at += 1

        fill()
        pipeline_ok = False
        try:
            for k, p, raw0, s0, s1, reason, before in work:
                key = f"{k:04d}"
                dst = out_dir / f"{key}.mkv"
                if reason:
                    dst.unlink(missing_ok=True)
                    recs[key] = {
                        "engine": None,
                        "backend": None,
                        "fps": out_fps,
                        "frames": p.frames,
                        "src": [raw0, raw0 + p.frames],
                    }
                    recs[key] |= {"stability": None, "area": None, "skipped": reason}
                    log(f"matte: piece {key} skipped ({reason})")
                    done = before + p.frames
                    ctx.events.progress(piece=k, pieces=len(placed), frames=done, fraction=done / max(1, total))
                    continue
                if executor is None:
                    res = run_piece((k, p, raw0, s0, s1, reason, before))
                else:
                    while True:
                        try:
                            res = futures[k].result(timeout=0.2)
                            break
                        except TimeoutError:
                            if run_cancelled(ctx):
                                raise KeyboardInterrupt("matte run cancelled") from None
                    used -= weights.pop(k)
                    futures.pop(k)
                    active_ranges.discard((s0, s1))
                    fill()
                if int(res.frames) != p.frames:
                    raise StageFailed(f"matte: piece {key} has {res.frames} alpha frames; the piece has {p.frames}")
                _link(Path(res.alpha), dst)
                if cache is not None:
                    hit, checks = _refine_piece(ctx, cache, rhash or "", rush_path, s0, s1, out_fps, dst, method)
                    counts["hits" if hit else "misses"] += 1
                static, face = _frame_flags(rush, s0, p.frames, out_fps, offset)
                stats = alpha_stats(dst, static, face)
                recs[key] = {"engine": active.manifest.id, "backend": active.backend, "fps": out_fps, "frames": p.frames}
                recs[key] |= {"src": [s0, s1], **stats}
                if cache is not None:
                    recs[key] |= {"refine": method, "refine_area_loss": checks["area_loss"]}
                    recs[key]["refine_blockiness"] = checks["blockiness"]
                log(f"matte: piece {key} {p.frames} frames, stability {stats['stability']}, area {stats['area']}")
                m = p.frames // 2 / out_fps
                ctx.events.frame(rush_path, t=s0 / out_fps + m, alpha=dst, alpha_t=m, kind="matte", piece=k, t_out=p.out0 + m)
                done = before + p.frames
                ctx.events.progress(piece=k, pieces=len(placed), frames=done, fraction=done / max(1, total))
            pipeline_ok = True
        finally:
            if executor is not None:
                if not pipeline_ok:
                    failed.set()
                    if cancel_remote is not None:
                        cancel_remote()
                    for future in futures.values():
                        future.cancel()
                executor.shutdown(wait=True, cancel_futures=True)
                if not pipeline_ok and cancel_remote is not None:
                    cancel_remote()
                if cancel_remote is not None and cancel_hooks is not None:
                    cancel_hooks.discard(cancel_remote)
            if not pipeline_ok and fallback_errors and not run_cancelled(ctx):
                raise fallback_errors[0]

    try:
        if bound.backend.startswith("remote:"):
            remote_bound = copy.copy(bound)
            if isinstance(remote_bound, BoundEngine):
                remote_bound.backends = (bound.backend,)
                remote_bound.local = None
                remote_bound.notices = list(bound.notices)
            try:
                run_all(remote_bound)
            except EngineError as error:
                if error.kind not in FALLBACK_KINDS or not error.fallback:
                    raise
                with fallback_lock:
                    local = bound.local or ctx.engines.select("matte", remote="off")
                    stage_rec = bound.record(ctx)
                    stage_rec.clear()  # completed peers are discarded; the finished record names one backend only
                    dest = f"{local.manifest.id}:{local.backend}"
                    stage_rec["fallbacks"] = [{"from": f"{bound.manifest.id}:{bound.backend}", "to": dest, "kind": error.kind}]
                    notice = error.renotice(local.manifest.id, local.backend) if error.renotice is not None else error.notice
                    if notice is not None:
                        stage_rec["notices"] = [{**notice, "to": dest}]
                    log(
                        f"{bound.manifest.id}: {error.kind} on {bound.backend} ({error.message}); "
                        f"re-running every matte piece with {local.manifest.id} on {local.backend}"
                    )
                    bound = local
                    run_all(bound)
        else:
            run_all(bound)
    finally:
        release_models()  # ONNX sessions are big (several GB on CPU): not kept past the stage
    if cache is not None:
        cache.gc()
    for f in out_dir.glob("*.mkv"):
        if f.stem not in recs or recs[f.stem].get("skipped"):
            f.unlink(missing_ok=True)
    doc = {"rush": rush_path.name, "role": role, "engine": bound.manifest.id, "reason": None, "face_track": face_track}
    doc["pieces"] = recs
    write_artifact(ctx.w("matte.json"), "matte", doc)
    done = sum(1 for r in recs.values() if not r.get("skipped"))
    log(f"matte: {done}/{len(recs)} piece(s) matted with {bound.manifest.id}")
