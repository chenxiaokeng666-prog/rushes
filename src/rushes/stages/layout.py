"""layout: presenter appearances, the camera full frame (``face``) at meaningful moments of a screen recording
(docs/stages/layout.md, ADR 0021).

Runs right after ``broll``: it needs the cut, the sentences, the chapters and the B-roll spans, and every later
picture stage reads its timeline (``work/layout.json``): camoverlay draws no card inside a face span and morphs its
card into it, moves places no move on the screen under it, captions keep clear of the camera face there. Placement
is ``rushes.layout.solve`` (pure, deterministic; every appearance an R2 decision ``layout:<hash>``; review vetoes
from edits.json ``layout`` come off last, pins enter the solve).

A sentence may show the face only when the camera rush covers it and the analyze face track sees a face there, and
never under a B-roll span. Per appearance it writes ``work/layout/face-NNNN.mkv``: exactly the span's frames of the
camera rush at the output rate, cropped to fill the frame round the median face (``rushes.layout.fill_crop``),
lossless FFV1, registered as a base-layer overlay (z 6: over the screen and B-roll layer, under the camera card,
graphics and captions). The transition: with ``layout.transition = "morph"`` and camoverlay on, camoverlay renders
it (the card grows into the frame, or a fade where no card shows); otherwise the face crossfades in and out over
``layout.transition_s``. The voice is the take's audio throughout.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from .. import layout as LAY
from .. import overlays
from ..artifacts import read_artifact, schema_id, write_artifact
from ..engines.face import display_size
from ..hardware import mezzanine_encoder
from ..media import count_frames, output_colour, probe, video_stream
from ..pipeline import Ctx, StageFailed, stage
from ..range_cache import piece_range
from ..render import ff
from ..timeline import TAIL_CLONE, from_dicts, load_pieces, output_fps, video_tail_clone_frames
from ..util import filter_script_flag, log
from .broll import broll_input, load_spans
from .matte import _coverage, _has_face, rush_frames

DIR = "layout"
Z = 6  # over the screen (and B-roll, z 5), under the camera card (10), graphics and captions
KEYS = ("mode", "close_beat", *LAY.NUMBERS)
CUES = LAY.CUE_LISTS


def layout_edits(ctx: Ctx) -> list[Path]:
    """``[work/edits_layout.json]``: the take's layout vetoes and pins (edits.json ``layout``) alone, rewritten only
    when they change; nothing (and no file) without one."""
    p = ctx.w("edits_layout.json")
    items = ctx.edits().get("layout") or []
    if not items:
        p.unlink(missing_ok=True)
        return []
    want = {"schema": schema_id("edits_layout"), "layout": items}
    try:
        same = json.loads(p.read_text()) == want
    except (OSError, ValueError):
        same = False
    if not same:
        write_artifact(p, "edits_layout", want)
    return [p]


def _inputs(ctx: Ctx) -> list[Path]:
    paths = [ctx.w(n) for n in ("ingest.json", "edl.json", "words.json", "sentences.json", "analysis.json")]
    if ctx.w("salience.json").exists():
        paths.append(ctx.w("salience.json"))
    paths += broll_input(ctx) + layout_edits(ctx)
    try:
        ing = json.loads(ctx.w("ingest.json").read_text())
    except (OSError, ValueError):
        return paths
    return paths + ([Path(ing["cam"])] if ing.get("cam") and Path(ing["cam"]).is_file() else [])


def load(ctx) -> dict | None:  # noqa: ANN001
    """work/layout.json, or None without it."""
    f = ctx.w("layout.json")
    return read_artifact(f, "layout") if f.exists() else None


def face_spans(ctx) -> list[dict]:  # noqa: ANN001
    """The placed appearances of work/layout.json (empty without the file or when none is placed)."""
    return list((load(ctx) or {}).get("appearances") or [])


def layout_input(ctx) -> list[Path]:  # noqa: ANN001
    """``[work/layout.json]`` for a stage that follows the face spans, only when one is placed: layout off (or no
    appearance) leaves that stage's key as it was."""
    try:
        return [ctx.w("layout.json")] if face_spans(ctx) else []
    except Exception:  # noqa: BLE001 - a broken artifact is reported when the stage reads it
        return [ctx.w("layout.json")]


def notices(doc: dict) -> list[str]:
    """What qa reports from ``layout.json`` as notices (never a failure): its warnings, with the beats to move or drop."""
    out = []
    for w in doc.get("warnings") or []:
        ids = ", ".join(w.get("ids") or [])
        out.append(f"layout: {w['what']}" + (f" (beats: {ids})" if ids else ""))
    return out


def morph_by_camoverlay(ctx: Ctx) -> bool:
    """True when camoverlay renders the transitions (``layout.transition = "morph"`` and camoverlay on)."""
    skip = set(ctx.p("stages.skip") or [])
    return (
        str(ctx.p("layout.transition") or "crossfade") == "morph"
        and bool(ctx.p("camoverlay.enabled", False))
        and "camoverlay" not in skip
    )


def _empty(ctx: Ctx, reason: str, mode: str | None = None) -> None:
    shutil.rmtree(ctx.w(DIR), ignore_errors=True)
    write_artifact(
        ctx.w("layout.json"), "layout", {"reason": reason, "mode": mode, "timeline": [], "appearances": [], "dropped": []}
    )
    log(f"layout: {reason}")


def blocked_intervals(ctx: Ctx, ing: dict, fps: float, track: dict | None) -> list[tuple[float, float, str]]:
    """Output intervals where the face may not show: B-roll spans, pieces the camera rush does not cover, pieces
    with no face in the camera's face track and, inside the others, every run of face track samples with no face."""
    out = [(float(b["out0"]), float(b["out1"]), f"under a B-roll span ({b['id']})") for b in load_spans(ctx)]
    placed = load_pieces(ctx, "cam")
    if not placed:
        return out
    cam_path, cam_off = placed[0][1], placed[0][2]
    n_rush = rush_frames(cam_path, fps)
    tail_clone = video_tail_clone_frames(ing, "cam", fps)
    for p, _, _ in placed:
        if p.frames <= 0:
            continue
        why = _coverage(p, round((p.src0 + cam_off) * fps), n_rush, "cam", fps, tail_clone)
        if why is None and _has_face(track, p.src0, p.src1) is False:
            why = "no face in the camera"
        if why:
            out.append((p.out0, p.out1, why))
        elif track and track.get("face_engine"):  # the presenter may leave the camera partway through a piece
            out += [
                (p.out0 + a - p.src0, p.out0 + b - p.src0, "no face in the camera") for a, b in no_face(track, p.src0, p.src1)
            ]
    return out


def no_face(track: dict, t0: float, t1: float) -> list[tuple[float, float]]:
    """Take-time runs inside ``[t0, t1)`` whose face track samples have no face; each sample stands for the time
    half way to its neighbours (the first and last reach the ends of the span)."""
    faces = sorted((s for s in track.get("faces") or [] if t0 <= s["t"] < t1), key=lambda s: s["t"])
    runs: list[tuple[float, float]] = []
    for k, smp in enumerate(faces):
        if smp["box"] is not None:
            continue
        a = t0 if k == 0 else (faces[k - 1]["t"] + smp["t"]) / 2
        b = t1 if k == len(faces) - 1 else (smp["t"] + faces[k + 1]["t"]) / 2
        if runs and abs(runs[-1][1] - a) < 1e-9:
            runs[-1] = (runs[-1][0], b)
        else:
            runs.append((a, b))
    return runs


def render_face(sources: list[dict], crop: tuple, size: tuple[int, int], fps: float, colour, dst: Path) -> None:  # noqa: ANN001
    """One appearance: the camera ``sources`` (``{path, f0, frames}`` at the output rate, in order) cropped and
    scaled to fill ``size``, lossless FFV1, exactly ``sum(frames)`` frames."""
    from ..engines.matte import PREROLL_S  # noqa: PLC0415
    from ..media import cfr_filter  # noqa: PLC0415

    W, H = size
    cx, cy, cw, ch = (int(v) for v in crop)
    n = sum(int(s["frames"]) for s in sources)
    enc = mezzanine_encoder("ffv1", "yuv420p")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".part" + dst.suffix)
    cmd = ["ffmpeg", "-v", "error", "-y", "-nostdin"]
    chains = []
    for k, s in enumerate(sources):
        f0 = int(s["f0"])
        ss = max(0.0, f0 / fps - PREROLL_S)
        cmd += (["-ss", f"{ss:.6f}"] if ss > 0 else []) + ["-i", str(s["path"])]
        vf = f"setpts=PTS+{ss:.6f}/TB," if ss > 0 else ""
        tail_clone = max(0, int(s.get("tail_clone", TAIL_CLONE)))
        vf += f"{cfr_filter(fps)},tpad=stop_mode=clone:stop={tail_clone},trim=start_pts={f0}:end_pts={f0 + int(s['frames'])},"
        vf += f"setpts=PTS-STARTPTS,crop={cw}:{ch}:{cx}:{cy},scale={W}:{H}:flags=lanczos,setsar=1,{colour.tag()},format=yuv420p"
        chains.append(f"[{k}:v:0]{vf}[s{k}]")
    graph = ";".join(chains)
    graph += ";" + "".join(f"[s{k}]" for k in range(len(sources))) + f"concat=n={len(sources)}:v=1:a=0[v]"
    gf = dst.with_suffix(".filter")
    gf.write_text(graph)
    cmd += [filter_script_flag(), str(gf), "-map", "[v]", "-an", *enc.cargs, *colour.args()]
    cmd += ["-pix_fmt", "yuv420p", "-fps_mode", "passthrough", "-frames:v", str(n), str(tmp)]
    r = ff.ffmpeg(cmd)
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise StageFailed(f"layout: face clip {dst.name} failed:\n{r.stderr[-1500:]}")
    got = count_frames(tmp)
    if got != n:
        tmp.unlink(missing_ok=True)
        raise StageFailed(f"layout: face clip {dst.name} has {got} frames, the span needs {n}", kind="gate_failed")
    tmp.replace(dst)
    gf.unlink(missing_ok=True)


def transition_frames(f0: int, f1: int, total: int, secs: float, fps: float) -> tuple[int, int]:
    """Frames of the morph in and out of a beat ``[f0, f1)``: ``secs`` each, at most a third of the beat, none at the
    very start or end of the video."""
    n = max(0, min(round(secs * fps), (f1 - f0) // 3))
    return (0 if f0 <= 0 else n), (0 if f1 >= total else n)


def cam_sources(
    placed: list,
    f0: int,
    f1: int,
    fps: float,
    cam_path: Path,
    cam_off: float,
    col,
    ctx: Ctx | None = None,
    prefer: str | None = None,
    tail_clone: int = TAIL_CLONE,
) -> list[dict]:  # noqa: ANN001
    """The camera frames of output frames ``[f0, f1)``: one source per piece it crosses."""
    out = []
    for k, (p, _, _) in enumerate(placed):
        a, z = max(f0, p.f0), min(f1, p.f1)
        if z <= a:
            continue
        s0, _ = piece_range(p, fps, fps, offset=cam_off)
        source, source_f0 = cam_path, s0 + (a - p.f0)
        processed_source = False
        if ctx is not None and prefer:
            processed = None
            if prefer == "bokeh":
                from .bokeh import bokeh_piece  # noqa: PLC0415

                processed = bokeh_piece(ctx, "cam", f"{k:04d}")
            if processed is None:
                from .skin import skinned_piece  # noqa: PLC0415

                processed = skinned_piece(ctx, "cam", f"{k:04d}")
            if processed is not None:
                source, source_f0 = processed, a - p.f0
                processed_source = True
        out.append(
            {
                "path": str(source),
                "f0": source_f0,
                "frames": z - a,
                "matrix": col.matrix,
                "range": col.src_range,
                "tail_clone": TAIL_CLONE if processed_source else tail_clone,
            }
        )
    return out


def refresh_face_clips(ctx: Ctx, prefer: str) -> None:
    """Rebuild layout's full-frame camera clips from completed skin/bokeh pieces, preserving its timing and crop."""
    doc = load(ctx) or {}
    appearances = list(doc.get("appearances") or [])
    if not appearances:
        return
    ing = read_artifact(ctx.w("ingest.json"), "ingest")
    if not ing.get("cam"):
        return
    edl = read_artifact(ctx.w("edl.json"), "edl")
    fps = output_fps(edl, ing)
    tail_clone = video_tail_clone_frames(ing, "cam", fps)
    placed = load_pieces(ctx, "cam")
    cam_path, cam_off = placed[0][1], placed[0][2]
    vs = video_stream(probe(cam_path))
    if vs is None:
        raise StageFailed(f"layout: {cam_path.name} has no video stream", fix="check the camera file; re-run ingest")
    col = output_colour(vs)
    size = (int(ctx.p("render.width")), int(ctx.p("render.height")))
    crop = tuple(doc["crop"])
    for n, appearance in enumerate(appearances):
        b0, b1 = (int(v) for v in appearance.get("body") or (appearance["f0"], appearance["f1"]))
        if b1 <= b0:
            continue
        dst = Path(appearance.get("clip") or ctx.w(DIR) / f"face-{n:04d}.mkv")
        sources = cam_sources(placed, b0, b1, fps, cam_path, cam_off, col, ctx=ctx, prefer=prefer, tail_clone=tail_clone)
        render_face(sources, crop, size, fps, col, dst)
    log(f"layout: refreshed {len(appearances)} full-frame camera clip(s) from {prefer}")


@stage(
    "layout",
    reads=["layout", "render.width", "render.height", "camoverlay.enabled", "stages.skip"],
    inputs=_inputs,
    outputs=["work/layout.json"],
    tool="ffmpeg",
    needs=[
        *(f"work/{n}.json" for n in ("ingest", "edl", "words", "sentences", "analysis", "salience", "broll")),
    ],
    writes=["work/layout/**", "work/overlays/layout.json", "work/edits_layout.json"],  # face clips, overlay, vetoes
)
def layout(ctx: Ctx) -> None:
    """Presenter appearances: the camera full frame for the hook, opinions, sections, the close and after long screen stretches."""
    if not ctx.p("layout.enabled", False):
        _empty(ctx, "layout.enabled = false")
        return
    cfg = {k: ctx.p(f"layout.{k}") for k in (*KEYS, *CUES)}
    try:
        cfg = LAY.config(cfg)
    except ValueError as e:
        raise StageFailed(str(e), fix=f"use one of {', '.join(LAY.MODES)}") from None
    ing = read_artifact(ctx.w("ingest.json"), "ingest")
    if not ing.get("cam"):
        _empty(
            ctx, "needs a camera rush: the take has no camera file (ingest.cam); the main picture is the only layout", cfg["mode"]
        )
        return
    edl = read_artifact(ctx.w("edl.json"), "edl")
    fps = output_fps(edl, ing)
    tail_clone = video_tail_clone_frames(ing, "cam", fps)
    runtime = float(edl["runtime"])
    words = read_artifact(ctx.w("words.json"), "words") if ctx.w("words.json").exists() else []
    sents = read_artifact(ctx.w("sentences.json"), "sentences") if ctx.w("sentences.json").exists() else []
    analysis = read_artifact(ctx.w("analysis.json"), "analysis") if ctx.w("analysis.json").exists() else {}
    rushes = (analysis or {}).get("rushes") or {}
    track = rushes.get("cam")
    activity = [(int(round(float(a["t"]))), float(a["value"])) for a in (rushes.get("main") or {}).get("activity") or []]
    salience = None
    if ctx.w("salience.json").exists():
        sal = read_artifact(ctx.w("salience.json"), "salience")
        salience = {int(s["id"]): s for s in sal.get("sentences") or []}
    items = (read_artifact(ctx.w("edits_layout.json"), "edits_layout") if ctx.w("edits_layout.json").exists() else {}).get(
        "layout"
    ) or []
    vetoes = [x for x in items if x.get("hide") and x.get("t") is not None]
    pins = [x for x in items if x.get("t0") is not None and x.get("t1") is not None]
    pieces = from_dicts(edl["pieces"], fps)
    blocked = blocked_intervals(ctx, ing, fps, track)
    res = LAY.solve(
        words, sents, pieces, edl.get("chapters") or [], runtime, fps, cfg,
        salience=salience, activity=activity, blocked=blocked, vetoes=vetoes, pins=pins,
    )  # fmt: skip
    for k, c in enumerate(res.considered):  # agent mind: one considering + decided pair per appearance
        ctx.events.considering(c["subject"], c["candidates"], c["criteria"], c["scores"])
        ctx.events.decided(
            c["subject"],
            c["reason"],
            chosen=c["chosen"],
            decision_id=c["decision_id"],
            rejected=c["rejected"],
            confidence=c["confidence"],
        )
        ctx.events.progress(piece=k, pieces=len(res.considered))
    for n_ in res.notes:
        log(f"layout: {n_}")

    W, H = int(ctx.p("render.width")), int(ctx.p("render.height"))
    placed = load_pieces(ctx, "cam")
    cam_path, cam_off = placed[0][1], placed[0][2]
    vs = video_stream(probe(cam_path))
    if vs is None:
        raise StageFailed(f"layout: {cam_path.name} has no video stream", fix="check the camera file; re-run ingest")
    col = output_colour(vs)
    sw, sh = display_size(cam_path)
    crop = LAY.fill_crop(track, sw, sh, W, H, cfg["face_height"])
    xfade = float(ctx.p("layout.transition_s", 0.25) or 0.0)
    morph = morph_by_camoverlay(ctx)
    total = round(runtime * fps)
    out_dir = ctx.w(DIR)
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    for n, a in enumerate(res.appearances):
        f0, f1 = int(a["f0"]), int(a["f1"])
        n_in, n_out = transition_frames(f0, f1, total, xfade, fps) if morph else (0, 0)
        b0, b1 = f0 + n_in, f1 - n_out  # with the morph, camoverlay draws [f0, b0) and [b1, f1) from the camera itself
        dst = out_dir / f"face-{n:04d}.mkv"
        sources = cam_sources(placed, b0, b1, fps, cam_path, cam_off, col, tail_clone=tail_clone)
        render_face(sources, crop, (W, H), fps, col, dst)
        d = (f1 - f0) / fps
        fin = 0.0 if (morph or f0 == 0) else min(xfade, d / 3)
        fout = 0.0 if (morph or f1 >= total) else min(xfade, d / 3)
        oid = f"face-{n:04d}"
        overlays.register(ctx, oid, "face", b0 / fps, b1 / fps, (0.0, 0.0, 1.0, 1.0), dst, Z, layer="base", fade=(fin, fout))
        a |= {"clip": str(dst), "overlay": oid, "fade": [round(fin, 6), round(fout, 6)], "body": [b0, b1]}
        a |= {"transition": "camoverlay" if morph else "crossfade", "transition_frames": [n_in, n_out]}
        log(f"layout: {a['id']} {a['out0']:.2f}-{a['out1']:.2f} s: {a['reason']}")
    doc = {
        "reason": None,
        "mode": cfg["mode"],
        "fps": fps,
        "runtime": runtime,
        "target_share": cfg["share"],
        "share": res.share,
        "cfg": {k: cfg[k] for k in KEYS},
        "transition": "morph" if morph else "crossfade",
        "transition_s": xfade,
        "crop": list(crop),
        "cam_size": [sw, sh],
        "rush": cam_path.name,
        "timeline": res.timeline,
        "appearances": res.appearances,
        "dropped": res.dropped,
        "notes": res.notes,
        "warnings": res.warnings,
        "units": [
            {"sid": u.sid, "f0": u.f0, "f1": u.f1, "src0": round(u.src0, 6), "value": u.value, "cues": [c["cue"] for c in u.cues]}
            | ({"forbidden": u.forbidden} if u.forbidden else {})
            | ({"pinned": True} if u.pinned else {})
            for u in res.units
        ],
    }
    write_artifact(ctx.w("layout.json"), "layout", doc)
    log(f"layout: {len(res.appearances)} appearance(s), face {res.share:.0%} of the runtime (target {cfg['share']:.0%})")
