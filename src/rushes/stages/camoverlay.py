"""camoverlay: the camera over the primary rush in a bottom corner that keeps clear of the action (DESIGN 10.9).

The camera is the take's ``cam`` rush. A take without one is skipped with a recorded reason (``needs a camera
rush``): the primary rush is never drawn over itself. When skin retouched the presenter rush, the card reads that
piece instead of the raw camera.

Per kept piece: skipped with a reason when the camera rush does not cover it or the analyze face track shows no face
in it (screen-only or camera turned away), never drawn as an empty frame. When fewer than half the pieces are drawn,
``warning`` says so (qa reports it as a notice). Consecutive drawn pieces are joined into sentence groups
(`rushes.picture.camoverlay.sentence_groups`, never across a skipped piece); every group's two bottom corners are
scored on the primary rush in one decode (edge density + 4 x frame difference at 4 fps, 480 px wide, stopping after
the last group; the corner region mapped through ``picture.fit``; a screen that cannot be read is recorded in
``score_error`` and scores calm), the corner is chosen once over all groups (`choose_corners`: ``busy``,
``calm_ratio``, ``min_dwell``, ``hide_busy``; side and placement time carry through skipped pieces), and consecutive
groups on one corner in one style, back to back, become one span.

Styles: ``rounded``, ``circle`` and ``cutout``. The cut-out uses the matte stage's alpha (``work/matte/<range>.mkv``,
made on the same rush); a sentence group with any required range lacking a matte falls back to ``rounded`` with the
reason in ``pieces[*].fallback``. The picture is only cropped and scaled (ADR 0010).

Writes one alpha clip per span (``work/camoverlay/cam-NNNN.mov``, ProRes 4444, exactly the span's frames at the
output rate, the size of its box), registers each through ``overlays.register`` (``work/overlays/camoverlay.json``,
box = overlay + shadow room, in output time) so graphics and captions keep clear of it, and records everything in
``work/camoverlay.json`` (``rushes.camoverlay/1``). Off by default (``camoverlay.enabled = false``).
"""

from __future__ import annotations

import json
import math
import shutil
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from .. import overlays
from ..artifacts import read_artifact, write_artifact
from ..engines.face import display_size, proxy_size
from ..ffpipe import Pipe
from ..media import fps_rational, output_colour, probe, video_stream
from ..picture import camoverlay as C
from ..pipeline import Ctx, StageFailed, stage
from ..range_cache import piece_range
from ..render.camera import cover_region
from ..render.moves_io import load_segments, moves_input
from ..timeline import TAIL_CLONE, load_pieces, output_fps, video_tail_clone_frames
from ..util import log
from .broll import broll_input, load_spans
from .layout import layout_input
from .layout import load as load_layout
from .matte import _coverage, _has_face, matte_asset, rush_frames

DIR = "camoverlay"
SCORE_FPS = 4.0
SCORE_WIDTH = 480
Z = 10  # above the picture, below graphics
WARN_SHARE = 0.5  # fewer drawn pieces than this share: a warning in camoverlay.json, a notice in qa
OVERLAY_ALPHA_MAX_FLICKER = 0.002
OVERLAY_FOREGROUND_MIN_COVERAGE = 0.99


def _cutout(profile: object) -> bool:
    """Only the cut-out style reads the matte: the other styles never wait for it (ADR 0020)."""
    return bool(profile.get("camoverlay.enabled", False)) and profile.get("camoverlay.style") == "cutout"  # type: ignore[attr-defined]


def _needs(profile: object) -> list[str]:
    base = ["work/ingest.json", "work/edl.json", "work/analysis.json", "work/moves.json", "work/broll.json", "work/layout.json"]
    on = bool(profile.get("camoverlay.enabled", False))  # type: ignore[attr-defined]
    if on and bool(profile.get("skin.enabled", False)):  # type: ignore[attr-defined]  # the card shows skin's camera
        base += ["work/skin.json", "work/skin/**"]
    return base + (["work/matte.json", "work/matte/**"] if _cutout(profile) else [])


def _inputs(ctx: Ctx) -> list[Path]:
    # matte.json is keyed by the matte stage's own key (its rush, EDL, analysis, code and engine), which changes
    # whenever its alpha files can, so the piece files need no fingerprint of their own. Only the cut-out reads it.
    paths = [ctx.w(n) for n in ("ingest.json", "edl.json", "analysis.json")]
    paths += [ctx.w("matte.json")] if _cutout(ctx.profile) else []
    paths += [ctx.w("skin.json")] if ctx.p("camoverlay.enabled", False) and ctx.p("skin.enabled", False) else []
    paths += moves_input(ctx)  # the corner scores follow the camera moves (only when one is placed)
    paths += broll_input(ctx)  # B-roll spans (only when one is placed): the A-roll drawn over them
    paths += layout_input(ctx)  # face beats (only when one is placed): no card inside one, the morph next to it
    try:
        ing = json.loads(ctx.w("ingest.json").read_text())
    except (OSError, ValueError):
        return paths
    return paths + [Path(ing[r]) for r in ("main", "cam") if ing.get(r) and Path(ing[r]).is_file()]


def _cfg(ctx: Ctx) -> dict:
    defaults = {
        "style": "rounded",
        "corner": "auto",
        "size": 0.22,
        "margin": 0.025,
        "face_share": 0.5,
        "busy": 0.05,
        "calm_ratio": 0.5,
        "min_dwell": 4.0,
        "hide_busy": 0.25,
        "morph_s": 0.35,
        "shadow": True,
        "consistent": True,
        "keep_foreground": "auto",
    }
    return {k: ctx.p(f"camoverlay.{k}", default) for k, default in defaults.items()}


def _empty(ctx: Ctx, reason: str) -> None:
    shutil.rmtree(ctx.w(DIR), ignore_errors=True)
    doc = {"reason": reason, "style": None, "rush": None, "role": None, "framing": {}, "pieces": {}, "groups": []}
    write_artifact(ctx.w("camoverlay.json"), "camoverlay", doc | {"overlays": []})
    log(f"camoverlay: {reason}")


def _read(ctx: Ctx, name: str) -> dict | None:
    return read_artifact(ctx.w(f"{name}.json"), name) if ctx.w(f"{name}.json").exists() else None


def to_source(region: tuple[float, float, float, float], src: tuple[int, int], out: tuple[int, int], fit: str) -> tuple:
    """An output-frame region (normalised) -> the same area of the primary rush (normalised), through the picture fit
    (``pad``/``blur`` letterbox, ``crop`` fills). Clipped to the picture; empty when it lies on the padding."""
    sw, sh = src
    W, H = out
    s = max(W / sw, H / sh) if fit == "crop" else min(W / sw, H / sh)
    dw, dh = sw * s, sh * s
    ox, oy = (W - dw) / 2, (H - dh) / 2
    x0, y0 = (region[0] * W - ox) / dw, (region[1] * H - oy) / dh
    x1, y1 = ((region[0] + region[2]) * W - ox) / dw, ((region[1] + region[3]) * H - oy) / dh
    x0, y0, x1, y1 = (min(1.0, max(0.0, v)) for v in (x0, y0, x1, y1))
    return x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0)


def screen_samples(path: Path, offset: float, last_t: float) -> Iterator[np.ndarray]:
    """Grey samples of the primary rush at ``SCORE_FPS`` on a grid from its start (sample ``k`` is rush time
    ``k / SCORE_FPS``), at most ``SCORE_WIDTH`` wide, up to Take time ``last_t`` (rush time ``last_t + offset``):
    the decode stops there instead of running to the end of a long recording."""
    w, h = proxy_size(display_size(path), SCORE_WIDTH)
    r = fps_rational(SCORE_FPS)
    until = max(0.0, last_t + offset) + 2 / SCORE_FPS
    vf = f"fps={r.numerator}/{r.denominator},scale={w}:{h}:flags=area,format=gray"
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-t", f"{until:.3f}", "-i", str(path), "-map", "0:v:0", "-an", "-sn"]
    cmd += ["-vf", vf, "-f", "rawvideo", "-"]
    proc = Pipe(cmd, stdout=True)  # stderr to a file: it can never fill a pipe and stall the stream
    assert proc.stdout is not None
    n = w * h
    ended = False
    try:
        while True:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w)
        code, err = proc.finish()  # the stream ended by itself: wait for ffmpeg's own exit code
        ended = True
    finally:
        if not ended:
            proc.stop()  # the consumer stopped early (or an error): kill the decode, its exit code means nothing
    if code != 0:
        raise RuntimeError(f"ffmpeg could not decode {path.name}: {err[-300:]}")


def group_scores(primary: Path, offset: float, spans: list[list[tuple[float, float]]], regions: dict) -> tuple[dict, str | None]:
    """Corner scores per group from one decode of the primary rush (`screen_samples`); group ``i`` is scored on the
    samples inside its pieces' source spans ``spans[i]`` (Take time), ``SCORE_TRIM`` in from each end. Returns the
    scores and, when the screen could not be read, why (every corner then scores 0: calm)."""
    want: dict[int, list[int]] = {}
    last = 0.0
    for i, sp in enumerate(spans):
        for a, b in sp:
            a, b = a + offset + C.SCORE_TRIM, b + offset - C.SCORE_TRIM
            if b <= a:
                a = b = (a + b) / 2
            for k in range(max(0, int(a * SCORE_FPS)), int(b * SCORE_FPS) + 1):
                want.setdefault(k, []).append(i)
            last = max(last, b - offset)
    per: list[list[dict]] = [[] for _ in spans]
    error = None
    prev = None
    top = max(want) if want else -1
    try:
        for k, f in enumerate(screen_samples(primary, offset, last)):
            if k in want:
                m = C.frame_measures(prev, f, regions)
                for i in want[k]:
                    per[i].append(m)
            prev = f
            if k >= top:
                break
    except Exception as e:  # noqa: BLE001 - recorded in camoverlay.json; the corners count as calm
        error = f"could not score corners on {primary.name}: {e}"
        log(f"camoverlay: {error}; every corner counts as calm")
        per = [[] for _ in spans]
    out: dict[str, list[float]] = {s: [] for s in C.SIDES}
    for ms in per:
        sc = C.combine(ms, C.SIDES)
        for s in C.SIDES:
            out[s].append(sc[s])
    return out, error


def notices(doc: dict) -> list[str]:
    """What qa reports from ``camoverlay.json`` as notices (never a failure): the camera mostly lost."""
    return [f"camoverlay: {doc['warning']}"] if doc.get("warning") else []


def camoverlay_gates(doc: dict) -> tuple[dict[str, bool], dict]:
    """Plan-level geometry and cut-out alpha stability gates.

    Geometry may differ only at a recorded eased transition. The overlay files themselves have fixed canvases, so
    checking the visible rectangles and their movement paths is equivalent to checking every frame of the plan.
    """
    if doc.get("reason") is not None or not doc.get("overlays"):
        return {}, {}
    gates: dict[str, bool] = {}
    info: dict = {}
    if doc.get("consistent", True):
        fps = float(doc.get("fps") or 30.0)
        ovs = sorted(doc["overlays"], key=lambda o: (float(o["out0"]), str(o["id"])))
        rows = []
        invalid_moves = []
        for o in ovs:
            bx, by, _bw, _bh = (int(v) for v in o["box_px"])
            ox, oy, w, h = (int(v) for v in o["overlay_px"])
            rows.append({"id": o["id"], "t": float(o["out0"]), "rect": [bx + ox, by + oy, w, h]})
            if move := o.get("move_px"):
                valid = move.get("ease") == "cubic-in-out" and int(move.get("frames") or 0) >= 2
                valid = valid and len(move.get("from") or []) == 2 and len(move.get("to") or []) == 2
                if not valid:
                    invalid_moves.append(str(o["id"]))
        sizes = {tuple(r["rect"][2:]) for r in rows}
        changes = list(doc.get("geometry_changes") or [])
        unplanned = []
        for prev, cur in zip(rows, rows[1:]):
            if prev["rect"][:2] == cur["rect"][:2]:
                continue
            planned = any(
                abs(float(c.get("at", -1)) - cur["t"]) <= 1 / fps
                and c.get("ease") == "cubic-in-out"
                and float(c.get("duration_s") or 0.0) > 0
                for c in changes
            )
            if not planned:
                unplanned.append({"from": prev["id"], "to": cur["id"], "at": cur["t"]})
        stable = len(sizes) <= 1 and not unplanned and not invalid_moves
        gates["overlay_geometry_stable"] = stable
        info["overlay_geometry"] = {
            "sizes": [list(s) for s in sorted(sizes)],
            "changes": changes,
            "unplanned": unplanned,
            "invalid_moves": invalid_moves,
        }
    if doc.get("alpha_stability") is not None:
        alpha = doc["alpha_stability"]
        flicker = float(alpha.get("max_flicker") or 0.0)
        coverage = alpha.get("min_foreground_coverage")
        covered = coverage is None or float(coverage) >= OVERLAY_FOREGROUND_MIN_COVERAGE
        gates["overlay_alpha_stable"] = flicker <= OVERLAY_ALPHA_MAX_FLICKER and covered
        info["overlay_alpha"] = {
            "max_flicker": flicker,
            "limit": OVERLAY_ALPHA_MAX_FLICKER,
            "min_foreground_coverage": coverage,
            "coverage_min": OVERLAY_FOREGROUND_MIN_COVERAGE,
            "max_foreground_dropout": alpha.get("max_foreground_dropout"),
        }
    return gates, info


def planned_matte_ranges(ctx: Ctx, role: str, placed: list, fps: float) -> list[dict]:
    """Output-frame ranges whose cut-out camera pictures read alpha, expanded for their transitions.

    This is the pre-matte half of the ordinary camera-overlay plan: coverage and face gates, sentence groups, the
    exact corner scores (including planned camera moves), hidden groups, and full-face layout holes. The returned
    ranges are clipped and merged per EDL piece. No-camera B-roll presenter cards use the same face, score and hidden
    decisions as their renderer.
    """
    skip = set(ctx.p("stages.skip") or [])
    if (
        "camoverlay" in skip
        or not ctx.p("camoverlay.enabled", False)
        or str(ctx.p("camoverlay.style", "rounded")) != "cutout"
        or not placed
    ):
        return []
    ing = read_artifact(ctx.w("ingest.json"), "ingest")
    cfg = _cfg(ctx)
    analysis = _read(ctx, "analysis") or {}
    track = (analysis.get("rushes") or {}).get(role)
    intervals: list[tuple[int, int]] = []
    eligible_pieces: set[int] | None = None
    if ing.get("cam"):
        if role != "cam":
            return []
        cam_path, cam_off = placed[0][1], placed[0][2]
        n_rush = rush_frames(cam_path, fps)
        tail_clone = video_tail_clone_frames(ing, role, fps)
        drawn = []
        for k, (p, _, _) in enumerate(placed):
            why = _coverage(p, round((p.src0 + cam_off) * fps), n_rush, role, fps, tail_clone) if p.frames > 0 else "empty"
            if why is None and _has_face(track, p.src0, p.src1) is False:
                why = "no face"
            if why is None:
                drawn.append(k)
        eligible_pieces = set(drawn)
        runs: list[list[int]] = []
        for k in drawn:
            if runs and runs[-1][-1] == k - 1:
                runs[-1].append(k)
            else:
                runs.append([k])
        edl = read_artifact(ctx.w("edl.json"), "edl")
        groups: list[dict] = []
        for run in runs:
            made = C.sentence_groups(
                [{"out0": placed[k][0].out0, "out1": placed[k][0].out1, "sids": edl["pieces"][k].get("sids") or []} for k in run]
            )
            for group in made:
                group["pieces"] = [run[i] for i in group["pieces"]]
            groups += made
        if groups:
            W, H = int(ctx.p("render.width", 1920)), int(ctx.p("render.height", 1080))
            source_spans = [[(placed[k][0].src0, placed[k][0].src1) for k in g["pieces"]] for g in groups]
            geo = _geometry(
                track,
                "cutout",
                cfg,
                display_size(cam_path),
                W,
                H,
                [span for group_spans in source_spans for span in group_spans],
            )
            regions_out = {side: C.score_region(*geo["cutout"][side], *geo["cutout"]["size"], W, H) for side in C.SIDES}
            main_placed = load_pieces(ctx, "main")
            main_path, main_off = main_placed[0][1], main_placed[0][2]
            mw, mh = display_size(main_path)
            fit = str(ctx.p("picture.fit") or "pad")
            regions = {side: to_source(r, (mw, mh), (W, H), fit) for side, r in regions_out.items()}
            segs = load_segments(ctx)
            regions = {side: cover_region(r, segs) for side, r in regions.items()} if segs else regions
            scores, _ = group_scores(main_path, main_off, source_spans, regions)
            decisions = C.corner_decisions(groups, scores, cfg, track, source_spans)
            holes = [(int(x["f0"]), int(x["f1"])) for x in (load_layout(ctx) or {}).get("appearances") or []]
            for group, decision in zip(groups, decisions, strict=True):
                if decision["corner"] == "hidden":
                    continue
                f0 = placed[group["pieces"][0]][0].f0
                f1 = placed[group["pieces"][-1]][0].f1
                intervals += C.subtract((f0, f1), holes)
    else:
        if role != "main":
            return []
        W, H = int(ctx.p("render.width", 1920)), int(ctx.p("render.height", 1080))
        main_path = placed[0][1]
        geo = _geometry(track, "cutout", cfg, display_size(main_path), W, H)
        regions = {side: C.score_region(*geo["cutout"][side], *geo["cutout"]["size"], W, H) for side in C.SIDES}
        groups: list[dict] = []
        source_spans: list[list[tuple[float, float]]] = []
        scores = {side: [] for side in C.SIDES}
        for b in load_spans(ctx):
            if b.get("layout") != "screen+cam":
                continue
            f0, f1 = int(b["f0"]), int(b["f1"])
            spans = []
            pieces = []
            for k, (p, _, _) in enumerate(placed):
                a, z = max(f0, p.f0), min(f1, p.f1)
                if z > a:
                    spans.append((p.src0 + (a - p.f0) / fps, p.src0 + (z - p.f0) / fps))
                    pieces.append(k)
            if track and track.get("face_engine") and not any(_has_face(track, a, z) for a, z in spans):
                continue
            groups.append(
                {
                    "t0": float(b["out0"]),
                    "t1": float(b["out1"]),
                    "f0": f0,
                    "f1": f1,
                    "pieces": pieces,
                }
            )
            source_spans.append(spans)
            clip = Path(str(b.get("clip") or ""))
            sc, _ = group_scores(clip, 0.0, [[(0.0, (f1 - f0) / fps)]], regions) if clip.is_file() else ({}, None)
            for side in C.SIDES:
                scores[side].append((sc.get(side) or [0.0])[0])
        decisions = C.corner_decisions(groups, scores, cfg, track, source_spans)
        intervals += [
            (int(group["f0"]), int(group["f1"]))
            for group, decision in zip(groups, decisions, strict=True)
            if decision["corner"] != "hidden"
        ]

    margin = math.ceil((float(ctx.p("camoverlay.morph_s", 0.35) or 0.0) + float(ctx.p("layout.transition_s", 0.25) or 0.0)) * fps)
    by_piece: dict[int, list[tuple[int, int]]] = {}
    for a, z in intervals:
        for k, (p, _, _) in enumerate(placed):
            if eligible_pieces is not None and k not in eligible_pieces:
                continue
            x, y = max(p.f0, a - margin), min(p.f1, z + margin)
            if y > x:
                by_piece.setdefault(k, []).append((x, y))
    out = []
    for k, spans in sorted(by_piece.items()):
        merged: list[list[int]] = []
        for a, z in sorted(spans):
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], z)
            else:
                merged.append([a, z])
        out += [{"piece": k, "f0": a, "f1": z, "consumer": "camoverlay"} for a, z in merged]
    return out


@stage(
    "camoverlay",
    reads=["camoverlay", "skin.enabled", "render.width", "render.height", "picture.fit"],
    inputs=_inputs,
    outputs=["work/camoverlay.json"],
    tool="ffmpeg",
    needs=_needs,
    writes=["work/camoverlay/**", "work/overlays/camoverlay.json"],
)
def camoverlay(ctx: Ctx) -> None:
    """Camera picture-in-picture in a smart bottom corner (rounded, circle or cut-out), as registered alpha overlays."""
    if not ctx.p("camoverlay.enabled", False):
        _empty(ctx, "camoverlay.enabled = false")
        return
    cfg = _cfg(ctx)
    style = str(cfg["style"])
    if style not in C.STYLES:
        raise StageFailed(f"camoverlay.style {style!r} is unknown", fix=f"use one of {', '.join(C.STYLES)}")
    corner = str(cfg["corner"])
    if corner not in C.CORNER_VALUES:
        raise StageFailed(f"camoverlay.corner {corner!r} is unknown", fix=f"use one of {', '.join(C.CORNER_VALUES)}")
    ing = read_artifact(ctx.w("ingest.json"), "ingest")
    if not ing.get("cam"):
        bspans = [b for b in load_spans(ctx) if b.get("layout") == "screen+cam"]
        if bspans:  # B-roll spans: the overlay source is the A-roll (main) itself, over the B-roll
            _broll_cards(ctx, cfg, style, ing, bspans)
            return
        _empty(ctx, "needs a camera rush: the take has no camera file (ingest.cam), and the screen is never drawn over itself")
        return
    edl = read_artifact(ctx.w("edl.json"), "edl")
    role = "cam"
    placed = load_pieces(ctx, role)
    if not placed:
        _empty(ctx, "the edit has no pieces")
        return
    cam_path, cam_off = placed[0][1], placed[0][2]
    vs = video_stream(probe(cam_path))
    if vs is None:
        raise StageFailed(f"camoverlay: {cam_path.name} has no video stream", fix="check the camera file; re-run ingest")
    col = output_colour(vs)
    fps = output_fps(edl, ing)
    tail_clone = video_tail_clone_frames(ing, role, fps)
    W, H = int(ctx.p("render.width")), int(ctx.p("render.height"))
    src_w, src_h = display_size(cam_path)
    n_rush = rush_frames(cam_path, fps)
    analysis = _read(ctx, "analysis")
    track = ((analysis or {}).get("rushes") or {}).get(role)
    has_track = bool(track and track.get("face_engine"))
    if not has_track:
        log("camoverlay: no face track for the camera (analyze skipped or no face engine); framing the whole picture")
    matte = _read(ctx, "matte") if style == "cutout" else None

    # per piece: drawn or skipped, its frames and source
    recs: dict[str, dict] = {}
    drawn: list[int] = []
    for k, (p, _, _) in enumerate(placed):
        key = f"{k:04d}"
        raw0 = round((p.src0 + cam_off) * fps)
        reason = _coverage(p, raw0, n_rush, role, fps, tail_clone) if p.frames > 0 else "empty piece"
        if reason is None and _has_face(track, p.src0, p.src1) is False:
            reason = f"no face in the face track for {p.src0:.2f}-{p.src1:.2f} s"
        if reason:
            recs[key] = {"frames": p.frames, "skipped": reason}
            log(f"camoverlay: piece {key} not drawn ({reason})")
            continue
        s0, _ = piece_range(p, fps, fps, offset=cam_off)
        from .skin import skinned_piece  # noqa: PLC0415

        retouched = skinned_piece(ctx, role, key)
        src = {
            "path": str(retouched or cam_path),
            "f0": 0 if retouched is not None else s0,
            "frames": p.frames,
            "matrix": col.matrix,
            "range": col.src_range,
            "tail_clone": TAIL_CLONE if retouched is not None else tail_clone,
        }
        rec: dict = {"frames": p.frames}
        rec["src"] = src
        recs[key] = rec
        drawn.append(k)

    # runs of consecutive drawn pieces -> sentence groups -> corners -> spans
    edl_pieces = edl["pieces"]
    runs: list[list[int]] = []
    for k in drawn:
        if runs and runs[-1][-1] == k - 1:
            runs[-1].append(k)
        else:
            runs.append([k])
    groups: list[dict] = []
    for run in runs:
        gs = C.sentence_groups(
            [{"out0": placed[k][0].out0, "out1": placed[k][0].out1, "sids": edl_pieces[k].get("sids") or []} for k in run]
        )
        for g in gs:
            g["pieces"] = [run[i] for i in g["pieces"]]
        groups += gs
    spans = [[(placed[k][0].src0, placed[k][0].src1) for k in g["pieces"]] for g in groups]
    visible_source_spans = [ab for group_spans in spans for ab in group_spans]
    share = float(cfg["face_share"])
    crops = {s: C.framing(track or {}, s, src_w, src_h, face_share=share, spans=visible_source_spans) for s in {style, "rounded"}}
    geo = {}
    for s, crop in crops.items():
        w, h = C.corner_size(s, crop, float(cfg["size"]), W, H)
        geo[s] = {"crop": crop, "size": (w, h)}
        for corner_name in C.CORNERS:
            x, y = C.corner_xy(s, corner_name, w, h, float(cfg["margin"]), W, H)
            geo[s][corner_name] = (x, y)
        geo[s]["left"], geo[s]["right"] = geo[s]["bottom-left"], geo[s]["bottom-right"]
    regions_out = {side: C.score_region(*geo[style][side], *geo[style]["size"], W, H) for side in C.SIDES}
    main_placed = load_pieces(ctx, "main")
    main_path, main_off = main_placed[0][1], main_placed[0][2]
    mw, mh = display_size(main_path)
    fit = str(ctx.p("picture.fit") or "pad")
    regions = {side: to_source(r, (mw, mh), (W, H), fit) for side, r in regions_out.items()}
    segs = load_segments(ctx)  # the base picture's camera moves: score every source area the corner can show
    regions = {side: cover_region(r, segs) for side, r in regions.items()} if segs else regions

    # Every group is scored in one decode. With consistent=true those scores choose one take-wide corner; only a
    # sustained obstruction may produce a recorded eased transition.
    scores, score_error = group_scores(main_path, main_off, spans, regions) if groups else ({s: [] for s in C.SIDES}, None)
    decisions = C.corner_decisions(groups, scores, cfg, track, spans)
    corners = [d["corner"] for d in decisions]
    lay = load_layout(ctx) or {}
    beats = list(lay.get("appearances") or [])
    faces = [(int(x["f0"]), int(x["f1"])) for x in beats]
    styles = []
    for group_i, g in enumerate(groups):
        ok = True
        if style == "cutout" and corners[group_i] != "hidden":
            for k in g["pieces"]:
                p = placed[k][0]
                for a, z in C.subtract((p.f0, p.f1), faces):
                    _path, _alpha_f0, why = matte_asset(ctx, matte, role, k, a, z, p.f0, p.frames)
                    if why:
                        recs[f"{k:04d}"]["fallback"] = f"no matte for this range ({why}); drawn rounded"
                        ok = False
                        break
                if not ok:
                    break
        styles.append(style if ok else "rounded")
        for k in g["pieces"]:
            r = recs[f"{k:04d}"]
            r["style"] = styles[-1]
            if style == "cutout" and not ok and "fallback" not in r:
                r["fallback"] = "another piece of its sentence group has no matte; the group is drawn rounded"
    if bool(cfg["consistent"]) and any(s != style for s in styles):
        styles = ["rounded"] * len(styles)
        for r in recs.values():
            if not r.get("skipped"):
                r["style"] = "rounded"
                r["fallback"] = "a visible range has no matte; consistent geometry draws the whole take rounded"
    all_groups = []
    for i, (g, c) in enumerate(zip(groups, corners)):
        all_groups.append({"t0": g["t0"], "t1": g["t1"], "pieces": g["pieces"], "corner": c, "style": styles[i]})
        all_groups[-1]["scores"] = {s: scores[s][i] for s in C.SIDES}
        all_groups[-1]["reason"] = decisions[i]["reason"]
        if decisions[i].get("transition"):
            all_groups[-1]["transition"] = decisions[i]["transition"]
    spans_out = []
    for sp in C.spans(groups, corners, styles):
        sp["pieces"] = [k for gi in sp["groups"] for k in groups[gi]["pieces"]]
        transition = decisions[sp["groups"][0]].get("transition")
        if transition:
            sp["transition"] = transition
            sp["enter"] = False
            if spans_out and abs(float(spans_out[-1]["t1"]) - float(sp["t0"])) < 1e-6:
                spans_out[-1]["exit"] = False
        spans_out.append(sp)

    out_dir = ctx.w(DIR)
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    morph = [x for x in beats if x.get("transition") == "camoverlay"]
    starts, ends = {f0 for f0, _ in faces}, {f1 for _, f1 in faces}
    ovs = []
    alpha_flicker: list[float] = []
    alpha_coverage: list[float] = []
    alpha_dropout: list[float] = []
    cards_end: dict[int, dict] = {}  # output frame -> the card that ends there (the morph in starts from it)
    cards_start: dict[int, dict] = {}  # ... that starts there (the morph out ends in it)
    n = 0
    for sp in spans_out:
        s, side = sp["style"], sp["corner"]
        w, h = geo[s]["size"]
        x, y = geo[s][side]
        bx, by, bw, bh = C.overlay_box(x, y, w, h, W, H)
        move = sp.get("transition")
        if move:
            fx, fy = geo[s][move["from"]]
            fbx, fby, fbw, fbh = C.overlay_box(fx, fy, w, h, W, H)
            x0, y0 = min(bx, fbx), min(by, fby)
            x1, y1 = max(bx + bw, fbx + fbw), max(by + bh, fby + fbh)
            bx, by, bw, bh = x0, y0, (x1 - x0) // 2 * 2, (y1 - y0) // 2 * 2
        F0, F1 = placed[sp["pieces"][0]][0].f0, placed[sp["pieces"][-1]][0].f1
        for a, z in C.subtract((F0, F1), faces):
            sources = []
            for k in sp["pieces"]:
                p = placed[k][0]
                aa, zz = max(a, p.f0), min(z, p.f1)
                if zz <= aa:
                    continue
                src = dict(recs[f"{k:04d}"]["src"])
                src["f0"] = int(src["f0"]) + (aa - p.f0)
                src["frames"] = zz - aa
                if s == "cutout":
                    alpha, alpha_f0, why = matte_asset(ctx, matte, role, k, aa, zz, p.f0, p.frames)
                    if why or alpha is None:
                        raise StageFailed(f"camoverlay: planned cut-out range {aa}..{zz} has no matte ({why})")
                    src["alpha"], src["alpha_f0"] = str(alpha), alpha_f0
                    matte_rec = (matte or {}).get("pieces", {}).get(Path(alpha).stem, {})
                    if matte_rec.get("foreground_flicker") is not None:
                        alpha_flicker.append(float(matte_rec["foreground_flicker"]))
                    if matte_rec.get("foreground_coverage") is not None:
                        alpha_coverage.append(float(matte_rec["foreground_coverage"]))
                    if matte_rec.get("foreground_dropout") is not None:
                        alpha_dropout.append(float(matte_rec["foreground_dropout"]))
                sources.append(src)
            enter = (sp["enter"] if a == F0 else True) and not (morph and a in ends)
            exit_ = (sp["exit"] if z == F1 else True) and not (morph and z in starts)
            run = {"style": s, "size": [W, H], "fps": fps, "box": [bx, by, bw, bh], "overlay": [x - bx, y - by, w, h]}
            run |= {"crop": list(geo[s]["crop"]), "sources": sources, "enter": enter, "exit": exit_}
            if move and a == F0:
                run["move"] = {
                    "from": [geo[s][move["from"]][0] - bx, geo[s][move["from"]][1] - by],
                    "to": [x - bx, y - by],
                    "frames": max(2, round(float(move["duration_s"]) * fps)),
                    "ease": move["ease"],
                }
            oid = f"cam-{n:04d}"
            n += 1
            dst = out_dir / f"{oid}.mov"
            try:
                C.render_run(run, cfg, dst)
            except RuntimeError as e:
                raise StageFailed(f"camoverlay: span {oid}: {e}") from e
            box = (bx / W, by / H, bw / W, bh / H)
            card = (
                (min(x, geo[s][move["from"]][0]) / W, y / H, (abs(x - geo[s][move["from"]][0]) + w) / W, h / H)
                if move and a == F0
                else (x / W, y / H, w / W, h / H)
            )  # a transition reserves its eased path; a static card reserves only its visible rectangle
            out0, out1 = a / fps, z / fps
            reasons = list(dict.fromkeys(decisions[gi]["reason"] for gi in sp["groups"]))
            why = "; ".join(reasons)
            shown_corner = C.normalise_corner(side)
            overlays.register(
                ctx,
                oid,
                "camera",
                out0,
                out1,
                box,
                dst,
                Z,
                content=card,
                style=s,
                corner=shown_corner,
                reason=why,
                params={"corner": shown_corner},
            )
            ks = [k for k in sp["pieces"] if placed[k][0].f0 < z and a < placed[k][0].f1]
            ovs.append({"id": oid, "out0": out0, "out1": out1, "corner": shown_corner, "reason": why, "style": s, "pieces": ks})
            ovs[-1] |= {"frames": z - a, "clip": str(dst), "box_px": [bx, by, bw, bh], "overlay_px": run["overlay"]}
            if run.get("move"):
                ovs[-1]["move_px"] = run["move"]
            geo_card = {"style": s, "crop": list(geo[s]["crop"]), "rect": [x, y, w, h], "shadow": bool(cfg.get("shadow", True))}
            cards_end[z], cards_start[a] = geo_card, geo_card
            log(f"camoverlay: {oid} {out0:.2f}-{out1:.2f} s {s} {side} ({z - a} frames)")
    morphs = _morphs(ctx, morph, lay, cards_end, cards_start, placed, fps, (W, H), out_dir, tail_clone=tail_clone)
    for r in recs.values():
        r.pop("src", None)
    doc = {
        "reason": None,
        "style": style,
        "rush": cam_path.name,
        "role": role,
        "face_track": has_track,
        "consistent": bool(cfg["consistent"]),
        "fps": fps,
    }
    if score_error:
        doc["score_error"] = score_error
    if len(drawn) < WARN_SHARE * len(recs):
        why = sorted({r["skipped"].split(" for ")[0] for r in recs.values() if r.get("skipped")})
        doc["warning"] = (
            f"the camera shows in {len(drawn)} of {len(recs)} pieces ({'; '.join(why)}); the screen plays without it"
            " elsewhere (picture.layout pip is off while camoverlay is on)"
        )
        log(f"camoverlay: WARNING {doc['warning']}")
    doc |= {"framing": {s: list(g["crop"]) for s, g in geo.items()}, "pieces": recs, "groups": all_groups, "overlays": ovs}
    doc["geometry_changes"] = [d["transition"] for d in decisions if d.get("transition")]
    if alpha_flicker:
        doc["alpha_stability"] = {"max_flicker": max(alpha_flicker), "pieces": len(alpha_flicker)}
        if alpha_coverage:
            doc["alpha_stability"]["min_foreground_coverage"] = min(alpha_coverage)
        if alpha_dropout:
            doc["alpha_stability"]["max_foreground_dropout"] = max(alpha_dropout)
    if beats:
        doc["face_beats"] = [[f0, f1] for f0, f1 in faces]
        doc["morphs"] = morphs
    write_artifact(ctx.w("camoverlay.json"), "camoverlay", doc)
    shown = sum(1 for g in all_groups if g["corner"] != "hidden")
    log(f"camoverlay: {len(ovs)} span(s), {shown}/{len(all_groups)} sentence group(s) shown, {len(drawn)}/{len(recs)} piece(s)")


def _morphs(
    ctx: Ctx,
    beats: list[dict],
    lay: dict,
    cards_end: dict,
    cards_start: dict,
    placed: list,
    fps: float,
    size: tuple,
    out_dir: Path,
    tail_clone: int = TAIL_CLONE,
) -> list[dict]:
    """The transitions into and out of each face beat the layout stage handed over (``transition = camoverlay``): the
    card next to it grows into the full frame (or shrinks back), or, with no card shown there, the face fades in."""
    if not beats:
        return []
    cam_path, cam_off = placed[0][1], placed[0][2]
    col = output_colour(video_stream(probe(cam_path)))
    out = []
    for i, b in enumerate(beats):
        f0, f1 = int(b["f0"]), int(b["f1"])
        n_in, n_out = (int(v) for v in b.get("transition_frames") or (0, 0))
        for direction, a, z, card in (("in", f0, f0 + n_in, cards_end.get(f0)), ("out", f1 - n_out, f1, cards_start.get(f1))):
            if z <= a:
                continue
            covered = []
            for k, (p, _, _) in enumerate(placed):
                aa, zz = max(a, p.f0), min(z, p.f1)
                if zz > aa:
                    s0, _ = piece_range(p, fps, fps, offset=cam_off)
                    from .skin import skinned_piece  # noqa: PLC0415

                    retouched = skinned_piece(ctx, "cam", f"{k:04d}")
                    src = {
                        "path": str(retouched or cam_path),
                        "f0": (aa - p.f0) if retouched is not None else s0 + (aa - p.f0),
                        "frames": zz - aa,
                        "matrix": col.matrix,
                        "range": col.src_range,
                        "tail_clone": TAIL_CLONE if retouched is not None else tail_clone,
                    }
                    covered.append((aa, zz, src))
            # An after-hook intro is a deliberate hole between EDL pieces.  The layout solver's sentence-sized beat
            # may reach into that hole; the sting covers it, so a partial overlap can safely hold the nearest camera
            # frame while keeping the transition's output span exact.
            if not covered:
                log(f"camoverlay: {b['id']} {direction} transition falls inside a non-camera timeline span; skipped")
                continue
            sources = []
            cursor = a
            previous = None
            for aa, zz, src in covered:
                gap = aa - cursor
                if gap > 0:
                    if previous is None:  # the transition begins in the gap: hold the first camera frame after it
                        sources.append({**src, "frames": gap, "hold": True})
                    else:  # an internal gap: each half holds its nearest camera-side frame
                        left = (gap + 1) // 2
                        sources.append({**previous, "f0": previous["f0"] + previous["frames"] - 1, "frames": left, "hold": True})
                        if gap > left:
                            sources.append({**src, "frames": gap - left, "hold": True})
                sources.append(src)
                previous, cursor = src, zz
            if cursor < z:  # the transition ends in the gap: hold the last camera frame before it
                sources.append({**previous, "f0": previous["f0"] + previous["frames"] - 1, "frames": z - cursor, "hold": True})
            oid = f"morph-{i:04d}-{direction}"
            dst = out_dir / f"{oid}.mov"
            run = {"size": list(size), "fps": fps, "frames": z - a, "direction": direction, "sources": sources}
            run |= {"cam_size": list(lay.get("cam_size") or display_size(cam_path)), "full_crop": list(lay["crop"]), "card": card}
            try:
                C.render_morph(run, dst)
            except RuntimeError as e:
                raise StageFailed(f"camoverlay: {oid}: {e}") from e
            overlays.register(ctx, oid, "camera", a / fps, z / fps, (0.0, 0.0, 1.0, 1.0), dst, Z, layer="base")
            kind = "fade" if card is None or card.get("style") == "cutout" else "morph"
            out.append({"id": oid, "beat": b["id"], "direction": direction, "f0": a, "f1": z, "kind": kind, "clip": str(dst)})
            log(f"camoverlay: {oid} {kind} {direction} of {b['id']} ({z - a} frames)")
    return out


def _geometry(
    track: dict | None,
    style: str,
    cfg: dict,
    src: tuple[int, int],
    W: int,
    H: int,
    spans: list[tuple[float, float]] | None = None,
) -> dict:
    """Per style (the chosen one and the ``rounded`` fallback): the camera crop, the card size and its corner spots."""
    crops = {
        s: C.framing(track or {}, s, src[0], src[1], face_share=float(cfg["face_share"]), spans=spans) for s in {style, "rounded"}
    }
    geo = {}
    for s, crop in crops.items():
        w, h = C.corner_size(s, crop, float(cfg["size"]), W, H)
        geo[s] = {"crop": crop, "size": (w, h)}
        for corner in C.CORNERS:
            geo[s][corner] = C.corner_xy(s, corner, w, h, float(cfg["margin"]), W, H)
        geo[s]["left"], geo[s]["right"] = geo[s]["bottom-left"], geo[s]["bottom-right"]
    return geo


def _card_cuts(ctx: Ctx) -> dict[str, set[int]]:
    """``{B-roll span id: {output frame of each covered cut inside its presenter card}}`` from work/moves.json (the
    moves stage tags them ``cuts[].card``): the card shows the A-roll without the camera moves, so these cuts are
    dissolved in the card itself."""
    f = ctx.w("moves.json")
    out: dict[str, set[int]] = {}
    if f.exists():
        for c in read_artifact(f, "moves").get("cuts") or []:
            if c.get("card") and c.get("exempt") is None:
                out.setdefault(str(c["card"]), set()).add(int(c["f"]))
    return out


def _broll_cards(ctx: Ctx, cfg: dict, style: str, ing: dict, bspans: list[dict]) -> None:
    """The A-roll speaker in the card over each ``screen+cam`` B-roll span (a take without a camera rush).

    The overlay source for a span is the main rush itself: the span's frames of every piece it crosses (the cut-out
    reads the matte of those pieces from the right frame). Each span is one group; its corner is scored on the span's
    B-roll clip (already the master frame, so no fit mapping), chosen with the same rules as the camera's
    (``choose_corners``), and drawn by the same renderer. A span without a face in the A-roll gets no card."""
    edl = read_artifact(ctx.w("edl.json"), "edl")
    role = "main"
    placed = load_pieces(ctx, role)
    main_path, main_off = placed[0][1], placed[0][2]
    vs = video_stream(probe(main_path))
    if vs is None:
        raise StageFailed(f"camoverlay: {main_path.name} has no video stream", fix="check the main file; re-run ingest")
    col = output_colour(vs)
    fps = output_fps(edl, ing)
    tail_clone = video_tail_clone_frames(ing, role, fps)
    W, H = int(ctx.p("render.width")), int(ctx.p("render.height"))
    track = ((_read(ctx, "analysis") or {}).get("rushes") or {}).get(role)
    has_track = bool(track and track.get("face_engine"))
    matte = _read(ctx, "matte")
    geo = _geometry(track, style, cfg, display_size(main_path), W, H)
    regions = {side: C.score_region(*geo[style][side], *geo[style]["size"], W, H) for side in C.SIDES}
    groups, sources, source_ranges, source_spans = [], [], [], []
    recs, styles, scores = {}, [], {sd: [] for sd in C.SIDES}
    errors = []
    cut_cards = _card_cuts(ctx)  # {span id: output frames of the covered cuts inside its card}
    joins_of: list[list[int]] = []  # per kept span: its cut-cover joins
    dissolves: list[dict] = []
    for b in bspans:
        f0, f1 = int(b["f0"]), int(b["f1"])
        srcs, src_ranges, src_t, ks = [], [], [], []
        for k, (p, _, _) in enumerate(placed):
            a, z = max(f0, p.f0), min(f1, p.f1)
            if z <= a:
                continue
            s0, _ = piece_range(p, fps, fps, offset=main_off)
            key = f"{k:04d}"
            from .skin import skinned_piece  # noqa: PLC0415

            retouched = skinned_piece(ctx, role, key)
            src = {
                "path": str(retouched or main_path),
                "f0": (a - p.f0) if retouched is not None else s0 + (a - p.f0),
                "frames": z - a,
                "matrix": col.matrix,
                "range": col.src_range,
                "tail_clone": TAIL_CLONE if retouched is not None else tail_clone,
            }
            if a in cut_cards.get(str(b["id"]), ()) and srcs:  # a covered cut: the card dissolves it like the base would
                src["dissolve"] = True
            srcs.append(src)
            src_ranges.append((k, a, z, p))
            ks.append(k)
            src_t.append((p.src0 + (a - p.f0) / fps, p.src0 + (z - p.f0) / fps))
        rec = {"frames": f1 - f0, "broll": b["id"]}
        if has_track and not any(_has_face(track, x, y) for x, y in src_t):
            rec["skipped"] = "no face in the A-roll under this B-roll span"
            dissolves += [
                {"f": int(f), "broll": str(b["id"]), "overlay": None, "frames": 0}
                for f in sorted(cut_cards.get(str(b["id"]), ()))
            ]
            recs[b["id"]] = rec
            log(f"camoverlay: {b['id']} no card ({rec['skipped']})")
            continue
        rec["style"] = style
        recs[b["id"]] = rec
        groups.append({"t0": float(b["out0"]), "t1": float(b["out1"]), "f0": f0, "f1": f1, "pieces": ks, "broll": b["id"]})
        sources.append(srcs)
        source_ranges.append(src_ranges)
        source_spans.append(src_t)
        joins_of.append(sorted(cut_cards.get(str(b["id"]), ())))
        styles.append(style)
        clip = Path(str(b.get("clip") or ""))
        sc, err = group_scores(clip, 0.0, [[(0.0, (f1 - f0) / fps)]], regions) if clip.is_file() else ({}, "no B-roll clip")
        if err:
            errors.append(err)
        for sd in C.SIDES:
            scores[sd].append((sc.get(sd) or [0.0])[0])
    # B-roll islands do not provide a continuous obstruction interval; choose one take-wide corner and keep it.
    decision_cfg = {**cfg, "busy": math.inf} if bool(cfg["consistent"]) else cfg
    decisions = C.corner_decisions(groups, scores, decision_cfg, track, source_spans)
    corners = [d["corner"] for d in decisions]
    if bool(cfg["consistent"]) and style == "cutout":
        fallback = None
        for ranges in source_ranges:
            for k, a, z, p in ranges:
                _alpha, _alpha_f0, why = matte_asset(ctx, matte, role, k, a, z, p.f0, p.frames)
                if why:
                    fallback = f"a visible range has no matte ({why}); consistent geometry draws every card rounded"
                    break
            if fallback:
                break
        if fallback:
            styles = ["rounded"] * len(styles)
            for rec in recs.values():
                if not rec.get("skipped"):
                    rec["style"], rec["fallback"] = "rounded", fallback
    out_dir = ctx.w(DIR)
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    ovs, all_groups = [], []
    for n, (g, c, s, srcs, src_ranges) in enumerate(zip(groups, corners, styles, sources, source_ranges, strict=True)):
        if c != "hidden" and s == "cutout":
            fallback = None
            for src, (k, a, z, p) in zip(srcs, src_ranges, strict=True):
                alpha, alpha_f0, why = matte_asset(ctx, matte, role, k, a, z, p.f0, p.frames)
                if why or alpha is None:
                    fallback = f"no matte for piece {k:04d} ({why}); drawn rounded"
                    break
                src |= {"alpha": str(alpha), "alpha_f0": alpha_f0}
            if fallback:
                s = "rounded"
                recs[g["broll"]]["fallback"] = fallback
                for src in srcs:
                    src.pop("alpha", None)
                    src.pop("alpha_f0", None)
            recs[g["broll"]]["style"] = s
        all_groups.append({"t0": g["t0"], "t1": g["t1"], "pieces": g["pieces"], "broll": g["broll"], "corner": c, "style": s})
        all_groups[-1]["scores"] = {sd: scores[sd][n] for sd in C.SIDES}
        all_groups[-1]["reason"] = decisions[n]["reason"]
        if decisions[n].get("transition"):
            all_groups[-1]["transition"] = decisions[n]["transition"]
        if c == "hidden":
            dissolves += [{"f": f, "broll": g["broll"], "overlay": None, "frames": 0} for f in joins_of[n]]
            continue
        w, h = geo[s]["size"]
        x, y = geo[s][c]
        bx, by, bw, bh = C.overlay_box(x, y, w, h, W, H)
        run = {"style": s, "size": [W, H], "fps": fps, "box": [bx, by, bw, bh], "overlay": [x - bx, y - by, w, h]}
        run |= {"crop": list(geo[s]["crop"]), "sources": srcs, "enter": True, "exit": True}
        oid = f"cam-b{n:04d}"
        dst = out_dir / f"{oid}.mov"
        try:
            C.render_run(run, cfg, dst)
        except RuntimeError as e:
            raise StageFailed(f"camoverlay: span {oid}: {e}") from e
        box = (bx / W, by / H, bw / W, bh / H)
        card = (x / W, y / H, w / W, h / H)
        shown_corner = C.normalise_corner(c)
        why = decisions[n]["reason"]
        overlays.register(
            ctx,
            oid,
            "camera",
            g["t0"],
            g["t1"],
            box,
            dst,
            Z,
            content=card,
            style=s,
            corner=shown_corner,
            reason=why,
            params={"corner": shown_corner},
        )
        ovs.append(
            {
                "id": oid,
                "out0": g["t0"],
                "out1": g["t1"],
                "corner": shown_corner,
                "reason": why,
                "style": s,
                "pieces": g["pieces"],
                "broll": g["broll"],
            }
        )
        ovs[-1] |= {"frames": g["f1"] - g["f0"], "clip": str(dst), "box_px": [bx, by, bw, bh], "overlay_px": run["overlay"]}
        dissolves += [
            {"f": f, "broll": g["broll"], "overlay": oid, "frames": C.DISSOLVE_FRAMES}
            for f in joins_of[n]
            if any(x.get("dissolve") for x in srcs)
        ]
        log(f"camoverlay: {oid} over {g['broll']} {g['t0']:.2f}-{g['t1']:.2f} s {s} {c}")
    doc = {
        "reason": None,
        "style": style,
        "rush": main_path.name,
        "role": role,
        "face_track": has_track,
        "source": "broll",
        "consistent": bool(cfg["consistent"]),
        "fps": fps,
    }
    if errors:
        doc["score_error"] = "; ".join(dict.fromkeys(errors))
    doc |= {"framing": {s: list(g["crop"]) for s, g in geo.items()}, "pieces": recs, "groups": all_groups, "overlays": ovs}
    doc["geometry_changes"] = [d["transition"] for d in decisions if d.get("transition")]
    doc["dissolves"] = sorted(dissolves, key=lambda d: d["f"])
    write_artifact(ctx.w("camoverlay.json"), "camoverlay", doc)
    log(f"camoverlay: {len(ovs)} card(s) over {len(bspans)} B-roll span(s) from the A-roll")
