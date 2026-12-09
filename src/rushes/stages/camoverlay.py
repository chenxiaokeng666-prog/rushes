"""camoverlay: the camera over the primary rush in a bottom corner that keeps clear of the action (DESIGN 10.9).

The camera is the take's ``cam`` rush, else ``main`` (a single-camera take). For ``main``, a piece the skin stage
retouched (``work/skin/<piece>.mkv``, listed in ``skin.json``) is read from there, so the overlay shows the same
face as the rest of the edit; every other piece is read from the rush. ``pieces[*].source`` records which.

Per kept piece: skipped with a reason when the camera rush does not cover it or the analyze face track shows no face
in it (screen-only or camera turned away), never drawn as an empty frame. Consecutive drawn pieces are joined into
sentence groups (`rushes.picture.camoverlay.sentence_groups`); each group's two bottom corners are scored on the
primary rush (edge density + 4 x frame difference at 4 fps on a 480 px decode, the corner region mapped through
``picture.fit``), the corner is chosen per group (`choose_corners`: ``busy``, ``calm_ratio``, ``min_dwell``,
``hide_busy``), and consecutive groups on one corner in one style become one span.

Styles: ``rounded``, ``circle`` and ``cutout``. The cut-out uses the matte stage's alpha (``work/matte/<piece>.mkv``,
made on the same rush); a sentence group with any piece lacking a matte falls back to ``rounded`` with the reason in
``pieces[*].fallback``. The picture is only cropped and scaled (ADR 0010).

Writes one alpha clip per span (``work/camoverlay/cam-NNNN.mov``, ProRes 4444, exactly the span's frames at the
output rate, the size of its box), registers each through ``overlays.register`` (``work/overlays/camoverlay.json``,
box = overlay + shadow room, in output time) so graphics and captions keep clear of it, and records everything in
``work/camoverlay.json`` (``rushes.camoverlay/1``). Off by default (``camoverlay.enabled = false``).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from .. import overlays
from ..artifacts import read_artifact, write_artifact
from ..engines.face import decode, display_size
from ..media import output_colour, probe, video_stream
from ..picture import camoverlay as C
from ..pipeline import Ctx, StageFailed, stage
from ..range_cache import piece_range
from ..timeline import load_pieces, output_fps
from ..util import log
from .matte import _coverage, _has_face, rush_frames

DIR = "camoverlay"
SCORE_FPS = 4.0
SCORE_WIDTH = 480
Z = 10  # above the picture, below graphics


def _inputs(ctx: Ctx) -> list[Path]:
    paths = [ctx.w(n) for n in ("ingest.json", "edl.json", "analysis.json", "matte.json", "skin.json")]
    try:
        ing = json.loads(ctx.w("ingest.json").read_text())
    except (OSError, ValueError):
        return paths
    return paths + [Path(ing[r]) for r in ("main", "cam") if ing.get(r) and Path(ing[r]).is_file()]


def _cfg(ctx: Ctx) -> dict:
    keys = ("style", "size", "margin", "busy", "calm_ratio", "min_dwell", "hide_busy", "morph_s", "shadow")
    return {k: ctx.p(f"camoverlay.{k}") for k in keys}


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


def group_scores(primary: Path, offset: float, groups: list[dict], spans: list[list[tuple[float, float]]], regions: dict) -> dict:
    """Corner scores per group: one streaming decode of the primary rush at ``SCORE_FPS``; each group is scored on the
    samples inside its pieces' source spans (``spans[i]``, Take time), ``SCORE_TRIM`` in from each end."""
    want: dict[int, list[int]] = {}
    for i, sp in enumerate(spans):
        for a, b in sp:
            a, b = a + offset + C.SCORE_TRIM, b + offset - C.SCORE_TRIM
            if b <= a:
                a = b = (a + b) / 2
            for k in range(int(a * SCORE_FPS), int(b * SCORE_FPS) + 1):
                want.setdefault(k, []).append(i)
    per: list[list[dict]] = [[] for _ in groups]
    prev = None
    try:
        for k, f in enumerate(decode(primary, SCORE_FPS, SCORE_WIDTH, "gray")):
            if k in want:
                m = C.frame_measures(prev, f, regions)
                for i in want[k]:
                    per[i].append(m)
            prev = f
    except Exception as e:  # noqa: BLE001 - a screen we cannot read leaves every corner calm, with a note
        log(f"camoverlay: could not score corners on {primary.name} ({e}); every corner counts as calm")
    out: dict[str, list[float]] = {s: [] for s in C.SIDES}
    for ms in per:
        sc = C.combine(ms, C.SIDES)
        for s in C.SIDES:
            out[s].append(sc[s])
    return out


@stage(
    "camoverlay",
    reads=["camoverlay", "render.width", "render.height", "picture.fit"],
    inputs=_inputs,
    outputs=["work/camoverlay.json"],
    tool="ffmpeg",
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
    ing = read_artifact(ctx.w("ingest.json"), "ingest")
    edl = read_artifact(ctx.w("edl.json"), "edl")
    role = "cam" if ing.get("cam") else "main"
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
    W, H = int(ctx.p("render.width")), int(ctx.p("render.height"))
    src_w, src_h = display_size(cam_path)
    n_rush = rush_frames(cam_path, fps)
    analysis = _read(ctx, "analysis")
    track = ((analysis or {}).get("rushes") or {}).get(role)
    has_track = bool(track and track.get("face_engine"))
    if not has_track:
        log("camoverlay: no face track for the camera (analyze skipped or no face engine); framing the whole picture")
    matte = _read(ctx, "matte")
    mattes = (matte or {}).get("pieces") or {} if (matte or {}).get("role") == role else {}
    skin = _read(ctx, "skin") if role == "main" else None
    skins = (skin or {}).get("pieces") or {}

    # per piece: drawn or skipped, its frames and source
    recs: dict[str, dict] = {}
    drawn: list[int] = []
    for k, (p, _, _) in enumerate(placed):
        key = f"{k:04d}"
        raw0 = round((p.src0 + cam_off) * fps)
        reason = _coverage(p, raw0, n_rush, role, fps) if p.frames > 0 else "empty piece"
        if reason is None and _has_face(track, p.src0, p.src1) is False:
            reason = f"no face in the face track for {p.src0:.2f}-{p.src1:.2f} s"
        if reason:
            recs[key] = {"frames": p.frames, "skipped": reason}
            log(f"camoverlay: piece {key} not drawn ({reason})")
            continue
        s0, _ = piece_range(p, fps, fps, offset=cam_off)
        src = {"path": str(cam_path), "f0": s0, "frames": p.frames, "matrix": col.matrix, "range": col.src_range}
        rec = {"frames": p.frames, "source": "rush"}
        sk = ctx.w("skin") / f"{key}.mkv"
        if skins.get(key) and not skins[key].get("skipped") and sk.exists():
            skv = video_stream(probe(sk)) or {}
            sc = output_colour(skv)
            src |= {"path": str(sk), "f0": 0, "matrix": sc.matrix, "range": sc.src_range}
            rec["source"] = "skin"
        mf = ctx.w("matte") / f"{key}.mkv"
        if style == "cutout":
            if mattes.get(key) and not mattes[key].get("skipped") and mf.exists():
                src["alpha"] = str(mf)
            else:
                why = (mattes.get(key) or {}).get("skipped") or ("matte.json has no record" if not mattes else "no matte file")
                rec["fallback"] = f"no matte for this piece ({why}); drawn rounded"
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
    crops = {s: C.framing(track or {}, s, src_w, src_h) for s in {style, "rounded"}}
    geo = {}
    for s, crop in crops.items():
        w, h = C.corner_size(s, crop, float(cfg["size"]), W, H)
        geo[s] = {"crop": crop, "size": (w, h)}
        for side in C.SIDES:
            x, y = C.corner_xy(s, side, w, h, float(cfg["margin"]), W, H)
            geo[s][side] = (x, y)
    regions_out = {side: C.score_region(*geo[style][side], *geo[style]["size"], W, H) for side in C.SIDES}
    main_placed = load_pieces(ctx, "main")
    main_path, main_off = main_placed[0][1], main_placed[0][2]
    mw, mh = display_size(main_path)
    fit = str(ctx.p("picture.fit") or "pad")
    regions = {side: to_source(r, (mw, mh), (W, H), fit) for side, r in regions_out.items()}

    all_groups: list[dict] = []
    spans_out: list[dict] = []
    for run in runs:
        groups = C.sentence_groups(
            [{"out0": placed[k][0].out0, "out1": placed[k][0].out1, "sids": edl_pieces[k].get("sids") or []} for k in run]
        )
        for g in groups:
            g["pieces"] = [run[i] for i in g["pieces"]]
        spans = [[(placed[k][0].src0, placed[k][0].src1) for k in g["pieces"]] for g in groups]
        scores = group_scores(main_path, main_off, groups, spans, regions)
        corners = C.choose_corners(groups, scores, cfg)
        styles = []
        for g in groups:
            ok = style != "cutout" or all("fallback" not in recs[f"{k:04d}"] for k in g["pieces"])
            styles.append(style if ok else "rounded")
            for k in g["pieces"]:
                r = recs[f"{k:04d}"]
                r["style"] = styles[-1]
                if style == "cutout" and not ok and "fallback" not in r:
                    r["fallback"] = "another piece of its sentence group has no matte; the group is drawn rounded"
        for i, (g, c) in enumerate(zip(groups, corners)):
            all_groups.append({"t0": g["t0"], "t1": g["t1"], "pieces": g["pieces"], "corner": c, "style": styles[i]})
            all_groups[-1]["scores"] = {s: scores[s][i] for s in C.SIDES}
        for sp in C.spans(groups, corners, styles):
            sp["pieces"] = [k for gi in sp["groups"] for k in groups[gi]["pieces"]]
            spans_out.append(sp)

    out_dir = ctx.w(DIR)
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    ovs = []
    for n, sp in enumerate(spans_out):
        s, side = sp["style"], sp["corner"]
        w, h = geo[s]["size"]
        x, y = geo[s][side]
        bx, by, bw, bh = C.overlay_box(x, y, w, h, W, H)
        first, last = placed[sp["pieces"][0]][0], placed[sp["pieces"][-1]][0]
        sources = [recs[f"{k:04d}"]["src"] for k in sp["pieces"]]
        run = {"style": s, "size": [W, H], "fps": fps, "box": [bx, by, bw, bh], "overlay": [x - bx, y - by, w, h]}
        run |= {"crop": list(geo[s]["crop"]), "sources": sources, "enter": sp["enter"], "exit": sp["exit"]}
        oid = f"cam-{n:04d}"
        dst = out_dir / f"{oid}.mov"
        try:
            C.render_run(run, cfg, dst)
        except RuntimeError as e:
            raise StageFailed(f"camoverlay: span {oid}: {e}") from e
        box = (bx / W, by / H, bw / W, bh / H)
        overlays.register(ctx, oid, "camera", first.out0, last.out1, box, dst, Z)
        ovs.append({"id": oid, "out0": first.out0, "out1": last.out1, "corner": side, "style": s, "pieces": sp["pieces"]})
        ovs[-1] |= {"frames": last.f1 - first.f0, "clip": str(dst), "box_px": [bx, by, bw, bh], "overlay_px": run["overlay"]}
        log(f"camoverlay: {oid} {first.out0:.2f}-{last.out1:.2f} s {s} {side} ({last.f1 - first.f0} frames)")
    for r in recs.values():
        r.pop("src", None)
    doc = {"reason": None, "style": style, "rush": cam_path.name, "role": role, "face_track": has_track}
    doc |= {"framing": {s: list(g["crop"]) for s, g in geo.items()}, "pieces": recs, "groups": all_groups, "overlays": ovs}
    write_artifact(ctx.w("camoverlay.json"), "camoverlay", doc)
    shown = sum(1 for g in all_groups if g["corner"] != "hidden")
    log(f"camoverlay: {len(ovs)} span(s), {shown}/{len(all_groups)} sentence group(s) shown, {len(drawn)}/{len(recs)} piece(s)")
