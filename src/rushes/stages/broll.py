"""broll: short B-roll clips over the A-roll picture where their phrases are spoken (docs/stages/broll.md).

Runs right after ``picture``: it needs the cut (the output timeline), the transcript (the phrases) and the picture fit,
and every later picture stage reads its spans (``work/broll.json``): moves places no camera move under a span, bokeh
skips pieces a span covers whole, camoverlay draws the speaker (the A-roll itself) in its card over ``screen+cam``
spans. Placement is ``rushes.broll.plan`` (pure, deterministic; every span an R2 decision ``broll:<hash>``; review
vetoes from edits.json ``broll`` come off last, so other ids never move).

Per span it writes ``work/broll/span-NNNN.mkv``: exactly the span's frames at the output rate, the insert's clip
from its playback position (``restart`` or ``continue``), past its end held on the last frame (``hold``) or looped with
a crossfade (``loop``), fitted to the master frame with ``picture.fit``, lossless FFV1. Each clip is registered as a
base-layer overlay (``layer = "base"``: full frame, under the camera card, graphics and captions; captions and qa do
not treat it as a floating box) with a ``broll.transition_s`` crossfade in and out. The voice is the A-roll's audio
throughout; a B-roll's own sound is never mixed.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from .. import broll as B
from .. import overlays
from ..artifacts import read_artifact, schema_id, write_artifact
from ..hardware import mezzanine_encoder
from ..media import cfr_filter, count_frames, output_colour, probe, video_stream
from ..pipeline import Ctx, StageFailed, stage
from ..render import ff
from ..timeline import from_dicts, output_fps
from ..util import filter_script_flag, log
from .picture import fit_chain

DIR = "broll"
Z = 5  # the base layer's top: under the camera card (10), graphics and captions


def broll_edits(ctx: Ctx) -> list[Path]:
    """``[work/edits_broll.json]``: the take's B-roll vetoes (edits.json ``broll``) alone, rewritten only when they
    change, so the broll key follows them and no other edit; nothing (and no file) without a veto."""
    p = ctx.w("edits_broll.json")
    vetoes = ctx.edits().get("broll") or []
    if not vetoes:
        p.unlink(missing_ok=True)
        return []
    want = {"schema": schema_id("edits_broll"), "broll": vetoes}
    try:
        same = json.loads(p.read_text()) == want
    except (OSError, ValueError):
        same = False
    if not same:
        write_artifact(p, "edits_broll", want)
    return [p]


def _inputs(ctx: Ctx) -> list[Path]:
    paths = [ctx.w(n) for n in ("ingest.json", "edl.json", "words.json", "sentences.json")]
    try:
        ing = json.loads(ctx.w("ingest.json").read_text())
    except (OSError, ValueError):
        ing = {}
    files = [Path(b["file"]) for b in (ing.get("broll") or {}).values() if Path(b.get("file", "")).is_file()]
    return paths + files + broll_edits(ctx)


def load_spans(ctx) -> list[dict]:  # noqa: ANN001
    """The placed spans of work/broll.json (empty without the file or when nothing was placed)."""
    f = ctx.w("broll.json")
    if not f.exists():
        return []
    return list(read_artifact(f, "broll").get("spans") or [])


def broll_input(ctx) -> list[Path]:  # noqa: ANN001
    """``[work/broll.json]`` for a stage that follows the spans, only when one is placed: B-roll off (or nothing
    placed) leaves that stage's key as it was."""
    try:
        return [ctx.w("broll.json")] if load_spans(ctx) else []
    except Exception:  # noqa: BLE001 - a broken artifact is reported when the stage reads it
        return [ctx.w("broll.json")]


def _empty(ctx: Ctx, reason: str) -> None:
    shutil.rmtree(ctx.w(DIR), ignore_errors=True)
    write_artifact(ctx.w("broll.json"), "broll", {"reason": reason, "spans": [], "dropped": []})
    log(f"broll: {reason}")


def clip_filter(
    sp: dict, clip_frames: int, fps: float, fit: str, W: int, H: int, colour_tag: str, xfade_s: float
) -> tuple[list, str]:
    """(inputs, filtergraph to ``[v]``) for one span: ``sp["f1"] - sp["f0"]`` frames of the clip conformed to ``fps``
    from frame ``sp["clip_f0"]``; past its end held (``hold``), slowed by ``sp["speed"]`` then held (``slow``) or looped
    with a ``xfade_s`` crossfade (``loop``)."""
    n = int(sp["f1"]) - int(sp["f0"])
    s0 = int(sp.get("clip_f0") or 0)
    src = str(sp["file"])
    L = max(1, min(int(clip_frames), int(sp.get("clip_f1") or clip_frames)))  # the window's end (a spoken year)
    g: list[str] = []
    if sp.get("overrun") == "loop" and s0 + n > L:
        c = max(1, min(round(xfade_s * fps), L // 3))
        # copy 0 plays [s0, L), every later copy [0, L); each joins the one before with a c-frame crossfade
        lens, need = [L - s0], n
        while sum(lens) - c * (len(lens) - 1) < need:
            lens.append(L)
        inputs = [["-i", src] for _ in lens]
        for k, ln in enumerate(lens):
            a = s0 if k == 0 else 0
            g.append(
                f"[{k}:v]{cfr_filter(fps)},trim=start_pts={a}:end_pts={a + ln},setpts=PTS-STARTPTS,{cfr_filter(fps)},format=yuv420p[s{k}]"
            )
        cur, at = "s0", lens[0]
        for k in range(1, len(lens)):
            g.append(f"[{cur}][s{k}]xfade=transition=fade:duration={c / fps:.6f}:offset={(at - c) / fps:.6f}[x{k}]")
            cur, at = f"x{k}", at + lens[k] - c
        g.append(f"[{cur}]trim=start_pts=0:end_pts={n},setpts=PTS-STARTPTS,{colour_tag}[in]")
    elif float(sp.get("speed") or 1.0) < 1.0:
        # slowed: the window [s0, L) stretched by 1 / speed, resampled to the output rate, then held
        sp_ = float(sp["speed"])
        inputs = [["-i", src]]
        g.append(
            f"[0:v]{cfr_filter(fps)},trim=start_pts={s0}:end_pts={L},setpts=(PTS-STARTPTS)/{sp_:.6f},{cfr_filter(fps)},"
            f"tpad=stop_mode=clone:stop={n + 2},trim=end_pts={n},setpts=PTS-STARTPTS,{colour_tag}[in]"
        )
    else:
        inputs = [["-i", src]]
        pad = max(0, s0 + n - L) + 2
        g.append(
            f"[0:v]{cfr_filter(fps)},trim=end_pts={L},tpad=stop_mode=clone:stop={pad},"
            f"trim=start_pts={s0}:end_pts={s0 + n},setpts=PTS-STARTPTS,{colour_tag}[in]"
        )
    g.append(fit_chain(fit, W, H).replace("[out]", "[fit]"))
    g.append("[fit]format=yuv420p[v]")
    return inputs, ";".join(g)


def render_clip(
    sp: dict, clip_frames: int, fps: float, fit: str, size: tuple[int, int], colour, xfade_s: float, dst: Path
) -> None:  # noqa: ANN001
    """Write one span's clip: exactly its frames, lossless FFV1 at the master size and colour."""
    W, H = size
    n = int(sp["f1"]) - int(sp["f0"])
    inputs, graph = clip_filter(sp, clip_frames, fps, fit, W, H, colour.tag(), xfade_s)
    enc = mezzanine_encoder("ffv1", "yuv420p")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".part" + dst.suffix)
    gf = dst.with_suffix(".filter")
    gf.write_text(graph)
    cmd = ["ffmpeg", "-v", "error", "-y", "-nostdin"]
    for i in inputs:
        cmd += i
    cmd += [filter_script_flag(), str(gf), "-map", "[v]", "-an", *enc.cargs, *colour.args()]
    cmd += ["-pix_fmt", "yuv420p", "-fps_mode", "passthrough", "-frames:v", str(n), str(tmp)]
    r = ff.ffmpeg(cmd)
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise StageFailed(f"broll: span {sp['id']} clip failed:\n{r.stderr[-1500:]}")
    got = count_frames(tmp)
    if got != n:
        tmp.unlink(missing_ok=True)
        raise StageFailed(f"broll: span {sp['id']} clip has {got} frames, the span needs {n}", kind="gate_failed")
    tmp.replace(dst)
    gf.unlink(missing_ok=True)


@stage(
    "broll",
    reads=["broll", "render.width", "render.height", "picture.fit"],
    inputs=_inputs,
    outputs=["work/broll.json"],
    tool="ffmpeg",
    needs=["work/ingest.json", "work/edl.json", "work/words.json", "work/sentences.json"],
    writes=["work/broll/**", "work/overlays/broll.json", "work/edits_broll.json"],
)
def broll(ctx: Ctx) -> None:
    """B-roll inserts: spans where their phrases are spoken, a fitted clip per span, laid over the A-roll picture."""
    if not ctx.p("broll.enabled", True):
        _empty(ctx, "broll.enabled = false")
        return
    inserts = ctx.p("broll.inserts") or {}
    if not inserts:
        _empty(ctx, "no inserts in broll.inserts")
        return
    ing = read_artifact(ctx.w("ingest.json"), "ingest")
    edl = read_artifact(ctx.w("edl.json"), "edl")
    fps = output_fps(edl, ing)
    found = ing.get("broll") or {}
    usable = {k: v for k, v in inserts.items() if k in found}
    for k in sorted(set(inserts) - set(usable)):
        log(f"broll: insert {k!r} has no file in the take (ingest found none); left out")
    if not usable:
        _empty(ctx, "no insert has a file in the take (see ingest.json warnings)")
        return
    words = read_artifact(ctx.w("words.json"), "words") if ctx.w("words.json").exists() else []
    sents = read_artifact(ctx.w("sentences.json"), "sentences") if ctx.w("sentences.json").exists() else []
    vetoes = (read_artifact(ctx.w("edits_broll.json"), "edits_broll") if ctx.w("edits_broll.json").exists() else {}).get("broll")
    clip_frames = {k: round(float(found[k]["duration"]) * fps) for k in usable}
    cfg = {k: ctx.p(f"broll.{k}") for k in ("max_per_min", "min_gap_s", "lead_s", "merge_gap_s", "join_guard_s")}
    pieces = from_dicts(edl["pieces"], fps)
    p = B.plan(words, sents, pieces, edl.get("chapters") or [], float(edl["runtime"]), fps, usable, cfg, vetoes, clip_frames)
    for k, c in enumerate(p.considered):  # agent mind: one considering + decided pair per span (placed or not)
        ctx.events.considering(c["subject"], c["candidates"], c["criteria"], c["scores"])
        ctx.events.decided(
            c["subject"],
            c["reason"],
            chosen=c["chosen"],
            decision_id=c["decision_id"],
            rejected=c["rejected"],
            confidence=c["confidence"],
        )
        ctx.events.progress(piece=k, pieces=len(p.considered))
    W, H = int(ctx.p("render.width")), int(ctx.p("render.height"))
    fit = str(ctx.p("picture.fit") or "pad")
    xfade = float(ctx.p("broll.transition_s", 0.4) or 0.0)
    colour = output_colour(video_stream(probe(ing["main"])))
    out_dir = ctx.w(DIR)
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    for n, sp in enumerate(p.spans):
        sp["file"] = found[sp["insert"]]["file"]
        dst = out_dir / f"span-{n:04d}.mkv"
        render_clip(sp, clip_frames[sp["insert"]], fps, fit, (W, H), colour, xfade, dst)
        dur = (int(sp["f1"]) - int(sp["f0"])) / fps
        want = xfade if sp.get("transition_s") is None else float(sp["transition_s"])
        fade = min(want, dur / 3)
        ease = sp.get("ease") or "linear"
        oid = f"broll-{n:04d}"
        overlays.register(
            ctx, oid, "broll", sp["out0"], sp["out1"], (0.0, 0.0, 1.0, 1.0), dst, Z, layer="base", fade=(fade, fade), ease=ease
        )
        sp |= {"clip": str(dst), "overlay": oid, "fade": round(fade, 6)}
        end = min(clip_frames[sp["insert"]], int(sp.get("clip_f1") or clip_frames[sp["insert"]]))
        shown = round((end - int(sp["clip_f0"])) / float(sp.get("speed") or 1.0))
        sp["overrun_frames"] = max(0, int(sp["f1"]) - int(sp["f0"]) - shown)
        log(
            f"broll: {sp['id']} {sp['insert']} {sp['out0']:.2f}-{sp['out1']:.2f} s ({sp['layout']}, clip from frame "
            f"{sp['clip_f0']}{', ' + sp['overrun'] + ' ' + str(sp['overrun_frames']) + ' frames' if sp['overrun_frames'] else ''}): {sp['reason']}"
        )
    doc = {
        "reason": None if p.spans else "no phrase of any insert placed a span",
        "fps": fps,
        "transition_s": xfade,
        "inserts": {k: B.insert_cfg(v) | {"file": found[k]["file"], "frames": clip_frames[k]} for k, v in usable.items()},
        "spans": p.spans,
        "dropped": p.dropped,
    }
    write_artifact(ctx.w("broll.json"), "broll", doc)
    log(f"broll: {len(p.spans)} span(s), {len(p.dropped)} candidate(s) dropped")
