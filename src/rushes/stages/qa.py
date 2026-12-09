"""qa: deterministic gates on the master. A failed gate stops the run: nothing is derived from a failing master.

Gates: resolution, frame count (master frames == sum of piece frames), A/V duration match, integrated loudness and true peak (measured on the delivered AAC), no clipping,
``audio_offset`` (the delivered audio against the spliced source voice, within half a frame), with ``audio.chain = "voice"`` the voice dynamics gates (``crest`` and ``pause_floor`` measured on the delivered AAC,
``limiter`` = the master limiter's share of time in gain reduction from work/audio.json),
no black runs, optional frozen-picture check, no long pauses left, platform duration limits, scan clean (on-screen hits blurred by the render are listed under
``info.redactions``, masked), EDL valid,
caption lint, content lint on the captions, and, when the matte stage ran, matte stability and empty-matte gates
(``matte_stability``, ``matte_empty``), and when the skin stage retouched a piece, the skin limits (``skin_change_mean``,
``skin_texture``, ``skin_shimmer``, ``skin_outside``), and when the bokeh stage blurred a piece, its halo, plate flicker
and subject gates (``bokeh_halo``, ``bokeh_plate_flicker``, ``bokeh_subject``). Writes out/qa.json and a contact sheet.
"""

from __future__ import annotations

import math
import re
import shutil
from pathlib import Path

from ..artifacts import read_artifact, write_artifact
from ..audiolab import dynamics_gates, lag_samples, measure
from ..lint import lint_text
from ..media import count_frames, detect_runs, probe
from ..pipeline import MEZZ_DIR, Ctx, StageFailed, stage
from ..timeline import from_dicts, output_fps
from ..util import log, run
from .bokeh import bokeh_gates
from .camoverlay import notices as camoverlay_notices
from .matte import matte_gates
from .skin import skin_gates


def audio_offset_ms(ref: Path, delivered: Path) -> float | None:
    """How late (ms; negative = early) ``delivered`` runs against ``ref``, by cross-correlation over the first 30 s."""
    import soundfile as sf  # noqa: PLC0415

    x, sr = sf.read(str(ref), dtype="float32", always_2d=True)
    y, sr2 = sf.read(str(delivered), dtype="float32", always_2d=True)
    if sr != sr2 or not len(x) or not len(y):
        return None
    return round(lag_samples(x.mean(1), y.mean(1), sr) * 1000 / sr, 2)


def contact_sheet(src: str, dst: str, runtime: float) -> None:
    step = max(2.0, runtime / 48)
    n = max(1, int(runtime / step))
    rows = math.ceil(n / 6)
    run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            src,
            "-vf",
            f"fps=1/{step:.3f},scale=320:-2,tile=6x{rows}:padding=4:margin=4",
            "-frames:v",
            "1",
            "-q:v",
            "4",
            dst,
        ]
    )


@stage(
    "qa",
    reads=[
        *("qa", "audio.target_lufs", "render.width", "render.height", "captions.max_chars", "lint", "platforms"),
        "render.keep_mezzanine",
        "audio.chain",
    ],
    inputs=[
        *("out/master.mp4", "out/master.json", "work/edl.json", "work/scan.json", "work/captions.json"),
        *("work/matte.json", "work/skin.json", "work/bokeh.json", "work/audio.json", "work/camoverlay.json"),
    ],
    outputs=["out/qa.json"],
    tool="ffmpeg",
)
def qa(ctx: Ctx) -> None:
    """Deterministic gates on the master (picture, sound, sync, pauses, platform limits, scan, captions, lint)."""
    Q = ctx.profile.section("qa")
    F = ctx.o("master.mp4")
    pr = probe(F)
    v = next(s for s in pr["streams"] if s["codec_type"] == "video")
    a = next((s for s in pr["streams"] if s["codec_type"] == "audio"), None)
    g: dict[str, bool] = {}
    info: dict = {}
    W, H = int(ctx.p("render.width")), int(ctx.p("render.height"))
    g["resolution"] = (v["width"], v["height"]) == (W, H)
    info["resolution"] = [v["width"], v["height"]]
    dur = float(pr["format"]["duration"])
    dv = float(v.get("duration") or dur)
    da = float(a.get("duration") or dur) if a else 0.0
    info["durations"] = [round(dv, 3), round(da, 3)]
    g["av_sync"] = a is not None and abs(dv - da) * 1000 <= float(Q["av_sync_ms"])
    wav = ctx.w("qa_audio.wav")
    run(["ffmpeg", "-v", "error", "-y", "-i", F, "-map", "0:a:0", "-c:a", "pcm_f32le", wav])
    ow = read_artifact(ctx.w("words_out.json"), "words_out") if ctx.w("words_out.json").exists() else []
    m = measure(wav, [(w[0], w[1]) for w in ow] or None)
    edl0 = read_artifact(ctx.w("edl.json"), "edl")
    mj0 = read_artifact(ctx.o("master.json"), "master") if ctx.o("master.json").exists() else {}
    if ctx.w("voice_edit.wav").exists() and not mj0.get("bumper_frames"):
        # the spliced source audio is in sync with the picture by construction: the delivered audio must line up with it
        off = audio_offset_ms(ctx.w("voice_edit.wav"), wav)
        tol = min(float(Q["av_sync_ms"]), 500.0 / float(edl0.get("out_fps") or edl0.get("fps") or 30.0))
        info["audio_offset_ms"] = {"value": off, "tolerance": round(tol, 1)}
        g["audio_offset"] = off is not None and abs(off) <= tol
    else:
        info["audio_offset_ms"] = "not checked (intro/outro joined, or no spliced voice)"
    wav.unlink()
    target = float(ctx.p("audio.target_lufs"))
    info["loudness"] = {k: m.get(k) for k in ("I", "TP", "LRA", "crest", "crest_med", "floor_pause", "clipped")} | {
        "target": target
    }
    g["loudness"] = abs(m["I"] - target) <= float(Q["loudness_tolerance"])
    g["true_peak"] = m["TP"] <= float(Q["max_true_peak"])
    g["no_clipping"] = m["clipped"] == 0
    if ctx.p("audio.chain") == "voice":  # the voice dynamics gates, on the delivered AAC
        aj = read_artifact(ctx.w("audio.json"), "audio") if ctx.w("audio.json").exists() else {}
        share = aj.get("limiter_share")
        g |= dynamics_gates(m, share, float(Q["min_crest"]), float(Q["max_limiter_share"]), float(Q["max_pause_floor"]))
        info["loudness"] |= {
            "crest999": m.get("crest999"),
            "limiter_share": "not measured (work/audio.json has no limiter_share)" if share is None else share,
        }
        if m.get("floor_pause") is None:
            info["loudness"]["floor_pause"] = "not measured (no words in pauses)"
        if aj.get("pause_floor"):
            info["loudness"]["pause_floor_note"] = aj["pause_floor"]
    vf = f"scale=320:-2,blackdetect=d={max(0.1, float(Q['max_black'])):.2f}:pix_th=0.06"
    if float(Q["max_freeze"]) > 0:
        vf += f",freezedetect=n=0.002:d={float(Q['max_freeze']):.2f}"
    e = detect_runs(F, vf)
    blacks = [(float(x), float(y)) for x, y in re.findall(r"black_start:([\d.]+) black_end:([\d.]+)", e)]
    info["black_runs"] = blacks
    g["no_black"] = all(b0 > dur - 3 for b0, _ in blacks)
    if float(Q["max_freeze"]) > 0:
        fr = [float(x) for x in re.findall(r"freeze_start: ([\d.]+)", e)]
        info["freeze_starts"] = fr
        g["no_freeze"] = not fr
    pauses = [round(b[0] - a_[1], 2) for a_, b in zip(ow, ow[1:]) if b[0] - a_[1] > float(Q["max_pause"])]
    info["long_pauses"] = pauses[:20]
    g["pauses"] = not pauses
    for name, plat in ctx.profile.platforms.items():
        if (plat.get("aspect") == "9:16") == (H > W) and plat.get("max_duration_s"):
            g[f"platform_{name}"] = dur <= float(plat["max_duration_s"])
    edl = read_artifact(ctx.w("edl.json"), "edl")
    g["edl_valid"] = not edl.get("reject")
    mj = read_artifact(ctx.o("master.json"), "master") if ctx.o("master.json").exists() else {}
    # every master: the edit's frames plus any intro/outro frames (master.json bumper_frames)
    fps = output_fps(edl)
    want = sum(p.frames for p in from_dicts(edl["pieces"], fps)) + int(mj.get("bumper_frames") or 0)
    got = count_frames(F)
    info["frame_count"] = {"value": got, "expected": want, "runtime_frames": round(float(edl["runtime"]) * fps)}
    g["frame_count"] = got == want
    scan = read_artifact(ctx.w("scan.json"), "scan") if ctx.w("scan.json").exists() else {"review": []}
    g["scan_clean"] = not scan.get("review")
    if scan.get("redacted"):  # on-screen hits the render blurred: listed with what they were, masked, never the text
        info["redactions"] = scan["redacted"][:50]
    cj = read_artifact(ctx.w("captions.json"), "captions") if ctx.w("captions.json").exists() else {"lint": []}
    info["caption_lint"] = cj.get("lint", [])[:20]
    info["caption_placement_warnings"] = (cj.get("placement") or {}).get("warnings", [])[:20]
    g["captions"] = len(cj.get("lint", [])) <= max(2, cj.get("chunks", 0) // 20)
    text = " ".join(w[2] for w in ow)
    hard, soft = lint_text(text, ctx.p("lint.banned") or [], ctx.p("lint.soft") or [])
    info["lint_hard"], info["lint_soft"] = hard, soft
    g["lint"] = not hard
    if ctx.w("matte.json").exists():
        mg, minfo = matte_gates(
            read_artifact(ctx.w("matte.json"), "matte"), float(Q["matte_stability"]), float(Q["matte_min_area"])
        )
        g.update(mg)
        info.update(minfo)
    if ctx.w("skin.json").exists():
        sg, sinfo = skin_gates(read_artifact(ctx.w("skin.json"), "skin"))
        g.update(sg)
        info.update(sinfo)
    if ctx.w("bokeh.json").exists():
        bg, binfo = bokeh_gates(read_artifact(ctx.w("bokeh.json"), "bokeh"))
        g.update(bg)
        info.update(binfo)
    notes: list[str] = []  # reported, never a failure
    if ctx.w("camoverlay.json").exists():
        notes += camoverlay_notices(read_artifact(ctx.w("camoverlay.json"), "camoverlay"))
    for n in notes:
        log(f"qa: notice: {n}")
    warn_only = set(Q.get("warn_only") or [])
    failed = [k for k, ok in g.items() if not ok and k not in warn_only]
    warned = [k for k, ok in g.items() if not ok and k in warn_only]
    if Q["contact_sheet"]:
        contact_sheet(str(F), str(ctx.o("contact.jpg")), dur)
    res = {"pass": not failed, "gates": g, "failed": failed, "warned": warned, "info": info, "file": str(F)}
    if notes:
        res["notices"] = notes
    write_artifact(ctx.o("qa.json"), "qa", res)
    if not failed and not ctx.p("render.keep_mezzanine", False):  # ADR 0006: the mezzanine goes once the master passed
        for d in (MEZZ_DIR, "render"):
            shutil.rmtree(ctx.w(d), ignore_errors=True)
    log(f"qa: {'PASS' if not failed else 'FAIL'} " + " ".join(f"{k}={'ok' if ok else 'X'}" for k, ok in g.items()))
    if failed:
        raise StageFailed(
            f"QA gates failed: {failed} (details: out/qa.json). Nothing is derived from a failing master.",
            kind="gate_failed",
            fix="read out/qa.json, adjust the profile keys of the failing gate, re-run",
        )
