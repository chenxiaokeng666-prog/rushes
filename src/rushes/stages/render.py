"""render: the master (ADR 0006, DESIGN 10.15).

Fast path (``render.fastpath``) when no mezzanine stage is enabled and no overlay is registered: the v0.1 single pass.
Window path otherwise: per-piece mezzanine (written by the last enabled pixel-changing stage, ``pipeline.mezzanine_writer``)
or source reads with the picture plan, composite windows split where the overlay set changes, captions last per window,
lossless FFV1 parts joined with explicit durations, one delivery encode. Both are frame-exact: the master has
``sum(f1 - f0) = round(runtime * fps)`` frames, checked here (a mismatch fails the stage with ``gate_failed``).
"""

from __future__ import annotations

import shutil
from pathlib import Path

from ..artifacts import read_artifact, write_artifact
from ..hardware import ENCODERS, EncoderChoice, mezzanine_encoder, mezzanine_pix_fmt, pick_encoder
from ..media import count_frames, fps_rational, probe, video_stream
from ..pipeline import MEZZ_DIR, MEZZANINE_KEYS, Ctx, StageFailed, mezzanine_path, mezzanine_writer, stage
from ..render import fastpath
from ..render.compose import Source, WindowSources, compose_window, concat_windows, encode_delivery
from ..render.windows import limit_runs, split_windows
from ..timeline import from_dicts
from ..util import log

RENDER_DIR = "render"  # work/render/: window parts, the joined picture, filter scripts
MAX_RUNS = 8  # pieces (open decoders) per window part


def load_overlays(ctx: Ctx) -> list[dict]:
    """The overlay manifest (work/overlays.json), or none."""
    f = ctx.w("overlays.json")
    return list(read_artifact(f, "overlays").get("overlays") or []) if f.exists() else []


def _inputs(ctx: Ctx) -> list[Path]:
    fixed = ["edl.json", "picture.json", "captions.ass", "mix.wav", "ingest.json", "overlays.json", MEZZ_DIR]
    clips = []
    try:
        clips = [Path(o["clip"]) for o in load_overlays(ctx) if o.get("clip")]
    except Exception:  # noqa: BLE001 - a broken manifest is reported by the stage itself
        clips = []
    return [ctx.w(f) for f in fixed] + clips


def _delivery_choices(ctx: Ctx) -> list[EncoderChoice]:
    codec = ctx.p("hardware.codec", "h264")
    q = int(ctx.p("hardware.quality", 20))
    accel, enc = pick_encoder(ctx.p("hardware.accel", "auto"), codec, ctx.caps)
    tries = [EncoderChoice.delivery(accel, enc, q)]
    if accel != "cpu":
        tries.append(EncoderChoice.delivery("cpu", ENCODERS["cpu"][codec], q))
    return tries


def window_path(ctx: Ctx, ing: dict, edl: dict, plan: dict, ass: Path | None, writer: str | None) -> dict:
    """Mezzanine/source pieces -> windows (overlays, captions last) -> FFV1 parts -> join -> one delivery encode."""
    fps = float(edl.get("out_fps") or ing["fps"])
    r = fps_rational(fps)
    f = float(r)
    pieces = from_dicts(edl["pieces"], fps)
    off = float(ing.get("offsets", {}).get("main", 0.0))
    base: list[tuple[int, Source]] = []
    mezz_used = 0
    for k, p in enumerate(pieces):
        if p.frames <= 0:
            continue
        m = mezzanine_path(ctx, k)
        if m.exists():
            got = count_frames(m)
            if got != p.frames:
                raise StageFailed(
                    f"mezzanine {m.name} has {got} frames; piece {k} needs exactly {p.frames}",
                    kind="gate_failed",
                    fix=f"re-run the {writer or 'mezzanine'} stage (it must write f1 - f0 frames per piece)",
                )
            base.append((p.f0, Source(str(m), 0, p.frames)))
            mezz_used += 1
        else:
            base.append((p.f0, Source(ing["main"], max(0, round((p.src0 + off) * f)), p.frames)))
    cam = None
    if plan.get("pip") and ing.get("cam"):
        co = float(plan["pip"].get("offset", 0.0))
        cam = [(p.f0, Source(ing["cam"], max(0, round((p.src0 + co) * f)), p.frames)) for p in pieces if p.frames > 0]
    overlays = load_overlays(ctx)
    src_pix = video_stream(probe(ing["main"])).get("pix_fmt")
    enc = mezzanine_encoder(ctx.p("render.mezzanine", "ffv1"), mezzanine_pix_fmt(src_pix))
    sources = WindowSources(
        fps=fps,
        rate=f"{r.numerator}/{r.denominator}",
        width=int(plan["width"]),
        height=int(plan["height"]),
        pix_fmt=enc.pix_fmt or "yuv420p",
        base=base,
        overlays={str(o["id"]): o for o in overlays},
        pre=list(plan.get("pre") or []),
        fit=plan.get("fit", "pad"),
        cam=cam,
        pip=plan.get("pip") if cam else None,
        fontsdir=ctx.p("brand_values.font_dir") or None,
    )
    rd = ctx.w(RENDER_DIR)
    for old in rd.glob("window_*"):
        old.unlink()
    windows = split_windows(float(edl["runtime"]), fps, overlays)
    windows = limit_runs(windows, [p.f0 for p in pieces], fps, int(MAX_RUNS))  # bounded decoders per window
    frames = sum(w.frames for w in windows)
    parts = []
    for i, w in enumerate(windows):
        dst = rd / f"window_{i:04d}.mkv"
        compose_window(w, sources, ass, enc, dst)
        parts.append((dst, w.frames))
    joined = rd / "joined.mkv"
    concat_windows(parts, fps, joined)
    dst, used, last = ctx.o("master.mp4"), None, None
    for choice in _delivery_choices(ctx):
        log(f"render: delivery encode with {choice.encoder} ({choice.accel})")
        try:
            encode_delivery(
                joined, ctx.w("mix.wav"), choice, dst, fps=fps, frames=frames, audio_bitrate=ctx.p("render.audio_bitrate", "320k")
            )
            used = {"accel": choice.accel, "encoder": choice.encoder}
            break
        except StageFailed as e:
            last = e
            log(f"render: {choice.encoder} failed; " + ("falling back to CPU" if choice.accel != "cpu" else "no fallback left"))
    if used is None:
        raise last or StageFailed("delivery encode failed")
    if not ctx.p("render.keep_mezzanine", False):
        shutil.rmtree(rd, ignore_errors=True)
    return {
        "encoder": used,
        "path": "windows",
        "windows": len(windows),
        "mezzanine": enc.encoder,
        "mezzanine_writer": writer,
        "mezzanine_pieces": mezz_used,
        "frames": frames,
    }


def fast_path(ctx: Ctx, ing: dict, edl: dict, plan: dict, ass: Path | None) -> dict:
    fps = float(edl.get("out_fps") or ing["fps"])
    pieces = from_dicts(edl["pieces"], fps)
    inputs = [["-i", ing["main"]]]
    cam = bool(plan.get("pip") and ing.get("cam"))
    if cam:
        inputs.append(["-i", ing["cam"]])
    graph = fastpath.video_graph(
        pieces,
        fps,
        plan,
        ass,
        ctx.p("brand_values.font_dir") or None,
        cam,
        float(ing.get("offsets", {}).get("main", 0.0)),
    )
    frames = sum(p.frames for p in pieces if p.frames > 0)
    used = fastpath.encode(ctx, graph, inputs, ctx.w("mix.wav"), fps, frames, ctx.o("master.mp4"))
    return {"encoder": used, "path": "fast", "frames": frames}


@stage(
    "render",
    reads=["render", "hardware", "captions.burn", "brand_values.font_dir", *MEZZANINE_KEYS],
    inputs=_inputs,
    outputs=["out/master.mp4"],
    tool="ffmpeg",
)
def render(ctx: Ctx) -> None:
    """Render the master: kept pieces frame-exact, picture plan, overlays, captions last, one delivery encode."""
    ing, edl, plan = (
        read_artifact(ctx.w("ingest.json"), "ingest"),
        read_artifact(ctx.w("edl.json"), "edl"),
        read_artifact(ctx.w("picture.json"), "picture"),
    )
    burn = (
        bool(ctx.p("captions.burn", True))
        and ctx.w("captions.ass").exists()
        and bool(read_artifact(ctx.w("words_out.json"), "words_out"))
    )
    ass = ctx.w("captions.ass") if burn else None
    writer = mezzanine_writer(ctx)
    if writer is None and not load_overlays(ctx):
        info = fast_path(ctx, ing, edl, plan, ass)
    else:
        info = window_path(ctx, ing, edl, plan, ass, writer)
    dst = ctx.o("master.mp4")
    got = count_frames(dst)
    if got != info["frames"]:
        raise StageFailed(
            f"master has {got} frames; the EDL needs exactly {info['frames']} (sum of f1 - f0)",
            kind="gate_failed",
            fix="report a bug with work/edl.json and the render filter script in work/",
        )
    if ctx.p("render.intro") or ctx.p("render.outro"):
        fastpath.join_bumpers(ctx, dst, ctx.p("render.intro"), ctx.p("render.outro"))
    pr = probe(dst)
    vs = video_stream(pr)
    out = {
        "file": str(dst),
        "runtime": float(pr["format"]["duration"]),
        "width": vs["width"],
        "height": vs["height"],
        "captions_burned": bool(burn),
        "pieces": len(edl["pieces"]),
        "expected_frames": round(float(edl["runtime"]) * float(edl.get("out_fps") or ing["fps"])),
        **info,
    }
    write_artifact(ctx.o("master.json"), "master", out)
    log(
        f"render: {dst.name} {out['width']}x{out['height']} {out['frames']} frames via {info['encoder']['encoder']} ({info['path']} path)"
    )
