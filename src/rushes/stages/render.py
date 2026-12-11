"""render: the master (ADR 0006, DESIGN 10.15).

Fast path (``render.fastpath``) when no mezzanine stage is enabled and no overlay is registered: the v0.1 single pass.
Window path otherwise: per-piece mezzanine (written by the last enabled pixel-changing stage, ``pipeline.mezzanine_writer``)
or source reads with the picture plan, composite windows split where the overlay set changes, captions last per window,
lossless FFV1 parts joined with explicit durations, one delivery encode. Both are frame-exact: the master has
``sum(f1 - f0) = round(runtime * fps)`` frames, checked here (a mismatch fails the stage with ``gate_failed``).
"""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

from .. import mezzanine
from .. import overlays as overlays_mod
from .. import redact as redact_mod
from ..artifacts import read_artifact, write_artifact
from ..contract import RushesError
from ..hardware import EncoderChoice, mezzanine_encoder, mezzanine_pix_fmt
from ..media import Colour, audio_streams, count_frames, fps_rational, output_colour, probe, video_stream
from ..pipeline import MEZZANINE_KEYS, Ctx, StageFailed, mezzanine_writer, stage
from ..render import fastpath
from ..render.camera import Seg
from ..render.compose import (
    Source,
    WindowSources,
    compose_window,
    concat_windows,
    conform_bumper,
    edge_fades,
    encode_delivery,
    hold_frame,
    join_audio,
    soften_part_join,
)
from ..render.moves_io import load_dissolves, load_segments, moves_input
from ..render.windows import Window, limit_runs, split_windows
from ..timeline import from_dicts, intro_frame_range, output_fps, video_offset_s, video_tail_clone_frames
from ..util import log

RENDER_DIR = "render"  # work/render/: window parts, the joined picture, filter scripts
MAX_RUNS = 8  # pieces (open decoders) per window part
BUNDLED_FONTS = Path(__file__).resolve().parents[1] / "data" / "fonts"


def caption_fontsdir(ctx: Ctx) -> str | None:
    """Brand fonts when configured; emphasis mode otherwise gets the bundled OFL Inter used by its ASS style."""
    return ctx.p("brand_values.font_dir") or (str(BUNDLED_FONTS) if ctx.p("captions.mode", "running") == "emphasis" else None)


def _without_intro_gap(windows: list[Window], intro: dict | None, fps: float) -> list[Window]:
    """Split composite windows around an after-hook sting and leave its frames for the conformed intro part."""
    span = intro_frame_range({"intro": intro})
    if span is None:
        return windows
    a, b = span
    out = []
    for w in windows:
        for x, y in ((w.f0, min(w.f1, a)), (max(w.f0, b), w.f1)):
            if y > x:
                out.append(Window(x / fps, y / fps, x, y, w.overlays))
    return out


def load_overlays(ctx: Ctx) -> list[dict]:
    """Registered overlays that are clip-composited; caption metadata is already rendered by libass."""
    return overlays_mod.composited(overlays_mod.load(ctx))


def master_audio(ctx: Ctx, strict: bool = True) -> Path:
    """The audio the master carries: the sfx stage's ``work/mix_sfx.wav`` when its record names it (SFX placed), else
    the audio stage's ``work/mix.wav`` (no SFX: exactly the audio a run without the sfx stage delivers). ``strict``:
    a named file that is missing fails (the render); otherwise its path is returned (the cache key: a miss)."""
    rec = ctx.w("sfx.json")
    if rec.exists() and "sfx" not in (ctx.p("stages.skip") or []):
        mix = str(read_artifact(rec, "sfx").get("mix") or "")
        if mix.startswith("work/") and mix != "work/mix.wav":
            if strict and not (ctx.outdir / mix).exists():  # never a silent fallback to the master without its SFX
                raise StageFailed(f"{mix} is missing, but work/sfx.json says the master carries it", fix="rushes run --from sfx")
            return ctx.outdir / mix
    return ctx.w("mix.wav")


def load_moves(ctx: Ctx) -> list[Seg]:
    """The camera moves of work/moves.json as renderer segments (``stages.moves.load_segments``)."""
    return load_segments(ctx)


def _inputs(ctx: Ctx) -> list[Path]:
    fixed = ["edl.json", "picture.json", "captions.ass", "ingest.json", "redact.json"]
    master = master_audio(ctx, strict=False)  # sfx.json keys the render only when it carries SFX (mix_sfx.wav)
    audio = [master] + ([ctx.w("sfx.json")] if master != ctx.w("mix.wav") else [])
    if mezzanine_writer(ctx):  # keyed on the writer's manifest, never on what happens to sit in work/mezz
        fixed.append(mezzanine.MANIFEST)
    fixed += [p.name for p in moves_input(ctx)]  # only when a move is placed: off leaves the render key as it was
    clips = []
    try:
        clips = [Path(o["clip"]) for o in load_overlays(ctx) if o.get("clip")]
    except Exception:  # noqa: BLE001 - a broken manifest is reported by the stage itself
        clips = []
    bumpers = [Path(v).expanduser() for v in (ctx.p("render.intro"), ctx.p("render.outro")) if v]
    return (
        [ctx.w(f) for f in fixed] + audio + overlays_mod.files(ctx) + clips + bumpers + [ctx.take / "edits.json"]
    )  # edits.json: redaction boxes are scan's (redact.json), keyed above


def _delivery_choices(ctx: Ctx) -> list[EncoderChoice]:
    return fastpath.delivery_choices(ctx)


def _gate_fail(ctx: Ctx, gate: str, message: str, fix: str) -> None:
    """A render gate failed: the master on disk is not publishable. qa.json says so (publish refuses), then fail."""
    res = {"pass": False, "gates": {gate: False}, "failed": [gate], "warned": [], "info": {gate: message}}
    write_artifact(ctx.o("qa.json"), "qa", res | {"file": str(ctx.o("master.mp4"))})
    ctx.events.gate(gate, False)
    raise StageFailed(message, kind="gate_failed", fix=fix)


def lead_pad_frames(edl: dict, fps: float) -> int:
    """Frames of the held first picture the render puts in front of the edit (``edl.json`` ``lead_pad_s``)."""
    return max(0, round(float(edl.get("lead_pad_s") or 0.0) * fps))


def tail_pad_frames(edl: dict, fps: float) -> int:
    """Frames of the held last picture the render puts after the edit (``edl.json`` ``tail_pad_s``)."""
    return max(0, round(float(edl.get("tail_pad_s") or 0.0) * fps))


def _bumpers(ctx: Ctx) -> list[tuple[str, Path]]:
    out = []
    for role in ("intro", "outro"):
        v = ctx.p(f"render.{role}")
        if v:
            p = Path(v).expanduser()
            if not p.exists():
                raise StageFailed(f"{role} clip not found: {p}", fix=f"fix render.{role} or set it to an empty string")
            out.append((role, p))
    return out


def window_path(
    ctx: Ctx,
    ing: dict,
    edl: dict,
    plan: dict,
    ass: Path | None,
    writer: str | None,
    colour: Colour,
    *,
    dst: Path | None = None,
    choices: list[EncoderChoice] | None = None,
    audio_bitrate: str | None = None,
    frame_range: tuple[int, int] | None = None,
) -> dict:
    """Mezzanine/source pieces -> windows (overlays, captions last) -> FFV1 parts (+ bumper parts) -> one encode.

    ``dst`` (default ``out/master.mp4``), ``choices`` (default the profile's delivery encoders) and ``audio_bitrate``
    (default ``render.audio_bitrate``) let the draft tier (``rushes.draft``) render the same windows to its own proxy.
    ``frame_range`` renders only that original output-frame interval (showcase); overlays, captions and moves keep
    their original timestamps while its delivery starts at zero."""
    master = dst or ctx.o("master.mp4")
    fps = output_fps(edl, ing)
    r = fps_rational(fps)
    f = float(r)
    pieces = from_dicts(edl["pieces"], fps)
    off = video_offset_s(ing, "main")
    main_tail = video_tail_clone_frames(ing, "main", fps)
    base: list[tuple[int, Source]] = []
    mezz_used = 0
    try:  # work/mezz only when a writer is enabled, and only the pieces its manifest lists
        mezz = mezzanine.resolve(ctx, writer, pieces, fps) if writer else {}
    except RushesError as e:
        raise StageFailed(e.message, fix=e.fix) from None
    for k, p in enumerate(pieces):
        if p.frames <= 0:
            continue
        m = mezz.get(k)
        if m is not None:
            got = count_frames(m)
            if got != p.frames:
                raise StageFailed(
                    f"mezzanine {m.name} has {got} frames; piece {k} needs exactly {p.frames}",
                    kind="gate_failed",
                    fix=f"re-run the {writer} stage: every per-piece writer produces f1 - f0 frames at the output rate",
                )
            base.append((p.f0, Source(str(m), 0, p.frames)))
            mezz_used += 1
        else:
            base.append((p.f0, Source(ing["main"], max(0, round((p.src0 + off) * f)), p.frames, main_tail)))
    cam = None
    if plan.get("pip") and ing.get("cam"):
        co = float(plan["pip"].get("offset", 0.0))
        cam_tail = video_tail_clone_frames(ing, "cam", fps)
        cam = [(p.f0, Source(ing["cam"], max(0, round((p.src0 + co) * f)), p.frames, cam_tail)) for p in pieces if p.frames > 0]
    overlays = load_overlays(ctx)
    src_pix = video_stream(probe(ing["main"])).get("pix_fmt")
    # window parts are always lossless FFV1; render.mezzanine only governs what the pixel stages write
    enc = mezzanine_encoder("ffv1", mezzanine_pix_fmt(src_pix))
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
        fontsdir=caption_fontsdir(ctx),
        colour=colour,
        moves=load_moves(ctx),
        dissolves=load_dissolves(ctx),
    )
    rd = ctx.w(RENDER_DIR)
    for old in [*rd.glob("window_*"), *rd.glob("intro*"), *rd.glob("outro*"), *rd.glob("joined*"), *rd.glob("audio*")]:
        old.unlink()
    boxes = redact_mod.load(ctx)
    sources.src_size = redact_mod.frame_size(ing["main"]) if boxes else (0, 0)  # decoded (rotated) size, like OCR's
    blur = redact_mod.as_windows(boxes, *sources.src_size)
    sources.redact = {str(o["id"]): o for o in blur}
    intro_decision = edl.get("intro")
    windows = split_windows(float(edl["runtime"]), fps, [*overlays, *blur])
    windows = _without_intro_gap(windows, intro_decision, fps)
    windows = limit_runs(windows, [p.f0 for p in pieces], fps, int(MAX_RUNS))  # bounded decoders per window
    selected = None
    if frame_range is not None:
        lo, hi = (int(value) for value in frame_range)
        total = round(float(edl["runtime"]) * fps)
        lo, hi = max(0, lo), min(total, hi)
        if hi <= lo:
            raise StageFailed(f"render range {lo}-{hi} is empty", kind="gate_failed")
        selected = (lo, hi)
        windows = [
            Window(max(lo, w.f0) / fps, min(hi, w.f1) / fps, max(lo, w.f0), min(hi, w.f1), w.overlays)
            for w in windows
            if w.f0 < hi and lo < w.f1
        ]
    edit_frames = sum(w.frames for w in windows)
    if selected and not edit_frames:
        raise StageFailed(
            f"render range {selected[0]}-{selected[1]} contains only the configured intro",
            kind="gate_failed",
        )
    parts: list[tuple[Path, int]] = []
    for i, w in enumerate(windows):
        dst = rd / f"window_{i:04d}.mkv"
        before = sum(n for _, n in parts)
        with ctx.events.piece(piece=i, pieces=len(windows), before=before, frames=w.frames, total=edit_frames, span=(0.0, 0.8)):
            compose_window(w, sources, ass, enc, dst)  # its ffmpeg reports frames while it runs (render.ff)
        parts.append((dst, w.frames))
        ctx.events.frame(dst, t=w.frames / 2 / fps, piece=i, t_out=w.out0 + w.frames / 2 / fps)  # live, throttled
        done = sum(n for _, n in parts)  # windows are most of the work; the delivery encode is the last fifth
        ctx.events.progress(fraction=0.8 * done / max(1, edit_frames), piece=i, pieces=len(windows), frames=done)
    mix = master_audio(ctx)
    timeline_frames = round(float(edl["runtime"]) * f)
    spans: list[list[int]] = []
    for w in windows:
        if spans and spans[-1][1] == w.f0:
            spans[-1][1] = w.f1
        else:
            spans.append([w.f0, w.f1])
    audio_segments: list[tuple] = [(mix, hi - lo, lo) for lo, hi in spans] if selected else [(mix, timeline_frames)]
    bumper_frames = intro_frames = timeline_intro_frames = 0
    inserts: list[Path] = []
    tail_n = 0 if selected else tail_pad_frames(edl, fps)
    if tail_n and windows:  # the speech runs straight on in the source: hold the last picture, silent, after the last word
        one, hold = rd / "tail_pad_one.mkv", rd / "tail_pad.mkv"
        wl = windows[-1]
        compose_window(replace(wl, out0=wl.out1 - 1 / fps, f0=wl.f1 - 1), sources, None, enc, one)
        hold_frame(one, hold, tail_n, fps, enc, sources.col)
        bumper_frames += tail_n
        parts.append((hold, tail_n))
        audio_segments.append((None, tail_n))
    for role, clip in [] if selected else _bumpers(ctx):  # a selected edit range never includes delivery bumpers
        insert_part = rd / f"{role}.mkv"
        n = conform_bumper(clip, sources, enc, insert_part)
        inserts.append(insert_part)
        bumper_frames += n
        if role == "intro":
            if intro_decision and intro_decision.get("place") == "after_hook":
                planned = int(intro_decision["frames"])
                if n != planned:
                    raise StageFailed(
                        f"conformed intro has {n} frames; the EDL planned {planned}",
                        kind="gate_failed",
                        fix="re-run cut so the intro duration and output frame rate are current",
                    )
                a, b = intro_frame_range(edl) or (0, 0)
                k = sum(w.f1 <= a for w in windows)
                parts.insert(k, (rd / f"{role}.mkv", n))
                timeline_intro_frames = n
            else:
                intro_frames = n
                parts.insert(0, (rd / f"{role}.mkv", n))
                audio_segments.insert(0, (clip, n))
        else:
            parts.append((rd / f"{role}.mkv", n))
            audio_segments.append((clip, n))
    pad_n = 0 if selected else lead_pad_frames(edl, fps)
    if pad_n and windows and not intro_frames:  # no room before the first word, and no user intro in front of the edit
        one, hold = rd / "intro_pad_one.mkv", rd / "intro_pad.mkv"
        w0 = windows[0]  # its first frame, plan and overlays included, without captions: held, in front of the edit
        compose_window(replace(w0, out1=w0.out0 + 1 / fps, f1=w0.f0 + 1), sources, None, enc, one)
        hold_frame(one, hold, pad_n, fps, enc, sources.col)
        bumper_frames += pad_n
        intro_frames = pad_n
        parts.insert(0, (hold, pad_n))
        audio_segments.insert(0, (None, pad_n))
    transition_s = 0.0 if selected else max(0.0, float(ctx.p("render.bumper_transition_s", 0.3)))
    insert_edges: list[dict] = []
    if transition_s > 0 and inserts:
        serial = 0
        for insert in inserts:
            i = next((j for j, (path, _n) in enumerate(parts) if path == insert), -1)
            for edge in (i, i + 1):
                if edge <= 0 or edge >= len(parts):
                    continue
                pa, na = parts[edge - 1]
                pb, nb = parts[edge]
                da, db = rd / f"soft_{serial:02d}_a.mkv", rd / f"soft_{serial:02d}_b.mkv"
                mixed = soften_part_join(pa, na, pb, nb, round(transition_s * fps / 2), fps, enc, sources.col, da, db)
                parts[edge - 1], parts[edge] = (da, na), (db, nb)
                boundary = sum(n for _p, n in parts[:edge])
                insert_edges.append({"frame": boundary, "transition_frames": 2 * mixed, "hard": False})
                serial += 1
    elif inserts:
        for insert in inserts:
            i = next((j for j, (path, _n) in enumerate(parts) if path == insert), -1)
            for edge in (i, i + 1):
                if 0 < edge < len(parts):
                    insert_edges.append({"frame": sum(n for _p, n in parts[:edge]), "transition_frames": 0, "hard": True})
    audio = mix
    if selected or bumper_frames:
        ch = int((audio_streams(probe(audio)) or [{}])[0].get("channels") or 1)
        audio = rd / ("audio_range.wav" if selected else "audio_full.wav")
        join_audio(audio_segments, fps, audio, ch)
    listing = rd / "joined.ffconcat"
    concat_windows(parts, fps, listing)
    frames = edit_frames + bumper_frames
    dst, used, last = master, None, None
    # one piece over every attempt: a GPU encode that falls back to CPU starts its count again, which the piece (and
    # the stage's high-water mark) keeps from running the fraction backwards
    with ctx.events.piece(piece=None, pieces=None, before=0, frames=frames, total=frames, span=(0.8, 1.0)):
        for choice in choices or _delivery_choices(ctx):
            log(f"render: delivery encode with {choice.encoder} ({choice.accel})")
            try:
                encode_delivery(
                    listing,
                    audio,
                    choice,
                    dst,
                    fps=fps,
                    frames=frames,
                    audio_bitrate=audio_bitrate or ctx.p("render.audio_bitrate", "384k"),
                    colour=colour,
                    fades=edge_fades(
                        float(edl.get("fade_in_s") or 0) if not selected or selected[0] == 0 else 0.0,
                        float(edl.get("fade_out_s") or 0) if not selected or selected[1] == timeline_frames else 0.0,
                        intro_frames / f,
                        (edit_frames if selected else timeline_frames) / f,
                    ),
                )
                used = {"accel": choice.accel, "encoder": choice.encoder}
                break
            except StageFailed as e:
                last = e
                log(
                    f"render: {choice.encoder} failed; "
                    + ("falling back to CPU" if choice.accel != "cpu" else "no fallback left")
                )
    if used is None:
        raise last or StageFailed("delivery encode failed")
    ctx.events.progress(fraction=1.0, frames=frames, message="delivery encode")
    result = {
        "encoder": used,
        "path": "windows",
        "windows": len(windows),
        "mezzanine": enc.encoder,
        "mezzanine_writer": writer,
        "mezzanine_pieces": mezz_used,
        "frames": frames,
        "bumper_frames": bumper_frames,
        "intro_frames": intro_frames,
        "tail_pad_frames": tail_n,
        "timeline_intro_frames": timeline_intro_frames,
        "intro_place": (intro_decision or {}).get("place", "start"),
        "insert_edges": insert_edges,
        "bumper_transition_s": transition_s,
    }
    if selected:
        result["frame_range"] = list(selected)
    return result


def fast_path(ctx: Ctx, ing: dict, edl: dict, plan: dict, ass: Path | None, colour: Colour) -> dict:
    fps = output_fps(edl, ing)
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
        caption_fontsdir(ctx),
        cam,
        video_offset_s(ing, "main"),
        colour,
        load_moves(ctx),
        load_dissolves(ctx),
        edge_fades(float(edl.get("fade_in_s") or 0), float(edl.get("fade_out_s") or 0), 0.0, float(edl["runtime"])),
        main_tail_clone=video_tail_clone_frames(ing, "main", fps),
        cam_tail_clone=video_tail_clone_frames(ing, "cam", fps),
    )
    frames = sum(p.frames for p in pieces if p.frames > 0)
    with ctx.events.piece(piece=None, pieces=None, before=0, frames=frames, total=frames):  # one long encode
        used = fastpath.encode(ctx, graph, inputs, master_audio(ctx), fps, frames, ctx.o("master.mp4"), colour)
    ctx.events.progress(fraction=1.0, frames=frames, message="single-pass encode")
    return {"encoder": used, "path": "fast", "frames": frames, "bumper_frames": 0, "intro_frames": 0}


def in_source_order(pieces: list[dict]) -> bool:
    """The fast path decodes once, forward: pieces must start in increasing source order."""
    return all(float(a["src0"]) < float(b["src0"]) for a, b in zip(pieces, pieces[1:]))


@stage(
    "render",
    reads=[
        *(
            "render",
            "hardware.accel",
            "hardware.encode",
            "hardware.codec",
            "hardware.quality",
            "captions.burn",
            "captions.mode",
            "brand_values.font_dir",
        ),
        *("cache.range_max_gb", *MEZZANINE_KEYS),
    ],
    inputs=_inputs,
    outputs=["out/master.mp4"],
    tool="ffmpeg",
    needs=[
        *(f"work/{f}" for f in ("edl.json", "picture.json", "captions.ass", "mix.wav", "ingest.json", "redact.json")),
        *("work/words_out.json", "work/mezz.json", "work/mezz/**", "work/overlays/*.json"),
        *("work/camoverlay/**", "work/graphics/**", "work/layout/**", "work/cards/**"),  # overlay clips in manifests
        *("work/moves.json", "work/broll/**", "work/sfx.json", "work/mix_sfx.wav"),
    ],
    writes=[
        "out/master.json",
        "out/master.part.mp4",
        "out/qa.json",
        "work/render/**",
        "work/master.filter",
    ],  # qa.json: removed (a new master is ungated) or failed
    mem_gb=2.0,
)
def render(ctx: Ctx) -> None:
    """Render the master: kept pieces frame-exact, picture plan, overlays, captions last, one delivery encode."""
    ctx.o("qa.json").unlink(missing_ok=True)  # a new master has not been gated: no older verdict may stand for it
    ing, edl, plan = (
        read_artifact(ctx.w("ingest.json"), "ingest"),
        read_artifact(ctx.w("edl.json"), "edl"),
        read_artifact(ctx.w("picture.json"), "picture"),
    )
    burn = (
        bool(ctx.p("captions.burn", True))
        and ctx.p("captions.mode", "running") != "off"
        and ctx.w("captions.ass").exists()
        and bool(read_artifact(ctx.w("words_out.json"), "words_out"))
    )
    ass = ctx.w("captions.ass") if burn else None
    writer = mezzanine_writer(ctx)
    colour = output_colour(video_stream(probe(ing["main"])))
    fast = (
        writer is None
        and not load_overlays(ctx)
        and not redact_mod.load(ctx)
        and not _bumpers(ctx)
        and not lead_pad_frames(edl, output_fps(edl, ing))
        and not tail_pad_frames(edl, output_fps(edl, ing))
        and in_source_order(edl["pieces"])
    )
    rd = ctx.w(RENDER_DIR)
    try:
        info = fast_path(ctx, ing, edl, plan, ass, colour) if fast else window_path(ctx, ing, edl, plan, ass, writer, colour)
        dst = ctx.o("master.mp4")
        got = count_frames(dst)
        if got != info["frames"]:
            _gate_fail(
                ctx,
                "render.frame_count",
                f"master has {got} frames; the EDL (and bumpers) need exactly {info['frames']}",
                "report a bug with work/edl.json and the render filter scripts in work/",
            )
        pr = probe(dst)
        vs = video_stream(pr)
        a = (audio_streams(pr) or [{}])[0]
        fps = output_fps(edl, ing)
        dv, da = info["frames"] / float(fps_rational(fps)), float(a.get("duration") or 0)
        if abs(dv - da) > 1 / fps:
            _gate_fail(
                ctx,
                "render.av_duration",
                f"master audio lasts {da:.3f} s, the picture {dv:.3f} s (more than one frame apart)",
                "check work/mix.wav (the audio stage) and the bumpers' audio",
            )
        ctx.events.preview(dst)
    finally:
        if not ctx.p("render.keep_mezzanine", False):
            shutil.rmtree(rd, ignore_errors=True)  # window parts are rebuilt on a re-run; the mezzanine stays until qa
    out = {
        "file": str(dst),
        "runtime": float(pr["format"]["duration"]),
        "width": vs["width"],
        "height": vs["height"],
        "captions_burned": bool(burn),
        "pieces": len(edl["pieces"]),
        "expected_frames": info["frames"],
        "colour": {"space": colour.space, "primaries": colour.primaries, "trc": colour.trc, "range": "tv"},
        **info,
    }
    write_artifact(ctx.o("master.json"), "master", out)
    log(
        f"render: {dst.name} {out['width']}x{out['height']} {out['frames']} frames via {info['encoder']['encoder']} ({info['path']} path)"
    )
