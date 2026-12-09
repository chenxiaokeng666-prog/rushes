"""Fast path: the v0.1 single ffmpeg pass, for profiles with no mezzanine stage and no overlays (DESIGN 10.15).

One decode of the main rush, conformed to CFR at the output rate (``media.cfr_filter``), split into one ``trim`` per
kept piece by frame index (``start = round(src0 * fps)``, exactly ``f1 - f0`` frames), concatenated, then the picture
plan, the camera picture-in-picture (cut the same way), burned captions and the fastest working encoder with automatic
CPU fallback. The master has exactly ``sum(f1 - f0) = round(runtime * fps)`` frames.
"""

from __future__ import annotations

from pathlib import Path

from ..hardware import ENCODERS, encoder_args, pick_encoder
from ..media import fps_rational, probe, video_stream
from ..pipeline import Ctx, StageFailed
from ..stages.picture import fit_chain
from ..timeline import Piece
from ..util import log
from . import ff
from .compose import ass_filter, run_chain


def piece_starts(pieces: list[Piece], fps: float, offset: float = 0.0) -> list[tuple[int, int]]:
    """``(first source frame, frames)`` per piece on the CFR stream at ``fps``; pieces with no frames are skipped."""
    f = float(fps_rational(fps))  # the rate the conform actually runs at
    return [(max(0, round((p.src0 + offset) * f)), p.frames) for p in pieces if p.frames > 0]


def cut_chain(inp: str, runs: list[tuple[int, int]], fps: float, out: str, prefix: str) -> str:
    """``[inp]`` -> the runs back to back -> ``[out]`` with PTS N / rate (one decode, split per piece)."""
    r = fps_rational(fps)
    k = len(runs)
    g = [f"[{inp}]split={k}" + "".join(f"[{prefix}s{i}]" for i in range(k))] if k > 1 else [f"[{inp}]null[{prefix}s0]"]
    for i, (a, n) in enumerate(runs):
        g.append(run_chain(f"{prefix}s{i}", a, n, fps, f"{prefix}p{i}"))
    joined = "".join(f"[{prefix}p{i}]" for i in range(k))
    g.append(
        f"{joined}concat=n={k}:v=1:a=0,setpts=N/({r.numerator}/{r.denominator})/TB[{out}]"
        if k > 1
        else f"{joined}setpts=N/({r.numerator}/{r.denominator})/TB[{out}]"
    )
    return ";".join(g)


def video_graph(
    pieces: list[Piece],
    fps: float,
    plan: dict,
    ass: Path | None,
    fontsdir: str | None,
    cam_input: bool,
    main_offset: float = 0.0,
) -> str:
    """The whole fast-path filter graph, ``[0:v]`` (and ``[1:v]`` for the camera) to ``[v]``."""
    W, H = plan["width"], plan["height"]
    g = [
        cut_chain("0:v", piece_starts(pieces, fps, main_offset), fps, "cut", "m"),
        "[cut]null" + "".join("," + x for x in plan["pre"]) + "[in]",
        fit_chain(plan["fit"], W, H),
    ]
    last = "out"
    if cam_input and plan.get("pip"):
        pp = plan["pip"]
        cw = int(W * pp["size"]) // 2 * 2
        m = int(W * pp["margin"])
        x = {"bottom-right": f"W-w-{m}", "bottom-left": f"{m}", "top-right": f"W-w-{m}", "top-left": f"{m}"}[pp["corner"]]
        y = {"bottom-right": f"H-h-{m}", "bottom-left": f"H-h-{m}", "top-right": f"{m}", "top-left": f"{m}"}[pp["corner"]]
        g.append(cut_chain("1:v", piece_starts(pieces, fps, pp["offset"]), fps, "camcut", "c"))
        g.append(f"[camcut]scale={cw}:-2:flags=lanczos[cam]")
        g.append(f"[out][cam]overlay={x}:{y}:eof_action=pass[pip]")
        last = "pip"
    tail = [ass_filter(ass, fontsdir)] if ass is not None else []
    tail.append("format=yuv420p")
    g.append(f"[{last}]" + ",".join(tail) + "[v]")
    return ";".join(g)


def encode(ctx: Ctx, graph: str, inputs: list[list[str]], audio: Path, fps: float, frames: int, dst: Path) -> dict:
    """One pass: graph + finished audio -> dst, GPU encoder first, CPU fallback. Exactly ``frames`` video frames."""
    accel_pref = ctx.p("hardware.accel", "auto")
    codec = ctx.p("hardware.codec", "h264")
    q = int(ctx.p("hardware.quality", 20))
    tries = [pick_encoder(accel_pref, codec, ctx.caps)]
    if tries[0][0] != "cpu":
        tries.append(("cpu", ENCODERS["cpu"][codec]))
    r = fps_rational(fps)
    rate = f"{r.numerator}/{r.denominator}"
    gf = ctx.w("render.filter")
    tmp = dst.with_name(dst.stem + ".part" + dst.suffix)
    last_err = ""
    for accel, enc in tries:
        pre, vf_tail, cargs = encoder_args(accel, enc, q)
        gtxt = graph if not vf_tail else graph.replace("format=yuv420p[v]", "format=yuv420p," + ",".join(vf_tail) + "[v]")
        gf.write_text(gtxt)
        cmd = ["ffmpeg", "-v", "error", "-y", *pre]
        for i in inputs:
            cmd += i
        cmd += [
            *("-i", str(audio), "-filter_complex_script", str(gf), "-map", "[v]", "-map", f"{len(inputs)}:a"),
            *cargs,
            *("-r", rate, "-frames:v", str(frames)),
            *("-c:a", "aac", "-b:a", ctx.p("render.audio_bitrate", "320k"), "-ar", "48000"),
            *("-t", f"{frames / float(r):.6f}", "-movflags", "+faststart", str(tmp)),
        ]
        log(f"render: encoding with {enc} ({accel})")
        res = ff.ffmpeg(cmd)
        if res.returncode == 0:
            tmp.replace(dst)
            return {"accel": accel, "encoder": enc}
        tmp.unlink(missing_ok=True)
        last_err = res.stderr[-1500:]
        log(f"render: {enc} failed; " + ("falling back to CPU" if accel != "cpu" else "no fallback left"))
    raise StageFailed(f"ffmpeg render failed:\n{last_err}")


def join_bumpers(ctx: Ctx, master: Path, intro: str, outro: str) -> None:
    """Prepend/append intro and outro clips, conformed to the master's size, rate and audio format (re-encodes)."""
    parts = [Path(p).expanduser() for p in (intro,) if p] + [master] + [Path(p).expanduser() for p in (outro,) if p]
    for p in parts:
        if not p.exists():
            raise StageFailed(f"bumper not found: {p}")
    W, H = int(ctx.p("render.width")), int(ctx.p("render.height"))
    vs = video_stream(probe(master))
    fps = vs.get("avg_frame_rate", "30/1")
    g = []
    for i in range(len(parts)):
        g.append(
            f"[{i}:v]scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps={fps},setsar=1,format=yuv420p[v{i}];"
            f"[{i}:a]aformat=sample_rates=48000:channel_layouts=stereo[a{i}]"
        )
    g.append("".join(f"[v{i}][a{i}]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=1:a=1[v][a]")
    tmp = master.with_name("master_bumpers.mp4")
    cmd = ["ffmpeg", "-v", "error", "-y"]
    for p in parts:
        cmd += ["-i", str(p)]
    cmd += ["-filter_complex", ";".join(g), "-map", "[v]", "-map", "[a]"]
    cmd += ["-c:v", "libx264", "-crf", "18", "-preset", "medium", "-c:a", "aac"]
    cmd += ["-b:a", ctx.p("render.audio_bitrate", "320k"), "-movflags", "+faststart", str(tmp)]
    res = ff.ffmpeg(cmd)
    if res.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise StageFailed(f"joining intro/outro failed:\n{res.stderr[-1500:]}")
    tmp.replace(master)
