"""Fast path: the v0.1 single ffmpeg pass, for profiles with no mezzanine stage and no overlays (DESIGN 10.15).

One decode of the main rush, conformed to CFR at the output rate (``media.cfr_filter``), split into one ``trim`` per
kept piece by frame index (``start = round(src0 * fps)``, exactly ``f1 - f0`` frames), concatenated, then the picture
plan, the camera picture-in-picture (cut the same way), burned captions and the fastest working encoder with automatic
CPU fallback. The master has exactly ``sum(f1 - f0) = round(runtime * fps)`` frames. Pieces must be in source order
(one forward decode); intro/outro clips take the window path, so the picture is encoded once here too.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from ..hardware import ENCODERS, EncoderChoice, delivery_encoder
from ..media import Colour, fps_rational
from ..pipeline import Ctx, StageFailed
from ..stages.picture import fit_chain
from ..timeline import TAIL_CLONE, Piece
from ..util import filter_script_flag, log
from . import ff
from .camera import Seg, move_filter
from .compose import apply_dissolves, ass_filter, run_chain


def piece_starts(pieces: list[Piece], fps: float, offset: float = 0.0) -> list[tuple[int, int]]:
    """``(first source frame, frames)`` per piece on the CFR stream at ``fps``; pieces with no frames are skipped."""
    f = float(fps_rational(fps))  # the rate the conform actually runs at
    return [(max(0, round((p.src0 + offset) * f)), p.frames) for p in pieces if p.frames > 0]


def cut_chain(
    inp: str,
    runs: list[tuple[int, int]],
    fps: float,
    out: str,
    prefix: str,
    colour: Colour | None = None,
    dissolves: Mapping[int, int] | frozenset[int] = frozenset(),
    tail_clone: int = TAIL_CLONE,
) -> str:
    """``[inp]`` -> the runs back to back -> ``[out]`` with PTS N / rate (one decode, split per piece)."""
    r = fps_rational(fps)
    k = len(runs)
    g = [f"[{inp}]split={k}" + "".join(f"[{prefix}s{i}]" for i in range(k))] if k > 1 else [f"[{inp}]null[{prefix}s0]"]
    for i, (a, n) in enumerate(runs):
        g.append(run_chain(f"{prefix}s{i}", a, n, fps, f"{prefix}p{i}", colour, tail_clone=tail_clone))
    labels = [f"[{prefix}p{i}]" for i in range(k)]
    if dissolves:  # cut covers: the joins at these output frames pass through two blended frames
        labels = apply_dissolves(g, labels, [n for _a, n in runs], 0, dissolves, prefix)
    joined = "".join(labels)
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
    colour: Colour | None = None,
    moves: list[Seg] | None = None,
    dissolves: Mapping[int, int] | frozenset[int] = frozenset(),
    fades: list[str] | None = None,
    start_pad_frames: int = 0,
    main_tail_clone: int = TAIL_CLONE,
    cam_tail_clone: int = TAIL_CLONE,
) -> str:
    """The whole fast-path filter graph, ``[0:v]`` (and ``[1:v]`` for the camera) to ``[v]``. ``moves`` apply to the
    main picture only, never to the camera picture-in-picture or the captions. ``fades``: ``compose.edge_fades``
    filters, the last step before the pixel format (captions fade with the picture). ``start_pad_frames`` prepends
    clones of the uncaptioned first frame; captions stay on the edit branch and are shifted once by the concat."""
    W, H = plan["width"], plan["height"]
    total = sum(p.frames for p in pieces)
    mv = move_filter(moves or [], 0, total)  # on output frames, after the picture plan, before the fit (window path)
    g = [
        cut_chain("0:v", piece_starts(pieces, fps, main_offset), fps, "cut", "m", colour, dissolves, main_tail_clone),
        "[cut]null" + "".join("," + x for x in [*plan["pre"], *([mv] if mv else [])]) + "[in]",
        fit_chain(plan["fit"], W, H),
    ]
    last = "out"
    if cam_input and plan.get("pip"):
        pp = plan["pip"]
        cw = int(W * pp["size"]) // 2 * 2
        m = int(W * pp["margin"])
        x = {"bottom-right": f"W-w-{m}", "bottom-left": f"{m}", "top-right": f"W-w-{m}", "top-left": f"{m}"}[pp["corner"]]
        y = {"bottom-right": f"H-h-{m}", "bottom-left": f"H-h-{m}", "top-right": f"{m}", "top-left": f"{m}"}[pp["corner"]]
        g.append(cut_chain("1:v", piece_starts(pieces, fps, pp["offset"]), fps, "camcut", "c", colour, tail_clone=cam_tail_clone))
        g.append(f"[camcut]scale={cw}:-2:flags=lanczos[cam]")
        g.append(f"[out][cam]overlay={x}:{y}:eof_action=pass[pip]")
        last = "pip"
    tail = []
    if start_pad_frames and ass is not None:
        rate = fps_rational(fps)
        g.append(f"[{last}]split=2[padfirst][edit]")
        g.append(
            f"[padfirst]trim=end_frame=1,setpts=PTS-STARTPTS,"
            f"tpad=stop_mode=clone:stop={start_pad_frames - 1},"
            f"setpts=N/({rate.numerator}/{rate.denominator})/TB[hold]"
        )
        g.append(f"[edit]{ass_filter(ass, fontsdir)}[captioned]")
        g.append("[hold][captioned]concat=n=2:v=1:a=0[padded]")
        last = "padded"
    else:
        if start_pad_frames:
            tail.append(f"tpad=start_mode=clone:start={start_pad_frames}")
        if ass is not None:
            tail.append(ass_filter(ass, fontsdir))
    tail += fades or []
    tail.append("format=yuv420p")
    g.append(f"[{last}]" + ",".join(tail) + "[v]")
    return ";".join(g)


def delivery_choices(ctx: Ctx) -> list[EncoderChoice]:
    """The profile's delivery encoders: ``hardware.encode`` picks the first (``auto``: the best working local encoder,
    whatever ``hardware.accel`` says, ADR 0020), CPU follows a GPU encoder as the fallback."""
    codec = ctx.p("hardware.codec", "h264")
    q = int(ctx.p("hardware.quality", 20))
    accel, enc = delivery_encoder(
        str(ctx.p("hardware.encode", "auto") or "auto"), str(ctx.p("hardware.accel", "auto")), codec, ctx.caps
    )
    tries = [EncoderChoice.delivery(accel, enc, q)]
    if accel != "cpu":
        tries.append(EncoderChoice.delivery("cpu", ENCODERS["cpu"][codec], q))
    return tries


def encode(
    ctx: Ctx,
    graph: str,
    inputs: list[list[str]],
    audio: Path,
    fps: float,
    frames: int,
    dst: Path,
    colour: Colour | None = None,
    choices: list[EncoderChoice] | None = None,
    audio_bitrate: str | None = None,
) -> dict:
    """One pass: graph + finished audio -> dst, GPU encoder first, CPU fallback. Exactly ``frames`` video frames.

    ``choices`` and ``audio_bitrate`` replace the profile's encoders and bitrate (the draft tier, ``rushes.draft``)."""
    if choices is None:
        choices = delivery_choices(ctx)
    r = fps_rational(fps)
    rate = f"{r.numerator}/{r.denominator}"
    gf = ctx.w(f"{dst.stem}.filter")  # one per output: the master and the shorts encode at the same time (ADR 0020)
    tmp = dst.with_name(dst.stem + ".part" + dst.suffix)
    last_err = ""
    for ch in choices:
        accel, enc, pre, vf_tail, cargs = ch.accel, ch.encoder, list(ch.pre), list(ch.vf_tail), list(ch.cargs)
        gtxt = graph if not vf_tail else graph.replace("format=yuv420p[v]", "format=yuv420p," + ",".join(vf_tail) + "[v]")
        gf.write_text(gtxt)
        cmd = ["ffmpeg", "-v", "error", "-y", *pre]
        for i in inputs:
            cmd += i
        cmd += [
            *("-i", str(audio), filter_script_flag(), str(gf), "-map", "[v]", "-map", f"{len(inputs)}:a"),
            *cargs,
            *(colour.args() if colour else []),
            *("-r", rate, "-frames:v", str(frames)),
            *("-c:a", "aac", "-b:a", audio_bitrate or ctx.p("render.audio_bitrate", "384k"), "-ar", "48000", "-ac", "2"),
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
