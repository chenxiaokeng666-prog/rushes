"""render: the master. One ffmpeg pass: frame-accurate select of the kept pieces, the picture plan (look, fit, camera
picture-in-picture), burned captions, the finished audio, and the fastest working encoder with automatic CPU fallback."""

from __future__ import annotations

import subprocess
from pathlib import Path

from ..artifacts import read_artifact, write_artifact
from ..hardware import ENCODERS, encoder_args, pick_encoder
from ..media import probe, video_stream
from ..pipeline import Ctx, StageFailed, stage
from ..util import log, run
from .picture import fit_chain


def select_expr(pieces: list[dict], offset: float = 0.0) -> str:
    return "+".join(f"between(t,{p['src0'] + offset:.4f},{p['src1'] + offset - 0.0005:.4f})" for p in pieces)


def video_graph(
    pieces: list[dict],
    fps: float,
    plan: dict,
    ass: Path | None,
    fontsdir: str | None,
    out_fps: float,
    cam_input: bool,
    main_offset: float = 0.0,
) -> str:
    W, H = plan["width"], plan["height"]
    g = [
        f"[0:v]fps={fps:.6f},select='{select_expr(pieces, main_offset)}',setpts=N/({fps:.6f}*TB)"
        + "".join("," + f for f in plan["pre"])
        + "[in]",
        fit_chain(plan["fit"], W, H),
    ]
    last = "out"
    if cam_input and plan.get("pip"):
        pp = plan["pip"]
        cw = int(W * pp["size"]) // 2 * 2
        m = int(W * pp["margin"])
        x = {"bottom-right": f"W-w-{m}", "bottom-left": f"{m}", "top-right": f"W-w-{m}", "top-left": f"{m}"}[pp["corner"]]
        y = {"bottom-right": f"H-h-{m}", "bottom-left": f"H-h-{m}", "top-right": f"{m}", "top-left": f"{m}"}[pp["corner"]]
        g.append(
            f"[1:v]fps={fps:.6f},select='{select_expr(pieces, pp['offset'])}',setpts=N/({fps:.6f}*TB),scale={cw}:-2:flags=lanczos[cam]"
        )
        g.append(f"[out][cam]overlay={x}:{y}:eof_action=pass[pip]")
        last = "pip"
    tail = []
    if ass is not None:
        a = str(ass).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
        tail.append(f"ass='{a}'" + (f":fontsdir='{fontsdir}'" if fontsdir else ""))
    if out_fps:
        tail.append(f"fps={out_fps}")
    tail.append("format=yuv420p")
    g.append(f"[{last}]" + ",".join(tail) + "[v]")
    return ";".join(g)


def encode(ctx: Ctx, graph: str, inputs: list[list[str]], audio: Path, runtime: float, dst: Path) -> dict:
    accel_pref = ctx.p("hardware.accel", "auto")
    codec = ctx.p("hardware.codec", "h264")
    q = int(ctx.p("hardware.quality", 20))
    tries = [pick_encoder(accel_pref, codec, ctx.caps)]
    if tries[0][0] != "cpu":
        tries.append(("cpu", ENCODERS["cpu"][codec]))
    gf = ctx.w("render.filter")
    last_err = ""
    for accel, enc in tries:
        pre, vf_tail, cargs = encoder_args(accel, enc, q)
        gtxt = graph if not vf_tail else graph.replace("format=yuv420p[v]", "format=yuv420p," + ",".join(vf_tail) + "[v]")
        gf.write_text(gtxt)
        cmd = ["ffmpeg", "-v", "error", "-y", *pre]
        for i in inputs:
            cmd += i
        cmd += [
            "-i",
            str(audio),
            "-filter_complex_script",
            str(gf),
            "-map",
            "[v]",
            "-map",
            f"{len(inputs)}:a",
            *cargs,
            "-c:a",
            "aac",
            "-b:a",
            ctx.p("render.audio_bitrate", "320k"),
            "-ar",
            "48000",
            "-t",
            f"{runtime:.4f}",
            "-movflags",
            "+faststart",
            str(dst),
        ]
        log(f"render: encoding with {enc} ({accel})")
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            return {"accel": accel, "encoder": enc}
        last_err = r.stderr[-1500:]
        log(f"render: {enc} failed; " + ("falling back to CPU" if accel != "cpu" else "no fallback left"))
    raise StageFailed(f"ffmpeg render failed:\n{last_err}")


def join_bumpers(ctx: Ctx, master: Path, intro: str, outro: str) -> None:
    """Prepend/append intro and outro clips, conformed to the master's size, rate and audio format."""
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
    run(
        cmd
        + [
            "-filter_complex",
            ";".join(g),
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "medium",
            "-c:a",
            "aac",
            "-b:a",
            ctx.p("render.audio_bitrate", "320k"),
            "-movflags",
            "+faststart",
            tmp,
        ]
    )
    tmp.replace(master)


@stage(
    "render",
    reads=["render", "hardware", "captions.burn", "brand_values.font_dir"],
    inputs=["work/edl.json", "work/picture.json", "work/captions.ass", "work/mix.wav", "work/ingest.json"],
    outputs=["out/master.mp4"],
    tool="ffmpeg",
)
def render(ctx: Ctx) -> None:
    """Render the master: kept pieces, picture plan, burned captions, finished audio; GPU encoder with CPU fallback."""
    ing, edl, plan = (
        read_artifact(ctx.w("ingest.json"), "ingest"),
        read_artifact(ctx.w("edl.json"), "edl"),
        read_artifact(ctx.w("picture.json"), "picture"),
    )
    burn = (
        bool(ctx.p("captions.burn", True))
        and ctx.w("captions.ass").exists()
        and read_artifact(ctx.w("words_out.json"), "words_out")
    )
    inputs = [["-i", ing["main"]]]
    cam = bool(plan.get("pip") and ing.get("cam"))
    if cam:
        inputs.append(["-i", ing["cam"]])
    graph = video_graph(
        edl["pieces"],
        ing["fps"],
        plan,
        ctx.w("captions.ass") if burn else None,
        ctx.p("brand_values.font_dir") or None,
        float(ctx.p("render.fps", 0) or 0),
        cam,
        float(ing.get("offsets", {}).get("main", 0.0)),
    )
    dst = ctx.o("master.mp4")
    used = encode(ctx, graph, inputs, ctx.w("mix.wav"), edl["runtime"], dst)
    if ctx.p("render.intro") or ctx.p("render.outro"):
        join_bumpers(ctx, dst, ctx.p("render.intro"), ctx.p("render.outro"))
    pr = probe(dst)
    vs = video_stream(pr)
    info = {
        "file": str(dst),
        "runtime": float(pr["format"]["duration"]),
        "width": vs["width"],
        "height": vs["height"],
        "encoder": used,
        "captions_burned": bool(burn),
        "pieces": len(edl["pieces"]),
    }
    write_artifact(ctx.o("master.json"), "master", info)
    log(f"render: {dst.name} {info['width']}x{info['height']} {info['runtime']:.1f}s via {used['encoder']}")
