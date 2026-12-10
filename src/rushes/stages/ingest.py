"""ingest: find the media in the take folder, probe it, extract the master audio and sync any extra files."""

from __future__ import annotations

import fnmatch
import os
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

from ..artifacts import write_artifact
from ..media import AUDIO_EXT, VIDEO_EXT, audio_streams, detect_vfr, fps_of, probe, video_stream
from ..pipeline import Ctx, StageFailed, stage
from ..util import log, run


def media_files(take: Path) -> list[Path]:
    return sorted(p for p in take.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXT | AUDIO_EXT)


def pick(files: list[Path], pattern: str, exclude: set[Path]) -> Path | None:
    c = [f for f in files if f not in exclude and fnmatch.fnmatch(f.name.lower(), pattern.lower())]
    return max(c, key=lambda f: f.stat().st_size) if c else None


def _outside(files: list[Path], take: Path) -> list[Path]:
    """Agent sessions (RUSHES_AGENT_GUARD=1): media whose resolved path leaves the take folder (a symlink out)."""
    if os.environ.get("RUSHES_AGENT_GUARD") != "1":
        return []
    root = take.resolve()
    return [f for f in files if not f.resolve().is_relative_to(root)]


def _inputs(ctx: Ctx) -> list[Path]:
    files = media_files(ctx.take)
    bad = set(_outside(files, ctx.take))
    return [f for f in files if f not in bad]  # never hash a file the stage will refuse


def xcorr_offset(a: np.ndarray, b: np.ndarray, sr: int, max_lag_s: float = 10.0) -> tuple[float, float]:
    """Offset (s) such that b(t) ~ a(t - offset), plus a peak/background confidence. Clap-free sync."""
    a = (a - a.mean()) / (a.std() + 1e-9)
    b = (b - b.mean()) / (b.std() + 1e-9)
    c = fftconvolve(b, a[::-1], mode="full")
    lags = np.arange(-len(a) + 1, len(b))
    win = np.abs(lags) <= max_lag_s * sr
    k = int(np.argmax(np.where(win, c, -np.inf)))
    bg = np.sort(np.abs(c[win]))
    conf = float(c[k] / (bg[max(0, len(bg) - 200)] + 1e-9))
    return float(lags[k] / sr), conf


def _load8k(p: Path, seconds: int = 180) -> np.ndarray:
    x, sr = sf.read(p, dtype="float32", frames=48000 * seconds, always_2d=True)
    x = x.mean(1)
    step = sr // 8000 if sr % 8000 == 0 else 1
    return x[::step]


@stage(
    "ingest",
    reads=["ingest"],
    inputs=_inputs,
    outputs=["work/ingest.json", "work/voice.wav"],
    tool="ffmpeg",
    needs=[],
    writes=["work/cam_audio.wav", "work/main_audio.wav"],
    share=True,
)
def ingest(ctx: Ctx) -> None:
    """Find the take's files, probe them, extract the master audio (48 kHz mono) and sync extra files by cross-correlation."""
    files = media_files(ctx.take)
    bad = _outside(files, ctx.take)
    if bad:
        raise StageFailed(
            f"agent session: {', '.join(f.name for f in bad)} in {ctx.take} resolves to a file outside the take folder",
            kind="usage",
            fix="copy the media into the take folder instead of linking to it, or run the take yourself without the agent",
        )
    videos = [f for f in files if f.suffix.lower() in VIDEO_EXT]
    if not videos:
        raise StageFailed(
            f"no video files in {ctx.take} (looked for {', '.join(sorted(VIDEO_EXT))})",
            fix="put the take's video file in the take folder",
        )
    cam_pat, aud_pat, main_pat = ctx.p("ingest.cam"), ctx.p("ingest.audio"), ctx.p("ingest.main")
    cam = pick(videos, cam_pat, set()) if cam_pat else None
    main = pick(videos, main_pat, {cam} if cam else set()) if main_pat else None
    if main is None:
        rest = [v for v in videos if v != cam]
        if not rest:
            raise StageFailed("only a camera file matched; set [ingest] main")
        # An OBS-style program*.* file is the finished composite (camera already in it): it is the base only when
        # nothing else is left, so a cam + screen + program take puts the screen under the camera, not the camera twice.
        raw = [v for v in rest if not v.name.lower().startswith("program")]
        main = max(raw or rest, key=lambda f: f.stat().st_size)
    if cam == main:
        cam = None
    ext_audio = pick(files, aud_pat, {main, cam}) if aud_pat else None
    pr = probe(main)
    vs = video_stream(pr)
    if vs is None:
        raise StageFailed(f"{main.name} has no video stream")
    aud = audio_streams(pr)
    info = {
        "main": str(main),
        "cam": str(cam) if cam else None,
        "audio_file": str(ext_audio) if ext_audio else None,
        "duration": float(pr["format"]["duration"]),
        "width": vs.get("width"),
        "height": vs.get("height"),
        "fps": fps_of(vs),
        "codec": vs.get("codec_name"),
        "rotation": int((vs.get("tags") or {}).get("rotate", 0) or 0),
        "audio_streams": len(aud),
        "offsets": {},
        "warnings": [],
    }
    # Variable frame rate (phone footage): recorded here; the conform to CFR at the average rate (info["fps"]) happens
    # at the first decode that needs frames (media.cfr_filter), and every piece's frame maths uses that rate.
    vfr, ev = detect_vfr(main, vs)
    info["vfr"] = vfr
    info["frame_rate_probe"] = ev
    if vfr:
        msg = (
            f"{main.name} has a variable frame rate (container {ev['r_frame_rate']} fps, average {ev['avg_frame_rate']} fps,"
            f" frame duration spread {ev['duration_spread']:.0%}); conformed to constant {info['fps']:.3f} fps"
        )
        info["warnings"].append(msg)
        log("ingest: WARNING: " + msg)
    src_audio = ext_audio or main
    if not ext_audio and not aud:
        raise StageFailed(f"{main.name} has no audio stream and no [ingest] audio file was found")
    track = 0 if ext_audio else min(int(ctx.p("ingest.audio_track", 0)), len(aud) - 1)
    run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            src_audio,
            "-map",
            f"0:a:{track}",
            "-ac",
            "1",
            "-ar",
            "48000",
            "-c:a",
            "pcm_f32le",
            ctx.w("voice.wav"),
        ]
    )
    log(
        f"ingest: main={main.name} {info['width']}x{info['height']}@{info['fps']:.2f} {info['duration']:.1f}s"
        + (f" cam={cam.name}" if cam else "")
        + (f" audio={ext_audio.name}" if ext_audio else "")
    )
    # sync: every extra file is placed on the master audio's clock (file_t = master_t + offset)
    extras = {"cam": cam} | ({"main": main} if ext_audio else {})
    if ctx.p("ingest.sync") == "xcorr":
        ref = _load8k(ctx.w("voice.wav"))
        for role, f in extras.items():
            if f is None:
                continue
            if not audio_streams(probe(f)):
                info["offsets"][role] = 0.0
                log(f"ingest: {role} has no audio; offset 0 assumed")
                continue
            tmp = ctx.w(f"{role}_audio.wav")
            run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    f,
                    "-map",
                    "0:a:0",
                    "-ac",
                    "1",
                    "-ar",
                    "8000",
                    "-t",
                    "180",
                    "-c:a",
                    "pcm_f32le",
                    tmp,
                ]
            )
            off, conf = xcorr_offset(ref, _load8k(tmp), 8000)
            info["offsets"][role] = round(off, 4)
            info["offsets"][role + "_confidence"] = round(conf, 2)
            log(f"ingest: {role} offset {off:+.3f}s (confidence {conf:.1f})" + ("  WARNING: weak peak" if conf < 1.5 else ""))
    else:
        info["offsets"] = {k: 0.0 for k, f in extras.items() if f}
    write_artifact(ctx.w("ingest.json"), "ingest", info)
