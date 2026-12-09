"""Compose one window, join the windows, encode once (ADR 0006 decisions 3-4, video-use rules).

Every read conforms to CFR first (``media.cfr_filter``, exact rational rate, so a frame's PTS is its frame index) and
cuts by frame index with ``trim=start_pts:end_pts``; input seeking (``-ss`` with ``-copyts``) only skips decoding and
never moves a cut. Inside a window: base picture (mezzanine or source pieces, each through the picture filter plan),
then the camera picture-in-picture, then the overlays bottom to top, each PTS-shifted so its own frame 0 lands on its
``out0``, then captions (ASS, output time) last. Windows are lossless FFV1 parts; the joined picture is encoded once.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from ..hardware import EncoderChoice
from ..media import cfr_filter, count_frames, fps_rational
from ..pipeline import StageFailed
from ..stages.picture import fit_chain
from . import ff
from .windows import Window

SEEK_MARGIN_S = 2.0  # seek this far before the first needed frame: decode only, the frame index decides the cut


@dataclass(frozen=True)
class Source:
    """A run of frames from one file: frames ``[start, start + frames)`` of its CFR-conformed stream."""

    path: str
    start: int
    frames: int


@dataclass
class WindowSources:
    """Everything a window reads. ``base`` (and ``cam``) are runs placed back to back on the output from frame 0:
    ``(output frame where the run starts, Source)``, one per kept piece."""

    fps: float
    rate: str  # the exact output rate, e.g. "30000/1001"
    width: int
    height: int
    pix_fmt: str
    base: list[tuple[int, Source]]
    overlays: dict[str, dict] = field(default_factory=dict)  # id -> overlay manifest entry
    pre: list[str] = field(default_factory=list)  # picture plan filters (denoise, LUT, grade)
    fit: str = "pad"
    cam: list[tuple[int, Source]] | None = None
    pip: dict | None = None
    fontsdir: str | None = None

    def runs(self, which: str, f0: int, f1: int) -> list[Source]:
        """The parts of the ``base`` or ``cam`` runs that fall in output frames ``[f0, f1)``, in order."""
        out: list[Source] = []
        for at, s in getattr(self, which) or []:
            a, b = max(f0, at), min(f1, at + s.frames)
            if b > a:
                out.append(Source(s.path, s.start + (a - at), b - a))
        return out


def _labels(chain: str, prefix: str) -> str:
    return re.sub(r"\[(\w+)\]", lambda m: f"[{prefix}{m.group(1)}]", chain)


def _esc(p: str | Path) -> str:
    return str(p).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def ass_filter(ass: Path, fontsdir: str | None) -> str:
    return f"ass='{_esc(ass)}'" + (f":fontsdir='{_esc(fontsdir)}'" if fontsdir else "")


def run_chain(inp: str, start: int, frames: int, fps: float, out: str) -> str:
    """``[inp]`` -> exactly ``frames`` frames from index ``start`` of the CFR stream -> ``[out]`` (PTS from 0).

    ``tpad`` clones the last frame so a run that ends on the file's last frame is never one frame short."""
    return (
        f"[{inp}]{cfr_filter(fps)},tpad=stop_mode=clone:stop={frames},"
        f"trim=start_pts={start}:end_pts={start + frames},setpts=PTS-STARTPTS[{out}]"
    )


def output_pts(rate: str, f0: int) -> str:
    """Frame N of a window that starts on output frame ``f0`` is stamped with its output time (captions, overlays)."""
    return f"setpts=(N+{f0})/({rate})/TB"


def _input(path: str, start: int, fps: float) -> list[str]:
    t = start / fps - SEEK_MARGIN_S
    return (["-ss", f"{t:.6f}"] if t > 1.0 else []) + ["-i", path]


def compose_window(w: Window, sources: WindowSources, ass: Path | None, enc: EncoderChoice, dst: Path) -> None:
    """Write window ``w`` as exactly ``w.frames`` frames: base, picture-in-picture, overlays, then captions last."""
    S, n = sources, w.frames
    W, H, fps = S.width, S.height, S.fps
    inputs: list[list[str]] = []
    g: list[str] = []

    def add(path: str, start: int = 0) -> int:
        inputs.append(_input(path, start, fps))
        return len(inputs) - 1

    def picture(which: str, per_run: str) -> str:
        runs = S.runs(which, w.f0, w.f1)
        if sum(r.frames for r in runs) != n:
            raise StageFailed(f"window {w.f0}-{w.f1}: the {which} runs cover {sum(r.frames for r in runs)} of {n} frames")
        labels = []
        for k, r in enumerate(runs):  # per run: exact frames, then the plan (fit, LUT...) to a common W x H for concat
            i, pfx = add(r.path, r.start), f"{which}{k}_"
            g.append(run_chain(f"{i}:v", r.start, r.frames, fps, f"{pfx}in"))
            g.append(_labels(per_run, pfx))
            labels.append(f"[{pfx}out]")
        joined = "".join(labels)
        if len(labels) > 1:
            g.append(f"{joined}concat=n={len(labels)}:v=1:a=0[{which}c]")
        else:
            g.append(f"{joined}null[{which}c]")
        g.append(f"[{which}c]{output_pts(S.rate, w.f0)}[{which}]")
        return which

    pre = "".join("," + f for f in S.pre)
    base_chain = f"[in]null{pre}[pre];" + fit_chain(S.fit, W, H).replace("[in]", "[pre]")
    cur = picture("base", base_chain)
    if S.cam and S.pip:
        pp = S.pip
        cw = int(W * pp["size"]) // 2 * 2
        m = int(W * pp["margin"])
        x = f"W-w-{m}" if pp["corner"].endswith("right") else f"{m}"
        y = f"H-h-{m}" if pp["corner"].startswith("bottom") else f"{m}"
        cam = picture("cam", f"[in]scale={cw}:-2:flags=lanczos,setsar=1[out]")
        g.append(f"[{cur}][{cam}]overlay={x}:{y}:eof_action=pass[pip]")
        cur = "pip"
    for k, oid in enumerate(w.overlays):
        o = S.overlays[oid]
        clip = o.get("clip")
        if not clip or not Path(clip).exists():
            raise StageFailed(f"overlay {oid!r}: clip {clip!r} not found", fix="re-run the stage that registered the overlay")
        k0 = w.f0 - round(float(o["out0"]) * fps)  # the overlay's own frame 0 sits on its out0 (PTS shift)
        i = add(str(clip), k0)
        box = o.get("box") or {"x": 0, "y": 0, "w": 1, "h": 1}
        bw, bh = max(2, round(float(box["w"]) * W / 2) * 2), max(2, round(float(box["h"]) * H / 2) * 2)
        bx, by = round(float(box["x"]) * W), round(float(box["y"]) * H)
        g.append(
            f"[{i}:v]{cfr_filter(fps)},trim=start_pts={k0}:end_pts={k0 + n},{output_pts(S.rate, w.f0)},"
            f"format=yuva420p,scale={bw}:{bh}:flags=lanczos[ov{k}]"
        )
        g.append(f"[{cur}][ov{k}]overlay={bx}:{by}:eof_action=pass:format=auto[c{k}]")
        cur = f"c{k}"
    tail = [ass_filter(ass, S.fontsdir)] if ass is not None else []  # captions last, in output time
    tail.append(f"format={enc.pix_fmt or S.pix_fmt}")
    g.append(f"[{cur}]" + ",".join(tail) + "[v]")
    dst.parent.mkdir(parents=True, exist_ok=True)
    gf = dst.with_suffix(".filter")
    gf.write_text(";\n".join(g))
    tmp = dst.with_name(dst.stem + ".part" + dst.suffix)
    cmd = ["ffmpeg", "-v", "error", "-y", "-copyts", "-start_at_zero"]
    for i in inputs:
        cmd += i
    cmd += ["-filter_complex_script", str(gf), "-map", "[v]", "-an", *enc.cargs]
    cmd += ["-pix_fmt", enc.pix_fmt or S.pix_fmt, "-fps_mode", "passthrough", "-frames:v", str(n), str(tmp)]
    r = ff.ffmpeg(cmd)
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise StageFailed(f"window {w.f0}-{w.f1} failed:\n{r.stderr[-1500:]}")
    got = count_frames(tmp)
    if got != n:
        tmp.unlink(missing_ok=True)
        raise StageFailed(f"window {w.f0}-{w.f1}: wrote {got} frames, the plan needs {n}", kind="gate_failed")
    tmp.replace(dst)


def concat_windows(parts: list[tuple[Path, int]], fps: float, dst: Path) -> None:
    """Stream-copy the FFV1 window parts together; each entry carries its explicit duration (frames / fps)."""
    lst = dst.with_suffix(".ffconcat")
    lines = ["ffconcat version 1.0"]
    for p, frames in parts:
        lines += [f"file '{str(Path(p).resolve())}'".replace("\\", "/"), f"duration {frames / fps:.9f}"]
    lst.write_text("\n".join(lines) + "\n")
    tmp = dst.with_name(dst.stem + ".part" + dst.suffix)
    r = ff.ffmpeg(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-map", "0:v", "-c", "copy", tmp])
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise StageFailed(f"joining the windows failed:\n{r.stderr[-1500:]}")
    want, got = sum(f for _p, f in parts), count_frames(tmp)
    if got != want:
        tmp.unlink(missing_ok=True)
        raise StageFailed(f"joined picture has {got} frames, the windows add up to {want}", kind="gate_failed")
    tmp.replace(dst)


def encode_delivery(
    src: Path, audio: Path, enc: EncoderChoice, dst: Path, *, fps: float, frames: int, audio_bitrate: str = "320k"
) -> None:
    """The single lossy encode: the joined picture (re-stamped on the exact CFR grid) plus the finished audio."""
    r = fps_rational(fps)
    rate = f"{r.numerator}/{r.denominator}"
    vf = [f"setpts=N/({rate})/TB", "format=yuv420p", *enc.vf_tail]
    tmp = dst.with_name(dst.stem + ".part" + dst.suffix)
    cmd = ["ffmpeg", "-v", "error", "-y", *enc.pre, "-i", str(src), "-i", str(audio), "-map", "0:v", "-map", "1:a"]
    cmd += ["-vf", ",".join(vf), *enc.cargs, "-r", rate, "-frames:v", str(frames)]
    cmd += ["-c:a", "aac", "-b:a", audio_bitrate, "-ar", "48000", "-t", f"{frames / float(r):.6f}"]
    cmd += ["-movflags", "+faststart", str(tmp)]
    res = ff.ffmpeg(cmd)
    if res.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise StageFailed(f"delivery encode with {enc.encoder} failed:\n{res.stderr[-1500:]}")
    tmp.replace(dst)
