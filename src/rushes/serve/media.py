"""Pictures and sound for the local API: before / after frames per stage, and waveform peaks. ffmpeg on local files.

Every path comes through ``guard.confine``: the source the EDL names must lie under the serve root."""

from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path

import numpy as np

from ..contract import RushesError
from ..util import jload, which
from .guard import Refused, confine

PICTURE_STAGES = ("render", "draft", "skin", "bokeh")  # stages with a picture at output time


class NotThere(Exception):
    """A file the request needs does not exist (yet): 404 with ``fix``."""

    def __init__(self, message: str, fix: str):
        super().__init__(message)
        self.message, self.fix = message, fix


def _ffmpeg() -> str:
    f = which("ffmpeg")
    if not f:
        raise RushesError("missing_tool", "ffmpeg not found", fix="install ffmpeg 6+ and put it on PATH")
    return f


def frame_png(video: Path, t: float, height: int) -> bytes:
    """One frame of ``video`` at ``t`` seconds as PNG, ``height`` pixels high."""
    cmd = [_ffmpeg(), "-v", "error", "-nostdin", "-ss", f"{max(0.0, t):.3f}", "-i", str(video), "-frames:v", "1",
           "-vf", f"scale=-2:{height}", "-f", "image2pipe", "-vcodec", "png", "-"]  # fmt: skip
    r = subprocess.run(cmd, capture_output=True, timeout=60, check=False)  # noqa: S603
    if r.returncode != 0 or not r.stdout:
        raise RushesError(
            "stage_failed", f"ffmpeg could not read a frame of {video.name} at {t:.3f}s", fix="check the file plays"
        )
    return r.stdout


def piece_at(edl: dict, at: float) -> tuple[int, dict]:
    pieces = edl["pieces"]
    for k, p in enumerate(pieces):
        if p["out0"] <= at < p["out1"]:
            return k, p
    if pieces and abs(at - pieces[-1]["out1"]) < 1e-6:
        return len(pieces) - 1, pieces[-1]
    raise RushesError(
        "usage",
        f"at={at} is outside the edit (0 to {edl.get('runtime', pieces[-1]['out1'] if pieces else 0)} s)",
        fix="pass an output time inside the video",
    )


def _need(p: Path, what: str, fix: str) -> Path:
    if not p.is_file():
        raise NotThere(f"no {what} yet", fix)
    return p


def _source(root: Path, run: Path, source: str) -> Path:
    """The take's video: the EDL's source when it lies under the root, else the file of that name in the run's take
    folder (<take>/_rushes/<profile>: a take folder that was moved or copied). Never a file outside the root."""
    take = run.parent.parent
    for cand in (source, str(take / Path(source).name)):
        if not cand:
            continue
        try:
            p = confine(root, str(Path(cand).resolve().relative_to(Path(root).resolve())))
        except (ValueError, Refused):
            continue
        if p.is_file():
            return p
    raise NotThere("the take's source video is not under the serve root", "serve the folder that holds the take")


def before_after(root: Path, run: Path, stage: str, at: float, view: str, height: int, rerun: str) -> bytes:
    """PNG of the source frame (before) and ``stage``'s picture (after) at output time ``at``; ``view`` side / before /
    after. ``rerun`` is the command that makes the run's files (for fixes)."""
    if stage not in PICTURE_STAGES:
        raise NotThere(f"stage {stage} has no picture of its own", f"use one of: {', '.join(PICTURE_STAGES)}")
    edl_p = _need(run / "work" / "edl.json", "edit (work/edl.json)", f"{rerun} --to cut")
    edl = jload(edl_p)
    k, piece = piece_at(edl, at)
    src = _source(root, run, str(edl.get("source") or ""))
    t_src = piece["src0"] + (at - piece["out0"])
    fps = float(edl.get("out_fps") or edl.get("fps") or 30)
    if stage == "render":
        after, t_after = _need(run / "out" / "master.mp4", "master", rerun), at
    elif stage == "draft":
        after, t_after = _need(run / "work" / "draft" / "draft.mp4", "draft", f"{rerun} --tier draft (R1)"), at
    else:
        mezz = run / "work" / "mezz" / f"{k:04d}.mkv"
        after = _need(mezz, f"{stage} picture for piece {k} (work/mezz is removed after a passed master)",
                      f"{rerun} --force --only {stage} --set render.keep_mezzanine=true")  # fmt: skip
        t_after = (round(at * fps) - int(piece["f0"])) / fps
    if view == "before":
        return frame_png(src, t_src, height)
    if view == "after":
        return frame_png(after, t_after, height)
    from PIL import Image  # noqa: PLC0415

    a = Image.open(io.BytesIO(frame_png(src, t_src, height))).convert("RGB")
    b = Image.open(io.BytesIO(frame_png(after, t_after, height))).convert("RGB")
    gap = max(2, height // 90)
    out = Image.new("RGB", (a.width + gap + b.width, height), (20, 20, 20))
    out.paste(a, (0, 0))
    out.paste(b, (a.width + gap, 0))
    buf = io.BytesIO()
    out.save(buf, "PNG")
    return buf.getvalue()


PEAK_RATE = 8000


def peaks(run: Path, n: int, rerun: str) -> dict:
    """Min / max per bucket over the master's audio (else the draft's), ``n`` buckets, cached in work/peaks.json."""
    for rel in ("out/master.mp4", "work/draft/draft.mp4"):
        src = run / rel
        if src.is_file():
            break
    else:
        raise NotThere("no master or draft to draw a waveform from", rerun)
    st = src.stat()
    cache = run / "work" / "peaks.json"
    stamp = {"source": rel, "size": st.st_size, "mtime_ns": st.st_mtime_ns, "n": n}
    if cache.is_file():
        try:
            doc = json.loads(cache.read_text())
            if doc.get("stamp") == stamp:
                return doc
        except ValueError:
            pass
    cmd = [_ffmpeg(), "-v", "error", "-nostdin", "-i", str(src), "-vn", "-ac", "1", "-ar", str(PEAK_RATE), "-f", "s16le", "-"]
    r = subprocess.run(cmd, capture_output=True, timeout=600, check=False)  # noqa: S603
    if r.returncode != 0:
        raise RushesError("stage_failed", f"ffmpeg could not decode the audio of {rel}", fix="check the file plays")
    x = np.frombuffer(r.stdout, dtype="<i2").astype(np.float32) / 32768.0
    duration = len(x) / PEAK_RATE
    if len(x) == 0:
        pk: list[list[float]] = []
    else:
        edges = np.linspace(0, len(x), min(n, len(x)) + 1).astype(int)
        pk = [[round(float(x[a:b].min()), 4), round(float(x[a:b].max()), 4)] for a, b in zip(edges[:-1], edges[1:]) if b > a]
    doc = {
        "schema": "rushes.peaks/1",
        "source": rel,
        "duration": round(duration, 3),
        "rate": PEAK_RATE,
        "peaks": pk,
        "stamp": stamp,
    }
    tmp = cache.with_name(".peaks.json.tmp")
    tmp.write_text(json.dumps(doc, separators=(",", ":")))
    tmp.replace(cache)
    return doc
