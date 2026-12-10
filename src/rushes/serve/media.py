"""Pictures and sound for the local API: before / after frames per stage, and waveform peaks. ffmpeg on local files.

Every path comes through ``guard.confine``: the source the EDL names must lie under the serve root."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import tempfile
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


def _need(run: Path, rel: str, what: str, fix: str, why: str | None = None) -> Path:
    """``run/rel`` resolved inside the run folder (a symlink out of it counts as missing), when it is a file.
    ``why`` says why it is missing when that is by design (else the message reads "no <what> yet")."""
    try:
        p = confine(run, rel)
    except Refused:
        raise NotThere(f"no {what}", fix) from None
    if not p.is_file():
        raise NotThere(f"no {what}: {why}" if why else f"no {what} yet", fix)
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


def _master_offset(run: Path, edl: dict) -> float:
    """Seconds the master (or draft) carries in front of the edit: a held lead-in picture or an intro clip."""
    from ..timeline import master_offset_s

    mj = run / "out" / "master.json"
    return master_offset_s(edl, jload(mj) if mj.exists() else None)


def before_after(root: Path, run: Path, stage: str, at: float, view: str, height: int, rerun: str) -> bytes:
    """PNG of the source frame (before) and ``stage``'s picture (after) at output time ``at``; ``view`` side / before /
    after. ``rerun`` is the command that makes the run's files (for fixes)."""
    if stage not in PICTURE_STAGES:
        raise NotThere(f"stage {stage} has no picture of its own", f"use one of: {', '.join(PICTURE_STAGES)}")
    edl_p = _need(run, "work/edl.json", "edit (work/edl.json)", f"{rerun} --to cut")
    edl = jload(edl_p)
    k, piece = piece_at(edl, at)
    src = _source(root, run, str(edl.get("source") or ""))
    t_src = piece["src0"] + (at - piece["out0"])
    fps = float(edl.get("out_fps") or edl.get("fps") or 30)
    if stage == "render":
        after, t_after = _need(run, "out/master.mp4", "master", rerun), at + _master_offset(run, edl)
    elif stage == "draft":
        after, t_after = _need(run, "work/draft/draft.mp4", "draft", f"{rerun} --tier draft"), at + _master_offset(run, edl)
    else:
        after = _need(
            run,
            f"work/mezz/{k:04d}.mkv",
            f"{stage} picture for piece {k}",
            f"{rerun} --force --only {stage} --set render.keep_mezzanine=true",
            why="the stage pictures (work/mezz) are removed once the master passes QA",
        )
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
PEAK_BASE = 20000  # buckets kept in work/peaks.json; every request's n is folded down from these


def peaks(run: Path, n: int, rerun: str) -> dict:
    """Min / max per bucket over the master's audio (else the draft's): computed once at PEAK_BASE buckets, cached in
    work/peaks.json, folded down to ``n`` buckets per request."""
    for rel in ("out/master.mp4", "work/draft/draft.mp4"):
        try:
            src = _need(run, rel, rel, rerun)
            break
        except NotThere:
            continue
    else:
        raise NotThere("no master or draft to draw a waveform from", rerun)
    st = src.stat()
    stamp = {"source": rel, "size": st.st_size, "mtime_ns": st.st_mtime_ns, "base": PEAK_BASE}
    try:
        cache = confine(run, "work/peaks.json")
    except Refused:
        raise NotThere("work/peaks.json leaves the run folder", "remove the link work/peaks.json") from None
    doc = None
    if cache.is_file():
        try:
            doc = json.loads(cache.read_text())
        except ValueError:
            doc = None
        if not isinstance(doc, dict) or doc.get("stamp") != stamp:
            doc = None
    if doc is None:
        doc = _base_peaks(src, rel, stamp)
        _write_new(cache, json.dumps(doc, separators=(",", ":")))
    return {k: v for k, v in doc.items() if k != "stamp"} | {"peaks": fold(doc["peaks"], n)}


def _write_new(dest: Path, text: str) -> None:
    """Write ``dest`` atomically through a fresh temporary file (O_EXCL: never an existing name, never a link), then
    replace. ``os.replace`` swaps the name itself: a link at ``dest`` is replaced, not followed."""
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=".peaks-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, dest)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def fold(base: list[list[float]], n: int) -> list[list[float]]:
    """``base`` min / max pairs folded into ``n`` buckets (or fewer, when there are fewer)."""
    if len(base) <= n:
        return base
    edges = np.linspace(0, len(base), n + 1).astype(int)
    a = np.asarray(base, dtype=np.float32)
    return [[round(float(a[i:j, 0].min()), 4), round(float(a[i:j, 1].max()), 4)] for i, j in zip(edges[:-1], edges[1:]) if j > i]


def _base_peaks(src: Path, rel: str, stamp: dict) -> dict:
    cmd = [_ffmpeg(), "-v", "error", "-nostdin", "-i", str(src), "-vn", "-ac", "1", "-ar", str(PEAK_RATE), "-f", "s16le", "-"]
    r = subprocess.run(cmd, capture_output=True, timeout=600, check=False)  # noqa: S603
    if r.returncode != 0:
        raise RushesError("stage_failed", f"ffmpeg could not decode the audio of {rel}", fix="check the file plays")
    x = np.frombuffer(r.stdout, dtype="<i2").astype(np.float32) / 32768.0
    pk: list[list[float]] = []
    if len(x):
        edges = np.linspace(0, len(x), min(PEAK_BASE, len(x)) + 1).astype(int)
        pk = [[round(float(x[a:b].min()), 4), round(float(x[a:b].max()), 4)] for a, b in zip(edges[:-1], edges[1:]) if b > a]
    return {
        "schema": "rushes.peaks/1",
        "source": rel,
        "duration": round(len(x) / PEAK_RATE, 3),
        "rate": PEAK_RATE,
        "peaks": pk,
        "stamp": stamp,
    }
