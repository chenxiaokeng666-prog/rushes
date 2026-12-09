"""The mezzanine (ADR 0006 decision 2): per-piece pictures written by the last enabled pixel-changing stage, read by
the render, and the manifest that says which pieces exist.

The writer (``pipeline.mezzanine_writer``: skin alone, or bokeh when both are on) calls ``write_piece`` for every piece
it changes and ``skip_piece`` for every piece it leaves alone (with a reason), then ``write_manifest``, which writes
``work/mezz.json`` (``rushes.mezz/1``). The render uses ``work/mezz`` only when a writer is enabled, is keyed on the
manifest (not on the folder), reads a skipped piece from the source and fails on a listed piece it cannot find.

**Frame rule.** Every per-piece writer produces **output-rate** frames: exactly ``piece.f1 - piece.f0`` frames at the
EDL's ``out_fps``. Range engines work on source frames (``range_cache.piece_range``); when the rush rate differs from
the output rate (a 25 fps camera in a 30 fps edit, ``render.fps``), ``write_piece`` conforms the result once with
``media.cfr_filter`` (the same conform render applies to source reads), so the render never converts rates. The render
checks the count and fails with ``gate_failed`` on a mismatch.

**Range cache.** ``write_piece`` also stores the piece content-addressed in the range cache (``range/mezz-<writer>/``),
keyed by the material the writer passes (it must cover everything that changes the pixels: rush hash, source range,
engine fingerprint, params, output rate). qa removes ``work/mezz`` after a passed master (``render.keep_mezzanine =
false``); a later render that needs a piece links it back from the cache, so the cleanup never forces the writer to
run again. A piece pruned from the cache meanwhile is an error with the fix (re-run the writer).
"""

from __future__ import annotations

import os
import shutil
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING

from .artifacts import read_artifact, write_artifact
from .contract import RushesError
from .media import cfr_filter, count_frames, fps_of, fps_rational, probe, video_stream

if TYPE_CHECKING:
    from .pipeline import Ctx

DIR = "mezz"  # work/mezz/<piece>.mkv
MANIFEST = "mezz.json"  # work/mezz.json


def piece_name(k: int) -> str:
    return f"{k:04d}"


def piece_path(ctx: "Ctx", k: int) -> Path:
    """work/mezz/<piece>.mkv for piece index ``k`` of the EDL: exactly f1 - f0 frames at the output rate."""
    return ctx.w(DIR) / f"{piece_name(k)}.mkv"


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    tmp.unlink(missing_ok=True)
    try:
        os.link(src, tmp)
    except OSError:
        shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _cache(ctx: "Ctx"):  # noqa: ANN202
    from .range_cache import DEFAULT_MAX_GB, RangeCache, default_root  # noqa: PLC0415

    cap = ctx.p("cache.range_max_gb")
    return RangeCache(default_root(), DEFAULT_MAX_GB if cap is None else float(cap))


def conform(src: Path, dst: Path, frames: int, out_fps: float, encoder_kind: str = "ffv1") -> None:
    """``src`` (any rate) -> ``dst``: exactly ``frames`` frames at ``out_fps``, through the render's CFR conform.

    The last frame is cloned (at most 2) when rounding leaves the conformed stream short, as render's runs do."""
    from .hardware import mezzanine_encoder, mezzanine_pix_fmt  # noqa: PLC0415
    from .render.ff import ffmpeg  # noqa: PLC0415

    vs = video_stream(probe(src)) or {}
    enc = mezzanine_encoder(encoder_kind, mezzanine_pix_fmt(vs.get("pix_fmt")))
    tmp = dst.with_name(f".{dst.stem}.part{dst.suffix}")
    vf = f"{cfr_filter(out_fps)},tpad=stop_mode=clone:stop=2,trim=end_frame={frames},setpts=PTS-STARTPTS"
    if enc.pix_fmt:
        vf += f",format={enc.pix_fmt}"
    r = ffmpeg(["ffmpeg", "-v", "error", "-y", "-i", src, "-vf", vf, "-an", *enc.cargs, tmp])
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RushesError("stage_failed", f"mezzanine conform of {src.name} failed: {r.stderr.strip()[-400:]}")
    os.replace(tmp, dst)


def write_piece(ctx: "Ctx", k: int, src: Path, frames: int, out_fps: float, material: dict) -> dict:
    """Make ``src`` (the writer's picture for piece ``k``) the piece's mezzanine and return its manifest entry.

    ``src`` already at ``out_fps`` with ``frames`` frames is linked as it is; anything else (another rate, a source
    frame count) is conformed first. The result is stored in the range cache under ``material`` + the output rate and
    frame count, and handed out as work/mezz/<piece>.mkv."""
    writer = ctx.stage or "mezz"
    dst = piece_path(ctx, k)
    dst.parent.mkdir(parents=True, exist_ok=True)
    rate = fps_rational(out_fps)
    vs = video_stream(probe(src)) or {}
    same_rate = fps_rational(fps_of(vs)) == rate if vs else False
    if same_rate and count_frames(src) == frames:
        _link(src, dst)
    else:
        conform(src, dst, frames, out_fps, str(ctx.p("render.mezzanine", "ffv1") or "ffv1"))
    got = count_frames(dst)
    if got != frames:
        raise RushesError(
            "gate_failed",
            f"mezzanine piece {piece_name(k)} has {got} frames after the conform; the piece needs exactly {frames}",
            fix="report a bug with the writer stage's per-piece output",
        )
    cache = _cache(ctx)
    key = cache.key("", 0, frames, f"mezz/{writer}", {**material, "out_rate": str(rate)}, engine=f"mezz-{writer}")
    scratch = ctx.w("scratch") / f"mezz-{os.getpid()}-{piece_name(k)}.mkv"
    _link(dst, scratch)
    cache.put(key, scratch, meta={"writer": writer, "frames": frames})
    return {"file": dst.name, "frames": frames, "cache_key": key}


def skip_piece(frames: int, reason: str) -> dict:
    """Manifest entry for a piece the writer leaves alone (render reads it from the source)."""
    return {"frames": frames, "skipped": reason}


def write_manifest(ctx: "Ctx", out_fps: float, pieces: dict[str, dict]) -> None:
    """``work/mezz.json``: the writer (the running stage), the output rate and every piece's entry; mezzanine files of
    pieces not written by this run are removed."""
    writer = ctx.stage
    if not writer:
        raise RushesError("internal", "the mezzanine manifest is written by the running writer stage (ctx.stage is not set)")
    d = ctx.w(DIR)
    keep = {e["file"] for e in pieces.values() if e.get("file")}
    if d.is_dir():
        for f in d.glob("*.mkv"):
            if f.name not in keep:
                f.unlink()
    r = fps_rational(out_fps)
    write_artifact(ctx.w(MANIFEST), "mezz", {"writer": writer, "rate": f"{r.numerator}/{r.denominator}", "pieces": pieces})


def load_manifest(ctx: "Ctx") -> dict | None:
    f = ctx.w(MANIFEST)
    return read_artifact(f, "mezz") if f.exists() else None


def resolve(ctx: "Ctx", writer: str, pieces: list, out_fps: float) -> dict[int, Path]:
    """Piece index -> mezzanine file for every piece the manifest lists as written; skipped pieces are absent.

    Fails (``stage_failed``, with the fix) when the manifest is missing, was written by another stage or at another rate,
    lacks a piece, or lists a piece that is neither in work/mezz nor in the range cache."""
    fix = f"re-run the {writer} stage: rushes run <take> --from {writer} --force"
    man = load_manifest(ctx)
    if man is None or man.get("writer") != writer:
        got = "no work/mezz.json" if man is None else f"work/mezz.json was written by {man.get('writer')}"
        raise RushesError("stage_failed", f"{writer} writes the mezzanine but {got}", fix=fix)
    r = fps_rational(out_fps)
    if Fraction(str(man.get("rate", "0/1"))) != r:
        raise RushesError("stage_failed", f"work/mezz.json is at {man.get('rate')} fps, the edit at {r}", fix=fix)
    entries = man.get("pieces") or {}
    out: dict[int, Path] = {}
    for k, p in enumerate(pieces):
        if p.frames <= 0:
            continue
        e = entries.get(piece_name(k))
        if e is None:
            raise RushesError("stage_failed", f"work/mezz.json has no entry for piece {piece_name(k)}", fix=fix)
        if e.get("skipped"):
            continue
        path = ctx.w(DIR) / e["file"]
        if not path.exists() and e.get("cache_key"):
            hit = _cache(ctx).get(e["cache_key"])
            if hit is not None:
                try:
                    _link(hit, path)
                except OSError:
                    pass  # pruned between get and link: reported below
        if not path.exists():
            raise RushesError(
                "stage_failed",
                f"mezzanine piece {piece_name(k)} is listed in work/mezz.json but missing from work/mezz and the range cache",
                fix=fix,
            )
        out[k] = path
    return out
