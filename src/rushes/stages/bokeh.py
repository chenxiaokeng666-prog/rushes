"""bokeh: clean-plate layered background blur with edge decontamination (DESIGN 10.8, ADR 0009, ADR 0010).

Per kept piece of the presenter rush that has a subject matte, at the **output rate** on the grid render cuts on (as
matte and skin). The base picture is skin's piece when skin retouched it, else the rush itself
(`range_cache.piece_range(p, out_fps, out_fps, offset)` through `media.cfr_filter`), so the retouch is never lost.
The base is decoded as its stored YUV planes (`rushes.picture.yuv`), never through an ffmpeg RGB round trip.

1. **Plate** (`rushes.picture.plate`): up to `PLATE_SAMPLES` frames spread over the piece, at most `WORK_WIDTH` px
   wide, give one clean plate (temporal median where the subject moved, push-pull fill elsewhere). A piece whose
   camera moves (analyze activity) gets no shared plate: each frame's hole is push-pull filled from that frame.
2. **Depth** (``depth.engine``, the ``depth`` port): ``depth/flat`` (default) blurs the whole plate at one strength;
   ``depth/vda-small`` gives relative disparity, turned into per-pixel defocus behind the subject's plane, with objects
   nearer than the subject by ``bokeh.keep_sharp`` of the span left sharp (`rushes.picture.bokeh.defocus`).
3. **Blur** each frame's background (the frame outside the subject's hole, the plate inside it) in linear light with
   disc kernels (`layered_blur`); the largest disc's diameter is ``bokeh.strength`` x 2.5 % of the frame width.
4. **Composite** at full size with edge decontamination (`edge_composite`: the band's alpha refined against the
   frame and checked for consistency, the old background under the edge from a full-resolution push-pull, the
   premultiplied foreground clamped to [0, a] so nothing can go below black or above white), camera grain re-added where the blur removed
   it (``bokeh.grain``; luma noise measured on flat background, seeded per source frame so a re-run is identical),
   optional gentle face sharpen (``bokeh.face_sharpen``, default 0; never a model, ADR 0010).
5. **Splice and encode**: the result goes back to the base's YUV layout and every stored sample of a pixel whose alpha
   is exactly 1 is copied from the base (`rushes.picture.yuv.splice`) before the lossless encode, so the subject is
   bit-exact the base's (outside the face-sharpen ellipse, when that is on).

Writes ``work/bokeh/<piece>.mkv`` (exactly ``piece.frames`` frames at ``out_fps``) and, as the last pixel stage, the
mezzanine through `rushes.mezzanine.write_piece` / `skip_piece` / `write_manifest`; ``work/bokeh.json``
(``rushes.bokeh/1``) holds per piece the measurements the qa gates read (`bokeh_gates`): ``halo`` vs ``halo_source``
(`rushes.picture.halo.halo_score` of the composite and of the source on the same alpha, every `HALO_EVERY` frames),
``plate_flicker`` vs ``source_flicker`` (mean absolute frame difference of the blurred background and of the source
over background pixels of static-camera frame pairs, at working size), ``halo_p90`` vs ``halo_p90_source`` (the 90th
percentile of the same per-pixel deviations: a short strong rim the mean dilutes; the 99th is no use, the deviation is
capped at 1 and a real matte's band already has more than 1 % of capped pixels in the source), ``band_bad_share`` (`rushes.picture.bokeh.band_range`
on **every** frame: soft-band pixels outside the local range of subject and blurred-background luma, or clipped) and
``subject_changed`` (stored samples of alpha-1 pixels that differ from the base, counted on the **delivered file**;
null for a ProRes mezzanine, which is not checked).

Pass-through with a recorded reason, never a failure (review focus 2): pieces without a matte (matte off or a piece
the matte skipped: no face, outside the rush) and pieces outside the rush. A
passed-through piece that skin retouched still reaches the mezzanine: its skin file is delivered as it is.
With a separate camera, only layout's full-frame face bodies consume the camera bokeh files; camera cards keep skin's
unblurred-background files. Off in the base profile: then only an empty record is written.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np

from .. import hardware, mezzanine
from ..artifacts import read_artifact, write_artifact
from ..cache import hashes_memo, rush_hash
from ..engines.depth import DepthReq, read_depth, release_models
from ..engines.matte import PREROLL_S, TAIL_CLONE, read_alpha
from ..events import tick
from ..ffpipe import Pipe
from ..frame_pool import frame_pool_pending, frame_workers, ordered_frame_pool
from ..hardware import mezzanine_encoder, mezzanine_pix_fmt
from ..media import cfr_filter, fps_rational, output_colour, probe, video_stream
from ..picture.bokeh import (
    band_range_luma,
    composite_yuv,
    composite_yuv_backgrounds,
    defocus,
    edge_composite,
    grain_sigma_luma,
    layered_blur,
    sharpen_face,
)
from ..picture.halo import halo_deviations
from ..picture.plate import HOLE_ALPHA, clean_plate, fill_background, grow_for, hole_mask, resize
from ..picture.yuv import (
    Layout,
    join_planes,
    layout,
    planar_fmt,
    plane_bounds,
    rgb_to_yuv,
    splice,
    split_planes,
    yuv_to_rgb,
    yuv_to_rgb_resized,
)
from ..pipeline import MEZZANINE_KEYS, Ctx, StageFailed, stage, writes_mezzanine
from ..range_cache import DEFAULT_MAX_GB, RangeCache, default_root, piece_range
from ..timeline import load_pieces, output_fps, video_tail_clone_frames
from ..util import log
from .broll import broll_input, load_spans
from .matte import _coverage, _frame_flags, _has_face, matte_asset, rush_frames

DIR = "bokeh"
ALGO = "bokeh/4"  # bokeh/3 + TV-range clamp and band-gate metadata; bump when its pixels change (range cache key)
WORK_WIDTH = 960  # plate, depth, blur and the flicker measurements at most this wide (the blur hides the resolution)
PLATE_SAMPLES = 48  # frames spread over a piece that build its clean plate
MAX_COC_SHARE = 0.025  # the largest blur disc's diameter at strength 1, as a share of the frame width
STATIC_SHARE = 0.5  # a piece shares one clean plate when at least this share of its frames is static-camera
GRAIN_SAMPLES = 5  # frames whose noise is measured (median)
HALO_EVERY = 5  # the halo score is measured on every 5th frame (full size)
# qa gates (DESIGN 10.8): the composite's halo score may exceed the source's on the same alpha by at most HALO_MARGIN
# (0..1 scale of picture.halo); the blurred background may not flicker more than the source's background (plus
# FLICKER_EPS, rounding); no alpha-1 sample may differ from the base.
HALO_MARGIN = 0.05
HALO_P90_MARGIN = 0.10  # the 90th percentile of the per-pixel halo deviation, over the source's
BAND_BAD_MAX = 1e-4  # share of soft-band pixel-frames allowed outside the local luma range (or clipped)
FLICKER_EPS = 0.05 / 255


def _inputs(ctx: Ctx) -> list[Path]:
    paths = [ctx.w(n) for n in ("ingest.json", "edl.json", "analysis.json", "layout.json", "matte.json", "skin.json")]
    try:
        ing = json.loads(ctx.w("ingest.json").read_text())
    except (OSError, ValueError):
        return paths
    paths += broll_input(ctx)  # B-roll spans (only when one is placed): pieces hidden under one are skipped
    role = _role(ing)
    return paths + ([Path(ing[role])] if ing.get(role) and Path(ing[role]).is_file() else [])


def _role(ing: dict) -> str:
    return "cam" if ing.get("cam") else "main"


def piece_file(ctx: Ctx, role: str, key: str) -> Path:
    """Blurred piece path. Main keeps the original flat path; camera pieces live below ``work/bokeh/cam``."""
    return ctx.w(DIR) / (f"{key}.mkv" if role == "main" else f"{role}/{key}.mkv")


def bokeh_piece(ctx: Ctx, role: str, key: str, doc: dict | None = None) -> Path | None:
    """A completed bokeh piece for ``role``/EDL piece ``key``, or None when that source passes through."""
    if not ctx.p("bokeh.enabled", False):
        return None
    if doc is None:
        f = ctx.w("bokeh.json")
        doc = read_artifact(f, "bokeh") if f.exists() else None
    rec = ((doc or {}).get("pieces") or {}).get(key)
    path = piece_file(ctx, role, key)
    return path if (doc or {}).get("role") == role and rec and not rec.get("skipped") and path.is_file() else None


def output_ranges(ctx: Ctx) -> list[tuple[int, int]]:
    """Output-frame spans bokeh can visibly own: all main talking-head pieces, or layout's full-frame camera bodies."""
    if not ctx.p("bokeh.enabled", False) or not ctx.p("matte.enabled", False):
        return []
    try:
        ing = read_artifact(ctx.w("ingest.json"), "ingest")
    except (OSError, ValueError):
        return []
    if _role(ing) == "main":
        return [(p.f0, p.f1) for p, _, _ in load_pieces(ctx, "main") if p.f1 > p.f0]
    from .layout import load as load_layout  # noqa: PLC0415

    return [
        (int(body[0]), int(body[1]))
        for a in (load_layout(ctx) or {}).get("appearances") or []
        if (body := a.get("body") or [a.get("f0", 0), a.get("f1", 0)])[1] > body[0]
    ]


def _hidden_by_broll(spans: list[dict], f0: int, f1: int, fps: float) -> str | None:
    """The id of a B-roll span whose opaque part (inside its crossfades) hides output frames ``[f0, f1)`` whole."""
    from ..broll import opaque_frames  # noqa: PLC0415

    for s in spans:
        ab = opaque_frames(s, fps)
        if ab and ab[0] <= f0 and f1 <= ab[1]:
            return str(s["id"])
    return None


def _sha(path: Path) -> str:
    h = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    tmp.unlink(missing_ok=True)
    try:
        os.link(src, tmp)
    except OSError:
        shutil.copy2(src, tmp)
    os.replace(tmp, dst)


# ------------------------------------------------------------------------------------------------- io
def _planes(
    path: Path,
    f0: int,
    f1: int,
    fps: float,
    lay: Layout,
    size: tuple[int, int],
    threads_: int = 1,
    *,
    tail_clone: int = TAIL_CLONE,
):  # noqa: ANN202
    """Stored YUV planes of frames ``[f0, f1)`` of ``path`` conformed to ``fps`` (render's grid, as
    `engines.matte.decode_range`), in ``lay``'s pixel format (no conversion when the file already is)."""
    w, h = size
    ss = max(0.0, f0 / fps - PREROLL_S)
    seek = ["-ss", f"{ss:.6f}"] if ss > 0 else []
    vf = f"setpts=PTS+{ss:.6f}/TB," if ss > 0 else ""
    vf += (
        f"{cfr_filter(fps)},tpad=stop_mode=clone:stop={max(0, int(tail_clone))},"
        f"trim=start_pts={f0}:end_pts={f1},setpts=PTS-STARTPTS"
    )
    from ..compute import split  # noqa: PLC0415

    dec, filt, enc = split((1, 1, 1), total=threads_)
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-threads", str(dec), *seek, "-i", str(path), "-map", "0:v:0", "-an"]
    cmd += ["-filter_threads", str(filt), "-vf", vf, "-fps_mode", "passthrough", "-frames:v", str(f1 - f0)]
    cmd += ["-threads", str(enc), "-f", "rawvideo", "-pix_fmt", lay.pix_fmt, "-"]
    n = lay.frame_bytes(w, h)
    proc = Pipe(cmd, stdout=True)  # stderr to a file: it can never fill a pipe and stall the stream
    assert proc.stdout is not None
    ended = False
    try:
        while True:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            yield split_planes(buf, lay, w, h)
        code, err = proc.finish()  # the stream ended by itself: wait for ffmpeg's own exit code
        ended = True
        if code != 0:
            log(f"bokeh: decode of {path.name} exited {code}: {err[-300:]}")
    finally:
        if not ended:
            proc.stop()  # the consumer stopped early (the piece needed fewer frames) or an error: kill quietly


def _encoder(
    dst: Path, size: tuple[int, int], fps: float, colour, lay: Layout, out_pix: str, kind: str, threads_: int = 1
) -> Pipe:  # noqa: ANN001
    """FFV1 (or ``kind``) from raw planar YUV on stdin; stderr to a file (never a pipe), reported on failure."""
    w, h = size
    r = fps_rational(fps)
    enc = mezzanine_encoder(kind, out_pix)
    from ..compute import split  # noqa: PLC0415

    filt, encode = split((1, 1), total=threads_)
    tags = ["-colorspace", colour.space, "-color_primaries", colour.primaries, "-color_trc", colour.trc]
    tags += ["-color_range", colour.src_range]
    # the raw input carries the same tags as the output, so ffmpeg inserts no range or matrix conversion
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", lay.pix_fmt, "-s", f"{w}x{h}", *tags]
    cmd += ["-framerate", f"{r.numerator}/{r.denominator}", "-i", "-", "-filter_threads", str(filt), *enc.cargs]
    cmd += ["-threads", str(encode)]
    if (enc.pix_fmt or out_pix) != lay.pix_fmt:
        cmd += ["-pix_fmt", enc.pix_fmt or out_pix]
    cmd += [*tags, "-an", str(dst)]
    return Pipe(cmd, stdin=True)


# ------------------------------------------------------------------------------------------------- one piece
def _face_mask(box: list | None, size: tuple[int, int]) -> np.ndarray | None:
    """A feathered ellipse on a normalised face box [x, y, w, h] (the analyze track), or None without a box."""
    if not box:
        return None
    from scipy import ndimage as ndi  # noqa: PLC0415

    W, H = size
    x, y, bw, bh = box[0] * W, box[1] * H, box[2] * W, box[3] * H
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    e = ((xx - (x + bw / 2)) / (0.55 * bw)) ** 2 + ((yy - (y + 0.45 * bh)) / (0.65 * bh)) ** 2 <= 1.0
    return np.clip(ndi.gaussian_filter(e.astype(np.float32), max(1.0, 0.08 * bw)), 0.0, 1.0)


def _nearest_box(track: dict | None, t: float) -> list | None:
    faces = (track or {}).get("faces") or []
    if not faces:
        return None
    return min(faces, key=lambda s: abs(float(s["t"]) - t)).get("box")


class _Flicker:
    """Mean absolute frame difference over background pixels of static-camera frame pairs (0..1 units)."""

    def __init__(self) -> None:
        self.total = 0.0
        self.n = 0
        self.prev: np.ndarray | None = None

    def add(self, img: np.ndarray, bg: np.ndarray, static: bool) -> None:
        if self.prev is not None and static and bg.any():
            self.total += float(np.abs(img - self.prev)[bg].mean())
            self.n += 1
        self.prev = img

    def value(self) -> float | None:
        return round(self.total / self.n, 7) if self.n else None


PASS1_SHARE = 0.25  # in-piece progress: the analysis pass's share of a piece's work (pass 2 blurs and encodes)
POOL_MAX_BYTES = 1 << 30  # completed frames can be large; never retain more than 1 GiB or 1/4 of current headroom


def _grain_luma(y: np.ndarray, delta: np.ndarray, rng: str, lay: Layout, *, return_clipped: bool = False):  # noqa: ANN202
    """Add a stored-code luma delta, clamped to the declared full/limited range."""
    lo, hi = plane_bounds(lay, rng, 0)
    raw = y.astype(np.float32) + np.asarray(delta, np.float32)
    clipped = (raw < lo) | (raw > hi)
    out = np.clip(np.rint(raw), lo, hi).astype(lay.dtype)
    return (out, clipped) if return_clipped else out


def _qa_luma_planes(
    out_y: np.ndarray,
    source_y: np.ndarray,
    background_y: np.ndarray,
    alpha: np.ndarray,
    clipped: np.ndarray | None,
    work: tuple[int, int],
    rng: str,
    lay: Layout,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """All planar range-QA inputs on the same at-most-960 px, matrix-coded stored-luma proxy."""
    from ..picture.yuv import _resize  # noqa: PLC0415

    scale = float(1 << (lay.bits - 8))
    off, span = (0.0, float((1 << lay.bits) - 1)) if rng == "pc" else (16.0 * scale, 219.0 * scale)

    def luma_proxy(y: np.ndarray) -> np.ndarray:
        return np.clip((_resize(y, work, area=True) - off) / span, 0.0, 1.0)

    qa_alpha = resize(alpha, work)
    qa_clipped = np.zeros(qa_alpha.shape, bool)
    if clipped is not None:
        qa_clipped = _resize(np.asarray(clipped, np.float32), work, area=True) > 0.0
    return luma_proxy(out_y), luma_proxy(source_y), luma_proxy(background_y), qa_alpha, qa_clipped


def _pool_limits(size: tuple[int, int], work: tuple[int, int], lay: Layout, workers: int | None = None) -> tuple[int, int]:
    """Worker and pending-frame caps whose conservative retained/working arrays fit the bokeh byte budget."""
    W, H = size
    workers = frame_workers() if workers is None else max(1, workers)
    pixels, proxy = W * H, work[0] * work[1]
    item_bytes = 2 * lay.frame_bytes(W, H) + 13 * pixels + 24 * proxy
    safe = hardware.mem_headroom_bytes() // 4
    budget = max(item_bytes, min(POOL_MAX_BYTES, safe))
    return workers, frame_pool_pending(item_bytes, budget, workers=workers)


def _bokeh_piece(
    base: Path, b0: int, frames: int, fps: float, alpha: Path, depth: Path | None, dst: Path, p: dict, fmt: dict, ctx_info: dict
) -> dict:
    """Blur one piece's background into ``dst``; returns its record (the measurements)."""
    from ..compute import split  # noqa: PLC0415

    budget = frame_workers(ctx_info.get("threads"), reserve=0)
    if depth is not None:  # the depth decoder runs beside the alpha decoder: it takes its own slice of the lease
        pool_threads, base_threads, alpha_threads, encode_threads, depth_threads = split((3, 1, 1, 1, 1), total=budget)
    else:
        pool_threads, base_threads, alpha_threads, encode_threads = split((3, 1, 1, 1), total=budget)
        depth_threads = 1
    size, colour, lay, out_pix, kind = fmt["size"], fmt["colour"], fmt["lay"], fmt["out_pix"], fmt["kind"]
    W, H = size
    work = (min(W, WORK_WIDTH), max(2, round(min(W, WORK_WIDTH) * H / W)))
    grow = grow_for(work[0])
    static, track, s0, t0 = ctx_info["static"], ctx_info["track"], ctx_info["s0"], ctx_info["t0"]
    tail_clone = int(ctx_info.get("tail_clone", TAIL_CLONE))
    picks = set(np.linspace(0, frames - 1, min(frames, PLATE_SAMPLES)).round().astype(int).tolist())
    gpicks = set(np.linspace(0, frames - 1, min(frames, GRAIN_SAMPLES)).round().astype(int).tolist())
    rgb_of = lambda pl: yuv_to_rgb(*pl, colour.matrix, colour.src_range, lay)  # noqa: E731
    small_of = lambda pl: yuv_to_rgb_resized(*pl, colour.matrix, colour.src_range, lay, work)  # noqa: E731

    def y_of(y: np.ndarray) -> np.ndarray:
        scale = float(1 << (lay.bits - 8))
        off, span = (0.0, float((1 << lay.bits) - 1)) if colour.src_range == "pc" else (16.0 * scale, 219.0 * scale)
        return np.clip((y.astype(np.float32) - off) / span, 0.0, 1.0)

    # pass 1: plate samples, grain, the source's background flicker
    samples, sample_a, sigmas = [], [], []
    src_flicker = _Flicker()
    prev_y = None
    base_frames = _planes(base, b0, b0 + frames, fps, lay, size, base_threads, tail_clone=tail_clone)
    for i, (pl, a) in enumerate(zip(base_frames, read_alpha(alpha, threads_=alpha_threads))):
        small, a_s = small_of(pl), resize(a, work)
        if i in picks:
            samples.append(small)
            sample_a.append(a_s)
        if i in gpicks and p["grain"]:
            pair = prev_y is not None and i < len(static) and static[i] and static[i - 1]
            now_y = y_of(pl[0]) * 255.0
            sigmas.append(grain_sigma_luma(now_y, a, prev_y if pair else None))
        prev_y = y_of(pl[0]) * 255.0 if p["grain"] and (i + 1) in gpicks else None
        src_flicker.add(small, ~hole_mask(a_s, grow), bool(static[i]) if i < len(static) else True)
        tick(PASS1_SHARE * (i + 1))  # progress inside the piece: the analysis pass is the first quarter
    still = sum(1 for s in static[:frames] if s) >= STATIC_SHARE * frames
    plate = clean_plate(samples, sample_a, grow) if still and samples else None
    del samples, sample_a
    sigma = float(np.median(sigmas)) if sigmas else 0.0
    max_coc = p["strength"] * MAX_COC_SHARE * work[0] / 2.0  # radius at working size

    # pass 2: blur, composite, splice, encode
    tmp = dst.with_name(f".{dst.stem}.part{dst.suffix}")
    proc = _encoder(tmp, size, fps, colour, lay, out_pix, kind, encode_threads)
    assert proc.stdin is not None
    plate_flicker = _Flicker()
    halos: list[np.ndarray] = []
    halos_src: list[np.ndarray] = []
    band_bad = band_px = band_clipped = 0
    focus = None
    n = 0
    maps = read_depth(depth, threads_=depth_threads) if depth is not None else None
    static_blurred = layered_blur(plate, None, max_coc) if plate is not None and maps is None else None
    static_backgrounds = (
        composite_yuv_backgrounds(static_blurred, plate, size, colour.matrix, colour.src_range, lay)
        if static_blurred is not None
        else None
    )
    try:
        fast_static = static_blurred is not None and p["face_sharpen"] <= 0
        if fast_static:
            try:
                import cv2  # type: ignore[import-not-found]  # noqa: PLC0415

                cv2.setNumThreads(1)  # frame workers own parallelism; nested OpenCV pools oversubscribe this box
            except ImportError:
                pass
            scale = float(1 << (lay.bits - 8))
            span = float((1 << lay.bits) - 1) if colour.src_range == "pc" else 219.0 * scale
            workers, pending = _pool_limits(size, work, lay, pool_threads)
            assert static_backgrounds is not None
            background_y = static_backgrounds[0][0]

            def prepare(item):  # noqa: ANN001, ANN202
                i, (pl, a) = item
                planes, clipped = composite_yuv(
                    pl,
                    a,
                    static_blurred,
                    plate,
                    size,
                    colour.matrix,
                    colour.src_range,
                    lay,
                    keep=a >= 1.0,
                    backgrounds=static_backgrounds,
                    return_clipped=True,
                )
                if sigma > 0.0:
                    rng = np.random.default_rng([s0 + i, 7])
                    g = rng.normal(0.0, sigma, (H, W)).astype(np.float32) * (1.0 - a)
                    original_y = planes[0]
                    Y, grain_clipped = _grain_luma(original_y, g * span / 255.0, colour.src_range, lay, return_clipped=True)
                    kept = a >= 1.0
                    Y[kept] = original_y[kept]
                    grain_clipped[kept] = False
                    planes = (Y, planes[1], planes[2])
                    clipped |= grain_clipped
                qa_out, qa_src, qa_blur, a_s, qa_clipped = _qa_luma_planes(
                    planes[0], pl[0], background_y, a, clipped, work, colour.src_range, lay
                )
                bad = band_range_luma(qa_out, a_s, qa_blur, qa_src, quantum=1.0 / span, clipped=qa_clipped)
                halo = None
                if i % HALO_EVERY == 0:
                    halo = halo_deviations(a_s, qa_out), halo_deviations(a_s, qa_src)
                return i, planes, a_s, bad, halo

            base_frames = _planes(base, b0, b0 + frames, fps, lay, size, base_threads, tail_clone=tail_clone)
            source = enumerate(zip(base_frames, read_alpha(alpha, threads_=alpha_threads)))
            for i, planes, a_s, counts, halo in ordered_frame_pool(
                source,
                prepare,
                workers=workers,
                max_pending=pending,
                thread_name_prefix="rushes-bokeh",
            ):
                bad, nb, clipped = counts
                band_bad, band_px, band_clipped = band_bad + bad, band_px + nb, band_clipped + clipped
                plate_flicker.add(static_blurred, a_s < HOLE_ALPHA, bool(static[i]) if i < len(static) else True)
                if halo is not None and halo[0] is not None and halo[1] is not None:
                    halos.append(halo[0])
                    halos_src.append(halo[1])
                tick(
                    PASS1_SHARE * frames + (1 - PASS1_SHARE) * (i + 1),
                    image=lambda q=planes: rgb_of(q),
                    at=i + 1,
                )
                proc.stdin.write(join_planes(*planes))
                n += 1

        base_frames = _planes(base, b0, b0 + frames, fps, lay, size, base_threads, tail_clone=tail_clone)
        source = [] if fast_static else enumerate(zip(base_frames, read_alpha(alpha, threads_=alpha_threads)))
        for i, (pl, a) in source:
            a_s = resize(a, work)
            small = None if static_blurred is not None else small_of(pl)
            t = near = None
            if maps is not None:
                d = next(maps, None)
                if d is None:
                    raise StageFailed(f"bokeh: the depth map of {dst.stem} ends at frame {i}; the piece has {frames}")
                t, near, focus = defocus(resize(d, work), a_s, p["keep_sharp"], focus)
            subject = a_s if near is None else np.maximum(a_s, near)
            bg = plate if static_blurred is not None else fill_background(small, subject, plate, grow)
            blurred = static_blurred if static_blurred is not None else layered_blur(bg, t, max_coc)
            plate_flicker.add(blurred, ~hole_mask(a_s, grow), bool(static[i]) if i < len(static) else True)
            if near is not None and (near > 0).any():
                assert small is not None
                sw = near[..., None]
                blurred = sw * small + (1.0 - sw) * blurred
            else:
                sw = None
            keep = a >= 1.0
            from ..picture.yuv import _resize  # noqa: PLC0415

            scale = float(1 << (lay.bits - 8))
            span = float((1 << lay.bits) - 1) if colour.src_range == "pc" else 219.0 * scale
            if p["face_sharpen"] > 0:
                # Face sharpen is opt-in and needs full-resolution RGB.  Keep the bokeh/2 path for it; the default
                # path below never materialises a full float RGB frame.
                rgb = rgb_of(pl)
                out_bg = resize(blurred, size)
                out, a_used = edge_composite(rgb, a, out_bg, resize(bg, size), pool_threads)
                m = _face_mask(_nearest_box(track, t0 + i / fps), size)
                if m is not None:
                    out = sharpen_face(out, m, p["face_sharpen"])
                    keep &= m <= 0
                clipped_full = ((out < 0.0) | (out > 1.0)).any(-1)
                out = np.clip(out, 0.0, 1.0)
                planes = rgb_to_yuv(out, colour.matrix, colour.src_range, lay)
                rec709 = np.array([0.2126, 0.7152, 0.0722], np.float32)
                qa_out = _resize(out @ rec709, work, area=True)
                qa_blur = _resize(out_bg @ rec709, work, area=True)
                qa_src = _resize(rgb @ rec709, work, area=True)
                qa_a = resize(a, work)
                spliced = False
                preview = out
            else:
                a_used = a
                planes, background_planes, clipped_full = composite_yuv(
                    pl,
                    a,
                    blurred,
                    bg,
                    size,
                    colour.matrix,
                    colour.src_range,
                    lay,
                    keep=keep,
                    backgrounds=static_backgrounds,
                    return_background=True,
                    return_clipped=True,
                )
                spliced = True
                preview = None
            if sigma > 0.0:
                rng = np.random.default_rng([s0 + i, 7])
                g = rng.normal(0.0, sigma, (H, W)).astype(np.float32) * (1.0 - a_used)
                if sw is not None:
                    g *= 1.0 - _resize(sw[..., 0], size)
                original_y = planes[0]
                Y, grain_clipped = _grain_luma(original_y, g * span / 255.0, colour.src_range, lay, return_clipped=True)
                if spliced:
                    Y[keep] = original_y[keep]
                    grain_clipped[keep] = False
                planes = (Y, planes[1], planes[2])
                clipped_full |= grain_clipped
            if not spliced:
                planes = splice(planes, pl, keep, lay)
                qa_clipped = _resize(clipped_full.astype(np.float32), work, area=True) > 0.0
                quantum = 0.0
            else:
                qa_out, qa_src, qa_blur, qa_a, qa_clipped = _qa_luma_planes(
                    planes[0], pl[0], background_planes[0], a, clipped_full, work, colour.src_range, lay
                )
                quantum = 1.0 / span
            bad, nb, clipped = band_range_luma(qa_out, qa_a, qa_blur, qa_src, quantum=quantum, clipped=qa_clipped)
            band_bad += bad
            band_px += nb
            band_clipped += clipped
            if i % HALO_EVERY == 0:
                ho, hs = halo_deviations(a, y_of(planes[0])), halo_deviations(a, y_of(pl[0]))
                if ho is not None and hs is not None:
                    halos.append(ho)
                    halos_src.append(hs)
            tick(
                PASS1_SHARE * frames + (1 - PASS1_SHARE) * (i + 1),
                image=preview if preview is not None else lambda q=planes: rgb_of(q),
                at=i + 1,
            )
            try:
                proc.stdin.write(join_planes(*planes))
            except BrokenPipeError:
                break
            n += 1
    except BaseException:
        proc.abort()
        tmp.unlink(missing_ok=True)
        raise
    code, err = proc.finish()
    if code != 0:
        tmp.unlink(missing_ok=True)
        raise StageFailed(f"bokeh: encoding {dst.name} failed: {err[-400:]}")
    if n != frames:
        tmp.unlink(missing_ok=True)
        raise StageFailed(f"bokeh: piece {dst.stem} decoded {n} frames; the piece has {frames}", kind="gate_failed")
    os.replace(tmp, dst)
    changed = _subject_changed(dst, base, b0, frames, fps, alpha, fmt, p, track, t0, budget, tail_clone)
    return {
        "plate": "median" if plate is not None else "fill",
        "grain_sigma": round(sigma, 4),
        "halo": round(float(np.mean([h.mean() for h in halos])), 5) if halos else None,
        "halo_source": round(float(np.mean([h.mean() for h in halos_src])), 5) if halos_src else None,
        "halo_p90": round(float(np.percentile(np.concatenate(halos), 90)), 5) if halos else None,
        "halo_p90_source": round(float(np.percentile(np.concatenate(halos_src), 90)), 5) if halos_src else None,
        "band_px": band_px,
        "band_bad_share": round(band_bad / band_px, 7) if band_px else 0.0,
        "band_clipped": band_clipped,
        "plate_flicker": plate_flicker.value(),
        "source_flicker": src_flicker.value(),
        "subject_changed": changed,
    }


def _subject_changed(
    dst: Path,
    base: Path,
    b0: int,
    frames: int,
    fps: float,
    alpha: Path,
    fmt: dict,
    p: dict,
    track,
    t0: float,
    threads_: int = 1,
    tail_clone: int = TAIL_CLONE,
) -> int | None:  # noqa: ANN001
    """Stored samples of alpha-1 pixels (outside the face-sharpen ellipse) that differ between the **written** file and
    the base: luma per pixel, chroma per block holding one. 0 means the subject is bit-exact; ``None`` for a ProRes
    mezzanine, which is near-lossless by design (the splice cannot survive it): not checked, and the gate is skipped."""
    lay, size = fmt["lay"], fmt["size"]
    if fmt["kind"] != "ffv1":
        return None
    from ..compute import split  # noqa: PLC0415

    out_threads, src_threads, alpha_threads = split((1, 1, 1), total=threads_)
    out = _planes(dst, 0, frames, fps, lay, size, out_threads)
    src = _planes(base, b0, b0 + frames, fps, lay, size, src_threads, tail_clone=tail_clone)
    changed = 0
    for i, (po, pb, a) in enumerate(zip(out, src, read_alpha(alpha, raw=True, threads_=alpha_threads))):
        keep = a == 65535
        if p["face_sharpen"] > 0:
            m = _face_mask(_nearest_box(track, t0 + i / fps), size)
            if m is not None:
                keep &= m <= 0
        if not keep.any():
            continue
        changed += int(np.count_nonzero(po[0][keep] != pb[0][keep]))
        by, bx = 1 << lay.sy, 1 << lay.sx
        H, W = keep.shape
        ph, pw = -(-H // by) * by, -(-W // bx) * bx
        block = np.pad(keep, ((0, ph - H), (0, pw - W)), mode="edge") if (ph, pw) != (H, W) else keep
        block = block.reshape(ph // by, by, pw // bx, bx).any((1, 3))
        changed += int(np.count_nonzero(po[1][block] != pb[1][block]))
        changed += int(np.count_nonzero(po[2][block] != pb[2][block]))
    return changed


# ------------------------------------------------------------------------------------------------- gates
def notices(doc: dict) -> list[str]:
    """What qa reports from ``bokeh.json`` as notices (never a failure): the stage is on but blurred no piece, so
    the master has none of the effect asked for (`bokeh_gates` has nothing to check then)."""
    if doc.get("reason") == "bokeh.enabled = false":
        return []
    pieces = doc.get("pieces") or {}
    if any(not p.get("skipped") for p in pieces.values()):
        return []
    why = doc.get("reason") or "; ".join(dict.fromkeys(str(p["skipped"]) for p in pieces.values())) or "no kept piece"
    return [f"bokeh: enabled but no piece was blurred ({why})"]


def bokeh_gates(doc: dict) -> tuple[dict[str, bool], dict]:
    """qa gates on ``bokeh.json`` for every blurred piece: ``bokeh_halo`` (halo score at most `HALO_MARGIN` over the
    source's on the same alpha; passes where nothing was measurable), ``bokeh_halo_p90`` (its 90th percentile at most
    `HALO_P90_MARGIN` over the source's), ``bokeh_band_range`` (at most `BAND_BAD_MAX` of the soft band's pixel-frames
    outside the local luma range or clipped), ``bokeh_plate_flicker`` (the blurred background flickers no more than
    the source's, plus `FLICKER_EPS`) and ``bokeh_subject`` (no alpha-1 sample changed in the delivered file; left
    out, with the pieces listed under ``subject_unchecked``, when no piece was checked: a ProRes mezzanine). No gates
    when no piece was blurred."""
    done = {k: p for k, p in (doc.get("pieces") or {}).items() if not p.get("skipped")}
    if not done:
        return {}, {}

    def halo_ok(p: dict) -> bool:
        return p.get("halo") is None or p.get("halo_source") is None or p["halo"] <= p["halo_source"] + HALO_MARGIN

    def flicker_ok(p: dict) -> bool:
        a, b = p.get("plate_flicker"), p.get("source_flicker")
        return a is None or b is None or a <= b + FLICKER_EPS

    def subject_ok(p: dict) -> bool:
        return p.get("subject_changed") is None or int(p["subject_changed"]) == 0

    def p90_ok(p: dict) -> bool:
        a, b = p.get("halo_p90"), p.get("halo_p90_source")
        return a is None or b is None or a <= b + HALO_P90_MARGIN

    def band_ok(p: dict) -> bool:
        return float(p.get("band_bad_share") or 0.0) <= BAND_BAD_MAX

    checks = {
        "bokeh_halo": halo_ok,
        "bokeh_plate_flicker": flicker_ok,
        "bokeh_subject": subject_ok,
        "bokeh_band_range": band_ok,
        "bokeh_halo_p90": p90_ok,
    }
    unchecked = sorted(k for k, p in done.items() if p.get("subject_changed") is None)
    gates = {g: all(ok(p) for p in done.values()) for g, ok in checks.items()}
    if len(unchecked) == len(done):
        del gates["bokeh_subject"]
    failing = sorted(k for k, p in done.items() if not all(ok(p) for ok in checks.values()))
    excess = [
        p["halo"] - p["halo_source"] for p in done.values() if p.get("halo") is not None and p.get("halo_source") is not None
    ]
    info = {
        "bokeh": {
            "pieces": len(done),
            "worst_halo_excess": round(max(excess), 5) if excess else None,
            "worst_plate_flicker": max((p.get("plate_flicker") or 0.0) for p in done.values()),
            "worst_band_bad_share": max(float(p.get("band_bad_share") or 0.0) for p in done.values()),
            "limits": {
                "halo_margin": HALO_MARGIN,
                "halo_p90_margin": HALO_P90_MARGIN,
                "band_bad_max": BAND_BAD_MAX,
                "flicker_eps": FLICKER_EPS,
            },
            "failing": failing,
            "subject_unchecked": unchecked,
        }
    }
    return gates, info


# ------------------------------------------------------------------------------------------------- the stage
def _skin_piece(ctx: Ctx, skin_doc: dict | None, role: str, key: str) -> Path | None:
    """Skin's completed piece for the same presenter rush, when there is one."""
    from .skin import skinned_piece  # noqa: PLC0415

    return skinned_piece(ctx, role, key, skin_doc)


def _matte_reason(matte_doc: dict | None, role: str = "main") -> str | None:
    if matte_doc is None:
        return "needs matte (work/matte.json is missing; turn matte.enabled on)"
    if matte_doc.get("reason"):
        return f"needs matte ({matte_doc['reason']})"
    if matte_doc.get("role") != role:
        return f"needs matte for the {role} presenter rush (the available matte is for {matte_doc.get('role')})"
    return None


@stage(
    "bokeh",
    reads=[
        *("bokeh", "depth", *MEZZANINE_KEYS, "render.mezzanine", "cache.range_max_gb"),
        *("plugins.allow", "hardware.accel", "hardware.remote", "hardware.remote_families"),
    ],
    inputs=_inputs,
    outputs=["work/bokeh.json"],
    tool="ffmpeg",
    engine="depth",
    needs=[
        *("work/ingest.json", "work/edl.json", "work/analysis.json", "work/layout.json", "work/matte.json", "work/matte/**"),
        *("work/skin.json", "work/skin/**", "work/broll.json"),
    ],
    writes=["work/bokeh/**", "work/layout/**", "work/mezz/**", "work/mezz.json"],
    cpu_cost=4,
)
def bokeh(ctx: Ctx) -> None:
    """Clean-plate layered background blur per kept piece with a subject matte, composited with edge decontamination."""
    out_dir = ctx.w(DIR)
    if not ctx.p("bokeh.enabled", False):
        shutil.rmtree(out_dir, ignore_errors=True)
        write_artifact(ctx.w("bokeh.json"), "bokeh", {"rush": None, "reason": "bokeh.enabled = false", "pieces": {}})
        log("bokeh: disabled (bokeh.enabled = false)")
        return
    ing = read_artifact(ctx.w("ingest.json"), "ingest")
    edl = read_artifact(ctx.w("edl.json"), "edl")
    role = _role(ing)
    placed = load_pieces(ctx, role)
    rush_path, offset = (placed[0][1], placed[0][2]) if placed else (Path(ing[role]), 0.0)
    vs = video_stream(probe(rush_path))
    if vs is None:
        raise StageFailed(f"bokeh: {rush_path.name} has no video stream", fix="check the camera file; re-run ingest")
    out_fps = output_fps(edl, ing)
    tail_clone = video_tail_clone_frames(ing, role, out_fps)
    n_rush = rush_frames(rush_path, out_fps)
    analysis = read_artifact(ctx.w("analysis.json"), "analysis") if ctx.w("analysis.json").exists() else None
    track = ((analysis or {}).get("rushes") or {}).get(role)
    matte_doc = read_artifact(ctx.w("matte.json"), "matte") if ctx.w("matte.json").exists() else None
    skin_doc = read_artifact(ctx.w("skin.json"), "skin") if ctx.w("skin.json").exists() else None
    from ..engines.face import display_size  # noqa: PLC0415

    out_pix = mezzanine_pix_fmt(vs.get("pix_fmt"))
    fmt = {
        "size": display_size(rush_path),
        "colour": output_colour(vs),
        "lay": layout(planar_fmt(out_pix)),
        "out_pix": out_pix,
        "kind": str(ctx.p("render.mezzanine", "ffv1") or "ffv1"),
    }
    params = {
        "strength": float(ctx.p("bokeh.strength", 0.8)),
        "keep_sharp": float(ctx.p("bokeh.keep_sharp", 0.1)),
        "grain": bool(ctx.p("bokeh.grain", True)),
        "face_sharpen": float(ctx.p("bokeh.face_sharpen", 0.0)),
    }
    writer = writes_mezzanine(ctx, "bokeh")
    global_reason = _matte_reason(matte_doc, role)
    if global_reason:
        log(f"bokeh: {global_reason}; every piece passes through")
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = ctx.p("cache.range_max_gb")
    cache = RangeCache(default_root(), DEFAULT_MAX_GB if cap is None else float(cap))
    recs: dict[str, dict] = {}
    mezz: dict[str, dict] = {}
    bound = None
    rhash = None
    total = sum(q.frames for q, _, _ in placed)
    before = 0
    visible_ranges = output_ranges(ctx)
    try:
        bspans = load_spans(ctx)
        for k, (p, _, _) in enumerate(placed):
            key = mezzanine.piece_name(k)
            raw0 = round((p.src0 + offset) * out_fps)
            s0, s1 = piece_range(p, out_fps, out_fps, offset=offset)
            dst = piece_file(ctx, role, key)
            dst.parent.mkdir(parents=True, exist_ok=True)
            skin_file = _skin_piece(ctx, skin_doc, role, key)
            reason = global_reason
            if reason is None:
                reason = _coverage(p, raw0, n_rush, role, out_fps, tail_clone) if p.frames > 0 else "empty piece"
            if reason is None and _has_face(track, p.src0, p.src1) is False:
                reason = f"no face in the face track for {p.src0:.2f}-{p.src1:.2f} s"
            shown = [[max(p.f0, a), min(p.f1, z)] for a, z in visible_ranges if max(p.f0, a) < min(p.f1, z)]
            if reason is None and role == "cam" and not shown:
                reason = "camera is not full frame in this piece (overlay backgrounds stay unchanged)"
            if reason is None and role == "main" and p.frames > 0:
                hid = _hidden_by_broll(bspans, p.f0, p.f1, out_fps)
                if hid:
                    reason = f"under a B-roll span ({hid}): the A-roll is not on screen"
            alpha = None
            if reason is None:
                alpha, alpha_f0, matte_why = matte_asset(ctx, matte_doc, role, k, p.f0, p.f1, p.f0, p.frames)
                if matte_why:
                    records = (matte_doc or {}).get("pieces") or {}
                    live = [
                        rec
                        for rec_key, rec in records.items()
                        if int(rec.get("piece", int(str(rec_key).split("-", 1)[0]))) == k and not rec.get("skipped")
                    ]
                    if live:
                        raise StageFailed(
                            f"bokeh: the matte of piece {key} is missing or stale ({matte_why})",
                            fix="re-run the matte stage: rushes run <take> --from matte --force",
                        )
                    reason = f"no matte for this piece: {matte_why}"
                elif alpha is None or alpha_f0 != 0:
                    raise StageFailed(
                        f"bokeh: the matte of piece {key} is missing, stale, or does not begin at the piece boundary",
                        fix="re-run the matte stage: rushes run <take> --from matte --force",
                    )
            if reason:
                dst.unlink(missing_ok=True)
                recs[key] = {"frames": p.frames, "src": [s0, s1], "skipped": reason}
                if writer and role == "main" and skin_file is not None:
                    material = {"passthrough": "skin", "skin": _sha(skin_file)}
                    mezz[key] = mezzanine.write_piece(ctx, k, skin_file, p.frames, out_fps, material) | {"passthrough": "skin"}
                elif writer:
                    mezz[key] = mezzanine.skip_piece(p.frames, reason)
                log(f"bokeh: piece {key} passed through ({reason}){' with the skin retouch' if skin_file else ''}")
                before += p.frames
                ctx.events.progress(piece=k, pieces=len(placed), frames=before, fraction=before / max(1, total))
                continue
            if bound is None:
                bound = ctx.engines.select("depth")
                rhash = rush_hash(rush_path, hashes_memo(ctx.outdir))
            assert alpha is not None
            dres = bound.run(DepthReq(rush=rush_path, f0=s0, f1=s1, fps=out_fps, tail_clone=tail_clone), ctx)
            if int(dres.frames) != p.frames:
                raise StageFailed(f"bokeh: depth of piece {key} has {dres.frames} frames; the piece has {p.frames}")
            depth = Path(dres.depth) if dres.depth is not None else None
            base, b0 = (skin_file, 0) if skin_file is not None else (rush_path, s0)
            material = {
                "algo": ALGO,
                **params,
                "fps": str(fps_rational(out_fps)),
                "base": _sha(skin_file) if skin_file is not None else [rhash, s0, s1],
                "alpha": _sha(alpha),
                "depth": [bound.manifest.id, _sha(depth) if depth is not None else None],
                **{k_: str(v) for k_, v in fmt.items()},
            }
            ckey = cache.key(rhash or "", s0, s1, ALGO, material, engine="bokeh")
            hit = cache.get(ckey)
            meta = (cache.record(ckey) or {}).get("meta") if hit else None
            rec = {"frames": p.frames, "src": [s0, s1], "base": "skin" if skin_file else "source"}
            if role == "cam":
                rec["output"] = shown
            rec |= {"depth": bound.manifest.id, "backend": bound.backend}
            if hit is not None and meta:
                _link(hit, dst)
                rec |= meta
                log(f"bokeh: piece {key} from the range cache")
            else:
                info = {
                    "static": _frame_flags(track, s0, p.frames, out_fps, offset)[0],
                    "track": track,
                    "s0": s0,
                    "threads": ctx.compute_threads(),
                    "tail_clone": tail_clone,
                }
                info["t0"] = p.src0
                with ctx.events.piece(piece=k, pieces=len(placed), before=before, frames=p.frames, total=total,
                                      t_out0=p.out0, fps=out_fps):  # fmt: skip
                    rec |= _bokeh_piece(base, b0, p.frames, out_fps, alpha, depth, dst, params, fmt, info)
                scratch = ctx.w("scratch") / f"bokeh-{os.getpid()}-{key}.mkv"
                _link(dst, scratch)
                cache.put(
                    ckey, scratch, meta={k_: rec[k_] for k_ in rec if k_ not in ("frames", "src", "base", "depth", "backend")}
                )
            recs[key] = rec
            if writer and role == "main":
                mezz[key] = mezzanine.write_piece(ctx, k, dst, p.frames, out_fps, material | {"bokeh_key": ckey})
            elif writer:
                mezz[key] = mezzanine.skip_piece(
                    p.frames, "bokeh applies only while the camera is full frame; the main screen stays unchanged"
                )
            log(
                f"bokeh: piece {key} {p.frames} frames ({rec['base']}, {rec['plate']} plate, {bound.manifest.id}): halo "
                f"{rec['halo']} (source {rec['halo_source']}), flicker {rec['plate_flicker']} (source "
                f"{rec['source_flicker']}), subject changed {rec['subject_changed']}"
            )
            ctx.events.frame(dst, t=p.frames / 2 / out_fps, piece=k, t_out=p.out0 + p.frames / 2 / out_fps)  # live, throttled
            before += p.frames
            ctx.events.progress(piece=k, pieces=len(placed), frames=before, fraction=before / max(1, total))
    finally:
        release_models()
    for f in out_dir.rglob("*.mkv"):
        if f.stem not in recs or recs[f.stem].get("skipped"):
            f.unlink(missing_ok=True)
    doc_reason = global_reason if global_reason and "needs matte" in global_reason else None
    doc = {
        "rush": rush_path.name,
        "role": role,
        "reason": doc_reason,
        "params": params,
        "depth": bound.manifest.id if bound else None,
    }
    doc["ranges"] = [[a, z] for a, z in visible_ranges]
    doc["pieces"] = recs
    write_artifact(ctx.w("bokeh.json"), "bokeh", doc)
    if role == "cam" and any(not p.get("skipped") for p in recs.values()):
        from .layout import refresh_face_clips  # noqa: PLC0415

        refresh_face_clips(ctx, "bokeh")
    if writer:
        mezzanine.write_manifest(ctx, out_fps, mezz)
    done = sum(1 for r in recs.values() if not r.get("skipped"))
    log(f"bokeh: {done}/{len(recs)} piece(s) blurred at strength {params['strength']}")
