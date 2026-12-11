"""skin: very faint, deterministic skin evening on the camera's face (DESIGN 10.7, ADR 0010: never generative).

Per kept piece of the presenter rush (``cam`` when a take has one, otherwise ``main``), at the **output rate** (the
grid render cuts on, as matte): frames are decoded to RGB with the accurate colour flags, MediaPipe face landmarks (a landmarker fresh for
every piece, so a piece never depends on the pieces before it; EMA 0.55, reset when the face jumps more than 1.5 % of
its width) and, every 5th frame, the selfie multiclass segmenter's face-skin and hair classes place the mask
(`rushes.picture.skin.skin_mask`, blended 50/50 with the previous frame's); the pixels change only through frequency
separation, a self-guided filter on the low band and a Lab a* redness pull (`rushes.picture.skin.retouch_layer`, its
change layer carried over from the previous frame by ``CARRY``, moved with the face), blended at ``skin.strength``.
The same frames are also decoded as YUV planes; the change layer goes through the matrix and is added to them, and
the source's samples are kept exactly outside the mask grown by 1 px (and in chroma cells it does not reach)
(`splice`). Writes ``work/skin/<piece>.mkv`` (exactly ``piece.frames`` frames at ``out_fps``, the rush's size, pixel
format and colour tags; lossless FFV1 or ``render.mezzanine``) for downstream stages. A separate camera uses
``work/skin/cam/<piece>.mkv``; layout and camoverlay consume it while the main screen stays unchanged. A single-camera
take writes the mezzanine through `rushes.mezzanine.write_piece` when skin is the writer (skin enabled, bokeh not), and ``work/skin.json``
(``rushes.skin/1``) with four measurements per piece that the qa gates read (`skin_gates`): mean change inside skin,
texture kept (Laplacian variance), shimmer of the change layer between frames, and samples of the written file,
decoded, that differ from the source decode outside the grown mask.

Pass-through with a recorded reason, never a failure: pieces outside the rush's coverage, pieces where the analyze
face track has no face, and pieces where the landmarker finds no face on any frame (also range-cached). Frames without
a face inside a processed piece are copied unchanged. Off in the base profile: then only an empty record is written.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .. import mezzanine
from ..artifacts import read_artifact, write_artifact
from ..cache import hashes_memo, rush_hash
from ..engines.matte import PREROLL_S, TAIL_CLONE, read_alpha
from ..events import tick
from ..frame_pool import frame_workers, ordered_frame_pipeline
from ..hardware import mezzanine_encoder, mezzanine_pix_fmt
from ..media import cfr_filter, fps_rational, output_colour, probe, video_stream
from ..picture.skin import (
    CARRY,
    SWS_FLAGS,
    Carry,
    face_box,
    face_width,
    luma,
    retouch_layer_prepare,
    retouch_layer_render,
    retouch_layer_resolve,
    rgb_in_filter,
    skin_mask,
)
from ..pipeline import MEZZANINE_KEYS, Ctx, StageFailed, stage, writes_mezzanine
from ..range_cache import DEFAULT_MAX_GB, RangeCache, default_root, piece_range
from ..timeline import load_pieces, output_fps, video_tail_clone_frames
from ..util import fhash, log
from .matte import _coverage, _has_face, rush_frames

DIR = "skin"
ALGO = "skin/6"  # skin/5 + optional subject-matte bound; bump when retouch/mask pixels change
LANDMARKER_MODEL = "mediapipe-face-landmarker"
SEGMENTER_MODEL = "mediapipe-selfie-multiclass"
_SHA = {LANDMARKER_MODEL: "64184e229b26", SEGMENTER_MODEL: "c6748b1253a9"}
LANDMARK_WIDTH = 1280  # landmarks are found on a copy at most this wide (a face there is >= ~200 px: plenty)
LANDMARK_EMA = 0.55  # weight of the previous frame's landmarks on a still face
JUMP = 0.015  # a median landmark move above this share of the face width resets the smoothing (no lag halo)
SEG_EVERY = 5  # the segmenter runs on every 5th frame; its map is blended 50/50 with the last one
SEG_WIDTH = 256  # the segmenter's input width (its native size)
SEG_SCALE = 4  # the frame-wide segment map is kept at 1/4 of the frame size

# qa gates (DESIGN 10.7), in full-scale units (1/255 = one 8-bit level). DESIGN states the change limit at the default
# strength: the change grows linearly with the strength, so above the default that limit scales by
# strength / DEFAULT_STRENGTH. Texture, shimmer and outside are absolute at every strength.
DEFAULT_STRENGTH = 0.5
# skin.strength's schema maximum: with the motion-compensated shimmer measure, the NASA interview (30 frames of
# speech with head motion) gives 0.221/255 at 0.8, 0.249/255 at 0.9 and 0.276/255 at 1.0; 0.8 keeps a margin.
STRENGTH_MAX = 0.8
CHANGE_MAX = 1.0 / 255  # mean change inside skin
TEXTURE_MIN = 0.98  # Laplacian variance in skin kept, against the source
SHIMMER_MAX = 0.25 / 255  # mean frame-to-frame change of the retouch layer inside skin


def _inputs(ctx: Ctx) -> list[Path]:
    paths = [ctx.w(n) for n in ("ingest.json", "edl.json", "analysis.json", "matte.json", "layout.json")]
    try:
        ing = json.loads(ctx.w("ingest.json").read_text())
    except (OSError, ValueError):
        return paths
    role = skin_role(ing, str(ctx.p("skin.rushes", "auto") or "auto"))
    paths += [Path(ing[role])] if role and ing.get(role) and Path(ing[role]).is_file() else []
    try:  # a run that passed through for a missing landmarker re-runs once it is downloaded
        from ..models import model_path  # noqa: PLC0415

        paths.append(model_path(LANDMARKER_MODEL))
    except Exception:  # noqa: BLE001 - not downloaded: the key says so by its absence
        pass
    return paths


def skin_role(ing: dict, setting: str = "auto") -> str | None:
    """Ingest role retouched by ``skin.rushes``. Auto follows the semantic camera role, then the main talking head."""
    if setting == "auto":
        return "cam" if ing.get("cam") else ("main" if ing.get("main") else None)
    return setting if setting in {"main", "cam"} else None


def piece_file(ctx: Ctx, role: str, key: str) -> Path:
    """Retouched piece path. Main keeps the original flat path; camera pieces live below ``work/skin/cam``."""
    return ctx.w(DIR) / (f"{key}.mkv" if role == "main" else f"{role}/{key}.mkv")


def skinned_piece(ctx: Ctx, role: str, key: str, doc: dict | None = None) -> Path | None:
    """A completed retouch for ``role``/EDL piece ``key``, or None when that source must pass through."""
    if not ctx.p("skin.enabled", False):
        return None
    if doc is None:
        f = ctx.w("skin.json")
        doc = read_artifact(f, "skin") if f.exists() else None
    rec = ((doc or {}).get("pieces") or {}).get(key)
    path = piece_file(ctx, role, key)
    doc_role = (doc or {}).get("role") or (role if (doc or {}).get("rush") else None)  # v0.3 artifacts had no role
    return path if doc_role == role and rec and not rec.get("skipped") and path.is_file() else None


# ------------------------------------------------------------------------------------------------- models
class _Landmarker:
    """MediaPipe Face Landmarker (VIDEO mode, one face): RGB frame -> (478, 2) pixel coordinates, or None."""

    def __init__(self, path: Path):
        import mediapipe as mp  # noqa: PLC0415 - optional extra
        from mediapipe.tasks.python import BaseOptions, vision  # noqa: PLC0415

        self.mp = mp
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.4,
            min_tracking_confidence=0.4,
        )
        self.lm = vision.FaceLandmarker.create_from_options(opts)
        self.ts = -1

    def detect(self, rgb: np.ndarray, ts_ms: int) -> np.ndarray | None:
        from PIL import Image  # noqa: PLC0415

        H, W = rgb.shape[:2]
        small = (
            rgb
            if W <= LANDMARK_WIDTH
            else np.asarray(Image.fromarray(rgb).resize((LANDMARK_WIDTH, round(H * LANDMARK_WIDTH / W)), Image.BOX))
        )
        self.ts = max(int(ts_ms), self.ts + 1)
        r = self.lm.detect_for_video(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(small)), self.ts
        )
        if not r.face_landmarks:
            return None
        return np.array([(p.x * W, p.y * H) for p in r.face_landmarks[0]], np.float32)

    def close(self) -> None:
        self.lm.close()


class _Segmenter:
    """MediaPipe selfie multiclass segmenter on a face crop: RGB crop -> (h, w, 2) [face-skin, hair] probabilities."""

    def __init__(self, path: Path):
        import mediapipe as mp  # noqa: PLC0415
        from mediapipe.tasks.python import BaseOptions, vision  # noqa: PLC0415

        self.mp = mp
        opts = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(path)), output_confidence_masks=True, output_category_mask=False
        )
        self.seg = vision.ImageSegmenter.create_from_options(opts)

    def segment(self, rgb: np.ndarray) -> np.ndarray:
        from PIL import Image  # noqa: PLC0415

        H, W = rgb.shape[:2]
        small = np.asarray(Image.fromarray(rgb).resize((SEG_WIDTH, max(2, round(H * SEG_WIDTH / W))), Image.BOX))
        cm = self.seg.segment(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(small))
        ).confidence_masks
        sh = small.shape[:2]
        # classes: 0 background, 1 hair, 2 body skin, 3 face skin, 4 clothes, 5 others
        return np.dstack(
            [np.asarray(cm[3].numpy_view(), np.float32).reshape(sh), np.asarray(cm[1].numpy_view(), np.float32).reshape(sh)]
        )

    def close(self) -> None:
        self.seg.close()


def open_models(ctx: Ctx):  # noqa: ANN201
    """(landmarker factory, segmenter or None, info). A fresh landmarker is made per piece (VIDEO mode tracks across
    frames: a piece's landmarks must not depend on the pieces before it). The landmarker is required (the stage was asked to run); the segmenter
    is optional: without it the face oval and the hair guard bound the mask, and the record says so."""
    from ..models import model_path  # noqa: PLC0415

    if importlib.util.find_spec("mediapipe") is None:
        raise StageFailed("skin needs mediapipe for face landmarks", fix="install the face extra: pip install 'rushes[face]'")
    try:
        lm_path = model_path(LANDMARKER_MODEL)
    except Exception as e:  # noqa: BLE001 - missing_tool and registry problems alike
        raise StageFailed(f"skin needs the {LANDMARKER_MODEL} model", fix=f"rushes models fetch {LANDMARKER_MODEL}") from e
    try:
        seg_path: Path | None = model_path(SEGMENTER_MODEL)
    except Exception:  # noqa: BLE001
        seg_path = None
        log(f"skin: {SEGMENTER_MODEL} is not downloaded; the mask uses the face oval and the hair guard only")
    info = {"landmarker": f"{LANDMARKER_MODEL}:{_SHA[LANDMARKER_MODEL]}"}
    info["segmenter"] = f"{SEGMENTER_MODEL}:{_SHA[SEGMENTER_MODEL]}" if seg_path else None
    return (lambda: _Landmarker(lm_path)), (_Segmenter(seg_path) if seg_path else None), info


# ------------------------------------------------------------------------------------------------- io
_KR_KB = {"bt709": (0.2126, 0.0722), "smpte170m": (0.299, 0.114), "bt470": (0.299, 0.114), "bt2020": (0.2627, 0.0593)}


def yuv_layout(pix: str) -> tuple[str, int, int, int]:
    """(planar pixel format, bit depth, chroma x step, chroma y step) the pieces are spliced in for the mezzanine's
    ``pix``: yuv420p / yuv422p / yuv444p and their 9-16 bit forms as they are; semi-planar ``p010`` and the like as
    their planar 4:2:0 equivalent (a lossless repack on encode); anything else as planar 4:2:0 of its depth."""
    m = re.fullmatch(r"yuvj?(420|422|444)p(\d+)?(le|be)?", pix)
    if m:
        sub, depth = m[1], int(m[2] or 8)
    else:
        d = re.search(r"(\d+)(le|be)$", pix)
        sub, depth = "420", int(d[1]) if d else 8
        depth = 10 if depth == 10 or pix.startswith("p010") else depth
    planar = f"yuv{sub}p" + (f"{depth}le" if depth > 8 else "")
    return planar, depth, (1 if sub == "444" else 2), (2 if sub == "420" else 1)


def _plane_shapes(ypix: str, size: tuple[int, int]) -> list[tuple[int, int]]:
    w, h = size
    _, _, sx, sy = yuv_layout(ypix)
    c = (-(-h // sy), -(-w // sx))
    return [(h, w), c, c]


def _vf(rush_fps: float, f0: int, f1: int, convert: str, *, tail_clone: int = TAIL_CLONE) -> tuple[list[str], str]:
    """Seek arguments and the conform filter for frames ``[f0, f1)`` (render's grid, as `engines.matte.decode_range`),
    ending in ``convert``."""
    ss = max(0.0, f0 / rush_fps - PREROLL_S)
    seek = ["-ss", f"{ss:.6f}"] if ss > 0 else []
    vf = f"setpts=PTS+{ss:.6f}/TB," if ss > 0 else ""
    vf += (
        f"{cfr_filter(rush_fps)},tpad=stop_mode=clone:stop={max(0, int(tail_clone))},"
        f"trim=start_pts={f0}:end_pts={f1},setpts=PTS-STARTPTS,"
    )
    return seek, vf + convert


def _read(cmd: list[str], n: int, what: str):  # noqa: ANN202
    """Fixed-size raw frames from an ffmpeg command's stdout (stderr to a file: it can never fill a pipe and stall)."""
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err)
        assert proc.stdout is not None
        try:
            while True:
                buf = proc.stdout.read(n)
                if len(buf) < n:
                    break
                yield buf
        finally:
            proc.stdout.close()
            if proc.poll() is None:
                proc.kill()
            if proc.wait() not in (0, -9):
                err.seek(0)
                msg = err.read().decode(errors="replace").strip()
                if msg:
                    log(f"skin: decode of {what}: {msg[-300:]}")


def _decode(
    rush: Path,
    f0: int,
    f1: int,
    fps: float,
    colour,
    pix: str,
    size: tuple[int, int],
    threads_: int = 1,
    *,
    tail_clone: int = TAIL_CLONE,
):  # noqa: ANN001, ANN202
    """RGB frames ``[f0, f1)`` of the rush conformed to ``fps``, converted with the source's matrix and range and the
    accurate flags (what the mask and the retouch see)."""
    w, h = size
    seek, vf = _vf(fps, f0, f1, rgb_in_filter(colour.matrix, colour.src_range, pix), tail_clone=tail_clone)
    from ..compute import split  # noqa: PLC0415

    dec, filt, enc = split((1, 1, 1), total=threads_)
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-threads", str(dec), *seek, "-i", str(rush), "-map", "0:v:0", "-an"]
    cmd += ["-filter_threads", str(filt), "-vf", vf, "-fps_mode", "passthrough", "-frames:v", str(f1 - f0)]
    cmd += ["-threads", str(enc), "-f", "rawvideo", "-"]
    dt = np.uint16 if pix == "rgb48le" else np.uint8
    for buf in _read(cmd, w * h * 3 * np.dtype(dt).itemsize, rush.name):
        yield np.frombuffer(buf, dt).reshape(h, w, 3)


def _planes(buf: bytes, ypix: str, size: tuple[int, int]) -> list[np.ndarray]:
    planar, depth, _, _ = yuv_layout(ypix)
    dt = np.dtype(np.uint16 if depth > 8 else np.uint8)
    out, at = [], 0
    for ph, pw in _plane_shapes(ypix, size):
        k = ph * pw * dt.itemsize
        out.append(np.frombuffer(buf, dt, ph * pw, at).reshape(ph, pw))
        at += k
    return out


def _frame_bytes(ypix: str, size: tuple[int, int]) -> int:
    depth = yuv_layout(ypix)[1]
    return sum(h * w for h, w in _plane_shapes(ypix, size)) * (2 if depth > 8 else 1)


def _decode_yuv(
    src: Path,
    f0: int,
    f1: int,
    fps: float | None,
    colour,
    ypix: str,
    size: tuple[int, int],
    threads_: int = 1,
    *,
    tail_clone: int = TAIL_CLONE,
):  # noqa: ANN001, ANN202
    """YUV planes of frames ``[f0, f1)``: of the rush through the same conform as `_decode` (``fps`` given), or of a
    written piece as stored (``fps`` None). Planar ``yuv_layout(ypix)``, range kept (no matrix step)."""
    planar = yuv_layout(ypix)[0]
    from ..compute import split  # noqa: PLC0415

    dec, filt, enc = split((1, 1, 1), total=threads_)
    keep = f"scale=in_range={colour.src_range}:out_range={colour.src_range}:flags={SWS_FLAGS},format={planar}"
    if fps is None:
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-threads", str(dec), "-i", str(src), "-map", "0:v:0", "-an"]
        cmd += ["-filter_threads", str(filt), "-fps_mode", "passthrough", "-threads", str(enc)]
        cmd += ["-f", "rawvideo", "-pix_fmt", planar, "-"]
    else:
        seek, vf = _vf(fps, f0, f1, keep, tail_clone=tail_clone)
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-threads", str(dec), *seek, "-i", str(src)]
        cmd += ["-map", "0:v:0", "-an", "-filter_threads", str(filt), "-vf", vf, "-fps_mode", "passthrough"]
        cmd += ["-frames:v", str(f1 - f0), "-threads", str(enc), "-f", "rawvideo", "-"]
    for buf in _read(cmd, _frame_bytes(ypix, size), src.name):
        yield _planes(buf, ypix, size)


def _encoder(
    dst: Path, size: tuple[int, int], fps: float, colour, ypix: str, kind: str, err, threads_: int = 1
) -> subprocess.Popen:  # noqa: ANN001
    """FFV1 (or ``kind``) from raw planar YUV on stdin; stderr into the open file ``err`` (never a pipe)."""
    w, h = size
    r = fps_rational(fps)
    enc = mezzanine_encoder(kind, ypix)
    from ..compute import split  # noqa: PLC0415

    filt, encode = split((1, 1), total=threads_)
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", yuv_layout(ypix)[0], "-s", f"{w}x{h}"]
    cmd += ["-framerate", f"{r.numerator}/{r.denominator}", "-i", "-"]
    # tag the frames themselves: an untagged input with tagged output options makes ffmpeg convert the colours
    cmd += ["-filter_threads", str(filt), "-vf", colour.setparams(colour.src_range), *enc.cargs]
    cmd += ["-threads", str(encode), "-pix_fmt", enc.pix_fmt or ypix]
    cmd += ["-colorspace", colour.space, "-color_primaries", colour.primaries, "-color_trc", colour.trc]
    cmd += ["-color_range", colour.src_range, "-an", str(dst)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err)


Keep = tuple[tuple[int, int, int, int], np.ndarray, tuple[int, int, int, int], np.ndarray]


def splice(
    yuv: list[np.ndarray],
    layer: np.ndarray,
    box: tuple[int, int, int, int],
    mask: np.ndarray,
    colour,
    ypix: str,
    full: float,  # noqa: ANN001
) -> tuple[list[np.ndarray], Keep]:
    """The retouched frame as YUV planes: the source's planes plus the retouch layer taken through the matrix (YUV is
    linear in the gamma-encoded RGB, so the change converts on its own, without a round trip of the picture). The
    source's samples are kept exactly wherever the mask, grown by 1 px, is 0 (luma) and in every chroma cell with no
    such pixel. Returns the planes and what was kept (luma box + keep map, chroma box + keep map) for the check."""
    _, depth, sx, sy = yuv_layout(ypix)
    kr, kb = _KR_KB.get(colour.matrix, _KR_KB["bt709"])
    one = 2**depth - 1
    sY, sC = (219 * 2 ** (depth - 8), 224 * 2 ** (depth - 8)) if colour.src_range != "pc" else (one, one)
    x0, y0, x1, y1 = box
    d = layer / np.float32(full)
    dy = kr * d[..., 0] + (1 - kr - kb) * d[..., 1] + kb * d[..., 2]
    dcb, dcr = (d[..., 2] - dy) / (2 * (1 - kb)), (d[..., 0] - dy) / (2 * (1 - kr))
    reach = ndi.binary_dilation(np.asarray(mask[y0:y1, x0:x1]).max(-1) > 0, np.ones((3, 3), bool))
    Y = yuv[0].copy()
    Y[y0:y1, x0:x1] = np.where(reach, np.clip(np.rint(Y[y0:y1, x0:x1] + sY * dy), 0, one), Y[y0:y1, x0:x1])
    # chroma: whole cells covering the box; the change is the mean over the cell's pixels inside the frame
    cx0, cy0, cx1, cy1 = x0 // sx, y0 // sy, -(-x1 // sx), -(-y1 // sy)
    ph, pw = yuv[1].shape
    cx1, cy1 = min(cx1, pw), min(cy1, ph)
    gh, gw = (cy1 - cy0) * sy, (cx1 - cx0) * sx

    def cells(a: np.ndarray, how: str) -> np.ndarray:
        g = np.zeros((gh, gw), np.float32)
        oy, ox = y0 - cy0 * sy, x0 - cx0 * sx
        hh, ww = min(a.shape[0], gh - oy), min(a.shape[1], gw - ox)
        g[oy : oy + hh, ox : ox + ww] = a[:hh, :ww]
        g = g.reshape(cy1 - cy0, sy, cx1 - cx0, sx)
        return g.max((1, 3)) if how == "any" else g.sum((1, 3))

    valid = np.zeros((y1 - y0, x1 - x0), np.float32) + 1  # pixels of the box (all inside the frame)
    count = np.maximum(cells(valid, "sum"), 1)
    creach = cells(reach.astype(np.float32), "any") > 0
    out = [Y]
    for plane, dc in ((yuv[1], dcb), (yuv[2], dcr)):
        c = plane.copy()
        reg = c[cy0:cy1, cx0:cx1]
        mean = cells(dc * valid, "sum") / count
        c[cy0:cy1, cx0:cx1] = np.where(creach, np.clip(np.rint(reg + sC * mean), 0, one), reg)
        out.append(c)
    return out, (box, ~reach, (cx0, cy0, cx1, cy1), ~creach)


def _outside_changed(
    written: Path,
    rush: Path,
    s0: int,
    frames: int,
    fps: float,
    fmt: dict,
    keeps: list,
    threads_: int = 1,
    tail_clone: int = TAIL_CLONE,
) -> int:
    """Samples of the written piece, decoded, that differ from the source decode where the splice kept the source
    (everywhere on frames without a change; outside the grown mask on the others)."""
    size, colour, ypix = fmt["size"], fmt["colour"], fmt["ypix"]
    from ..compute import split  # noqa: PLC0415

    written_threads, source_threads = split((1, 1), total=threads_)
    bad = n = 0
    pairs = zip(
        _decode_yuv(written, 0, frames, None, colour, ypix, size, written_threads),
        _decode_yuv(rush, s0, s0 + frames, fps, colour, ypix, size, source_threads, tail_clone=tail_clone),
    )
    for (a, b), keep in zip(pairs, keeps, strict=False):
        n += 1
        diff = [pa != pb for pa, pb in zip(a, b, strict=True)]
        if keep is not None:
            (x0, y0, x1, y1), ky, (cx0, cy0, cx1, cy1), kc = keep
            diff[0][y0:y1, x0:x1] &= ky
            for c in (1, 2):
                diff[c][cy0:cy1, cx0:cx1] &= kc
        bad += sum(int(np.count_nonzero(dm)) for dm in diff)
    if n != frames:
        raise StageFailed(f"skin: {written.name} decoded {n} frames for the outside check; the piece has {frames}")
    return bad


# ------------------------------------------------------------------------------------------------- one piece
# Landmarks that move with the head, not with speech or expression: eye corners, nose bridge and tip, forehead,
# temples and cheekbones (no lips, no jaw). The shimmer meter fits the frame-to-frame motion on these.
STABLE = [33, 133, 362, 263, 6, 168, 197, 195, 5, 4, 10, 151, 9, 127, 356, 234, 454, 93, 323, 116, 345]


def _affine(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """(3, 2) least-squares affine map with ``[dst, 1] @ A ~= src`` (current frame -> previous frame coordinates)."""
    idx = [i for i in STABLE if i < len(src_pts)]
    d = np.c_[np.asarray(dst_pts, np.float64)[idx, :2], np.ones(len(idx))]
    return np.linalg.lstsq(d, np.asarray(src_pts, np.float64)[idx, :2], rcond=None)[0]


def warp_prev(prev: np.ndarray, pbox, prev_pts: np.ndarray, box, pts: np.ndarray) -> np.ndarray:  # noqa: ANN001
    """The previous frame's change layer (over ``pbox``) warped onto this frame's ``box`` by the face's motion: an
    affine fit on the stable landmarks, sampled bilinearly (0 where the previous layer has no data)."""
    x0, y0, x1, y1 = box
    px0, py0 = pbox[0], pbox[1]
    A = _affine(prev_pts, pts)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    sx = xx * A[0, 0] + yy * A[1, 0] + A[2, 0] - px0
    sy = xx * A[0, 1] + yy * A[1, 1] + A[2, 1] - py0
    out = np.empty((y1 - y0, x1 - x0, prev.shape[2]), np.float32)
    for c in range(prev.shape[2]):
        out[..., c] = ndi.map_coordinates(prev[..., c], [sy, sx], order=1, mode="constant", cval=0.0)
    return out


class _Meter:
    """Running sums for the gate measurements of one piece (the outside check runs on the written file).

    Shimmer is temporal instability of the retouch relative to the face: the previous frame's change layer is warped
    to this frame by the face's motion (`warp_prev`) before the difference is taken. The fixed-position difference is
    kept as ``shimmer_static`` (informational: it also counts the layer simply moving with the face)."""

    def __init__(self, full: float):
        self.full = full
        self.n_skin = 0
        self.change = 0.0
        self.var_in = 0.0
        self.var_out = 0.0
        self.shim = 0.0
        self.shim_static = 0.0
        self.n_shim = 0
        self.prev: tuple[np.ndarray, tuple[int, int, int, int], np.ndarray] | None = None

    def add(self, src: np.ndarray, out: np.ndarray, mask: np.ndarray, layer: np.ndarray | None, box, pts=None) -> None:  # noqa: ANN001
        if layer is None:
            self.prev = None
            return
        x0, y0, x1, y1 = box
        m = mask[y0:y1, x0:x1]
        skin = m.max(-1) >= 0.5
        a, b = src[y0:y1, x0:x1], out[y0:y1, x0:x1]
        if not skin.any():
            self.prev = None
            return
        ns = int(skin.sum())
        self.n_skin += ns
        self.change += float(np.abs(b.astype(np.float32) - a)[skin].sum()) / (3 * self.full)
        la, lb = ndi.laplace(luma(a)), ndi.laplace(luma(b))
        self.var_in += float(la[skin].var()) * ns
        self.var_out += float(lb[skin].var()) * ns
        if self.prev is not None:
            pl, pbox, ppts = self.prev
            px0, py0, px1, py1 = pbox
            ix0, iy0, ix1, iy1 = max(x0, px0), max(y0, py0), min(x1, px1), min(y1, py1)
            here = np.zeros_like(layer)  # the previous layer placed in this frame's box (0 where it had none)
            if ix1 > ix0 and iy1 > iy0:
                here[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = pl[iy0 - py0 : iy1 - py0, ix0 - px0 : ix1 - px0]
            static = float(np.abs(layer - here)[skin].sum()) / (3 * self.full)
            moved = warp_prev(pl, pbox, ppts, box, pts) if pts is not None and ppts is not None else here
            self.shim += float(np.abs(layer - moved)[skin].sum()) / (3 * self.full)
            self.shim_static += static
            self.n_shim += ns
        self.prev = (layer, box, None if pts is None else np.asarray(pts, np.float32))

    def result(self) -> dict:
        r = lambda v: round(float(v), 7)  # noqa: E731
        return {
            "change_mean": r(self.change / self.n_skin) if self.n_skin else 0.0,
            "texture": round(self.var_out / self.var_in, 5) if self.var_in > 0 else 1.0,
            "shimmer": r(self.shim / self.n_shim) if self.n_shim else 0.0,
            "shimmer_static": r(self.shim_static / self.n_shim) if self.n_shim else 0.0,
        }


def _moved(state: Carry | None, pts: np.ndarray, pts_prev: np.ndarray | None) -> Carry | None:
    """The previous frame's carry state resampled into this frame's coordinates (over the same box) by the face's
    motion: the sub-pixel affine fit on the stable landmarks that the shimmer meter uses (`warp_prev`)."""
    if state is None or pts_prev is None:
        return None
    d, box = state
    return warp_prev(d, box, pts_prev, box, pts), box


def _as_rgb8(a: np.ndarray, full: float) -> np.ndarray:
    """A frame on the 0..``full`` scale as 8-bit RGB (for the live frame only)."""
    if a.dtype == np.uint8:
        return a
    return np.clip(np.asarray(a, np.float32) * (255.0 / full), 0, 255).astype(np.uint8)


def _retouch_piece(
    rush: Path,
    s0: int,
    frames: int,
    fps: float,
    dst: Path,
    models,
    params: dict,
    fmt: dict,
    workers: int | None = None,
    matte: Path | None = None,
    tail_clone: int = TAIL_CLONE,
) -> dict:  # noqa: ANN001
    """Retouch one piece's frames into ``dst`` with a landmarker fresh for this piece (``models[0]`` makes one, so
    the pixels never depend on which pieces ran before); returns its record (frames with a face, measurements)."""
    new_landmarker, segmenter = models
    from ..compute import split  # noqa: PLC0415

    budget = frame_workers(workers, reserve=0)
    frame_threads, rgb_threads, yuv_threads, encode_threads = split((3, 1, 1, 1), total=budget)
    size, colour, pix, ypix, kind = fmt["size"], fmt["colour"], fmt["pix"], fmt["ypix"], fmt["kind"]
    full = 65535.0 if pix == "rgb48le" else 255.0
    tmp = dst.with_name(f".{dst.stem}.part{dst.suffix}")
    meter = _Meter(full)
    keeps: list[Keep | None] = []
    mask_prev = seg = state = track_prev = carry_prev = None
    n = faces = 0
    landmarker = new_landmarker()
    with tempfile.TemporaryFile() as err:
        proc = _encoder(tmp, size, fps, colour, ypix, kind, err, encode_threads)
        assert proc.stdin is not None
        try:
            pictures = zip(
                _decode(rush, s0, s0 + frames, fps, colour, pix, size, rgb_threads, tail_clone=tail_clone),
                _decode_yuv(rush, s0, s0 + frames, fps, colour, ypix, size, yuv_threads, tail_clone=tail_clone),
            )
            mattes = read_alpha(matte, threads_=rgb_threads) if matte is not None else (None for _ in range(frames))
            frames_in = zip(pictures, mattes)
            try:
                import cv2  # type: ignore[import-not-found]  # noqa: PLC0415

                cv2.setNumThreads(1)  # frame workers own parallelism; avoid nested OpenCV pools
            except ImportError:
                pass

            def inputs():  # noqa: ANN202
                nonlocal mask_prev, seg, track_prev
                for i, ((frame, yuv), subject) in enumerate(frames_in):
                    pts = landmarker.detect(frame if pix == "rgb24" else (frame >> 8).astype(np.uint8), round(i * 1000 / fps))
                    mask = None
                    fw = 0.0
                    reset = pts is None
                    if pts is None:
                        track_prev = mask_prev = None
                    else:
                        fw = face_width(pts)
                        if track_prev is not None:
                            jump = float(np.median(np.linalg.norm(pts - track_prev, axis=1))) / max(fw, 1.0)
                            if jump < JUMP:
                                pts = LANDMARK_EMA * track_prev + (1 - LANDMARK_EMA) * pts
                                reset = False
                            else:
                                mask_prev = None  # the face moved fast: no lagging mask or carried change
                                reset = True
                        if segmenter is not None and (seg is None or i % SEG_EVERY == 0):
                            seg = _segment(segmenter, frame, pts, seg)
                        mask = skin_mask(frame, pts, seg, mask_prev, protect_beard=params["protect_beard"])
                        if subject is not None:
                            mask *= np.asarray(subject, np.float32)[..., None]
                        mask_prev = mask
                        track_prev = pts
                    yield i, frame, yuv, pts, mask, fw, reset

            def prepare(item):  # noqa: ANN001, ANN202
                i, frame, yuv, pts, mask, fw, reset = item
                prepared = (
                    retouch_layer_prepare(frame, mask, fw, params["strength"], params["redness"]) if mask is not None else None
                )
                return i, frame, yuv, pts, mask, prepared, reset

            def resolve(item):  # noqa: ANN001, ANN202
                nonlocal carry_prev, state
                i, frame, yuv, pts, mask, prepared, reset = item
                if prepared is None or pts is None:
                    state = carry_prev = None
                    return i, frame, yuv, pts, mask, None
                if reset:
                    state = None
                resolved, state = retouch_layer_resolve(prepared, prev=_moved(state, pts, carry_prev), carry=CARRY)
                carry_prev = pts
                return i, frame, yuv, pts, mask, resolved

            def finish(item):  # noqa: ANN001, ANN202
                i, frame, yuv, pts, mask, resolved = item
                rendered = retouch_layer_render(resolved) if resolved is not None else (frame.copy(), None, (0, 0, 0, 0))
                return i, frame, yuv, pts, mask, rendered

            for _i, frame, yuv, pts, mask, rendered in ordered_frame_pipeline(
                inputs(), prepare, resolve, finish, workers=frame_threads, thread_name_prefix="rushes-skin"
            ):
                planes, keep = yuv, None
                out, layer, box = rendered
                if pts is None or mask is None:
                    meter.add(frame, frame, np.zeros((1, 1, 2), np.float32), None, (0, 0, 0, 0))
                else:
                    meter.add(frame, out, mask, layer, box, pts)
                    if layer is not None:
                        planes, keep = splice(yuv, layer, box, mask, colour, ypix, full)
                    faces += 1
                shown = frame if pts is None else out
                tick(_i + 1, image=lambda s=shown: _as_rgb8(s, full))  # progress inside the piece (throttled)
                keeps.append(keep)
                try:
                    for pl in planes:
                        proc.stdin.write(np.ascontiguousarray(pl).tobytes())
                except BrokenPipeError:
                    break
                n += 1
        except BaseException:
            proc.kill()
            proc.wait()
            tmp.unlink(missing_ok=True)
            raise
        finally:
            landmarker.close()
        proc.stdin.close()
        if proc.wait() != 0:
            err.seek(0)
            tmp.unlink(missing_ok=True)
            raise StageFailed(f"skin: encoding {dst.name} failed: {err.read().decode(errors='replace').strip()[-400:]}")
    if n != frames:
        tmp.unlink(missing_ok=True)
        raise StageFailed(f"skin: piece {dst.stem} decoded {n} frames; the piece has {frames}", kind="gate_failed")
    lossless = mezzanine_encoder(kind, ypix).lossless
    outside = _outside_changed(tmp, rush, s0, frames, fps, fmt, keeps, budget, tail_clone) if lossless else None
    os.replace(tmp, dst)
    return {"face_frames": faces, "matte": matte is not None, **meter.result(), "outside_changed": outside}


def _segment(segmenter, frame: np.ndarray, pts: np.ndarray, prev: np.ndarray | None) -> np.ndarray:  # noqa: ANN001
    """The segmenter on the face box, placed in a frame-wide map at 1/SEG_SCALE size, blended 50/50 with ``prev``."""
    from PIL import Image  # noqa: PLC0415

    H, W = frame.shape[:2]
    x0, y0, x1, y1 = face_box(pts, frame.shape)
    out = np.zeros((max(1, -(-H // SEG_SCALE)), max(1, -(-W // SEG_SCALE)), 2), np.float32)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return out if prev is None else 0.5 * prev + 0.5 * out
    crop = frame[y0:y1, x0:x1]
    if crop.dtype != np.uint8:
        crop = (crop >> 8).astype(np.uint8)
    s = segmenter.segment(np.ascontiguousarray(crop))
    a0, b0 = y0 // SEG_SCALE, x0 // SEG_SCALE
    a1, b1 = max(a0 + 1, -(-y1 // SEG_SCALE)), max(b0 + 1, -(-x1 // SEG_SCALE))
    for c in range(2):
        out[a0:a1, b0:b1, c] = np.asarray(Image.fromarray(s[..., c], "F").resize((b1 - b0, a1 - a0), Image.BILINEAR))
    return out if prev is None or prev.shape != out.shape else 0.5 * prev + 0.5 * out


# ------------------------------------------------------------------------------------------------- gates
def notices(doc: dict) -> list[str]:
    """What qa reports from ``skin.json`` as notices (never a failure): the stage is on but retouched no piece, so
    the master has none of the effect asked for (`skin_gates` has nothing to check then)."""
    if doc.get("reason") == "skin.enabled = false":
        return []
    pieces = doc.get("pieces") or {}
    if any(not p.get("skipped") for p in pieces.values()):
        return []
    why = doc.get("reason") or "; ".join(dict.fromkeys(str(p["skipped"]) for p in pieces.values())) or "no kept piece"
    return [f"skin: enabled but no piece was retouched ({why})"]


def skin_gates(doc: dict) -> tuple[dict[str, bool], dict]:
    """qa gates on ``skin.json``: every retouched piece within ``CHANGE_MAX`` (stated at the default strength, scaled
    by strength / DEFAULT_STRENGTH above it), ``TEXTURE_MIN`` and ``SHIMMER_MAX`` (absolute), and its written file
    identical to the source outside the grown mask (``outside_changed`` 0; None when the mezzanine codec is lossy and
    cannot be compared byte for byte). No gates when no piece was retouched."""
    done = {k: p for k, p in (doc.get("pieces") or {}).items() if not p.get("skipped")}
    if not done:
        return {}, {}
    scale = max(1.0, float((doc.get("params") or {}).get("strength", DEFAULT_STRENGTH)) / DEFAULT_STRENGTH)
    checks = {
        "skin_change_mean": lambda p: p["change_mean"] <= CHANGE_MAX * scale,
        "skin_texture": lambda p: p["texture"] >= TEXTURE_MIN,
        "skin_shimmer": lambda p: p["shimmer"] <= SHIMMER_MAX,
        "skin_outside": lambda p: p.get("outside_changed") in (0, None),
    }
    gates = {g: all(ok(p) for p in done.values()) for g, ok in checks.items()}
    failing = sorted(k for k, p in done.items() if not all(ok(p) for ok in checks.values()))
    info = {
        "skin": {
            "pieces": len(done),
            "worst_change_mean": max(p["change_mean"] for p in done.values()),
            "worst_texture": min(p["texture"] for p in done.values()),
            "worst_shimmer": max(p["shimmer"] for p in done.values()),
            "worst_shimmer_static": max(p.get("shimmer_static", 0.0) for p in done.values()),  # informational
            "limits": {"change_mean": CHANGE_MAX * scale, "texture": TEXTURE_MIN, "shimmer": SHIMMER_MAX},
            "failing": failing,
        }
    }
    return gates, info


# ------------------------------------------------------------------------------------------------- the stage
def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    tmp.unlink(missing_ok=True)
    try:
        os.link(src, tmp)
    except OSError:
        shutil.copy2(src, tmp)
    os.replace(tmp, dst)


@stage(
    "skin",
    reads=[
        "skin",
        *MEZZANINE_KEYS,
        "render.mezzanine",
        "cache.range_max_gb",
    ],
    inputs=_inputs,
    outputs=["work/skin.json"],
    tool="ffmpeg",
    needs=["work/ingest.json", "work/edl.json", "work/analysis.json", "work/matte.json", "work/matte/**", "work/layout.json"],
    writes=["work/skin/**", "work/layout/**", "work/mezz/**", "work/mezz.json"],
    cpu_cost=4,
)
def skin(ctx: Ctx) -> None:
    """Very faint deterministic skin evening per kept piece with a face (frequency separation, never generative)."""
    out_dir = ctx.w(DIR)
    if not ctx.p("skin.enabled", False):
        shutil.rmtree(out_dir, ignore_errors=True)
        write_artifact(ctx.w("skin.json"), "skin", {"rush": None, "reason": "skin.enabled = false", "pieces": {}})
        log("skin: disabled (skin.enabled = false)")
        return
    ing = read_artifact(ctx.w("ingest.json"), "ingest")
    edl = read_artifact(ctx.w("edl.json"), "edl")
    role = skin_role(ing, str(ctx.p("skin.rushes", "auto") or "auto"))
    if role is None or not ing.get(role):
        shutil.rmtree(out_dir, ignore_errors=True)
        why = f"skin.rushes = {ctx.p('skin.rushes', 'auto')} found no presenter rush"
        write_artifact(ctx.w("skin.json"), "skin", {"rush": None, "role": role, "reason": why, "pieces": {}})
        log(f"skin: {why}")
        return
    placed = load_pieces(ctx, role)
    rush_path, offset = (placed[0][1], placed[0][2]) if placed else (Path(ing[role]), 0.0)
    vs = video_stream(probe(rush_path))
    if vs is None:
        raise StageFailed(f"skin: {rush_path.name} has no video stream", fix="check the camera file; re-run ingest")
    out_fps = output_fps(edl, ing)
    tail_clone = video_tail_clone_frames(ing, role, out_fps)
    n_rush = rush_frames(rush_path, out_fps)
    analysis = read_artifact(ctx.w("analysis.json"), "analysis") if ctx.w("analysis.json").exists() else None
    track = ((analysis or {}).get("rushes") or {}).get(role)
    matte_doc = read_artifact(ctx.w("matte.json"), "matte") if ctx.w("matte.json").exists() else None
    mattes = (matte_doc or {}).get("pieces") or {} if (matte_doc or {}).get("role") == role else {}
    from ..engines.face import display_size  # noqa: PLC0415

    out_pix = mezzanine_pix_fmt(vs.get("pix_fmt"))
    kind = str(ctx.p("render.mezzanine", "ffv1") or "ffv1")
    ypix = mezzanine_encoder(kind, out_pix).pix_fmt or out_pix
    fmt = {
        "size": display_size(rush_path),
        "colour": output_colour(vs),
        "pix": "rgb24" if yuv_layout(ypix)[1] <= 8 else "rgb48le",
        "ypix": ypix,
        "kind": kind,
    }
    params = {
        "strength": min(STRENGTH_MAX, max(0.0, float(ctx.p("skin.strength", DEFAULT_STRENGTH)))),
        "redness": float(ctx.p("skin.redness", 0.7)),
        "protect_beard": bool(ctx.p("skin.protect_beard", False)),
    }
    writer = writes_mezzanine(ctx, "skin")
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = ctx.p("cache.range_max_gb")
    cache = RangeCache(default_root(), DEFAULT_MAX_GB if cap is None else float(cap))
    recs: dict[str, dict] = {}
    mezz: dict[str, dict] = {}
    models = None
    unavailable: str | None = None
    info: dict = {}
    rhash = None
    total = sum(q.frames for q, _, _ in placed)
    before = 0
    try:
        for k, (p, _, _) in enumerate(placed):
            key = mezzanine.piece_name(k)
            raw0 = round((p.src0 + offset) * out_fps)
            s0, s1 = piece_range(p, out_fps, out_fps, offset=offset)
            dst = piece_file(ctx, role, key)
            dst.parent.mkdir(parents=True, exist_ok=True)
            reason = _coverage(p, raw0, n_rush, role, out_fps, tail_clone) if p.frames > 0 else "empty piece"
            if reason is None and _has_face(track, p.src0, p.src1) is False:
                reason = f"no face in the face track for {p.src0:.2f}-{p.src1:.2f} s"
            rec = {"frames": p.frames, "src": [s0, s1]}
            if reason is None and unavailable:
                reason = unavailable
            if reason is None and models is None:
                try:
                    new_lm, sg, info = open_models(ctx)
                except StageFailed as e:
                    # a default-on finish must not stop a hands-off run: pass every piece through, say why and how
                    from ..models import degraded  # noqa: PLC0415

                    if degraded(ctx, [LANDMARKER_MODEL], "skin passes every piece through unretouched", fix=e.fix):
                        new_lm, sg, info = open_models(ctx)
                    else:
                        unavailable = reason = f"skin unavailable: {e.message}"
                if reason is None:
                    models = (new_lm, sg)
                    rhash = rush_hash(rush_path, hashes_memo(ctx.outdir))
            if reason is None:
                mrec = mattes.get(key)
                matte_file = ctx.w("matte") / f"{key}.mkv"
                matte_file = matte_file if mrec and not mrec.get("skipped") and matte_file.is_file() else None
                material = {
                    "algo": ALGO,
                    **params,
                    **info,
                    "fps": str(fps_rational(out_fps)),
                    "matte": fhash([matte_file]) if matte_file is not None else None,
                    **{k_: str(v) for k_, v in fmt.items()},
                }
                ckey = cache.key(rhash or "", s0, s1, ALGO, material, engine="skin")
                hit = cache.get(ckey)
                meta = (cache.record(ckey) or {}).get("meta") if hit else None
                if hit is not None and meta:
                    _link(hit, dst)
                    rec |= meta
                    log(f"skin: piece {key} from the range cache")
                else:
                    with ctx.events.piece(piece=k, pieces=len(placed), before=before, frames=p.frames, total=total,
                                          t_out0=p.out0, fps=out_fps):  # fmt: skip
                        rec |= _retouch_piece(
                            rush_path,
                            s0,
                            p.frames,
                            out_fps,
                            dst,
                            models,
                            params,
                            fmt,
                            ctx.compute_threads(),
                            matte_file,
                            tail_clone,
                        )
                    # cached also when no frame had a face (a pass-through result): a re-run skips its decode
                    scratch = ctx.w("scratch") / f"skin-{os.getpid()}-{key}.mkv"
                    _link(dst, scratch)
                    cache.put(ckey, scratch, meta={k_: rec[k_] for k_ in rec if k_ not in ("frames", "src")})
                if rec["face_frames"] == 0:
                    reason = "no face landmarks on any frame of the piece"
            if reason:
                dst.unlink(missing_ok=True)
                recs[key] = {"frames": p.frames, "src": [s0, s1], "skipped": reason}
                if writer:
                    mezz[key] = mezzanine.skip_piece(p.frames, reason)
                log(f"skin: piece {key} passed through ({reason})")
                before += p.frames
                ctx.events.progress(piece=k, pieces=len(placed), frames=before, fraction=before / max(1, total))
                continue
            recs[key] = rec
            if writer and role == "main":
                material = {"rush": rhash, "src": [s0, s1], "engine": ALGO, **params, **(info or {}), "codec": fmt["kind"]}
                mezz[key] = mezzanine.write_piece(ctx, k, dst, p.frames, out_fps, material | {"skin_key": ckey})
            elif writer:
                mezz[key] = mezzanine.skip_piece(p.frames, "skin retouched the camera rush; the main screen stays unchanged")
            log(
                f"skin: piece {key} {p.frames} frames ({rec['face_frames']} with a face): change {rec['change_mean'] * 255:.3f}/255,"
                f" texture {rec['texture']:.4f}, shimmer {rec['shimmer'] * 255:.3f}/255"
            )
            ctx.events.frame(dst, t=p.frames / 2 / out_fps, piece=k, t_out=p.out0 + p.frames / 2 / out_fps)  # live, throttled
            before += p.frames
            ctx.events.progress(piece=k, pieces=len(placed), frames=before, fraction=before / max(1, total))
    finally:
        if models is not None and models[1] is not None:
            models[1].close()
    for f in out_dir.rglob("*.mkv"):
        if f.stem not in recs or recs[f.stem].get("skipped"):
            f.unlink(missing_ok=True)
    doc = {"rush": rush_path.name, "role": role, "reason": None, "params": params, "models": info or None, "pieces": recs}
    write_artifact(ctx.w("skin.json"), "skin", doc)
    if role == "cam":
        from .layout import refresh_face_clips  # noqa: PLC0415

        refresh_face_clips(ctx, "skin")
    if writer:
        mezzanine.write_manifest(ctx, out_fps, mezz)
    done = sum(1 for r in recs.values() if not r.get("skipped"))
    log(f"skin: {done}/{len(recs)} piece(s) retouched at strength {params['strength']}")
