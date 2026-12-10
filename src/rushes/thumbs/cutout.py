"""The subject of one real frame as RGBA, through the ``matte`` port on a still (ADR 0010).

``cutout(frame, matte) -> (rgba_png, info)``: the frame is wrapped as a one-frame lossless clip and matted by the
selected matte engine (any registered one: BiRefNet, MediaPipe, a plugin), with backend fallback on
``unavailable``/``oom``. The alpha is then choked (the matte edge sits a little outside the silhouette) and the light
fringe is decontaminated **only where the matte is translucent** (hair against a bright wall): opaque edges remain
the filmed pixels. ``info``: ``engine``, ``backend``,
``coverage`` (subject share of the frame), ``bbox`` (``[x0, y0, x1, y1]`` px of alpha > 0.5, None when empty),
``face`` (``[x, y, w, h]`` px of the largest face found on the still by the first available ``face`` engine, else
None) and ``reason`` when there is no usable subject. Thumbnail callers may request ``skin_strength``: the skin
stage's deterministic frequency-separation retouch is then reused at a deliberately faint strength, followed by a
small exposure/saturation grade and an alpha-derived rim. These are ordinary pixel operations, never face synthesis.

``upscale(img, factor, detect)`` is the only way Rushes enlarges a picture for a thumbnail (a screenshot region in a
callout card): plain Lanczos, no model, and it refuses (``RushesError``) a picture in which ``detect`` finds a face,
or when no face detector can run (it cannot prove there is no face). Faces are never upscaled.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageColor, ImageDraw
from scipy import ndimage as ndi

from ..contract import RushesError
from ..engines.matte import MatteReq, read_alpha
from ..engines.ports import BoundEngine, EngineCtx, EngineError
from ..picture.alpha import feather
from ..util import log

STILL_FPS = 25.0
CHOKE_PX_AT_1080P = 2.0  # erode the matte this much at 1080 lines (scaled to the frame)
FEATHER_PX_AT_1080P = 0.8
OPAQUE = 0.97  # alpha at or above this is solid subject: never recoloured
CORE_BAND_AT_1080P = 24  # px inside the solid core used as the fringe's replacement colour
MIN_COVERAGE = 0.01  # a matte with less subject than this is "no subject"
THUMB_SKIN_MAX = 0.20  # thumbnails stay far below the skin stage's already-conservative 0.8 maximum


def _still_clip(frame: Path, dst: Path) -> Path:
    clip = dst / "still.mkv"
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-loop", "1", "-framerate", f"{STILL_FPS:g}", "-i", str(frame)]
    cmd += ["-frames:v", "2", "-c:v", "ffv1", "-pix_fmt", "bgr0", str(clip)]
    subprocess.run(cmd, check=True, capture_output=True)
    return clip


def choke(a: np.ndarray, px: float) -> np.ndarray:
    """Pull the matte edge in by ``px`` pixels (grey erosion), then soften the fringe."""
    r = max(0, int(round(px)))
    out = ndi.grey_erosion(a, size=(2 * r + 1, 2 * r + 1)) if r else a
    return feather(out, max(0.5, px * 0.4))


def decontaminate(rgb: np.ndarray, a: np.ndarray, band: float) -> np.ndarray:
    """Replace background showing through translucent edges (pixels lighter than the nearby solid subject) with the
    subject's own nearby colour. Opaque pixels (alpha >= ``OPAQUE``) are never touched."""
    solid = a >= 0.5
    if not solid.any():
        return rgb
    core = (ndi.distance_transform_edt(solid) > band).astype(np.float32)
    if not core.any():
        core = (a >= OPAQUE).astype(np.float32)
    k = max(1.0, band * 1.2)
    f = rgb.astype(np.float32)
    den = ndi.gaussian_filter(core, k)[..., None]
    fill = np.stack([ndi.gaussian_filter(f[..., c] * core, k) for c in range(3)], -1) / np.maximum(den, 1e-4)
    lum = lambda x: x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114  # noqa: E731
    lighter = np.clip((lum(f) - lum(fill) - 6.0) / 30.0, 0.0, 1.0)
    soft = np.clip((OPAQUE - a) / 0.35, 0.0, 1.0) * (a > 0.005)
    w = (lighter * soft * (den[..., 0] > 1e-3))[..., None]
    return np.clip(f * (1 - w) + fill * w, 0, 255).astype(np.uint8)


def _face_skin_mask(shape: tuple[int, int], face: list[float], alpha: np.ndarray) -> np.ndarray:
    """Conservative face-oval prior with eyes and mouth removed, for the skin stage's still-image retouch."""
    H, W = shape
    x, y, w, h = (float(v) for v in face)
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    d.ellipse((x + 0.08 * w, y + 0.08 * h, x + 0.92 * w, y + 0.96 * h), fill=255)
    d.ellipse((x + 0.12 * w, y + 0.25 * h, x + 0.48 * w, y + 0.48 * h), fill=0)
    d.ellipse((x + 0.52 * w, y + 0.25 * h, x + 0.88 * w, y + 0.48 * h), fill=0)
    d.ellipse((x + 0.25 * w, y + 0.64 * h, x + 0.75 * w, y + 0.88 * h), fill=0)
    out = ndi.gaussian_filter(np.asarray(m, np.float32) / 255.0, max(0.6, 0.01 * w))
    return np.clip(out * alpha, 0.0, 1.0)


def finish_subject(
    rgb: np.ndarray,
    alpha: np.ndarray,
    face: list[float] | None,
    skin_strength: float,
    accent: str | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Faint skin finish, gentle grade/relight and an alpha-derived rim for a real filmed subject."""
    out = np.asarray(rgb, np.uint8)
    strength = float(np.clip(skin_strength, 0.0, THUMB_SKIN_MAX))
    skin_used = False
    if face is not None and strength > 0:
        from ..picture.skin import retouch  # noqa: PLC0415

        mask = _face_skin_mask(alpha.shape, face, alpha)
        if mask.max() > 0:
            out = retouch(out, np.dstack([mask, 0.65 * mask]), max(1.0, float(face[2])), strength, 0.25)
            skin_used = True
    f = out.astype(np.float32) / 255.0
    solid = alpha > 0.35
    mean = float((f[solid] @ np.array([0.2126, 0.7152, 0.0722])).mean()) if solid.any() else 0.5
    gain = float(np.clip(0.48 / max(mean, 1e-3), 0.94, 1.08))
    f = np.clip((f - 0.5) * 1.035 + 0.5, 0, 1) * gain
    luma = f @ np.array([0.2126, 0.7152, 0.0722])
    f = np.clip(luma[..., None] + 1.035 * (f - luma[..., None]), 0, 1)
    # A five-percent broad key light, strongest on the upper-left, preserves all local face detail.
    yy, xx = np.mgrid[0 : alpha.shape[0], 0 : alpha.shape[1]].astype(np.float32)
    relight = 1.0 + 0.05 * (1.0 - 0.6 * xx / max(1, alpha.shape[1] - 1) - 0.4 * yy / max(1, alpha.shape[0] - 1))
    f = np.clip(f * relight[..., None], 0, 1)
    graded = np.rint(f * 255).astype(np.uint8)
    out = np.where(solid[..., None], graded, out)
    grow = ndi.maximum_filter(alpha, size=max(3, 2 * round(alpha.shape[0] / 240) + 1))
    rim = ndi.gaussian_filter(np.clip(grow - alpha, 0, 1), max(0.8, alpha.shape[0] / 720)) * 0.32
    color = np.array(ImageColor.getrgb(accent or "#ffffff"), np.float32)
    rim_alpha = np.maximum(alpha, rim)
    only = np.clip((rim - alpha) / np.maximum(rim_alpha, 1e-5), 0, 1)[..., None]
    out = np.clip(out.astype(np.float32) * (1 - only) + color * only, 0, 255).astype(np.uint8)
    return (
        out,
        rim_alpha.astype(np.float32),
        {
            "skin_strength": round(strength, 3) if skin_used else 0.0,
            "grade_gain": round(gain, 3),
            "relight": "broad-key-5pct",
            "rim": "alpha-32pct",
        },
    )


# ------------------------------------------------------------------------------------------------- face on a still
def detect_faces(img: Image.Image) -> list[list[float]] | None:
    """Faces on one picture as ``[x, y, w, h, score]`` (normalised, largest first) from the first ``face`` engine whose
    probe passes; None when no face engine can run here."""
    from ..engines.face import FACE, FaceReq  # noqa: PLC0415

    for eng in FACE.engines().values():
        if eng.manifest.isolation != "inproc" or not eng.probe("cpu"):
            continue
        with tempfile.TemporaryDirectory(prefix="rushes-face-") as td:
            d = Path(td)
            src = d / "still.png"
            img.convert("RGB").save(src)
            clip = _still_clip(src, d)
            params = eng.manifest.param_defaults()
            ectx = EngineCtx(backend="cpu", scratch=d, params=params, log=lambda s: None)
            try:
                res = eng.run(FaceReq(rush=clip, fps=STILL_FPS, width=min(960, img.size[0])), ectx)
            except EngineError:
                continue
            for line in Path(res.path).read_text().splitlines():
                if line.strip():
                    return [list(map(float, b)) for b in json.loads(line).get("boxes") or []]
            return []
    return None


def upscale(img: Image.Image, factor: float, detect: Callable[[Image.Image], list | None] = detect_faces) -> Image.Image:
    """``img`` enlarged ``factor`` times (Lanczos), only when ``detect`` proves it shows no face (ADR 0010)."""
    if factor <= 1.0:
        return img
    faces = detect(img)
    if faces is None:
        raise RushesError(
            "stage_failed",
            "refusing to upscale: no face detector can run, so a face cannot be ruled out",
            fix="install the face extra and its model (rushes models fetch yunet); faces are never upscaled",
        )
    if faces:
        raise RushesError("stage_failed", "refusing to upscale a picture with a face in it (ADR 0010)", fix="use it at 1x")
    w, h = img.size
    return img.resize((max(1, round(w * factor)), max(1, round(h * factor))), Image.LANCZOS)


# ------------------------------------------------------------------------------------------------- cut-out
def _run_matte(
    matte: BoundEngine,
    clip: Path,
    scratch: Path,
    engine_params: dict[str, dict[str, Any]] | None = None,
) -> tuple[Any, str]:
    last: EngineError | None = None
    for b in matte.backends[matte.backends.index(matte.backend) :]:
        d = scratch / f"matte-{b}"
        d.mkdir(parents=True, exist_ok=True)
        params = dict((engine_params or {}).get(b) or matte.manifest.param_defaults())
        if "temporal" in params:
            params["temporal"] = 0.0
        ectx = EngineCtx(backend=b, scratch=d, params=params, log=lambda s, _id=matte.manifest.id: log(f"{_id}: {s}"))
        try:
            return matte.engine.run(MatteReq(rush=clip, f0=0, f1=1, fps=STILL_FPS), ectx), b
        except EngineError as e:
            if e.kind not in ("unavailable", "oom"):
                raise
            last = e
    raise last or EngineError("unavailable", f"{matte.manifest.id}: no backend left")


def cutout(
    frame: Path,
    matte: BoundEngine,
    *,
    face_box: list[float] | None = None,
    skin_strength: float = 0.0,
    accent: str | None = None,
    engine_params: dict[str, dict[str, Any]] | None = None,
) -> tuple[Path, dict]:
    """The subject of ``frame`` as an RGBA PNG at the frame's size (next to it, ``<stem>.cutout.png``) and its info."""
    frame = Path(frame)
    img = Image.open(frame).convert("RGB")
    rgb = np.asarray(img)
    H, W = rgb.shape[:2]
    scratch = frame.with_name(frame.stem + ".cutout.d")
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    used = matte
    try:
        clip = _still_clip(frame, scratch)
        try:
            res, backend = _run_matte(matte, clip, scratch, engine_params)
        except EngineError as e:  # a worker-only engine refused (busy, gone): the local choice, when there is one
            if matte.local is None or e.kind not in ("unavailable", "oom") or not e.fallback:
                raise
            used = matte.local
            log(f"{matte.manifest.id}: {e.message}; cutting out with {used.manifest.id} on {used.backend} instead")
            res, backend = _run_matte(used, clip, scratch, engine_params)
        a = next(iter(read_alpha(Path(res.alpha))), None)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    if a is None or a.shape != (H, W):
        raise EngineError("failed", f"{used.manifest.id}: the still matte has no frame of {W}x{H}")
    k = H / 1080.0
    a = choke(a, CHOKE_PX_AT_1080P * k)
    clean = decontaminate(rgb, a, CORE_BAND_AT_1080P * k)
    clean, a, finish = finish_subject(clean, a, face_box, skin_strength, accent)
    out = frame.with_name(frame.stem + ".cutout.png")
    Image.fromarray(np.dstack([clean, np.rint(a * 255).astype(np.uint8)]), "RGBA").save(out)
    solid = a > 0.5
    coverage = float(solid.mean())
    bbox = None
    if solid.any():
        ys, xs = np.nonzero(solid)
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    faces = detect_faces(img)
    face = list(face_box) if face_box is not None else None
    if faces:
        x, y, w, h = faces[0][:4]
        face = face or [round(x * W, 1), round(y * H, 1), round(w * W, 1), round(h * H, 1)]
    info: dict[str, Any] = {
        "file": str(out),
        "engine": used.manifest.id,
        "backend": backend,
        "coverage": round(coverage, 4),
        "bbox": bbox,
        "face": face,
        "face_engine": None if faces is None else "face",
        "finish": finish,
        "model": (engine_params or {}).get(backend, {}).get("model"),
    }
    if coverage < MIN_COVERAGE:
        info["reason"] = "the matte found no subject on this frame"
    return out, info
