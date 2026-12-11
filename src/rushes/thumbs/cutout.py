"""The subject of one real frame as RGBA, through the ``matte`` port on a still (ADR 0010).

``cutout(frame, matte) -> (rgba_png, info)``: the frame is wrapped as a one-frame lossless clip and matted by the
selected matte engine (any registered one: BiRefNet, MediaPipe, a plugin), with backend fallback on
``unavailable``/``oom``. The light fringe is decontaminated **only where the matte is translucent** by estimating the
foreground colour from the inner subject, then alpha is choked by 1--2 px at 4K and lightly feathered: opaque edges remain
the filmed pixels. ``info``: ``engine``, ``backend``,
``coverage`` (subject share of the frame), ``bbox`` (``[x0, y0, x1, y1]`` px of alpha > 0.5, None when empty),
``face`` (``[x, y, w, h]`` px of the largest face found on the still by the first available ``face`` engine, else
None) and ``reason`` when there is no usable subject. Thumbnail callers may request ``skin_strength``: the skin
stage's deterministic frequency-separation retouch is then reused at a deliberately faint strength, followed by
blotch-scale Lab L*/a* evening that preserves the high-frequency band. Eyes, brows, lips and dark textured beard hair
are protected. These are ordinary pixel operations, never face synthesis.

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
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from ..contract import RushesError
from ..engines.matte import MatteReq, read_alpha
from ..engines.ports import BoundEngine, EngineCtx, EngineError
from ..picture.alpha import feather
from ..util import log

STILL_FPS = 25.0
CHOKE_PX_AT_2160P = 1.5  # a one-to-two-pixel erosion at 4K, scaled down with the still
FEATHER_PX_AT_2160P = 0.7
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
    return feather(out, max(0.35, px * FEATHER_PX_AT_2160P / CHOKE_PX_AT_2160P))


def decontaminate(rgb: np.ndarray, a: np.ndarray, band: float) -> np.ndarray:
    """Estimate foreground colour in the soft alpha band from the nearest inner subject and outside background.

    This is a compact multilevel foreground estimate: alpha >= .9 supplies local subject colour, alpha <= .01 supplies
    local background colour, and the compositing equation is inverted in between. The estimate is bounded around the
    inner colour before spill-weighted blending. Opaque pixels are byte-for-byte unchanged.
    """
    inner = a >= OPAQUE
    if not inner.any():
        inner = a >= 0.5
    if not inner.any():
        return rgb
    f = rgb.astype(np.float32)
    _distance, indices = ndi.distance_transform_edt(~inner, return_indices=True)
    foreground = f[indices[0], indices[1]]
    outside = a <= 0.01
    if outside.any():
        _distance, bg_indices = ndi.distance_transform_edt(~outside, return_indices=True)
        background = f[bg_indices[0], bg_indices[1]]
        aa = np.maximum(a[..., None], 0.12)
        unmixed = (f - (1.0 - a[..., None]) * background) / aa
        unmixed = np.clip(unmixed, foreground - 48.0, foreground + 48.0)
        estimate = 0.35 * unmixed + 0.65 * foreground
    else:
        estimate = foreground
    edge = (a > 0.005) & (a < OPAQUE)
    spill = np.sqrt(np.mean((f - foreground) ** 2, axis=2))
    weight = np.clip((OPAQUE - a) / 0.18, 0.0, 1.0) * np.clip((spill - 3.0) / 22.0, 0.0, 1.0) * edge
    # A tiny inner-neighbourhood blur avoids turning a soft hair edge into repeated nearest-neighbour blocks.
    estimate = ndi.gaussian_filter(estimate, (max(0.35, band / 16), max(0.35, band / 16), 0))
    return np.clip(f * (1 - weight[..., None]) + estimate * weight[..., None], 0, 255).astype(np.uint8)


def _face_skin_mask(shape: tuple[int, int], face: list[float], alpha: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Face skin prior with eyes, brows, lips, and detected dark high-frequency beard/stubble removed."""
    H, W = shape
    x, y, w, h = (float(v) for v in face)
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    d.ellipse((x + 0.08 * w, y + 0.08 * h, x + 0.92 * w, y + 0.96 * h), fill=255)
    d.ellipse((x + 0.12 * w, y + 0.25 * h, x + 0.48 * w, y + 0.48 * h), fill=0)
    d.ellipse((x + 0.52 * w, y + 0.25 * h, x + 0.88 * w, y + 0.48 * h), fill=0)
    d.ellipse((x + 0.10 * w, y + 0.14 * h, x + 0.49 * w, y + 0.36 * h), fill=0)
    d.ellipse((x + 0.51 * w, y + 0.14 * h, x + 0.90 * w, y + 0.36 * h), fill=0)
    d.ellipse((x + 0.25 * w, y + 0.64 * h, x + 0.75 * w, y + 0.88 * h), fill=0)
    out = np.asarray(m, np.float32) / 255.0
    luma = rgb.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    high = np.abs(luma - ndi.gaussian_filter(luma, max(0.7, 0.006 * w)))
    yy, _xx = np.mgrid[:H, :W]
    face_pixels = out > 0.5
    reference = float(np.median(luma[face_pixels])) if face_pixels.any() else float(np.median(luma))
    lower = yy >= y + 0.52 * h
    beard = face_pixels & lower & (luma < reference - max(7.0, 0.07 * reference)) & (high > 2.5)
    beard = ndi.binary_dilation(beard, iterations=max(1, round(0.012 * w)))
    out[beard] = 0.0
    out = ndi.gaussian_filter(out, max(0.6, 0.01 * w))
    return np.clip(out * alpha, 0.0, 1.0)


def even_skin_tone(rgb: np.ndarray, skin: np.ndarray, face_w: float, amount: float = 0.65) -> np.ndarray:
    """Pull blotch-scale Lab L*/a* deviations 60--70% toward the regional skin mean, preserving fine texture."""
    from ..picture.skin import _lab, _rgb  # noqa: PLC0415

    if not np.any(skin > 0) or amount <= 0:
        return np.asarray(rgb, np.uint8).copy()
    lab = _lab(np.asarray(rgb, np.float32) / 255.0)
    split = max(1.25, 0.006 * face_w)
    low = ndi.gaussian_filter(lab, (split, split, 0), mode="reflect")
    regional_sigma = float(np.clip(0.140 * face_w, 8.0, 25.0))
    weight = np.asarray(skin, np.float32)
    den = ndi.gaussian_filter(weight, regional_sigma, mode="reflect") + 1e-4
    corrected = lab.copy()
    for channel, limit in ((0, 20.0), (1, 24.0)):
        mean = ndi.gaussian_filter(low[..., channel] * weight, regional_sigma, mode="reflect") / den
        delta = np.clip(mean - low[..., channel], -limit, limit) * float(np.clip(amount, 0.0, 0.70))
        corrected[..., channel] += delta * weight
    return np.rint(np.clip(_rgb(corrected), 0, 1) * 255).astype(np.uint8)


def _face_oval_mask(shape: tuple[int, int], face: list[float], alpha: np.ndarray) -> np.ndarray:
    """Soft full-face mask for the grade/key; unlike the skin mask it includes eyes and lips but never shirt/background."""
    H, W = shape
    x, y, w, h = (float(v) for v in face)
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).ellipse((x + 0.02 * w, y - 0.06 * h, x + 0.98 * w, y + 1.02 * h), fill=255)
    out = ndi.gaussian_filter(np.asarray(m, np.float32) / 255.0, max(0.8, 0.018 * w))
    return np.clip(out * alpha, 0.0, 1.0)


def finish_subject(
    rgb: np.ndarray,
    alpha: np.ndarray,
    face: list[float] | None,
    skin_strength: float,
    accent: str | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Faint frequency separation plus stronger local tone evening, with a face-only colour/key."""
    out = np.asarray(rgb, np.uint8).copy()
    strength = float(np.clip(skin_strength, 0.0, THUMB_SKIN_MAX))
    skin_used = False
    skin = oval = None
    if face is not None and strength > 0:
        from ..picture.skin import _lab, _rgb, retouch  # noqa: PLC0415

        skin = _face_skin_mask(alpha.shape, face, alpha, out)
        oval = _face_oval_mask(alpha.shape, face, alpha)
        if skin.max() > 0:
            out = retouch(
                out,
                np.dstack([skin, 0.75 * skin]),
                max(1.0, float(face[2])),
                min(THUMB_SKIN_MAX, 1.15 * strength),
                0.35,
            )
            out = even_skin_tone(out, skin, max(1.0, float(face[2])), 0.65 * min(1.0, strength / 0.18))
            skin_used = True
    gain = 1.0
    if face is not None and oval is not None and oval.max() > 0:
        f = out.astype(np.float32) / 255.0
        weight = float(oval.sum())
        mean = float(((f @ np.array([0.2126, 0.7152, 0.0722])) * oval).sum() / max(weight, 1e-6))
        gain = float(np.clip(0.50 / max(mean, 1e-3), 0.97, 1.05))
        graded = np.clip((f - 0.5) * 1.02 + 0.5, 0, 1) * gain
        warm = _lab(np.clip(graded, 0, 1))
        warm[..., 2] += 0.6  # warmth in b*, without adding the redness the following a* pull removes
        graded = np.clip(_rgb(warm), 0, 1)
        # A soft, centred frontal key: no invented eye glint or face content, only a broad <= 4.5 % lift.
        x, y, w, h = (float(v) for v in face)
        yy, xx = np.mgrid[0 : alpha.shape[0], 0 : alpha.shape[1]].astype(np.float32)
        key = np.exp(-(((xx - (x + 0.5 * w)) / max(1.0, 0.72 * w)) ** 2 + ((yy - (y + 0.43 * h)) / max(1.0, 0.82 * h)) ** 2))
        graded = np.clip(graded * (1.0 + 0.045 * key[..., None]), 0, 1)
        f = f * (1 - oval[..., None]) + graded * oval[..., None]
        out = np.rint(f * 255).astype(np.uint8)
    return (
        out,
        alpha.astype(np.float32),
        {
            "skin_strength": round(strength, 3) if skin_used else 0.0,
            "skin_method": "frequency-separation-plus-local-lab-evening" if skin_used else "off",
            "tone_evening": "lab-L-a-local-65pct" if skin_used else "off",
            "redness": "local-lab-a-evening" if skin_used else "off",
            "warmth": "face-only-lab-b-plus-0.6" if skin_used else "off",
            "grade_gain": round(gain, 3),
            "relight": "soft-front-key-4.5pct" if skin_used else "off",
            "region": "face-only" if skin_used else "none",
            "protected": "eyes-brows-lips-dark-textured-beard" if skin_used else "none",
            "rim": "off",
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
    k = H / 2160.0
    clean = decontaminate(rgb, a, CORE_BAND_AT_1080P * (H / 1080.0))
    a = choke(a, CHOKE_PX_AT_2160P * k)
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
