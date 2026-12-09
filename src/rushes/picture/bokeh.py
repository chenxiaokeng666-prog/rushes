"""Layered lens blur, subject composite with edge decontamination, camera grain (DESIGN 10.8, ADR 0009).

- `defocus`: relative disparity (near = large, any scale) -> per-pixel defocus in [0, 1] behind the focus plane (the
  subject's median disparity) plus a mask of objects clearly *in front of* the subject (``keep_sharp``), which stay
  sharp. For a thin lens focused on the subject the blur disc's diameter is linear in disparity, so
  ``defocus = FLOOR + (1 - FLOOR) * behind ** COC_EXP`` with ``behind = (d_focus - d) / (d_focus - d_far)``; the floor
  softens the wall right behind the subject too.
- `layered_blur`: the clean plate blurred in **linear light** with anti-aliased **disc** kernels (an aperture's
  out-of-focus image, so a bright point becomes a disc, not a smudge): one blur per layer radius (``layers`` radii
  between 0 and ``max_coc_px``, plus the sharp level), each pixel interpolated between the two radii around its own
  circle of confusion. No highlight is lifted (no bloom): on real footage any lift glowed along window bars and over
  dark objects in front of bright walls, and a clipped window must stay as bright as it was, not brighter.
- `composite`: the subject over the blurred plate. On the soft edge (0 < alpha < 1) the camera saw
  ``I = a F + (1 - a) B_old``; the background-replacement identity ``out = I + (1 - a)(B_new - B_old)`` gives
  ``a F + (1 - a) B_new`` with no division by alpha, so no old background stays in hair as a rim (Smith and Blinn
  1996). Where alpha is 1 the frame is returned exactly.
- `grain_sigma`: the camera's noise (robust MAD of a fine high-pass over flat background), re-added where the blur
  removed it so the background does not look plastic next to a noisy face.

Arrays: RGB float32 in [0, 1] unless stated. numpy and scipy only.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy import signal

from .skin import luma

__all__ = ["composite", "defocus", "disc_kernel", "grain_sigma", "layered_blur", "sharpen_face"]

GAMMA = 2.2  # sRGB-like transfer to linear light and back
FLOOR = 0.3  # defocus of the background right behind the focus plane (a share of the largest disc)
COC_EXP = 0.8
NEAR_RAMP = 0.1  # the near mask ramps from 0 to 1 over this share of the subject-to-far disparity span
BAND_MIN = 0.02  # alpha below this is background for the composite (the plate's hole uses the same level)
FOCUS_EMA = 0.8  # weight of the previous frame's focus disparity (no focus breathing)
MIN_PX = 64  # pixels needed to measure the focus or the far plane


def disc_kernel(r: float) -> np.ndarray:
    """Anti-aliased flat disc of radius ``r`` px, summing to 1 (``r`` <= 0: the identity)."""
    if r <= 0:
        return np.ones((1, 1), np.float32)
    R = int(np.ceil(r)) + 1
    y, x = np.mgrid[-R : R + 1, -R : R + 1].astype(np.float32)
    k = np.clip(r + 0.5 - np.sqrt(x * x + y * y), 0.0, 1.0)
    return (k / k.sum()).astype(np.float32)


def _blur(img: np.ndarray, r: float) -> np.ndarray:
    if r <= 0:
        return img
    k = disc_kernel(r)
    p = k.shape[0] // 2
    pad = np.pad(img, ((p, p), (p, p), (0, 0)), mode="reflect" if min(img.shape[:2]) > p else "edge")
    return signal.fftconvolve(pad, k[..., None], mode="valid", axes=(0, 1)).astype(np.float32)


def layered_blur(plate: np.ndarray, depth: np.ndarray | None, max_coc_px: float, layers: int = 3) -> np.ndarray:
    """The plate (H, W, 3, [0, 1]) as a lens would blur it.

    ``depth``: per-pixel defocus in [0, 1] (`defocus`: 0 = in focus, 1 = the farthest background), or None for a flat
    plate (everything at ``max_coc_px``). ``max_coc_px`` is the largest disc's **radius** in pixels of ``plate``."""
    plate = np.asarray(plate, np.float32)
    if max_coc_px <= 0.25:
        return plate.copy()
    lin = np.clip(plate, 0.0, 1.0) ** GAMMA
    frac = np.ones(plate.shape[:2], np.float32) if depth is None else np.clip(np.asarray(depth, np.float32), 0.0, 1.0)
    if depth is None:
        acc = _blur(lin, max_coc_px)
    else:
        n = max(1, int(layers))
        levels = np.linspace(0.0, 1.0, n + 1)  # 0 = the sharp level
        pos = frac * n  # fractional index into levels
        acc = np.zeros_like(lin)
        for i, lv in enumerate(levels):
            w = np.clip(1.0 - np.abs(pos - i), 0.0, 1.0)
            if not (w > 0).any():
                continue
            acc += _blur(lin, float(lv) * max_coc_px) * w[..., None]
    return (np.clip(acc, 0.0, 1.0) ** (1.0 / GAMMA)).astype(np.float32)


def defocus(
    disparity: np.ndarray, alpha: np.ndarray, keep_sharp: float, focus: float | None = None
) -> tuple[np.ndarray, np.ndarray, float]:
    """``(defocus, near, focus)`` from a relative disparity map and the subject's alpha (same size).

    ``focus``: the previous frame's focus disparity (smoothed with `FOCUS_EMA`) or None. ``near`` (0..1) marks what is
    nearer than the subject by more than ``keep_sharp`` of the subject-to-far span: kept sharp, defocus 0."""
    d = np.asarray(disparity, np.float32)
    a = np.asarray(alpha, np.float32)
    fg, bg = a > 0.9, a < 0.05
    here = float(np.median(d[fg])) if fg.sum() >= MIN_PX else (focus if focus is not None else float(np.percentile(d, 90)))
    f = here if focus is None else FOCUS_EMA * focus + (1.0 - FOCUS_EMA) * here
    far = float(np.percentile(d[bg], 3)) if bg.sum() >= MIN_PX else float(d.min())
    span = max(f - far, 1e-3)
    behind = np.clip((f - d) / span, 0.0, 1.0)
    near = np.clip(((d - f) / span - float(keep_sharp)) / NEAR_RAMP, 0.0, 1.0)
    t = (FLOOR + (1.0 - FLOOR) * behind**COC_EXP) * (1.0 - near)
    return t.astype(np.float32), near.astype(np.float32), f


def composite(frame: np.ndarray, alpha: np.ndarray, blurred: np.ndarray, plate_fill: np.ndarray) -> np.ndarray:
    """The subject over the blurred background with edge decontamination (float, same units as the inputs).

    ``plate_fill`` is the old background under the edge (the clean plate before the blur). Alpha 1 -> ``frame``
    exactly; alpha below `BAND_MIN` -> ``blurred`` (a matte's faint floor is noise, and the identity there would only
    add back the frame's own background detail, ``frame - plate_fill``: a sharp ghost of whatever is behind);
    between: ``frame + (1 - a)(blurred - plate_fill)``."""
    I = np.asarray(frame, np.float32)
    a = np.asarray(alpha, np.float32)[..., None]
    out = I + (1.0 - a) * (np.asarray(blurred, np.float32) - np.asarray(plate_fill, np.float32))
    out = np.where(a < BAND_MIN, blurred, out)
    return np.where(a >= 1.0, I, out).astype(np.float32)


def _hp_gain(sigma: float = 1.0) -> float:
    """Standard deviation of white noise after the ``x - Gaussian(x, sigma)`` high-pass, per unit of input."""
    imp = np.zeros((21, 21), np.float64)
    imp[10, 10] = 1.0
    return float(np.sqrt(((imp - ndi.gaussian_filter(imp, sigma)) ** 2).sum()))


_HP_GAIN = _hp_gain()


def grain_sigma(frame: np.ndarray, alpha: np.ndarray, prev: np.ndarray | None = None) -> float:
    """The camera's luma noise in 8-bit levels, measured on background (alpha < 0.05); 0.0 when fewer than 1000 such
    pixels exist (no grain is added then).

    Spatially: the robust MAD of a fine high-pass over the quietest 40 % of the background, scaled by the high-pass's
    gain on white noise. Fine background texture (a patterned wall) reads as noise there, so with ``prev`` (the frame
    before, same camera position) the temporal estimate is taken too, ``MAD(frame - prev) / sqrt(2)``, which texture
    does not affect, and the smaller of the two is returned (motion only raises the temporal one).

    ``frame``/``prev``: RGB uint8, uint16, or float in 0..255."""

    def y_of(f: np.ndarray) -> np.ndarray:
        f = np.asarray(f)
        return luma(f) if f.dtype in (np.uint8, np.uint16) else luma(np.asarray(f, np.float32))

    def mad(v: np.ndarray) -> float:
        return 1.4826 * float(np.median(np.abs(v - np.median(v))))

    y = y_of(frame)
    bg = np.asarray(alpha, np.float32) < 0.05
    if bg.sum() < 1000:
        return 0.0
    hp = y - ndi.gaussian_filter(y, 1.0)
    act = ndi.uniform_filter(np.abs(hp), 15)
    flat = bg & (act <= np.percentile(act[bg], 40))
    v = hp[flat]
    if v.size < 1000:
        return 0.0
    sigma = mad(v) / _HP_GAIN
    if prev is not None:
        sigma = min(sigma, mad((y - y_of(prev))[bg]) / float(np.sqrt(2.0)))
    return round(sigma, 4)


def sharpen_face(rgb: np.ndarray, mask: np.ndarray, amount: float) -> np.ndarray:
    """A very gentle unsharp mask inside ``mask`` (0..1, feathered): fine detail only (sigma 0.08 % of the width,
    at least 0.6 px), each change clipped to 12 levels so strong edges get no halo. Never a model (ADR 0010)."""
    if amount <= 0 or not (mask > 0).any():
        return rgb
    sigma = max(0.6, 0.0008 * rgb.shape[1])
    det = rgb - ndi.gaussian_filter(rgb, (sigma, sigma, 0))
    det = np.clip(det, -12.0 / 255, 12.0 / 255)
    return np.clip(rgb + float(amount) * mask[..., None] * det, 0.0, 1.0).astype(np.float32)
