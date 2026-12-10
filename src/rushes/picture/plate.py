"""Clean plate: the background of a shot with the subject taken out (DESIGN 10.8, ADR 0009).

Blurring a frame that still holds the subject smears the subject's colours into the background around it (the glow
round every segmentation blur). The bokeh stage therefore blurs a **plate** that never contains the subject:

- `clean_plate`: one plate per shot from sampled frames and their alphas. Each pixel is the **temporal median** of the
  frames on which it was background (outside the subject's *hole*: alpha above `HOLE_ALPHA`, grown by `grow_px`), so
  wherever the subject moved, the real background behind it comes back; pixels the subject never uncovered are filled
  by **push-pull** (pyramid) interpolation from the background around them (Gortler et al. 1996).
- `fill_background`: the background of one frame: the frame itself outside the hole, the clean plate inside it (or a
  push-pull fill of the frame's own background when there is no plate, e.g. a moving camera), blended over a soft seam.

Arrays: float32 frames (H, W, C) in any one unit, alphas float (H, W) in [0, 1]. numpy, scipy and Pillow only.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from scipy import ndimage as ndi

__all__ = ["HOLE_ALPHA", "clean_plate", "edge_background", "fill_background", "grow_for", "hole_mask", "push_pull", "resize"]

HOLE_ALPHA = 0.02  # alpha above this is subject (its colour would show in the plate)
GROW_SHARE = 0.004  # the hole grows by this share of the frame width (4 px at 960 wide), at least 2 px


def grow_for(width: int) -> int:
    return max(2, round(GROW_SHARE * width))


def resize(a: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Bilinear resize of a float (H, W) or (H, W, C) array to ``size`` (w, h); area-weighted when shrinking."""
    from PIL import Image  # noqa: PLC0415

    a = np.asarray(a, np.float32)
    if (a.shape[1], a.shape[0]) == tuple(size):
        return a.copy()
    if a.ndim == 2:
        return np.asarray(Image.fromarray(a, "F").resize(size, Image.BILINEAR), np.float32)
    return np.dstack([resize(a[..., c], size) for c in range(a.shape[2])])


def hole_mask(alpha: np.ndarray, grow_px: int) -> np.ndarray:
    """Where the subject is or may bleed: alpha > `HOLE_ALPHA`, grown by ``grow_px`` (a round dilation)."""
    on = np.asarray(alpha) > HOLE_ALPHA
    if not on.any() or grow_px <= 0:
        return on
    return ndi.distance_transform_edt(~on) <= grow_px


def _down(a: np.ndarray) -> np.ndarray:
    h, w = a.shape[:2]
    ph, pw = h + (h & 1), w + (w & 1)
    if (ph, pw) != (h, w):
        pad = ((0, ph - h), (0, pw - w)) + ((0, 0),) * (a.ndim - 2)
        a = np.pad(a, pad, mode="edge")
    return a.reshape(ph // 2, 2, pw // 2, 2, *a.shape[2:]).mean(axis=(1, 3))


def push_pull(img: np.ndarray, weight: np.ndarray, levels: int = 12, confidence: float = 4.0) -> np.ndarray:
    """Fill pixels of ``img`` (H, W, C) whose ``weight`` (H, W, 0..1) is low from the weighted ones around them.

    Pull: halve the weighted image and the weights level by level; push: from the coarsest level back up, each level
    keeps its own normalised colour where it is confident (weight * ``confidence`` >= 1) and blends toward the
    upsampled coarser fill below that (``confidence = 1``: a pixel's own colour counts exactly by its weight). Pixels with weight 1 come back unchanged; with no weight anywhere the image is returned as it is."""
    img = np.asarray(img, np.float32)
    w = np.clip(np.asarray(weight, np.float32), 0.0, 1.0)
    if not (w > 0).any():
        return img.copy()
    pyr: list[tuple[np.ndarray, np.ndarray]] = []
    cur_i, cur_w = img * w[..., None], w
    for _ in range(levels):
        pyr.append((cur_i, cur_w))
        if min(cur_w.shape) <= 2 or (cur_w > 0).all():
            break
        cur_i, cur_w = _down(cur_i), _down(cur_w)
    fill = None
    for i_l, w_l in reversed(pyr):
        own = i_l / np.maximum(w_l, 1e-8)[..., None]
        if fill is None:
            fill = np.where((w_l > 0)[..., None], own, own[w_l > 0].mean(0) if (w_l > 0).any() else 0.0)
            continue
        up = resize(fill, (w_l.shape[1], w_l.shape[0]))
        a = np.clip(w_l * confidence, 0.0, 1.0)[..., None]
        fill = a * own + (1.0 - a) * up
    assert fill is not None
    out = np.where((w >= 1.0)[..., None], img, fill)
    return out.astype(np.float32)


def clean_plate(frames: Iterable[np.ndarray], alphas: Iterable[np.ndarray], grow_px: int | None = None) -> np.ndarray:
    """The shot's background without the subject (H, W, C), from frames and their alphas (same size).

    Temporal median where the subject moved (each pixel over the frames on which it was outside the subject's hole;
    with four or more frames a pixel needs two such frames, so one bad matte frame cannot place the subject in the
    plate), push-pull fill where the subject never left."""
    F = np.stack([np.asarray(f, np.float32) for f in frames])
    A = [np.asarray(a, np.float32) for a in alphas]
    if len(A) != len(F) or not len(F):
        raise ValueError(f"clean_plate needs as many alphas as frames ({len(A)} vs {len(F)}), at least one")
    grow = grow_for(F.shape[2]) if grow_px is None else int(grow_px)
    holes = np.stack([hole_mask(a, grow) for a in A])
    seen = (~holes).sum(0)
    need = 2 if len(F) >= 4 else 1
    # a pixel never seen keeps its own values (no all-NaN column, so no warning: stages overlap, ADR 0020, and the
    # process-wide warning filters are never swapped); it is not valid below and is filled by push-pull
    hide = holes & (seen > 0)[None]
    med = np.nanmedian(np.where(hide[..., None], np.nan, F), axis=0)
    valid = seen >= need
    med = np.where(valid[..., None], med, 0.0).astype(np.float32)
    return push_pull(med, valid.astype(np.float32))


def fill_background(
    frame: np.ndarray, alpha: np.ndarray, plate: np.ndarray | None = None, grow_px: int | None = None
) -> np.ndarray:
    """One frame's background (H, W, C): the frame outside the subject's hole, ``plate`` inside it (or a push-pull
    fill from the frame's own background without a plate), over a soft seam just outside the hole."""
    frame = np.asarray(frame, np.float32)
    grow = grow_for(frame.shape[1]) if grow_px is None else int(grow_px)
    hole = hole_mask(alpha, grow)
    if not hole.any():
        return frame.copy()
    keep = 1.0 - ndi.gaussian_filter(hole.astype(np.float32), max(1.0, grow / 2.0))
    keep = np.clip(keep, 0.0, 1.0) * ~hole
    fill = plate if plate is not None else push_pull(frame, keep**2)
    k = keep[..., None]
    return (k * frame + (1.0 - k) * np.asarray(fill, np.float32)).astype(np.float32)


def edge_background(frame: np.ndarray, alpha: np.ndarray, fallback: np.ndarray, pad: int = 64, own: bool = True) -> np.ndarray:
    """The old background under the subject's soft edge, from the frame itself, at full resolution: a push-pull fill
    over the bounding box of the soft band (``HOLE_ALPHA <= a < 1``) plus ``pad``, every pixel weighted continuously
    by ``(1 - a) ** 4`` (no erosion, no threshold: a dark chair back right behind a shoulder is kept, and a pixel's
    own colour counts exactly by its weight); ``fallback`` everywhere else. ``own=False`` leaves the band's own
    pixels out (weight 0), which gives the background *around* the edge: the reference `refine_alpha` checks a band
    pixel against."""
    a = np.asarray(alpha, np.float32)
    band = (a >= HOLE_ALPHA) & (a < 1.0)
    out = np.array(fallback, np.float32, copy=True)
    if not band.any():
        return out
    ys, xs = np.nonzero(band)
    H, W = a.shape
    y0, y1 = max(0, int(ys.min()) - pad), min(H, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(W, int(xs.max()) + pad + 1)
    ac = a[y0:y1, x0:x1]
    w = (1.0 - ac) ** 4
    if not own:
        w = np.where(ac >= HOLE_ALPHA, 0.0, w).astype(np.float32)
    if not (w > 0).any():
        return out
    out[y0:y1, x0:x1] = push_pull(np.asarray(frame, np.float32)[y0:y1, x0:x1], w, confidence=1.0)
    return out
