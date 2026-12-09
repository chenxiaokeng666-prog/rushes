"""Alpha refinement for coarse mattes: the soft band re-estimated from local colour statistics (numpy + scipy only).

A matte made at low resolution and upsampled (``matte/mediapipe``: 640 px wide, a 256 px model) has a wide soft band:
over plain background it keeps a little alpha next to the subject, and inside the subject's edge too little. The blur
composite then mixes in a foreground that is not there and leaves out-of-range pixels in the band (the
``bokeh_band_range`` gate). `refine` re-estimates every band pixel (``BAND_LO < a < BAND_HI``) from the frame:

1. **Local colours.** The mean colour of sure subject (``a >= BAND_HI``) and of sure background (``a <= BAND_LO``)
   around each pixel, at half resolution, in a box of ``radius`` px (16 at 1920 wide), widened twice and four times
   where the box holds none of one side.
2. **Projection.** The compositing equation ``I = a F + (1 - a) B`` solved for ``a`` along ``F - B``:
   ``a = clip(((I - B) . (F - B)) / |F - B|^2, 0, 1)``.
3. **Trust.** Where ``F`` and ``B`` are alike (squared distance below ``SEPARATION``) colour cannot tell them apart:
   the result fades back to the matte's own alpha, fully so where both colours are equal or one side is missing.
4. **Stray blobs.** A band pixel with sure background but no sure subject within the widest box (``4 * radius``)
   is not on the subject's edge: a coarse matte's soft blob on a nearby object (a globe beside an outstretched hand).
   It becomes background (``FAR_IS_BACKGROUND``).

Only band pixels change: alpha 1 stays exactly 1 (the bokeh splice keeps those samples bit-exact) and alpha at or
below ``BAND_LO`` stays as it was. Deterministic (no randomness, fixed box filters). Arrays: frame uint8 RGB (H, W, 3);
alpha float32 in [0, 1] (H, W).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

__all__ = ["BAND_HI", "BAND_LO", "METHODS", "refine"]

METHODS = ("colour",)  # the refinement methods `refine` knows ("off" leaves the alpha alone)
BAND_LO, BAND_HI = 0.02, 0.98  # sure background at or below, sure subject at or above
RADIUS_AT_1080P = 16  # box radius of the local colour means, px at 1920 wide
SEPARATION = 0.02  # squared RGB distance (0..1 units) between F and B at which the projection is fully trusted
FAR_IS_BACKGROUND = True  # band pixels with no sure subject within the widest box become background
_WIDEN = (1, 2, 4)  # box radius multiples tried where a side has no sure pixel


def _bbox(mask: np.ndarray, pad: int) -> tuple[slice, slice] | None:
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    H, W = mask.shape
    return (
        slice(max(0, int(ys.min()) - pad), min(H, int(ys.max()) + pad + 1)),
        slice(max(0, int(xs.min()) - pad), min(W, int(xs.max()) + pad + 1)),
    )


def _half(x: np.ndarray) -> np.ndarray:
    """2x2 block mean (odd last row / column dropped)."""
    h, w = x.shape[0] // 2 * 2, x.shape[1] // 2 * 2
    x = x[:h, :w]
    return np.float32(0.25) * (x[0::2, 0::2] + x[1::2, 0::2] + x[0::2, 1::2] + x[1::2, 1::2])


def _box(x: np.ndarray, r: int) -> np.ndarray:
    size = (2 * r + 1, 2 * r + 1) + (1,) * (x.ndim - 2)
    return ndi.uniform_filter(x, size, mode="nearest")


def _local_means(img: np.ndarray, sure: np.ndarray, r: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean colour of the ``sure`` pixels around each pixel (box radius ``r``, widened where it holds none) and whether
    one was found."""
    mean = np.zeros_like(img)
    found = np.zeros(sure.shape, bool)
    w = sure.astype(np.float32)
    wimg = img * w[..., None]
    for k in _WIDEN:
        cnt = _box(w, r * k)
        new = ~found & (cnt > 1e-3)
        if new.any():
            mean[new] = _box(wimg, r * k)[new] / cnt[new][..., None]
            found |= new
        if found.all():
            break
    return mean, found


def refine(frame: np.ndarray, alpha: np.ndarray, method: str = "colour", radius: int | None = None) -> np.ndarray:
    """``alpha`` with its soft band re-estimated against ``frame`` (see the module notes); ``"off"`` returns a copy."""
    a = np.asarray(alpha, np.float32)
    if method == "off":
        return a.copy()
    if method not in METHODS:
        raise ValueError(f"unknown refine method {method!r}; one of off, {', '.join(METHODS)}")
    H, W = a.shape
    band = (a > BAND_LO) & (a < BAND_HI)
    r = radius or max(4, round(RADIUS_AT_1080P * W / 1920))
    box = _bbox(band, max(_WIDEN) * r)
    if box is None:
        return a.copy()
    I = np.asarray(frame, np.float32)[box] * np.float32(1 / 255)
    ac, bc = a[box], band[box]
    rh = max(2, r // 2)
    Ih, ah = _half(I), _half(ac)
    if Ih.size == 0:
        return a.copy()
    F, f_ok = _local_means(Ih, ah >= BAND_HI, rh)
    B, b_ok = _local_means(Ih, ah <= BAND_LO, rh)
    ys, xs = np.nonzero(bc)
    hy, hx = np.minimum(ys // 2, Ih.shape[0] - 1), np.minimum(xs // 2, Ih.shape[1] - 1)
    f, b, i = F[hy, hx], B[hy, hx], I[ys, xs]
    d = f - b
    n2 = (d * d).sum(-1)
    est = np.clip(((i - b) * d).sum(-1) / np.maximum(n2, 1e-6), 0.0, 1.0)
    fo, bo = f_ok[hy, hx], b_ok[hy, hx]
    trust = np.clip(n2 / SEPARATION, 0.0, 1.0) * (fo & bo)
    old = ac[ys, xs]
    q = trust * est + (1.0 - trust) * old
    if FAR_IS_BACKGROUND:
        q = np.where(bo & ~fo, 0.0, q)  # no sure subject within the widest box: a stray blob, not the subject's edge
    out = a.copy()
    sub = out[box]
    sub[ys, xs] = q.astype(np.float32)
    return out
