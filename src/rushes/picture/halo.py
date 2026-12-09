"""Halo score: how much of the source background a matte's edge band lets through (DESIGN 10.6, 10.8, 13).

Definition (the one the benchmark reports and the bokeh halo gate reads). ``on`` = alpha >= 0.5; the *edge band* is
the ring within ``k`` px of that contour (``k`` = 4 px at 1920 wide, at least 2); *inside* is ``on`` eroded by ``2k``
and *outside* is everything beyond ``2k`` px of ``on`` (so a halo up to ``2k`` wide does not contaminate the
references). At each band pixel the local inside and outside luminance (``Yi``, ``Yo``: mean source luma of the
inside / outside pixels in a window of ``2 * 6k + 1`` px) give the source's *luminance step* ``s = |Yi - Yo|``. A matte whose alpha follows the true edge reproduces the
source in the band, ``Y = a * Yi + (1 - a) * Yo``; a matte that is too wide (a halo of background) or too tight keeps
or drops source pixels that do not match their alpha. The score is the mean over band pixels with ``s >= MIN_STEP``
of ``min(1, |Y - (a * Yi + (1 - a) * Yo)| / s)``: 0 = the alpha blends the source exactly, 1 = the band is as wrong as
a step can be. ``None`` when no band pixel has both references and a visible step (no edge, or a flat background).

Arrays: alpha and luma float32 HxW in [0, 1]. numpy + scipy only.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

__all__ = ["BAND_PX_AT_1080P", "MIN_STEP", "halo_deviations", "halo_score"]

BAND_PX_AT_1080P = 4  # half width of the edge band at 1920 px wide
MIN_STEP = 0.05  # luma steps below this (on 0..1) are noise, not an edge


def _local_mean(luma: np.ndarray, mask: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean of ``luma`` over ``mask`` pixels in a ``size`` window, and the share of the window that is ``mask``."""
    m = mask.astype(np.float32)
    share = ndi.uniform_filter(m, size, mode="nearest")
    total = ndi.uniform_filter(luma * m, size, mode="nearest")
    return total / np.maximum(share, 1e-6), share


def halo_score(alpha: np.ndarray, luma: np.ndarray, min_step: float = MIN_STEP) -> float | None:
    """The halo score of one frame (see the module docstring); ``None`` when there is nothing to measure."""
    dev = halo_deviations(alpha, luma, min_step)
    return None if dev is None else float(dev.mean())


def halo_deviations(alpha: np.ndarray, luma: np.ndarray, min_step: float = MIN_STEP) -> np.ndarray | None:
    """The per-pixel deviations ``min(1, |Y - expect| / step)`` the halo score averages (1-D, band pixels with both
    references and a visible step); ``None`` when there is nothing to measure. Its high percentiles catch a short,
    strong rim that the mean dilutes."""
    alpha = np.asarray(alpha, np.float32)
    luma = np.asarray(luma, np.float32)
    on = alpha >= 0.5
    if not on.any() or on.all():
        return None
    k = max(2, round(BAND_PX_AT_1080P * alpha.shape[1] / 1920))
    r = 6 * k  # radius of the reference window
    st = ndi.generate_binary_structure(2, 2)
    band = ndi.binary_dilation(on, st, iterations=k) & ~ndi.binary_erosion(on, st, iterations=k, border_value=1)
    yi, si = _local_mean(luma, ndi.binary_erosion(on, st, iterations=2 * k, border_value=1), 2 * r + 1)
    yo, so = _local_mean(luma, ~ndi.binary_dilation(on, st, iterations=2 * k), 2 * r + 1)
    step = np.abs(yi - yo)
    ok = band & (si > 0.02) & (so > 0.02) & (step >= min_step)
    if not ok.any():
        return None
    expect = alpha * yi + (1.0 - alpha) * yo
    return np.minimum(1.0, np.abs(luma - expect)[ok] / step[ok])
