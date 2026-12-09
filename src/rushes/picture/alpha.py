"""Temporal alpha filter, guided upsample and feather (numpy + scipy only).

Every matte engine's raw alpha goes through ``temporal_filter`` so static shots do not boil and moving
subjects do not lag; ``guided_upsample`` lifts a low-resolution matte onto the full-resolution luma without
letting the edge leave the 3x3 uncertainty band of the low-resolution matte.

Arrays: alpha float32 in [0, 1] shaped HxW; luma float32 in [0, 1] shaped HxW.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
from scipy import ndimage as ndi

__all__ = ["feather", "guided_upsample", "temporal_filter"]

_MOTION_BLUR = 9  # box size for the local frame-difference estimate
_W_MIN = 0.4  # weight of the new frame on perfectly still pixels
_W_GAIN = 8.0  # weight gained per unit of blurred luma difference


def _axis_weights(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Corner-aligned linear interpolation taps (same grid as ``scipy.ndimage.zoom`` order 1)."""
    if n_in == 1:
        return np.zeros(n_out, np.intp), np.zeros(n_out, np.intp), np.zeros(n_out, np.float32)
    pos = np.arange(n_out, dtype=np.float64) * ((n_in - 1) / max(n_out - 1, 1))
    i0 = np.minimum(np.floor(pos).astype(np.intp), n_in - 2)
    return i0, i0 + 1, (pos - i0).astype(np.float32)


def _resize(x: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Separable bilinear resize to ``shape`` (corner-aligned, deterministic)."""
    if x.shape == shape:
        return x
    r0, r1, rw = _axis_weights(x.shape[0], shape[0])
    c0, c1, cw = _axis_weights(x.shape[1], shape[1])
    x = np.asarray(x, dtype=np.float32)
    cols = np.take(x, c0, axis=1)  # columns first: the wide pass runs on the short image
    d = np.take(x, c1, axis=1)
    d -= cols
    d *= cw[None, :]
    cols += d  # (h, W)
    out = np.take(cols, r0, axis=0)
    d = np.take(cols, r1, axis=0)
    d -= out
    d *= rw[:, None]
    out += d
    return out


def _block_mean(x: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Downsample ``x`` to ``shape``: exact block mean for integer ratios, bilinear otherwise."""
    fh, fw = x.shape[0] // shape[0], x.shape[1] // shape[1]
    if fh >= 1 and fw >= 1 and x.shape == (shape[0] * fh, shape[1] * fw):
        acc = np.zeros(shape, np.float32)
        for i in range(fh):
            for j in range(fw):
                acc += x[i::fh, j::fw]
        acc /= np.float32(fh * fw)
        return acc
    return _resize(x, shape)


def _luma(guide: np.ndarray) -> np.ndarray:
    g = np.asarray(guide, dtype=np.float32)
    if g.ndim == 3:
        g = g[..., :3] @ np.array([0.299, 0.587, 0.114], dtype=np.float32) if g.shape[2] >= 3 else g[..., 0]
    return g.astype(np.float32, copy=False)


def guided_upsample(alpha_lo: np.ndarray, guide_hi: np.ndarray, r: int, eps: float) -> np.ndarray:
    """Fast guided filter (He and Sun): fit alpha = A*luma + b at low resolution, apply it at full resolution.

    The result is clamped between the 3x3-eroded and 3x3-dilated low-resolution matte (upsampled), so the edge
    can only move inside the matte's own uncertainty; dark hair on a dark background has no contrast to follow
    and an unbounded guided filter would smear it.
    """
    a = np.clip(np.asarray(alpha_lo, dtype=np.float32), 0.0, 1.0)
    g_hi = _luma(guide_hi)
    hi_shape = g_hi.shape
    lo_shape = a.shape
    g_lo = _block_mean(g_hi, lo_shape)

    size = 2 * int(r) + 1

    def box(x: np.ndarray) -> np.ndarray:
        return ndi.uniform_filter(x, size=size, mode="nearest")

    mi, mp = box(g_lo), box(a)
    cov = box(g_lo * a) - mi * mp
    var = box(g_lo * g_lo) - mi * mi
    coef = cov / (var + np.float32(eps))
    off = mp - coef * mi
    coef, off = box(coef), box(off)
    q = _resize(coef, hi_shape) * g_hi + _resize(off, hi_shape)
    lo = _resize(ndi.minimum_filter(a, size=3, mode="nearest"), hi_shape)
    hi = _resize(ndi.maximum_filter(a, size=3, mode="nearest"), hi_shape)
    return np.clip(q, lo, hi).astype(np.float32)


def temporal_filter(alphas: Iterable[np.ndarray], lumas: Iterable[np.ndarray], strength: float) -> Iterator[np.ndarray]:
    """Motion-adaptive EMA over a matte sequence (frames in order).

    Weight of the new frame is ``w = clip(0.4 + 8 d, 0.4, 1)`` with ``d`` the 9x9-blurred absolute luma
    difference to the previous frame, then scaled by ``strength``: ``w' = 1 - strength * (1 - w)``. Still
    pixels average over frames; moving ones follow the new frame. ``strength`` 0 passes the input through.
    """
    s = float(np.clip(strength, 0.0, 1.0))
    prev_a: np.ndarray | None = None
    prev_l: np.ndarray | None = None
    for a, l in zip(alphas, lumas):
        a = np.clip(np.asarray(a, dtype=np.float32), 0.0, 1.0)
        l = np.asarray(l, dtype=np.float32)
        if prev_a is None:
            out = a
        else:
            d = ndi.uniform_filter(np.abs(l - prev_l), size=_MOTION_BLUR, mode="nearest")
            w = np.clip(_W_MIN + _W_GAIN * d, _W_MIN, 1.0)
            w = 1.0 - s * (1.0 - w)
            out = np.clip(prev_a + w * (a - prev_a), 0.0, 1.0).astype(np.float32)
        prev_a, prev_l = out, l
        yield out


def feather(alpha: np.ndarray, px: float) -> np.ndarray:
    """Gaussian feather with sigma ``px`` pixels (0 or less leaves the matte untouched)."""
    a = np.clip(np.asarray(alpha, dtype=np.float32), 0.0, 1.0)
    if px <= 0:
        return a
    return np.clip(ndi.gaussian_filter(a, sigma=float(px), mode="nearest"), 0.0, 1.0).astype(np.float32)
