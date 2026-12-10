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
  ``I = a F + (1 - a) B_old``; the premultiplied foreground is ``a F = I - (1 - a) B_old``, which a physical pixel
  keeps in ``[0, a]``, so it is clamped there (a wrong ``B_old`` then cannot push the result below black or above
  white), and ``out = aF + (1 - a) B_new``: no division by alpha, no old background left in hair as a rim (Smith and
  Blinn 1996). The band fades in with ``smoothstep(0.02, 0.10, a)`` over the plain blurred background (a matte's
  faint floor is background; no hard iso-contour). Where alpha is 1 the frame is returned exactly.
- `refine_alpha`: the matte's soft band realigned to the frame (a guided filter guided by the frame's luma) and
  checked for consistency: a band pixel that lies outside every background estimate by more than a tolerance cannot
  be mostly background, so its alpha is raised to the least value that explains it.
- `edge_composite`: refine, estimate ``B_old`` (full-resolution push-pull weighted by ``(1 - a) ** 4``), composite.
- `band_range`: the ``bokeh_band_range`` measurement: band pixels whose output lies outside the local range of the
  subject's and the blurred background's luma (a dark rim, a bright notch) or that were clipped.
- `grain_sigma`: the camera's noise (robust MAD of a fine high-pass over flat background), re-added where the blur
  removed it so the background does not look plastic next to a noisy face.

Arrays: RGB float32 in [0, 1] unless stated. numpy and scipy only.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import ndimage as ndi
from scipy import signal

from .skin import luma

__all__ = [
    "band_range",
    "band_range_luma",
    "composite",
    "composite_yuv",
    "composite_yuv_backgrounds",
    "defocus",
    "disc_kernel",
    "edge_composite",
    "edge_composite_reference",
    "grain_sigma",
    "grain_sigma_luma",
    "guided_filter",
    "layered_blur",
    "refine_alpha",
    "sharpen_face",
]

GAMMA = 2.2  # sRGB-like transfer to linear light and back
FLOOR = 0.3  # defocus of the background right behind the focus plane (a share of the largest disc)
COC_EXP = 0.8
NEAR_RAMP = 0.1  # the near mask ramps from 0 to 1 over this share of the subject-to-far disparity span
EDGE_LO, EDGE_HI = 0.02, 0.10  # the composite's band fades in over this alpha range (smoothstep)
CLAMP_TOL = 0.05  # refine_alpha: how far outside every background estimate a band pixel may lie (0..1, per channel)
GUIDE_EPS = 1e-3  # guided filter regulariser (luma variance units)
RANGE_TOL = 0.05  # band_range: allowed excess over the local [min, max] luma
REC709 = np.array([0.2126, 0.7152, 0.0722], np.float32)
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


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def composite(frame: np.ndarray, alpha: np.ndarray, blurred: np.ndarray, plate_fill: np.ndarray) -> np.ndarray:
    """The subject over the blurred background with edge decontamination (float, same units as the inputs).

    ``plate_fill`` is the old background under the edge. Alpha 1 -> ``frame`` exactly; elsewhere
    ``aF = clip(I - (1 - a) plate_fill, 0, a)`` and ``aF + (1 - a) blurred``, faded in over ``blurred`` by
    ``smoothstep(EDGE_LO, EDGE_HI, a)``. Bounded: every result lies between ``(1 - a) blurred`` and
    ``a + (1 - a) blurred``."""
    I = np.asarray(frame, np.float32)
    a = np.asarray(alpha, np.float32)[..., None]
    b_new = np.asarray(blurred, np.float32)
    fg = np.clip(I - (1.0 - a) * np.asarray(plate_fill, np.float32), 0.0, a)
    s = _smoothstep(EDGE_LO, EDGE_HI, a)
    out = s * (fg + (1.0 - a) * b_new) + (1.0 - s) * b_new
    return np.where(a >= 1.0, I, out).astype(np.float32)


def composite_yuv(
    base: tuple[np.ndarray, np.ndarray, np.ndarray],
    alpha: np.ndarray,
    blurred: np.ndarray,
    plate_fill: np.ndarray,
    size: tuple[int, int],
    matrix: str,
    rng: str,
    lay,  # noqa: ANN001
    keep: np.ndarray | None = None,
    return_background: bool = False,
    return_clipped: bool = False,
    backgrounds=None,  # noqa: ANN001
):  # noqa: ANN201
    """Fast bokeh/3 composite in the base's stored YUV planes.

    ``blurred`` and ``plate_fill`` are the low-resolution RGB backgrounds.  Their conversion matrix and bilinear
    expansion commute, so they are converted directly to full-size planes.  On the soft matte band, the unclipped
    edge-decontamination equation is linear and commutes with RGB -> YUV too: ``base + (1-a) * (new-old)``.  The same
    smoothstep as `composite` fades it over the new background.  The caller splices hard subject samples afterwards.

    The bokeh/2 per-channel RGB foreground clamp and full-resolution alpha refinement do not commute with YUV.  They
    are deliberately omitted here; this is bounded against `edge_composite_reference` by the bokeh equivalence test.
    """
    from .yuv import _resize, plane_bounds  # noqa: PLC0415

    new, old = backgrounds or composite_yuv_backgrounds(blurred, plate_fill, size, matrix, rng, lay)
    a = np.asarray(alpha, np.float32)
    out = []
    clipped_full = np.zeros(a.shape, bool)
    for i, (src, bn, bo) in enumerate(zip(base, new, old)):
        shape = (src.shape[1], src.shape[0])
        ap = a if a.shape == src.shape else _resize(a, shape, area=True)
        band = (ap >= EDGE_LO) & (ap < 1.0)
        lo, hi = plane_bounds(lay, rng, i)
        dst = np.clip(bn, lo, hi).astype(lay.dtype, copy=True)
        if band.any():
            av = ap[band]
            physical = src[band].astype(np.float32) + (1.0 - av) * (bn[band].astype(np.float32) - bo[band].astype(np.float32))
            s = _smoothstep(EDGE_LO, EDGE_HI, av)
            values = s * physical + (1.0 - s) * bn[band]
            clipped = (values < lo) | (values > hi)
            dst[band] = np.clip(np.rint(values), lo, hi).astype(lay.dtype)
            plane_clipped = np.zeros(src.shape, bool)
            plane_clipped[band] = clipped
            if i:
                plane_clipped = np.repeat(np.repeat(plane_clipped, 1 << lay.sy, axis=0), 1 << lay.sx, axis=1)
                plane_clipped = plane_clipped[: a.shape[0], : a.shape[1]]
            clipped_full |= plane_clipped
        if keep is not None:
            kept = np.asarray(keep, bool)
            if i:
                by, bx = 1 << lay.sy, 1 << lay.sx
                h, w = kept.shape
                ph, pw = -(-h // by) * by, -(-w // bx) * bx
                if (ph, pw) != (h, w):
                    kept = np.pad(kept, ((0, ph - h), (0, pw - w)), mode="edge")
                kept = kept.reshape(ph // by, by, pw // bx, bx).any((1, 3))
            dst[kept] = src[kept]
        out.append(dst)
    planes = (out[0], out[1], out[2])
    if return_background and return_clipped:
        return planes, new, clipped_full
    if return_background:
        return planes, new
    if return_clipped:
        return planes, clipped_full
    return planes


def composite_yuv_backgrounds(
    blurred: np.ndarray,
    plate_fill: np.ndarray,
    size: tuple[int, int],
    matrix: str,
    rng: str,
    lay,  # noqa: ANN001
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Prepare bokeh/3's expanded new/old YUV backgrounds once when a static plate is shared by a piece."""
    from .yuv import rgb_to_yuv_resized  # noqa: PLC0415

    return rgb_to_yuv_resized(blurred, size, matrix, rng, lay), rgb_to_yuv_resized(plate_fill, size, matrix, rng, lay)


def _box(x: np.ndarray, r: int) -> np.ndarray:
    return ndi.uniform_filter(x, 2 * r + 1, mode="reflect")


def guided_filter(guide: np.ndarray, src: np.ndarray, r: int, eps: float = GUIDE_EPS) -> np.ndarray:
    """He et al.'s guided filter (grey guide): ``src`` smoothed, its edges moved onto ``guide``'s."""
    g = np.asarray(guide, np.float32)
    p = np.asarray(src, np.float32)
    mg, mp = _box(g, r), _box(p, r)
    cov = _box(g * p, r) - mg * mp
    var = _box(g * g, r) - mg * mg
    A = cov / (var + eps)
    b = mp - A * mg
    return _box(A, r) * g + _box(b, r)


def _bbox(mask: np.ndarray, pad: int) -> tuple[slice, slice] | None:
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    H, W = mask.shape
    return (
        slice(max(0, int(ys.min()) - pad), min(H, int(ys.max()) + pad + 1)),
        slice(max(0, int(xs.min()) - pad), min(W, int(xs.max()) + pad + 1)),
    )


def refine_alpha(frame: np.ndarray, alpha: np.ndarray, backgrounds: list[np.ndarray], tol: float = CLAMP_TOL) -> np.ndarray:
    """The matte's soft band (``EDGE_LO <= a < 1``) refined against the frame; alpha 1 stays 1, the rest is untouched.

    1. A guided filter guided by the frame's luma (radius 4 px at 1920 wide) moves the band's soft edge onto the
       picture's edge.
    2. Consistency: on the band ``I = a F + (1 - a) B`` with F in [0, 1], so ``a >= (B - I) / B`` where I is darker
       than B and ``a >= (I - B) / (1 - B)`` where brighter, per channel. B may be any colour of the envelope of
       ``backgrounds`` (the clean plate and the local min / max of the background seen around the edge), so only a
       pixel outside that envelope by more than ``tol`` gets a floor: the least alpha that explains it. A dark sleeve
       edge the matte gave 0.05 over a bright wall comes back as subject instead of a hard notch; a dark pocket over
       a dark chair back that is visible next to it stays background."""
    a = np.asarray(alpha, np.float32)
    band = (a >= EDGE_LO) & (a < 1.0)
    out = a.copy()
    H, W = a.shape
    r = max(2, round(4 * W / 1920))
    box = _bbox(band, 4 * r)
    if box is None:
        return out
    I = np.asarray(frame, np.float32)[box]
    ac, bc = a[box], band[box]
    q = np.clip(guided_filter(I @ REC709, ac, r), 0.0, 1.0)
    refined = q
    if backgrounds:
        stack = np.stack([np.asarray(B, np.float32)[box] for B in backgrounds])
        lo, hi = stack.min(0), stack.max(0)
        below, above = np.maximum(lo - I - tol, 0.0), np.maximum(I - hi - tol, 0.0)
        need = np.where(below > 0, below / np.maximum(lo, 1e-3), above / np.maximum(1.0 - hi, 1e-3)).max(-1)
        refined = np.maximum(q, np.clip(need, 0.0, 1.0))
    out[box] = np.where(bc, refined, ac)
    out[a >= 1.0] = 1.0
    return out


def edge_composite_reference(
    frame: np.ndarray, alpha: np.ndarray, blurred: np.ndarray, plate_bg: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The full-frame bokeh/2 edge path, kept as the test and benchmark oracle for `edge_composite`."""
    from .plate import edge_background  # noqa: PLC0415

    I = np.asarray(frame, np.float32)
    a = np.asarray(alpha, np.float32)
    ests = [np.asarray(plate_bg, np.float32)]
    box = _bbox((a >= EDGE_LO) & (a < 1.0), 64)
    if box is not None:
        r = max(6, round(12 * a.shape[1] / 1920))
        bg = (a[box] < EDGE_LO)[..., None]
        size = (2 * r + 1, 2 * r + 1, 1)
        lo, hi = ests[0].copy(), ests[0].copy()
        lo[box] = ndi.minimum_filter(np.where(bg, I[box], np.inf), size)
        hi[box] = ndi.maximum_filter(np.where(bg, I[box], -np.inf), size)
        lo[~np.isfinite(lo)] = ests[0][~np.isfinite(lo)]
        hi[~np.isfinite(hi)] = ests[0][~np.isfinite(hi)]
        ests += [lo, hi]
    ar = refine_alpha(I, a, ests)
    b_old = edge_background(I, ar, plate_bg)
    return composite(I, ar, blurred, b_old), ar


EDGE_TILE = 512
EDGE_PAD = 64


def _edge_threads() -> int:
    from ..compute import thread_count

    try:
        asked = int(os.environ.get("RUSHES_BOKEH_THREADS", "0"))
    except ValueError:
        asked = 0
    return thread_count(asked)


def edge_composite(
    frame: np.ndarray, alpha: np.ndarray, blurred: np.ndarray, plate_bg: np.ndarray, workers: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """The bokeh/2 edge composite, evaluated only where the matte is soft.

    Outside ``EDGE_LO <= alpha < 1`` this is algebraically the same path as `edge_composite_reference`: the
    smoothstep makes the answer exactly the blurred background (alpha below ``EDGE_LO``), or `composite` selects the
    source exactly (alpha 1).  The expensive background envelope, guided filter, push-pull fill and blend run in
    padded tiles that touch the soft band; only band samples are blended.  ``EDGE_PAD`` is wider than every local
    filter, so the envelope and alpha refinement equal the reference.  The push-pull background is deliberately
    local to that padding: the old background beside an edge comes from its nearby visible pixels, not from the far
    side of a large subject.  This is the bokeh/3 pixel change; tests bound its output against the reference.
    """
    from .plate import push_pull  # noqa: PLC0415

    I = np.asarray(frame, np.float32)
    a = np.asarray(alpha, np.float32)
    b_new = np.asarray(blurred, np.float32)
    plate = np.asarray(plate_bg, np.float32)
    band = (a >= EDGE_LO) & (a < 1.0)
    ar = a.copy()
    out = b_new.copy()
    solid = a >= 1.0
    out[solid] = I[solid]
    if not band.any():
        return out, ar

    H, W = a.shape
    r = max(2, round(4 * W / 1920))
    env_r = max(6, round(12 * W / 1920))
    size = (2 * env_r + 1, 2 * env_r + 1, 1)
    rows, cols = np.nonzero(band)
    ty0, ty1 = int(rows.min()) // EDGE_TILE, int(rows.max()) // EDGE_TILE
    tx0, tx1 = int(cols.min()) // EDGE_TILE, int(cols.max()) // EDGE_TILE
    tiles = []
    for ty in range(ty0, ty1 + 1):
        y0, y1 = ty * EDGE_TILE, min(H, (ty + 1) * EDGE_TILE)
        for tx in range(tx0, tx1 + 1):
            x0, x1 = tx * EDGE_TILE, min(W, (tx + 1) * EDGE_TILE)
            core = (slice(y0, y1), slice(x0, x1))
            if not band[core].any():
                continue
            tiles.append((y0, y1, x0, x1))

    def edge_tile(bounds: tuple[int, int, int, int]) -> tuple[tuple[slice, slice], np.ndarray, np.ndarray, np.ndarray]:
        y0, y1, x0, x1 = bounds
        core = (slice(y0, y1), slice(x0, x1))
        ey0, ey1 = max(0, y0 - EDGE_PAD), min(H, y1 + EDGE_PAD)
        ex0, ex1 = max(0, x0 - EDGE_PAD), min(W, x1 + EDGE_PAD)
        ext = (slice(ey0, ey1), slice(ex0, ex1))
        inner = (slice(y0 - ey0, y1 - ey0), slice(x0 - ex0, x1 - ex0))
        Ie, ae, pe = I[ext], a[ext], plate[ext]
        be = band[ext]
        bg = (ae < EDGE_LO)[..., None]
        lo = ndi.minimum_filter(np.where(bg, Ie, np.inf), size)
        hi = ndi.maximum_filter(np.where(bg, Ie, -np.inf), size)
        lo[~np.isfinite(lo)] = pe[~np.isfinite(lo)]
        hi[~np.isfinite(hi)] = pe[~np.isfinite(hi)]
        q = np.clip(guided_filter(Ie @ REC709, ae, r), 0.0, 1.0)
        low = np.minimum(np.minimum(pe, lo), hi)
        high = np.maximum(np.maximum(pe, lo), hi)
        below, above = np.maximum(low - Ie - CLAMP_TOL, 0.0), np.maximum(Ie - high - CLAMP_TOL, 0.0)
        need = np.where(below > 0, below / np.maximum(low, 1e-3), above / np.maximum(1.0 - high, 1e-3)).max(-1)
        refined = np.where(be, np.maximum(q, np.clip(need, 0.0, 1.0)), ae).astype(np.float32)
        old = push_pull(Ie, (1.0 - refined) ** 4, confidence=1.0)

        cb = band[core]
        av = refined[inner][cb, None]
        Iv = I[core][cb]
        nv = b_new[core][cb]
        ov = old[inner][cb]
        fg = np.clip(Iv - (1.0 - av) * ov, 0.0, av)
        s = _smoothstep(EDGE_LO, EDGE_HI, av)
        values = s * (fg + (1.0 - av) * nv) + (1.0 - s) * nv
        return core, cb, av[:, 0], values

    with ThreadPoolExecutor(workers or _edge_threads(), thread_name_prefix="rushes-bokeh-edge") as pool:
        for core, cb, av, values in pool.map(edge_tile, tiles):
            ar[core][cb] = av
            out[core][cb] = values
    return out.astype(np.float32, copy=False), ar


def band_range(
    out: np.ndarray,
    alpha: np.ndarray,
    blurred: np.ndarray,
    raw: np.ndarray | None = None,
    frame: np.ndarray | None = None,
    tol: float = RANGE_TOL,
) -> tuple[int, int, int]:
    """``(failing, band, clipped)`` pixel counts on the soft band (``EDGE_LO <= a < 1`` of the matte's alpha).

    A band pixel fails when its output luma lies outside the local ``[min, max]`` (window of 49 px at 1920 wide, at
    least 25) of the subject's luma and the blurred background's luma by more than ``tol`` (a dark rim, a bright
    notch), or when ``raw`` (the composite before clipping) left [0, 1] in any channel; ``clipped`` counts
    the latter alone. The subject's luma is the source ``frame``'s where alpha >= 0.5 (the subject side of the edge,
    so a highlight or a shadow the subject really has in its own soft band counts), or the output's where alpha is 1
    without a frame."""
    a = np.asarray(alpha, np.float32)
    band = (a >= EDGE_LO) & (a < 1.0)
    H, W = a.shape
    r = max(12, round(24 * W / 1920))
    box = _bbox(band, r)
    if box is None:
        return 0, 0, 0
    bc = band[box]
    yo = np.asarray(out, np.float32)[box] @ REC709
    if frame is None:
        sub, ys = a[box] >= 1.0, yo
    else:
        sub, ys = a[box] >= 0.5, np.asarray(frame, np.float32)[box] @ REC709
    yb = np.asarray(blurred, np.float32)[box] @ REC709
    size = 2 * r + 1
    lo = np.minimum(ndi.minimum_filter(np.where(sub, ys, np.inf), size), ndi.minimum_filter(yb, size))
    hi = np.maximum(ndi.maximum_filter(np.where(sub, ys, -np.inf), size), ndi.maximum_filter(yb, size))
    bad = bc & ((yo < lo - tol) | (yo > hi + tol))
    clipped = np.zeros_like(bc)
    if raw is not None:
        rc = np.asarray(raw, np.float32)[box]
        clipped = bc & ((rc < -1e-4) | (rc > 1.0 + 1e-4)).any(-1)
    return int((bad | clipped).sum()), int(bc.sum()), int(clipped.sum())


def band_range_luma(
    out: np.ndarray,
    alpha: np.ndarray,
    blurred: np.ndarray,
    frame: np.ndarray,
    quantum: float = 0.0,
    clipped: np.ndarray | None = None,
) -> tuple[int, int, int]:
    """`band_range` on float32 luma maps in [0, 1], avoiding three full RGB frames in the YUV fast path.

    ``quantum`` is the normalised spacing of the stored luma codes.  The output and source have each been rounded,
    so their relative error can be one code value; include that uncertainty at the range boundary rather than
    counting an encoding-rounding tie as a picture defect.
    """
    a = np.asarray(alpha, np.float32)
    band = (a >= EDGE_LO) & (a < 1.0)
    r = max(12, round(24 * a.shape[1] / 1920))
    if not band.any():
        return 0, 0, 0
    yo, ys, yb = (np.asarray(x, np.float32) for x in (out, frame, blurred))
    H, W = a.shape
    size = 2 * r + 1
    clipped_map = np.zeros_like(band) if clipped is None else np.asarray(clipped, bool)
    if clipped_map.shape != band.shape:
        raise ValueError("band_range_luma: clipped map and alpha must have the same shape")
    bad = total = clipped_total = 0
    rows, cols = np.nonzero(band)
    for y0 in range(int(rows.min()) // EDGE_TILE * EDGE_TILE, int(rows.max()) + 1, EDGE_TILE):
        y1 = min(H, y0 + EDGE_TILE)
        for x0 in range(int(cols.min()) // EDGE_TILE * EDGE_TILE, int(cols.max()) + 1, EDGE_TILE):
            x1 = min(W, x0 + EDGE_TILE)
            core = (slice(y0, y1), slice(x0, x1))
            bc = band[core]
            if not bc.any():
                continue
            ey0, ey1, ex0, ex1 = max(0, y0 - r), min(H, y1 + r), max(0, x0 - r), min(W, x1 + r)
            ext = (slice(ey0, ey1), slice(ex0, ex1))
            inner = (slice(y0 - ey0, y1 - ey0), slice(x0 - ex0, x1 - ex0))
            sub = a[ext] >= 0.5
            lo = np.minimum(ndi.minimum_filter(np.where(sub, ys[ext], np.inf), size), ndi.minimum_filter(yb[ext], size))
            hi = np.maximum(ndi.maximum_filter(np.where(sub, ys[ext], -np.inf), size), ndi.maximum_filter(yb[ext], size))
            tolerance = RANGE_TOL + quantum
            clipped_core = bc & clipped_map[core]
            fail = bc & ((yo[core] < lo[inner] - tolerance) | (yo[core] > hi[inner] + tolerance))
            bad += int((fail | clipped_core).sum())
            total += int(bc.sum())
            clipped_total += int(clipped_core.sum())
    return bad, total, clipped_total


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

    return grain_sigma_luma(y_of(frame), alpha, y_of(prev) if prev is not None else None)


def grain_sigma_luma(y: np.ndarray, alpha: np.ndarray, prev: np.ndarray | None = None) -> float:
    """`grain_sigma` from a luma plane in 8-bit levels, used without full RGB conversion by bokeh/3."""

    def mad(v: np.ndarray) -> float:
        return 1.4826 * float(np.median(np.abs(v - np.median(v))))

    y = np.asarray(y, np.float32)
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
        sigma = min(sigma, mad((y - np.asarray(prev, np.float32))[bg]) / float(np.sqrt(2.0)))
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
