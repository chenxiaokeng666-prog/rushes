"""Alpha refinement for coarse mattes, and the checks that a refinement did no harm (numpy + scipy only).

A matte made at low resolution and upsampled (``matte/mediapipe``: 640 px wide, a 256 px model) has a wide soft band:
over plain background it keeps a little alpha next to the subject, and inside the subject's edge too little. The blur
composite then mixes in a foreground that is not there and leaves out-of-range pixels in the band (the
``bokeh_band_range`` gate). `refine` (``colour``) re-estimates the band (``BAND_LO < a < BAND_HI``) from the frame:

1. **Local colours, smooth.** Per pixel, the Gaussian-weighted mean colour of sure subject (``a >= BAND_HI``) and of
   sure background (``a <= BAND_LO``) around it (normalised convolution at half resolution, sigma ``radius`` and a
   wider sigma blended in by weight, bilinear back to full size): one continuous colour model, no tiles, no steps.
2. **Projection.** ``I = a F + (1 - a) B`` solved for ``a`` along ``F - B``: ``clip(((I - B) . (F - B)) / |F - B|^2)``.
3. **Trust.** It fades back to the matte's own alpha where ``F`` and ``B`` are alike (squared distance under
   ``SEPARATION``) or where one side's colour has little support nearby.
4. **Limits.** The estimate never moves a pixel across the matte's own 0.5 contour (the subject side stays at 0.5 or
   above, the background side below) and never lowers alpha the matte gave more than ``KEEP_ABOVE``: a bald head
   against a bright window of the same colour is not cut away. A background-side pixel with no sure subject in reach
   fades to background (a soft blob on a nearby object, not the subject's edge).
5. **Edge-aware finish.** The change (refined minus coarse) goes through a guided filter on the frame's luma (radius
   2 px at 1920 wide), so what the refinement adds follows the picture's edges; the limits are applied again after it.

Only band pixels change; alpha 1 stays exactly 1. Deterministic.

`refine_checks` compares a refined matte with the coarse one: ``area_loss`` (subject area lost inside the person's
box) and ``blockiness`` (gradient energy on block borders against inside blocks); the matte stage records both and
qa fails a refined piece over ``MAX_AREA_LOSS`` or ``MAX_BLOCKINESS``, so a refinement that passes the blur's band
gate by cutting the subject away or by drawing blocks cannot pass.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

__all__ = ["BAND_HI", "BAND_LO", "MAX_AREA_LOSS", "MAX_BLOCKINESS", "METHODS", "blockiness", "refine", "refine_checks"]

METHODS = ("colour",)  # the refinement methods `refine` knows ("off" leaves the alpha alone)
BAND_LO, BAND_HI = 0.02, 0.98  # sure background at or below, sure subject at or above
RADIUS_AT_1080P = 16  # sigma of the local colour means, px at 1920 wide (a second model at 4x is blended in)
SEPARATION = 0.02  # squared RGB distance (0..1 units) between F and B at which the projection is fully trusted
SUPPORT = 0.05  # Gaussian weight of sure pixels at which a side's colour is fully trusted
REACH = 0.01  # wide-scale weight of sure subject under which a background-side band pixel is a stray blob
KEEP_ABOVE = 0.9  # alpha the matte gave above this is never lowered
SIDE_LO = np.float32(0.4999)  # the most a background-side band pixel may become
GUIDE_EPS = 1e-3
# refine_checks limits (qa): share of the coarse subject area lost inside the coarse subject's bounding box; border / inside ratio
MAX_AREA_LOSS = 0.01
MAX_BLOCKINESS = 1.5
_BLOCKS = (2, 4, 8, 16)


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


def _blur(x: np.ndarray, sigma: float) -> np.ndarray:
    """Two box passes with the variance of a Gaussian of ``sigma`` (a tent: continuous, and O(1) a pixel at any size)."""
    w = max(3, int(round(np.sqrt(6.0 * sigma * sigma + 1.0))) | 1)
    size = (w, w) + (1,) * (x.ndim - 2)
    return ndi.uniform_filter(ndi.uniform_filter(x, size, mode="nearest"), size, mode="nearest")


def _model(
    img: np.ndarray, img4: np.ndarray, sure: np.ndarray, sure4: np.ndarray, sigma: float, ys: np.ndarray, xs: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalised convolution at the band pixels ``ys, xs``: the mean colour of the ``sure`` pixels around each one and
    the weight behind it, two scales blended by weight (``sigma`` at half resolution; ``4 sigma`` at quarter
    resolution, ``img4`` / ``sure4``), so the model is continuous everywhere; and the wide scale's weight alone (how much
    sure support is in reach at all)."""
    w, w4 = sure.astype(np.float32), sure4.astype(np.float32)
    n1, d1 = _blur(img * w[..., None], sigma), _blur(w, sigma)
    n2, d2 = _blur(img4 * w4[..., None], 2 * sigma), _blur(w4, 2 * sigma)  # 4 sigma at half resolution
    k = np.float32(0.05)  # the wide model only fills in where the near one has (almost) no support
    num = _sample(n1, ys, xs, 2) + k * _sample(n2, ys, xs, 4)
    wide = _sample(d2, ys, xs, 4)
    den = _sample(d1, ys, xs, 2) + k * wide
    return num / np.maximum(den, 1e-6)[..., None], den, wide


def _sample(x: np.ndarray, ys: np.ndarray, xs: np.ndarray, scale: int) -> np.ndarray:
    """Bilinear samples of a map at 1 / ``scale`` resolution at full-resolution pixel centres."""
    hy = np.clip((ys + 0.5) / scale - 0.5, 0, x.shape[0] - 1)
    hx = np.clip((xs + 0.5) / scale - 0.5, 0, x.shape[1] - 1)
    y0, x0 = np.floor(hy).astype(np.intp), np.floor(hx).astype(np.intp)
    y1, x1 = np.minimum(y0 + 1, x.shape[0] - 1), np.minimum(x0 + 1, x.shape[1] - 1)
    fy, fx = (hy - y0).astype(np.float32), (hx - x0).astype(np.float32)
    if x.ndim == 3:
        fy, fx = fy[:, None], fx[:, None]
    top = x[y0, x0] * (1 - fx) + x[y0, x1] * fx
    bot = x[y1, x0] * (1 - fx) + x[y1, x1] * fx
    return top * (1 - fy) + bot * fy


def _guided(guide: np.ndarray, src: np.ndarray, r: int, eps: float = GUIDE_EPS) -> np.ndarray:
    box = lambda x: ndi.uniform_filter(x, 2 * r + 1, mode="nearest")  # noqa: E731
    mg, mp = box(guide), box(src)
    a = (box(guide * src) - mg * mp) / (box(guide * guide) - mg * mg + eps)
    b = mp - a * mg
    return box(a) * guide + box(b)


def _limit(q: np.ndarray, old: np.ndarray) -> np.ndarray:
    q = np.where(old >= 0.5, np.maximum(q, 0.5), np.minimum(q, SIDE_LO))
    return np.where(old > KEEP_ABOVE, np.maximum(q, old), q)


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
    box = _bbox(band, 4 * r)
    if box is None:
        return a.copy()
    box = (slice(box[0].start // 2 * 2, box[0].stop), slice(box[1].start // 2 * 2, box[1].stop))  # one half-res grid
    I = np.asarray(frame, np.float32)[box] * np.float32(1 / 255)
    ac, bc = a[box], band[box]
    Ih, ah = _half(I), _half(ac)
    if min(Ih.shape[:2]) < 2:
        return a.copy()
    sig = max(1.0, r / 2)
    I4, a4 = _half(Ih), _half(ah)
    if min(I4.shape[:2]) < 2:
        return a.copy()
    ys, xs = np.nonzero(bc)
    f, sf, reach = _model(Ih, I4, ah >= BAND_HI, a4 >= BAND_HI, sig, ys, xs)
    b, sb, _ = _model(Ih, I4, ah <= BAND_LO, a4 <= BAND_LO, sig, ys, xs)
    i = I[ys, xs]
    d = f - b
    n2 = (d * d).sum(-1)
    est = np.clip(((i - b) * d).sum(-1) / np.maximum(n2, 1e-6), 0.0, 1.0)
    support = np.clip(sf / SUPPORT, 0.0, 1.0) * np.clip(sb / SUPPORT, 0.0, 1.0)
    trust = np.clip(n2 / SEPARATION, 0.0, 1.0) * support
    old = ac[ys, xs]
    q = trust * est + (1.0 - trust) * old
    stray = (1.0 - np.clip(reach / REACH, 0.0, 1.0)) * (old < 0.5)
    q = (1.0 - stray) * q  # background side, no sure subject in reach: towards background
    q = _limit(q, old)
    # edge-aware finish: the change (not the alpha) smoothed along the frame's edges, then the limits again
    delta = np.zeros_like(ac)
    delta[ys, xs] = q - old
    gr = max(1, round(2 * W / 1920))
    luma = I @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    m = bc.astype(np.float32)  # normalised over the band: the change never leaks across the band's own border
    num, den = _guided(luma, delta, gr)[ys, xs], _guided(luma, m, gr)[ys, xs]
    smooth = np.where(den > 0.1, num / np.maximum(den, 0.1), q - old)
    q = _limit(np.clip(old + smooth, 0.0, 1.0), old)
    out = a.copy()
    sub = out[box]
    sub[ys, xs] = q.astype(np.float32)
    return out


# ------------------------------------------------------------------------------------------------- harm checks
def blockiness(alpha: np.ndarray, band_only: bool = True) -> float:
    """Gradient energy on block borders against inside blocks, the worst over block sizes 2, 4, 8 and 16 px (1.0 for a
    matte with no grid structure; a matte upsampled by repeating pixels, or drawn in tiles, scores far higher). Over
    the soft band (dilated by 2 px) when ``band_only``; 1.0 when too few pixels."""
    a = np.asarray(alpha, np.float32)
    gx = np.abs(np.diff(a, axis=1))  # between columns x and x+1
    gy = np.abs(np.diff(a, axis=0))
    if band_only:
        m = ndi.binary_dilation((a > BAND_LO) & (a < BAND_HI), iterations=2)
        mx, my = m[:, :-1] | m[:, 1:], m[:-1, :] | m[1:, :]
    else:
        mx = np.ones(gx.shape, bool)
        my = np.ones(gy.shape, bool)
    worst = 1.0
    for n in _BLOCKS:
        on_x = (np.arange(gx.shape[1]) % n) == n - 1  # the step from x = kn - 1 to kn crosses a border
        on_y = (np.arange(gy.shape[0]) % n) == n - 1
        bx, ix = mx & on_x[None, :], mx & ~on_x[None, :]
        by, iy = my & on_y[:, None], my & ~on_y[:, None]
        nb, ni = int(bx.sum() + by.sum()), int(ix.sum() + iy.sum())
        if nb < 50 or ni < 50:
            continue
        border = (gx[bx].sum() + gy[by].sum()) / nb
        inside = (gx[ix].sum() + gy[iy].sum()) / ni
        if inside > 1e-6:
            worst = max(worst, float(border / inside))
        elif border > 1e-6:
            worst = max(worst, float("inf"))
    return worst


def refine_checks(coarse: np.ndarray, refined: np.ndarray, box: tuple[slice, slice] | None = None, blocks: bool = True) -> dict:
    """``area_loss``: the share of the coarse matte's subject (alpha >= 0.5) inside ``box`` (the coarse subject's bounding box; the
    whole frame without one) that the refined matte no longer holds at 0.5 or more, plus the alpha mass lost where the
    coarse matte was above ``KEEP_ABOVE``; ``blockiness`` of the refined band minus that of the coarse one (only what the
    refinement added counts), plus 1 (1.0 without ``blocks``: not measured). ``box`` defaults to the coarse subject's
    bounding box."""
    c, r = np.asarray(coarse, np.float32), np.asarray(refined, np.float32)
    box = box if box is not None else _bbox(c >= 0.5, 0)
    if box is not None:
        c, r = c[box], r[box]
    subj = c >= 0.5
    n = int(subj.sum())
    lost = float(np.count_nonzero(subj & (r < 0.5))) / n if n else 0.0
    firm = c > KEEP_ABOVE
    mass = float(np.clip(c[firm] - r[firm], 0, None).sum()) / max(1, int(firm.sum()))
    added = blockiness(r) - blockiness(c) if blocks else 0.0
    return {"area_loss": round(lost + mass, 6), "blockiness": round(1.0 + max(0.0, added), 4)}
