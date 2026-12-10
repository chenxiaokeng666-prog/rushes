"""Deterministic skin evening: a mask from face landmarks, frequency separation, a guided filter and a redness pull.

Never generative (ADR 0010): models only *place* the mask (MediaPipe face landmarks, optionally the selfie multiclass
segmenter's face-skin and hair classes); every changed pixel comes from classical filters on the frame itself, blended
at a low strength. The high-frequency band (pores, stubble, lashes) is never modified, and the eyes, brows, lips and
nostrils are hard zeros of the mask.

``skin_mask(frame, landmarks, seg, prev)`` -> (H, W, 2) float32: channel 0 limits tone evening, channel 1 the redness
pull (which may also reach skin between stubble). ``retouch(frame, mask, face_w, strength, redness)`` -> a frame of the
same dtype: ``out = I + strength x (tone_mask x d_tone + red_mask x d_red)``, exactly ``I`` wherever the mask is 0.

All radii are shares of the measured face width, so a 720p proxy, a 4K camera and a still behave alike. Frames are RGB
uint8 (or uint16 for 10-bit sources), gamma-encoded as decoded; the work runs in float32 on that signal (no 8-bit
rounding between steps), the redness pull in CIE Lab through linear light. NumPy, SciPy and Pillow only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

__all__ = [
    "CARRY",
    "FEATURES",
    "IRIS",
    "OVAL",
    "SWS_FLAGS",
    "face_box",
    "face_width",
    "luma",
    "retouch",
    "retouch_layer",
    "retouch_layer_finish",
    "retouch_layer_prepare",
    "retouch_layer_reference",
    "retouch_layer_render",
    "retouch_layer_resolve",
    "rgb_in_filter",
    "rgb_out_filter",
    "skin_mask",
]

# MediaPipe face mesh (478 points) index groups: the face oval as an ordered ring, and the parts never touched.
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150]
OVAL += [136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
FEATURES: dict[str, list[int]] = {
    "eye_l": [249, 263, 362, 373, 374, 380, 381, 382, 384, 385, 386, 387, 388, 390, 398, 466],
    "eye_r": [7, 33, 133, 144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 173, 246],
    "brow_l": [276, 282, 283, 285, 293, 295, 296, 300, 334, 336],
    "brow_r": [46, 52, 53, 55, 63, 65, 66, 70, 105, 107],
    "lips": [0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95, 146, 178, 181, 185, 191, 267, 269, 270]
    + [291, 308, 310, 311, 312, 314, 317, 318, 321, 324, 375, 402, 405, 409, 415],
    "nostrils": [98, 97, 2, 326, 327, 294, 278, 344, 440, 275, 4, 45, 220, 115, 48, 64],
}
IRIS = (468, 473)  # iris centres (image left, image right on a frontal face)

# Shares of the face width (the oval's horizontal extent).
OVAL_GROW = 0.03  # the mesh oval stops short of the hairline: grown by this radius, then bounded by segmenter + guard
FEATURE_GROW = 0.0175  # eyes, brows, lips and nostrils are cut out with this margin around their hulls
FEATHER = 0.012  # mask feather (Gaussian sigma): no visible edge
TEXTURE_SPLIT = 0.0045  # frequency split (Gaussian sigma): pores and stubble stay in I - low, never modified
SPLIT_MIN = 1.5  # px: below this a split leaves pixel-scale grain in the low band, where the filter would flatten it
GUARD_WINDOW = 0.011  # window over which fine-texture energy is measured for the hair guard
GUIDED_R = 0.022  # self-guided filter radius: evens blotches and bumps smaller than this, keeps real edges
GUIDED_EPS = 0.016**2  # its edge threshold (variance, signal 0..1)
RED_SIGMA = 0.14  # neighbourhood of the local skin mean the redness is pulled toward
ROI_PAD = 0.12  # face box padding (2.5x above, for the hairline)
# Hair guard, in 8-bit luma levels of fine-texture energy: at least GUARD_FLOOR, else GUARD_RATIO x the face's median
# (a noisy or sharp camera raises its own floor). Tone evening fades out between lo and 2 lo, the redness pull between
# 1.8 lo and 3 lo (it may reach skin between stubble: beard hair is never redder than the skin beside it).
GUARD_FLOOR = 5.0
GUARD_RATIO = 1.5
MASK_FLOOR = 1.0 / 512  # mask values below this are 0 (also after the temporal blend): untouched is exactly untouched
# The change layer (tone and redness deltas) is blended with the previous frame's, moved with the face, by this weight:
# the guided filter answers to the camera's grain frame by frame, so without it the evening flickers slightly.
CARRY = 0.5
RETOUCH_WORK_FACE = 480  # cap low-frequency filter work; the full-resolution mask still bounds and applies the change

# ffmpeg colour conversion flags for every yuv <-> rgb step: swscale's default rounding darkens each round trip by
# about 1.3 levels; with these the round trip of natural footage stays within 0.1 level.
SWS_FLAGS = "accurate_rnd+full_chroma_int+full_chroma_inp"


def rgb_in_filter(matrix: str, rng: str, pix_fmt: str = "rgb24") -> str:
    """ffmpeg filter fragment: the decoded YUV picture -> RGB with the source's matrix and range, accurately."""
    return f"scale=in_color_matrix={matrix}:in_range={rng}:flags={SWS_FLAGS},format={pix_fmt}"


def rgb_out_filter(matrix: str, rng: str, pix_fmt: str) -> str:
    """ffmpeg filter fragment: RGB frames -> ``pix_fmt`` YUV with the given matrix and range, accurately."""
    return f"scale=out_color_matrix={matrix}:out_range={rng}:flags={SWS_FLAGS},format={pix_fmt}"


# ------------------------------------------------------------------------------------------------- geometry
def face_width(landmarks: np.ndarray) -> float:
    """Horizontal extent of the face oval in pixels."""
    return float(np.ptp(np.asarray(landmarks, np.float32)[OVAL, 0]))


def face_box(landmarks: np.ndarray, shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of the face region the mask can reach, clipped to the frame (room for the hairline above)."""
    pts = np.asarray(landmarks, np.float32)[OVAL]
    fw = face_width(landmarks)
    pad = ROI_PAD * fw + 2 * (OVAL_GROW + 3 * FEATHER) * fw + 2
    (ax, ay), (bx, by) = pts.min(0), pts.max(0)
    H, W = shape[:2]
    x0, y0 = int(max(0, np.floor(ax - pad))), int(max(0, np.floor(ay - 2.5 * pad)))
    x1, y1 = int(min(W, np.ceil(bx + pad))), int(min(H, np.ceil(by + pad)))
    return x0, y0, max(x0, x1), max(y0, y1)


def _poly(shape: tuple[int, int], pts: np.ndarray) -> np.ndarray:
    """Filled polygon as float32 0/1 (the masks are grown and feathered afterwards, so no anti-aliasing is needed)."""
    from PIL import Image, ImageDraw  # noqa: PLC0415

    h, w = shape
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).polygon([(float(x), float(y)) for x, y in pts], fill=1)
    return np.asarray(im, np.float32)


def _hull(pts: np.ndarray) -> np.ndarray:
    from scipy.spatial import ConvexHull, QhullError  # noqa: PLC0415

    try:
        return pts[ConvexHull(pts).vertices]
    except (QhullError, ValueError):  # degenerate (all points on a line): their bounding box
        (ax, ay), (bx, by) = pts.min(0), pts.max(0)
        return np.array([[ax, ay], [bx, ay], [bx, by], [ax, by]], np.float32)


def _grow(m: np.ndarray, r: float) -> np.ndarray:
    """Binary dilation of ``m > 0.5`` by a disc of radius ``r`` px (Euclidean distance)."""
    on = m > 0.5
    if r < 0.5 or not on.any():
        return on.astype(np.float32)
    return (ndi.distance_transform_edt(~on) <= r).astype(np.float32)


def _blur(x: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur over the first two axes; wide ones run on a box-decimated copy (same result for smooth fields)."""
    x = np.asarray(x, np.float32)
    if sigma < 6:
        return ndi.gaussian_filter(x, (sigma, sigma, *([0] * (x.ndim - 2))), mode="reflect")
    f = int(sigma // 3)
    h, w = x.shape[:2]
    hh, ww = -(-h // f), -(-w // f)
    pad = [(0, hh * f - h), (0, ww * f - w), *([(0, 0)] * (x.ndim - 2))]
    small = np.pad(x, pad, mode="edge").reshape(hh, f, ww, f, *x.shape[2:]).mean((1, 3))
    small = ndi.gaussian_filter(small, (sigma / f, sigma / f, *([0] * (x.ndim - 2))), mode="reflect")
    if x.ndim == 2:
        return _resize2(small[..., None], (hh * f, ww * f))[:h, :w, 0]  # bilinear back, cell centres aligned
    return _resize2(small, (hh * f, ww * f))[:h, :w]


def _resize2(a: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Bilinear resize of an (h, w, c) float map to ``shape`` (H, W)."""
    from PIL import Image  # noqa: PLC0415

    H, W = shape
    return np.stack(
        [
            np.asarray(Image.fromarray(np.ascontiguousarray(a[..., c], np.float32), "F").resize((W, H), Image.BILINEAR))
            for c in range(a.shape[2])
        ],
        -1,
    ).astype(np.float32)


def _resize2_fast(a: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """OpenCV acceleration for the skin/5 scale boundary, with `_resize2` as the core-only fallback."""
    H, W = shape
    try:
        import cv2  # type: ignore[import-not-found]  # noqa: PLC0415

        out = np.asarray(cv2.resize(np.asarray(a, np.float32), (W, H), interpolation=cv2.INTER_LINEAR), np.float32)
        return out[..., None] if a.ndim == 3 and out.ndim == 2 else out
    except ImportError:
        return _resize2(a, shape)


def _mix(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    """``x @ m.T`` over the last axis (3 channels), without BLAS threads (they only add overhead at this size)."""
    x = np.asarray(x, np.float32)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    return np.stack([np.float32(m[i, 0]) * r + np.float32(m[i, 1]) * g + np.float32(m[i, 2]) * b for i in range(m.shape[0])], -1)


def luma(rgb: np.ndarray) -> np.ndarray:
    """Rec. 709 luma of an RGB frame in 8-bit levels (0..255, also for uint16 frames), float32."""
    scale = 255.0 / (65535.0 if rgb.dtype == np.uint16 else 255.0)
    return _mix(rgb, np.array([[0.2126 * scale, 0.7152 * scale, 0.0722 * scale]]))[..., 0]


# ------------------------------------------------------------------------------------------------- the mask
def skin_mask(
    frame: np.ndarray,
    landmarks: np.ndarray,
    seg: np.ndarray | None,
    prev: np.ndarray | None,
    protect_beard: bool = False,
) -> np.ndarray:
    """(H, W, 2) float32 mask: [tone evening, redness pull], 0 outside the grown face oval and on the features.

    ``landmarks``: (N >= 468, 2) pixel coordinates in the MediaPipe mesh order. ``seg``: optional (h, w, 2) map over
    the whole frame at any resolution, [face-skin, hair] probabilities 0..1 (without it the oval and the hair guard
    bound the mask). ``prev``: the previous frame's mask (same face, no cut) for a 50/50 temporal blend, or None.
    ``protect_beard``: also keep the jaw, chin and moustache region out of tone evening (a generic full-beard prior)."""
    H, W = frame.shape[:2]
    out = np.zeros((H, W, 2), np.float32)
    lm = np.asarray(landmarks, np.float32)[:, :2]
    fw = face_width(lm)
    x0, y0, x1, y1 = face_box(lm, frame.shape)
    if fw < 4 or x1 - x0 < 4 or y1 - y0 < 4:
        return out if prev is None else _floor(np.multiply(prev, np.float32(0.5), dtype=np.float32))
    h, w = y1 - y0, x1 - x0
    P = lm - (x0, y0)
    oval = _grow(_poly((h, w), P[OVAL]), OVAL_GROW * fw)
    hulls = np.zeros((h, w), np.float32)
    for idx in FEATURES.values():
        hulls = np.maximum(hulls, _poly((h, w), _hull(P[idx])))
    cut = _grow(hulls, FEATURE_GROW * fw)
    if seg is not None:
        sy, sx = seg.shape[0] / H, seg.shape[1] / W
        a0, a1 = int(np.floor(y0 * sy)), max(int(np.floor(y0 * sy)) + 1, int(np.ceil(y1 * sy)))
        b0, b1 = int(np.floor(x0 * sx)), max(int(np.floor(x0 * sx)) + 1, int(np.ceil(x1 * sx)))
        s = _resize2(np.asarray(seg[a0:a1, b0:b1], np.float32), (h, w))
        skin = np.clip((s[..., 0] - 0.35) / 0.4, 0, 1) * np.clip(1 - (s[..., 1] - 0.25) / 0.35, 0, 1)
    else:
        skin = np.ones((h, w), np.float32)
    # hair guard: stubble, brow hair and the hairline carry strong fine texture, skin very little
    L = luma(frame[y0:y1, x0:x1])
    hp = L - ndi.gaussian_filter(L, max(SPLIT_MIN, TEXTURE_SPLIT * fw))
    en = np.sqrt(_blur(hp * hp, max(1.0, GUARD_WINDOW * fw)))
    cand = (oval > 0) & (cut == 0)
    lo = max(GUARD_FLOOR, GUARD_RATIO * float(np.median(en[cand]))) if cand.any() else GUARD_FLOOR
    tex = np.clip(1 - (en - lo) / lo, 0, 1)
    tex_red = np.clip(1 - (en - 1.8 * lo) / (1.2 * lo), 0, 1)
    base = oval * (1 - cut) * skin
    tone = base * tex
    if protect_beard:
        tone = tone * (1 - _beard((h, w), P))
    m = _blur(np.dstack([tone, base * tex_red]), max(1.0, FEATHER * fw))
    m *= (1 - (hulls > 0))[..., None] * _grow(oval, 3 * FEATHER * fw)[..., None]  # hard zeros: features, far outside
    m[m < MASK_FLOOR] = 0
    m = np.clip(m, 0, 1)
    if prev is None or prev.shape != out.shape:
        out[y0:y1, x0:x1] = m
        return out
    out = np.multiply(prev, np.float32(0.5), dtype=np.float32)  # 50/50 with the previous frame's mask
    out[y0:y1, x0:x1] += 0.5 * m
    out[y0:y1, x0:x1] *= (1 - (hulls > 0))[..., None]
    return _floor(out)


def _floor(m: np.ndarray) -> np.ndarray:
    """Values below ``MASK_FLOOR`` set to 0 (after the temporal blend too: a fading previous mask ends exactly)."""
    m[m < MASK_FLOOR] = 0
    return m


def _beard(shape: tuple[int, int], P: np.ndarray) -> np.ndarray:
    """Soft 0..1 full-beard region in a face frame: x across the eyes (eye centres at +-0.5), y = 0 at the eyes and 1 at
    the mouth; below a line that rises toward the ears (jaw, chin, moustache, sideburns)."""
    el, er = P[FEATURES["eye_l"]].mean(0), P[FEATURES["eye_r"]].mean(0)
    ec, mc = (el + er) / 2, P[FEATURES["lips"]].mean(0)
    ux = el - er
    iod = float(np.linalg.norm(ux))
    ux = ux / max(iod, 1e-3)
    dy = mc - ec
    ly = float(np.linalg.norm(dy))
    uy = dy / max(ly, 1e-3)
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float32)
    vx, vy = xx - ec[0], yy - ec[1]
    X = np.abs(vx * ux[0] + vy * ux[1]) / max(iod, 1e-3)
    Y = (vx * uy[0] + vy * uy[1]) / max(ly, 1e-3)
    edge = 0.78 - 0.36 * np.clip(X - 0.3, 0, 1.2)
    return np.clip((Y - edge) / 0.12 + 0.5, 0, 1).astype(np.float32)


# ------------------------------------------------------------------------------------------------- the retouch
_M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
_M_INV = np.linalg.inv(_M)
_WHITE = np.array([0.95047, 1.0, 1.08883])
_D = 6 / 29


def _lab(rgb: np.ndarray) -> np.ndarray:
    c = np.clip(rgb, 0, 1)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    t = _mix(lin, _M) / _WHITE.astype(np.float32)
    f = np.where(t > _D**3, np.cbrt(t), t / (3 * _D * _D) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _rgb(lab: np.ndarray) -> np.ndarray:
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], -1)
    t = np.where(f > _D, f**3, 3 * _D * _D * (f - 4 / 29)) * _WHITE.astype(np.float32)
    lin = np.clip(_mix(t, _M_INV), 0, 1)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)


def _guided(I: np.ndarray, r: int, eps: float) -> np.ndarray:
    """Self-guided filter per channel (He et al. 2010), box sums: flat areas (variance << eps) are averaged, edges
    (variance >> eps) kept, so blotches go and the nose, jaw and lip edges stay."""
    k = (2 * r + 1, 2 * r + 1, 1)
    bf = lambda x: ndi.uniform_filter(x, k, mode="reflect")  # noqa: E731
    m = bf(I)
    v = bf(I * I) - m * m
    a = v / (v + eps)
    b = m - a * m
    return bf(a) * I + bf(b)


Carry = tuple[np.ndarray, tuple[int, int, int, int]]  # a frame's change layer (h, w, 6) [tone, redness] and its box


@dataclass(frozen=True)
class PreparedRetouch:
    """Spatial correction for one frame, ready for the ordered temporal carry and output rounding."""

    frame: np.ndarray
    roi: np.ndarray | None
    mt: np.ndarray | None
    mr: np.ndarray | None
    deltas: np.ndarray | None
    box: tuple[int, int, int, int]
    full: float
    strength: float


def _retouch_deltas(I: np.ndarray, mt: np.ndarray, mr: np.ndarray, fw: float, redness: float) -> np.ndarray:
    """The smooth tone/redness change fields for one already-cropped, 0..1 float RGB face region."""
    st = max(SPLIT_MIN, TEXTURE_SPLIT * fw)
    r = max(2, int(GUIDED_R * fw))
    low = ndi.gaussian_filter(I, (st, st, 0), mode="reflect")  # I - low (pores, stubble, lashes) is never modified
    lo2 = _guided(low, r, GUIDED_EPS)
    d_tone = ndi.gaussian_filter(lo2 - low, (st, st, 0), mode="reflect")  # only the blotch scale: no grain
    lab = _lab(lo2)
    a = lab[..., 1]
    wgt = mr[..., 0] + 1e-4
    sig = RED_SIGMA * fw
    den = _blur(wgt, sig)
    amean, lmean = _blur(a * wgt, sig) / den, _blur(lab[..., 0] * wgt, sig) / den
    exc = np.maximum(a - amean - 0.5, 0)  # only redder than the skin around it: spots and blotches, never the whole face
    d_red = np.zeros_like(lo2)
    red = (exc > 0) & (mr[..., 0] > 0)
    if red.any():
        lab1 = lab[red]
        lab2 = lab1.copy()
        lab2[:, 1] -= exc[red] * np.float32(redness)
        lab2[:, 0] += 0.5 * np.maximum(lmean[red] - lab1[:, 0] - 1.5, 0) * np.clip(exc[red] / 4, 0, 1)
        d_red[red] = _rgb(lab2) - _rgb(lab1)
    return np.concatenate([d_tone, d_red], -1).astype(np.float32)


def _retouch_layer_prepare(
    frame: np.ndarray,
    mask: np.ndarray,
    face_w: float,
    strength: float,
    redness: float,
    work_face: int | None = RETOUCH_WORK_FACE,
) -> PreparedRetouch:
    """Compute one frame's expensive spatial correction, independently of neighbouring frames."""
    m = np.asarray(mask, np.float32)
    if m.ndim == 2:
        m = np.dstack([m, m])
    on = np.maximum(m[..., 0], m[..., 1]) > 0
    full = 65535.0 if frame.dtype == np.uint16 else 255.0
    if strength == 0 or not on.any():
        return PreparedRetouch(frame, None, None, None, None, (0, 0, 0, 0), full, strength)
    fw = max(float(face_w), 1.0)
    st = max(SPLIT_MIN, TEXTURE_SPLIT * fw)
    r = max(2, int(GUIDED_R * fw))
    pad = 2 * r + int(np.ceil(4 * st)) + 2
    rows, cols = np.flatnonzero(on.any(1)), np.flatnonzero(on.any(0))
    H, W = frame.shape[:2]
    y0, y1 = max(0, rows[0] - pad), min(H, rows[-1] + 1 + pad)
    x0, x1 = max(0, cols[0] - pad), min(W, cols[-1] + 1 + pad)
    roi = frame[y0:y1, x0:x1].astype(np.float32)
    mt, mr = m[y0:y1, x0:x1, 0:1], m[y0:y1, x0:x1, 1:2]
    I = roi / np.float32(full)
    if work_face is not None and fw > work_face:
        scale = float(work_face) / fw
        shape = (max(2, round(I.shape[0] * scale)), max(2, round(I.shape[1] * scale)))
        Is = _resize2_fast(I, shape)
        mts = _resize2_fast(mt, shape)
        mrs = _resize2_fast(mr, shape)
        d = _resize2_fast(_retouch_deltas(Is, mts, mrs, fw * scale, redness), I.shape[:2])
    else:
        d = _retouch_deltas(I, mt, mr, fw, redness)
    return PreparedRetouch(frame, roi, mt, mr, d, (x0, y0, x1, y1), full, strength)


def retouch_layer_resolve(
    prepared: PreparedRetouch,
    prev: Carry | None = None,
    carry: float = 0.0,
) -> tuple[PreparedRetouch, Carry | None]:
    """Apply the ordered temporal carry to prepared spatial work; return this frame's carry state."""
    d = prepared.deltas
    x0, y0, x1, y1 = prepared.box
    if d is None:
        return prepared, None
    if prev is not None and carry > 0:
        pd, (px0, py0, px1, py1) = prev
        ix0, iy0, ix1, iy1 = max(x0, px0), max(y0, py0), min(x1, px1), min(y1, py1)
        if ix1 > ix0 and iy1 > iy0:
            here = d.copy()  # the previous deltas placed in this box; this frame's own where it had none
            here[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = pd[iy0 - py0 : iy1 - py0, ix0 - px0 : ix1 - px0]
            d = np.float32(carry) * here + np.float32(1 - carry) * d
    resolved = PreparedRetouch(
        prepared.frame, prepared.roi, prepared.mt, prepared.mr, d, prepared.box, prepared.full, prepared.strength
    )
    return resolved, (d, prepared.box)


def retouch_layer_render(
    prepared: PreparedRetouch,
) -> tuple[np.ndarray, np.ndarray | None, tuple[int, int, int, int]]:
    """Materialise one carry-resolved retouch; independent again, so it can return to the frame pool."""
    frame, roi = prepared.frame, prepared.roi
    mt, mr, d = prepared.mt, prepared.mr, prepared.deltas
    x0, y0, x1, y1 = prepared.box
    out = frame.copy()
    if roi is None or mt is None or mr is None or d is None:
        return out, None, prepared.box
    layer = (np.float32(prepared.full * prepared.strength) * (mt * d[..., :3] + mr * d[..., 3:])).astype(np.float32)
    out[y0:y1, x0:x1] = np.clip(np.rint(roi + layer), 0, prepared.full).astype(frame.dtype)
    return out, layer, (x0, y0, x1, y1)


def retouch_layer_finish(
    prepared: PreparedRetouch,
    prev: Carry | None = None,
    carry: float = 0.0,
) -> tuple[np.ndarray, np.ndarray | None, tuple[int, int, int, int], Carry | None]:
    """Apply ordered temporal carry to prepared spatial work and round the finished frame."""
    resolved, state = retouch_layer_resolve(prepared, prev, carry)
    out, layer, box = retouch_layer_render(resolved)
    return out, layer, box, state


def retouch_layer_prepare(frame: np.ndarray, mask: np.ndarray, face_w: float, strength: float, redness: float) -> PreparedRetouch:
    """Prepare the independent spatial part of skin/5 for an ordered frame pool."""
    return _retouch_layer_prepare(frame, mask, face_w, strength, redness, RETOUCH_WORK_FACE)


def _retouch_layer(
    frame: np.ndarray,
    mask: np.ndarray,
    face_w: float,
    strength: float,
    redness: float,
    prev: Carry | None = None,
    carry: float = 0.0,
    work_face: int | None = RETOUCH_WORK_FACE,
) -> tuple[np.ndarray, np.ndarray | None, tuple[int, int, int, int], Carry | None]:
    """Prepare one frame, then apply its ordered temporal carry."""
    prepared = _retouch_layer_prepare(frame, mask, face_w, strength, redness, work_face)
    return retouch_layer_finish(prepared, prev, carry)


def retouch_layer(
    frame: np.ndarray,
    mask: np.ndarray,
    face_w: float,
    strength: float,
    redness: float,
    prev: Carry | None = None,
    carry: float = 0.0,
) -> tuple[np.ndarray, np.ndarray | None, tuple[int, int, int, int], Carry | None]:
    """Retouch with the smooth correction field computed at no more than `RETOUCH_WORK_FACE` pixels face width."""
    return _retouch_layer(frame, mask, face_w, strength, redness, prev, carry, RETOUCH_WORK_FACE)


def retouch_layer_reference(
    frame: np.ndarray,
    mask: np.ndarray,
    face_w: float,
    strength: float,
    redness: float,
    prev: Carry | None = None,
    carry: float = 0.0,
) -> tuple[np.ndarray, np.ndarray | None, tuple[int, int, int, int], Carry | None]:
    """The skin/4 full-resolution filter path, retained as the equivalence and benchmark oracle."""
    return _retouch_layer(frame, mask, face_w, strength, redness, prev, carry, None)


def retouch(frame: np.ndarray, mask: np.ndarray, face_w: float, strength: float, redness: float) -> np.ndarray:
    """Evened copy of ``frame`` (RGB uint8 or uint16): ``mask`` (H, W) or (H, W, 2) [tone, redness] 0..1, ``face_w`` in
    px, ``strength`` 0..1 (0 = identity), ``redness`` the share of a spot's excess a* removed. Pixels where the mask
    is 0 are returned exactly."""
    return retouch_layer(frame, mask, face_w, strength, redness)[0]
