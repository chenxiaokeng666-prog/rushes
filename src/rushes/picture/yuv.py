"""Planar YUV frames in numpy: layout, conversion to and from RGB, and the subject splice (DESIGN 10.8).

A pixel stage that must leave part of the picture **bit-exact** (bokeh: the subject where its alpha is 1) cannot go
through an RGB round trip: yuv -> rgb -> yuv rounds. It decodes the stored planes instead, converts them to RGB here
for its filters, converts the result back here, and copies the stored samples back where the picture must not change
(`splice`) before a lossless encode. Conversion: the source's matrix (BT.709, BT.601, BT.2020 non-constant) and range
(limited ``tv`` or full ``pc``); chroma is upsampled by repetition and subsampled by the block mean, so an unchanged
pixel converts back to its own samples (up to rounding of a value that was never changed).

Layouts: ``yuv420p``, ``yuv422p``, ``yuv444p`` and their 9 to 16-bit little-endian variants (``yuv420p10le``, ...).
`planar_fmt` maps anything else to the nearest of these (ffmpeg converts once, at the decode).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

__all__ = [
    "Layout",
    "join_planes",
    "layout",
    "plane_bounds",
    "planar_fmt",
    "rgb_to_yuv",
    "rgb_to_yuv_resized",
    "splice",
    "split_planes",
    "yuv_to_rgb",
    "yuv_to_rgb_resized",
]

# Kr, Kb per matrix name (ffmpeg's colorspace names)
_K = {
    "bt709": (0.2126, 0.0722),
    "smpte170m": (0.299, 0.114),
    "bt470bg": (0.299, 0.114),
    "bt601": (0.299, 0.114),
    "fcc": (0.30, 0.11),
    "smpte240m": (0.212, 0.087),
    "bt2020nc": (0.2627, 0.0593),
    "bt2020_ncl": (0.2627, 0.0593),
}
_RE = re.compile(r"^yuv(420|422|444)p(?:(9|10|12|14|16)le)?$")


@dataclass(frozen=True)
class Layout:
    pix_fmt: str
    sx: int  # log2 horizontal chroma subsampling
    sy: int  # log2 vertical chroma subsampling
    bits: int

    @property
    def dtype(self) -> np.dtype:
        return np.dtype("<u2") if self.bits > 8 else np.dtype(np.uint8)

    def chroma_size(self, w: int, h: int) -> tuple[int, int]:
        return -(-w // (1 << self.sx)), -(-h // (1 << self.sy))

    def frame_bytes(self, w: int, h: int) -> int:
        cw, ch = self.chroma_size(w, h)
        return (w * h + 2 * cw * ch) * self.dtype.itemsize


def layout(pix_fmt: str) -> Layout | None:
    m = _RE.match(pix_fmt or "")
    if not m:
        return None
    sub = {"420": (1, 1), "422": (1, 0), "444": (0, 0)}[m.group(1)]
    return Layout(pix_fmt, sub[0], sub[1], int(m.group(2) or 8))


def planar_fmt(pix_fmt: str | None) -> str:
    """``pix_fmt`` when it is a planar YUV layout this module handles, else the nearest one: 4:2:0 at 8 or 10 bits."""
    if layout(pix_fmt or ""):
        return str(pix_fmt)
    deep = bool(re.search(r"(9|10|12|14|16)(le|be)$", pix_fmt or ""))
    return "yuv420p10le" if deep else "yuv420p"


def split_planes(buf: bytes, lay: Layout, w: int, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cw, ch = lay.chroma_size(w, h)
    a = np.frombuffer(buf, lay.dtype)
    y = a[: w * h].reshape(h, w)
    u = a[w * h : w * h + cw * ch].reshape(ch, cw)
    v = a[w * h + cw * ch : w * h + 2 * cw * ch].reshape(ch, cw)
    return y, u, v


def join_planes(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> bytes:
    return b"".join(np.ascontiguousarray(p).tobytes() for p in (y, u, v))


def _scale(lay: Layout, rng: str) -> tuple[float, float, float, float]:
    """(y offset, y range, c offset, c range) in stored units."""
    full = (1 << lay.bits) - 1
    s = float(1 << (lay.bits - 8))
    if rng == "pc":
        return 0.0, float(full), float(1 << (lay.bits - 1)), float(full)
    return 16.0 * s, 219.0 * s, 128.0 * s, 224.0 * s


def plane_bounds(lay: Layout, rng: str, plane: int) -> tuple[int, int]:
    """Inclusive stored-code bounds for a luma (0) or chroma (1/2) plane in ``rng``."""
    full = (1 << lay.bits) - 1
    if rng == "pc":
        return 0, full
    scale = 1 << (lay.bits - 8)
    return (16 * scale, 235 * scale) if plane == 0 else (16 * scale, 240 * scale)


def _up(c: np.ndarray, lay: Layout, w: int, h: int) -> np.ndarray:
    if lay.sx:
        c = np.repeat(c, 2, axis=1)
    if lay.sy:
        c = np.repeat(c, 2, axis=0)
    return c[:h, :w]


def _down(c: np.ndarray, lay: Layout) -> np.ndarray:
    """Block mean (edge-padded to whole blocks)."""
    h, w = c.shape
    bx, by = 1 << lay.sx, 1 << lay.sy
    ph, pw = -(-h // by) * by, -(-w // bx) * bx
    if (ph, pw) != (h, w):
        c = np.pad(c, ((0, ph - h), (0, pw - w)), mode="edge")
    return c.reshape(ph // by, by, pw // bx, bx).mean(axis=(1, 3))


def _resize(a: np.ndarray, size: tuple[int, int], *, area: bool = False) -> np.ndarray:
    """Fast deterministic plane resize; OpenCV comes with the matte extra, with Pillow as the core-only fallback."""
    if (a.shape[1], a.shape[0]) == size:
        return np.asarray(a, np.float32)
    x = np.asarray(a, np.float32)
    try:
        import cv2  # type: ignore[import-not-found]  # noqa: PLC0415

        how = cv2.INTER_AREA if area else cv2.INTER_LINEAR
        return np.asarray(cv2.resize(x, size, interpolation=how), np.float32)
    except ImportError:
        from PIL import Image  # noqa: PLC0415

        how = Image.Resampling.BOX if area else Image.Resampling.BILINEAR
        return np.asarray(Image.fromarray(x, "F").resize(size, how), np.float32)


def yuv_to_rgb(y: np.ndarray, u: np.ndarray, v: np.ndarray, matrix: str, rng: str, lay: Layout) -> np.ndarray:
    """Stored planes -> RGB float32 in [0, 1] (H, W, 3)."""
    kr, kb = _K.get(matrix, _K["bt709"])
    kg = 1.0 - kr - kb
    yo, yr, co, cr = _scale(lay, rng)
    h, w = y.shape
    Y = (y.astype(np.float32) - yo) / yr
    Cb = (_up(u, lay, w, h).astype(np.float32) - co) / cr
    Cr = (_up(v, lay, w, h).astype(np.float32) - co) / cr
    R = Y + 2.0 * (1.0 - kr) * Cr
    B = Y + 2.0 * (1.0 - kb) * Cb
    G = (Y - kr * R - kb * B) / kg
    return np.clip(np.dstack([R, G, B]), 0.0, 1.0).astype(np.float32)


def yuv_to_rgb_resized(
    y: np.ndarray, u: np.ndarray, v: np.ndarray, matrix: str, rng: str, lay: Layout, size: tuple[int, int]
) -> np.ndarray:
    """Stored planes -> an RGB float32 proxy of ``size`` without materialising full-resolution RGB.

    The conversion matrix is linear, so resizing its three input components before the matrix gives the same
    bilinear result (within float rounding) as converting then resizing.  Chroma is interpolated instead of repeated,
    which removes the block steps a downscaled proxy cannot represent usefully.
    """
    kr, kb = _K.get(matrix, _K["bt709"])
    kg = 1.0 - kr - kb
    yo, yr, co, cr = _scale(lay, rng)
    Y = (_resize(y, size, area=True) - yo) / yr
    Cb = (_resize(u, size) - co) / cr
    Cr = (_resize(v, size) - co) / cr
    R = Y + 2.0 * (1.0 - kr) * Cr
    B = Y + 2.0 * (1.0 - kb) * Cb
    G = (Y - kr * R - kb * B) / kg
    return np.clip(np.dstack([R, G, B]), 0.0, 1.0).astype(np.float32)


def rgb_to_yuv(rgb: np.ndarray, matrix: str, rng: str, lay: Layout) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """RGB float in [0, 1] (H, W, 3) -> stored planes (rounded, clipped to the format's range)."""
    kr, kb = _K.get(matrix, _K["bt709"])
    kg = 1.0 - kr - kb
    yo, yr, co, cr = _scale(lay, rng)
    full = (1 << lay.bits) - 1
    rgb = np.asarray(rgb, np.float32)
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    Y = kr * R + kg * G + kb * B
    Cb = _down((B - Y) / (2.0 * (1.0 - kb)), lay)
    Cr = _down((R - Y) / (2.0 * (1.0 - kr)), lay)

    def q(x: np.ndarray, off: float, span: float) -> np.ndarray:
        return np.clip(np.rint(off + span * x), 0, full).astype(lay.dtype)

    return q(Y, yo, yr), q(Cb, co, cr), q(Cr, co, cr)


def rgb_to_yuv_resized(
    rgb: np.ndarray, size: tuple[int, int], matrix: str, rng: str, lay: Layout
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A low-resolution RGB background converted and bilinearly expanded straight into full-size stored planes.

    Conversion precedes expansion in float: both are linear, and quantisation happens only at the destination.  This
    avoids the roughly 100 MB full-resolution RGB temporary made by ``resize`` + `rgb_to_yuv` at 4K.
    """
    kr, kb = _K.get(matrix, _K["bt709"])
    kg = 1.0 - kr - kb
    yo, yr, co, cr = _scale(lay, rng)
    full = (1 << lay.bits) - 1
    x = np.asarray(rgb, np.float32)
    R, G, B = x[..., 0], x[..., 1], x[..., 2]
    Y = kr * R + kg * G + kb * B
    Cb = (B - Y) / (2.0 * (1.0 - kb))
    Cr = (R - Y) / (2.0 * (1.0 - kr))
    w, h = size
    cw, ch = lay.chroma_size(w, h)

    def q(a: np.ndarray, shape: tuple[int, int], off: float, span: float) -> np.ndarray:
        return np.clip(np.rint(off + span * _resize(a, shape)), 0, full).astype(lay.dtype)

    return q(Y, (w, h), yo, yr), q(Cb, (cw, ch), co, cr), q(Cr, (cw, ch), co, cr)


def splice(
    planes: tuple[np.ndarray, np.ndarray, np.ndarray],
    base: tuple[np.ndarray, np.ndarray, np.ndarray],
    keep: np.ndarray,
    lay: Layout,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``planes`` with ``base``'s stored samples wherever ``keep`` (H, W bool) is set: luma per pixel, chroma for every
    block holding at least one kept pixel (so a kept pixel's own samples are all the base's).

    The edge step this leaves: with subsampled chroma (2x2 blocks in 4:2:0, 2x1 in 4:2:2) a block that straddles the
    alpha-1 contour takes the base's chroma for all its pixels, so the non-kept pixels of that block (alpha just under
    1, at most one pixel wide in each direction) carry the source's chroma with the composite's luma. Their alpha is
    near 1, so the composite barely changed them; the step is at most one chroma sample along the contour and is
    invisible at viewing size. 4:4:4 has no such step."""
    y, u, v = (np.array(p, copy=True) for p in planes)
    by, bu, bv = base
    y[keep] = by[keep]
    block = _down(keep.astype(np.float32), lay) > 0
    u[block] = bu[block]
    v[block] = bv[block]
    return y, u, v
