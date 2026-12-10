"""Temporal alpha filter, guided upsample and feather (numpy + scipy; OpenCV, when installed, speeds up `MattePost`).

Every matte engine's raw alpha goes through ``temporal_filter`` so static shots do not boil and moving
subjects do not lag; ``guided_upsample`` lifts a low-resolution matte onto the full-resolution luma without
letting the edge leave the 3x3 uncertainty band of the low-resolution matte.

Arrays: alpha float32 in [0, 1] shaped HxW; luma float32 in [0, 1] shaped HxW.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
from scipy import ndimage as ndi

try:  # the matte extra brings it (mediapipe); its filters release the GIL and are SIMD, scipy's fallback is exact too
    import cv2 as _cv2
except ImportError:  # pragma: no cover - depends on the environment
    _cv2 = None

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
    coef, off, mn, mx = guided_lo(a, _block_mean(g_hi, a.shape), r, eps)
    q = _resize(coef, hi_shape) * g_hi + _resize(off, hi_shape)
    lo = _resize(mn, hi_shape)
    hi = _resize(mx, hi_shape)
    return np.clip(q, lo, hi).astype(np.float32)


def guided_lo(a: np.ndarray, g_lo: np.ndarray, r: int, eps: float) -> tuple[np.ndarray, ...]:
    """The low-resolution half of `guided_upsample`: ``(coef, off, min3, max3)`` for a clipped alpha ``a`` and the
    luma ``g_lo`` at its size; the full-resolution half is ``clip(R(coef) * luma + R(off), R(min3), R(max3))``."""
    size = 2 * int(r) + 1

    def box(x: np.ndarray) -> np.ndarray:
        return ndi.uniform_filter(x, size=size, mode="nearest")

    a = np.asarray(a, dtype=np.float32)
    mi, mp = box(g_lo), box(a)
    cov = box(g_lo * a) - mi * mp
    var = box(g_lo * g_lo) - mi * mi
    coef = cov / (var + np.float32(eps))
    off = mp - coef * mi
    coef, off = box(coef), box(off)
    return coef, off, ndi.minimum_filter(a, size=3, mode="nearest"), ndi.maximum_filter(a, size=3, mode="nearest")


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


# ------------------------------------------------------------------------------------------------- tiled, streaming
TILE = 64  # px per side of a `MattePost` tile (measured at 4K: 64 beats 128 and 256 with 4-8 threads)


_LUMA = (np.float32(0.299), np.float32(0.587), np.float32(0.114))


def _luma_rgb(rgb: np.ndarray) -> np.ndarray:
    """Luma 0..1 (float32) of uint8 RGB ``(..., 3)``, element by element (so a tile's luma is bit-identical to the
    whole frame's): ``(0.299 R + 0.587 G + 0.114 B) / 255``."""
    r, g, b = _LUMA
    y = rgb[..., 0].astype(np.float32)
    y *= r
    t = rgb[..., 1].astype(np.float32)
    t *= g
    y += t
    t = rgb[..., 2].astype(np.float32)
    t *= b
    y += t
    y /= np.float32(255)
    return y


def _box_tiles(x: np.ndarray, size: int) -> np.ndarray:
    """``size`` x ``size`` box mean of each tile of a stack ``(n, h, w)``; exact in each tile's centre (a ``size // 2``
    border is halo: OpenCV runs the stack as one tall image, so a tile's halo rows see the next tile)."""
    if _cv2 is not None:
        n, h, w = x.shape
        flat = np.ascontiguousarray(x, np.float32).reshape(n * h, w)
        return _cv2.blur(flat, (size, size), borderType=_cv2.BORDER_REPLICATE).reshape(n, h, w)
    return ndi.uniform_filter(x, size=(1, size, size), mode="nearest")


def _gauss_tiles(x: np.ndarray, px: float, rad: int) -> np.ndarray:
    """`gaussian_filter` (sigma ``px``, radius ``rad``) of each tile of a stack ``(n, h, w)``; exact in each tile's
    centre (a ``rad`` border is halo), like `_box_tiles`."""
    if _cv2 is not None:
        n, h, w = x.shape
        flat = np.ascontiguousarray(x, np.float32).reshape(n * h, w)
        k = 2 * rad + 1
        return _cv2.GaussianBlur(flat, (k, k), px, sigmaY=px, borderType=_cv2.BORDER_REPLICATE).reshape(n, h, w)
    return ndi.gaussian_filter(x, sigma=(0.0, px, px), mode="nearest")


def _quant(a: np.ndarray) -> np.ndarray:
    """`rushes.engines.matte.write_alpha`'s quantisation of a 0..1 float map to uint16."""
    return np.rint(np.clip(a, 0.0, 1.0) * 65535.0).astype("<u2")


def _window_reduce(op, x: np.ndarray, rwin: np.ndarray, cwin: np.ndarray, pad: float) -> np.ndarray:  # noqa: ANN001
    """``op`` (np.minimum / np.maximum) over ``x[ra:rb+1, ca:cb+1]`` for every pair of row and column windows (inclusive,
    possibly overlapping): reduceat over interleaved start / end indices, keeping the even results."""
    xp = np.pad(np.asarray(x, np.float32), ((0, 1), (0, 1)), constant_values=pad)
    ri = np.stack([rwin[:, 0], rwin[:, 1] + 1], axis=1).ravel()
    ci = np.stack([cwin[:, 0], cwin[:, 1] + 1], axis=1).ravel()
    rows = op.reduceat(xp, ri, axis=0)[::2]
    return op.reduceat(rows, ci, axis=1)[:, ::2]


class MattePost:
    """`guided_upsample` -> `temporal_filter` -> `feather` -> 16-bit quantisation, one frame at a time, in tiles.

    The same result as the three functions applied to whole frames (`rushes.engines.matte.run_matte` before 0.3.0rc2),
    much faster at 4K:

    - A tile whose result is provably constant is filled, not computed. It is constant when the 3x3 min and max of the
      low-resolution matte under its bilinear taps are one value ``c``: the guided result is clamped to ``[c, c]``; if
      the previous frame's tile was ``c`` too, the temporal blend gives ``c``, and a Gaussian of a constant region is
      that constant. Most of a frame (solid subject, empty background) is such tiles.
    - The other tiles are gathered into stacks (border tiles padded by repeating the edge, which is the filters'
      ``nearest`` mode) and computed with a few large array operations per chunk of tiles, chunks in parallel on
      ``pool`` (large numpy and scipy operations release the GIL; per-tile calls would not scale).

    Exactness: the guided upsample runs the same float32 operations per element as `_resize` (column pass then row
    pass), so it is bit-identical. The temporal filter's 9x9 box blur and the feather's Gaussian run per stack of tiles
    with a full halo (OpenCV when installed, else scipy); their sums round differently from the whole frame's (a
    running sum depends on where a line starts, OpenCV adds in SIMD order), in the last float32 bits: an output sample
    moves by at most one 16-bit level (tested with and without OpenCV).

    ``luma`` may be the frame's RGB (uint8) instead: the luma is then computed only in the tiles that need it
    (`_luma_rgb`, element by element, so the same values as the whole frame's).

    ``near`` (0 = exact) also fills a tile whose values span at most ``near`` with their midpoint on the 16-bit grid:
    model noise of a few levels on a solid background or inside the subject (BiRefNet leaves 0-3 levels) otherwise
    makes nearly every tile computed. An output sample then stays within 2 x near + 1 levels of the exact path (each
    fill is inside the range it replaces, and the temporal blend shrinks a carried error by at least 0.4 a frame)."""

    def __init__(
        self,
        hi_shape: tuple[int, int],
        lo_shape: tuple[int, int],
        r: int,
        eps: float,
        strength: float,
        px: float,
        pool=None,  # noqa: ANN001 - a concurrent.futures executor, or None (all here)
        tile: int = TILE,
        timings: dict[str, float] | None = None,
        chunks: int = 0,
        near: float = 0.0,
        cpu: dict[str, float] | None = None,
    ):
        self.hi, self.lo = tuple(hi_shape), tuple(lo_shape)
        self.r, self.eps = int(r), float(eps)
        self.s = float(np.clip(strength, 0.0, 1.0))
        self.px = float(px)
        self.rad = int(4.0 * self.px + 0.5) if self.px > 0 else 0  # gaussian_filter's radius (truncate 4.0)
        self.halo_t = _MOTION_BLUR // 2
        self.pool = pool
        self.near = float(near)  # a tile whose values span at most this is filled with their 16-bit midpoint
        self._near_lv = float(np.rint(self.near * 65535.0)) + 1e-2 if self.near > 0 else 0.0  # on the 16-bit grid
        self.chunks = int(chunks) or (getattr(pool, "_max_workers", 1) * 2 if pool is not None else 1)
        self.tile = T = max(16, int(tile), self.rad, self.halo_t)  # a feather halo reaches the next tiles only
        H, W = self.hi
        lh, lw = self.lo
        self.interp = self.lo != self.hi  # `_resize` interpolates unless the shapes are equal
        if self.interp:
            self.r0, self.r1, self.rw = _axis_weights(lh, H)
            self.c0, self.c1, self.cw = _axis_weights(lw, W)
        self.ys = list(range(0, H, T))
        self.xs = list(range(0, W, T))
        if self.interp:  # low-resolution rows / columns each tile's taps read (inclusive)
            self.lo_rows = [(int(self.r0[y]), int(self.r1[min(y + T, H) - 1])) for y in self.ys]
            self.lo_cols = [(int(self.c0[x]), int(self.c1[min(x + T, W) - 1])) for x in self.xs]
        else:
            self.lo_rows = [(y, min(y + T, H) - 1) for y in self.ys]
            self.lo_cols = [(x, min(x + T, W) - 1) for x in self.xs]
        self._rwin = np.array(self.lo_rows, np.intp)
        self._cwin = np.array(self.lo_cols, np.intp)
        self.prev_l: np.ndarray | None = None
        self.prev_a: np.ndarray | None = None
        self.prev_c: dict[tuple[int, int], float] = {}
        self.t = timings if timings is not None else {}
        self.tc = cpu if cpu is not None else {}  # CPU seconds per stage (the threads that ran it)
        self.computed = 0  # tiles computed in the feather pass (the rest filled), for the profile
        self.tiles = 0

    def _add(self, k: str, dt: float, cpu: float = 0.0) -> None:
        self.t[k] = self.t.get(k, 0.0) + dt
        self.tc[k] = self.tc.get(k, 0.0) + cpu

    def _chunked(self, fn, keys: list) -> list:  # noqa: ANN001
        """``fn(chunk)`` over ``keys`` split into chunks, on the pool; results in order."""
        if not keys:
            return []
        n = max(1, min(self.chunks, len(keys)))
        step = -(-len(keys) // n)
        parts = [keys[i : i + step] for i in range(0, len(keys), step)]
        if self.pool is None or len(parts) == 1:
            return [fn(p) for p in parts]
        return list(self.pool.map(fn, parts))

    def g_lo(self, luma: np.ndarray) -> np.ndarray:
        """The luma at the low resolution, as `guided_upsample` takes it (`_block_mean`). Thread-safe."""
        return _block_mean(np.asarray(luma, np.float32), self.lo)

    def _flat(self, mn: np.ndarray, mx: np.ndarray) -> dict[tuple[int, int], float | None]:
        """Per tile, the constant ``c`` its guided result is clamped to (min3 == max3 == c over its taps), else None."""
        lo_min = _window_reduce(np.minimum, mn, self._rwin, self._cwin, np.inf)
        hi_max = _window_reduce(np.maximum, mx, self._rwin, self._cwin, -np.inf)
        same = self._within(lo_min, hi_max)
        c = self._mid(lo_min, hi_max)
        return {(i, j): (float(c[i, j]) if same[i, j] else None) for i in range(len(self.ys)) for j in range(len(self.xs))}

    def _within(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """Whether a span is filled: one value (exact mode), or at most ``near`` 16-bit levels, compared in levels with
        a 0.01-level tolerance (an exact span of ``near`` levels can round above ``near`` as a float32 difference)."""
        lo, hi = np.asarray(lo), np.asarray(hi)
        if self.near <= 0:
            return lo == hi
        return (hi.astype(np.float64) - lo.astype(np.float64)) * 65535.0 <= self._near_lv

    def _mid(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """The value a near-constant tile is filled with: the range's midpoint on the 16-bit grid (exactly ``lo`` when the
        range is one value, so exact mode stays bit-identical)."""
        if self.near <= 0:
            return lo
        m = np.rint((np.asarray(lo, np.float64) + np.asarray(hi, np.float64)) * (65535.0 / 2.0)) / 65535.0
        return np.where(lo == hi, lo, m.astype(np.float32))

    def _idx(self, keys: list[tuple[int, int]], halo: int) -> tuple[np.ndarray, np.ndarray]:
        """Row and column indices (n, T + 2 halo) of each tile and its halo, clamped to the frame (``nearest``)."""
        T, (H, W) = self.tile, self.hi
        off = np.arange(-halo, T + halo)
        ry = np.clip(np.array([self.ys[i] for i, _ in keys])[:, None] + off, 0, H - 1)
        cx = np.clip(np.array([self.xs[j] for _, j in keys])[:, None] + off, 0, W - 1)
        return ry, cx

    def _gather(self, img: np.ndarray, ry: np.ndarray, cx: np.ndarray) -> np.ndarray:
        """The tiles ``img[ry[k]][:, cx[k]]`` stacked: a slice copy per tile inside the frame (measured 8x faster at 4K
        than one vectorised take), a clamped fancy index for the border tiles."""
        n, th, tw = len(ry), ry.shape[1], cx.shape[1]
        out = np.empty((n, th, tw, *img.shape[2:]), img.dtype)
        for k in range(n):
            y0, x0 = int(ry[k, 0]), int(cx[k, 0])
            if int(ry[k, -1]) - y0 == th - 1 and int(cx[k, -1]) - x0 == tw - 1:
                out[k] = img[y0 : y0 + th, x0 : x0 + tw]
            else:
                out[k] = img[ry[k][:, None], cx[k][None, :]]
        return out

    def _lum(self, img: np.ndarray, ry: np.ndarray, cx: np.ndarray) -> np.ndarray:
        """`_gather` of the luma, from a luma frame or (computed for the tiles only) an RGB one."""
        g = self._gather(img, ry, cx)
        return g if img.ndim == 2 else _luma_rgb(g)

    def _mask(self, keys: list[tuple[int, int]]) -> np.ndarray:
        """Per tile, the mask of its pixels inside the frame (border tiles are padded)."""
        T, (H, W) = self.tile, self.hi
        off = np.arange(T)
        ry = np.array([self.ys[i] for i, _ in keys])[:, None] + off
        cx = np.array([self.xs[j] for _, j in keys])[:, None] + off
        return (ry < H)[:, :, None] & (cx < W)[:, None, :]

    def _put(self, dst: np.ndarray, keys: list[tuple[int, int]], vals: np.ndarray) -> None:
        """Write each tile's pixels inside the frame into ``dst`` (a slice per tile; the padding left out)."""
        T, (H, W) = self.tile, self.hi
        for k, (i, j) in enumerate(keys):
            y, x = self.ys[i], self.xs[j]
            h, w = min(T, H - y), min(T, W - x)
            dst[y : y + h, x : x + w] = vals[k, :h, :w]

    def prepare(self, alpha_lo: np.ndarray, g_lo: np.ndarray) -> tuple[np.ndarray, dict]:
        """The low-resolution half of a frame: the guided filter's maps and the constant tiles. Independent of other
        frames and thread-safe, so a pipeline runs it ahead on a pool; `push` takes the result."""
        a = np.clip(np.asarray(alpha_lo, dtype=np.float32), 0.0, 1.0)
        coef, off, mn, mx = guided_lo(a, g_lo, self.r, self.eps)
        return np.stack([coef, off, mn, mx], axis=-1), self._flat(mn, mx)  # (lo_h, lo_w, 4): one gather per tap

    def push(
        self, alpha_lo: np.ndarray, luma: np.ndarray, g_lo: np.ndarray | None = None, prepared: tuple | None = None
    ) -> np.ndarray:
        """The next frame's quantised alpha (uint16, ``hi_shape``) for a low-resolution alpha and the frame's luma
        (``prepared``: `prepare`'s result for them, else computed here)."""
        import time  # noqa: PLC0415

        t0, c0 = time.perf_counter(), time.thread_time()
        l = np.asarray(luma) if np.asarray(luma).ndim == 3 else np.asarray(luma, dtype=np.float32)
        if prepared is None:
            if g_lo is None:
                g_lo = self.g_lo(_luma_rgb(l) if l.ndim == 3 else l)
            prepared = self.prepare(alpha_lo, g_lo)
        maps, flat = prepared
        H, W = self.hi
        first = self.prev_a is None
        out = np.empty(self.hi, np.float32)
        keys = [(i, j) for i in range(len(self.ys)) for j in range(len(self.xs))]
        consts: dict[tuple[int, int], float] = {}
        todo = []
        for ij in keys:
            c = flat[ij]
            if c is not None and (first or self.prev_c.get(ij) == c):
                consts[ij] = c
            else:
                todo.append(ij)
        for ij, c in consts.items():
            i, j = ij
            out[self.ys[i] : self.ys[i] + self.tile, self.xs[j] : self.xs[j] + self.tile] = np.float32(c)
        self._add("lo", time.perf_counter() - t0, time.thread_time() - c0)
        h = 0 if first else self.halo_t
        prev_l, prev_a = self.prev_l, self.prev_a

        def stage1(chunk: list[tuple[int, int]]) -> tuple[list, tuple, tuple]:
            s0, k0_ = time.perf_counter(), time.thread_time()
            ry, cx = self._idx(chunk, h)
            iy, ix = (ry[:, h : h + self.tile], cx[:, h : h + self.tile]) if h else (ry, cx)
            if self.interp:  # `_resize`: the column pass on the low-res rows a tile reads, then the row pass
                lh, lw = maps.shape[:2]
                start = self._rwin[[i for i, _ in chunk], 0]
                K = int((self._rwin[[i for i, _ in chunk], 1] - start).max()) + 1
                wr = np.minimum(start[:, None] + np.arange(K), lh - 1)[:, :, None]  # (n, K, 1)
                c0, c1, cw = self.c0[ix][:, None, :], self.c1[ix][:, None, :], self.cw[ix][:, None, :, None]
                flat4 = maps.reshape(-1, 4)
                col = np.take(flat4, wr * lw + c0, axis=0)  # (n, K, T, 4)
                d = np.take(flat4, wr * lw + c1, axis=0)
                d -= col
                d *= cw
                col += d
                n, T = col.shape[0], col.shape[2]
                rows = col.reshape(n * K, T * 4)  # whole rows: a row take (take_along_axis is 20x slower here)
                base = (np.arange(n) * K - start)[:, None]
                top = np.take(rows, (self.r0[iy] + base).ravel(), axis=0).reshape(n, -1, T, 4)  # (n, T, T, 4)
                bot = np.take(rows, (self.r1[iy] + base).ravel(), axis=0).reshape(n, -1, T, 4)
                bot -= top
                bot *= self.rw[iy][:, :, None, None]
                top += bot
                m = top
            else:
                m = maps[iy[:, :, None], ix[:, None, :]]
            lt = self._lum(l, iy, ix)
            q = m[..., 0] * lt + m[..., 1]
            at = np.clip(q, m[..., 2], m[..., 3]).astype(np.float32, copy=False)
            s1, k1_ = time.perf_counter(), time.thread_time()
            at = np.clip(at, 0.0, 1.0)  # temporal_filter's own clip (a no-op here, kept for parity)
            if first:
                ot = at
            else:
                diff = np.abs(self._lum(l, ry, cx) - self._lum(prev_l, ry, cx))
                dd = _box_tiles(diff, _MOTION_BLUR)[:, h:-h, h:-h]
                w = np.clip(_W_MIN + _W_GAIN * dd, _W_MIN, 1.0)
                w = 1.0 - self.s * (1.0 - w)
                pa = self._gather(prev_a, iy, ix)
                ot = np.clip(pa + w * (at - pa), 0.0, 1.0).astype(np.float32, copy=False)
            self._put(out, chunk, ot)
            mask = self._mask(chunk)
            v = np.where(mask, ot, ot[:, :1, :1])  # the padding takes the tile's first pixel, always inside
            v0, v1 = v.min(axis=(1, 2)), v.max(axis=(1, 2))
            mid = self._mid(v0, v1)
            ok = self._within(v0, v1).tolist()
            res = [float(m) if k else None for k, m in zip(ok, mid.tolist())]
            return res, (s1 - s0, k1_ - k0_), (time.perf_counter() - s1, time.thread_time() - k1_)

        for chunk_res in self._chunked(lambda c: (c, stage1(c)), todo):
            chunk, (res, tu, tt) = chunk_res
            self._add("upsample", *tu)
            self._add("temporal", *tt)
            for ij, c in zip(chunk, res):
                if c is not None:
                    consts[ij] = c
        q16 = np.empty(self.hi, "<u2")
        ni, nj = len(self.ys), len(self.xs)
        cache: dict[float, np.ndarray] = {}
        # a tile is filled when it and its 3x3 neighbours (those inside the frame) are the same constant
        cv = np.full((ni, nj), np.nan)
        for (i, j), c in consts.items():
            cv[i, j] = c
        known = ~np.isnan(cv)
        lo_n = ndi.minimum_filter(np.where(known, cv, -1.0), size=3, mode="nearest")
        hi_n = ndi.maximum_filter(np.where(known, cv, 2.0), size=3, mode="nearest")
        same = known & (lo_n == hi_n)
        fill = [((int(i), int(j)), consts[(int(i), int(j))]) for i, j in zip(*np.nonzero(same))]
        todo2 = [(int(i), int(j)) for i, j in zip(*np.nonzero(~same))]
        for ij, c in fill:
            if c not in cache:  # a Gaussian of a constant region, exactly as a computed tile's
                k = 2 * self.rad + 1
                one = np.full((1, k, k), np.float32(c), np.float32)
                if self.px > 0:
                    one = np.clip(_gauss_tiles(one, self.px, self.rad), 0.0, 1.0).astype(np.float32)
                cache[c] = _quant(one)[0, self.rad, self.rad]
            i, j = ij
            q16[self.ys[i] : self.ys[i] + self.tile, self.xs[j] : self.xs[j] + self.tile] = cache[c]

        def stage2(chunk: list[tuple[int, int]]) -> tuple[float, float]:
            s0, k0_ = time.perf_counter(), time.thread_time()
            hf = self.rad
            ry, cx = self._idx(chunk, hf)
            blk = self._gather(out, ry, cx)
            if self.px > 0:
                g = _gauss_tiles(blk, self.px, hf)
                ft = np.clip(g[:, hf : hf + self.tile, hf : hf + self.tile], 0.0, 1.0).astype(np.float32, copy=False)
            else:
                ft = blk
            self._put(q16, chunk, _quant(ft))
            return time.perf_counter() - s0, time.thread_time() - k0_

        done = self._chunked(stage2, todo2)
        self._add("feather", float(sum(d for d, _ in done)), float(sum(c for _, c in done)))
        self.tiles += len(keys)
        self.computed += len(todo2)
        self.prev_l, self.prev_a, self.prev_c = l, out, consts
        return q16
