"""Properties of the temporal alpha filter and the guided upsample (V1)."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from scipy import ndimage as ndi

from rushes.picture.alpha import feather, guided_upsample, temporal_filter

_unit = st.floats(0.0, 1.0, width=32)
_frame = hnp.arrays(np.float32, (12, 16), elements=_unit)


@st.composite
def const_alpha(draw):
    return np.full((12, 16), draw(_unit), dtype=np.float32)


@st.composite
def alpha_sequences(draw):
    n = draw(st.integers(1, 6))
    return [draw(_frame) for _ in range(n)]


@given(const_alpha(), st.floats(0, 1), _frame)
def test_constant_matte_is_fixed_point(a, s, luma):
    out = list(temporal_filter([a] * 5, [luma] * 5, s))
    assert len(out) == 5
    assert all(np.allclose(x, a, atol=1 / 255) for x in out)


@settings(deadline=None)
@given(alpha_sequences(), st.floats(0, 1))
def test_output_in_unit_interval(seq, s):
    lumas = [np.full_like(seq[0], 0.5) for _ in seq]
    for x in temporal_filter(seq, lumas, s):
        assert x.dtype == np.float32 and x.shape == seq[0].shape
        assert x.min() >= 0.0 and x.max() <= 1.0


def test_static_input_change_bounded():
    rng = np.random.default_rng(1)
    base = np.zeros((64, 64), np.float32)
    base[16:48, 16:48] = 1.0
    base = ndi.gaussian_filter(base, 1.5)  # soft edge: many pixels sit near 0.5
    luma = np.full((64, 64), 0.4, np.float32)
    raw = [np.clip(base + rng.normal(0, 0.15, base.shape), 0, 1).astype(np.float32) for _ in range(40)]
    out = list(temporal_filter(raw, [luma] * 40, 1.0))

    def mean_delta(seq):
        return float(np.mean([np.abs(b - a).mean() for a, b in zip(seq[1:-1], seq[2:])]))

    before, after = mean_delta(raw), mean_delta(out)
    assert after <= 0.5 * before, (before, after)

    def crossing_share(seq):  # the matte_stability gate metric: pixels crossing 0.5 per frame
        return float(np.mean([((a > 0.5) != (b > 0.5)).mean() for a, b in zip(seq[1:], seq[2:])]))

    assert crossing_share(out) <= 0.01, (crossing_share(raw), crossing_share(out))


def _disc(shape, cx, cy, r):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    d = np.hypot(xx - cx, yy - cy)
    return np.clip(r + 0.5 - d, 0, 1).astype(np.float32)


def _centroid(a):
    yy, xx = np.mgrid[: a.shape[0], : a.shape[1]]
    s = a.sum()
    return (xx * a).sum() / s, (yy * a).sum() / s


def test_motion_never_lags():
    shape = (96, 128)
    truth = [(20 + 3 * t, 48) for t in range(30)]
    frames = [_disc(shape, x, y, 12) for x, y in truth]
    # separate luma: a lower-contrast disc over a fixed textured background
    bg = ndi.gaussian_filter(np.random.default_rng(7).random(shape).astype(np.float32), 1.0) * 0.3 + 0.15
    lumas = [(bg * (1 - a) + 0.65 * a).astype(np.float32) for a in frames]
    out = list(temporal_filter(frames, lumas, 1.0))
    for (tx, ty), a in zip(truth, out):
        cx, cy = _centroid(a)
        assert abs(cx - tx) <= 1.0 and abs(cy - ty) <= 1.0


def test_guided_upsample_respects_clamp():
    rng = np.random.default_rng(3)
    lo = np.clip(_disc((40, 60), 30, 20, 10) + rng.normal(0, 0.1, (40, 60)), 0, 1).astype(np.float32)
    guide = rng.random((80, 120)).astype(np.float32)
    for g in (guide, np.stack([guide] * 3, axis=-1)):
        out = guided_upsample(lo, g, r=3, eps=1e-3)
        assert out.shape == (80, 120) and out.dtype == np.float32
        lo_min = ndi.minimum_filter(lo, size=3)
        lo_max = ndi.maximum_filter(lo, size=3)
        up = lambda x: ndi.zoom(x, 2, order=1)  # noqa: E731
        # clamp is evaluated with the same bilinear upsample the module uses
        assert (out >= up(lo_min) - 1e-4).all() and (out <= up(lo_max) + 1e-4).all()
        assert out.min() >= 0 and out.max() <= 1


def test_guided_upsample_follows_guide_edge():
    """The upsampled edge snaps to the full-resolution luma edge, inside the clamp."""
    hi = np.zeros((64, 64), np.float32)
    hi[:, 33:] = 1.0  # true edge at x=33
    lo = np.zeros((32, 32), np.float32)
    lo[:, 16:] = 1.0  # coarse edge at x=32 (hi coords)
    out = guided_upsample(lo, hi, r=2, eps=1e-4)
    assert out[:, 32].mean() < 0.5 < out[:, 34].mean()


def test_feather_blurs_and_preserves_range():
    a = np.zeros((32, 32), np.float32)
    a[:, 16:] = 1.0
    f = feather(a, 0.8)
    assert f.dtype == np.float32 and 0 <= f.min() and f.max() <= 1
    assert 0 < f[16, 15] < 1 and abs(f.sum() - a.sum()) < 1.0
    assert np.array_equal(feather(a, 0), a)


# ---------------------------------------------------------------------------------------- MattePost (tiled, W43)
def _reference(alphas, lumas, r, eps, s, px):
    """The whole-frame path `run_matte` used before 0.3.0rc2: guided_upsample -> temporal_filter -> feather -> uint16."""
    ups = [guided_upsample(a, y, r, eps) for a, y in zip(alphas, lumas)]
    return [np.rint(np.clip(feather(x, px), 0.0, 1.0) * 65535.0).astype("<u2") for x in temporal_filter(ups, lumas, s)]


@st.composite
def matte_clips(draw):
    """Low-resolution mattes with solid regions (0, 1, or another level), a soft band and noise, over a noisy luma."""
    lh, lw = draw(st.integers(4, 12)), draw(st.integers(4, 16))
    fy, fx = draw(st.sampled_from([1, 2, 3])), draw(st.sampled_from([1, 2, 3, 4]))
    H, W = lh * fy + draw(st.integers(0, 2)), lw * fx + draw(st.integers(0, 3))
    n = draw(st.integers(1, 4))
    seed = draw(st.integers(0, 2**31 - 1))
    level = draw(st.sampled_from([0.0, 1.0, 0.25]))
    rng = np.random.default_rng(seed)
    alphas, lumas = [], []
    base = np.full((lh, lw), level, np.float32)
    base[: lh // 2, : lw // 2] = 1.0 - level
    for _ in range(n):
        a = base.copy()
        if draw(st.booleans()):
            i, j = rng.integers(0, lh), rng.integers(0, lw)
            a[i, j] = rng.random()
        alphas.append(a)
        y = (0.3 + 0.4 * rng.random((H, W))).astype(np.float32)
        lumas.append(y)
    return alphas, lumas


@settings(deadline=None, max_examples=80)
@given(
    matte_clips(),
    st.floats(0, 1),
    st.sampled_from([0.0, 0.5, 1.6]),
    st.sampled_from([2, 3]),
    st.sampled_from([16, 24]),
    st.booleans(),
    st.booleans(),
)
def test_mattepost_matches_whole_frame_path(clip, s, px, r, tile, opencv, rgb):
    """Tiled, partly skipped post-processing gives the whole-frame result: at most one 16-bit level apart anywhere (the
    box blur and the Gaussian round differently by where a line starts, or in OpenCV's SIMD order), and nearly always
    identical. With and without OpenCV, and given the frame's luma or its RGB (the luma then computed per tile)."""
    import rushes.picture.alpha as alpha_mod
    from rushes.picture.alpha import MattePost

    if opencv and alpha_mod._cv2 is None:
        return
    alphas, lumas = clip
    frames = lumas
    if rgb:  # an RGB frame whose luma is the clip's (to float32 rounding): grey levels
        frames = [np.repeat(np.rint(y * 255).astype(np.uint8)[..., None], 3, axis=2) for y in lumas]
        lumas = [alpha_mod._luma_rgb(f) for f in frames]
    ref = _reference(alphas, lumas, r, 1e-3, s, px)
    saved = alpha_mod._cv2
    try:
        alpha_mod._cv2 = saved if opencv else None
        post = MattePost(lumas[0].shape, alphas[0].shape, r, 1e-3, s, px, tile=tile)
        got = [post.push(a, y) for a, y in zip(alphas, frames)]
    finally:
        alpha_mod._cv2 = saved
    for g, e in zip(got, ref):
        assert g.dtype == np.dtype("<u2") and g.shape == e.shape
        assert np.abs(g.astype(np.int32) - e.astype(np.int32)).max() <= 1


def test_mattepost_skips_constant_tiles_exactly():
    """A matte that is solid subject on the left and empty on the right computes only the tiles near the edge, and
    every filled tile equals the whole-frame result bit for bit, with a thread pool."""
    from concurrent.futures import ThreadPoolExecutor

    from rushes.picture.alpha import MattePost

    rng = np.random.default_rng(3)
    lo = np.zeros((36, 64), np.float32)
    lo[:, :30] = 1.0
    lo[:, 30] = 0.6
    alphas = [lo] * 4
    lumas = [(0.2 + 0.6 * rng.random((144, 256))).astype(np.float32) for _ in alphas]
    ref = _reference(alphas, lumas, 2, 1e-3, 0.6, 0.8)
    with ThreadPoolExecutor(4) as pool:
        post = MattePost((144, 256), (36, 64), 2, 1e-3, 0.6, 0.8, pool, tile=16)
        got = [post.push(a, y) for a, y in zip(alphas, lumas)]
    assert post.computed < post.tiles / 3
    for g, e in zip(got, ref):
        assert np.abs(g.astype(np.int32) - e.astype(np.int32)).max() <= 1
        assert np.array_equal(g[:, :96], e[:, :96]) and np.array_equal(g[:, 160:], e[:, 160:])


@settings(deadline=None, max_examples=60)
@given(matte_clips(), st.floats(0, 1), st.sampled_from([0.0, 1.6]), st.integers(1, 8), st.integers(0, 2**31 - 1))
def test_mattepost_near_fill_stays_within_its_tolerance(clip, s, px, levels, seed):
    """Near-constant tiles (values spanning at most ``near``) are filled with their midpoint: every output sample stays
    within 2 x near + 1 16-bit levels of the exact path (the temporal blend contracts any carried error by at least
    0.4 per frame)."""
    from rushes.picture.alpha import MattePost

    alphas, lumas = clip
    rng = np.random.default_rng(seed)
    noisy = [np.clip(a + rng.integers(0, levels + 1, a.shape) / 65535.0, 0, 1).astype(np.float32) for a in alphas]
    exact = MattePost(lumas[0].shape, alphas[0].shape, 2, 1e-3, s, px, tile=16)
    near = MattePost(lumas[0].shape, alphas[0].shape, 2, 1e-3, s, px, tile=16, near=levels / 65535)
    for a, y in zip(noisy, lumas):
        e, g = exact.push(a, y), near.push(a, y)
        assert np.abs(e.astype(np.int32) - g.astype(np.int32)).max() <= 2 * levels + 1


@settings(deadline=None, max_examples=200)
@given(st.integers(0, 65535 - 4), st.integers(0, 4))
def test_mattepost_near_fill_takes_every_span_of_at_most_near_levels(lo, span):
    """The near-fill test runs on the 16-bit grid: an exact span of ``near`` levels (e.g. 253-257) is always filled,
    whatever float32 rounding does to the difference, and one more level never is."""
    from rushes.picture.alpha import MattePost

    p = MattePost((32, 32), (8, 8), 2, 1e-3, 0.6, 0.0, tile=16, near=4 / 65535)
    mn = np.full((8, 8), np.float32(lo) / np.float32(65535), np.float32)
    mx = np.full((8, 8), np.float32(lo + span) / np.float32(65535), np.float32)
    assert all(v is not None for v in p._flat(mn, mx).values())
    if lo + 5 <= 65535:
        mx5 = np.full((8, 8), np.float32(lo + 5) / np.float32(65535), np.float32)
        assert all(v is None for v in p._flat(mn, mx5).values())
