"""Alpha refinement for coarse mattes (rushes.picture.refine)."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import ndimage as ndi

from rushes.picture.refine import (
    BAND_HI,
    BAND_LO,
    KEEP_ABOVE,
    MAX_AREA_LOSS,
    MAX_BLOCKINESS,
    METHODS,
    blockiness,
    refine,
    refine_checks,
)


def _scene(h: int = 120, w: int = 160, seed: int = 0):
    """A bright wall and a dark-shirted subject with a sharp vertical edge; the true alpha, and a coarse matte (the
    truth blurred wide, as a low-resolution matte upsampled looks)."""
    rng = np.random.default_rng(seed)
    truth = np.zeros((h, w), np.float32)
    truth[:, w // 2 + 3 :] = 1.0  # off the block grid
    wall = np.array([230, 225, 210], np.float32)
    shirt = np.array([60, 70, 110], np.float32)
    rgb = truth[..., None] * shirt + (1 - truth[..., None]) * wall + rng.normal(0, 2, (h, w, 3))
    coarse = np.clip(ndi.gaussian_filter(truth, 3.0), 0, 1)
    coarse[coarse > 0.995] = 1.0
    coarse[coarse < 0.005] = 0.0
    return np.clip(rgb, 0, 255).astype(np.uint8), truth, coarse.astype(np.float32)


def test_refine_sharpens_a_blurred_edge():
    """Against a clear colour difference the band comes back close to the true edge: narrower and nearer the truth."""
    rgb, truth, coarse = _scene()
    out = refine(rgb, coarse, "colour")
    band = lambda a: int(((a > BAND_LO) & (a < BAND_HI)).sum())  # noqa: E731
    assert band(out) < band(coarse)
    assert np.abs(out - truth).mean() < np.abs(coarse - truth).mean() / 2


@settings(max_examples=40, deadline=None)
@given(
    seed=st.integers(0, 10_000),
    blur=st.floats(0.5, 8.0),
    noise=st.floats(0.0, 40.0),
)
def test_refine_keeps_sure_pixels_and_range(seed, blur, noise):
    """Only the soft band changes: alpha 1 stays exactly 1, alpha at or below the band's floor stays as it was, no pixel
    crosses the matte's 0.5 contour, and the result lies in [0, 1]."""
    rng = np.random.default_rng(seed)
    h, w = 48, 64
    blobs = ndi.gaussian_filter(rng.random((h, w)).astype(np.float32), 4.0)
    a = np.clip(ndi.gaussian_filter((blobs > np.median(blobs)).astype(np.float32), blur), 0, 1)
    a[a > 0.99] = 1.0
    rgb = np.clip(rng.normal(128, 50, (h, w, 3)) + noise * rng.normal(0, 1, (h, w, 3)), 0, 255).astype(np.uint8)
    out = refine(rgb, a, "colour")
    assert out.dtype == np.float32 and out.shape == a.shape
    assert (out[a >= 1.0] == 1.0).all()
    assert (out[a <= BAND_LO] == a[a <= BAND_LO]).all()
    assert (out >= 0).all() and (out <= 1).all()
    assert np.array_equal(out >= 0.5, a >= 0.5)  # never across the matte's own 0.5 contour
    assert (out[a > KEEP_ABOVE] >= a[a > KEEP_ABOVE]).all()  # what the matte is sure of is never lowered


def test_refine_is_deterministic_and_pure():
    rgb, _, coarse = _scene(seed=3)
    keep = coarse.copy()
    a, b = refine(rgb, coarse, "colour"), refine(rgb, coarse, "colour")
    assert np.array_equal(a, b) and np.array_equal(coarse, keep)


def test_off_and_no_band_return_the_input():
    rgb, _, coarse = _scene()
    assert np.array_equal(refine(rgb, coarse, "off"), coarse)
    hard = (coarse > 0.5).astype(np.float32)
    assert np.array_equal(refine(rgb, hard, "colour"), hard)
    assert "colour" in METHODS


def test_similar_colours_keep_the_coarse_alpha():
    """Where subject and background have the same colour nothing can be told from colour: the band stays as it was."""
    rgb, truth, coarse = _scene()
    flat = np.full_like(rgb, 128)
    assert np.allclose(refine(flat, coarse, "colour"), coarse, atol=1e-6)


def test_a_soft_blob_far_from_the_subject_becomes_background():
    """A coarse matte sometimes keeps a soft blob on an object well away from the person (a globe beside an outstretched
    hand): band pixels with no sure subject within the widest box are not an edge of the subject, so they go to 0;
    the subject's own edge is refined as before."""
    rgb, truth, coarse = _scene(h=120, w=320)
    coarse = coarse.copy()
    coarse[40:70, 10:40] = 0.4  # a stray blob 120 px from the subject's edge (radius 4 at 320 wide: boxes reach 16 px)
    out = refine(rgb, coarse, "colour")
    assert (out[40:70, 10:40] <= BAND_LO).all()
    edge = refine(rgb, np.where(np.arange(320)[None, :] < 60, 0.0, coarse).astype(np.float32), "colour")
    assert np.allclose(out[:, 80:], edge[:, 80:], atol=0.01)


def test_refined_edge_passes_the_harm_checks():
    rgb, truth, coarse = _scene(h=120, w=320)
    out = refine(rgb, coarse, "colour")
    c = refine_checks(coarse, out)
    assert c["area_loss"] <= MAX_AREA_LOSS and c["blockiness"] <= MAX_BLOCKINESS


def test_blocky_matte_fails_the_blockiness_check():
    """A matte drawn in tiles (pixels repeated 8x8, as a per-tile model with no blending gives) must fail."""
    yy, xx = np.mgrid[0:128, 0:320]
    disc = (((xx - 161.3) / 70) ** 2 + ((yy - 63.7) / 45) ** 2 <= 1).astype(np.float32)
    coarse = np.clip(ndi.gaussian_filter(disc, 3.0), 0, 1)  # a smooth, curved matte edge
    tiles = np.repeat(np.repeat(coarse[::8, ::8], 8, 0), 8, 1)[:128, :320]
    assert blockiness(coarse) < 1.2
    c = refine_checks(coarse, tiles)
    assert c["blockiness"] > MAX_BLOCKINESS


def test_cropped_subject_fails_the_area_check():
    """A refinement that cuts the top of the head away (subject set to background) must fail, whatever the blur's
    band gate says."""
    rgb, truth, coarse = _scene(h=120, w=320)
    cut = coarse.copy()
    cut[:20, :] = 0.0  # the crown gone
    c = refine_checks(coarse, cut, (slice(0, 120), slice(140, 320)))
    assert c["area_loss"] > MAX_AREA_LOSS


def test_refine_off_key_never_selects_an_engine():
    """matte.refine off (the default) or unset: the key needs no engine, so it never asks a (possibly busy) worker."""
    import types

    from rushes.stages.matte import _key_values

    calls = []

    def select(family, **kw):  # noqa: ANN001, ANN003
        calls.append((family, kw.get("probe", False)))
        return types.SimpleNamespace(manifest=types.SimpleNamespace(id="matte/mediapipe-selfie"))

    ctx = types.SimpleNamespace(engines=types.SimpleNamespace(select=select))
    consumer = {"matte.enabled": True, "matte.engine": "auto", "bokeh.enabled": True}
    for raw in ("off", None):
        vals = consumer | ({"matte.refine": raw} if raw else {})
        assert "matte.refine" not in _key_values(ctx, vals)
    assert calls == []
    assert _key_values(ctx, consumer | {"matte.refine": "colour"})["matte.refine"] == "colour" and calls == []
    _key_values(ctx, consumer | {"matte.refine": "auto"})
    assert calls == [("matte", True)]  # auto resolves against the engine in front, probing only
