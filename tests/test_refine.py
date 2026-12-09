"""Alpha refinement for coarse mattes (rushes.picture.refine)."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import ndimage as ndi

from rushes.picture.refine import BAND_HI, BAND_LO, METHODS, refine


def _scene(h: int = 120, w: int = 160, seed: int = 0):
    """A bright wall and a dark-shirted subject with a sharp vertical edge; the true alpha, and a coarse matte (the
    truth blurred wide, as a low-resolution matte upsampled looks)."""
    rng = np.random.default_rng(seed)
    truth = np.zeros((h, w), np.float32)
    truth[:, w // 2 :] = 1.0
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
    assert band(out) < band(coarse) / 3
    assert np.abs(out - truth).mean() < np.abs(coarse - truth).mean() / 3


@settings(max_examples=40, deadline=None)
@given(
    seed=st.integers(0, 10_000),
    blur=st.floats(0.5, 8.0),
    noise=st.floats(0.0, 40.0),
)
def test_refine_keeps_sure_pixels_and_range(seed, blur, noise):
    """Only the soft band changes: alpha 1 stays exactly 1, alpha at or below the band's floor stays as it was, and the
    result lies in [0, 1]."""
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
    assert (out[40:70, 10:40] == 0.0).all()
    edge = refine(rgb, np.where(np.arange(320)[None, :] < 60, 0.0, coarse).astype(np.float32), "colour")
    assert np.array_equal(out[:, 60:], edge[:, 60:])
