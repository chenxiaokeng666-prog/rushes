"""The lip-sync probe's lag estimator: a delayed copy of a speech-like envelope is found at its delay."""

import numpy as np

from rushes.sync_probe import FPS, lag_frames


def test_lag_frames_finds_a_picture_delay_in_either_direction():
    rng = np.random.default_rng(1)
    n = int(20 * FPS)
    env = np.convolve(rng.random(n), np.ones(4) / 4, mode="same")  # syllable-like bursts
    for delay in (-6, 0, 6):
        motion = np.roll(env, delay) + 0.2 * rng.standard_normal(n)  # positive delay: the picture moves later
        lag, corr, ratio = lag_frames(motion, env)
        assert lag == delay and corr > 0.3 and ratio > 2


def test_lag_frames_ignores_frames_without_a_face():
    rng = np.random.default_rng(2)
    n = int(20 * FPS)
    env = np.convolve(rng.random(n), np.ones(4) / 4, mode="same")
    motion = np.roll(env, 4)
    motion[:60] = np.nan
    assert lag_frames(motion, env)[0] == 4
