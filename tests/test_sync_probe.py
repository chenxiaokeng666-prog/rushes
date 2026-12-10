"""The lip-sync probe's lag estimator: a delayed copy of a speech-like envelope is found at its delay."""

from pathlib import Path

import numpy as np
import pytest

from rushes.sync_probe import FPS, NATURAL_LEAD_MS, lag_frames, measure, video_delay_ms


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


def test_measure_accepts_an_injected_picture_signal_and_finds_known_frame_delay(monkeypatch):
    """Synthetic moving-square brightness follows a syllable envelope six frames late; no face model is involved."""
    rng = np.random.default_rng(4)
    n = int(12 * FPS)
    env = np.convolve(rng.random(n), np.ones(4) / 4, mode="same")
    picture = np.roll(env, 6)
    frames = np.zeros((n, 2, 2, 3), np.float32)
    frames[:, 0, 0, :] = picture[:, None]
    hop = 16000 // int(FPS)
    audio = np.repeat(env, hop).astype(np.float32)
    monkeypatch.setattr("rushes.sync_probe._probe_duration", lambda _path: 80.0)
    monkeypatch.setattr("rushes.sync_probe._frames", lambda *_args: frames)
    monkeypatch.setattr("rushes.sync_probe._audio", lambda *_args: audio)

    def square_brightness(decoded: np.ndarray) -> np.ndarray:
        return decoded[:, 0, 0, 0]

    got = measure(Path("synthetic.mp4"), windows=6, window=12, signal_extractor=square_brightness)
    assert got["used"] == 6 and got["lag_ms"] == 200 and got["spread_frames"] == 0
    assert video_delay_ms(got, FPS) == pytest.approx(333, abs=1)
    assert NATURAL_LEAD_MS == -133


def test_video_delay_requires_four_consistent_strong_windows():
    base = {"lag_ms": 200, "spread_frames": 0, "low_confidence": False}
    assert video_delay_ms(base | {"used": 3}, 30) is None
    assert video_delay_ms(base | {"used": 4, "spread_frames": 3}, 30) is None
    assert video_delay_ms(base | {"used": 4}, 30) == 333
    assert video_delay_ms(base | {"used": 4, "low_confidence": True}, 30) is None
