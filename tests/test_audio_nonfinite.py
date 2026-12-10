"""The voice chain never produces NaN/Inf (finding 12): loud-then-silent and clipped input, the property over any finite
input, and the audio stage's guard on non-finite buses."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import soundfile as sf
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from scipy import signal

from .conftest import has_ffmpeg

SR = 48000


def clipped_voice(dur: float = 6.0, peak: float = 2.01, seed: int = 0, silence: float = 1.0) -> np.ndarray:
    """A voice-like signal (harmonic syllables with sibilant bursts) driven over full scale and hard-clipped at
    ``peak`` (float, so above 1.0 survives), between runs of digital silence: the shape of a hot OBS mic track."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * SR)) / SR
    ph = 2 * np.pi * np.cumsum(120 + 20 * np.sin(2 * np.pi * 0.7 * t)) / SR
    x = sum(np.sin(k * ph) / k for k in range(1, 30)) * (np.sin(2 * np.pi * 2.5 * t) > 0)
    s = signal.sosfilt(signal.butter(4, [5000, 9000], "bandpass", fs=SR, output="sos"), rng.standard_normal(len(t)))
    x = x + 3 * s * (np.sin(2 * np.pi * 0.9 * t) > 0.9)
    x = np.clip(x / np.abs(x).max() * peak * 1.5, -peak, peak)  # flat tops: clipped
    z = np.zeros(int(silence * SR))
    return np.concatenate([z, x, z]).astype(np.float32)


def test_rms_env_is_finite_after_loud_audio_then_digital_silence():
    from rushes.audio.dsp import rms_env_db

    x = clipped_voice(3.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        e = rms_env_db(x, round(0.005 * SR))
    assert np.isfinite(e).all()
    assert e[-SR // 2 :].max() < -120  # digital silence reads as (running-sum residue) silence, never NaN


def test_deesser_on_clipped_input_is_finite():
    """Regression (finding 12): stages.deesser.max_db came out NaN on a clipped take (RuntimeWarning in dsp log10)."""
    from rushes.audio.chain import deesser

    x = clipped_voice()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        y, info = deesser(x, SR)
    assert np.isfinite(info["max_db"])
    assert np.isfinite(y).all()
    assert np.abs(y).max() <= np.abs(x).max() + 1e-3


def test_block_power_is_never_negative():
    from rushes.audio.dsp import integrated_loudness, momentary

    x = clipped_voice(3.0, silence=2.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        m = momentary(x, SR)
        i = integrated_loudness(x, SR)
    assert np.isfinite(m).all() and np.isfinite(i)


pytestmark = pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")


def _finish(tmp_path, x: np.ndarray, words=None, **cfg):  # noqa: ANN001, ANN202
    from rushes.audio.chain import finish

    src = tmp_path / "voice.wav"
    sf.write(src, x, SR, subtype="FLOAT")
    rep = finish(src, words or [], {"denoise": "off", **cfg}, tmp_path / "work")
    buses = {k: sf.read(tmp_path / "work" / f"{k}.wav", dtype="float32")[0] for k in ("voice_bus", "fx_bus", "mix")}
    return rep, buses


def test_finish_on_clipped_take_is_finite_and_prescaled(tmp_path):
    x = clipped_voice()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        rep, buses = _finish(tmp_path, x)
    for name, b in buses.items():
        assert np.isfinite(b).all(), name
    assert np.abs(buses["mix"]).max() <= 1.0
    S = rep["stages"]
    assert np.isfinite(S["deesser"]["max_db"])
    assert S["input_prescale_db"] == pytest.approx(-20 * np.log10(2.01), abs=0.05)
    assert any("pre-scale" in s for s in rep["steps"])
    assert any("clipped" in w for w in rep["warnings"])
    assert rep["voice"]["crest"] == rep["voice"]["crest"]  # not NaN


def _signal(kind: str, n: int, amp: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SR
    if kind == "silence":
        x = np.zeros(n)
    elif kind == "dc":
        x = np.ones(n)
    elif kind == "impulse":
        x = np.zeros(n)
        x[n // 2] = 1.0
    elif kind == "noise":
        x = rng.standard_normal(n)
    elif kind == "sine":
        x = np.sin(2 * np.pi * 220 * t)
    else:  # clipped voice
        x = clipped_voice(n / SR, peak=1.0, seed=seed, silence=0.0)[:n]
        x = np.pad(x, (0, n - len(x)))
    return (x * amp).astype(np.float32)


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    kind=st.sampled_from(["silence", "dc", "impulse", "noise", "sine", "voice"]),
    dur=st.sampled_from([0.05, 0.3, 1.0, 2.5]),
    amp=st.sampled_from([0.0, 1e-6, 0.05, 1.0, 2.01, 40.0]),
    head=st.sampled_from([0.0, 0.5]),
    seed=st.integers(0, 3),
)
def test_finish_output_is_finite_and_bounded_for_any_finite_input(tmp_path, kind, dur, amp, head, seed):
    """Property: whatever finite signal goes in (silent, DC, an impulse, clipped, far over full scale, very short), every
    bus is finite and the mix stays within full scale."""
    x = np.concatenate([np.zeros(int(head * SR), np.float32), _signal(kind, max(1, int(dur * SR)), amp, seed)])
    _rep, buses = _finish(tmp_path, x)
    for name, b in buses.items():
        assert np.isfinite(b).all(), name
    assert np.abs(buses["mix"]).max() <= 1.0


def test_finish_zeroes_a_few_stray_nans_and_fails_on_many(tmp_path):
    from rushes.audio.chain import NonFiniteAudio

    x = clipped_voice(3.0)
    x[1000:1003] = np.nan
    rep, buses = _finish(tmp_path, x)
    assert all(np.isfinite(b).all() for b in buses.values())
    assert rep["stages"]["nonfinite"][0]["step"] == "input"
    x[: len(x) // 2] = np.inf
    with pytest.raises(NonFiniteAudio, match="input"):
        _finish(tmp_path, x)
