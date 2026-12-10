"""Slow speech levelling, the optional AIR shelf, and their informational QA measurements."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy import signal

from rushes.artifacts import write_artifact
from rushes.audiolab import dynamics_gates, tone_ratios

from .conftest import has_ffmpeg

SR = 48000
pytestmark = pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")


def varied_speech(seed: int = 62) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Speech-like modulated noise at four phrase levels, with two-second room-tone pauses."""
    rng = np.random.default_rng(seed)
    phrase_s, pause_s = 8.0, 2.0
    levels = (-28.0, -17.0, -25.0, -15.0)
    n = round(len(levels) * (phrase_s + pause_s) * SR)
    room = np.float32(10 ** (-72 / 20))
    x = rng.standard_normal(n).astype(np.float32) * room
    words = []
    sos = signal.butter(4, [90, 9000], "bandpass", fs=SR, output="sos")
    for k, level_db in enumerate(levels):
        a = k * (phrase_s + pause_s) + 1.0
        b = a + phrase_s
        i0, i1 = round(a * SR), round(b * SR)
        t = np.arange(i1 - i0) / SR
        noise = signal.sosfilt(sos, rng.standard_normal(i1 - i0)).astype(np.float32)
        syllables = 0.3 + 0.7 * np.sin(2 * np.pi * 2.7 * t) ** 2
        edge = signal.windows.tukey(len(t), alpha=0.08)
        burst = noise * syllables * edge
        burst *= np.float32(10 ** (level_db / 20) / (np.sqrt(np.mean(burst.astype(np.float64) ** 2)) + 1e-12))
        x[i0:i1] += burst
        words.append((a, b))
    return x, words


def _band_power(x: np.ndarray, lo: float, hi: float) -> float:
    f, p = signal.welch(x.astype(np.float64), SR, nperseg=8192)
    return float(p[(f >= lo) & (f < hi)].sum())


def test_speech_leveller_moves_lra_toward_target_without_raising_pauses():
    from rushes.audio.chain import speech_leveller
    from rushes.audiolab import speech_dynamics

    x, words = varied_speech()
    before = speech_dynamics(x, SR, words)
    y, info = speech_leveller(x, SR, words, target_lra=4.0)
    after = speech_dynamics(y, SR, words)
    assert before["voice_lra"] > 7.0
    assert abs(after["voice_lra"] - 4.0) < abs(before["voice_lra"] - 4.0)
    assert after["voice_lra"] <= 5.5
    assert info["before_lra"] == pytest.approx(before["voice_lra"], abs=0.05)
    assert info["after_lra"] == pytest.approx(after["voice_lra"], abs=0.05)
    assert -6.0 <= info["gain_min_db"] <= info["gain_max_db"] <= 6.0

    active = np.zeros(len(x), bool)
    for a, b in words:
        active[round(a * SR) : round(b * SR)] = True
    # Positive riding gain is gated to the words. Room tone in every pause is bit-for-bit unchanged.
    assert np.array_equal(y[~active], x[~active])


def test_speech_leveller_gain_curve_has_a_bounded_slope():
    from rushes.audio.chain import SPEECH_LEVEL_MAX_SLOPE, speech_leveller

    x, words = varied_speech(seed=63)
    y, info = speech_leveller(x, SR, words, target_lra=4.0)
    active = np.zeros(len(x), bool)
    for a, b in words:
        active[round(a * SR) : round(b * SR)] = True
    # Measure the applied gain from ten-millisecond block energies; using sample ratios would be undefined at every
    # noise zero crossing. Adjacent active blocks follow the stated slew bound.
    block = round(0.01 * SR)
    count = len(x) // block
    xb = x[: count * block].reshape(count, block).astype(np.float64)
    yb = y[: count * block].reshape(count, block).astype(np.float64)
    on = active[: count * block].reshape(count, block).all(1)
    g = 10 * np.log10(((yb**2).mean(1) + 1e-24) / ((xb**2).mean(1) + 1e-24))
    adjacent = on[1:] & on[:-1]
    assert np.max(np.abs(np.diff(g)[adjacent])) / 0.01 <= SPEECH_LEVEL_MAX_SLOPE + 0.5
    assert info["max_slope_db_s"] <= SPEECH_LEVEL_MAX_SLOPE + 0.05


def test_air_shelf_raises_only_air_not_presence():
    from rushes.audio.chain import AIR_HZ, air_shelf

    rng = np.random.default_rng(64)
    x = rng.standard_normal(6 * SR).astype(np.float32) * 0.05
    y, info = air_shelf(x, SR, 2.0)
    trim = slice(SR, -SR)
    air = 10 * np.log10(_band_power(y[trim], 12000, 19000) / _band_power(x[trim], 12000, 19000))
    presence = 10 * np.log10(_band_power(y[trim], 2000, 5000) / _band_power(x[trim], 2000, 5000))
    assert info == {"hz": AIR_HZ, "db": 2.0}
    assert air == pytest.approx(2.0, abs=0.35)
    assert presence == pytest.approx(0.0, abs=0.3)


def test_finish_orders_air_and_speech_leveller_before_compressor(tmp_path):
    from rushes.audio.chain import finish

    x, words = varied_speech(seed=65)
    src = tmp_path / "voice.wav"
    sf.write(src, x, SR, subtype="FLOAT")
    rep = finish(
        src,
        words,
        {"target_lufs": -16.0, "true_peak": -1.5, "air_db": 1.5, "level_lra": 4.0, "denoise": "off"},
        tmp_path / "work",
    )
    steps = rep["steps"]
    deess = next(i for i, s in enumerate(steps) if s.startswith("de-esser"))
    air = next(i for i, s in enumerate(steps) if s.startswith("air shelf"))
    ride = next(i for i, s in enumerate(steps) if s.startswith("speech leveller"))
    compress = next(i for i, s in enumerate(steps) if s.startswith("compressor"))
    assert deess < air < ride < compress


def test_existing_audio_gates_pass_after_gentle_level_and_air(tmp_path):
    from rushes.audio.chain import finish

    x, words = varied_speech(seed=66)
    src = tmp_path / "voice.wav"
    sf.write(src, x, SR, subtype="FLOAT")
    rep = finish(
        src,
        words,
        {"target_lufs": -16.0, "true_peak": -1.5, "air_db": 1.0, "level_lra": 4.0, "denoise": "off"},
        tmp_path / "work",
    )
    gates = dynamics_gates(rep["voice"], rep["limiter_share"], min_crest=9.0, max_limiter=0.05, max_floor=-55.0)
    assert all(gates.values()), (gates, rep["voice"], rep["limiter_share"])
    src_tone = tone_ratios(x, SR)
    voice, _ = sf.read(tmp_path / "work" / "voice_bus.wav", dtype="float32")
    out_tone = tone_ratios(voice, SR)
    assert out_tone["hf_ratio"] - src_tone["hf_ratio"] <= 1.0
    assert abs(out_tone["lowmid_ratio"] - src_tone["lowmid_ratio"]) <= 3.0
    assert out_tone["sub150_ratio"] <= -6.0 or out_tone["sub150_ratio"] - src_tone["sub150_ratio"] <= 1.0


def test_qa_reports_voice_lra_and_per_30s_p90_spread_without_a_gate(ctx_factory):
    from rushes.stages import qa

    x, words = varied_speech(seed=67)
    ctx = ctx_factory()
    ctx.work.mkdir(parents=True, exist_ok=True)
    sf.write(ctx.w("voice_bus.wav"), x, SR, subtype="FLOAT")
    write_artifact(ctx.w("words_out.json"), "words_out", [[a, b, "word"] for a, b in words])
    r = qa.QARun(ctx=ctx, Q={}, master=Path("unused.mp4"), probe={})
    qa.voice_dynamics_info(r)
    info = r.info["voice_dynamics"]
    assert info["voice_lra"] > 0
    assert info["speech_p90_spread_db"] > 0
    assert len(info["speech_p90_30s_lufs"]) == 2
    assert r.gates == {}


def test_profile_defaults_enable_level_only_for_spoken_formats_and_keep_beds_under_voice():
    from rushes.profiles import load, validate

    base = load("base")
    assert base.get("audio.level_lra") == 0.0 and base.get("audio.air_db") == 0.0
    for name in ("talking-head", "podcast-2cam", "screen-tutorial"):
        profile = load(name)
        assert profile.get("audio.level_lra") == 4.0, name
        assert 20.0 <= profile.get("sound.music_under_db") <= 30.0, name

    for key, bad in (("audio.level_lra", 2.9), ("audio.level_lra", 5.1), ("audio.air_db", 0.9), ("audio.air_db", 2.1)):
        profile = load("base", overrides=[f"{key}={bad}"], validate_it=False)
        assert any(key in error for error in validate(profile)), (key, bad)
