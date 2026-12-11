"""The voice finish chain (rushes.audio.chain) and the audio dynamics gates (DESIGN 10.5, property 10)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from rushes.artifacts import read_artifact, write_artifact
from rushes.audiolab import measure

from .conftest import has_ffmpeg

SR = 48000
pytestmark = pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")


def speechlike(
    dur: float = 8.0, seed: int = 0, room_db: float = -70.0, level: float = 0.06, sib: bool = True
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Syllable-like bursts (harmonic voice + onset transient + optional sibilant) over white room tone; with the words."""
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    x = rng.standard_normal(n) * 10 ** (room_db / 20)
    words: list[tuple[float, float]] = []
    t = 0.3
    while t < dur - 0.7:
        wl = rng.uniform(0.15, 0.45)
        i0, m = int(t * SR), int(wl * SR)
        tt = np.arange(m) / SR
        f0 = rng.uniform(95, 190)
        voiced = sum(np.sin(2 * np.pi * f0 * k * tt + rng.uniform(0, 6.3)) / k for k in range(1, 14))
        env = np.sin(np.pi * np.arange(m) / m) ** 1.5 * rng.uniform(0.35, 1.0)
        seg = level * voiced * env
        k0 = int(0.008 * SR)
        seg[:k0] += rng.standard_normal(k0) * level * rng.uniform(0.3, 1.0) * np.hanning(k0)  # consonant onset
        x[i0 : i0 + m] += seg
        if sib and rng.random() < 0.4:  # an "s" after the vowel: 5-9 kHz noise
            ms = int(rng.uniform(0.06, 0.12) * SR)
            from scipy import signal

            hf = signal.sosfilt(signal.butter(4, [5000, 9000], "bandpass", fs=SR, output="sos"), rng.standard_normal(ms))
            j0 = i0 + m
            x[j0 : j0 + ms] += 0.5 * level * hf * np.hanning(ms)
            wl += ms / SR
        words.append((round(t, 4), round(t + wl, 4)))
        t += wl + rng.uniform(0.06, 0.7)
    return x.astype(np.float32), words


def _lufs(x: np.ndarray) -> float:
    pyln = pytest.importorskip("pyloudnorm")
    return float(pyln.Meter(SR).integrated_loudness(x.astype(np.float64)))


def _tp(x: np.ndarray) -> float:
    from scipy import signal

    return float(20 * np.log10(np.abs(signal.resample_poly(x.astype(np.float64), 4, 1)).max() + 1e-12))


# ---- property 10: the loudness solve reaches the target (oracle: pyloudnorm) ------------------------------------------


@settings(max_examples=10, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    seed=st.integers(0, 2**31 - 1),
    squeeze=st.floats(0.0, 3.0),
    tp=st.floats(-3.0, -1.0),
    level_db=st.floats(-40.0, -6.0),
    crest=st.floats(0.0, 1.0),
)
def test_gain_solve_hits_target(seed, squeeze, tp, level_db, crest):
    """Random synthetic signals (noise bursts of random level and peakiness): gain + master limiter lands within 0.3 LU.

    The target is set from the signal's own peak-to-loudness ratio so the limiter has to take up to ``squeeze`` dB off
    the highest peak. (Beyond a few dB a limiter is in gain reduction all the time, more gain no longer raises the
    loudness, and the crest and limiter gates fail such a master anyway.)"""
    pytest.importorskip("pyloudnorm")
    from rushes.audio.chain import master_limit, solve_gain

    rng = np.random.default_rng(seed)
    n = 4 * SR
    x = np.zeros(n)
    t = 0
    while t < n - SR // 10:
        m = int(rng.uniform(0.05, 0.6) * SR)
        burst = rng.standard_normal(min(m, n - t)) * np.hanning(min(m, n - t))
        burst *= 1 + crest * 3 * (rng.random(burst.size) < 2e-5)  # sparse transients (about one a second) raise the crest
        x[t : t + burst.size] += burst * 10 ** (rng.uniform(-12, 0) / 20)
        t += m + int(rng.uniform(0.0, 0.4) * SR)
    x = (x / (np.abs(x).max() + 1e-12) * 10 ** (level_db / 20)).astype(np.float32)
    target = tp - (_tp(x) - _lufs(x)) + squeeze
    g = solve_gain(x, SR, target, tp)
    y, _gr = master_limit(x * np.float32(10 ** (g / 20)), SR, tp)
    assert abs(_lufs(y) - target) <= 0.3
    assert _tp(y) <= tp + 0.1


# ---- de-esser, expander -----------------------------------------------------------------------------------------------


def _band_db(x: np.ndarray, lo: float, hi: float) -> float:
    from scipy import signal

    y = signal.sosfiltfilt(signal.butter(6, [lo, hi], "bandpass", fs=SR, output="sos"), x.astype(np.float64))
    return float(10 * np.log10((y**2).mean() + 1e-24))


def test_deesser_only_acts_in_band():
    from rushes.audio.chain import deesser

    rng = np.random.default_rng(3)
    n = 6 * SR
    t = np.arange(n) / SR
    tone = 0.1 * np.sin(2 * np.pi * 1000 * t)  # steady "vowel" energy, out of band
    from scipy import signal

    hf = signal.sosfilt(signal.butter(4, [5500, 8500], "bandpass", fs=SR, output="sos"), rng.standard_normal(n))
    gate = np.zeros(n)
    for k in range(6):  # six loud "s" bursts of 120 ms
        a = int((0.5 + k) * SR)
        gate[a : a + int(0.12 * SR)] = np.hanning(int(0.12 * SR))
    x = (tone + 0.35 * hf * gate).astype(np.float32)
    y, info = deesser(x, SR)
    assert 4000 <= info["band"][0] < info["band"][1] <= 12000
    burst = gate > 0.5
    assert _band_db(y, 600, 1600) == pytest.approx(_band_db(x, 600, 1600), abs=0.1)  # the vowel band is untouched
    hx, hy = _band_db(x[burst], 5500, 8500), _band_db(y[burst], 5500, 8500)
    assert hx - hy >= 3.0  # the sibilants come down
    quiet = gate == 0
    assert np.allclose(y[quiet][SR // 2 : SR], x[quiet][SR // 2 : SR], atol=2e-3)  # nothing moves between the bursts


def test_expander_lowers_pause_floor(tmp_path):
    from rushes.audio.chain import expander

    x, words = speechlike(10.0, seed=5, room_db=-62.0)  # room ~27 dB under the speech
    y, info = expander(x, SR, words=words)
    sf.write(tmp_path / "x.wav", x, SR, subtype="FLOAT")
    sf.write(tmp_path / "y.wav", y, SR, subtype="FLOAT")
    mx, my = measure(tmp_path / "x.wav", words), measure(tmp_path / "y.wav", words)
    assert my["floor_pause"] <= mx["floor_pause"] - 5.0
    for a, b in words:  # the words themselves are not touched
        i0, i1 = int(a * SR), int(b * SR)
        assert 10 * np.log10((y[i0:i1] ** 2).mean() / (x[i0:i1] ** 2).mean()) == pytest.approx(0.0, abs=0.5)
    assert info["max_db"] <= 8.0 + 1e-6  # at most -8 dB: an expander, not a gate


def test_expander_leaves_quiet_words_alone_on_a_noisy_take():
    """20 dB SNR: floor + 12 dB would sit inside the speech; the threshold stays 18 dB under the loudness instead."""
    from rushes.audio.chain import expander
    from rushes.audio.dsp import integrated_loudness

    x, words = speechlike(10.0, seed=7, room_db=-52.0, level=0.1)
    i = integrated_loudness(x, SR)
    rng = np.random.default_rng(8)
    x = (x + rng.standard_normal(len(x)).astype(np.float32) * np.float32(10 ** ((i - 20) / 20))).astype(np.float32)
    y, info = expander(x, SR, words=words)
    assert info["threshold_dbfs"] <= i - 18 + 0.05
    for a, b in words:
        i0, i1 = int(a * SR), int(b * SR)
        assert 10 * np.log10((y[i0:i1] ** 2).mean() / (x[i0:i1] ** 2).mean()) == pytest.approx(0.0, abs=0.5)


# ---- gates ------------------------------------------------------------------------------------------------------------


def test_limiter_share_gate_fails_on_squashed_input(tmp_path):
    from rushes.audio.chain import master_limit
    from rushes.audiolab import dynamics_gates, limiter_share

    x, words = speechlike(10.0, seed=9)
    natural, _ = master_limit(x * np.float32(10 ** (6 / 20)), SR, -1.0)
    hot = x * np.float32(10 ** (24 / 20))  # 24 dB of gain into a -1 dBTP limiter: every syllable flattened
    squashed, _ = master_limit(hot, SR, -1.0)
    sf.write(tmp_path / "n.wav", natural, SR, subtype="FLOAT")
    sf.write(tmp_path / "s.wav", squashed, SR, subtype="FLOAT")
    ok = dynamics_gates(measure(tmp_path / "n.wav", words), limiter_share(x * np.float32(10 ** (6 / 20)), natural, SR))
    bad = dynamics_gates(measure(tmp_path / "s.wav", words), limiter_share(hot, squashed, SR))
    assert ok["limiter"] and ok["crest"], ok
    assert not bad["limiter"]
    assert not bad["crest"]
    assert limiter_share(hot, squashed, SR) > 0.05


# ---- the stage: simple chain unchanged, voice chain meets its gates ---------------------------------------------------

V01_AUDIO = {
    "audio.target_lufs": -16.0,
    "audio.true_peak": -1.5,
    "audio.highpass": 70.0,
    "audio.denoise": "auto",
    "audio.compress": True,
    "audio.deess": False,
    "audio.music": "",
    "audio.music_duck_db": 18.0,
    "cut.fade_ms": 30,
    "qa.loudness_tolerance": 1.0,
    "qa.max_true_peak": -1.0,
}


def _stage_ctx(ctx_factory, x: np.ndarray, words: list[tuple[float, float]], **values):  # noqa: ANN001
    ctx = ctx_factory(**{**V01_AUDIO, **values})
    ctx.work.mkdir(parents=True, exist_ok=True)
    sf.write(ctx.w("voice.wav"), x, SR, subtype="FLOAT")
    dur = len(x) / SR
    pieces = [{"rush": "main", "src0": 0.0, "src1": round(dur, 4), "out0": 0.0, "out1": round(dur, 4)}]
    pieces[0] |= {"f0": 0, "f1": round(dur * 30), "sids": [0]}
    edl = {"engine": "words", "fps": 30.0, "out_fps": 30.0, "source": "take.mp4", "pieces": pieces, "runtime": dur}
    edl |= {"source_duration": dur, "cut_sentences": [], "kept_sentences": [0], "chapters": [], "reject": [], "warnings": []}
    write_artifact(ctx.w("edl.json"), "edl", edl)
    write_artifact(ctx.w("words.json"), "words", [{"w": f"w{i}", "t0": a, "t1": b} for i, (a, b) in enumerate(words)])
    return ctx


def _filters(calls: list[list]) -> list[str]:
    """The ffmpeg filter arguments the stage ran, with measured loudnorm values masked."""
    out = []
    for argv in calls:
        a = [str(v) for v in argv]
        for flag in ("-af", "-filter_complex_script", "-/filter_complex"):
            if flag in a:
                v = a[a.index(flag) + 1]
                v = Path(v).read_text() if flag != "-af" else v
                out.append(re.sub(r"measured_\w+=[-\d.inf]+|offset=[-\d.]+", "<m>", v))
    return out


def test_simple_chain_unchanged(ctx_factory, monkeypatch):
    """audio.chain = "simple" runs exactly the v0.1 ffmpeg chain and never touches the voice finish chain."""
    import rushes.audio.chain as chain
    import rushes.stages.audio as stage_mod
    from rushes.pipeline import load_stages, run_stage

    x, words = speechlike(6.0, seed=1, room_db=-75.0)
    ctx = _stage_ctx(ctx_factory, x, words, **{"audio.chain": "simple", "audio.joins": "fade"})  # the v0.1 splice too
    calls: list[list] = []
    real = stage_mod.run

    def spy(argv, **kw):  # noqa: ANN001, ANN003
        calls.append(list(argv))
        return real(argv, **kw)

    monkeypatch.setattr(stage_mod, "run", spy)
    monkeypatch.setattr(stage_mod, "which", lambda name: None)  # no deep-filter / ffmpeg-normalize: the built-in path
    monkeypatch.setattr(chain, "finish", lambda *a, **k: pytest.fail("simple chain must not run the voice chain"))
    assert run_stage(ctx, load_stages()["audio"])
    f = _filters(calls)
    assert f[0].startswith("[0:a]atrim=start=0.0000:end=6.0000,asetpts=PTS-STARTPTS,afade=t=in:d=0.0300")
    assert f[1:3] == [  # this quiet take's room tone sits close enough under its speech for v0.1's afftdn (end padded
        # so the tail survives the latency compensation)
        "apad=pad_len=8192,highpass=f=70.0:poles=2,afftdn=nr=10:nf=-50:tn=1,acompressor=threshold=-24dB:ratio=2:attack=20:release=300:knee=2.8:detection=rms:makeup=1",
        "loudnorm=I=-16.0:TP=-1.5:LRA=11:<m>:<m>:<m>:<m>:<m>:linear=true,aresample=48000",
    ]
    assert len(f) == 3 or f[3].startswith("volume=")  # v0.1 adds one linear trim when loudnorm misses by > 0.5 LU
    rep = read_artifact(ctx.w("audio.json"), "audio")
    assert "loudness: ffmpeg loudnorm two-pass (linear)" in rep["steps"]
    from rushes.audiolab import lag_samples

    e, _ = sf.read(ctx.w("voice_edit.wav"), dtype="float32")
    m, _ = sf.read(ctx.w("mix.wav"), dtype="float32", always_2d=True)
    assert m.shape[1] == 2 and np.array_equal(m[:, 0], m[:, 1])  # stereo, centred, like the voice chain
    m = m[:, 0]
    assert len(m) == len(e) and lag_samples(e, m, SR) == 0  # afftdn's 25 ms latency is taken back
    assert set(rep["gates"]) == {"integrated", "true_peak", "no_clipping"}
    assert rep["pass"]


def test_voice_chain_meets_gates_and_target(ctx_factory):
    """The default voice chain on a quiet speech-like take: target within 0.3 LU (pyloudnorm), every dynamics gate passes."""
    from rushes.pipeline import load_stages, run_stage

    x, words = speechlike(12.0, seed=2, room_db=-75.0, level=0.1)
    ctx = _stage_ctx(ctx_factory, x, words, **{"audio.chain": "voice"})
    ok = run_stage(ctx, load_stages()["audio"])
    rep = read_artifact(ctx.w("audio.json"), "audio")
    assert ok, (rep["gates"], rep["voice"], rep["out"], rep["limiter_share"])
    assert rep["chain"] == "voice"
    assert rep["pass"], rep["gates"]
    assert {"integrated", "true_peak", "crest", "limiter", "pause_floor", "no_clipping"} <= set(rep["gates"])
    y, sr = sf.read(ctx.w("mix.wav"), dtype="float32")
    assert sr == SR
    assert abs(_lufs(y) - (-16.0)) <= 0.3
    assert rep["out"]["floor_pause"] <= -55.0


def test_voice_chain_realistic_room_reaches_the_pause_floor(ctx_factory):
    """Room tone about 30 dB under the speech (a normal untreated room): the chain plans denoise + expander from the
    gate, and the pause floor lands under -55 dBFS at -16 LUFS without touching the words."""
    from rushes.pipeline import load_stages, run_stage

    x, words = speechlike(14.0, seed=11, room_db=-63.0, level=0.1)
    ctx = _stage_ctx(ctx_factory, x, words, **{"audio.chain": "voice", "qa.max_pause_floor": -55.0, "qa.warn_only": []})
    ok = run_stage(ctx, load_stages()["audio"])
    rep = read_artifact(ctx.w("audio.json"), "audio")
    assert ok, (rep["gates"], rep["stages"]["floor_plan"], rep["out"])
    i_in = rep["in"]["I"]
    assert rep["in"]["floor_pause"] - i_in > -33  # the take really is that noisy
    plan = rep["stages"]["floor_plan"]
    assert plan["needed_db"] > 0 and plan["denoise_db"] > 0
    assert rep["out"]["floor_pause"] <= -55.0
    assert "pause_floor" not in rep


def test_unreachable_pause_floor_is_reported_and_warns(ctx_factory):
    """Room tone only ~15 dB under the speech: more than denoise + expander can take. The stage says what it would need
    and, with the default warn-only pause floor, still delivers."""
    from rushes.pipeline import load_stages, run_stage

    x, words = speechlike(10.0, seed=12, room_db=-48.0, level=0.1)
    ctx = _stage_ctx(ctx_factory, x, words, **{"audio.chain": "voice", "qa.max_pause_floor": -55.0})
    ctx.profile.values["qa.warn_only"] = ["pause_floor"]
    assert run_stage(ctx, load_stages()["audio"])
    rep = read_artifact(ctx.w("audio.json"), "audio")
    assert not rep["gates"]["pause_floor"] and rep["pass"]
    m = re.match(r"unreachable \(needs ([\d.]+) dB, chain max ([\d.]+) dB", rep["pause_floor"])
    assert m and float(m.group(1)) > float(m.group(2))


def test_finish_places_sfx_under_the_voice(tmp_path):
    """An SFX event lands at its time, placed a fixed distance under the voice's 95th-percentile momentary loudness."""
    from rushes.audio.chain import finish

    x, words = speechlike(8.0, seed=4)
    sf.write(tmp_path / "voice.wav", x, SR, subtype="FLOAT")
    rng = np.random.default_rng(0)
    pop = (rng.standard_normal(int(0.3 * SR)) * np.hanning(int(0.3 * SR)) * 0.5).astype(np.float32)
    sf.write(tmp_path / "pop.wav", pop, SR, subtype="FLOAT")
    cfg = {"chain": "voice", "sfx": [{"path": str(tmp_path / "pop.wav"), "t": 3.0, "under_db": 12.0}]}
    rep = finish(tmp_path / "voice.wav", words, cfg, tmp_path)
    assert (tmp_path / "mix.wav").exists()
    ev = rep["stages"]["fx"][0]
    assert ev["placed_M_max"] == pytest.approx(rep["stages"]["voice_bus"]["M_p95"] - 12.0, abs=0.5)
    fx, _ = sf.read(tmp_path / "fx_bus.wav", dtype="float32")
    assert np.abs(fx[: int(2.99 * SR)]).max() == 0.0 and np.abs(fx[int(3.0 * SR) : int(3.3 * SR)]).max() > 0


def test_denoise_keeps_the_voice_on_its_words(tmp_path):
    """ffmpeg afftdn delays its output by its window; the chain puts it back (no A/V or word drift)."""
    from rushes.audio.chain import denoise, latency

    x, _words = speechlike(6.0, seed=6, room_db=-45.0)
    y, desc = denoise(x, SR, -45.0, "afftdn", tmp_path)
    assert "afftdn" in desc and len(y) == len(x)
    assert latency(x, y, SR) == 0
    short = x[: SR // 20]  # 50 ms: shorter than the search window
    assert latency(short, np.concatenate([np.zeros(300, np.float32), short]), SR) == 300


def test_qa_audio_offset_catches_a_delayed_master(tmp_path):
    """Synthetic clicks: a master whose audio runs 25 ms late (after one AAC encode) is caught; an aligned one is not."""
    from rushes.stages.qa import audio_offset_ms

    x = np.zeros(4 * SR, np.float32)
    for k in range(7):
        x[int((0.3 + 0.5 * k) * SR) : int((0.3 + 0.5 * k) * SR) + 48] = 0.5
    sf.write(tmp_path / "ref.wav", x, SR, subtype="FLOAT")
    for name, delay in (("ok", 0), ("late", 1200)):
        y = np.concatenate([np.zeros(delay, np.float32), x])[: len(x)]
        sf.write(tmp_path / f"{name}.wav", y, SR, subtype="FLOAT")
        run_ = __import__("subprocess").run
        run_(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                tmp_path / f"{name}.wav",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                tmp_path / f"{name}.m4a",
            ],
            check=True,
        )
        run_(
            ["ffmpeg", "-v", "error", "-y", "-i", tmp_path / f"{name}.m4a", "-c:a", "pcm_f32le", tmp_path / f"{name}_d.wav"],
            check=True,
        )
    assert abs(audio_offset_ms(tmp_path / "ref.wav", tmp_path / "ok_d.wav")) <= 1.0
    assert audio_offset_ms(tmp_path / "ref.wav", tmp_path / "late_d.wav") == pytest.approx(25.0, abs=1.0)
