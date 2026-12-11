"""PF2 (room tone at cuts) and PF8 (music bed): joins never drop to silence; the bed holds its duck and stays stereo."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from .conftest import has_ffmpeg

SR = 48000
FLOOR_DB = -60.0  # the synthetic take's constant room tone (RMS, dBFS)


def _take(dur: float = 6.0, seed: int = 0) -> np.ndarray:
    """Constant white room noise at FLOOR_DB with a 220 Hz tone burst ("speech") every second."""
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    x = rng.standard_normal(n) * 10 ** (FLOOR_DB / 20)
    t = np.arange(n) / SR
    for k in range(int(dur)):
        a, b = int((k + 0.2) * SR), int((k + 0.6) * SR)
        x[a:b] += 0.1 * np.sin(2 * np.pi * 220 * t[a:b]) * np.hanning(b - a)
    return x.astype(np.float32)


PIECES = [(0.1, 0.75), (1.1, 1.72), (2.05, 2.8), (3.1, 3.66), (4.1, 4.9)]  # cut in the room tone between the bursts


def _pieces(spans: list[tuple[float, float]]) -> list[dict]:
    out, t = [], 0.0
    for a, b in spans:
        out.append({"src0": a, "src1": b, "out0": round(t, 4), "out1": round(t + b - a, 4)})
        t += b - a
    return out


def _join_samples(pieces: list[dict]) -> list[int]:
    ends = np.cumsum([round(p["src1"] * SR) - round(p["src0"] * SR) for p in pieces])
    return [int(e) for e in ends[:-1]]


def _min_rms_db(y: np.ndarray, at: int, around: int = round(0.02 * SR), win: int = round(0.005 * SR)) -> float:
    seg = y[max(0, at - around) : at + around].astype(np.float64)
    if seg.ndim > 1:
        seg = seg.mean(1)
    k = len(seg) // win * win
    r = np.sqrt((seg[:k].reshape(-1, win) ** 2).mean(1)) + 1e-12
    return float(20 * np.log10(r.min()))


def _floor_db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt((x[: int(0.15 * SR)].astype(np.float64) ** 2).mean())))


def test_after_hook_sting_audio_replaces_the_timeline_gap(tmp_path):
    from rushes.stages.audio import _insert_intro_audio

    t = np.arange(round(4.5 * SR)) / SR
    edit = (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    edit[SR : round(2.5 * SR)] = 0
    mix = tmp_path / "edit.wav"
    sf.write(mix, edit, SR, subtype="FLOAT")
    sting_t = np.arange(round(1.5 * SR)) / SR
    sting = tmp_path / "sting.wav"
    sf.write(sting, (0.1 * np.sin(2 * np.pi * 880 * sting_t)).astype(np.float32), SR, subtype="FLOAT")
    edl = {
        "intro": {"place": "after_hook", "at_frame": 30, "frames": 45},
        "runtime": 4.5,
    }

    _insert_intro_audio(mix, sting, edl, 30.0)

    got, sr = sf.read(mix, dtype="float32")
    assert sr == SR and len(got) == len(edit)
    mid = got[round(1.1 * SR) : round(2.4 * SR)]
    peak = np.fft.rfftfreq(len(mid), 1 / SR)[np.argmax(np.abs(np.fft.rfft(mid)))]
    assert peak == pytest.approx(880, abs=2)
    np.testing.assert_allclose(got[: round(0.9 * SR)], edit[: round(0.9 * SR)], atol=1e-6)


def test_after_hook_audio_lets_the_presenter_tail_finish_under_the_sting(tmp_path):
    from rushes.stages.audio import _insert_intro_audio

    t = np.arange(round(4 * SR)) / SR
    edit = (0.08 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    edit[SR : round(2.5 * SR)] = 0
    mix = tmp_path / "edit.wav"
    sf.write(mix, edit, SR, subtype="FLOAT")
    sting = tmp_path / "sting.wav"
    sf.write(sting, (0.08 * np.sin(2 * np.pi * 880 * np.arange(round(1.5 * SR)) / SR)).astype(np.float32), SR)
    presenter = np.zeros(3 * SR, np.float32)
    presenter[SR : round(1.25 * SR)] = 0.12 * np.sin(2 * np.pi * 330 * np.arange(round(0.25 * SR)) / SR)
    voice = tmp_path / "voice.wav"
    sf.write(voice, presenter, SR, subtype="FLOAT")
    edl = {
        "intro": {"place": "after_hook", "at_frame": 30, "at_take": 1.0, "frames": 45},
        "runtime": 4.0,
    }
    _insert_intro_audio(mix, sting, edl, 30.0, 0.2, voice)
    got, _sr = sf.read(mix, dtype="float32")
    head = got[SR : round(1.06 * SR)]
    freq = np.fft.rfftfreq(len(head), 1 / SR)[np.argmax(np.abs(np.fft.rfft(head)))]
    assert freq == pytest.approx(330, abs=20)
    assert np.max(np.abs(got[round(1.3 * SR) : round(2.3 * SR)])) > 0.05  # the sting still fills the slot


def test_audio_stage_sends_a_sting_bearing_timeline_to_the_finish_chain(tmp_path, ctx_factory, monkeypatch):
    import shutil

    from rushes.artifacts import write_artifact
    from rushes.stages import audio as audio_stage

    sting_t = np.arange(round(1.5 * SR)) / SR
    sting = tmp_path / "sting.wav"
    sf.write(sting, (0.1 * np.sin(2 * np.pi * 880 * sting_t)).astype(np.float32), SR, subtype="FLOAT")
    ctx = ctx_factory(**{"intro.place": "after_hook", "render.intro": str(sting), "audio.chain": "voice"})
    voice_t = np.arange(3 * SR) / SR
    sf.write(ctx.w("voice.wav"), (0.05 * np.sin(2 * np.pi * 220 * voice_t)).astype(np.float32), SR, subtype="FLOAT")
    edl = {
        "engine": "none",
        "fps": 30.0,
        "out_fps": 30.0,
        "source": "take.mp4",
        "runtime": 4.5,
        "source_duration": 3.0,
        "cut_sentences": [],
        "kept_sentences": [],
        "chapters": [],
        "reject": [],
        "warnings": [],
        "pieces": [
            {"rush": "main", "src0": 0.0, "src1": 1.0, "out0": 0.0, "out1": 1.0, "f0": 0, "f1": 30},
            {"rush": "main", "src0": 1.0, "src1": 3.0, "out0": 2.5, "out1": 4.5, "f0": 75, "f1": 135},
        ],
        "intro": {
            "place": "after_hook",
            "requested": "after_hook",
            "fallback": False,
            "at_frame": 30,
            "frames": 45,
            "duration": 1.5,
            "reason": "test sting",
        },
    }
    write_artifact(ctx.w("edl.json"), "edl", edl)
    write_artifact(ctx.w("words.json"), "words", [])

    def finish(stage_ctx, _cfg, edit, _words, _edl):
        shutil.copyfile(edit, stage_ctx.w("mix.wav"))

    monkeypatch.setattr(audio_stage, "_voice", finish)
    audio_stage.audio(ctx)
    got, sr = sf.read(ctx.w("mix.wav"), dtype="float32")
    mid = got[round(1.1 * sr) : round(2.4 * sr)]
    peak = np.fft.rfftfreq(len(mid), 1 / sr)[np.argmax(np.abs(np.fft.rfft(mid)))]
    assert peak == pytest.approx(880, abs=2)


# ---- PF2: joins -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["crossfade", "roomtone"])
def test_joins_never_dip_below_room_tone(mode):
    """At every join the 5 ms RMS stays within 3 dB of the take's room-tone floor (the v0.1 fade goes to digital zero)."""
    from rushes.stages.audio import splice_pcm

    x = _take()
    pieces = _pieces(PIECES)
    words = [(k + 0.2, k + 0.6) for k in range(6)]
    y = splice_pcm(x, SR, pieces, mode=mode, crossfade_ms=10, fade_ms=30, words=words)
    floor = _floor_db(x)
    assert abs(floor - FLOOR_DB) < 1.0
    for j in _join_samples(pieces):
        assert _min_rms_db(y, j) >= floor - 3.0, (mode, j / SR, _min_rms_db(y, j))


def test_fade_mode_dips_to_silence():
    """The v0.1 splice is still there (audio.joins = "fade") and is what PF2 replaces: it drops to silence at a join."""
    from rushes.stages.audio import splice_pcm

    x = _take()
    pieces = _pieces(PIECES)
    y = splice_pcm(x, SR, pieces, mode="fade", crossfade_ms=10, fade_ms=30)
    assert min(_min_rms_db(y, j) for j in _join_samples(pieces)) < FLOOR_DB - 20


def _spans(draw_spans: list[tuple[float, float]], total: float, min_len: float, min_gap: float) -> list[tuple[float, float]]:
    """Ordered, non-overlapping, non-contiguous source spans from (gap, length) pairs, inside ``total`` seconds."""
    t, out = 0.0, []
    for gap, d in draw_spans:
        a = round(t + max(gap, min_gap if out else 0.0), 4)
        b = round(a + max(d, min_len), 4)
        if b > total:
            break
        out.append((a, b))
        t = b
    return out


SPANS = st.lists(st.tuples(st.floats(0.0, 0.5), st.floats(0.0, 0.7)), min_size=1, max_size=6)


@settings(max_examples=40, deadline=None, derandomize=True, suppress_health_check=[HealthCheck.too_slow])
@given(spans=SPANS, mode=st.sampled_from(["crossfade", "roomtone", "fade"]), xf=st.sampled_from([4.0, 10.0, 30.0]))
def test_outside_the_join_windows_the_source_is_untouched(spans, mode, xf):
    """Every output sample farther than the join window from a cut (and from the head and tail fades) is the source
    sample itself; the output has exactly each piece's own sample count."""
    from rushes.stages.audio import splice_pcm

    x = _take(4.0)
    sp = _spans(spans, 4.0, 0.003, 0.002)
    if not sp:
        return
    pieces = _pieces(sp)
    y = splice_pcm(x, SR, pieces, mode=mode, crossfade_ms=xf, fade_ms=30)
    ref = np.concatenate([x[round(a * SR) : round(b * SR)] for a, b in sp])
    assert len(y) == len(ref)
    w = round(max(xf, 30.0) / 1000 * SR)  # the widest window any mode touches around a cut (fade_ms 30 or 2 handles)
    keep = np.ones(len(y), bool)
    keep[:w] = keep[len(y) - w :] = False
    for j in _join_samples(pieces):
        keep[max(0, j - w) : j + w] = False
    np.testing.assert_array_equal(y[keep], ref[keep])


@settings(max_examples=30, deadline=None, derandomize=True, suppress_health_check=[HealthCheck.too_slow])
@given(spans=SPANS)
def test_crossfade_keeps_noise_power_constant(spans):
    """On uncorrelated noise the equal-power crossfade keeps the power across every join within +-1 dB."""
    from rushes.stages.audio import splice_pcm

    rng = np.random.default_rng(5)
    x = (rng.standard_normal(4 * SR) * 0.05).astype(np.float32)
    sp = _spans(spans, 4.0, 0.1, 0.01)
    if len(sp) < 2:
        return
    pieces = _pieces(sp)
    y = splice_pcm(x, SR, pieces, mode="crossfade", crossfade_ms=20, fade_ms=30)
    h = round(0.01 * SR)
    p0 = float((x.astype(np.float64) ** 2).mean())
    for j in _join_samples(pieces):
        pj = float((y[j - h : j + h].astype(np.float64) ** 2).mean())
        assert abs(10 * np.log10(pj / p0)) <= 1.0, (j, 10 * np.log10(pj / p0))


def test_contiguous_pieces_pass_through():
    """Two pieces that touch in the source are not crossfaded (that would add 3 dB): the samples are the source's."""
    from rushes.stages.audio import splice_pcm

    x = _take()
    pieces = _pieces([(1.0, 1.5), (1.5, 2.25)])
    y = splice_pcm(x, SR, pieces, mode="crossfade", crossfade_ms=10, fade_ms=30)
    a, b = round(1.0 * SR), round(2.25 * SR)
    mid = slice(round(0.05 * SR), len(y) - round(0.05 * SR))
    np.testing.assert_array_equal(y[mid], x[a:b][mid])


def test_join_without_a_handle_fades_instead_of_butt_splicing():
    """A piece that starts at the source's first sample has no handle before it: that join gets short in-piece fades
    (no step), not a hard cut between unrelated samples."""
    from rushes.stages.audio import splice_pcm

    t = np.arange(2 * SR) / SR
    x = (0.5 * np.sin(2 * np.pi * 220 * t) + 0.3).astype(np.float32)  # DC offset: a butt splice would step
    pieces = _pieces([(1.0, 1.5), (0.0, 0.5)])
    y = splice_pcm(x, SR, pieces, mode="crossfade", crossfade_ms=10, fade_ms=30)
    j = _join_samples(pieces)[0]
    assert abs(y[j - 1]) < 0.01 and abs(y[j]) < 0.01
    assert np.abs(np.diff(y[j - 480 : j + 480])).max() < 0.05


def test_tiny_pieces_clamp_the_crossfade():
    """A 12 ms piece: the handles shrink to a third of it, nothing reaches into the neighbouring material twice."""
    from rushes.stages.audio import splice_pcm

    x = _take()
    pieces = _pieces([(0.5, 0.9), (1.2, 1.212), (2.0, 2.4)])
    y = splice_pcm(x, SR, pieces, mode="crossfade", crossfade_ms=40, fade_ms=30)
    assert len(y) == sum(round(p["src1"] * SR) - round(p["src0"] * SR) for p in pieces)


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_fade_mode_matches_the_v01_ffmpeg_splice(tmp_path):
    """audio.joins = "fade" in numpy equals the v0.1 ffmpeg splice (afade + concat) to within float rounding."""
    from rushes.stages.audio import splice, splice_pcm

    x = _take()
    sf.write(tmp_path / "v.wav", x, SR, subtype="FLOAT")
    pieces = _pieces(PIECES)
    splice(tmp_path / "v.wav", pieces, 30, tmp_path / "o.wav", joins="fade")
    ref, _ = sf.read(tmp_path / "o.wav", dtype="float32")
    y = splice_pcm(x, SR, pieces, mode="fade", crossfade_ms=10, fade_ms=30)
    assert len(ref) == len(y)
    assert float(np.abs(ref - y).max()) < 1e-4


def test_room_tone_is_quiet_and_steady():
    """room_tone() returns the take's pause noise at its level (no speech, no gaps), as long as asked."""
    from rushes.audio.chain import room_tone

    x = _take()
    words = [(k + 0.2, k + 0.6) for k in range(6)]
    rt = room_tone(x, SR, words, seconds=2.0)
    assert len(rt) == 2 * SR
    lv = 20 * np.log10(np.sqrt((rt.astype(np.float64) ** 2).mean()))
    assert abs(lv - FLOOR_DB) < 2.0
    assert _min_rms_db(rt, SR, around=SR - 1) > FLOOR_DB - 4.0  # no hole anywhere in the loop


def test_room_tone_without_words_uses_the_quietest_frames():
    from rushes.audio.chain import room_tone

    rt = room_tone(_take(), SR, None, seconds=1.0)
    assert abs(20 * np.log10(np.sqrt((rt.astype(np.float64) ** 2).mean())) - FLOOR_DB) < 2.0


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_stage_crossfades_by_default(ctx_factory):
    """The audio stage with the base profile's joins: the spliced voice never drops to silence at a cut, and has exactly
    the EDL's samples."""
    from rushes.artifacts import write_artifact
    from rushes.pipeline import load_stages, run_stage
    from rushes.profiles import load

    base = load("base")
    vals = {k: v for k, v in base.values.items() if k.startswith(("audio.", "cut.", "qa."))}
    ctx = ctx_factory(**{**vals, "audio.chain": "voice", "qa.warn_only": ["pause_floor", "crest"]})
    assert ctx.p("audio.joins") == "crossfade"
    ctx.work.mkdir(parents=True, exist_ok=True)
    x = _take()
    sf.write(ctx.w("voice.wav"), x, SR, subtype="FLOAT")
    pieces = _pieces(PIECES)
    for p in pieces:
        p |= {"rush": "main", "f0": round(p["out0"] * 30), "f1": round(p["out1"] * 30), "sids": [0]}
    rt = pieces[-1]["out1"]
    edl = {"engine": "words", "fps": 30.0, "out_fps": 30.0, "source": "take.mp4", "pieces": pieces, "runtime": rt}
    edl |= {"source_duration": 6.0, "cut_sentences": [], "kept_sentences": [0], "chapters": [], "reject": [], "warnings": []}
    write_artifact(ctx.w("edl.json"), "edl", edl)
    write_artifact(ctx.w("words.json"), "words", [{"w": f"w{k}", "t0": k + 0.2, "t1": k + 0.6} for k in range(6)])
    run_stage(ctx, load_stages()["audio"])
    e, _ = sf.read(ctx.w("voice_edit.wav"), dtype="float32")
    assert len(e) == sum(round(p["src1"] * SR) - round(p["src0"] * SR) for p in pieces)
    for j in _join_samples(pieces):
        assert _min_rms_db(e, j) >= _floor_db(x) - 3.0


# ---- PF8: music bed ---------------------------------------------------------------------------------------------------


def _voice_with_gaps(gaps: list[tuple[float, float]], dur: float = 8.0) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """A steady 'voice' (harmonic tone) with silent gaps, and its words: 0.3 s words back to back outside the gaps."""
    t = np.arange(int(dur * SR)) / SR
    x = 0.1 * sum(np.sin(2 * np.pi * 150 * k * t) / k for k in range(1, 6))
    words, s = [], 0.5
    while s < dur - 0.5:
        g = next((g for g in gaps if g[0] <= s < g[1]), None)
        if g:
            s = g[1]
            continue
        e = min(s + 0.3, next((g[0] for g in gaps if g[0] > s), dur - 0.5))
        words.append((round(s, 4), round(e, 4)))
        s = e
    act = np.zeros(len(x), bool)
    for a, b in words:
        act[int(a * SR) : int(b * SR)] = True
    return (x * act).astype(np.float32), words


def _bed_file(tmp_path, dur: float = 4.0) -> object:
    """A stereo bed: different noise in each channel (a wide image), constant level."""
    rng = np.random.default_rng(7)
    y = (rng.standard_normal((int(dur * SR), 2)) * 0.05).astype(np.float32)
    p = tmp_path / "bed.wav"
    sf.write(p, y, SR, subtype="FLOAT")
    return p


def _rms_db_series(y: np.ndarray, win: int = round(0.05 * SR)) -> np.ndarray:
    y = y if y.ndim == 1 else np.sqrt((y.astype(np.float64) ** 2).mean(1))
    k = len(y) // win * win
    return 20 * np.log10(np.sqrt((y[:k].astype(np.float64).reshape(-1, win) ** 2).mean(1)) + 1e-12)


@settings(max_examples=200, deadline=None)
@given(act=st.lists(st.booleans(), max_size=60), max_gap=st.integers(-1, 12))
def test_hold_gaps_properties(act, max_gap):
    """A superset of the input; it fills exactly the inner inactive runs of at most ``max_gap`` blocks (whole runs);
    the edges are untouched."""
    from rushes.audio.chain import hold_gaps

    a = np.array(act, bool)
    out = hold_gaps(a, max_gap)
    assert out.shape == a.shape and (out | a).tolist() == out.tolist()  # superset
    on = np.flatnonzero(a)
    if not on.size:
        assert out.tolist() == a.tolist()
        return
    assert not out[: on[0]].any() and not out[on[-1] + 1 :].any()  # edges untouched
    for i in range(len(on) - 1):
        gap = slice(on[i] + 1, on[i + 1])
        n = on[i + 1] - on[i] - 1
        if n:
            assert out[gap].all() == (0 < n <= max_gap) and out[gap].any() == out[gap].all()


def test_duck_holds_through_a_short_gap_and_releases_in_a_long_one(tmp_path):
    """A planted 0.6 s pause inside speech: the bed stays ducked (no release); a 2.5 s pause still lets it come up."""
    from rushes.audio.chain import DEFAULTS, music_bed, speech_activity

    voice, words = _voice_with_gaps([(2.0, 2.6), (4.5, 7.0)], dur=8.0)
    C = {**DEFAULTS, "duck_hold": 1.2}
    bed, info = music_bed(_bed_file(tmp_path), voice, SR, speech_activity(voice, SR, words), C)
    assert bed.ndim == 2 and bed.shape == (len(voice), 2)
    lv = _rms_db_series(bed)
    t = (np.arange(len(lv)) + 0.5) * 0.05
    ducked = np.median(lv[(t > 1.0) & (t < 1.9)])
    assert lv[(t > 2.0) & (t < 2.6)].max() <= ducked + 1.0, "the duck released inside a 0.6 s pause"
    assert lv[(t > 6.0) & (t < 6.9)].min() >= ducked + 8.0, "a long pause must still let the bed up"
    assert info["duck_hold"] == 1.2


def test_duck_hold_measures_the_real_gap_between_words(tmp_path):
    """Through finish's padded speech mask, 1.2 s means a 1.2 s pause between words: 1.1 s held, 1.3 s released (the
    padded mask alone would hold it, its gap being 0.2 s shorter)."""
    from rushes.audio.chain import DEFAULTS, SPEECH_PAD, music_bed, speech_activity

    voice, words = _voice_with_gaps([(2.0, 3.1), (5.0, 6.3)], dur=8.0)
    act = speech_activity(voice, SR, words)
    bed, _ = music_bed(_bed_file(tmp_path), voice, SR, act, {**DEFAULTS, "duck_hold": 1.2}, pad=SPEECH_PAD)
    lv = _rms_db_series(bed)
    t = (np.arange(len(lv)) + 0.5) * 0.05
    ducked = np.median(lv[(t > 1.0) & (t < 1.9)])
    assert lv[(t > 2.0) & (t < 3.1)].max() <= ducked + 1.0, "a 1.1 s pause must stay ducked"
    assert lv[(t > 5.6) & (t < 6.2)].max() >= ducked + 6.0, "a 1.3 s pause must release"


def test_without_hold_the_bed_swells_in_the_short_gap(tmp_path):
    """The pumping PF8 removes: hold 0 releases in the 0.6 s gap."""
    from rushes.audio.chain import DEFAULTS, music_bed, speech_activity

    voice, words = _voice_with_gaps([(2.0, 2.6)], dur=5.0)
    bed, _ = music_bed(_bed_file(tmp_path), voice, SR, speech_activity(voice, SR, words), {**DEFAULTS, "duck_hold": 0.0})
    lv = _rms_db_series(bed)
    t = (np.arange(len(lv)) + 0.5) * 0.05
    assert lv[(t > 2.0) & (t < 2.6)].max() > np.median(lv[(t > 1.0) & (t < 1.9)]) + 3.0


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_finish_mix_is_stereo_with_the_voice_centred_and_the_bed_wide(tmp_path):
    """The master bus is stereo: voice centred (L == R without a bed), the bed's L-R difference survives the mix."""
    from rushes.audio.chain import finish

    voice, words = _voice_with_gaps([(2.0, 2.6)], dur=6.0)
    rng = np.random.default_rng(3)
    voice = (voice + rng.standard_normal(len(voice)).astype(np.float32) * 1e-4).astype(np.float32)
    sf.write(tmp_path / "v.wav", voice, SR, subtype="FLOAT")
    finish(tmp_path / "v.wav", words, {"denoise": "off"}, tmp_path / "dry")
    dry, _ = sf.read(tmp_path / "dry" / "mix.wav", dtype="float32", always_2d=True)
    assert dry.shape[1] == 2
    np.testing.assert_array_equal(dry[:, 0], dry[:, 1])
    finish(tmp_path / "v.wav", words, {"denoise": "off", "music": str(_bed_file(tmp_path))}, tmp_path / "wet")
    wet, _ = sf.read(tmp_path / "wet" / "mix.wav", dtype="float32", always_2d=True)
    assert wet.shape[1] == 2
    side = wet[:, 0] - wet[:, 1]
    assert np.sqrt((side.astype(np.float64) ** 2).mean()) > 1e-3  # the stereo image of the bed is still there
    vb, _ = sf.read(tmp_path / "wet" / "voice_bus.wav", dtype="float32", always_2d=True)
    assert vb.shape[1] == 1  # the voice bus stays mono


def test_stereo_loudness_and_linked_limiter():
    """BS.1770 sums channel powers: a mono signal centred at -3 dB per channel measures what the mono does; the limiter
    applies one linked gain to both channels."""
    from rushes.audio.dsp import integrated_loudness, limit, true_peak_db

    rng = np.random.default_rng(1)
    m = (rng.standard_normal(SR * 3) * 0.1).astype(np.float32)
    st_ = np.stack([m, m], 1) * np.float32(np.sqrt(0.5))
    assert abs(integrated_loudness(st_, SR) - integrated_loudness(m, SR)) < 0.02
    lr = np.stack([m, 0.3 * m], 1)
    y, gr = limit(lr, SR, -12.0)
    assert y.shape == lr.shape and true_peak_db(y, SR) <= -11.9
    ratio = y[:, 1] / np.where(np.abs(y[:, 0]) > 1e-4, y[:, 0], np.nan)
    assert np.nanmax(np.abs(ratio - 0.3)) < 1e-3  # linked: the image does not move


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_delivery_is_stereo_aac_384k(tmp_path):
    """encode_delivery writes 2-channel AAC at the profile bitrate (base: 384k): a mono mix is upmixed, a stereo one
    keeps its difference."""
    import subprocess

    from rushes.hardware import EncoderChoice
    from rushes.media import audio_streams, probe
    from rushes.profiles import load
    from rushes.render.compose import encode_delivery

    assert load("base").get("render.audio_bitrate") == "384k"
    pic = tmp_path / "p.mkv"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=320x180:r=30:d=1", "-c:v", "ffv1", pic], check=True
    )
    rng = np.random.default_rng(2)
    lr = (rng.standard_normal((SR, 2)) * 0.1).astype(np.float32)
    for name, a in (("mono", lr[:, 0]), ("stereo", lr)):
        wav = tmp_path / f"{name}.wav"
        sf.write(wav, a, SR, subtype="FLOAT")
        out = tmp_path / f"{name}.mp4"
        encode_delivery(pic, wav, EncoderChoice.delivery("cpu", "libx264", 23), out, fps=30.0, frames=30, audio_bitrate="384k")
        s = audio_streams(probe(out))[0]
        assert int(s["channels"]) == 2, name
        dec = tmp_path / f"{name}_dec.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", out, "-c:a", "pcm_f32le", dec], check=True)
        d, _ = sf.read(dec, dtype="float32", always_2d=True)
        side = np.sqrt(((d[:, 0] - d[:, 1]).astype(np.float64) ** 2).mean())
        mid = np.sqrt(((d[:, 0] + d[:, 1]).astype(np.float64) ** 2).mean())
        assert (side > 0.5 * mid) if name == "stereo" else (side < 0.1 * mid), (name, side, mid)  # AAC: ~-24 dB residue
