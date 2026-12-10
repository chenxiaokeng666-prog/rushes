"""How a sentence is said: pause before it, loudness peak, pitch peak (rushes.picture.prosody)."""

import numpy as np

from rushes.picture import prosody as P

RATE = 16000


def tone(f0: float, secs: float, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(RATE * secs)) / RATE
    return amp * (np.sin(2 * np.pi * f0 * t) + 0.4 * np.sin(4 * np.pi * f0 * t))


def test_pitch_track_finds_a_steady_tone_and_skips_silence():
    x = np.concatenate([tone(180.0, 1.0), np.zeros(RATE // 2), tone(260.0, 1.0)])
    hz = P.pitch_track(x, RATE)
    first, last = hz[10:40], hz[-40:-10]
    assert abs(float(np.median(first[first > 0])) - 180.0) < 6
    assert abs(float(np.median(last[last > 0])) - 260.0) < 8
    gap = hz[int(1.1 / P.HOP_S) : int(1.4 / P.HOP_S)]
    assert (gap == 0).all()


def _take(n=8):
    """n one-second sentences 0.3 s apart; sentence 5 is higher and louder and follows a 1.2 s pause."""
    sents, words, parts, t = [], [], [], 0.0
    for i in range(n):
        gap = 1.2 if i == 5 else 0.3
        parts.append(np.zeros(int(RATE * gap)))
        t += gap
        f, amp = (320.0, 0.8) if i == 5 else (150.0 + 4 * i, 0.2)
        parts.append(tone(f, 1.0, amp))
        sents.append({"id": i, "t0": round(t, 3), "t1": round(t + 1.0, 3), "text": f"sentence {i}"})
        words.append({"i": i, "w": f"w{i}", "t0": round(t, 3), "t1": round(t + 1.0, 3)})
        t += 1.0
    return sents, words, np.concatenate(parts)


def test_sentence_prosody_lifts_the_pointed_sentence_only():
    from rushes.trims import envelope

    sents, words, x = _take()
    pr = P.sentence_prosody(sents, words, envelope(x, RATE, 0.01), P.pitch_track(x, RATE))
    assert pr[5]["lift"] > 0.5
    assert any("pause" in c for c in pr[5]["cues"]) and any("pitch" in c for c in pr[5]["cues"])
    assert any("loudness" in c for c in pr[5]["cues"])
    assert all(pr[i]["lift"] == 0 for i in (1, 2, 3, 7))
    assert pr[5]["pause"] == 1.2


def test_without_audio_only_pauses_count():
    sents, words, _x = _take()
    pr = P.sentence_prosody(sents, words, None, None)
    assert pr[5]["cues"] == ["after a 1.2 s pause"] and pr[5]["lift"] == 1.0
    assert pr[3]["lift"] == 0.0


def test_a_strong_second_harmonic_is_not_an_octave_high_pitch():
    t = np.arange(RATE) / RATE
    x = 0.3 * np.sin(2 * np.pi * 120 * t) + 0.5 * np.sin(4 * np.pi * 120 * t)  # the 2nd harmonic is louder
    hz = P.pitch_track(x, RATE)
    v = hz[hz > 0]
    assert len(v) and abs(float(np.median(v)) - 120.0) < 8


def test_a_dominant_second_harmonic_over_a_faint_fundamental_still_reads_the_fundamental():
    t = np.arange(RATE) / RATE
    x = 0.05 * np.sin(2 * np.pi * 120 * t) + 0.5 * np.sin(4 * np.pi * 120 * t)
    v = P.pitch_track(x, RATE)
    v = v[v > 0]
    assert len(v) and abs(float(np.median(v)) - 120.0) < 8


def test_a_nan_in_the_envelope_does_not_disable_the_take_wide_scores():
    from rushes.trims import envelope

    sents, words, x = _take()
    env = envelope(x, RATE, 0.01)
    env[int(sents[2]["t0"] * 100) + 3] = np.nan
    pr = P.sentence_prosody(sents, words, env, P.pitch_track(x, RATE))
    assert pr[5]["lift"] > 0.5 and any("loudness" in c for c in pr[5]["cues"])


def test_the_pitch_track_is_chunked_and_gives_the_same_answer():
    x = np.concatenate([tone(150 + 5 * i, 1.0, 0.2) for i in range(8)])
    whole = P.pitch_track(x, RATE)
    assert len(whole) > 300
    assert np.array_equal(whole, P.pitch_track(x, RATE, chunk_frames=37))
