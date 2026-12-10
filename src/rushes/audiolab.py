"""Deterministic spoken-word audio measurements, shared by the audio stage and the QA gates.

I / LRA / TP / M_max   EBU R128 integrated loudness, loudness range, true peak, max momentary loudness (ffmpeg ebur128)
crest, crest_med       transient peak vs speech RMS; crest_med = median over 400 ms speech windows. Natural close-mic
                       speech: 14-20 dB raw, 10-14 dB well processed, < 8 dB sounds squashed
crest999               like crest, with the 99.9th percentile of |x| in speech frames as the peak (robust to one stray peak)
hf_ratio               speech-frame energy above 5 kHz relative to the whole band (dB): brightness / harshness; the qa
                       ``harshness`` gate compares the master's with the source voice's
lowmid_ratio           speech energy at 150-400 Hz relative to the whole band (dB): warmth / mud (qa ``lowmid``)
sub150_ratio           speech energy under 150 Hz relative to the whole band (dB): boom (qa ``boom``)
bands                  speech-frame energy per band relative to the 400-1k band (dB): boom < 120 Hz ... air 9-16 kHz
floor, floor_pause     noise floor (quietest 10 % of 50 ms frames); floor_pause = room tone away from any word
clipped                samples at full scale

Also: ``momentary_series`` (400 ms loudness every 100 ms), ``window_crest``, ``band_balance``, ``limiter_share`` (share of
time a limiter is in gain reduction, from its input and output), ``lag_samples`` (audio offset by cross-correlation) and
``dynamics_gates`` (crest, limiter, pause floor; a value that was not measured fails), and ``speech_dynamics``
(speech-only 3 s LRA and the spread of speech p90 levels between 30 s windows).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from .media import r128

BANDS = [
    ("boom", 20, 120),
    ("warm", 120, 200),
    ("mud", 200, 400),
    ("body", 400, 1000),
    ("lowmid", 1000, 2000),
    ("harsh", 2000, 5000),
    ("sib", 5000, 9000),
    ("air", 9000, 16000),
]


def db(x: float) -> float:
    return float(20 * np.log10(max(float(x), 1e-12)))


def frames(x: np.ndarray, sr: int, ms: int = 50) -> tuple[np.ndarray, int]:
    n = int(sr * ms / 1000)
    k = len(x) // n
    return x[: k * n].reshape(k, n), n


def pause_mask(nfr: int, n: int, sr: int, words: list[tuple[float, float]], gap: float = 0.12) -> np.ndarray:
    c = (np.arange(nfr) + 0.5) * n / sr
    ok = np.ones(nfr, bool)
    for a, b in words:
        ok &= ~((c > a - gap) & (c < b + gap))
    return ok


def window_crest(fr: np.ndarray, act: np.ndarray, per: int = 8) -> float | None:
    """Median over windows of ``per`` speech frames (8 x 50 ms = 400 ms) of sample peak / RMS, dB; None without speech.

    Natural speech is about 13-16 dB; a limiter pinning every syllable pulls it to 8-10 dB."""
    k = len(fr) // per * per
    if not k:
        return None
    w = fr[:k].reshape(-1, per * fr.shape[1])
    a = act[:k].reshape(-1, per).all(1)
    if not a.any():
        return None
    pk = np.abs(w[a]).max(1)
    rms = np.sqrt((w[a].astype(np.float64) ** 2).mean(1)) + 1e-12
    return round(float(np.median(20 * np.log10(pk / rms + 1e-12))), 2)


def band_balance(sp: np.ndarray, sr: int) -> dict[str, float]:
    """Speech energy per band relative to the 400-1000 Hz body band (dB); bands above Nyquist are left out."""
    from scipy import signal  # noqa: PLC0415

    if sp.size < 4096:
        return {}
    f, p = signal.welch(sp, sr, nperseg=4096)
    e = {k: float(p[(f >= a) & (f < b)].sum()) for k, a, b in BANDS if b <= sr / 2}
    body = e.get("body", 0.0) + 1e-30
    return {k: round(float(10 * np.log10(v / body + 1e-20)), 1) for k, v in e.items()}


HF_CUT = 5000.0  # Hz: the high band of ``hf_ratio`` (sibilance and air)


LOWMID = (150.0, 400.0)  # Hz: chest and mud: where warmth adds and boxiness lives
BOOM_CUT = 150.0  # Hz: energy under this is boom (with the fundamental of a low voice)
BOOM_SOURCE_RISE = 1.0  # dB: QA allows this much more sub-150 share than the original source


def band_ratio(sp: np.ndarray, sr: int, lo: float | None, hi: float | None) -> float | None:
    """Energy of ``sp`` (speech frames, joined) between ``lo`` and ``hi`` Hz (None: open) relative to the whole band, dB;
    None when too short or silent."""
    from scipy import signal  # noqa: PLC0415

    if sp.size < 4096:
        return None
    f, p = signal.welch(sp.astype(np.float64), sr, nperseg=4096)
    tot = float(p.sum())
    if not np.isfinite(tot) or tot <= 0:
        return None
    sel = (f >= (lo or 0.0)) & (f < (hi or np.inf))
    return round(float(10 * np.log10(float(p[sel].sum()) / tot + 1e-20)), 2)


def hf_ratio(sp: np.ndarray, sr: int, cut: float = HF_CUT) -> float | None:
    """Energy above ``cut`` Hz relative to the whole band (dB) of ``sp`` (speech frames, joined); None when too short or
    silent. A voice made brighter by processing reads higher than its source."""
    return band_ratio(sp, sr, cut, None)


def _speech(x: np.ndarray, sr: int) -> np.ndarray | None:
    x = x.mean(1) if x.ndim > 1 else x
    fr, _n = frames(np.asarray(x, np.float32), sr)
    if len(fr) == 0:
        return None
    fdb = 20 * np.log10(np.sqrt((fr.astype(np.float64) ** 2).mean(1)) + 1e-12)
    return fr[fdb > np.percentile(fdb, 95) - 30].ravel()


def tone_ratios(x: np.ndarray, sr: int) -> dict[str, float | None]:
    """The tone of the speech frames of ``x``: ``hf_ratio`` (> 5 kHz), ``lowmid_ratio`` (150-400 Hz) and
    ``sub150_ratio`` (< 150 Hz), each relative to the whole band, dB."""
    sp = _speech(x, sr)
    if sp is None:
        return {"hf_ratio": None, "lowmid_ratio": None, "sub150_ratio": None}
    return {
        "hf_ratio": hf_ratio(sp, sr),
        "lowmid_ratio": band_ratio(sp, sr, *LOWMID),
        "sub150_ratio": band_ratio(sp, sr, None, BOOM_CUT),
    }


def speech_hf_ratio(x: np.ndarray, sr: int) -> float | None:
    """``hf_ratio`` of the speech frames of ``x`` (mono or ``(n, channels)``), picked as ``measure`` picks them."""
    sp = _speech(x, sr)
    return None if sp is None else hf_ratio(sp, sr)


def momentary_series(path: str | Path) -> list[float]:
    """Momentary loudness (400 ms) every 100 ms, LUFS (ffmpeg ebur128)."""
    return r128(path)["M"]


SPEECH_FRAME_S = 0.1
SPEECH_SHORT_S = 3.0
SPEECH_REPORT_S = 30.0
SPEECH_PHRASE_GAP_S = 0.5


def speech_phrases(words: list[tuple[float, float]], max_gap: float = SPEECH_PHRASE_GAP_S) -> list[tuple[float, float]]:
    """Ordered word spans joined across ordinary within-phrase gaps of at most ``max_gap`` seconds."""
    spans = sorted((min(float(a), float(b)), max(float(a), float(b))) for a, b in words)
    phrases: list[tuple[float, float]] = []
    for a, b in spans:
        # A point-aligned word still overlaps the frame/sample beginning at its timestamp.
        if b == a:
            b = float(np.nextafter(b, np.inf))
        if phrases and a - phrases[-1][1] <= max_gap:
            phrases[-1] = (phrases[-1][0], max(phrases[-1][1], b))
        else:
            phrases.append((a, b))
    return phrases


def _speech_frames(x: np.ndarray, sr: int, words: list[tuple[float, float]] | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centres, K-weighted powers and a VAD mask for non-overlapping 100 ms frames.

    Word times, joined into phrases across ordinary pauses, are the deterministic VAD when present. A frame is active
    when its extent overlaps a phrase, so short and point-aligned words are not lost between frame centres. Without
    timings, frames within 30 dB of loud speech are active. The powers remain in wall-clock order.
    """
    from scipy import signal  # noqa: PLC0415

    from .audio.dsp import k_weight_sos  # noqa: PLC0415

    y = np.asarray(x, np.float32)
    y = y.mean(1) if y.ndim > 1 else y
    n = max(1, round(SPEECH_FRAME_S * sr))
    count = len(y) // n
    if count == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0, bool)
    weighted = signal.sosfilt(k_weight_sos(sr), y.astype(np.float64))[: count * n].reshape(count, n)
    power = np.maximum((weighted**2).mean(1), 0.0)
    centres = (np.arange(count) + 0.5) * n / sr
    if words:
        active = np.zeros(count, bool)
        starts = np.arange(count) * n / sr
        ends = starts + n / sr
        for a, b in speech_phrases(words):
            active |= (starts < b) & (ends > a)
    else:
        level = -0.691 + 10 * np.log10(power + 1e-30)
        active = level > np.percentile(level, 95) - 30
    active &= power > 1e-12
    return centres, power, active


def speech_level_series(x: np.ndarray, sr: int, words: list[tuple[float, float]] | None) -> tuple[np.ndarray, np.ndarray]:
    """Centres in wall time and 3 s short-term loudness for active speech phrases, with long pauses removed.

    Each short-term window contains up to three seconds of timed phrases, not wall time, so a between-phrase pause
    cannot widen the voice LRA or pull a leveller upward. The signal is K-weighted as in BS.1770.
    """
    from scipy.ndimage import uniform_filter1d  # noqa: PLC0415

    centres, power, active = _speech_frames(x, sr, words)
    p = power[active]
    if not len(p):
        return centres[active], np.zeros(0)
    win = min(len(p), max(1, round(SPEECH_SHORT_S / SPEECH_FRAME_S)))
    short = uniform_filter1d(p, win, mode="nearest")
    return centres[active], -0.691 + 10 * np.log10(short + 1e-30)


def speech_dynamics(x: np.ndarray, sr: int, words: list[tuple[float, float]] | None = None) -> dict:
    """Informational speech consistency: speech-only LRA and 30 s-window speech-p90 spread.

    ``voice_lra`` is p95 - p10 of the 3 s VAD-gated loudness series. ``speech_p90_30s_lufs`` is that series' p90
    in each wall-clock 30 s window that contains speech; ``speech_p90_spread_db`` is max - min of those
    values. These are measurements, not gates.
    """
    short_t, short = speech_level_series(x, sr, words)
    lra = float(np.percentile(short, 95) - np.percentile(short, 10)) if len(short) else 0.0
    p90: list[float] = []
    if len(short_t):
        for start in np.arange(0.0, short_t[-1] + SPEECH_REPORT_S, SPEECH_REPORT_S):
            take = (short_t >= start) & (short_t < start + SPEECH_REPORT_S)
            if take.any():
                p90.append(round(float(np.percentile(short[take], 90)), 2))
    spread = max(p90) - min(p90) if p90 else 0.0
    return {
        "voice_lra": round(lra, 2),
        "speech_p90_spread_db": round(float(spread), 2),
        "speech_p90_30s_lufs": p90,
        "speech_short_windows": int(len(short_t)),
    }


def limiter_share(before: np.ndarray, after: np.ndarray, sr: int, ms: float = 1.0) -> float:
    """Share of the live time (input block peak > -60 dBFS) a limiter takes more than 0.5 dB off, per ``ms`` block.

    The gain curve is smooth, so inside 1 ms the in/out peak ratio is the gain. Multichannel: the peak over channels."""
    before = np.abs(before).max(1) if before.ndim > 1 else before
    after = np.abs(after).max(1) if after.ndim > 1 else after
    n = max(1, round(sr * ms / 1000))
    k = min(len(before), len(after)) // n * n
    if not k:
        return 0.0
    pb = np.abs(before[:k]).reshape(-1, n).max(1) + 1e-9
    pa = np.abs(after[:k]).reshape(-1, n).max(1) + 1e-9
    live = pb > 1e-3
    if not live.any():
        return 0.0
    return float((20 * np.log10(pb[live] / pa[live]) > 0.5).mean())


def lag_samples(
    ref: np.ndarray, y: np.ndarray, sr: int, max_lag: int | None = None, max_s: float = 30.0, both: bool = True
) -> int:
    """Samples by which ``y`` lags ``ref`` (negative: leads), by cross-correlation of their first ``max_s`` seconds,
    searched within ``max_lag`` (default 0.2 s) each way (only forward when ``both`` is False). Short clips work."""
    from scipy import signal  # noqa: PLC0415

    max_lag = max_lag or int(0.2 * sr)
    n = min(len(ref), int(max_s * sr))
    a = ref[:n].astype(np.float64)
    b = y[: n + max_lag].astype(np.float64)
    if n == 0 or b.size == 0:
        return 0
    c = signal.correlate(b, a, mode="full", method="fft")  # index k <-> lag k - (n - 1)
    lo = n - 1 - (max_lag if both else 0)
    seg = c[max(0, lo) : n + max_lag]
    return int(np.argmax(seg)) + max(0, lo) - (n - 1)


def dynamics_gates(
    m: dict, limiter: float | None, min_crest: float = 9.0, max_limiter: float = 0.05, max_floor: float = -55.0
) -> dict[str, bool]:
    """The voice dynamics gates on a ``measure`` result: crest (sample peak and 400 ms window median) >= ``min_crest``,
    limiter in gain reduction < ``max_limiter`` of the time, pause floor <= ``max_floor``. A limiter share or pause
    floor that was not measured (None) fails; the caller records why."""
    cm = m.get("crest_med")
    fl = m.get("floor_pause")
    return {
        "crest": m.get("crest", 0.0) >= min_crest and (cm is None or cm >= min_crest),
        "limiter": limiter is not None and limiter < max_limiter,
        "pause_floor": fl is not None and fl <= max_floor,
    }


def measure(path: str | Path, words: list[tuple[float, float]] | None = None) -> dict:
    x2, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x2.mean(1)  # levels on the mid channel (a centred voice reads as one channel of it); peaks on every channel
    fr, n = frames(x, sr)
    if len(fr) == 0:
        return {"file": str(path), "dur": 0.0, "I": -70.0, "TP": -70.0, "LRA": 0.0, "clipped": 0}
    frms = np.sqrt((fr.astype(np.float64) ** 2).mean(1)) + 1e-12
    fdb = 20 * np.log10(frms)
    act = fdb > np.percentile(fdb, 95) - 30
    sp = fr[act].ravel()
    rms_sp = np.sqrt((sp.astype(np.float64) ** 2).mean()) if sp.size else 1e-12
    pk = float(np.abs(x2).max())
    live = np.sort(frms[frms > 1e-5])
    q = live[: max(1, len(live) // 10)] if live.size else np.array([1e-12])
    m = r128(path)
    res = {
        "file": str(path),
        "dur": round(len(x) / sr, 2),
        "I": m["I"],
        "LRA": m["LRA"],
        "TP": m["TP"],
        "M_max": m["M_max"],
        "peak": round(db(pk), 2),
        "rms_speech": round(db(rms_sp), 2),
        "crest": round(db(pk) - db(rms_sp), 2),
        "floor": round(db(np.sqrt((q**2).mean())), 1),
        "clipped": int((np.abs(x2) >= 0.999).sum()),
        "speech_frac": round(float(act.mean()), 3),
    }
    if sp.size:
        res["crest999"] = round(db(np.percentile(np.abs(sp), 99.9)) - db(rms_sp), 2)
    cm = window_crest(fr, act)
    if cm is not None:
        res["crest_med"] = cm
    res["bands"] = band_balance(sp, sr)
    res["hf_ratio"] = hf_ratio(sp, sr)
    res["lowmid_ratio"] = band_ratio(sp, sr, *LOWMID)
    res["sub150_ratio"] = band_ratio(sp, sr, None, BOOM_CUT)
    if words:
        pm = pause_mask(len(frms), n, sr, words) & (frms > 1e-5)
        res["floor_pause"] = round(float(np.percentile(fdb[pm], 10)), 1) if pm.sum() >= 4 else None
    return res
