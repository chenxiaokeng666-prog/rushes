"""How a sentence is said: pause before it, loudness peak, pitch peak (for the camera moves; DESIGN 10.10b).

A move is driven by what is said (``work/salience.json``); this module adds how it is said, so a point the speaker
leans on counts a little more than the same words said flat. Pure numpy, CPU, cheap: the loudness is the cut stage's
own RMS envelope (``trims.envelope_file``) and the pitch a short autocorrelation estimate on the voice track (no model).

``sentence_prosody`` returns, per sentence id, ``lift`` (0-1: the strongest of the three cues) and ``cues`` (readable
strings such as ``"after a 0.8 s pause"``). The planner adds ``LIFT_WEIGHT x lift`` to a sentence's salience, only when
the salience itself is already above ``SAL_FLOOR``: delivery can tip a borderline point over the line, never make a
flat sentence a key point.
"""

from __future__ import annotations

import bisect

import numpy as np

LIFT_WEIGHT = 0.15  # most a delivery cue adds to a salience score
SAL_FLOOR = 0.2  # below this salience, delivery adds nothing
PAUSE_MIN_S = 0.4  # a gap before the sentence at least this long is a pause before a point
PAUSE_FULL_S = 1.0  # ... and counts in full from here
Z_FULL = 2.0  # a peak this many standard deviations above the take's usual counts in full
Z_MIN = 0.75  # below this a peak is not a cue
F0_LO, F0_HI = 70.0, 400.0  # speaking range searched, Hz
FRAME_S = 0.04  # pitch analysis window
HOP_S = 0.02


def pitch_track(x: np.ndarray, rate: int, hop_s: float = HOP_S, chunk_frames: int = 1500) -> np.ndarray:
    """Hz per ``hop_s`` (0 where unvoiced): normalised autocorrelation per window, voiced above 0.45 and above a floor
    a tenth of the speech level. The autocorrelation is corrected for the analysis window's own decay, so a period
    and its repeats score alike, and among peaks within 1 % of the best the shortest lag wins; a faint fundamental under a
    strong second harmonic still reads as the fundamental. Frames are processed ``chunk_frames`` at a time (bounded memory on a long take;
    the answer does not depend on the chunk size). A cheap estimate, used only through z-scores over a whole take."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    n, h = int(rate * FRAME_S), max(1, int(rate * hop_s))
    if len(x) < n + h:
        return np.zeros(0)
    lo, hi = int(rate / F0_HI), min(int(rate / F0_LO), n - 1)
    view = np.lib.stride_tricks.sliding_window_view(x, n)[::h]
    rms = np.concatenate([np.sqrt(((v - v.mean(axis=1, keepdims=True)) ** 2).mean(axis=1)) for v in _chunks(view, chunk_frames)])
    floor = max(1e-4, 0.1 * float(np.percentile(rms, 95)))  # well under the speech level, over room noise
    size = 1 << (2 * n - 1).bit_length()
    win = np.hanning(n).astype(np.float32)
    wspec = np.fft.rfft(win, size)
    wac = np.fft.irfft(wspec * np.conj(wspec), size)[: hi + 1]
    wac = np.maximum(wac / wac[0], 0.2)
    out = []
    for v in _chunks(view, chunk_frames):
        f = v - v.mean(axis=1, keepdims=True)
        spec = np.fft.rfft(f * win, size, axis=1)
        ac = np.fft.irfft(spec * np.conj(spec), size, axis=1)[:, : hi + 1]
        ac = ac / np.maximum(ac[:, :1], 1e-12) / wac  # divided by the window's own decay: a period and its half score alike
        seg = ac[:, lo : hi + 1]
        best = seg.max(axis=1)
        pad = np.pad(seg, ((0, 0), (1, 1)), constant_values=-1.0)
        top = (seg >= pad[:, :-2]) & (seg >= pad[:, 2:]) & (seg >= 0.99 * best[:, None])  # local maxima tied with the best
        lag = lo + top.argmax(axis=1)  # the shortest of the tied: a period, not its repeats
        peak = ac[np.arange(len(ac)), lag]
        out.append((peak, lag))
    peak = np.concatenate([p for p, _ in out])
    lag = np.concatenate([lg for _, lg in out])
    voiced = (peak > 0.45) & (rms > floor)
    return np.where(voiced, rate / lag, 0.0)


def _chunks(a: np.ndarray, size: int):  # noqa: ANN202
    for i in range(0, len(a), size):
        yield np.ascontiguousarray(a[i : i + size])


def _z(vals: dict[int, float]) -> dict[int, float]:
    vals = {k: v for k, v in vals.items() if np.isfinite(v)}  # one NaN must not disable the take-wide scores
    if len(vals) < 4:
        return dict.fromkeys(vals, 0.0)
    a = np.array(list(vals.values()))
    sd = float(a.std())
    mu = float(a.mean())
    return {k: (v - mu) / sd if sd > 1e-9 else 0.0 for k, v in vals.items()}


def sentence_prosody(
    sentences: list[dict],
    words: list[dict],
    env_db: np.ndarray | None,
    pitch_hz: np.ndarray | None,
    env_hop: float = 0.01,
    pitch_hop: float = HOP_S,
) -> dict[int, dict]:
    """Per sentence id: ``{"lift": 0-1, "cues": [...], "pause": s, "energy_z": z, "pitch_z": z}`` (Take time; the
    sentences carry ``t0``/``t1``; ``words`` give the silence before each sentence)."""
    ws = sorted(words or [], key=lambda w: float(w["t0"]))
    starts = [float(w["t0"]) for w in ws]
    ends = np.maximum.accumulate([float(w["t1"]) for w in ws]) if ws else np.zeros(0)  # latest end so far
    pause: dict[int, float] = {}
    energy: dict[int, float] = {}
    pitch: dict[int, float] = {}
    med = None
    if pitch_hz is not None and len(pitch_hz):
        v = pitch_hz[pitch_hz > 0]
        med = float(np.median(v)) if len(v) else None
    for s in sentences:
        sid, t0, t1 = int(s["id"]), float(s["t0"]), float(s["t1"])
        before = bisect.bisect_left(starts, t0 - 1e-6)  # words that start before the sentence
        pause[sid] = max(0.0, t0 - float(ends[before - 1])) if before else 0.0
        if env_db is not None and len(env_db):
            seg = env_db[int(t0 / env_hop) : max(int(t0 / env_hop) + 1, int(t1 / env_hop))]
            if len(seg):
                energy[sid] = float(np.percentile(seg, 90))
        if med and pitch_hz is not None:
            seg = pitch_hz[int(t0 / pitch_hop) : max(int(t0 / pitch_hop) + 1, int(t1 / pitch_hop))]
            seg = seg[seg > 0]
            if len(seg) >= 5:
                pitch[sid] = 12.0 * float(np.log2(np.percentile(seg, 90) / med))
    ze, zp = _z(energy), _z(pitch)
    out: dict[int, dict] = {}
    for s in sentences:
        sid = int(s["id"])
        parts: list[tuple[float, str]] = []
        p = pause.get(sid, 0.0)
        if p >= PAUSE_MIN_S:
            parts.append((min(1.0, 0.5 + 0.5 * (p - PAUSE_MIN_S) / (PAUSE_FULL_S - PAUSE_MIN_S)), f"after a {p:.1f} s pause"))
        for z, label in ((ze.get(sid, 0.0), "loudness peak"), (zp.get(sid, 0.0), "pitch peak")):
            if z >= Z_MIN:
                parts.append((min(1.0, 0.5 + 0.5 * (z - Z_MIN) / (Z_FULL - Z_MIN)), label))
        out[sid] = {
            "lift": round(max((v for v, _ in parts), default=0.0), 3),
            "cues": [c for _, c in parts],
            "pause": round(p, 3),
            "energy_z": round(ze.get(sid, 0.0), 3),
            "pitch_z": round(zp.get(sid, 0.0), 3),
        }
    return out
