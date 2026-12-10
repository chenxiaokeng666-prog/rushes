"""Numpy/scipy building blocks of the voice finish chain: loudness (ITU-R BS.1770-4), true peak, envelopes, ballistics,
zero-phase band splits and a look-ahead true-peak limiter.

Control curves run at a 1 ms block rate (``STEP_S``): gains are computed per block and interpolated back to samples.
"""

from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.ndimage import minimum_filter1d, uniform_filter1d

STEP_S = 0.001  # control block: 1 ms
OVERSAMPLE = 4  # true peak: 4x oversampling (BS.1770-4 annex 2)
_CHUNK_S = 10.0  # oversampling runs in chunks so a long take never holds a 4x copy in memory


def db(x: np.ndarray | float) -> np.ndarray | float:
    return 20 * np.log10(np.maximum(np.abs(x), 1e-12))


def undb(g: np.ndarray | float) -> np.ndarray | float:
    return 10 ** (np.asarray(g) / 20)


def step_of(sr: int) -> int:
    return max(1, round(sr * STEP_S))


# ---- loudness ---------------------------------------------------------------------------------------------------------


def k_weight_sos(sr: int) -> np.ndarray:
    """The BS.1770 K-weighting pre-filter (high shelf + RLB high-pass) for any sample rate; exact at 48 kHz."""
    f0, g, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = np.tan(np.pi * f0 / sr)
    vh = 10 ** (g / 20)
    vb = vh**0.4996667741545416
    a0 = 1 + k / q + k * k
    shelf = [(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0]
    shelf += [1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    f0, q = 38.13547087602444, 0.5003270373238773
    k = np.tan(np.pi * f0 / sr)
    a0 = 1 + k / q + k * k
    hp = [1.0, -2.0, 1.0, 1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    return np.array([shelf, hp])


def _block_power(x: np.ndarray, sr: int, win_s: float, hop_s: float) -> np.ndarray:
    """Mean square of the K-weighted signal over ``win_s`` windows every ``hop_s``; ``(n, channels)`` sums the
    channels' powers (BS.1770, every channel weighted 1: stereo and mono)."""
    if x.ndim > 1:
        ps = [_block_power(x[:, c], sr, win_s, hop_s) for c in range(x.shape[1])]
        return np.sum(ps, axis=0) if ps else np.zeros(0)
    y = signal.sosfilt(k_weight_sos(sr), x.astype(np.float64))
    win, hop = round(win_s * sr), round(hop_s * sr)
    if len(y) < win:
        return np.zeros(0)
    c = np.concatenate([[0.0], np.cumsum(y * y)])
    starts = np.arange(0, len(y) - win + 1, hop)
    return np.maximum((c[starts + win] - c[starts]) / win, 0.0)  # cumsum differences can dip under 0 (see mean_square)


def integrated_loudness(x: np.ndarray, sr: int) -> float:
    """BS.1770-4 gated integrated loudness (LUFS) of a mono ``(n,)`` or multichannel ``(n, channels)`` signal; -70 for
    silence or under 400 ms."""
    z = _block_power(x, sr, 0.4, 0.1)
    if z.size == 0:
        return -70.0
    lk = -0.691 + 10 * np.log10(z + 1e-30)
    z = z[lk > -70]
    if z.size == 0:
        return -70.0
    rel = -0.691 + 10 * np.log10(z.mean()) - 10
    z = z[-0.691 + 10 * np.log10(z) > rel]
    return float(-0.691 + 10 * np.log10(z.mean())) if z.size else -70.0


def momentary(x: np.ndarray, sr: int) -> np.ndarray:
    """Momentary loudness (400 ms window) every 100 ms, LUFS, ungated."""
    return -0.691 + 10 * np.log10(_block_power(x, sr, 0.4, 0.1) + 1e-30)


# ---- peaks ------------------------------------------------------------------------------------------------------------


def peak_blocks(x: np.ndarray, sr: int, step: int | None = None) -> np.ndarray:
    """Per-block maximum of |x| oversampled 4x (true peak per block), linear; the maximum over channels for
    ``(n, channels)``."""
    step = step or step_of(sr)
    if x.ndim > 1:
        return np.max([peak_blocks(x[:, c], sr, step) for c in range(x.shape[1])], axis=0).astype(np.float32)
    nb = -(-len(x) // step)
    out = np.zeros(nb, np.float32)
    chunk = max(step, int(_CHUNK_S * sr) // step * step)
    pad = 64
    for s in range(0, len(x), chunk):
        a, b = max(0, s - pad), min(len(x), s + chunk + pad)
        up = np.abs(signal.resample_poly(x[a:b].astype(np.float64), OVERSAMPLE, 1))
        up = up[(s - a) * OVERSAMPLE : (s - a + min(chunk, len(x) - s)) * OVERSAMPLE]
        m = -(-len(up) // (step * OVERSAMPLE))
        up = np.pad(up, (0, m * step * OVERSAMPLE - len(up)))
        out[s // step : s // step + m] = up.reshape(m, -1).max(1)
    return out


def true_peak_db(x: np.ndarray, sr: int) -> float:
    pk = peak_blocks(x, sr, step=max(1, int(sr)))
    return float(db(pk.max())) if pk.size else -120.0


# ---- envelopes and ballistics -----------------------------------------------------------------------------------------


def mean_square(x: np.ndarray, n: int) -> np.ndarray:
    """Centred moving mean square over ``n`` samples, never negative.

    ``uniform_filter1d`` keeps a running sum, so after loud audio a run of digital silence comes out slightly *negative*
    (about -1e-15 of the loud part's power): ``log10`` of that is NaN, and one NaN through ``ballistics`` spoils every
    later sample (finding 12, the de-esser on a hot OBS mic track). Clamped at 0 here, for every caller."""
    return np.maximum(uniform_filter1d(x.astype(np.float64) ** 2, max(1, n), mode="constant"), 0.0)


def rms_env_db(x: np.ndarray, n: int) -> np.ndarray:
    """Centred moving RMS over ``n`` samples, dB (-240 dB for digital silence, never NaN)."""
    return 10 * np.log10(mean_square(x, n) + 1e-24)


def ctrl(xdb: np.ndarray, step: int) -> np.ndarray:
    """A per-sample dB curve -> control rate (the maximum inside each block)."""
    m = -(-len(xdb) // step)
    return np.pad(xdb, (0, m * step - len(xdb)), mode="edge").reshape(m, step).max(1)


def to_samples(g: np.ndarray, n: int, step: int) -> np.ndarray:
    """A control-rate curve -> per sample, linearly between block centres."""
    t = (np.arange(len(g)) + 0.5) * step
    return np.interp(np.arange(n), t, g)


def ballistics(g: np.ndarray, step_s: float, attack: float, release: float) -> np.ndarray:
    """One-pole smoothing of a gain-reduction curve in dB (<= 0): toward more reduction uses ``attack``, back ``release``."""
    a_at, a_re = np.exp(-step_s / max(attack, 1e-6)), np.exp(-step_s / max(release, 1e-6))
    y = np.empty(len(g))
    s = 0.0
    for i, v in enumerate(g.tolist()):
        c = a_at if v < s else a_re
        s = c * s + (1 - c) * v
        y[i] = s
    return y


def band(x: np.ndarray, sr: int, lo: float | None, hi: float | None, order: int = 4) -> np.ndarray:
    """Zero-phase band (filtfilt), so ``x - (1 - g) * band`` changes only that band: split-band dynamics."""
    nyq = 0.49 * sr
    if lo is None:
        sos = signal.butter(order, min(hi, nyq), "lowpass", fs=sr, output="sos")
    elif hi is None or hi >= nyq:
        sos = signal.butter(order, lo, "highpass", fs=sr, output="sos")
    else:
        sos = signal.butter(order, [lo, hi], "bandpass", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, x.astype(np.float64))


def peaking_sos(f: float, q: float, gain_db: float, sr: int) -> np.ndarray:
    """RBJ peaking bell."""
    a = 10 ** (gain_db / 40)
    w = 2 * np.pi * f / sr
    al = np.sin(w) / (2 * q)
    b0, b1, b2 = 1 + al * a, -2 * np.cos(w), 1 - al * a
    a0, a1, a2 = 1 + al / a, -2 * np.cos(w), 1 - al / a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])


def highshelf_sos(f: float, gain_db: float, sr: int, s: float = 1.0) -> np.ndarray:
    """RBJ high shelf (slope ``s`` = 1: the steepest without overshoot), ``gain_db`` above ``f``."""
    a = 10 ** (gain_db / 40)
    w = 2 * np.pi * f / sr
    al = np.sin(w) / 2 * np.sqrt((a + 1 / a) * (1 / s - 1) + 2)
    c, r = np.cos(w), 2 * np.sqrt(a) * al
    b0, b1, b2 = a * ((a + 1) + (a - 1) * c + r), -2 * a * ((a - 1) + (a + 1) * c), a * ((a + 1) + (a - 1) * c - r)
    a0, a1, a2 = (a + 1) - (a - 1) * c + r, 2 * ((a - 1) - (a + 1) * c), (a + 1) - (a - 1) * c - r
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])


# ---- limiter ----------------------------------------------------------------------------------------------------------


def limit(
    x: np.ndarray,
    sr: int,
    ceiling_db: float,
    attack: float = 0.005,
    release: float = 0.08,
    peaks: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Look-ahead limiter on 4x-oversampled peaks: no sample (and no inter-sample peak at the detector) above the ceiling.

    The required gain per 1 ms block is min-filtered over the look-ahead (``attack``) so it is reached before the peak,
    released with a one-pole ``release``, averaged over the look-ahead for a smooth ramp, then min-filtered by one block
    so the per-sample interpolation never exceeds what any block needs. Returns ``(y, gain_reduction_db_per_block)``.
    ``peaks`` = ``peak_blocks(x, sr)`` when the caller already has it (it scales linearly with gain). ``(n, channels)``:
    one gain for every channel (linked, the image never moves).
    """
    step = step_of(sr)
    pk = peak_blocks(x, sr, step) if peaks is None else peaks
    req = np.minimum(0.0, ceiling_db - db(pk.astype(np.float64)))
    if not (req < 0).any():
        return x.astype(np.float32, copy=True), np.zeros(len(req))
    a = max(1, round(attack / STEP_S))
    m = minimum_filter1d(req, 2 * a + 1, mode="nearest")
    y = ballistics(m, STEP_S, 1e-6, release)  # instant down (the look-ahead already ramps), released slowly
    y = np.minimum(y, m)
    y = uniform_filter1d(y, 2 * a + 1, mode="nearest")
    y = minimum_filter1d(y, 3, mode="nearest")
    g = undb(to_samples(y, len(x), step))
    return (x * (g[:, None] if x.ndim > 1 else g)).astype(np.float32), -y
