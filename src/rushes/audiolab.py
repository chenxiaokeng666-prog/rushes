"""Deterministic spoken-word audio measurements, shared by the audio stage and the QA gates.

I / LRA / TP / M_max   EBU R128 integrated loudness, loudness range, true peak, max momentary loudness (ffmpeg ebur128)
crest, crest_med       transient peak vs speech RMS; crest_med = median over 400 ms speech windows. Natural close-mic
                       speech: 14-20 dB raw, 10-14 dB well processed, < 8 dB sounds squashed
floor, floor_pause     noise floor (quietest 10 % of 50 ms frames); floor_pause = room tone away from any word
clipped                samples at full scale
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from .media import r128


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


def measure(path: str | Path, words: list[tuple[float, float]] | None = None) -> dict:
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(1)
    fr, n = frames(x, sr)
    if len(fr) == 0:
        return {"file": str(path), "dur": 0.0, "I": -70.0, "TP": -70.0, "LRA": 0.0, "clipped": 0}
    frms = np.sqrt((fr.astype(np.float64) ** 2).mean(1)) + 1e-12
    fdb = 20 * np.log10(frms)
    act = fdb > np.percentile(fdb, 95) - 30
    sp = fr[act].ravel()
    rms_sp = np.sqrt((sp.astype(np.float64) ** 2).mean()) if sp.size else 1e-12
    pk = float(np.abs(x).max())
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
        "clipped": int((np.abs(x) >= 0.999).sum()),
        "speech_frac": round(float(act.mean()), 3),
    }
    k8 = len(fr) // 8 * 8
    if k8:
        w8 = fr[:k8].reshape(-1, 8 * n)
        a8 = act[:k8].reshape(-1, 8).all(1)
        if a8.any():
            cw = 20 * np.log10(np.abs(w8[a8]).max(1) / (np.sqrt((w8[a8].astype(np.float64) ** 2).mean(1)) + 1e-12) + 1e-12)
            res["crest_med"] = round(float(np.median(cw)), 2)
    if words:
        pm = pause_mask(len(frms), n, sr, words) & (frms > 1e-5)
        res["floor_pause"] = round(float(np.percentile(fdb[pm], 10)), 1) if pm.sum() >= 4 else None
    return res
