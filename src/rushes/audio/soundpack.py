"""The bundled sound starter pack: four music beds, a room ambience and five SFX, synthesised by this code.

No audio is stored in the repository. The recipes below are rendered once into the user cache
(``<cache>/sound/pack-<PACK_VERSION>/``) with a ``<id>.licence.json`` next to each file: CC0-1.0, made by the project,
procedural (so there is nothing third-party in them and nothing for a content-matching system to claim), with the
file's sha256. Bumping ``PACK_VERSION`` renders a new folder; an old one is left alone.

Beds are seamless loops of whole bars (a render's tail is folded onto its head), so ``beat0 = 0`` and ``bpm`` give the
beat grid exactly. Every recipe is deterministic (fixed seeds).
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from ..util import user_cache_dir

PACK_VERSION = "1"
_TABLE = 4096
SR = 48000
LICENCE = "CC0-1.0"
AUTHOR = "Rushes contributors (project-made, procedural)"
SOURCE = "procedural: rushes.audio.soundpack v{v}, recipe {id}"

_NOTE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_CHORDS = {  # semitone offsets from the root
    "": (0, 4, 7, 11),  # major seventh: soft
    "m": (0, 3, 7, 10),  # minor seventh
    "sus2": (0, 2, 7, 14),
    "add9": (0, 4, 7, 14),
}

# id -> (kind, title, mood, bpm or None, chords) ; chords: (root, quality) per two bars
BEDS = {
    "calm-pad": ("music", "Calm pad", "calm", 72, [("C", ""), ("A", "m"), ("F", ""), ("G", "sus2")]),
    "warm-keys": ("music", "Warm keys", "warm", 84, [("F", "add9"), ("C", ""), ("D", "m"), ("A#", "")]),
    "upbeat-pulse": ("music", "Upbeat pulse", "upbeat", 112, [("A", "m"), ("F", ""), ("C", "add9"), ("G", "")]),
    "focus-drone": ("music", "Focus drone", "focus", 60, [("D", "sus2"), ("A", "sus2"), ("B", "m"), ("G", "")]),
}
AMBIENCE = {"room-air": ("ambience", "Room air", None, None, None)}
SFX = {
    "whoosh-soft": ("sfx", "Soft whoosh", None, None, None),
    "swish-soft": ("sfx", "Soft swish", None, None, None),
    "click-soft": ("sfx", "Soft click", None, None, None),
    "pop-soft": ("sfx", "Soft pop", None, None, None),
    "whoosh-low": ("sfx", "Low whoosh", None, None, None),
}
RECIPES = {**BEDS, **AMBIENCE, **SFX}


def _hz(root: str, semis: int, octave: int) -> float:
    n = _NOTE[root[0]] + (1 if root.endswith("#") else 0) + semis + 12 * (octave - 4)
    return 440.0 * 2 ** ((n - 9) / 12)


def _env(n: int, attack: int, release: int) -> np.ndarray:
    e = np.ones(n)
    a, r = min(attack, n), min(release, n)
    e[:a] = np.sin(np.linspace(0, np.pi / 2, a)) ** 2
    e[n - r :] *= np.cos(np.linspace(0, np.pi / 2, r)) ** 2
    return e


@functools.lru_cache(maxsize=8)
def _table(bright: float) -> np.ndarray:
    """One cycle of the pad's soft saw (six harmonics at 1/k^(1.6/bright)), 4096 points."""
    ph = np.arange(_TABLE) / _TABLE * 2 * np.pi
    return sum(np.sin(k * ph) / k ** (1.6 / bright) for k in range(1, 7))


def _pad_note(f: float, n: int, rng: np.random.Generator, bright: float) -> np.ndarray:
    """Three detuned voices of a soft saw per channel (wavetable), ``(n, 2)``."""
    tab = _table(bright)
    t = np.arange(n) / SR
    out = np.zeros((n, 2))
    for ch in range(2):
        for det in (-0.06, 0.0, 0.07):
            ff = f * 2 ** ((det + (0.015 if ch else -0.015)) / 12)
            idx = ((ff * t + rng.uniform(0, 1)) * _TABLE).astype(np.int64) % _TABLE
            out[:, ch] += tab[idx]
    return out / 3


def _pluck(f: float, n: int, decay: float) -> np.ndarray:
    t = np.arange(n) / SR
    y = (np.sin(2 * np.pi * f * t) + 0.35 * np.sin(4 * np.pi * f * t) + 0.12 * np.sin(6 * np.pi * f * t)) * np.exp(-t / decay)
    a = min(n, round(0.004 * SR))
    y[:a] *= np.linspace(0, 1, a)
    return y


def _lowpass(x: np.ndarray, hz: float) -> np.ndarray:
    return signal.sosfiltfilt(signal.butter(2, hz, "lowpass", fs=SR, output="sos"), x, axis=0)


def _loop(y: np.ndarray, n: int) -> np.ndarray:
    """Fold everything past ``n`` samples back onto the head: a seamless loop of exactly ``n`` samples."""
    out = y[:n].copy()
    tail = y[n:]
    k = 0
    while k < len(tail):
        m = min(n, len(tail) - k)
        out[:m] += tail[k : k + m]
        k += m
    return out


def _norm(y: np.ndarray, peak_db: float) -> np.ndarray:
    pk = float(np.abs(y).max()) or 1.0
    return (y * (10 ** (peak_db / 20) / pk)).astype(np.float32)


def _bed(rid: str) -> np.ndarray:
    _kind, _title, mood, bpm, chords = BEDS[rid]
    rng = np.random.default_rng(sum(map(ord, rid)))
    beat = round(60 / bpm * SR)
    bar = 4 * beat
    n = 8 * bar  # four chords, two bars each
    y = np.zeros((n + 2 * bar, 2))
    bright = {"calm": 1.0, "warm": 1.2, "upbeat": 1.4, "focus": 0.8}[mood]
    for i, (root, q) in enumerate(chords):
        s0 = i * 2 * bar
        ln = 2 * bar + bar // 2  # overlap into the next chord, released
        env = _env(ln, round(0.9 * SR if mood != "upbeat" else 0.25 * SR), bar // 2 + bar // 4)[:, None]
        for j, semi in enumerate(_CHORDS[q]):
            octave = 3 if j == 0 else 4
            y[s0 : s0 + ln] += _pad_note(_hz(root, semi, octave), ln, rng, bright) * env * (0.9 if j == 0 else 0.6)
        if mood in ("warm", "upbeat"):
            notes = [_hz(root, s, 5) for s in _CHORDS[q][:3]] + [_hz(root, 12, 5)]
            step = beat // 2 if mood == "upbeat" else beat
            hits = (2 * bar) // step
            for h in range(hits):
                if mood == "warm" and h % 2:  # beats 1 and 3
                    continue
                f = notes[h % len(notes)] if mood == "upbeat" else notes[(h // 2) % len(notes)]
                p = _pluck(f, round(0.9 * SR), 0.28 if mood == "upbeat" else 0.5)
                at = s0 + h * step
                pan = 0.5 + 0.25 * np.sin(h)
                y[at : at + len(p), 0] += 0.5 * p * (1 - pan)
                y[at : at + len(p), 1] += 0.5 * p * pan
        if mood == "upbeat":  # soft kick on the beats, a quiet shaker on the off-beats
            for b in range(8):
                at = s0 + b * beat
                t = np.arange(round(0.25 * SR)) / SR
                k = np.sin(2 * np.pi * (52 + 50 * np.exp(-t / 0.03)) * t) * np.exp(-t / 0.09) * 0.9
                y[at : at + len(k)] += k[:, None]
                ns = rng.standard_normal((round(0.06 * SR), 2)) * np.exp(-np.arange(round(0.06 * SR)) / (0.012 * SR))[:, None]
                ns = signal.sosfilt(signal.butter(2, 6000, "highpass", fs=SR, output="sos"), ns, axis=0) * 0.12
                o = at + beat // 2
                y[o : o + len(ns)] += ns
    y = _lowpass(y, {"calm": 2600, "warm": 4200, "upbeat": 7000, "focus": 1600}[mood])
    return _norm(_loop(y, n), -3.0)


def _noise_fft(n: int, seed: int, slope: float, lo: float, hi: float) -> np.ndarray:
    """Periodic coloured noise (a seamless loop by construction): power ~ f^-slope between lo and hi Hz."""
    rng = np.random.default_rng(seed)
    f = np.fft.rfftfreq(n, 1 / SR)
    mag = np.where(f > 0, np.maximum(f, 1.0) ** (-slope / 2), 0.0)
    mag *= 1 / (1 + (lo / np.maximum(f, 1e-3)) ** 4) / (1 + (f / hi) ** 4)
    spec = mag * np.exp(1j * rng.uniform(0, 2 * np.pi, len(f)))
    return np.fft.irfft(spec, n)


def _room_air() -> np.ndarray:
    n = 20 * SR
    y = np.stack([_noise_fft(n, 11, 1.0, 60, 7000), _noise_fft(n, 12, 1.0, 60, 7000)], 1)
    t = np.arange(n) / SR
    y *= (1 + 0.05 * np.sin(2 * np.pi * t / 10))[:, None]  # a slow breath of the air, whole periods: still a loop
    return _norm(y, -6.0)


def _sweep_noise(dur: float, f0: float, f1: float, width: float, seed: int, shape: float) -> np.ndarray:
    """Noise through a band whose centre glides f0 -> f1 (log), with a rise-fall envelope peaking at ``shape``."""
    n = round(dur * SR)
    rng = np.random.default_rng(seed)
    nper = 1024
    _, _, z = signal.stft(rng.standard_normal(n + nper), SR, nperseg=nper)
    freqs = np.fft.rfftfreq(nper, 1 / SR)
    m = z.shape[1]
    pos = np.linspace(0, 1, m)
    centre = f0 * (f1 / f0) ** pos
    mask = np.exp(-0.5 * (np.log2(np.maximum(freqs[:, None], 1) / centre[None, :]) / width) ** 2)
    _, y = signal.istft(z * mask, SR, nperseg=nper)
    y = y[:n]
    t = np.linspace(0, 1, n)
    env = np.where(t < shape, np.sin(np.pi / 2 * t / shape) ** 2, np.cos(np.pi / 2 * (t - shape) / (1 - shape)) ** 2)
    return y * env


def _sfx(rid: str) -> np.ndarray:
    if rid == "whoosh-soft":
        m = _sweep_noise(0.45, 350, 2400, 0.55, 21, 0.6)
    elif rid == "swish-soft":
        m = _sweep_noise(0.3, 900, 5000, 0.45, 22, 0.7)
    elif rid == "whoosh-low":
        m = _sweep_noise(0.6, 180, 900, 0.6, 23, 0.55)
    elif rid == "click-soft":
        t = np.arange(round(0.03 * SR)) / SR
        m = np.sin(2 * np.pi * 2100 * t) * np.exp(-t / 0.004) + 0.4 * np.sin(2 * np.pi * 900 * t) * np.exp(-t / 0.008)
        m = _lowpass(m, 6000)
    elif rid == "pop-soft":
        t = np.arange(round(0.09 * SR)) / SR
        m = np.sin(2 * np.pi * (620 + 300 * (1 - np.exp(-t / 0.02))) * t) * np.exp(-t / 0.025)
        a = round(0.002 * SR)
        m[:a] *= np.linspace(0, 1, a)
    else:  # pragma: no cover - RECIPES and this switch are kept in step by test_pack_assets_are_licensed
        raise KeyError(rid)
    return _norm(m, -3.0)


@functools.lru_cache(maxsize=None)
def render(rid: str) -> np.ndarray:
    """One recipe's audio, float32: beds and ambience ``(n, 2)``, SFX ``(n,)`` (memoised: never modify the result)."""
    if rid in BEDS:
        return _bed(rid)
    if rid in AMBIENCE:
        return _room_air()
    return _sfx(rid)


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def licence_doc(rid: str, sha256: str) -> dict:
    kind, title, mood, bpm, _ = RECIPES[rid]
    doc = {
        "id": rid,
        "title": title,
        "kind": kind,
        "licence": LICENCE,
        "author": AUTHOR,
        "source": SOURCE.format(v=PACK_VERSION, id=rid),
        "sha256": sha256,
    }
    if mood:
        doc["mood"] = mood
    if bpm:
        doc |= {"bpm": float(bpm), "beat0": 0.0}
    return doc


def pack_dir(root: Path | None = None) -> Path:
    return Path(root or user_cache_dir() / "sound") / f"pack-{PACK_VERSION}"


def materialise(root: Path | None = None) -> Path:
    """Render the pack into ``pack_dir(root)`` once (atomically: a finished folder is never half-written) and return
    the folder. Each asset is ``<id>.flac`` (24-bit) with ``<id>.licence.json``."""
    dest = pack_dir(root)
    if all((dest / f"{rid}.licence.json").exists() for rid in RECIPES):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():  # an incomplete folder (an interrupted render): render it again
        shutil.rmtree(dest, ignore_errors=True)
    tmp = dest.parent / f".{dest.name}.{os.getpid()}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    for rid in RECIPES:
        f = tmp / f"{rid}.flac"
        sf.write(str(f), render(rid), SR, subtype="PCM_24")
        (tmp / f"{rid}.licence.json").write_text(json.dumps(licence_doc(rid, _sha(f)), indent=2) + "\n")
    try:
        os.replace(tmp, dest)
    except OSError:  # another process finished first: keep theirs
        shutil.rmtree(tmp, ignore_errors=True)
        if not all((dest / f"{rid}.licence.json").exists() for rid in RECIPES):
            raise
    return dest
