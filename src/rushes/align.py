"""CTC forced alignment: put the recogniser's words on the audio, frame-exact (20 ms).

Whisper's word times can drift by a second on unscripted speech, and they stretch neighbouring words over the fillers
it drops. A character CTC model (wav2vec2-base-960h, Apache-2.0, the model WhisperX uses for English) run on
onnxruntime gives per-frame letter probabilities; a Viterbi pass over them (numpy) forces the known words onto the
audio. A word's ``t0`` is its first letter's spike, ``t1`` one frame after its last letter's spike: letter *onsets*, so
a word's tail and a filler's vowel lie a little outside them (``rushes.trims`` cuts in the quiet between words, not
at these times). The recogniser's own times stay in ``asr_t0``/``asr_t1``.

Long takes are aligned in chunks of up to ``CHUNK_S`` seconds of words, each searched in a window ``MARGIN_S`` wider
than the recogniser's times on both sides and never before the previous chunk's last aligned frame.

The Viterbi always finds *a* path, even for words the audio does not hold. Each chunk is scored (``chunk_ok``): the
mean log-probability of its letters at their spikes, and the share of spikes the model gives at least 0.5. Below
either threshold the chunk keeps the recogniser's times and its words say ``aligned: false``; every word of an aligned
chunk says ``aligned: true``. Measured on the README demo take: right words score -0.24 to -0.78 (91-94 % of spikes
>= 0.5); shuffled, foreign or time-reversed words -5.5 to -8.6 (26-46 %); words shifted 8 s off their audio -3.8 to
-4.1 (60-67 %). Fillers alone score low (the model was trained on read speech without them), so a single word's score
is not used, only its chunk's.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Callable
from pathlib import Path

import numpy as np

MODEL_ID = "wav2vec2-base-960h-onnx"
LANGS = ("en",)
RATE = 16000
HOP = 320  # samples per output frame (20 ms)
CHUNK_S = 25.0
MARGIN_S = 2.5
MIN_MEAN_LOGP = -2.0  # a chunk's mean letter log-probability at its spikes
MIN_SURE = 0.75  # share of a chunk's spikes with probability >= 0.5
VOCAB = ["<pad>", "<s>", "</s>", "<unk>", "|", *"ETAONIHSRDLUMWCFGYPBVK", "'", *"XJQZ"]
_IDX = {c: i for i, c in enumerate(VOCAB)}
BLANK = 0

Emitter = Callable[[np.ndarray], np.ndarray]  # 16 kHz mono float samples -> (frames, len(VOCAB)) log-probabilities


def tokens_of(word: str) -> list[int]:
    s = "".join(c for c in unicodedata.normalize("NFKD", word.upper()) if not unicodedata.combining(c))
    return [_IDX[c] for c in s if c in _IDX and c != "|" and len(c) == 1 and (c.isalpha() or c == "'")]


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m = x.max(axis=1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=1, keepdims=True))


def ctc_align(logp: np.ndarray, tokens: list[int], blank: int = BLANK) -> list[int] | None:
    """The most likely frame (spike) of each token when every other frame is a blank (the trellis WhisperX and the
    torchaudio tutorial use), or None when the frames cannot hold the tokens."""
    T, n = logp.shape[0], len(tokens)
    if n == 0:
        return []
    if T < n:
        return None
    tk = np.asarray(tokens)
    tr = np.full((T + 1, n + 1), -np.inf)
    tr[0, 0] = 0.0
    adv = np.zeros((T + 1, n + 1), dtype=bool)
    for t in range(T):
        stay = tr[t] + logp[t, blank]
        move = np.full(n + 1, -np.inf)
        move[1:] = tr[t, :-1] + logp[t, tk]
        better = move > stay
        tr[t + 1] = np.where(better, move, stay)
        adv[t + 1] = better
    if not np.isfinite(tr[T, n]):
        return None
    frames = [0] * n
    j = n
    for t in range(T, 0, -1):
        if j > 0 and adv[t, j]:
            frames[j - 1] = t - 1
            j -= 1
        if j == 0:
            break
    return frames if j == 0 else None


def chunk_ok(logp: np.ndarray, frames: list[int], tokens: list[int]) -> bool:
    """Whether a forced path is believable: see the module docstring (``MIN_MEAN_LOGP``, ``MIN_SURE``)."""
    if not tokens:
        return False
    v = logp[np.asarray(frames), np.asarray(tokens)]
    return float(v.mean()) >= MIN_MEAN_LOGP and float((v >= math.log(0.5)).mean()) >= MIN_SURE


def onnx_emitter(model: Path, *, window_s: float = 20.0, context_s: float = 1.0, threads: int = 0) -> Emitter:
    """An emitter on onnxruntime (CPU): 20 s windows with 1 s of context each side, normalised over the whole take."""
    import onnxruntime as ort  # noqa: PLC0415

    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    step, ctx = int(window_s * RATE) // HOP * HOP, int(context_s * RATE) // HOP * HOP

    def emit(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        total = max(1, len(x) // HOP)
        out = np.zeros((total, len(VOCAB)))
        out[:, BLANK] = 0.0
        out[:, 1:] = -30.0
        mu, sd = float(x.mean()), float(x.std()) + 1e-7  # one normalisation for the whole take: windows agree
        for s in range(0, len(x), step):
            a, b = max(0, s - ctx), min(len(x), s + step + ctx)
            seg = x[a:b]
            if len(seg) < 400:
                continue
            seg = (seg - mu) / sd
            lp = log_softmax(sess.run(None, {name: seg[None]})[0][0])
            f0, dst = (s - a) // HOP, s // HOP
            n = min(step // HOP, total - dst, len(lp) - f0)
            if n > 0:
                out[dst : dst + n] = lp[f0 : f0 + n]
        return out

    return emit


def _chunks(words: list[dict]) -> list[tuple[int, int]]:
    """Word index ranges [a, b) of at most CHUNK_S seconds, split at the longest pause in the last third."""
    out, a = [], 0
    while a < len(words):
        b = a + 1
        while b < len(words) and words[b]["t1"] - words[a]["t0"] <= CHUNK_S:
            b += 1
        if b < len(words):
            lo = a + max(1, (b - a) * 2 // 3)
            gaps = [(words[k]["t0"] - words[k - 1]["t1"], k) for k in range(lo, b)]
            if gaps:
                b = max(gaps)[1]
        out.append((a, b))
        a = b
    return out


def align_words(samples: np.ndarray, words: list[dict], emit: Emitter, rate: int = RATE) -> tuple[list[dict], int]:
    """Words ``{w, t0, t1, ...}`` (recogniser times) -> (aligned copies, number of words aligned). Every copy carries
    ``aligned`` (bool) and the recogniser's ``asr_t0``/``asr_t1``. Chunks that cannot be aligned or score too low
    (``chunk_ok``) keep the recogniser's times; words without letters (numbers) sit between their aligned neighbours
    (aligned when both are)."""
    if rate != RATE:
        raise ValueError(f"alignment needs {RATE} Hz audio, got {rate}")
    if not words:
        return [], 0
    logp = emit(samples)
    fs = HOP / RATE
    T = logp.shape[0]
    out = [dict(w, asr_t0=w["t0"], asr_t1=w["t1"], aligned=False) for w in words]
    done = [False] * len(out)
    floor_f = 0
    for a, b in _chunks(words):
        f0 = max(floor_f, math.floor((words[a]["t0"] - MARGIN_S) / fs))
        f1 = min(T, math.ceil((words[b - 1]["t1"] + MARGIN_S) / fs))
        toks, owner = [], []
        for k in range(a, b):
            for t in tokens_of(words[k]["w"]):
                toks.append(t)
                owner.append(k)
        if f1 <= f0:
            continue
        frames = ctc_align(logp[f0:f1], toks)
        if frames is None or not chunk_ok(logp[f0:f1], frames, toks):
            continue
        spans: dict[int, list[int]] = {}
        for k, fr in zip(owner, frames):
            spans.setdefault(k, []).append(f0 + fr)
        for k, fr in spans.items():
            out[k]["t0"], out[k]["t1"] = round(fr[0] * fs, 3), round((fr[-1] + 1) * fs, 3)
            done[k] = out[k]["aligned"] = True
        if spans:
            floor_f = max(fr[-1] for fr in spans.values()) + 1
    # words without letters (or in an unaligned chunk next to aligned ones): between their neighbours
    for k, w in enumerate(out):
        if done[k] or tokens_of(w["w"]) or not any(done):
            continue
        prev = next((out[j]["t1"] for j in range(k - 1, -1, -1) if done[j]), None)
        nxt = next((out[j]["t0"] for j in range(k + 1, len(out)) if done[j]), None)
        w["aligned"] = k > 0 and k + 1 < len(out) and done[k - 1] and done[k + 1]
        lo = prev if prev is not None else max(0.0, (nxt or w["t0"]) - (w["t1"] - w["t0"]))
        hi = nxt if nxt is not None else lo + (w["t1"] - w["t0"])
        w["t0"], w["t1"] = round(lo, 3), round(max(lo, hi), 3)
    return out, sum(done)
