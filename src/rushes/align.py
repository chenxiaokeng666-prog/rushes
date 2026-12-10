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
WORD_WINDOW = 2  # a word's local score: the non-filler words within this many on each side (and itself)
MIN_WORD_LOGP = -1.7  # a word's local window mean letter log-probability (demo: right >= -1.51, swapped <= -1.85)
MIN_OWN_LOGP = -6.0  # a non-filler word's own mean letter log-probability (demo: right >= -5.3, 97 % of swapped below)
FLOOR_BACK_S = 0.5  # after a failed chunk the next one searches from its last recogniser end, less this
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


def _is_filler(word: str) -> bool:
    from .trims import is_filler  # noqa: PLC0415 - the filler lexicon lives with the trims

    return is_filler(word, "en")


def chunk_ok(logp: np.ndarray, frames: list[int], tokens: list[int], keep: list[bool] | None = None) -> bool:
    """Whether a forced path is believable: see the module docstring (``MIN_MEAN_LOGP``, ``MIN_SURE``). ``keep``:
    which tokens count (fillers' letters do not: the model never learnt them); all when none would."""
    if not tokens:
        return False
    v = logp[np.asarray(frames), np.asarray(tokens)]
    if keep is not None and any(keep):
        v = v[np.asarray(keep, dtype=bool)]
    return float(v.mean()) >= MIN_MEAN_LOGP and float((v >= math.log(0.5)).mean()) >= MIN_SURE


def word_ok(vals: dict[int, list[float]], words: list[dict]) -> dict[int, bool]:
    """Whether each word of an aligned chunk keeps its aligned times: its local window (``word_scores``) at least
    ``MIN_WORD_LOGP``, and, for a non-filler word, its own letters at least ``MIN_OWN_LOGP`` (a lone wrong word among
    four right ones can lift its window over the bar; its own letters cannot)."""
    local = word_scores(vals, words)
    return {
        k: local[k] >= MIN_WORD_LOGP and (_is_filler(words[k]["w"]) or float(np.mean(v)) >= MIN_OWN_LOGP) for k, v in vals.items()
    }


def _spread_fillers(out: list[dict], done: list[bool]) -> None:
    """An aligned filler's spikes say nothing about where its sound is (the model never learnt fillers; the path
    squeezes their letters against a neighbour). What alignment does show is that it lies between the aligned words
    around it: a run of fillers shares that gap, evenly, in order."""
    k = 0
    while k < len(out):
        if not (done[k] and _is_filler(out[k]["w"])):
            k += 1
            continue
        j = k
        while j + 1 < len(out) and done[j + 1] and _is_filler(out[j + 1]["w"]):
            j += 1
        if k > 0 and j + 1 < len(out) and done[k - 1] and done[j + 1]:
            lo, hi = out[k - 1]["t1"], out[j + 1]["t0"]
            n = j - k + 1
            if hi > lo:
                for i in range(n):
                    out[k + i]["t0"] = round(lo + (hi - lo) * i / n, 3)
                    out[k + i]["t1"] = round(lo + (hi - lo) * (i + 1) / n, 3)
        k = j + 1


def word_scores(vals: dict[int, list[float]], words: list[dict]) -> dict[int, float]:
    """Each aligned word's local score: the mean letter log-probability over the non-filler words within
    ``WORD_WINDOW`` of it (itself included). A filler is scored by the window around its place, never by itself."""
    nf = [k for k in sorted(vals) if not _is_filler(words[k]["w"])]
    pos = {k: i for i, k in enumerate(nf)}
    out = {}
    for k in vals:
        i = pos.get(k)
        if i is None:  # a filler: the non-filler words around it
            i = next((j for j, q in enumerate(nf) if q > k), len(nf))
            win = nf[max(0, i - WORD_WINDOW) : i + WORD_WINDOW]
        else:
            win = nf[max(0, i - WORD_WINDOW) : i + WORD_WINDOW + 1]
        v = [x for q in win for x in vals[q]]
        out[k] = float(np.mean(v)) if v else 0.0
    return out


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
    """Words ``{w, t0, t1, ...}`` (recogniser times, in the recogniser's order) -> (aligned copies in the same order,
    number of words aligned). Every copy carries ``aligned`` (bool) and the recogniser's ``asr_t0``/``asr_t1``.
    Chunks that cannot be aligned or score too low (``chunk_ok``), and words whose local window scores too low
    (``word_scores``), keep the recogniser's times, clamped between the aligned words around them; words without
    letters (numbers) sit between their neighbours (aligned when both are). The order is never changed."""
    if rate != RATE:
        raise ValueError(f"alignment needs {RATE} Hz audio, got {rate}")
    if not words:
        return [], 0
    logp = emit(samples)
    fs = HOP / RATE
    T = logp.shape[0]
    out = [dict(w, asr_t0=w["t0"], asr_t1=w["t1"], aligned=False) for w in words]
    done = [False] * len(out)
    end_f: dict[int, int] = {}  # aligned word -> the frame after its last letter
    floor_f = 0
    for a, b in _chunks(words):
        # the previous chunk's last word is aligned again here, with this chunk's words after it: placed at a chunk's
        # end it has nothing to its right to hold it, and running late it would push this chunk's first words late
        s = a - 1 if a > 0 and done[a - 1] else a
        if s < a:
            floor_f = end_f.get(a - 2, max(0, end_f[a - 1] - 1 - len(tokens_of(words[a - 1]["w"]))))
        f0 = max(floor_f, math.floor((words[s]["t0"] - MARGIN_S) / fs))
        f1 = min(T, math.ceil((words[b - 1]["t1"] + MARGIN_S) / fs))
        toks, owner = [], []
        for k in range(s, b):
            for t in tokens_of(words[k]["w"]):
                toks.append(t)
                owner.append(k)
        frames = ctc_align(logp[f0:f1], toks) if f1 > f0 else None
        keep = [not _is_filler(words[k]["w"]) for k in owner]
        if frames is None or not chunk_ok(logp[f0:f1], frames, toks, keep):
            # a failed chunk: the next one never searches before this one's recogniser end (less a little)
            floor_f = max(end_f.get(a - 1, floor_f), min(T, math.floor((words[b - 1]["t1"] - FLOOR_BACK_S) / fs)))
            continue
        spans: dict[int, list[int]] = {}
        vals: dict[int, list[float]] = {}
        for k, fr, t in zip(owner, frames, toks):
            spans.setdefault(k, []).append(f0 + fr)
            vals.setdefault(k, []).append(float(logp[f0 + fr, t]))
        ok = word_ok(vals, words)
        for k, fr in spans.items():
            if not ok[k]:
                if k < a:
                    continue  # the overlap word keeps the previous chunk's placement
                if done[k]:
                    done[k] = out[k]["aligned"] = False
                continue  # this word's neighbourhood does not hold its letters: recogniser times, clamped below
            out[k]["t0"], out[k]["t1"] = round(fr[0] * fs, 3), round((fr[-1] + 1) * fs, 3)
            done[k] = out[k]["aligned"] = True
            end_f[k] = fr[-1] + 1
        if spans:
            floor_f = max(floor_f, max(fr[-1] for fr in spans.values()) + 1)
    _spread_fillers(out, done)
    # every word not aligned (failed chunk, low local score, no letters) sits between the aligned words around it,
    # so the words stay in the recogniser's order with monotonic times
    prev_t1 = [0.0] * len(out)
    last = 0.0
    for k in range(len(out)):
        prev_t1[k] = last
        if done[k]:
            last = out[k]["t1"]
    nxt_t0 = [math.inf] * len(out)
    first = math.inf
    for k in range(len(out) - 1, -1, -1):
        nxt_t0[k] = first
        if done[k]:
            first = out[k]["t0"]
    lo_run = 0.0
    for k, w in enumerate(out):
        if done[k]:
            lo_run = w["t1"]
            continue
        lo, hi = max(prev_t1[k], lo_run), nxt_t0[k]
        if not tokens_of(w["w"]) and any(done):  # no letters: between its neighbours
            w["aligned"] = 0 < k < len(out) - 1 and done[k - 1] and done[k + 1]
            hi2 = hi if hi < math.inf else lo + (w["t1"] - w["t0"])
            w["t0"], w["t1"] = round(lo, 3), round(max(lo, hi2), 3)
        else:
            t0 = min(max(w["t0"], lo), hi)
            t1 = min(max(w["t1"], t0), hi)
            w["t0"], w["t1"] = round(t0, 3), round(t1, 3)
        lo_run = max(lo_run, w["t0"])
    return out, sum(done)
