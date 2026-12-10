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

The recogniser also *adds* words now and then (whisper repeats a phrase at a segment edge: "and it But it turns out"
for "and it turns out"). In an aligned chunk, a run of words that fail their local score is tried without 1 to
``MAX_UNHEARD`` consecutive words of it (``_unheard``): the rest must then align surely, the audio between the words
around the gap must hold no argmax letters, and the candidate's own recogniser interval must have neither sub-argmax
letter emissions nor energy above the take's noise floor. Only then is it marked ``unheard: true``. A misheard or
low-SNR word is not hidden: its speech evidence vetoes the flag. Flagged candidates remain in canonical words and
sentences to protect the cut; captions may omit them.
A filler is never dropped and its tokens explain no letter (the model never learnt fillers: a path may park them on
real speech). On the NASA interview (1428 words) this marks the two added words at 1:45 of the edit ("and it turns
out") and nothing else; on its verbatim transcript (1635 words, no added words) it marks none. Kept on purpose: a one-letter "a" the audio
holds, and words a filler's path sat on.
"""

from __future__ import annotations

import importlib.util
import math
import re
import unicodedata
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .trims import ALIGN_LANGS

MODEL_ID = "wav2vec2-base-960h-onnx"
LANGS = ALIGN_LANGS
RATE = 16000
HOP = 320  # samples per output frame (20 ms)
CHUNK_S = 25.0
MARGIN_S = 2.5
MIN_MEAN_LOGP = -2.0  # a chunk's mean letter log-probability at its spikes
MIN_SURE = 0.75  # share of a chunk's spikes with probability >= 0.5
WORD_WINDOW = 2  # a word's local score: the non-filler words within this many on each side (and itself)
MIN_WORD_LOGP = -1.7  # a word's local window mean letter log-probability (demo: right >= -1.51, swapped <= -1.85)
MIN_OWN_LOGP = -6.0  # a non-filler word's own mean letter log-probability (demo: right >= -5.3, 97 % of swapped below)
FLOOR_BACK_S = 1.4  # after a failed chunk the next one searches from its last recogniser end, less this (the most
# whisper drifted on the demo take)
MAX_UNHEARD = 3  # at most this many consecutive words of a failing run may be found unheard at once
MAX_GAP_LETTERS = 0  # frames whose best guess is a letter allowed where unheard words were (one is a word: "a")
MAX_UNHEARD_LETTER_P = 0.05  # above this letter probability in a word's own ASR interval, keep it (low-SNR speech)
MAX_UNHEARD_ENERGY_RATIO = 1.05  # interval must stay within 5 % of the take's quiet-frame RMS floor
ENERGY_EPS = 1e-7  # float-audio tolerance above that floor
MIN_ROOM_S = 0.02  # an unaligned word needs at least this much room between the aligned words around it
MIN_ANCHOR_S = 0.001  # a contained unheard anchor still has a positive interval
VOCAB = ["<pad>", "<s>", "</s>", "<unk>", "|", *"ETAONIHSRDLUMWCFGYPBVK", "'", *"XJQZ"]
_IDX = {c: i for i, c in enumerate(VOCAB)}
BLANK = 0


def have_onnxruntime() -> bool:
    """The ``align`` extra (onnxruntime) is installed."""
    return importlib.util.find_spec("onnxruntime") is not None


def readiness(registry: list[dict] | None = None) -> tuple[str, str] | None:
    """Why word alignment (and so word-level trims: fillers, repeats, false starts) cannot run on this install, as
    ``(problem, fix)`` with one command line that fixes everything missing, or None when it can. Offline: never
    fetches. The language is separate (`language_note`): it is a fact of the take, not of the install."""
    from . import models  # noqa: PLC0415

    reg = models.load() if registry is None else registry
    pip = 'pip install "rushes[align]"'
    fetch = models.fix_for([MODEL_ID], reg)
    model_ok = not model_missing(reg)
    if not have_onnxruntime():
        return "onnxruntime is not installed (the align extra)", pip if model_ok else f"{pip} && {fetch}"
    if not model_ok:
        return "model not fetched", fetch
    return None


def model_missing(registry: list[dict] | None = None) -> bool:
    """The aligner model is not fetched (offline check)."""
    from . import models  # noqa: PLC0415
    from .contract import RushesError  # noqa: PLC0415

    try:
        return models.status(models._entry(MODEL_ID, registry)) != "fetched"
    except RushesError:  # a registry without the aligner (a test's toy registry): not fetched
        return True


def language_note(lang: str) -> tuple[str, str] | None:
    """``(problem, option)`` when there is no aligner for ``lang``, so word-level trims stay in on such a take (no
    install fixes that), else None."""
    if lang in LANGS:
        return None
    return (
        f"no word aligner for language {lang!r} (only {', '.join(LANGS)} so far)",
        'set cut.fillers = "keep" (and cut.repeats, cut.false_starts) to drop this note, or give exact word times '
        "in a transcript.json sidecar",
    )


Emitter = Callable[[np.ndarray], np.ndarray]  # 16 kHz mono float samples -> (frames, len(VOCAB)) log-probabilities


_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_SCALES = ((10**9, "billion"), (10**6, "million"), (10**3, "thousand"))
_ORD = {
    "one": "first",
    "two": "second",
    "three": "third",
    "five": "fifth",
    "eight": "eighth",
    "nine": "ninth",
    "twelve": "twelfth",
}


def _below_hundred(n: int) -> str:
    if n < 20:
        return _ONES[n]
    return _TENS[n // 10] + (" " + _ONES[n % 10] if n % 10 else "")


def _below_thousand(n: int) -> str:
    if n < 100:
        return _below_hundred(n)
    return _ONES[n // 100] + " hundred" + (" " + _below_hundred(n % 100) if n % 100 else "")


def _cardinal(n: int) -> str:
    if n < 1000:
        return _below_thousand(n)
    parts = []
    for size, name in _SCALES:
        if n >= size:
            parts.append(_below_thousand(n // size) + " " + name)
            n %= size
    if n:
        parts.append(_below_thousand(n))
    return " ".join(parts)


def _integer(digits: str, year: bool = True) -> str:
    n = int(digits)
    if year and len(digits) == 4 and 1100 <= n <= 2099 and n % 1000 >= 10 and n % 100 != 0:  # a year: "twenty twenty three"
        return _below_hundred(n // 100) + " " + (("oh " + _ONES[n % 100]) if n % 100 < 10 else _below_hundred(n % 100))
    return _cardinal(n)


def spell_number(word: str) -> str:
    """The words a spoken number is made of, for the aligner (the model reads letters, not digits): "2023" ->
    "twenty twenty three", "10%" -> "ten percent", "3.5" -> "three point five", "3rd" -> "third". A token without
    digits comes back unchanged."""
    if not any(c.isdigit() for c in word):
        return word
    m = re.fullmatch(r"\W*?(\d[\d,]*)(?:\.(\d+))?(%|st|nd|rd|th)?\W*", word.lower())
    if not m:
        return re.sub(r"\d+", lambda d: " " + _integer(d.group()) + " ", word).strip()
    whole = _integer(m.group(1).replace(",", ""), year="," not in m.group(1) and not m.group(2) and not m.group(3))
    if m.group(2):
        whole += " point " + " ".join(_ONES[int(c)] for c in m.group(2))
    suf = m.group(3)
    if suf == "%":
        whole += " percent"
    elif suf:
        head, _, last = whole.rpartition(" ")
        last = _ORD.get(last) or (last[:-1] + "ieth" if last.endswith("y") else last + "th")
        whole = (head + " " if head else "") + last
    return whole


def tokens_of(word: str) -> list[int]:
    """The CTC tokens of a word; digits are spelled out first (``spell_number``), so a number is aligned like a word."""
    word = spell_number(word)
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


def _force(logp: np.ndarray, words: list[dict], idx: list[int]) -> tuple[list[int], list[int], list[int]] | None:
    """The forced path of words ``idx`` (in order) over ``logp``: (frames, tokens, owner word per token), or None."""
    toks, owner = [], []
    for k in idx:
        for t in tokens_of(words[k]["w"]):
            toks.append(t)
            owner.append(k)
    frames = ctc_align(logp, toks) if len(logp) else None
    return None if frames is None else (frames, toks, owner)


def _path_ok(logp: np.ndarray, words: list[dict], path: tuple[list[int], list[int], list[int]]) -> dict[int, bool] | None:
    """``word_ok`` per word of a forced path, or None when the path fails ``chunk_ok``."""
    frames, toks, owner = path
    if not chunk_ok(logp, frames, toks, [not _is_filler(words[k]["w"]) for k in owner]):
        return None
    vals: dict[int, list[float]] = {}
    for k, fr, t in zip(owner, frames, toks):
        vals.setdefault(k, []).append(float(logp[fr, t]))
    return word_ok(vals, words)


def _loose(letter: np.ndarray, frames: list[int], lo: int = 0, hi: int | None = None) -> int:
    """Frames in ``[lo, hi)`` whose best guess is a letter that no token of the path sits on (``frames``: the
    path's frames that explain a letter; a filler's do not, the model never learnt fillers)."""
    on = np.zeros(len(letter), dtype=bool)
    on[np.asarray(frames, dtype=int)] = True
    return int((letter & ~on)[lo:hi].sum())


def _unheard(
    logp: np.ndarray,
    words: list[dict],
    idx: list[int],
    ok: dict[int, bool],
    frame0: int = 0,
    energy: np.ndarray | None = None,
    noise_floor: float = 0.0,
) -> list[int]:
    """Words of ``idx`` the audio does not hold: for each run of words that fail ``word_ok`` (in order), the fewest
    consecutive words of it (at most ``MAX_UNHEARD``; the better chunk score on a tie) without which every other word
    of the run aligns, and no frame whose best guess is a letter is left without a token (``_loose``, at most
    ``MAX_GAP_LETTERS``), and whose own recogniser interval has no letter emission even below argmax: a misheard or
    low-SNR word leaves independent speech evidence, even one letter; an added one leaves nothing. ``frame0`` is the
    first global CTC frame in ``logp``; optional ``energy`` is per-frame RMS for the same local window."""
    letter = logp.argmax(axis=1) > 4  # a letter (or ') is the frame's best guess: not blank, <s>, </s>, <unk> or |
    runs, cur = [], []
    for k in idx:
        if not ok.get(k, True) and tokens_of(words[k]["w"]):
            cur.append(k)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)

    def spoken(path: tuple[list[int], list[int], list[int]]) -> list[int]:  # frames of the path's non-filler letters
        return [f for f, o in zip(path[0], path[2]) if not _is_filler(words[o]["w"])]

    full = _force(logp, words, idx)
    base = _loose(letter, spoken(full)) if full else 0
    for run in runs:
        best = None
        for n in range(1, min(MAX_UNHEARD, len(run)) + 1):
            for a in reversed(range(len(run) - n + 1)):  # on a tie the later words go (the recogniser's repeat)
                gone = set(run[a : a + n])
                if any(_is_filler(words[k]["w"]) for k in gone):
                    continue  # the model never learnt fillers: no letters for one proves nothing (never dropped)
                emitted = False
                for k in gone:
                    lo = max(0, math.floor(float(words[k]["t0"]) / (HOP / RATE)) - frame0)
                    hi = min(len(logp), math.ceil(float(words[k]["t1"]) / (HOP / RATE)) - frame0)
                    if hi > lo and float(np.exp(logp[lo:hi, 5:]).sum(axis=1).max()) > MAX_UNHEARD_LETTER_P:
                        emitted = True
                        break
                    if energy is not None and hi > lo:
                        quiet = noise_floor * MAX_UNHEARD_ENERGY_RATIO + ENERGY_EPS
                        if float(energy[lo:hi].max()) > quiet:
                            emitted = True
                            break
                if emitted:
                    continue  # blank/noise may win argmax throughout low-SNR speech; letter mass or audio energy counts
                rest = [k for k in idx if k not in gone]
                path = _force(logp, words, rest)
                okd = _path_ok(logp, words, path) if path else None
                # every word that aligned still does, and each other word of the run now aligns surely (most of its
                # letters at p >= 0.5: a misheard word must not pass by borrowing its neighbours' letters)
                if okd is None or not all(okd.get(k, False) for k in rest if ok.get(k, True) or k in run):
                    continue
                frames, toks, owner = path
                sure: dict[int, list[bool]] = {}
                for f, t, o in zip(frames, toks, owner):
                    sure.setdefault(o, []).append(bool(logp[f, t] >= math.log(0.5)))
                if any(np.mean(sure[k]) < MIN_SURE for k in run if k not in gone and k in sure and not _is_filler(words[k]["w"])):
                    continue
                # no letter left unexplained: none more in the chunk than the full path leaves (a forced path can
                # stretch a neighbour, or a filler, over a dropped word's letters, so the frames between the
                # neighbours alone prove nothing), and none from the word before the gap to the word after it
                said = spoken(path)
                if _loose(letter, said) > base + MAX_GAP_LETTERS:
                    continue
                spoke = [o for o in owner if not _is_filler(words[o]["w"])]  # the spoken words around the gap
                prev = max((o for o in spoke if o < min(gone)), default=None)
                nxt = min((o for o in spoke if o > max(gone)), default=None)
                lo = min(f for f, o in zip(frames, owner) if o == prev) if prev is not None else 0
                hi = max(f for f, o in zip(frames, owner) if o == nxt) + 1 if nxt is not None else len(logp)
                if _loose(letter, said, lo, hi) > MAX_GAP_LETTERS:
                    continue
                score = float(np.mean([logp[f, t] for f, t in zip(frames, toks)]))
                if best is None or score > best[0]:
                    best = (score, sorted(gone))
            if best:
                return best[1]
    return []


def _normalize_unheard_anchors(out: list[dict], done: list[bool], fixed: list[bool]) -> None:
    """Put unheard anchors in output order before any other word is placed.

    Each anchor keeps at least the part of its original interval not protected by an earlier anchor. If it must move
    forward to clear an earlier anchor and the ordinary words between them, that marginal duration moves with it;
    thus the union of protected time never gets shorter. An anchor wholly covered by earlier anchors keeps a minimal
    positive interval at the end.
    """
    covered: list[tuple[float, float]] = []  # disjoint union of the original anchors seen so far
    prev_k = -1
    prev_t1 = 0.0
    for k, is_fixed in enumerate(fixed):
        if not is_fixed:
            continue
        original_t0 = float(out[k]["asr_t0"])
        original_t1 = max(original_t0, float(out[k]["asr_t1"]))
        overlap = sum(max(0.0, min(original_t1, b) - max(original_t0, a)) for a, b in covered)
        marginal = max(0.0, original_t1 - original_t0 - overlap)

        merged: list[tuple[float, float]] = []
        for a, b in sorted([*covered, (original_t0, original_t1)]):
            if merged and a <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        covered = merged

        between = k if prev_k < 0 else k - prev_k - 1
        t0 = max(original_t0, prev_t1 + between * MIN_ROOM_S)
        t1 = max(original_t1, t0 + max(marginal, MIN_ANCHOR_S))
        out[k]["t0"], out[k]["t1"] = t0, t1
        done[k] = out[k]["aligned"] = False
        prev_k, prev_t1 = k, t1


def _place_unaligned(out: list[dict], done: list[bool]) -> None:
    """Every run of words that did not align (failed chunk, low local score, no letters) sits between the aligned
    words around it, so the words keep the recogniser's order, never overlap an aligned word and never end before
    they start. Each keeps its recogniser times clamped into that room; with less than ``MIN_ROOM_S`` a word, the
    aligned words around the run give up their places (they join the run) until there is room; a run whose clamped
    times collapse is spread evenly over its room. Unheard words are normalized first as ordered fixed anchors, with
    room for every ordinary word between them and without shortening their protected union. Aligned words that
    conflict with those intervals give up their places."""
    n = len(out)
    letters = [bool(tokens_of(w["w"])) for w in out]
    had = list(done)
    fixed = [bool(w.get("unheard")) for w in out]
    _normalize_unheard_anchors(out, done, fixed)

    next_fixed_t0 = None
    next_fixed = [None] * n
    for k in range(n - 1, -1, -1):
        if fixed[k]:
            next_fixed_t0 = out[k]["t0"]
        else:
            next_fixed[k] = next_fixed_t0
    prev_fixed_t1 = None
    for k in range(n):
        if fixed[k]:
            prev_fixed_t1 = out[k]["t1"]
        elif done[k] and (
            (prev_fixed_t1 is not None and out[k]["t0"] < prev_fixed_t1)
            or (next_fixed[k] is not None and out[k]["t1"] > next_fixed[k])
        ):
            done[k] = out[k]["aligned"] = False
            out[k]["t0"], out[k]["t1"] = out[k]["asr_t0"], out[k]["asr_t1"]

    def settled(k: int) -> bool:
        return done[k] or fixed[k]

    k = 0
    while k < n:
        if settled(k):
            k += 1
            continue
        a = k
        b = k
        while b + 1 < n and not settled(b + 1):
            b += 1
        while True:
            lo = out[a - 1]["t1"] if a > 0 else 0.0
            hi = out[b + 1]["t0"] if b + 1 < n else max([lo] + [out[j]["asr_t1"] for j in range(a, b + 1)])
            need = MIN_ROOM_S * (b - a + 1)
            if b + 1 >= n:
                hi = max(hi, lo + need)
            if hi - lo >= need - 1e-9 or (a == 0 and b + 1 >= n):
                break
            grew = False
            if a > 0 and not fixed[a - 1]:  # no room: the aligned words around the run join it
                a -= 1
                done[a] = out[a]["aligned"] = False
                while a > 0 and not settled(a - 1):
                    a -= 1
                grew = True
            if b + 1 < n and not fixed[b + 1]:
                b += 1
                done[b] = out[b]["aligned"] = False
                while b + 1 < n and not settled(b + 1):
                    b += 1
                grew = True
            if not grew:
                break  # fixed recogniser intervals are never moved, even when they leave no room between them
        run = range(a, b + 1)
        t = lo
        placed = []
        for j in run:
            t0 = min(max(out[j]["asr_t0"], t), hi)
            t1 = min(max(out[j]["asr_t1"], t0), hi)
            placed.append((t0, t1))
            t = t1
        if any(t1 - t0 < MIN_ROOM_S / 2 for (t0, t1), j in zip(placed, run) if letters[j]):
            step = (hi - lo) / len(run)
            # Pin the run's outer boundaries: recomputing ``lo + step * len(run)`` can exceed ``hi`` by one ULP,
            # making the last ordinary word overlap the fixed anchor that supplied ``hi``.
            edges = [lo, *(lo + step * i for i in range(1, len(run))), hi]
            placed = list(zip(edges, edges[1:]))
        for (t0, t1), j in zip(placed, run):
            out[j]["t0"], out[j]["t1"] = t0, t1
            if not letters[j]:  # a number between two words that aligned counts as aligned
                out[j]["aligned"] = 0 < j < n - 1 and had[j - 1] and had[j + 1] and done[j - 1] and done[j + 1]
        k = b + 1


def _spread_fillers(out: list[dict], done: list[bool]) -> None:
    """An aligned filler's spikes say nothing about where its sound is (the model never learnt fillers; the path
    squeezes their letters against a neighbour). What alignment does show is that it lies between the aligned words
    around it (a run of fillers: each gets the run's gap). The gap goes to ``gap_t0``/``gap_t1``: ``t0``/``t1``
    stay the letters' times, so a filler the cut keeps does not cover the pause around it (pause tightening, captions
    and loudness see the pause); only ``rushes.trims`` reads the gap, to find the sound of a filler it removes."""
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
                for i in range(n):  # each: the whole gap (which part is whose sound, nothing says)
                    out[k + i]["gap_t0"], out[k + i]["gap_t1"] = round(lo, 3), round(hi, 3)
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
    energy = np.zeros(T, dtype=np.float64)
    n_energy = min(T, len(samples) // HOP)
    if n_energy:
        energy[:n_energy] = np.sqrt(
            np.mean(np.asarray(samples[: n_energy * HOP], dtype=np.float64).reshape(n_energy, HOP) ** 2, axis=1)
        )
    noise_floor = float(np.percentile(energy[:n_energy], 10)) if n_energy else 0.0
    out = [dict(w, asr_t0=w["t0"], asr_t1=w["t1"], aligned=False) for w in words]
    done = [False] * len(out)
    end_f: dict[int, int] = {}  # aligned word -> the frame after its last letter
    floor_f = 0
    for a, b in _chunks(words):
        # the previous chunk's last word is aligned again here, with this chunk's words after it: placed at a chunk's
        # end it has nothing to its right to hold it, and running late it would push this chunk's first words late
        s = a - 1 if a > 0 and done[a - 1] else a
        if s < a:
            floor_f = end_f.get(a - 2, math.floor(out[a - 1]["t0"] / fs))
        f0 = max(floor_f, math.floor((words[s]["t0"] - MARGIN_S) / fs))
        f1 = min(T, math.ceil((words[b - 1]["t1"] + MARGIN_S) / fs))
        idx = [k for k in range(s, b) if not out[k].get("unheard")]
        path = _force(logp[f0:f1], words, idx) if f1 > f0 else None
        ok = _path_ok(logp[f0:f1], words, path) if path else None
        if ok is None:
            # a failed chunk: the next one never searches before this one's recogniser end (less a little)
            floor_f = max(end_f.get(a - 1, floor_f), min(T, math.floor((words[b - 1]["t1"] - FLOOR_BACK_S) / fs)))
            continue
        while not all(ok.values()):  # words the recogniser added (the audio holds none of their letters): drop, again
            gone = _unheard(logp[f0:f1], words, idx, ok, f0, energy[f0:f1], noise_floor)
            if not gone:
                break
            for k in gone:
                out[k]["unheard"] = True
                done[k] = out[k]["aligned"] = False
                out[k]["t0"], out[k]["t1"] = out[k]["asr_t0"], out[k]["asr_t1"]
                end_f.pop(k, None)
            idx = [k for k in idx if k not in gone]
            path = _force(logp[f0:f1], words, idx)
            ok = _path_ok(logp[f0:f1], words, path)  # _unheard checked this path passes
        frames, toks, owner = path
        spans: dict[int, list[int]] = {}
        for k, fr in zip(owner, frames):
            spans.setdefault(k, []).append(f0 + fr)
        for k, fr in spans.items():
            if not ok[k]:
                # this word's neighbourhood does not hold its letters: recogniser times, placed below. The previous
                # chunk's last word too: its new neighbours may sit where its old placement ended
                done[k] = out[k]["aligned"] = False
                out[k]["t0"], out[k]["t1"] = out[k]["asr_t0"], out[k]["asr_t1"]
                end_f.pop(k, None)
                continue
            out[k]["t0"], out[k]["t1"] = round(fr[0] * fs, 3), round((fr[-1] + 1) * fs, 3)
            done[k] = out[k]["aligned"] = True
            end_f[k] = fr[-1] + 1
        if spans:
            floor_f = max(floor_f, max(fr[-1] for fr in spans.values()) + 1)
    _place_unaligned(out, done)
    _spread_fillers(out, done)
    return out, sum(done)
