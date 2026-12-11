"""edges: how an edit begins and ends, and where its pauses stay (PACE, findings 52 and 53).

Everything here reads the voice's level envelope (``rushes.trims.envelope_file``, 10 ms frames) and the word times,
never a model:

* ``onset_back`` / ``voice_end``: where the voice really starts and stops. Whisper's word times can be a second late
  (and a number such as "2023" was never aligned), so the first word's own time is not trusted: the start walks back
  along the envelope to the first frame of the voiced run. The end walks forward to the last voiced frame.
* ``edge_fragments``: a sentence that is cut off by the edge of the source (the recording stops, or begins, with the
  voice still going) is a fragment. The cut drops it and says so (an EDL warning); ``edits.json`` ``keep`` overrides.
* ``fit_edges``: the lead-in beat (``cut.lead_in``) and the tail beat (``cut.tail``) around the first and last word, never
  before the scene start the analyze stage found (a black card ends there), never into speech the cut removes.
* ``KeyPoints``: which sentences end on a key point, so the cut keeps a longer pause after them (``cut.key_pause``).
  Per-sentence salience from the plan stage is read when there is one; the rules fallback (a question, a colon, a pause
  before a stressed word) stands behind the same interface.
* ``edges_gate``: the qa gate ``edges_clean`` on the finished edit.

Floors and thresholds are relative: the voice's own quiet level (10th percentile of the envelope, never below -70 dBFS)
plus a margin, so a quiet room and a noisy one are judged alike.
"""

from __future__ import annotations

import re
from typing import Callable, Protocol

import numpy as np

HOP = 0.01  # envelope frame (s)
DIGITAL_SILENCE = -90.0  # frames under this are digital silence (a black card), not a quiet room
FLOOR_MIN = -70.0  # the quiet level is never taken lower than this (digital silence reads -180)
VOICED_DB = 6.0  # voiced = floor + this
FRAGMENT_DB = 10.0  # a fragment's voice is still this far over the floor at the source edge
EDGE_TOL = 0.15  # a word this close to the source's first/last instant touches it
MAX_BACK = 1.0  # the longest walk back to an onset; a longer voiced run is noise, not a word
DIP_FRAMES = 3  # a dip this short (30 ms) inside a word does not end the voiced run
SENTENCE_END = re.compile(r"[.?!][\"')]*$")
MIN_START_LEAD = 0.1  # gate: the first piece starts at least this long before the onset
MIN_SOURCE_END = 0.15  # gate: the last kept word ends at least this long before the source end
BUS_HEAD_S = 0.15
BUS_TAIL_S = 0.1


def _eye_open(sample: dict) -> bool | None:
    """The eye state recorded by an optional richer face engine.

    ``analyze`` deliberately accepts a few common engine spellings so edge selection does not depend on one landmark
    implementation.  A track without an eye signal is not guessed from the face box.
    """
    if "blink" in sample and sample["blink"] is not None:
        return not bool(sample["blink"])
    for key in ("eyes_open", "eye_open", "eye_openness"):
        if sample.get(key) is not None:
            value = sample[key]
            return bool(value) if isinstance(value, bool) else float(value) >= 0.45
    if sample.get("ear") is not None:
        return float(sample["ear"]) >= 0.18
    return None


def _settled(sample: dict) -> bool:
    """Whether a face sample is a deliberate-looking still frame rather than a moving transition."""
    if sample.get("settled") is not None:
        return bool(sample["settled"])
    if sample.get("motion") is not None:
        return float(sample["motion"]) <= 0.04
    return True


def clean_inpoint(
    start: float, onset: float, min_lead_s: float, face_samples: list[dict] | None
) -> tuple[float, str | None, bool]:
    """Choose an eyes-open, settled first frame without crossing the minimum speech lead.

    Returns ``(inpoint, reason, needs_fade)``.  No face in the window leaves the source edge alone; face samples with
    no usable clean frame request a short fade from black so a blink or motion frame is not presented as a hard cut.
    """
    limit = onset - min_lead_s
    rows = [
        s for s in (face_samples or []) if s.get("box") is not None and start - 1e-6 <= float(s.get("t", -1e9)) <= limit + 1e-6
    ]
    if not rows:
        return start, None, False
    signalled = [s for s in rows if _eye_open(s) is not None]
    clean = [s for s in signalled if _eye_open(s) and _settled(s)]
    if clean:
        chosen = min(clean, key=lambda s: float(s["t"]))
        at = max(start, min(limit, float(chosen["t"])))
        return at, "eyes-open settled face sample", False
    return start, "no eyes-open settled face sample", True


def floor_db(env: np.ndarray) -> float:
    """The voice's own quiet level: the 10th percentile of the envelope, or 25 dB under its median for a take that is
    voiced nearly throughout (the 10th percentile within 10 dB of a median over -45 dBFS), never below ``FLOOR_MIN``."""
    if len(env) == 0:
        return FLOOR_MIN
    x = np.asarray(env, dtype=float)
    live = x[x > DIGITAL_SILENCE]  # a black card's digital silence says nothing about the room's noise floor
    x = np.maximum(live if len(live) >= len(x) // 10 else x, FLOOR_MIN)
    p10, med = float(np.percentile(x, 10)), float(np.median(x))
    return max(FLOOR_MIN, p10 if med - p10 >= 10.0 or med <= -45.0 else med - 25.0)


def _i(t: float, n: int, hop: float = HOP) -> int:
    return max(0, min(n - 1, int(round(t / hop))))


def onset_back(
    env: np.ndarray,
    t: float,
    floor: float,
    lo: float = 0.0,
    margin: float = VOICED_DB,
    max_back: float = MAX_BACK,
    hop: float = HOP,
) -> float:
    """The start of the voiced run that ``t`` lies in (or just before): walk back while the level stays over
    ``floor + margin`` (dips of 30 ms do not end it), never before ``lo``. ``t`` itself when no voice is near it, or when
    the run reaches back more than ``max_back`` (room noise, not a word)."""
    n = len(env)
    if n == 0:
        return t
    thr = floor + margin
    i = _i(t, n, hop)
    if not np.any(env[max(0, i - 1) : i + 3] > thr):
        return t
    lo_i = max(0, int(round(lo / hop)))
    j, k, gap = i, i, 0
    while k > lo_i:
        k -= 1
        if (i - k) * hop > max_back:
            return t
        if env[k] > thr:
            j, gap = k, 0
        else:
            gap += 1
            if gap > DIP_FRAMES:
                break
    return max(lo, round(j * hop, 4)) if j < i else t


def voice_end(
    env: np.ndarray,
    t: float,
    floor: float,
    hi: float | None = None,
    margin: float = VOICED_DB,
    max_fwd: float = 0.5,
    hop: float = HOP,
) -> float:
    """Where the voice that is sounding at word end ``t`` stops: the first frame from just before ``t`` that starts 30 ms
    under ``floor + margin``, at most ``max_fwd`` later (the cap when the voice runs on) and never past ``hi``."""
    n = len(env)
    top = hi if hi is not None else n * hop
    if n == 0:
        return min(t, top)
    thr = floor + margin
    k = _i(t - 0.03, n, hop)
    end_k = min(n, int(round((t + max_fwd) / hop)))
    while k < end_k:
        if np.all(env[k : k + DIP_FRAMES] <= thr):
            return min(round(k * hop, 4), top)
        k += 1
    return min(round(end_k * hop, 4), top)


def onset_after(
    env: np.ndarray, t: float, floor: float, within: float = 3.0, margin: float = VOICED_DB, hop: float = HOP
) -> float | None:
    """The first voiced frame at or after ``t`` (None when there is none within ``within`` s)."""
    n = len(env)
    thr = floor + margin
    for k in range(_i(t, n, hop), min(n, int(round((t + within) / hop)))):
        if env[k] > thr:
            return round(k * hop, 4)
    return None


# ------------------------------------------------------------------------------------------------ fragments


def edge_fragments(
    words: list[dict],
    sents: list[dict],
    env: np.ndarray,
    duration: float,
    floor: float,
    hop: float = HOP,
    tol: float = EDGE_TOL,
    margin: float = FRAGMENT_DB,
) -> dict[str, int | None]:
    """The sentences the source's own edges may cut off: ``end`` = the last sentence when its last word ends within ``tol``
    of the source end with the voice still ``margin`` dB over the floor (dropped: the recording stopped mid-sentence);
    ``start`` = the first sentence when the voice already sounds at the very first frame, whatever time the recogniser
    gave its first word. That one is indeterminate (a whole "Hello there." that begins at 0.00 looks the same as a word
    cut in half), so it is never dropped: the cut flags it and ``edges_clean`` fails until ``keep`` says it is whole.
    Never the only sentence."""
    out: dict[str, int | None] = {"start": None, "end": None}
    if not sents or not len(env):
        return out
    thr = floor + margin
    if len(sents) >= 2:  # never the only sentence
        last = words[sents[-1]["w1"]]
        a, b = _i(last["t1"] - 0.1, len(env), hop), _i(min(last["t1"], duration), len(env), hop) + 1
        if duration - last["t1"] <= tol and float(np.mean(env[a:b])) > thr:
            out["end"] = sents[-1]["id"]
    if bool(np.all(env[:3] > thr)):  # a short voiced onset counts: the first 30 ms, not an average over 100 ms
        # voice from the first frame with no silence or ramp before it: a capital letter from the recogniser proves nothing
        # (a recording can begin mid-word), so the start is open until ``keep`` says the first sentence is whole
        out["start"] = sents[0]["id"]
    return out


def _complete(word: str) -> bool:
    """A sentence ends complete on . ? ! (not an ellipsis: the recogniser writes "..." where the voice just stops)."""
    w = word.rstrip().rstrip("\"')]”’")
    return w.endswith((".", "?", "!")) and not w.endswith(("...", "…"))


DANGLING = frozenset(
    "a an the and but or so if of in on at to for with from by as than that which who whose is are was were be been "
    "because while when where we i he she they my our your his its into onto about over under".split()
)  # a sentence that stops on one of these has not finished its thought, whatever the punctuation or pause after it
SOURCE_END_S = 0.5  # the recording stops this soon after a sentence's last word: it may have been cut off


def pitch_track(y: np.ndarray, rate: int, t0: float, t1: float, win: float = 0.04, hop_s: float = 0.02) -> list[float]:
    """Fundamental frequency (Hz) of the voiced frames of ``y`` between ``t0`` and ``t1`` (autocorrelation, 60-400 Hz,
    a frame counts when its peak is at least 0.3 of the energy). A helper for the ending's fall, not a pitch tracker."""
    out: list[float] = []
    n, step = int(win * rate), int(hop_s * rate)
    lo, hi = int(rate / 400), int(rate / 60)
    a, b = max(0, int(t0 * rate)), min(len(y), int(t1 * rate))
    for k in range(a, b - n, step):
        x = y[k : k + n].astype(np.float64)
        x = x - x.mean()
        e = float(np.dot(x, x))
        if e < 1e-9:
            continue
        ac = np.correlate(x, x, "full")[n - 1 :]
        lag = lo + int(np.argmax(ac[lo:hi]))
        if ac[lag] / e >= 0.3:
            out.append(rate / lag)
    return out


def pitch_falls(y: np.ndarray, rate: int, t0: float, t1: float) -> bool | None:
    """Does the pitch fall over the last word (``t0``..``t1``)? The median of its last third against the median of
    the rest: lower by 3 % or more is a fall. ``None`` = not enough voiced frames to say (never a reason to call the
    sentence unfinished)."""
    f = pitch_track(y, rate, t0, t1)
    if len(f) < 6:
        return None
    k = len(f) // 3
    return float(np.median(f[-k:])) <= 0.97 * float(np.median(f[:-k]))


def sentence_complete(
    sents: list[dict],
    k: int,
    words: list[dict],
    end_t: float | None = None,
    min_gap: float = 0.4,
    falls: bool | None = None,
) -> bool:
    """Did the sentence ``sents[k]`` end its thought? No when its last word is a dangling one ("in", "of", "the" ...,
    even with a full stop after it), when the recording stops within ``SOURCE_END_S`` of it (``end_t``), or when ``falls``
    (the pitch over its last word, ``pitch_falls``) is ``False`` for a statement that runs straight on (a real pause
    after it is stronger evidence than a one-word pitch track). Otherwise terminal punctuation (not an
    ellipsis) says yes; the recogniser often leaves the full stop out, so without one it counts as ended when a pause of
    ``min_gap`` or more follows (or, as the recording's last words, ``end_t`` lies that far after it)."""
    w = words[sents[k]["w1"]]
    txt = w["w"].rstrip().rstrip("\"')]")
    bare = txt.rstrip(".?!,;:-\u2026").lower()
    nxt = words[sents[k]["w1"] + 1] if sents[k]["w1"] + 1 < len(words) else None
    if bare in DANGLING or txt.endswith(("...", "\u2026", ",", ";", ":", "-")):
        return False
    if nxt is None and end_t is not None and end_t - w["t1"] < SOURCE_END_S:  # the source stops right after it: on its own
        if not _complete(w["w"]) or falls is False:  # that proves nothing, but with another sign it means cut off
            return False
    paused = (nxt["t0"] - w["t1"] >= min_gap) if nxt is not None else (end_t is not None and end_t - w["t1"] >= SOURCE_END_S)
    if falls is False and not txt.endswith("?") and not paused:  # a flat voice that runs straight on has not finished
        return False
    if _complete(w["w"]):
        return True
    if nxt is not None:
        return nxt["t0"] - w["t1"] >= min_gap
    return end_t is not None and end_t - w["t1"] >= SOURCE_END_S


def incomplete_ending(
    sents: list[dict],
    words: list[dict],
    *,
    within: float,
    keep: set[int] | frozenset[int] = frozenset(),
    cut: set[int] | frozenset[int] = frozenset(),
    end_t: float | None = None,
    falls: Callable[[dict], bool | None] | None = None,
) -> list[int]:
    """Ids of the trailing kept sentences to drop so the edit ends on a complete sentence (``sentence_complete``: terminal
    punctuation, or a finished thought followed by a pause). When the last kept sentence is incomplete and an earlier
    complete one ends within ``within`` seconds of the last word, everything after it goes. With none in reach (or
    ``within`` 0, or a trailing sentence named in ``keep``) nothing changes and ``edges_clean`` judges the ending."""
    live = [s for s in sents if s["id"] not in cut]
    if within <= 0 or not live:
        return []
    pos = {s["id"]: k for k, s in enumerate(sents)}
    done = [sentence_complete(sents, pos[s["id"]], words, end_t) for s in live]
    if done[-1] and falls is not None:  # the last sentence must also end on a falling pitch
        done[-1] = sentence_complete(sents, pos[live[-1]["id"]], words, end_t, falls=falls(words[live[-1]["w1"]]))
    if done[-1]:
        return []
    end_t1 = words[live[-1]["w1"]]["t1"]
    for k in range(len(live) - 2, -1, -1):
        if done[k]:
            if end_t1 - words[live[k]["w1"]]["t1"] > within:
                return []
            tail = [s["id"] for s in live[k + 1 :]]
            return [] if any(i in keep for i in tail) else tail
    return []


def split_open_tail(
    sents: list[dict], words: list[dict], end_t: float, tol: float = EDGE_TOL, min_gap: float = 0.5, min_left: int = 3
) -> list[dict]:
    """A recording that stops mid-sentence leaves a last "sentence" that runs on from the last complete thought (the
    recogniser punctuates little). When the last sentence reaches the source end, split it at its last pause of
    ``min_gap`` or more that leaves ``min_left`` words before it: the first part is a sentence, the rest the fragment."""
    if not sents or end_t - words[sents[-1]["w1"]]["t1"] > tol:
        return sents
    s = sents[-1]
    for k in range(s["w1"], s["w0"] + min_left - 1, -1):  # k = first word of the right part
        if words[k]["t0"] - words[k - 1]["t1"] >= min_gap:
            left = {**s, "w1": k - 1, "t1": words[k - 1]["t1"], "text": " ".join(w["w"] for w in words[s["w0"] : k])}
            right = {
                **s,
                "id": s["id"] + 1,
                "w0": k,
                "t0": words[k]["t0"],
                "text": " ".join(w["w"] for w in words[k : s["w1"] + 1]),
            }
            return [*sents[:-1], left, right]
    return sents


ABS_SILENT_DB = -80.0  # nobody speaks under this: a black card's digital silence, not a quiet voice or a noisy room


def unaligned_sentences(words: list[dict], sents: list[dict]) -> list[dict]:
    return [s for s in sents if (ws := words[s["w0"] : s["w1"] + 1]) and not any(w.get("aligned", True) for w in ws)]


def absolutely_silent(sents: list[dict], ids: set[int], env: np.ndarray, hop: float = HOP) -> set[int]:
    """The sentences among ``ids`` with no sound at all under them (at most 2 % of their frames over ``ABS_SILENT_DB``):
    the only ones a failed validation may drop without losing audio."""
    out = set()
    for s in sents:
        a, b = _i(s["t0"], len(env), hop), _i(s["t1"], len(env), hop) + 1
        if s["id"] in ids and len(env) and b > a and float(np.mean(env[a:b] > ABS_SILENT_DB)) <= 0.02:
            out.add(s["id"])
    return out


def silent_sentences(
    words: list[dict], sents: list[dict], env: np.ndarray, floor: float, hop: float = HOP, max_voiced: float = 0.2
) -> tuple[list[int], list[int]]:
    """``(drop, review)``: sentences whose words are all unaligned (the aligner found no letters there) and whose span is
    silent. ``drop`` = silent in absolute terms (at most 2 % of the frames over ``ABS_SILENT_DB``: a recogniser's
    hallucination over a black card), safe to remove. ``review`` = only quiet next to the floor (the voice envelope over
    floor + 6 dB for at most ``max_voiced`` of the span): could be quiet real speech the aligner failed on (an accent, a
    noisy room), so it is a warning for the reviewer, never a drop."""
    drop: list[int] = []
    review: list[int] = []
    if not len(env):
        return drop, review
    thr = floor + VOICED_DB
    for s in unaligned_sentences(words, sents):
        a, b = _i(s["t0"], len(env), hop), _i(s["t1"], len(env), hop) + 1
        if b <= a:
            continue
        if float(np.mean(env[a:b] > ABS_SILENT_DB)) <= 0.02:
            drop.append(s["id"])
        elif float(np.mean(env[a:b] > thr)) <= max_voiced:
            review.append(s["id"])
    return drop, review


# ------------------------------------------------------------------------------------------------ key points


class KeyPoints(Protocol):
    """Which sentences end on a key point (the cut keeps a longer pause after them)."""

    def key_sentences(self, sents: list[dict], words: list[dict], env: np.ndarray, floor: float) -> set[int]: ...


class RulesKeyPoints:
    """The rules fallback while the plan stage has no per-sentence salience: a sentence that asks (``?``) or introduces
    (``:``), and one whose next sentence opens with a stressed word after a pause (the next sentence's first 0.3 s peaks at
    least ``stress_db`` over the speech's median level)."""

    def __init__(self, stress_db: float = 6.0, min_gap: float = 0.5, hop: float = HOP):
        self.stress_db, self.min_gap, self.hop = stress_db, min_gap, hop

    def key_sentences(self, sents: list[dict], words: list[dict], env: np.ndarray, floor: float) -> set[int]:
        keys: set[int] = set()
        if not len(env):
            return keys
        voiced = env[env > floor + VOICED_DB]
        med = float(np.median(voiced)) if len(voiced) else None
        for s, nxt in zip(sents, sents[1:]):
            if s["text"].rstrip().endswith(("?", ":")):
                keys.add(s["id"])
                continue
            w, w2 = words[s["w1"]], words[nxt["w0"]]
            if med is None or w2["t0"] - w["t1"] < self.min_gap:
                continue
            a, b = _i(w2["t0"], len(env), self.hop), _i(w2["t0"] + 0.3, len(env), self.hop) + 1
            if float(np.max(env[a:b])) >= med + self.stress_db:
                keys.add(s["id"])
        return keys


class SalienceKeyPoints:
    """Per-sentence salience from ``work/plan.json`` (``salience``: ``[{id, score}]`` or ``{id: score}``)."""

    def __init__(self, scores: dict[int, float], threshold: float = 0.5):
        self.scores, self.threshold = scores, threshold

    def key_sentences(self, sents: list[dict], words: list[dict], env: np.ndarray, floor: float) -> set[int]:
        return {i for i, v in self.scores.items() if v >= self.threshold}


def key_points(plan: dict | None) -> KeyPoints:
    """The plan's salience when it has one, else the rules."""
    sal = (plan or {}).get("salience")
    if sal:
        items = sal.items() if isinstance(sal, dict) else ((x["id"], x.get("score", 0.0)) for x in sal)
        return SalienceKeyPoints({int(k): float(v) for k, v in items})
    return RulesKeyPoints()


# ------------------------------------------------------------------------------------------------ the edges of the edit


def fit_edges(
    pieces: list[dict],
    words: list[dict],
    kept: set[int],
    sents: list[dict],
    env: np.ndarray,
    floor: float,
    *,
    duration: float,
    scene_starts: list[float],
    lead_in: float,
    tail: float,
    post_roll: float,
    forbidden: list[tuple[float, float]],
    min_lead_s: float = MIN_START_LEAD,
    face_samples: list[dict] | None = None,
    hop: float = HOP,
) -> dict:
    """Give the first piece its lead-in beat and the last its tail beat (in place), measured from the envelope:

    * start: ``max(room, onset - lead_in)`` where ``onset`` walks back from the first kept word along the envelope and
      ``room`` is the latest of the scene start, the end of speech the cut removes and t = 0. A piece whose first word
      lies in a later scene never starts before that scene (a black card ends there).
    * end: the last piece runs to ``voice_end + max(post_roll, tail)``, held back by the source end and cut speech.

    Returns the facts the EDL records under ``edges`` (``onset``, ``lead_s``, ``tail_s``, ``scene_start``,
    ``last_word_t1``, ``sentence_end``, ...)."""
    sent_of = {i: s["id"] for s in sents for i in range(s["w0"], s["w1"] + 1)}
    kw = [w for w in words if sent_of.get(w["i"]) in kept]
    if not pieces or not kw:
        return {}
    for p in pieces:  # never start in a scene before the one the piece's first word is in
        first = next((w for w in kw if w["t1"] > p["src0"]), None)
        if first is not None:
            c = max((x for x in scene_starts if x <= first["t0"] + 0.01), default=0.0)
            if p["src0"] < c < p["src1"]:
                p["src0"] = c
    p0, pn = pieces[0], pieces[-1]
    w0 = next((w for w in kw if w["t1"] > p0["src0"]), kw[0])
    scene = max((x for x in scene_starts if x <= w0["t0"] + 0.01), default=0.0)
    # cut speech before the first word ends where its voice does (its word time can run early), but never later than
    # the first word itself (a trim's cut ends right at the next word)
    lo = max([scene, 0.0] + [voice_end(env, b, floor, hi=w0["t0"], hop=hop) + 0.03 for _a, b in forbidden if b <= w0["t0"]])
    lo = min(lo, w0["t0"])
    onset = onset_back(env, w0["t0"], floor, lo=lo, hop=hop)
    p0["src0"] = max(lo, min(p0["src0"], onset - max(lead_in, min_lead_s)))
    clean_start, clean_reason, needs_fade = clean_inpoint(p0["src0"], onset, min_lead_s, face_samples)
    p0["src0"] = clean_start
    wl = kw[-1]
    ve = voice_end(env, wl["t1"], floor, hi=duration, hop=hop)
    nx = next((w for w in words[wl["i"] + 1 :] if sent_of.get(w["i"]) not in kept), None)
    if nx is not None and nx["t0"] - wl["t1"] < 0.15 and nx["t0"] < ve:
        ve = max(wl["t1"], nx["t0"] - 0.02)  # speech the cut removes runs straight on: the last word's voice ends where it began
    # cut speech after the last word starts where the voice does (its word time can run late): walk back to it, but
    # never into the voice that ends the last word
    nxt_cut = [onset_back(env, a, floor, lo=ve, hop=hop) for a, _b in forbidden if a >= wl["t1"] - 1e-6]
    hi = min([duration] + [max(ve, a - 0.03) for a in nxt_cut])
    pn["src1"] = min(hi, max(pn["src1"], ve + max(post_roll, tail)))
    nxt = words[wl["i"] + 1] if wl["i"] + 1 < len(words) else None
    text = next((s["text"] for s in sents if s["id"] == sent_of[wl["i"]]), "")
    # voice after the edit that no speech the cut removes accounts for: the recogniser missed it (the edit may end
    # mid-sentence). Cut words are accounted for from where their voice really starts to a little after their end.
    covered = [(onset_back(env, a, floor, lo=ve, hop=hop) - 0.05, b + 0.3) for a, b in forbidden if a >= wl["t1"] - 1e-6]
    after = np.arange(_i(ve + 0.05, len(env), hop), len(env))
    live = [k for k in after if env[k] > floor + VOICED_DB and not any(c0 <= k * hop <= c1 for c0, c1 in covered)]
    unaccounted = round(len(live) * hop, 3)
    info = {
        "onset": round(onset, 4),
        "scene_start": round(scene, 4),
        "first_word_t0": w0["t0"],
        "voice_end": round(ve, 4),
        "last_word_t1": wl["t1"],
        "unaccounted_s": unaccounted,
        "inpoint_clean": not needs_fade,
        "inpoint_reason": clean_reason,
        "needs_fade_in": needs_fade,
        # a sentence end: terminal punctuation, a pause before the next word, or (no next word) quiet to the source's end
        "sentence_end": bool(
            SENTENCE_END.search(text.rstrip())
            or (nxt is not None and nxt["t0"] - wl["t1"] >= 0.4)
            or (nxt is None and duration - wl["t1"] >= 0.5 and unaccounted < 0.3)
        ),
    }
    return edge_report(pieces, info, duration)


def edge_report(pieces: list[dict], info: dict, duration: float) -> dict:
    """The final lead-in and tail (after the frame snap): ``lead_s`` (first piece start to the onset), ``tail_s`` (last word
    to the end of the last piece), ``source_end_s`` (last word to the source end)."""
    if not info or not pieces:
        return info
    return {
        **info,
        "lead_s": round(max(0.0, info["onset"] - pieces[0]["src0"]), 3),
        "tail_s": round(pieces[-1]["src1"] - info["last_word_t1"], 3),
        "source_end_s": round(duration - info["last_word_t1"], 3),
    }


# ------------------------------------------------------------------------------------------------ the gate


def bus_threshold(bus: np.ndarray) -> float:
    """Voice activity on the finished voice (``voice_bus.wav``): over the floor + 6 dB and within 20 dB of the speech's own
    median level (the chain lifts the room noise a long way, so the floor alone would call a decaying room tone voice)."""
    floor = floor_db(bus)
    voiced = bus[bus > floor + VOICED_DB]
    return max(floor + VOICED_DB, float(np.median(voiced)) - 20.0 if len(voiced) else floor + VOICED_DB)


def edges_gate(
    edl: dict,
    env: np.ndarray,
    *,
    min_tail_s: float,
    master_s: float,
    last_word_out_s: float,
    bus_env: np.ndarray | None = None,
    black_ok: bool | None = None,
    lead_pad_s: float = 0.0,
    hold_ok: bool | None = None,
    tail_pad_s: float = 0.0,
    tail_hold_ok: bool | None = None,
    min_lead_s: float = MIN_START_LEAD,
    hop: float = HOP,
) -> tuple[bool, dict]:
    """The qa gate ``edges_clean`` on the finished edit; ``env`` is the source voice's envelope, ``bus_env`` the finished
    voice's (``work/voice_bus.wav``). Start: the first piece starts at least ``min_lead_s`` before the voice onset, at or
    after the scene start, the first 0.15 s of the voice are quiet, no black frames in the first 0.2 s. End: the last kept
    word is a sentence end at least ``MIN_SOURCE_END`` before the source end, the level drops under floor + 6 dB within the
    tail, the master runs at least ``min_tail_s`` past the word, the last 0.1 s of the voice are quiet. A fragment the user
    kept (``edits.json`` ``keep``; ``edges.override``) is reported, not failed. ``lead_pad_s``: the render holds the first
    picture, silent, that long in front of the edit: it counts to the lead and covers the voice bus's head.
    ``tail_pad_s``: the same at the end, after the last word (the speech runs straight on in the source, so the tail
    beat is a held last picture over silence; ``master_s`` already includes it)."""
    e = edl.get("edges") or {}
    pieces = edl["pieces"]
    floor = floor_db(env)
    thr = floor + VOICED_DB
    override = bool(e.get("override"))
    src0, src1 = float(pieces[0]["src0"]), float(pieces[-1]["src1"])
    voiced_at_start = len(env) > 0 and bool(np.any(env[_i(src0, len(env), hop) : _i(src0, len(env), hop) + 3] > thr))
    if voiced_at_start:
        onset = onset_back(env, src0, floor, lo=0.0, hop=hop)
        lead = onset - src0
    else:
        onset = onset_after(env, src0, floor, hop=hop)
        lead = float("inf") if onset is None else onset - src0
    start = {
        "lead_s": None if lead == float("inf") else round(lead + lead_pad_s, 3),
        "lead_ok": lead + lead_pad_s >= min_lead_s - 1e-6,
        "scene_ok": src0 >= float(e.get("scene_start", 0.0)) - 1e-3,
    }
    if bus_env is not None and len(bus_env):
        bthr = bus_threshold(bus_env)
        start["bus_ok"] = lead_pad_s >= BUS_HEAD_S or bool(np.max(bus_env[: max(1, int(round(BUS_HEAD_S / hop)))]) <= bthr)
    if black_ok is not None:
        start["black_ok"] = bool(black_ok)
    # voice already sounding at the source's first frame: only an explicit keep says the first word is whole (the held
    # lead-in picture gives breathing room, it cannot prove a word complete)
    if hold_ok is not None:  # the held frames the render really joined (master.json), not the planned lead_pad_s
        start["hold_ok"] = bool(hold_ok)
    # voice at the very first frame is uncertain (a whole word looks the same as a cut one): never a failure, a notice
    start["unconfirmed_open"] = bool(e.get("start_open")) and not e.get("start_keep")
    start["ok"] = all(v for k, v in start.items() if k.endswith("_ok"))
    t1 = float(e.get("last_word_t1", src1))
    a, b = _i(t1, len(env), hop), _i(src1, len(env), hop) + 1
    end = {
        "tail_s": round(master_s - last_word_out_s, 3),
        "tail_ok": master_s - last_word_out_s >= min_tail_s - 1e-6 or override,
        "source_end_ok": float(edl.get("source_duration", 0.0)) - t1 >= MIN_SOURCE_END - 1e-6 or override,
        "sentence_ok": bool(e.get("sentence_end", True)) or override,
        "complete_ok": float(e.get("unaccounted_s", 0.0)) < 0.3 or override,
        "quiet_ok": bool(len(env) == 0 or np.any(env[a:b] <= thr)) or override or tail_pad_s >= BUS_TAIL_S,
    }
    if tail_hold_ok is not None:
        end["hold_ok"] = tail_hold_ok
    if bus_env is not None and len(bus_env):
        bthr = bus_threshold(bus_env)
        end["bus_ok"] = (
            bool(np.max(bus_env[-max(1, int(round(BUS_TAIL_S / hop))) :]) <= bthr) or override or tail_pad_s >= BUS_TAIL_S
        )
    end["ok"] = all(v for k, v in end.items() if k.endswith("_ok"))
    return bool(start["ok"] and end["ok"]), {"start": start, "end": end, "override": override}
