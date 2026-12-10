"""captions: output-time words -> readable caption chunks -> styled ASS (burn-in via libass) + SRT/VTT tracks.

Chunking rules (deterministic): phrases split at punctuation and natural pauses (> ``pause_split``, 0.5 s); at most
max_chars per line; a chunk never ends on a function word (it moves to the next chunk); tiny or function-word-only chunks
join a neighbour.

Reading rules (``Reading``, after chunking): a cue lasts at least ``min_duration`` (0.83 s) and at most
``max_duration`` (7 s); consecutive cues are at least ``min_gap_frames`` (2) frames apart, and smaller gaps (under
``Reading.chain_s``) close to exactly that (chained cues, no fade between them); reading speed is at most ``max_cps``
(17). A chunk too long is split; a chunk whose window cannot hold its minimum or its characters at the limit merges with
a neighbour when the result still fits; the rest extends into the gap. A cue that still reads faster than the limit is
the speech itself outrunning it: it keeps its words and is flagged ``fast`` (``late`` when a neighbour's minimum pushed
its start), never hidden.

The take's edits.json ``captions`` overrides (``{t, text?, hide?}``, `apply_overrides`) then change or hide single cues.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

import pysubs2

from .. import overlays as overlays_mod
from .. import trims as trims_mod
from ..artifacts import read_artifact, schema_id, write_artifact
from ..captions_place import BOX_PAD, HALO_BLUR, HALO_OUTLINE, SOFT_BLUR, cue_box, frame_activity, intersection, place_cues
from ..contract import RushesError
from ..lint import MIN_FLASH_S
from ..lint import captions as lint_captions
from ..pipeline import Ctx, stage
from ..render.camera import moved_box
from ..render.moves_io import load_segments, moves_input
from ..timeline import from_dicts, master_offset_s, output_fps, to_take, words_in_pieces
from ..util import log
from .broll import broll_input, load_spans
from .layout import layout_input
from .layout import load as load_layout

STOP = set(
    "and the of to my i a an in on at for with but or so that this is was it as from by be are like your our their his her".split()
)
EMPHASIS_ACCENT = "#FFD34D"

EMPHASIS_UNITS = {
    "%",
    "percent",
    "percentage",
    "dollar",
    "dollars",
    "second",
    "seconds",
    "minute",
    "minutes",
    "hour",
    "hours",
    "day",
    "days",
    "week",
    "weeks",
    "month",
    "months",
    "year",
    "years",
    "pixel",
    "pixels",
    "frame",
    "frames",
    "times",
    "x",
}
NUMBER_WORDS = set(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million billion half quarter".split()
)
SUPERLATIVE_WORDS = {
    "best",
    "biggest",
    "fastest",
    "first",
    "greatest",
    "highest",
    "largest",
    "latest",
    "least",
    "lowest",
    "most",
    "newest",
    "only",
    "smallest",
    "strongest",
    "worst",
}
OPINION_PHRASES = (
    ("the", "problem", "is"),
    ("in", "my", "opinion"),
    ("i", "think"),
    ("i", "believe"),
    ("i", "feel"),
    ("i", "love"),
    ("i", "hate"),
)

EMPHASIS_247 = re.compile(r"^24\s*(?:/|\s*-\s*|\s+)\s*7$", re.I)
EMPHASIS_WORD = re.compile(r"^[A-Za-z][A-Za-z']+$")


def _clean_emphasis_token(text: str) -> str:
    """Card text has no recogniser punctuation hanging off either end; punctuation inside a quantity stays."""
    return re.sub(r"^[^\w$£€]+|[^\w%/xX$£€]+$", "", str(text).strip())


def normalise_emphasis_words(words: Sequence[Sequence]) -> list[list]:
    """Canonical words for emphasis selection, retaining each canonical word's source-word span in columns 3/4.

    ASR variants of ``24/7`` become one timed quantity. Other quantities are left alone (``20 agents`` stays two
    words), and dangling punctuation is removed before a cue can be built.
    """
    out: list[list] = []
    i = 0
    while i < len(words):
        w = words[i]
        raw = _clean_emphasis_token(str(w[2]))
        take = 1
        if i + 2 < len(words):
            phrase = " ".join(_clean_emphasis_token(str(x[2])).casefold() for x in words[i : i + 3])
            if phrase == "twenty four seven":
                raw, take = "24/7", 3
        if take == 1 and EMPHASIS_247.fullmatch(raw):
            raw = "24/7"
        elif take == 1 and i + 1 < len(words):
            pair = f"{raw} {_clean_emphasis_token(str(words[i + 1][2]))}"
            if EMPHASIS_247.fullmatch(pair):
                raw, take = "24/7", 2
        end = i + take - 1
        if raw:
            out.append([float(w[0]), float(words[end][1]), raw, i, end])
        i += take
    return out


def valid_emphasis_text(text: str) -> bool:
    """A card must contain a real word or a meaningful quantity, never punctuation or a bare ASR number fragment."""
    toks = [_clean_emphasis_token(t) for t in str(text).split()]
    toks = [t for t in toks if t]
    if toks == ["24/7"]:
        return True
    has_word = any(EMPHASIS_WORD.fullmatch(t) and bare(t) not in STOP for t in toks)
    has_number = any(re.fullmatch(r"[$£€]?\d[\d,.]*(?:[%xX]|(?:st|nd|rd|th))?", t) for t in toks)
    return has_word or (has_number and any(bare(t) in EMPHASIS_UNITS for t in toks))


def _echo_text(ws: list[list]) -> str:
    return " ".join(_clean_emphasis_token(str(w[2])) for w in ws if _clean_emphasis_token(str(w[2]))).upper()


def _emphasis_window(words: list[list], i: int, n: int = 2) -> tuple[int, int]:
    """A two/three-word window containing ``i``, kept inside the transcript."""
    n = min(max(2, n), 3, len(words))
    a = min(max(0, i), max(0, len(words) - n))
    return a, a + n


def exact_emphasis_echo(words: list[list], proposal: str) -> list[list] | None:
    """The exact consecutive 2-3 edited words named by ``proposal``, case-insensitive but punctuation-preserving in
    the returned words. This is the validator for model or review suggestions: it can select speech, never invent it."""
    source = words
    normal = normalise_emphasis_words(words)
    proposal_words = normalise_emphasis_words([[0.0, 0.0, t] for t in str(proposal).split()])
    toks = [str(w[2]) for w in proposal_words]
    if not 1 <= len(toks) <= 3 or (len(toks) == 1 and toks[0] != "24/7"):
        return None
    want = [bare(t) for t in toks]
    for i in range(len(normal) - len(toks) + 1):
        got = [bare(str(w[2])) for w in normal[i : i + len(toks)]]
        if got == want:
            return source[int(normal[i][3]) : int(normal[i + len(toks) - 1][4]) + 1]
    return None


def emphasis_candidates(
    words: list[list],
    topic_terms: Sequence[str] = (),
    salience: Sequence[dict | str] = (),
    dropped: list[dict] | None = None,
) -> list[dict]:
    """Deterministic 2-3-word emphasis candidates from edited output words.

    Priority is quantity, superlative, opinion/problem marker, a salience reason, then a repeated or planned key term.
    Every candidate carries the exact edited word triples used to render it and the one word that receives the accent.
    """
    words = normalise_emphasis_words(words)
    if not words:
        return []
    norms = [bare(str(w[2])) for w in words]
    out: list[dict] = []
    seen: set[tuple[int, int, str]] = set()

    def add(a: int, b: int, rule: str, score: int, accent_i: int, reason: str) -> None:
        a, b = max(0, a), min(len(words), b)
        one_247 = b - a == 1 and str(words[a][2]) == "24/7"
        if not (one_247 or 2 <= b - a <= 3) or not (a <= accent_i < b) or (a, b, rule) in seen:
            return
        seen.add((a, b, rule))
        ws = [list(w[:3]) for w in words[a:b]]
        text = _echo_text(ws)
        if not valid_emphasis_text(text):
            if dropped is not None:
                dropped.append({"text": text, "reason": "not real words or a quantity after normalisation"})
            return
        t0 = float(ws[0][0])
        t1 = min(t0 + 2.8, max(t0 + 1.0, float(ws[-1][1]) + 0.35))
        out.append(
            {
                "i0": int(words[a][3]),
                "i1": int(words[b - 1][4]),
                "t0": t0,
                "t1": t1,
                "text": text,
                "words": ws,
                "accent": str(words[accent_i][2]),
                "accent_i": accent_i - a,
                "rule": rule,
                "score": score,
                "reason": reason,
            }
        )

    # Quantities include their unit. Every other recognised number keeps one neighbouring word.
    for i, word in enumerate(norms):
        raw = str(words[i][2])
        if raw == "24/7":
            add(i, i + 1, "quantity", 105, i, "normalised always-on quantity: 24/7")
            continue
        numeric = bool(re.fullmatch(r"[$£€]?\d[\d,.]*(?:(?:st|nd|rd|th)|[%xX])?", raw.strip(".,!?;:"))) or word in NUMBER_WORDS
        if not numeric:
            continue
        if i + 1 < len(words) and norms[i + 1] in EMPHASIS_UNITS:
            add(i, i + 2, "quantity", 100, i, f"number or quantity with unit: {_echo_text(words[i : i + 2])}")
        elif i + 1 < len(words) and EMPHASIS_WORD.fullmatch(str(words[i + 1][2])) and norms[i + 1] not in STOP:
            add(i, i + 2, "quantity", 95, i, f"number or quantity: {_echo_text(words[i : i + 2])}")
        elif re.fullmatch(r"[$£€]?\d[\d,.]*[%xX]", raw) and i > 0 and norms[i - 1] not in STOP:
            add(i - 1, i + 1, "quantity", 95, i, f"number or quantity: {_echo_text(words[i - 1 : i + 1])}")
        else:
            if dropped is not None:
                dropped.append({"text": _echo_text(words[i : i + 1]), "reason": "bare number is not a usable quantity"})

    for i, word in enumerate(norms):
        if word not in SUPERLATIVE_WORDS and not (len(word) > 4 and word.endswith("est")):
            continue
        if word == "first" and i + 1 < len(words) and norms[i + 1] == "time":
            a, b = i, i + 2
        elif i and norms[i - 1] == "the":
            a, b = i - 1, i + 1
        else:
            a, b = _emphasis_window(words, i)
        add(a, b, "superlative", 85, i, f"superlative: {_echo_text(words[a:b])}")

    for phrase in OPINION_PHRASES:
        n = len(phrase)
        for i in range(len(words) - n + 1):
            if tuple(norms[i : i + n]) != phrase:
                continue
            rule = "problem" if phrase == ("the", "problem", "is") else "opinion"
            accent_i = i + (1 if rule == "problem" else n - 1)
            add(i, i + n, rule, 82 if rule == "problem" else 78, accent_i, f"{rule} marker: {_echo_text(words[i : i + n])}")

    salience_terms: dict[str, str] = {}
    for item in salience or ():
        if isinstance(item, str):
            terms, why = [item], "salience analysis"
        else:
            direct = item.get("term") or item.get("word") or item.get("text") or item.get("phrase")
            terms = ([str(direct)] if direct else []) + [str(cue) for cue in item.get("cues") or [] if cue != "model pick"]
            why = str(item.get("reason") or item.get("why") or "salience analysis")
        for term in terms:
            for term_word in re.findall(r"[A-Za-z0-9']+", term.casefold()):
                salience_terms[term_word] = why
    for i, word in enumerate(norms):
        if word in salience_terms:
            a, b = _emphasis_window(words, i)
            add(a, b, "salience", 72, i, f"salience: {salience_terms[word]}")

    planned = {bare(t) for term in topic_terms for t in str(term).split() if bare(t)}
    freq = Counter(w for w in norms if len(w) > 3 and w not in STOP)
    for i, word in enumerate(norms):
        if word not in planned and freq[word] < 2:
            continue
        a, b = _emphasis_window(words, i)
        source = "plan topic term" if word in planned else f"repeated content term ({freq[word]} times)"
        add(a, b, "key-term", 68 if word in planned else 62, i, f"key term: {source}: {word}")

    return sorted(out, key=lambda c: (-int(c["score"]), float(c["t0"]), int(c["i0"]), str(c["rule"])))


def _blocks_emphasis(o: dict) -> bool:
    owner, kind = str(o.get("owner", "")).lower(), str(o.get("kind", "")).lower()
    return owner in {"graphics", "broll"} or "card" in kind or "broll" in kind or o.get("layer") == "base"


def _layout_overlay(o: dict) -> bool:
    return str(o.get("owner", "")).lower() == "layout" and o.get("layer") == "base"


def select_emphasis(
    candidates: list[dict],
    runtime: float,
    blockers: Sequence[dict] = (),
    *,
    max_per_min: float = 2.0,
    min_gap_s: float = 20.0,
    allow_cards: bool = False,
) -> list[dict]:
    """Score-first deterministic sparse selection, then output order. Graphics cards and B-roll veto a time window
    unless ``allow_cards`` is explicitly enabled. A full-frame layout face beat always vetoes the window."""
    rate = max(0.0, float(max_per_min))
    cap = max(1, int(max(0.0, float(runtime)) * rate / 60.0 + 1e-9)) if candidates and rate > 0 else 0
    if cap == 0:
        return []
    chosen: list[dict] = []
    ranked = sorted(candidates, key=lambda c: (-int(c.get("score", 0)), float(c["t0"]), str(c.get("text", ""))))
    for raw in ranked:
        c = dict(raw)
        c["t0"] = float(c["words"][0][0])  # edited words are the timing authority
        c["t1"] = min(float(runtime), c["t0"] + 2.8, max(c["t0"] + 1.0, float(c["words"][-1][1]) + 0.35))
        if c["t1"] - c["t0"] < 1.0 - 1e-9 or any(abs(c["t0"] - x["t0"]) < min_gap_s for x in chosen):
            continue
        if any(
            _blocks_emphasis(o)
            and (not allow_cards or _layout_overlay(o))
            and float(o.get("out0", 0)) < c["t1"]
            and c["t0"] < float(o.get("out1", 0))
            for o in blockers
        ):
            continue
        chosen.append(c)
        if len(chosen) >= cap:
            break
    return sorted(chosen, key=lambda c: (c["t0"], c["text"]))


def apply_emphasis_vetoes(cards: list[dict], source_words: list[dict], overrides: list[dict]) -> list[dict]:
    """Apply caption review rejects to emphasis cards. A text change is accepted only when it names an exact 2-3 word
    substring of that card; invalid/non-echo text is ignored so a review edit cannot make the card misquote speech."""
    if not overrides:
        return cards
    from ..review_pack import ms  # noqa: PLC0415

    starts = {int(w.get("i", i)): ms(float(w["t0"])) for i, w in enumerate(source_words)}
    by_t = {ms(float(o["t"])): o for o in overrides}
    out = []
    for raw in cards:
        c = dict(raw)
        o = by_t.get(starts.get(c.get("w0")))
        if o and o.get("hide"):
            continue
        if o and o.get("text"):
            echo = exact_emphasis_echo(c["words"], str(o["text"]))
            if echo is not None:
                offset = c["words"].index(echo[0])
                echo = [w[:3] for w in normalise_emphasis_words(echo)]
                c.update(
                    words=[list(w) for w in echo],
                    text=_echo_text(echo),
                    t0=float(echo[0][0]),
                    t1=min(float(echo[0][0]) + 2.8, max(float(echo[0][0]) + 1.0, float(echo[-1][1]) + 0.35)),
                    accent_i=max(0, min(len(echo) - 1, int(c.get("accent_i", 0)) - offset)),
                )
        out.append(c)
    return out


def bare(w: str) -> str:
    return re.sub(r"[^\w']", "", w).lower()


def output_words(words: list[dict], pieces: list[dict], trimmed: set[int] | frozenset[int] = frozenset()) -> list[list]:
    """[[t0, t1, text]] in output time for every word at least half inside kept pieces (timeline.words_in_pieces),
    except possible recogniser insertions (``unheard``) and words a word-level trim removed (the EDL's
    ``trimmed_words``). Canonical words and sentences keep ``unheard`` candidates so they cannot change the cut."""
    words = [w for k, w in enumerate(words) if not w.get("unheard") and int(w.get("i", k)) not in trimmed]
    ow = [[t0, t1, w] for t0, t1, w in words_in_pieces(words, from_dicts(pieces))]  # to the microsecond (timeline)
    for i, w in enumerate(ow[:-1]):  # a word before a long break (cut tail) closes the sentence
        if ow[i + 1][0] - w[1] > 1.0 and not re.search(r"[.?!,;:]$", w[2]) and ow[i + 1][2][:1].isupper():
            w[2] += "."
    if ow and not re.search(r"[.?!]$", ow[-1][2]):
        ow[-1][2] += "."
    for i, w in enumerate(ow):  # sentence-initial capital after a cut
        if (i == 0 or re.search(r"[.?!]$", ow[i - 1][2])) and w[2][:1].islower():
            w[2] = w[2][:1].upper() + w[2][1:]
    return ow


def source_indices(words: list[dict], pieces: list[dict], trimmed: set[int] | frozenset[int] = frozenset()) -> list[int]:
    """The source word index (``i``) behind each entry of ``output_words`` (the same ``trimmed``): a word's fate does
    not depend on its neighbours, so the kept words in take order line up one to one with the output words."""
    ps = from_dicts(pieces)
    return [
        int(w.get("i", k))
        for k, w in enumerate(words)
        if not w.get("unheard") and int(w.get("i", k)) not in trimmed and words_in_pieces([w], ps)
    ]


@dataclass(frozen=True)
class Reading:
    """Caption reading rules (Netflix / BBC subtitle practice). Times in seconds; gaps in frames of ``fps``."""

    min_s: float = 0.83  # shortest cue (5/6 s)
    max_s: float = 7.0  # longest cue
    max_cps: float = 17.0  # reading speed, characters per second (spaces count)
    gap_frames: int = 2  # smallest gap between consecutive cues
    fps: float = 30.0  # output frame rate: cue times snap to its frames
    pause_s: float = 0.5  # a pause longer than this ends a phrase
    hold_s: float = 0.18  # a cue holds this long after its last word when there is room
    chain_s: float = 0.5  # a gap shorter than this closes to gap_frames (back-to-back cues)
    max_late_s: float = 0.25  # a cue never starts more than this after its first word


MERGE_GAP = 1.2  # never merge two cues across a pause longer than this (s)
CLEAN_REPEAT_MAX_GAP = 0.3
# never prepositions, so, it, you or my: they can double legitimately
# ("sign in in Chrome", "what makes you you", "my my, look at that")
CLEAN_REPEAT_WORDS = frozenset("a an the and but or i we he she they our your".split())
_SENTENCE_END = re.compile(r"""[.?!]["'\N{RIGHT SINGLE QUOTATION MARK}\N{RIGHT DOUBLE QUOTATION MARK}»›)\]}>」』】〕〉》]*$""")
# Output word times are stored to the microsecond, so a piece shifted by a frame moves its words' differences by up to
# 2 us. Every grouping decision in seconds compares with this tolerance, always in the same direction, so a time that
# sits exactly on a threshold (a 0.5 s pause, a 1.2 s gap) is decided the same way before and after the shift.
EPS_T = 1e-5


def flash_frames(fps: float) -> int:
    return max(1, math.ceil(MIN_FLASH_S * fps - 1e-6))


def _ends_sentence(text: str) -> bool:
    """Whether terminal sentence punctuation is optionally followed only by closing punctuation."""
    return bool(_SENTENCE_END.search(text))


def _has_punctuation(text: str) -> bool:
    """Whether a token contains anything other than letters or digits."""
    return any(not char.isalnum() for char in text)


def resolved_transcript_language(configured: str, transcribe_record: dict) -> str:
    """Configured language, or the recogniser's detected language when configured as ``auto``."""
    lang = (configured or "").split("-")[0].lower()
    if lang != "auto":
        return lang
    return str(transcribe_record.get("language") or "").split("-")[0].lower()


def reading_rules(C: dict, fps: float | None = None) -> Reading:
    """The reading rules from a ``[captions]`` profile section (missing keys keep the defaults) at ``fps``."""
    d = Reading()
    r = Reading(
        min_s=float(C.get("min_duration", d.min_s)),
        max_s=float(C.get("max_duration", d.max_s)),
        max_cps=float(C.get("max_cps", d.max_cps)),
        gap_frames=int(C.get("min_gap_frames", d.gap_frames)),
        fps=float(fps or d.fps),
        pause_s=float(C.get("pause_split", d.pause_s)),
        max_late_s=float(C.get("max_late", d.max_late_s)),
    )
    if r.min_s > r.max_s:
        raise RushesError(
            "profile_invalid",
            f"captions.min_duration ({r.min_s}) is longer than captions.max_duration ({r.max_s})",
            fix="set captions.min_duration at or below captions.max_duration",
        )
    return r


def frame_ms(f: int, fps: float) -> int:
    """The ASS time (ms, a whole centisecond) for an event edge on output frame ``f``. ffmpeg's ``ass`` filter renders
    frame k at its time in whole milliseconds (truncated) and an event shows while start <= t < end; a time 2-12 ms
    before the exact frame time therefore lands frame k on the right side of the edge and frame k-1 on the other, for
    any rate up to 60 fps, through pysubs2's and libass's centisecond rounding."""
    exact = Fraction(f * 1000) / Fraction(fps).limit_denominator(1001000)
    return max(0, (math.floor(exact) - 2) // 10 * 10)


def _txt(c: list[list]) -> str:
    return " ".join(x[2] for x in c)


def _need_f(chars: int, r: Reading) -> int:
    """Frames a cue of ``chars`` characters needs: its minimum duration, or its characters at the reading limit."""
    return max(math.ceil(r.min_s * r.fps - 1e-6), math.ceil(chars / r.max_cps * r.fps - 1e-6))


def _too_long(c: list[list], r: Reading) -> bool:
    return len(c) > 1 and (c[-1][1] + r.hold_s - c[0][0] > r.max_s + EPS_T or len(_txt(c)) / r.max_cps > r.max_s)


def _split_point(c: list[list]) -> int:
    """Where to split an over-long chunk: after punctuation first, then at the widest pause; never after a function
    word unless nothing else is possible."""
    ok = [j for j in range(1, len(c)) if bare(c[j - 1][2]) not in STOP]
    if not ok:
        return len(c) // 2
    return max(ok, key=lambda j: (bool(re.search(r"[.?!,;:]$", c[j - 1][2])), round(c[j][0] - c[j - 1][1], 3), -j))


def fits(c: list[list], max_chars: int, lines: int) -> bool:
    """The chunk lays out in at most ``lines`` rows of at most ``max_chars`` (``split_lines``), or is one word."""
    if len(c) <= 1:
        return True
    rows = split_lines(c, max_chars, lines)
    return len(rows) <= lines and all(len(_txt(row)) <= max_chars for row in rows)


def fit_reading(
    chunks: list[list[list]],
    max_chars: int,
    lines: int,
    r: Reading,
    cuts: Sequence[float] = (),
    runtime: float | None = None,
) -> list[list[list]]:
    """Split chunks longer than ``max_s`` (or needing more than ``max_s`` at ``max_cps``); merge a chunk whose window
    up to the next cue cannot hold ``max(min_s, chars / max_cps)`` with the neighbour across the smaller pause, when the
    merged text still fits the lines, the merged cue fits ``max_s`` and the pause is under ``MERGE_GAP``.

    ``cuts`` (output times of the joins between pieces) are hard edges: no merge across one, and a window that ends at
    one never asks for a merge (the cue gives way to the next instead, ``cue_times``). Trimming a cut by a frame then
    never regroups captions, so review-pack caption ids stay stable. Decisions use seconds, not frames, for the same
    reason.

    Forced merges, whatever the text length, because the cue could not be shown otherwise (a flash under
    ``MIN_FLASH_S``, or the next cue later than ``max_late_s``):

    - inside a piece, a chunk whose next chunk starts within ``gap_frames + flash_frames`` frames (decided in seconds
      with a frame of margin: a piece shifted by whole frames keeps its grouping);
    - across a cut, or at the end of the edit, only where ``cue_frames`` shows the cue could not be shown: the next one
      would start too late, or a cue would still flash. A cut trimmed by a frame regroups captions only in that
      degenerate case (phrases a few frames apart across the cut), where it must.

    A forced merge may wrap onto one extra row (``lines + 1``) for that cue only, each row still within ``max_chars``.
    Past that the phrases stay separate cues (the later one starts up to ``max_late_s`` late) or, across a cut, the
    pair is re-split at another word; a cue that then cannot hold its text at ``max_cps`` is flagged ``fast``. Only
    when no split can be shown at all (phrases a frame or two apart) does a cue wrap onto more rows."""
    out: list[list[list]] = []
    todo = list(chunks)
    while todo:
        c = todo.pop(0)
        if _too_long(c, r):
            j = _split_point(c)
            todo[0:0] = [c[:j], c[j:]]
        else:
            out.append(c)
    mid = lambda w: (w[0] + w[1]) / 2  # noqa: E731
    across = lambda a: any(mid(out[a][-1]) < c <= mid(out[a + 1][0]) for c in cuts)  # noqa: E731
    # a cue whose words straddle a cut: its window to the next cue moves when that cut is trimmed, so it never asks
    # for a merge either (it gives way, ``cue_frames``)
    spans = lambda a: any(mid(out[a][0]) < c <= mid(out[a][-1]) for c in cuts)  # noqa: E731
    room = (r.gap_frames + flash_frames(r.fps) + 1) / r.fps
    wrap = max(lines, 1) + 1
    i = 0
    while i + 1 < len(out):  # inside a piece: no room for a readable cue and the gap before the next cue
        m = out[i] + out[i + 1]
        free = not across(i) and not spans(i)
        if free and out[i + 1][0][0] - out[i][0][0] < room - EPS_T and fits(m, max_chars, wrap):
            out[i : i + 2] = [m]
            continue
        i += 1

    def short(i: int) -> bool:
        if i + 1 >= len(out) or across(i) or spans(i):
            return False  # the last cue extends freely; a cue before or over a cut gives way rather than merges
        room = out[i + 1][0][0] - out[i][0][0] - r.gap_frames / r.fps
        return room < max(r.min_s, len(_txt(out[i])) / r.max_cps) - EPS_T

    def can_merge(a: int) -> bool:
        m = out[a] + out[a + 1]
        gap_ok = out[a + 1][0][0] - out[a][-1][1] <= MERGE_GAP + EPS_T and not across(a)
        return gap_ok and fits(m, max_chars, lines) and not _too_long(m, r)

    i = 0
    while i < len(out):
        if short(i):
            pause = lambda a: round(out[a + 1][0][0] - out[a][-1][1], 4)  # noqa: E731  (us jitter never flips the pick)
            cands = [(pause(a), a) for a in (i - 1, i) if 0 <= a < len(out) - 1 and can_merge(a)]
            if cands:
                a = min(cands)[1]
                out[a : a + 2] = [out[a] + out[a + 1]]
                i = max(a - 1, 0)  # the merged cue (and the one before it) are re-checked
                continue
        i += 1
    _merge_unshowable(out, r, runtime, max_chars, wrap)  # last: every earlier step can change a cue's length
    return out


def _violation(out: list[list[list]], r: Reading, runtime: float | None) -> int | None:
    """A cue ``cue_frames`` can show only late (more than ``max_late_s`` after its first word) or as a flash: the
    first such cue of the forward pass, else (the runtime walk-back moved cues earlier to end by the runtime) the last
    cue the walk-back squeezed to a flash, where the crowding at the end starts."""
    late_f = max(0, math.floor(r.max_late_s * r.fps + 1e-6))
    flash_f = flash_frames(r.fps)
    for k, (f0, f1, _) in enumerate(cue_frames(out, r)):
        if (k and f0 > round(out[k][0][0] * r.fps) + late_f) or f1 - f0 < flash_f:
            return k
    if runtime is None:
        return None
    floor_f = min(flash_f, max(1, math.floor(runtime * r.fps + 1e-6)))
    bad = [k for k, (f0, f1, _) in enumerate(cue_frames(out, r, runtime)) if f1 - f0 < floor_f]
    return bad[-1] if bad else None


def _merge_unshowable(out: list[list[list]], r: Reading, runtime: float | None, max_chars: int, wrap: int) -> None:
    """Fix, in place, each cue ``cue_frames`` can only show late or as a flash (a cue after a cut, a run of fast
    phrases, the end of the edit): merge it into the cue before when that fits ``wrap`` rows, else move the boundary
    between the two to the latest word that can be shown, else (phrases a frame or two apart) merge it whatever the
    rows. Each step merges two cues or moves the first problem later, so the loop ends."""
    for _ in range(4 * len(out) + 8):
        k = _violation(out, r, runtime)
        if k is None or len(out) < 2:
            return
        k = max(k, 1)
        u = out[k - 1] + out[k]
        if fits(u, max_chars, wrap):
            out[k - 1 : k + 1] = [u]
            continue
        for j in range(len(out[k - 1]) - 1, 0, -1):  # the later cue starts a word earlier each time
            a, b = u[:j], u[j:]
            if fits(a, max_chars, wrap) and fits(b, max_chars, wrap):
                trial = out[: k - 1] + [a, b] + out[k + 1 :]
                v = _violation(trial, r, runtime)
                if v is None or v > k:
                    out[:] = trial
                    break
        else:
            out[k - 1 : k + 1] = [u]
    while len(out) > 1 and (k := _violation(out, r, runtime)) is not None:  # bounded above: merge whatever the rows
        k = max(k, 1)
        out[k - 1 : k + 1] = [out[k - 1] + out[k]]


def cue_frames(
    chunks: list[list[list]],
    r: Reading = Reading(),  # noqa: B008
    runtime: float | None = None,
) -> list[tuple[int, int, list[str]]]:
    """``(f0, f1, flags)`` per chunk in output frames of ``r.fps`` (the cue shows on frames f0 .. f1 - 1).

    - ``f0`` is the first word, or ``gap_frames`` after the previous cue when that one runs long; never more than
      ``max_late_s`` after the first word: past that the previous cue gives way (it ends early, flagged ``short`` when
      that takes it under ``min_s``), so lateness never builds up over a run of short phrases or jump cuts.
    - ``f1`` is the latest of last word + hold, ``f0 + min_s`` and ``f0 + chars / max_cps``, capped ``gap_frames``
      before the next cue's first word and at ``f0 + max_s``; a gap under ``chain_s`` closes to ``gap_frames``.
    - With ``runtime`` (the edit's output length) every cue ends by it and starts before it: cues near the end move
      earlier (never later), keeping their gaps.
    - Flags: ``fast`` (the shown reading speed still exceeds ``max_cps``: the speech outruns the limit), ``late`` (starts
      more than a frame after its first word), ``short`` (under ``min_s``: it gave way to the next cue or the end)."""
    fps, g = r.fps, r.gap_frames
    fr = lambda t: round(t * fps)  # noqa: E731
    min_f, max_f = math.ceil(r.min_s * fps - 1e-6), math.floor(r.max_s * fps + 1e-6)
    chain_f, late_f = round(r.chain_s * fps), max(0, math.floor(r.max_late_s * fps + 1e-6))
    rt = math.floor(runtime * fps + 1e-6) if runtime is not None else None
    flash_f = flash_frames(fps)
    floor_f = min(flash_f, max(1, rt)) if rt is not None else flash_f  # an edit shorter than a flash: the whole edit
    fs: list[list[int]] = []
    for i, c in enumerate(chunks):
        w0 = fr(c[0][0])
        if fs:
            p = fs[-1]
            if p[1] + g > w0 + late_f:  # the previous cue would push this one too late: it gives way
                p[1] = max(p[0] + flash_f, w0 + late_f - g)  # starts are >= g + flash_f apart (fit_reading): the cap holds
            f0 = max(w0, p[1] + g)
        else:
            f0 = w0
        f1 = max(fr(c[-1][1] + r.hold_s), f0 + _need_f(len(_txt(c)), r))
        if i + 1 < len(chunks):
            limit = fr(chunks[i + 1][0][0]) - g
            if limit - f1 < chain_f:  # close a small gap (chain), or stop before the next cue
                f1 = limit
        fs.append([f0, max(min(f1, f0 + max_f), f0 + min_f)])
    if rt is not None:  # end by the runtime: walk back, moving cues earlier and keeping the gaps
        nxt = rt + g
        for p in reversed(fs):
            p[1] = min(p[1], nxt - g)
            p[0] = max(0, min(p[0], p[1] - floor_f))
            p[1] = max(p[1], p[0] + 1)
            nxt = p[0]
    out = []
    for (f0, f1), c in zip(fs, chunks):
        chars, w0 = len(_txt(c)), fr(c[0][0])
        flags = (["late"] if f0 > w0 + 1 else []) + (["fast"] if chars * fps / (f1 - f0) > r.max_cps + 1e-9 else [])
        out.append((f0, f1, flags + (["short"] if f1 - f0 < min_f else [])))
    return out


def cue_times(
    chunks: list[list[list]],
    r: Reading = Reading(),  # noqa: B008
    runtime: float | None = None,
) -> list[tuple[float, float, list[str]]]:
    """``(t0, t1, flags)`` per chunk in output seconds (millisecond-rounded frame edges of ``cue_frames``)."""
    return [(round(f0 / r.fps, 3), round(f1 / r.fps, 3), fl) for f0, f1, fl in cue_frames(chunks, r, runtime)]


def cue_records(
    chunks: list[list[list]],
    src_idx: list[int],
    max_chars: int,
    lines: int,
    rules: Reading = Reading(),  # noqa: B008
    runtime: float | None = None,
    spans: list[tuple] | None = None,
) -> list[dict]:
    """One record per cue for ``captions.json``: output ``t0``/``t1``, the shown ``text`` (rows joined by a newline),
    ``word_t0`` (the first word's output start, for qa's lateness check) and ``w0``/``w1``, the first and last source
    word (``words.json`` ``i``), which the review pack anchors on; ``flags`` (``fast``, ``late``, ``short``) when a
    reading rule could not be met. ``spans`` (from ``apply_overrides``) gives each chunk its source words when
    overrides changed the chunks."""
    spans = spans if spans is not None else chunk_spans(chunks, src_idx)
    out = []
    for c, (t0, t1, flags), (w0, w1) in zip(chunks, cue_times(chunks, rules, runtime), spans):
        rows = split_lines(c, int(max_chars), int(lines))
        rec = {
            "t0": t0,
            "t1": t1,
            "text": "\n".join(" ".join(x[2] for x in ln) for ln in rows),
            "word_t0": c[0][0],
            "w0": w0,
            "w1": w1,
        }
        if flags:
            rec["flags"] = flags
        out.append(rec)
    return out


def chunk_spans(chunks: list[list[list]], src_idx: list[int]) -> list[tuple[int | None, int | None]]:
    """``(w0, w1)`` per chunk: the first and last source word (``words.json`` ``i``) behind it."""
    out, k = [], 0
    for c in chunks:
        out.append((src_idx[k] if k < len(src_idx) else None, src_idx[k + len(c) - 1] if k + len(c) - 1 < len(src_idx) else None))
        k += len(c)
    return out


def clean_caption_chunks(
    chunks: list[list[list]],
    src_idx: list[int],
    words: list[dict],
    *,
    lang: str = "en",
    overrides: list[dict] | None = None,
    cuts: Sequence[float] = (),
) -> tuple[list[list[list]], list[tuple[int | None, int | None]]]:
    """Conservatively collapse English function-word stutters, retaining each cue's original source span.

    The two tokens must be adjacent in the source and in one cue and sentence, punctuation-free, at most 0.3 seconds
    apart and separated by no edit cut. Only :data:`CLEAN_REPEAT_WORDS` may collapse. Other words and languages stay
    verbatim, as does a cue protected by an explicit caption text override.
    """
    spans = chunk_spans(chunks, src_idx)
    from ..review_pack import ms  # noqa: PLC0415

    by_i = {int(w.get("i", k)): w for k, w in enumerate(words)}
    override_starts = {ms(float(o["t"])) for o in overrides or [] if o.get("text") is not None}
    english = (lang or "").split("-")[0].lower() == "en"
    out: list[list[list]] = []
    at = 0
    for chunk, span in zip(chunks, spans):
        indices = src_idx[at : at + len(chunk)]
        at += len(chunk)
        protected = span[0] in by_i and ms(float(by_i[span[0]]["t0"])) in override_starts
        cleaned: list[list] = []
        previous: list | None = None
        previous_i: int | None = None
        for token, source_i in zip(chunk, indices):
            n = trims_mod.norm(token[2])
            repeated = (
                english
                and not protected
                and previous is not None
                and previous_i is not None
                and source_i == previous_i + 1
                and n in CLEAN_REPEAT_WORDS
                and n == trims_mod.norm(previous[2])
                and not (_has_punctuation(previous[2]) or _has_punctuation(token[2]))
                and token[0] - previous[1] <= CLEAN_REPEAT_MAX_GAP + EPS_T
                and not any((previous[0] + previous[1]) / 2 < cut <= (token[0] + token[1]) / 2 for cut in cuts)
            )
            if repeated:
                cleaned[-1] = token
                previous = token
                previous_i = source_i
                continue
            cleaned.append(token)
            if _ends_sentence(token[2]) or not n or _has_punctuation(token[2]):
                previous = None
                previous_i = None
            else:
                previous = token
                previous_i = source_i
        out.append(cleaned)
    return out, spans


def apply_overrides(
    chunks: list[list[list]],
    src_idx: list[int],
    words: list[dict],
    overrides: list[dict],
    legacy_src_idx: list[int] | None = None,
    spans: list[tuple] | None = None,
    legacy_spans: list[tuple] | None = None,
) -> tuple[list[list[list]], list[tuple]]:
    """edits.json ``captions`` (``{t, text?, hide?}``) applied to the chunks. An override matches the cue whose first
    source word starts at take time ``t`` (to the millisecond, as the review pack's caption ``src``). ``hide`` drops
    the cue; ``text`` replaces its words, spread evenly over the cue's span when the word count differs, so the ASS,
    SRT/VTT, the lint and the cue list agree. The cue keeps its source span (``w0``/``w1``): its review-pack id
    stays, its rev changes. ``legacy_src_idx`` accepts overrides saved before trimmed words were removed from source
    ranges; the corrected anchor always wins. Returns the chunks and their spans (for ``cue_records``)."""
    spans = spans if spans is not None else chunk_spans(chunks, src_idx)
    if not overrides:
        return chunks, spans
    from ..review_pack import ms  # noqa: PLC0415

    start = {int(w.get("i", k)): ms(float(w["t0"])) for k, w in enumerate(words)}
    by_t = {ms(float(o["t"])): o for o in overrides}
    legacy_spans = (
        legacy_spans
        if legacy_spans is not None
        else chunk_spans(chunks, legacy_src_idx)
        if legacy_src_idx is not None
        else [(None, None)] * len(chunks)
    )
    corrected_t = {start[sp[0]] for sp in spans if sp[0] in start}
    out_c, out_s = [], []
    for c, sp, old_sp in zip(chunks, spans, legacy_spans):
        o = by_t.get(start.get(sp[0])) if sp[0] is not None else None
        old_t = start.get(old_sp[0]) if old_sp[0] is not None else None
        if o is None and old_t not in corrected_t:
            o = by_t.get(old_t)
        if o is not None and o.get("hide"):
            continue
        if o is not None and o.get("text"):
            toks = str(o["text"]).split()
            if len(toks) == len(c):
                c = [[w[0], w[1], tok] for w, tok in zip(c, toks)]
            else:
                a, b = float(c[0][0]), float(c[-1][1])
                d = (b - a) / len(toks)
                c = [
                    [round(a + i * d, 3), round(a + (i + 1) * d, 3) if i + 1 < len(toks) else b, tok]
                    for i, tok in enumerate(toks)
                ]
        out_c.append(c)
        out_s.append(sp)
    return out_c, out_s


def chunk_words(
    words: list[list],
    max_chars: int = 32,
    lines: int = 1,
    rules: Reading = Reading(),  # noqa: B008
    cuts: Sequence[float] = (),
    runtime: float | None = None,
) -> list[list[list]]:
    """Readable chunks of output words: phrase rules (no row longer than ``max_chars`` unless it is one word), then the
    reading rules (``fit_reading``; ``cuts`` are the output times of the joins between pieces, ``runtime`` the edit's
    output length)."""
    lim = max_chars * lines
    txt = lambda c: " ".join(x[2] for x in c)
    # a pause across a cut is the editor's, not the speaker's: it ends a phrase only past MERGE_GAP (a silence left in
    # the edit), so trimming a tight cut by a frame cannot regroup the rest of the sentence (review-pack caption ids)
    cut_between = lambda a, b: any((a[0] + a[1]) / 2 < c <= (b[0] + b[1]) / 2 for c in cuts)  # noqa: E731
    ok = lambda c: fits(c, max_chars, lines)  # noqa: E731
    chunks: list[list[list]] = []
    cur: list[list] = []
    for i, w in enumerate(words):
        nxt = words[i + 1] if i + 1 < len(words) else None
        cur.append(w)
        t = txt(cur)
        brk = (
            nxt is None
            or re.search(r"[.?!;:]$", w[2])
            or (nxt[0] - w[1] > (MERGE_GAP if cut_between(w, nxt) else rules.pause_s) + EPS_T)
            or (w[2].endswith(",") and len(t) >= 12)
        )
        if not brk and nxt and (len(t + " " + nxt[2]) > lim or not ok(cur + [nxt])):
            brk = True
        if brk:
            carry = []
            while len(cur) > 1 and bare(cur[-1][2]) in STOP and not re.search(r"[.?!;:]$", cur[-1][2]) and nxt is not None:
                carry.insert(0, cur.pop())
            chunks.append(cur)
            cur = carry
    if cur:
        chunks.append(cur)
    k = 0
    while k < len(chunks):  # weak chunks ("And", "I have") join a neighbour when it still fits
        c = chunks[k]
        t = txt(c)
        weak = all(bare(x[2]) in STOP for x in c) or len(t) < 9
        if (
            weak
            and not re.search(r"[.?!]$", c[-1][2])
            and k + 1 < len(chunks)
            and ok(c + chunks[k + 1])
            and chunks[k + 1][0][0] - c[-1][1] < 1.2
        ):
            chunks[k + 1] = c + chunks[k + 1]
            chunks.pop(k)
            continue
        if weak and k > 0 and not re.search(r"[.?!]$", chunks[k - 1][-1][2]) and ok(chunks[k - 1] + c):
            chunks[k - 1] += c
            chunks.pop(k)
            continue
        k += 1
    for k in range(len(chunks) - 1):  # hard rule: never end on a function word
        while len(chunks[k]) > 1 and bare(chunks[k][-1][2]) in STOP and not re.search(r"[.?!]$", chunks[k][-1][2]):
            chunks[k + 1].insert(0, chunks[k].pop())
    chunks = [c for c in chunks if c]
    out = []
    for c in chunks:  # re-split anything that grew past the lines, at the best non-function-word point
        while not ok(c):
            fit = [j for j in range(1, len(c)) if ok(c[:j])]
            good = [j for j in fit if bare(c[j - 1][2]) not in STOP] or fit or [1]
            j = max(good, key=lambda j: (bool(re.search(r"[,;:]$", c[j - 1][2])), j))
            out.append(c[:j])
            c = c[j:]
        out.append(c)
    return fit_reading(out, max_chars, lines, rules, cuts, runtime)


def split_lines(c: list[list], max_chars: int, lines: int) -> list[list[list]]:
    """Rows of a chunk: one, or (``lines`` = 2) the balanced split that keeps both rows within ``max_chars``, never
    ending the first row on a function word when another split fits. A chunk that fits no such layout (only a forced
    merge, ``fit_reading``) wraps onto the fewest extra balanced rows that keep every row within ``max_chars``."""
    ok = lambda rs: all(len(_txt(r)) <= max_chars or len(r) == 1 for r in rs)  # noqa: E731  (a lone long word is kept)
    rows = _split_rows(c, max_chars, lines)
    if len(c) < 2 or ok(rows):
        return rows
    for n in range(max(lines, 1) + 1, len(c) + 1):
        wrapped = _balanced_rows(c, n)
        if ok(wrapped):
            return wrapped
    return rows


def _balanced_rows(c: list[list], n: int) -> list[list[list]]:
    """``c`` in ``n`` contiguous rows with the shortest longest row (dynamic programming over the split points)."""
    L = [len(x[2]) for x in c]
    width = lambda i, j: sum(L[i:j]) + (j - i - 1)  # noqa: E731
    best: dict[tuple[int, int], tuple[int, list[int]]] = {}

    def go(i: int, k: int) -> tuple[int, list[int]]:  # rows for c[i:] in k rows
        if (i, k) in best:
            return best[(i, k)]
        if k == 1:
            res = (width(i, len(c)), [])
        else:
            res = min(((max(width(i, j), go(j, k - 1)[0]), [j, *go(j, k - 1)[1]]) for j in range(i + 1, len(c) - k + 2)))
        best[(i, k)] = res
        return res

    cuts = [0, *go(0, n)[1], len(c)]
    return [c[a:b] for a, b in zip(cuts, cuts[1:])]


def _split_rows(c: list[list], max_chars: int, lines: int) -> list[list[list]]:
    if lines < 2 or len(" ".join(x[2] for x in c)) <= max_chars or len(c) < 2:
        return [c]
    best = None
    for k in range(1, len(c)):
        a, b = len(" ".join(x[2] for x in c[:k])), len(" ".join(x[2] for x in c[k:]))
        key = (max(a, b) > max_chars, bare(c[k - 1][2]) in STOP, max(a, b))
        if best is None or key < best[0]:
            best = (key, k)
    k = best[1] if best else len(c) // 2
    return [c[:k], c[k:]]


def cue_end(chunks: list[list[list]], i: int, rules: Reading = Reading()) -> float:  # noqa: B008
    """The end of cue ``i`` under the reading rules (``cue_times``)."""
    return cue_times(chunks, rules)[i][1]


def _color(hexs: str, alpha: int = 0) -> pysubs2.Color:
    h = hexs.lstrip("#")
    return pysubs2.Color(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha)


def build_emphasis_subs(
    cards: list[dict], ctx_cfg: dict, W: int, H: int, placed: list[dict] | None = None, cx: int | None = None
) -> pysubs2.SSAFile:
    """Opaque-backed lower-third emphasis cards. Bundled OFL Inter Bold is the heavy squared fallback; a configured
    brand font takes precedence. Exactly one word receives the brand accent.
    With ``emphasis_build`` each word starts a new cumulative state at that edited word's start time."""
    C, B = ctx_cfg["captions"], ctx_cfg["brand"]
    subs = pysubs2.SSAFile()
    subs.info.update({"PlayResX": str(W), "PlayResY": str(H), "WrapStyle": "2", "ScaledBorderAndShadow": "yes"})
    fs = max(22, int(round(H * max(0.065, float(C.get("emphasis_size", max(0.065, float(C.get("size", 0.05)) * 1.35)))))))
    st = pysubs2.SSAStyle(
        fontname=B.get("font") or "Inter",
        fontsize=fs,
        primarycolor=_color(B.get("text_color") or "#FFFFFF"),
        outlinecolor=_color(B.get("outline_color") or "#101010"),
        backcolor=_color("#101010"),
        bold=True,
        borderstyle=3,
        outline=max(4.0, round(fs * 0.20, 1)),
        shadow=0,
        alignment=pysubs2.Alignment.BOTTOM_CENTER,
        marginl=0,
        marginr=0,
        marginv=0,
    )
    subs.styles["Emphasis"] = st
    default_y = float(C.get("emphasis_position", min(float(C.get("position", 0.915)), 0.86)))

    def pos(k: int) -> str:
        baseline = float(placed[k]["baseline"]) if placed else default_y
        x = int(W * float(placed[k].get("cx", 0.5))) if placed and cx is None else W // 2 if cx is None else cx
        return f"{{\\an2\\pos({x},{int(H * baseline)})\\blur{max(1.0, round(fs * 0.045, 1))}}}"

    ass_c = lambda h: f"&H00{h[4:6]}{h[2:4]}{h[0:2]}&"  # noqa: E731  (ASS colours are BGR)
    accent = ass_c((B.get("accent_color") or EMPHASIS_ACCENT).lstrip("#"))
    text = ass_c((B.get("text_color") or "#FFFFFF").lstrip("#"))
    esc = lambda s: str(s).replace("{", "(").replace("}", ")").replace("\\", "/")  # noqa: E731

    def shown(card: dict, n: int) -> str:
        parts = []
        accent_i = max(0, min(len(card["words"]) - 1, int(card.get("accent_i", 0))))
        for i, w in enumerate(card["words"][:n]):
            word = esc(str(w[2]).upper())
            parts.append(f"{{\\1c{accent}}}{word}{{\\1c{text}}}" if i == accent_i else word)
        return " ".join(parts)

    for k, card in enumerate(cards):
        ws = card["words"]
        if not ws:
            continue
        if not C.get("emphasis_build", False):
            subs.append(
                pysubs2.SSAEvent(
                    start=round(float(card["t0"]) * 1000),
                    end=round(float(card["t1"]) * 1000),
                    style="Emphasis",
                    text=pos(k) + "{\\fad(100,100)}" + shown(card, len(ws)),
                )
            )
            continue
        for i, w in enumerate(ws):
            start = float(card["t0"]) if i == 0 else float(w[0])
            end = float(ws[i + 1][0]) if i + 1 < len(ws) else float(card["t1"])
            if end <= start:
                continue
            subs.append(
                pysubs2.SSAEvent(
                    start=round(start * 1000),
                    end=round(end * 1000),
                    style="Emphasis",
                    text=pos(k)
                    + (
                        "{\\fad(100,100)}"
                        if len(ws) == 1
                        else "{\\fad(100,0)}"
                        if i == 0
                        else "{\\fad(0,100)}"
                        if i == len(ws) - 1
                        else ""
                    )
                    + shown(card, i + 1),
                )
            )
    return subs


def build_subs(
    chunks: list[list[list]],
    ctx_cfg: dict,
    W: int,
    H: int,
    placed: list[dict] | None = None,
    rules: Reading | None = None,
    runtime: float | None = None,
    cx: int | None = None,
) -> pysubs2.SSAFile:
    """ASS for the chunks. ``placed`` (one dict per chunk from ``captions_place.place_cues``) gives each cue its own
    baseline and style (``halo`` = wide soft dark glow); without it every cue sits at ``captions.position``. Cue times
    follow ``rules`` (default: the ``[captions]`` keys at 30 fps). The clean style fades a cue in only at the start of a
    chained block and out only at its end: back-to-back cues cut, they never dip. Event edges sit on output frames
    (``frame_ms``), so the gap libass shows between cues is exactly the frames ``cue_frames`` planned. ``cx`` centres the
    block elsewhere than the middle (a Short keeps it clear of the right-hand platform buttons)."""
    C, B = ctx_cfg["captions"], ctx_cfg["brand"]
    rules = rules or reading_rules(C)
    frs = cue_frames(chunks, rules, runtime)
    touch = [frs[k + 1][0] - frs[k][1] <= rules.gap_frames for k in range(len(frs) - 1)]
    ms = lambda f: frame_ms(f, rules.fps)  # noqa: E731
    subs = pysubs2.SSAFile()
    subs.info.update({"PlayResX": str(W), "PlayResY": str(H), "WrapStyle": "2", "ScaledBorderAndShadow": "yes"})
    fs = int(round(H * C["size"]))
    box = float(C.get("box", 0.0) or 0.0)  # translucent box opacity (0 = none: a soft outline and shadow instead)
    st = pysubs2.SSAStyle(
        fontname=B.get("font") or "DejaVu Sans",
        fontsize=fs,
        primarycolor=_color(B.get("text_color") or "#FFFFFF"),
        outlinecolor=_color(B.get("outline_color") or "#101010", 0x40),
        backcolor=_color("#000000", 0x70),  # the drop shadow: half-transparent black, softened by the blur below
        bold=bool(C.get("bold", False)),  # the whole line: the highlight style stays colour-only (no reflow)
        outline=round(fs * C["outline"], 1),
        shadow=round(fs * float(C.get("shadow", 0.025)), 1),
        alignment=pysubs2.Alignment.BOTTOM_CENTER,
        marginl=0,
        marginr=0,
        marginv=0,
    )
    if box > 0:  # libass BorderStyle 3: the outline colour fills a box around each line; ``outline`` pads it
        st.borderstyle = 3
        st.outlinecolor = _color(B.get("outline_color") or "#101010", round(255 * (1 - min(box, 1.0))))
        st.outline = round(fs * BOX_PAD, 1)
        st.shadow = 0
    subs.styles["Cap"] = st
    halo = st.copy()
    if box <= 0:  # a bright background: a wide soft dark glow (a box already carries its own backdrop)
        halo.outline = round(fs * HALO_OUTLINE, 1)
        halo.shadow = 0
        halo.outlinecolor = _color(B.get("outline_color") or "#101010", 0x50)
    subs.styles["CapHalo"] = halo
    blur = f"\\blur{round(fs * HALO_BLUR, 1)}" if box <= 0 else ""
    soft = f"\\blur{round(fs * SOFT_BLUR, 1)}" if box <= 0 else ""  # a soft edge on the outline and shadow, not a sticker

    def at(ci: int) -> tuple[str, str]:
        p = placed[ci] if placed else None
        y = int(H * (p["baseline"] if p else C["position"]))
        glow = bool(p) and p.get("style") == "halo"
        x = round(W * float(p["cx"])) if p and p.get("cx", 0.5) != 0.5 else (W // 2 if cx is None else cx)
        return f"{{\\an2\\pos({x},{y}){blur if glow else soft}}}", "CapHalo" if glow else "Cap"

    ass_c = lambda h: f"&H00{h[4:6]}{h[2:4]}{h[0:2]}&"  # noqa: E731  (ASS colours are BGR)
    acc_ass = ass_c((B.get("accent_color") or "#FFFFFF").lstrip("#"))
    txt_ass = ass_c((B.get("text_color") or "#FFFFFF").lstrip("#"))
    esc = lambda s: s.replace("{", "(").replace("}", ")").replace("\\", "/")
    for ci, c in enumerate(chunks):
        wrap = (placed[ci].get("wrap") if placed else None) or C["max_chars"]  # a cue narrowed beside a B-roll card
        lines = split_lines(c, wrap, C["lines"])
        f0, f1 = frs[ci][0], frs[ci][1]
        pos, sty = at(ci)
        if C["style"] == "clean":
            text = "\\N".join(esc(" ".join(x[2] for x in ln)) for ln in lines)
            fin = 0 if ci > 0 and touch[ci - 1] else 80
            fout = 0 if ci < len(touch) and touch[ci] else 80
            fad = f"{{\\fad({fin},{fout})}}" if fin or fout else ""
            subs.append(pysubs2.SSAEvent(start=ms(f0), end=ms(f1), style=sty, text=pos + fad + text))
            continue
        flat = [w for ln in lines for w in ln]
        at_f = lambda t: min(max(round(t * rules.fps), f0), f1)  # noqa: E731,B023  (word edges inside the cue's frames)
        for i, w in enumerate(flat):  # word states inside the cue (a late cue starts after its first words)
            s0 = f0 if i == 0 else at_f(w[0])
            s1 = at_f(flat[i + 1][0]) if i + 1 < len(flat) else f1
            if s1 <= s0:
                continue
            parts, k = [], 0
            for ln in lines:
                seg = []
                for x in ln:
                    # colour only, same weight: a bold active word is wider and reflows the centred line (jitter)
                    seg.append(f"{{\\1c{acc_ass}}}{esc(x[2])}{{\\1c{txt_ass}}}" if k == i else esc(x[2]))
                    k += 1
                parts.append(" ".join(seg))
            subs.append(pysubs2.SSAEvent(start=ms(s0), end=ms(s1), style=sty, text=pos + "\\N".join(parts)))
    return subs


def caption_cfg(ctx: Ctx, W: int, H: int, overrides: dict | None = None) -> dict:
    C = ctx.profile.section("captions") | (overrides or {})
    for plat in ctx.profile.platforms.values():  # vertical platforms: keep captions above the UI safe zone
        sb = plat.get("safe_bottom_px")
        if sb and H > W:
            limit = 1 - sb / 1920
            C["position"] = min(C["position"], limit)
            C["candidates"] = [min(c, limit) for c in C.get("candidates") or []]  # alternatives stay in the safe zone too
    return {"captions": C, "brand": ctx.profile.section("brand_values")}


PROBE_FPS = 2.0  # the busy-UI / brightness probe samples the base picture at this rate
PROBE_WIDTH = 320


def _inputs(ctx: Ctx) -> list[Path]:
    other_overlays = [p for p in overlays_mod.files(ctx) if p.stem != "captions"]  # never key a stage on its own output
    paths = [
        ctx.w("edl.json"),
        ctx.w("words.json"),
        ctx.w("transcribe.json"),
        ctx.w("ingest.json"),
        ctx.w("analysis.json"),
        *other_overlays,
    ]
    paths += moves_input(ctx)  # faces move with the camera moves (only when one is placed)
    paths += broll_input(ctx)  # the A-roll face is off screen under a B-roll span (only when one is placed)
    paths += layout_input(ctx)  # inside a face beat the camera face is the face to keep clear of
    paths.append(_caption_edits(ctx))  # caption overrides only: other edits reach captions through the EDL
    try:
        main = json.loads(ctx.w("ingest.json").read_text()).get("main")
    except (OSError, ValueError):
        main = None
    if ctx.p("captions.mode", "running") == "emphasis":
        paths += [p for p in (ctx.w("plan.json"), ctx.w("salience.json")) if p.exists()]
    return paths + ([Path(main)] if main and Path(main).is_file() else [])


def _caption_edits(ctx: Ctx) -> Path:
    """``work/edits_captions.json``: the caption overrides of the take's edits.json (``captions``) alone, rewritten
    only when they change, so the captions key follows them and not every other edit (a cut reaches captions through
    the EDL already)."""
    p = ctx.w("edits_captions.json")
    want = {"schema": schema_id("edits_captions"), "captions": ctx.edits().get("captions") or []}
    try:
        same = json.loads(p.read_text()) == want
    except (OSError, ValueError):
        same = False
    if not same:
        write_artifact(p, "edits_captions", want)
    return p


def broll_hidden(spans: list[dict], fps: float | None = None) -> list[tuple[float, float]]:
    """Output intervals where a B-roll span hides the A-roll: its opaque part, inside the crossfades (``fade``), since
    the face still shows through a fade. With ``fps`` (and the span's frames): the opaque frames of
    ``rushes.broll.opaque_frames``, the same rule moves and bokeh use."""
    from ..broll import opaque_frames  # noqa: PLC0415

    out = []
    for b in spans:
        if fps and "f0" in b:
            ab = opaque_frames(b, fps)
            if ab:
                out.append((ab[0] / fps, ab[1] / fps))
            continue
        fade = float(b.get("fade") or 0.0)
        a, z = float(b["out0"]) + fade, float(b["out1"]) - fade
        if z > a:
            out.append((a, z))
    return out


def face_beats(doc: dict | None) -> list[tuple[float, float]]:
    """Output intervals of the face beats in a layout.json document (the main picture is off screen there)."""
    return [(float(a["out0"]), float(a["out1"])) for a in (doc or {}).get("appearances") or []]


def beat_faces(analysis: dict | None, pieces: list, doc: dict | None) -> list[dict]:
    """The camera's face samples inside the face beats, as the full-frame face shows them (through the layout crop)."""
    beats = face_beats(doc)
    crop, size = (doc or {}).get("crop"), (doc or {}).get("cam_size")
    if not beats or not crop or not size:
        return []
    cx, cy, cw, ch = (float(v) for v in crop)
    sw, sh = (float(v) for v in size)
    out = []
    for s in faces_in_output(analysis, pieces, role="cam")["samples"]:
        if not any(a <= s["t"] < b for a, b in beats):
            continue
        x, y, w, h = s["box"][:4]
        x0, y0 = (x * sw - cx) / cw, (y * sh - cy) / ch
        x1, y1 = ((x + w) * sw - cx) / cw, ((y + h) * sh - cy) / ch
        x0, y0, x1, y1 = (min(1.0, max(0.0, v)) for v in (x0, y0, x1, y1))
        if x1 > x0 and y1 > y0:
            out.append({"t": s["t"], "box": [x0, y0, x1 - x0, y1 - y0]})
    return out


def layout_faces(
    analysis: dict | None,
    pieces: list,
    doc: dict | None,
    *,
    segs: list | None = None,
    hidden: list[tuple[float, float]] | None = None,
) -> dict:
    """Visible output-time faces, replacing the hidden main-rush track with the camera track during layout beats."""
    beats = face_beats(doc)
    faces = faces_in_output(analysis, pieces, segs=segs, hidden=[*(hidden or []), *beats])
    if beats:
        faces["samples"] = sorted(faces["samples"] + beat_faces(analysis, pieces, doc), key=lambda x: x["t"])
    return faces


def faces_in_output(
    analysis: dict | None, pieces: list, role: str = "main", segs: list | None = None, hidden: list | None = None
) -> dict:
    """The face track of one rush in output time: ``{"samples": [{"t", "box"}]}`` for the kept pieces (boxes normalised).
    ``segs``: the camera moves of the main picture; each box is where the moved frame shows it (``moved_box``).
    ``hidden``: output intervals ``(out0, out1)`` where the rush is off screen (B-roll spans): no face there (the
    speaker's card over a span is an overlay, avoided as one)."""
    track = (((analysis or {}).get("rushes") or {}).get(role) or {}).get("faces") or []
    out = []
    for p in pieces:
        rate = p.frames / max(1e-9, p.out1 - p.out0)
        for s in track:
            if s.get("box") and p.src0 <= s["t"] < p.src1:
                box = s["box"][:4]
                if segs:
                    box = moved_box(box, segs, p.f0 + int(round((s["t"] - p.src0) * rate)))
                    if box is None:
                        continue
                t = round(p.out0 + s["t"] - p.src0, 4)
                if any(a <= t < b for a, b in hidden or []):
                    continue
                out.append({"t": t, "box": box})
    return {"samples": sorted(out, key=lambda x: x["t"])}


def _probe(ctx: Ctx, cues: list[dict], pieces: list):  # noqa: ANN202
    """``activity`` over the base picture (busy UI and brightness behind each cue) or None without a picture."""
    from ..engines.face import decode  # noqa: PLC0415
    from ..media import probe, video_stream  # noqa: PLC0415

    try:
        ing = read_artifact(ctx.w("ingest.json"), "ingest")
        rush = Path(ing["main"])
        offset = float((ing.get("offsets") or {}).get("main", 0.0) or 0.0)
        if video_stream(probe(rush)) is None:
            return None
        to_rush = lambda t: None if (tk := to_take(pieces, t)) is None else tk + offset  # noqa: E731
        want = {int(round(r * PROBE_FPS)) for c in cues if (r := to_rush((c["t0"] + c["t1"]) / 2)) is not None}
        frames = {}
        for i, g in enumerate(decode(rush, PROBE_FPS, PROBE_WIDTH, "gray")):
            if i in want:
                frames[i] = g
            if i >= max(want, default=-1):
                break
        return frame_activity(frames, PROBE_FPS, to_rush) if frames else None
    except (RushesError, OSError, ValueError, KeyError) as e:
        log(f"captions: no picture probe ({e}); placement uses faces and overlays only")
        return None


def _plain_tracks(ctx: Ctx, cues: list[dict], C: dict) -> None:
    """Sparse emphasis cues (or none) as the optional platform subtitle tracks."""
    if not cues:
        ctx.o("captions.srt").unlink(missing_ok=True)
        ctx.o("captions.vtt").unlink(missing_ok=True)
        return
    plain = pysubs2.SSAFile()
    for c in cues:
        plain.append(pysubs2.SSAEvent(start=round(float(c["t0"]) * 1000), end=round(float(c["t1"]) * 1000), text=str(c["text"])))
    for key, name, fmt in (("srt", "captions.srt", None), ("vtt", "captions.vtt", "vtt")):
        p = ctx.o(name)
        if C.get(key, True):
            plain.save(str(p), **({"format_": fmt} if fmt else {}))
        else:
            p.unlink(missing_ok=True)


def _empty_captions(ctx: Ctx, C: dict) -> None:
    subs = pysubs2.SSAFile()
    subs.save(str(ctx.w("captions.ass")))
    _plain_tracks(ctx, [], C)
    write_artifact(
        ctx.w("captions.json"),
        "captions",
        {
            "mode": "off",
            "chunks": 0,
            "lint": [],
            "ends_on_function_word": 0,
            "max_line": 0,
            "cues": [],
            "fast": 0,
            "late": 0,
            "short": 0,
            "placement": {"mode": "off", "lifted": 0, "halo": 0, "no_luma_probe": 0, "warnings": [], "cues": []},
        },
    )
    log("captions: off (captions.mode = off)")


def _salience_reasons(ctx: Ctx) -> list[dict | str]:
    """Terms and cues from the plan stage's salience artifact, with legacy loose-list shapes accepted."""
    p = ctx.w("salience.json")
    if not p.exists():
        return []
    try:
        doc = json.loads(p.read_text())
    except (OSError, ValueError):
        return []
    if isinstance(doc, list):
        return doc
    for key in ("sentences", "reasons", "terms", "items", "salience"):
        if isinstance(doc.get(key), list):
            return doc[key]
    return []


def _emphasis_captions(
    ctx: Ctx,
    C: dict,
    cfg: dict,
    ow: list[list],
    words: list[dict],
    src_idx: list[int],
    runtime: float,
    W: int,
    H: int,
    pieces: list,
    ingest_exists: bool,
) -> None:
    plan = {}
    try:
        plan = read_artifact(ctx.w("plan.json"), "plan")
    except (OSError, ValueError, RushesError):
        pass
    terms = [*(plan.get("keywords") or []), *(str(plan.get("topic") or "").split())]
    lint_dropped: list[dict] = []
    candidates = emphasis_candidates(ow, terms, _salience_reasons(ctx), lint_dropped)
    for c in candidates:
        c["w0"] = src_idx[int(c["i0"])] if int(c["i0"]) < len(src_idx) else None
        c["w1"] = src_idx[int(c["i1"])] if int(c["i1"]) < len(src_idx) else None
    lay = load_layout(ctx)
    blockers = overlays_mod.load(ctx) + [
        {"owner": "layout", "kind": "face", "layer": "base", "out0": out0, "out1": out1} for out0, out1 in face_beats(lay)
    ]
    cards = select_emphasis(
        candidates,
        runtime,
        blockers,
        max_per_min=float(C.get("emphasis_max_per_min", 2.0)),
        min_gap_s=float(C.get("emphasis_min_gap", 20.0)),
        allow_cards=bool(C.get("emphasis_overlays", False)),
    )
    cards = apply_emphasis_vetoes(cards, words, ctx.edits().get("captions") or [])

    baseline = float(C.get("emphasis_position", min(float(C.get("position", 0.915)), 0.86)))
    box_cfg = C | {
        "size": max(22 / H, 0.065, float(C.get("emphasis_size", max(0.065, float(C.get("size", 0.05)) * 1.35)))),
        "bold": True,
        "box": 1.0,
        "outline": 0.20,
        "shadow": 0.0,
        "position": baseline,
        "candidates": [x for x in (baseline, 0.78, 0.70) if 0.66 <= x <= 0.88],
    }
    analysis = read_artifact(ctx.w("analysis.json"), "analysis") if ctx.w("analysis.json").exists() else None
    auto = C.get("place", "auto") == "auto"
    activity = _probe(ctx, cards, pieces) if auto and ingest_exists and cards else None
    hidden = broll_hidden(load_spans(ctx))
    segs = load_segments(ctx)
    placed = (
        place_cues(
            cards,
            layout_faces(analysis, pieces, lay, segs=segs, hidden=hidden),
            overlays_mod.floating(blockers),
            activity,
            box_cfg,
            W,
            H,
        )
        if auto
        else [
            {**c, "baseline": baseline, "style": "plain", "box": cue_box(c, baseline, box_cfg, W, H), "luma": None} for c in cards
        ]
    )
    # Emphasis is a lower-third card, not a mid-screen annotation over the demonstrated UI.
    for k, p in enumerate(placed):
        p["baseline"] = min(0.86, max(0.68, float(p["baseline"])))
        p["box"] = cue_box(cards[k], p["baseline"], box_cfg, W, H, float(p.get("cx", 0.5)))
        active = [
            (float(o["box"]["x"]), float(o["box"]["y"]), float(o["box"]["w"]), float(o["box"]["h"]))
            for o in blockers
            if o.get("box")
            and float(o.get("out0", 0)) < float(cards[k]["t1"])
            and float(cards[k]["t0"]) < float(o.get("out1", 0))
        ]
        if active and any(intersection(p["box"], b) > 1e-9 for b in active):
            # sideways first (still a lower third), then up the frame: a card never sits under the camera card, a
            # chapter strip or a graphic (overlay_captions)
            base0 = float(p["baseline"])
            tries = [(base0, cx_) for cx_ in (0.68, 0.32, 0.76, 0.24)]
            tries += [(b_, cx_) for b_ in (0.6, 0.5, 0.4, 0.3, 0.2) for cx_ in (float(p.get("cx", 0.5)), 0.5, 0.68, 0.32)]
            for b_, cx_ in tries:
                box = cue_box(cards[k], b_, box_cfg, W, H, cx_)
                if not any(intersection(box, b) > 1e-9 for b in active):
                    p.update(cx=cx_, box=box, baseline=b_)
                    p.pop("warning", None)
                    break
    subs = build_emphasis_subs(cards, cfg, W, H, placed)
    subs.save(str(ctx.w("captions.ass")))

    for k, c in enumerate(cards):
        box = placed[k]["box"]
        if ctx.stage:
            overlays_mod.register(
                ctx,
                f"emphasis-{c.get('w0', 'out')}-{k}",
                "emphasis-caption",
                float(c["t0"]),
                float(c["t1"]),
                box,
                None,
                100,
                style="emphasis",
                layer="caption",
            )

    cues = [
        {
            "t0": round(float(c["t0"]), 3),
            "t1": round(float(c["t1"]), 3),
            "text": str(c["text"]),
            "word_t0": float(c["words"][0][0]),
            "words": [list(w) for w in c["words"]],
            "accent_i": int(c.get("accent_i", 0)),
            "w0": c.get("w0"),
            "w1": c.get("w1"),
            "reason": str(c["reason"]),
        }
        for c in cards
    ]
    _plain_tracks(ctx, cues, C)
    probs = lint_captions(
        [(c["t0"], c["t1"], c["text"]) for c in cues],
        int(C["max_chars"]),
        float(C["max_cps"]),
        int(C["lines"]),
        check_cps=False,
    )
    write_artifact(
        ctx.w("captions.json"),
        "captions",
        {
            "mode": "emphasis",
            "chunks": len(cards),
            "lint": probs,
            "ends_on_function_word": 0,
            "max_line": max((len(str(c["text"])) for c in cues), default=0),
            "cues": cues,
            "fast": 0,
            "late": 0,
            "short": 0,
            "placement": {
                "mode": "emphasis",
                "lifted": sum(1 for p in placed if p["baseline"] != baseline),
                "halo": 0,
                "no_luma_probe": sum(1 for p in placed if p.get("luma") is None),
                "warnings": [p["warning"] for p in placed if p.get("warning")],
                "cues": [
                    {
                        "t0": p["t0"],
                        "t1": p["t1"],
                        "baseline": p["baseline"],
                        "cx": p.get("cx", 0.5),
                        "style": "emphasis",
                        "box": list(p["box"]),
                    }
                    | ({"warning": p["warning"]} if p.get("warning") else {})
                    for p in placed
                ],
            },
            "emphasis": {
                "candidate_count": len(candidates),
                "selected_count": len(cards),
                "max_per_min": float(C.get("emphasis_max_per_min", 2.0)),
                "min_gap_s": float(C.get("emphasis_min_gap", 20.0)),
                "build": bool(C.get("emphasis_build", False)),
                "lint_dropped": lint_dropped,
            },
        },
    )
    log(f"captions: emphasis, {len(candidates)} candidates, {len(cards)} cards")


@stage(
    "captions",
    reads=["captions", "transcribe.language", "brand_values", "render.width", "render.height", "platforms"],
    inputs=_inputs,
    outputs=["work/words_out.json", "work/captions.ass"],
    needs=[
        *("work/edl.json", "work/words.json", "work/transcribe.json", "work/ingest.json", "work/analysis.json"),
        *("work/plan.json", "work/salience.json", "work/moves.json", "work/broll.json"),
        *("work/layout.json", "work/overlays/*.json"),
    ],
    writes=["work/captions.json", "work/edits_captions.json", "out/captions.srt", "out/captions.vtt"],
    mem_gb=0.5,
)
def captions(ctx: Ctx) -> None:
    """Output-time words, readable chunks, styled ASS for burn-in (placed clear of faces and overlays), SRT/VTT tracks and a lint report."""
    edl = read_artifact(ctx.w("edl.json"), "edl")
    words = read_artifact(ctx.w("words.json"), "words") if ctx.w("words.json").exists() else []
    trimmed = set(edl.get("trimmed_words") or [])  # one word source for the text and its source indices
    ow = output_words(words, edl["pieces"], trimmed)
    W, H = int(ctx.p("render.width")), int(ctx.p("render.height"))
    cfg = caption_cfg(ctx, W, H)
    C = cfg["captions"]
    ing_ok = ctx.w("ingest.json").exists()
    ing = read_artifact(ctx.w("ingest.json"), "ingest") if ing_ok else None
    fps = output_fps(edl, ing)
    rules = reading_rules(C, fps)
    pieces = from_dicts(edl["pieces"], fps)
    runtime = float(edl.get("runtime") or (pieces[-1].out1 if pieces else 0.0)) or None
    mode = str(C.get("mode", "running"))
    if mode != "running":
        write_artifact(ctx.w("words_out.json"), "words_out", ow)
    if mode == "off":
        _empty_captions(ctx, C)
        return
    if mode == "emphasis":
        _emphasis_captions(
            ctx,
            C,
            cfg,
            ow,
            words,
            source_indices(words, edl["pieces"], trimmed),
            float(runtime or 0.0),
            W,
            H,
            pieces,
            ing_ok,
        )
        return
    chunks = chunk_words(ow, int(C["max_chars"]), int(C["lines"]), rules, [p.out1 for p in pieces[:-1]], runtime)
    src_idx = source_indices(words, edl["pieces"], trimmed)
    legacy_src_idx = source_indices(words, edl["pieces"])
    ov = ctx.edits().get("captions") or []  # edits.json caption overrides (rushes feedback apply writes them)
    spans = chunk_spans(chunks, src_idx)
    legacy_spans = chunk_spans(chunks, legacy_src_idx)
    if C.get("clean_repeats", True):
        transcribe_record = read_artifact(ctx.w("transcribe.json"), "transcribe") if ctx.w("transcribe.json").exists() else {}
        chunks, spans = clean_caption_chunks(
            chunks,
            src_idx,
            words,
            lang=resolved_transcript_language(str(ctx.p("transcribe.language", "en")), transcribe_record),
            overrides=ov,
            cuts=[p.out1 for p in pieces[:-1]],
        )
    write_artifact(ctx.w("words_out.json"), "words_out", [word for chunk in chunks for word in chunk])
    chunks, spans = apply_overrides(
        chunks,
        src_idx,
        words,
        ov,
        legacy_src_idx=legacy_src_idx,
        spans=spans,
        legacy_spans=legacy_spans,
    )
    frs = cue_frames(chunks, rules, runtime)
    times = cue_times(chunks, rules, runtime)
    cue_list = [
        {
            "t0": times[ci][0],
            "t1": times[ci][1],
            "lines": [" ".join(x[2] for x in ln) for ln in split_lines(c, C["max_chars"], C["lines"])],
        }
        for ci, c in enumerate(chunks)
    ]
    analysis = read_artifact(ctx.w("analysis.json"), "analysis") if ctx.w("analysis.json").exists() else None
    ovs = overlays_mod.floating(overlays_mod.load(ctx))  # a B-roll (base layer) is picture, not a box to avoid
    auto = C.get("place", "auto") == "auto"
    activity = _probe(ctx, cue_list, pieces) if auto and ing_ok and cue_list else None
    lay = load_layout(ctx)
    bspans = load_spans(ctx)
    pinned = [(float(b["out0"]), float(b["out1"])) for b in bspans]  # the B-roll is the content: captions stay low
    segs = load_segments(ctx)  # the base picture's camera moves: faces sit where the moved frame shows them
    rewrap = lambda ci, m: [" ".join(x[2] for x in ln) for ln in split_lines(chunks[ci], m, C["lines"])]  # noqa: E731
    faces = layout_faces(analysis, pieces, lay, segs=segs, hidden=broll_hidden(bspans, fps))
    placed = place_cues(cue_list, faces, ovs, activity, C, W, H, pinned=pinned, rewrap=rewrap) if auto else None
    subs = build_subs(chunks, cfg, W, H, placed, rules, runtime)
    subs.save(str(ctx.w("captions.ass")))
    plain = pysubs2.SSAFile()
    for ci, c in enumerate(chunks):
        plain.append(
            pysubs2.SSAEvent(
                start=frame_ms(frs[ci][0], fps),
                end=frame_ms(frs[ci][1], fps),
                text="\\N".join(" ".join(x[2] for x in ln) for ln in split_lines(c, C["max_chars"], C["lines"])),
            )
        )
    off_ms = round(master_offset_s(edl) * 1000)
    if off_ms:  # the master starts with a held lead-in picture: external cue files are in master time
        plain.shift(ms=off_ms)
    if C["srt"]:
        plain.save(str(ctx.o("captions.srt")))
    if C["vtt"]:
        plain.save(str(ctx.o("captions.vtt")), format_="vtt")
    cues = [
        (times[ci][0], times[ci][1], "\n".join(" ".join(x[2] for x in ln) for ln in split_lines(c, C["max_chars"], C["lines"])))
        for ci, c in enumerate(chunks)
    ]
    # reading speed is a timing rule now (fast cues are flagged in the cue records; qa gate caption_timing)
    # a forced merge (``fit_reading``) may wrap onto extra rows by design: its row count is checked against its own layout
    n_lines = int(C["lines"])
    probs = [
        e
        for cue, c in zip(cues, chunks)
        for e in lint_captions(
            [cue],
            int(C["max_chars"]),
            float(C["max_cps"]),
            max(n_lines, cue[2].count("\n") + 1) if not fits(c, int(C["max_chars"]), n_lines) else n_lines,
            check_cps=False,
        )
    ]
    ends = sum(bare(c[-1][2]) in STOP for c in chunks[:-1])
    write_artifact(
        ctx.w("captions.json"),
        "captions",
        {
            "chunks": len(chunks),
            "lint": probs,
            "ends_on_function_word": ends,
            "max_line": max((len(ln) for _, _, t in cues for ln in t.split("\n")), default=0),
            "cues": cue_records(chunks, [], int(C["max_chars"]), int(C["lines"]), rules, runtime, spans=spans),
            "reading": asdict(rules),
            "fast": sum("fast" in f for *_, f in times),
            "late": sum("late" in f for *_, f in times),
            "short": sum("short" in f for *_, f in times),
            "placement": {
                "mode": "auto" if auto else "off",
                "lifted": sum(1 for p in placed or [] if p["baseline"] != float(C["position"])),
                "halo": sum(1 for p in placed or [] if p["style"] == "halo"),
                "no_luma_probe": sum(1 for p in placed or [] if p.get("luma") is None),  # halo could not be decided
                "warnings": [p["warning"] for p in placed or [] if p.get("warning")],
                "cues": [
                    {"t0": p["t0"], "t1": p["t1"], "baseline": p["baseline"], "style": p["style"], "box": list(p["box"])}
                    | ({"cx": p["cx"]} if p.get("cx", 0.5) != 0.5 else {})
                    | ({"wrap": p["wrap"]} if p.get("wrap") else {})
                    | ({"over_broll": True} if p.get("pinned") else {})
                    for p in placed or []
                ],
            },
        },
    )
    n_fast = sum("fast" in f for *_, f in times)
    log(f"captions: {len(ow)} words, {len(chunks)} cues, {len(probs)} lint notes, {n_fast} faster than {rules.max_cps:g} chars/s")
