"""Word-level trims: fillers, immediate repeats and false starts found in the transcript, removed inside sentences.

Rules first, deterministic. ``detect`` finds candidates in the word list, ``annotate`` gives each a stable anchor and
decision id and applies the profile and the edits file's vetoes, ``refine`` places the cut points in the quiet between
words (from an energy envelope, not from the transcript's times, which mark letter onsets), and ``apply`` subtracts the
removed spans from the cut's pieces while keeping every kept piece at least ``min_piece`` long.

Every candidate is a review decision (``work/trims.json``): its anchor is take time in integer milliseconds of the words
it removes (``trim:<rush>:<ms0>-<ms1>``), which is also the review pack's key for it (``rushes review-pack``,
``trim:<at least 10 hex digits of sha256(canonical JSON [rush, ms0, ms1])>``). Either the anchor or the pack id in
``edits.json`` ``keep_trims`` keeps the words.
"""

from __future__ import annotations

import math
import re

import numpy as np

from .decision_id import decision_key, digest, ms

KINDS = ("filler", "repeat", "false_start")
ALIGN_LANGS = ("en",)  # languages the word aligner (rushes.align) has a model for: trims are cut only on aligned times
# ctx.model_notices entry: this run already said why word-level trims stay in (transcribe, so cut does not repeat it)
UNALIGNED_TOLD = "notice:word-trims-unaligned"

# Pure filler sounds per language, letters collapsed ("ummm" -> "um"). Words with meaning ("like", "you know",
# "basically") are not here: a profile adds them with cut.filler_words when a speaker leans on them.
_LEX = {
    "en": {"uh", "um", "uhm", "er", "erm", "ah", "eh", "hm", "m", "mhm", "uhuh"},
    "de": {"äh", "ähm", "öh", "öhm", "ehm", "hm", "m", "eh"},
    "fr": {"euh", "heu", "hum", "hm", "m", "eh"},
    "es": {"eh", "em", "ehm", "hm", "m", "mm"},
    "it": {"eh", "ehm", "em", "hm", "m"},
    "pt": {"hum", "ahn", "hã", "eh", "hm", "m"},
    "nl": {"eh", "ehm", "uh", "uhm", "hm", "m"},
}
# Grammatical doubles that are not stutters ("what it is is", "I had had enough").
_DOUBLES = {"en": {"had", "that", "is", "very", "really", "so", "no", "yes", "bye", "ha", "now", "many", "far", "long", "well"}}
_BREAK = re.compile(r"[,;:\-–—…]$|\.\.\.$")
BREAK_PAUSE = 0.15  # s: a pause this long before a restart counts as a break
TAIL = 0.08  # s kept after a kept word's last letter onset (CTC spike), at least
HEAD = 0.03  # s kept before a kept word's first letter onset, at least


def norm(w: str) -> str:
    """Lower case, letters and apostrophes only."""
    return re.sub(r"[^\w']", "", w.lower()).strip("'")


def _collapse(s: str) -> str:
    return re.sub(r"(.)\1+", r"\1", s)


def is_filler(word: str, lang: str = "en", extra: tuple[str, ...] | list[str] = ()) -> bool:
    n = norm(word)
    if not n:
        return False
    lex = _LEX.get((lang or "en").split("-")[0].lower(), _LEX["en"])
    return _collapse(n) in lex or n in {norm(x) for x in extra}


def detect(
    words: list[dict],
    lang: str = "en",
    *,
    fillers: bool = True,
    repeats: bool = True,
    false_starts: bool = True,
    extra_fillers: tuple[str, ...] | list[str] = (),
    max_fs_words: int = 5,
    sent_of: dict[int, int] | None = None,
) -> list[dict]:
    """Candidates in word order: ``{reason, w0, w1, t0, t1, words}`` (word indices are positions in ``words``).

    A false start is a short abandoned run followed by a restart that repeats its first 1-3 words, and the run must end
    on a break (comma or dash, a pause of ``BREAK_PAUSE``, or a filler). With one restarted word the run is at most two
    words ("it's the, it's basically"). A repeat is the same word (or phrase) twice in a row ("the the"). A run of
    filler words is one candidate. Nothing crosses a sentence boundary when ``sent_of`` (word index -> sentence) is given.
    """
    lng = (lang or "en").split("-")[0].lower()
    fil = [is_filler(w["w"], lang, extra_fillers) for w in words]
    content = [k for k in range(len(words)) if not fil[k]]
    nw = [norm(w["w"]) for w in words]
    same_sent = (lambda a, b: sent_of.get(a) == sent_of.get(b)) if sent_of else (lambda a, b: True)  # noqa: E731
    doubles = _DOUBLES.get(lng, set())
    found: list[dict] = []
    covered: set[int] = set()

    def brk(prev: int, nxt: int) -> bool:
        if _BREAK.search(words[prev]["w"]):
            return True
        if words[nxt]["t0"] - words[prev]["t1"] >= BREAK_PAUSE:
            return True
        return any(fil[k] for k in range(prev + 1, nxt))

    a = 0
    while a < len(content):
        best = None
        for k in (3, 2, 1):
            for L in range(k, max_fs_words + 1):
                j = a + L
                if j + k > len(content):
                    break
                ia, ij = content[a], content[j]
                if not same_sent(ia, content[j + k - 1]):
                    break
                if [nw[content[a + m]] for m in range(k)] != [nw[content[j + m]] for m in range(k)]:
                    continue
                if not all(nw[content[a + m]] for m in range(k)):
                    continue
                if L == k:  # the same word(s) twice in a row
                    if k == 1 and nw[ia] in doubles:
                        continue
                    kind = "repeat"
                else:
                    if k == 1 and L > 2:
                        continue
                    if not brk(content[j - 1], ij):
                        continue
                    kind = "false_start"
                best = (kind, ia, content[j - 1], j)
                break
            if best:
                break
        if best:
            kind, w0, w1, j = best
            if (kind == "repeat" and repeats) or (kind == "false_start" and false_starts):
                found.append(_cand(words, kind, w0, w1))
                covered.update(range(w0, w1 + 1))
            a = j  # go on from the restart
            continue
        a += 1
    if fillers:
        k = 0
        while k < len(words):
            if fil[k] and k not in covered:
                e = k
                while e + 1 < len(words) and fil[e + 1] and e + 1 not in covered and same_sent(k, e + 1):
                    e += 1
                found.append(_cand(words, "filler", k, e))
                k = e + 1
            else:
                k += 1
    found.sort(key=lambda t: t["w0"])
    return found


def _cand(words: list[dict], reason: str, w0: int, w1: int) -> dict:
    return {
        "reason": reason,
        "w0": w0,
        "w1": w1,
        "t0": float(words[w0]["t0"]),
        "t1": float(words[w1]["t1"]),
        "words": [words[k]["w"] for k in range(w0, w1 + 1)],
    }


# --- anchors and ids ------------------------------------------------------------------------------------------------


def key(rush: str, t0: float, t1: float) -> list:
    """The review pack's key for a trim: rush and the removed words' span in integer ms (``review_pack.ms``)."""
    return [rush, ms(t0), ms(t1)]


def anchor(rush: str, t0: float, t1: float) -> str:
    return f"trim:{rush}:{ms(t0)}-{ms(t1)}"


def decision_id(rush: str, t0: float, t1: float) -> str:
    """The review pack's id for a trim (``review_pack.decision_key``; the pack lengthens it only on a hash clash)."""
    return decision_key("trim", key(rush, t0, t1))


def _matches(ref: str, rush: str, t0: float, t1: float) -> bool:
    """``ref`` names this trim: its anchor, or a review-pack id (``trim:<hex>``, any length the pack gave it, ``-N``
    duplicate suffix ignored) whose hex is a prefix of the key's digest."""
    if ref == anchor(rush, t0, t1):
        return True
    m = re.fullmatch(r"trim:([0-9a-f]{7,64})(?:-\d+)?", ref)
    return bool(m) and digest(key(rush, t0, t1)).startswith(m.group(1))


FRAME_SLACK = 1 / 23.976  # one frame at the slowest common rate: what snapping a cut point may move it by


def removed_slack(duration: float) -> float:
    """How much of a removed word may lie inside the kept pieces beyond half of it: two frames (the aligner squeezes a
    filler's letters into a few frames against its neighbour), never more than a quarter of the word (so a short
    stub cannot sit in a piece). The cut's validator and ``refine`` use the same rule."""
    return min(2 * FRAME_SLACK, 0.25 * duration)


def sound_span(w: dict) -> tuple[float, float]:
    """Where a word's sound is, for judging a removal: an aligned filler's gap (``gap_t0``/``gap_t1``, see
    ``rushes.align``: its letters' times are not its sound), else its times."""
    return float(w.get("gap_t0", w["t0"])), float(w.get("gap_t1", w["t1"]))


def outside_too_much(w: dict, c0: float, c1: float, extra: float = 0.0) -> bool:
    """Whether removed word ``w`` (its ``sound_span``) lies half or more (beyond ``removed_slack``) outside the
    removal ``[c0, c1]``; ``extra``: what snapping may still add to the kept side."""
    t0, t1 = sound_span(w)
    d = t1 - t0
    out = max(0.0, min(c0, t1) - t0) + max(0.0, t1 - max(c1, t0))
    return d > 0 and out + extra - removed_slack(d) >= 0.5 * d


VETO_SLACK = 0.15  # a veto still names a trim whose words moved by up to this much (same words)


def _near(t: dict, t0: float, t1: float) -> bool:
    return abs(t["t0"] - t0) <= VETO_SLACK + 1e-9 and abs(t["t1"] - t1) <= VETO_SLACK + 1e-9


def annotate(
    found: list[dict],
    rush: str,
    *,
    keep: set[str] | list[str] | None = None,
    kinds: set[str] | None = None,
    previous: list[dict] | None = None,
) -> list[str]:
    """Add ``rush``, ``anchor``, ``id``, ``action`` and ``why`` (``veto`` from edits.json, ``profile`` for a kind the
    profile keeps) -> the ``keep`` entries that name no candidate (``unmatched_vetoes``).

    A veto names a trim by its anchor or pack id. When the words moved (a new transcription), it falls back to a
    candidate of the same reason, with words in common, whose ends moved by at most ``VETO_SLACK`` from the old item
    in ``previous`` (the last trims.json: the item with that anchor or id, or the one that veto kept). Without that
    item nothing says what the entry named, so there is no fallback. A vetoed item records the entry in
    ``vetoed_by``, so later runs still resolve it."""
    for t in found:
        t["rush"] = rush
        t["anchor"] = anchor(rush, t["t0"], t["t1"])
        t["id"] = decision_id(rush, t["t0"], t["t1"])
        t["action"], t["why"] = "cut", None
        if kinds is not None and t["reason"] not in kinds:
            t["action"], t["why"] = "keep", "profile"
    unmatched = []
    for ref in dict.fromkeys(keep or ()):  # each once, in the order given
        hits = [t for t in found if _matches(ref, rush, t["t0"], t["t1"])]
        if not hits:
            old = [
                p
                for p in previous or []
                if p.get("vetoed_by") == ref or _matches(ref, str(p.get("rush", rush)), float(p["t0"]), float(p["t1"]))
            ]
            for p in old:
                theirs = {norm(w) for w in p.get("words") or []}
                hits += [
                    t
                    for t in found
                    if t["reason"] == p.get("reason")
                    and theirs & {norm(w) for w in t["words"]}
                    and _near(t, float(p["t0"]), float(p["t1"]))
                ]
        if not hits:
            unmatched.append(ref)
        for t in hits:
            if t["why"] != "profile":
                t["action"], t["why"] = "keep", "veto"
            if not _matches(ref, rush, t["t0"], t["t1"]):
                t["vetoed_by"] = ref
    return unmatched


def _groups(found: list[dict]) -> list[list[dict]]:
    """Active trims whose words touch (one removal) grouped together, in word order."""
    out: list[list[dict]] = []
    for t in sorted((t for t in found if t["action"] == "cut"), key=lambda t: t["w0"]):
        if out and t["w0"] <= out[-1][-1]["w1"] + 1:
            out[-1].append(t)
        else:
            out.append([t])
    return out


def _quietest(env: np.ndarray, hop: float, lo: float, hi: float, prefer_late: bool) -> float:
    a, b = max(0, math.ceil(lo / hop)), min(len(env) - 1, math.floor(hi / hop))
    if b < a:
        return (lo + hi) / 2
    seg = env[a : b + 1]
    m = float(seg.min())
    idx = np.flatnonzero(seg <= m + 1.0)  # within 1 dB of the minimum: take the one nearest the kept speech
    k = int(idx[0] if prefer_late is False else idx[-1])
    return round((a + k) * hop, 4)


def refine(
    found: list[dict],
    words: list[dict],
    env: np.ndarray,
    hop: float,
    *,
    min_gap: float = 0.2,
    max_pause: float = 0.75,
    min_trim: float = 0.12,
    fps: float | None = None,
) -> None:
    """Set ``cut0``/``cut1`` of every active trim (touching trims are one removal and share them).

    Between the kept word before and the kept word after, everything is removed speech or pause. Aligned times mark
    letter onsets and the aligner squeezes fillers next to their neighbours, so the removed *sound* is found in the
    envelope instead: ``cut0`` is the quietest frame between the kept word's end (plus ``TAIL``) and the first loud
    frame of the stretch, ``cut1`` the quietest between its last loud frame and the next kept word's onset (less
    ``HEAD``); among frames within 1 dB of the quietest, the one nearest the kept speech. When there is room,
    ``min_gap / 2`` of quiet stays on each side of the join and the pause left stays under ``max_pause``. No removed
    word may stay half or more (beyond ``removed_slack``) outside its removal; with ``fps`` the cut points are put on
    frames first. No room (or a word would): ``why: tight``; a removal shorter than ``min_trim``: ``why: min_trim``. The words a removal takes out are listed in
    the EDL (``trimmed_words``), so captions never show them whatever their aligned times say."""
    loud = _loud_level(env)
    end = len(env) * hop
    for g in _groups(found):
        w0, w1 = g[0]["w0"], g[-1]["w1"]
        first, last = words[w0], words[w1]
        prev = words[w0 - 1] if w0 > 0 else None
        nxt = words[w1 + 1] if w1 + 1 < len(words) else None
        # a kept filler next to the removal: its whole gap is kept (where in it its sound is, nothing says)
        p_end = sound_span(prev)[1] if prev else 0.0
        n_start = sound_span(nxt)[0] if nxt else end
        lo = p_end + TAIL if prev else max(0.0, first["t0"] - 0.5)
        hi = n_start - HEAD if nxt else min(end, last["t1"] + 0.5)
        why = None
        if hi - lo < min_trim:
            why = "tight"
        else:
            i0, i1 = max(0, math.ceil(lo / hop)), min(len(env) - 1, math.floor(hi / hop))
            hot = np.flatnonzero(env[i0 : i1 + 1] > loud) if i1 >= i0 else np.array([], dtype=int)
            a_end = (i0 + hot[0]) * hop if len(hot) else (lo + hi) / 2
            b_start = (i0 + hot[-1] + 1) * hop if len(hot) else (lo + hi) / 2
            a_end, b_start = max(lo, min(a_end, hi)), min(hi, max(b_start, lo))
            if prev:
                lo = max(lo, min(p_end + min_gap / 2, a_end))
                a_end = max(lo, min(a_end, p_end + max_pause / 2))
            if nxt:
                hi = min(hi, max(n_start - min_gap / 2, b_start))
                b_start = min(hi, max(b_start, n_start - max_pause / 2))
            c0 = _quietest(env, hop, lo, a_end, prefer_late=False)
            c1 = _quietest(env, hop, b_start, hi, prefer_late=True)
            extra = FRAME_SLACK  # snapping may still widen the kept pieces by a frame
            if fps:  # put the cut points on frames now (widening the removal), so snapping leaves them where they are
                s0, s1 = math.floor(c0 * fps + 1e-6) / fps, math.ceil(c1 * fps - 1e-6) / fps
                # not rounded: a frame instant rounded to 0.1 ms can sit past its frame and snap a frame further
                c0 = s0 if s0 >= lo - 1e-9 else math.ceil(c0 * fps - 1e-6) / fps
                c1 = s1 if s1 <= hi + 1e-9 else math.floor(c1 * fps + 1e-6) / fps
                extra = 0.0
            # whatever the envelope says (one with no quiet in it, or quieter inside the words than around them), no
            # removed word may stay half or more outside the removal (``outside_too_much``, the validator's rule)
            if any(outside_too_much(w, c0, c1, extra) for w in words[w0 : w1 + 1]):
                why = "tight"
            elif c1 - c0 < min_trim:
                why = "min_trim"
        for t in g:
            if why:
                t["action"], t["why"] = "keep", why
                t.pop("cut0", None), t.pop("cut1", None)
            else:
                t["cut0"], t["cut1"] = c0, c1


def _loud_level(env: np.ndarray) -> float:
    """dB above which a frame counts as sound: 40 % of the way from the take's noise floor to its speech level."""
    if not len(env):
        return 0.0
    floor, speech = float(np.percentile(env, 10)), float(np.percentile(env, 90))
    return floor + 0.4 * (speech - floor)


def subtract(pieces: list[dict], spans: list[tuple[float, float]]) -> list[dict]:
    """Pieces minus the (sorted, disjoint) spans; each part keeps its piece's sentence ids."""
    out: list[dict] = []
    for p in pieces:
        parts = [(p["src0"], p["src1"])]
        for a, b in spans:
            nxt = []
            for x, y in parts:
                if b <= x or a >= y:
                    nxt.append((x, y))
                    continue
                if a > x:
                    nxt.append((x, a))
                if b < y:
                    nxt.append((b, y))
            parts = nxt
        out += [dict(p, src0=x, src1=y, sids=list(p["sids"])) for x, y in parts if y - x > 1e-9]
    return out


def apply(
    words: list[dict], kept: set[int], sents: list[dict], E: dict, found: list[dict], duration: float
) -> tuple[list[dict], set[int]]:
    """Sentence pieces (``cut.build_pieces``) minus the active trims -> (pieces, removed word indices). A part of a
    piece that a removal leaves shorter than ``min_piece`` with speech in it keeps the removal next to it instead
    (``why: min_piece``; the later removal goes first), so the edit never stutters."""
    from .stages.cut import build_pieces  # noqa: PLC0415

    base = build_pieces(words, kept, sents, E)
    while True:
        groups = [g for g in _groups(found) if "cut0" in g[0]]
        spans = [(g[0]["cut0"], g[0]["cut1"]) for g in groups]
        pieces = subtract(base, spans)
        bad = None
        for p in pieces:
            if p["src1"] - p["src0"] >= E["min_piece"] - 1e-9:
                continue
            touching = [k for k, (a, b) in enumerate(spans) if abs(b - p["src0"]) < 1e-9 or abs(a - p["src1"]) < 1e-9]
            has_speech = any(p["src0"] <= w["t0"] and w["t1"] <= p["src1"] for w in words)
            if touching and has_speech:
                bad = max(touching)
                break
        if bad is None:
            break
        for t in groups[bad]:
            t["action"], t["why"] = "keep", "min_piece"
    removed = {k for g in _groups(found) for t in g for k in range(t["w0"], t["w1"] + 1)}
    return pieces, removed


def envelope(samples: np.ndarray, rate: int, hop: float = 0.01) -> np.ndarray:
    """Samples -> RMS level in dBFS per ``hop`` (non-overlapping frames; channels averaged)."""
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    n = max(1, int(round(rate * hop)))
    frames = max(1, math.ceil(len(x) / n))
    x = np.concatenate([x, np.zeros(frames * n - len(x))]).reshape(frames, n)
    return 20 * np.log10(np.sqrt((x**2).mean(axis=1)) + 1e-9)


def envelope_file(path, hop: float = 0.01) -> np.ndarray:  # noqa: ANN001
    """``envelope`` of an audio file, read in blocks (a long take never sits in memory as float64)."""
    import soundfile as sf  # noqa: PLC0415

    info = sf.info(str(path))
    n = max(1, int(round(info.samplerate * hop)))
    parts = [envelope(b, info.samplerate, hop) for b in sf.blocks(str(path), blocksize=n * 6000, dtype="float32")]
    return np.concatenate(parts) if parts else np.zeros(0)


def score(found: list[dict], labels: list[dict], kinds: tuple[str, ...] = ("filler", "false_start", "repeat")) -> dict:
    """Precision and recall by overlap, per kind and over all kinds (``all`` ignores the kind)."""

    def span(x: dict) -> tuple[float, float]:
        return (float(x.get("cut0", x["t0"])), float(x.get("cut1", x["t1"]))) if "reason" in x else (x["t0"], x["t1"])

    def overlaps(a: tuple[float, float], b: tuple[float, float]) -> bool:
        return min(a[1], b[1]) > max(a[0], b[0])

    def pr(fs: list[dict], ls: list[dict]) -> dict:
        tp = sum(1 for f in fs if any(overlaps(span(f), span(lab)) for lab in ls))
        fn = sum(1 for lab in ls if not any(overlaps(span(f), span(lab)) for f in fs))
        fp = len(fs) - tp
        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(tp / len(fs), 4) if fs else 1.0,
            "recall": round((len(ls) - fn) / len(ls), 4) if ls else 1.0,
        }

    out = {k: pr([f for f in found if f["reason"] == k], [x for x in labels if x["kind"] == k]) for k in kinds}
    out["all"] = pr(found, labels)
    return out
