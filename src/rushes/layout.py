"""Presenter appearances (``docs/stages/layout.md``, ADR 0021): which sentences show the camera full frame (``face``)
and which the screen with the camera card (``screen``), on the output timeline.

Pure: no file access. The ``layout`` stage feeds it the kept words (take time), the sentences, the EDL pieces and
chapters, salience, screen activity and the output intervals where the face may not show, and writes what it returns
to ``work/layout.json``. The defaults follow a measured reference explainer (about 11 % face, beats of 3-7.5 s about
30 s apart, never more than 67 s without the face, none in the opening hook, one in the last tenth); a creator's
profile sets its own (``share``, ``first_beat_s``).

1. **Units.** Every kept sentence is a unit, from its first kept word to its last on the output. The boundary between
   two units is a cut join lying between them when there is one (the switch hides the join), else the middle of the
   pause; boundaries snap to output frames, the first is 0 and the last the runtime. A layout switch happens only at
   a unit boundary, so a face span always starts and ends on a complete thought.
2. **Cues.** Each unit gets cues, each a weight and a reason: ``hook`` (starts within ``hook_s``, only when
   ``first_beat_s`` is 0), ``close`` (the last sentence; weakly, the rest of the last ``outro_share``), ``cta``, ``section`` (the first
   unit of a chapter or the last before one), ``opinion``, ``address`` (direct "you", not about the screen) and
   salience (``punchline``, ``key_point``, ``turn``, ``emphasis``: weight x score); against: ``visual`` (a number, a
   quote or a phrase of ``layout.visual``: it needs the picture), ``demo`` (the speech points at the screen) and
   ``busy`` (screen activity above ``busy``), much stronger together (the presenter is demonstrating). A unit's value
   is the sum. The phrase lists are profile keys (``layout.opinion``, ``address``, ``demo``, ``cta``, ``visual``), so
   other languages bring their own. Units that start before ``first_beat_s`` are not allowed the face.
3. **Solve** (``auto``). A dynamic programme over (unit boundary, face time so far) chooses alternating face / screen
   segments. First, in every state of the programme, the least screen over ``max_screen_s`` (frames); then the most
   ``sum over face units of value * seconds - sum over screen segments of spread * (seconds / target_gap_s) ** 2
   (only between two beats) - sum over face segments of HOLD * (seconds / max_s) ** 2 - SWITCH * segments`` (the
   squares spread the beats out and keep each one short). A face segment lasts ``min_s``..``max_s`` and holds no
   forbidden unit; a screen segment between two faces lasts at least ``min_screen_s`` and holds no pinned unit. A
   screen stretch over ``max_screen_s`` with room for a beat inside it is never searched (splitting it there is legal
   and leaves less over the limit), and a screen stretch only starts where a face segment can end, which keeps the
   search near linear (an hour of speech, with the face everywhere, nowhere or in a few islands: a few seconds). Every reachable face total is kept and the
   pick is lexicographic: the least screen over ``max_screen_s``, then a share inside ``share +/- share_band`` (checked on the exact frames),
   then the objective less ``PULL`` per second off the target, then the smaller face total. So whenever a
   whole-sentence plan lands in the band without a longer screen stretch, the result does, however strong the cues
   elsewhere. Within a plan, ties go to fewer segments (``SWITCH``), then the earliest segment start. With
   ``close_beat``, the best allowed unit of the last ``outro_share`` is pinned first, so the close always has a beat.
   ``face`` mode shows every allowed unit, ``screen`` none. With ``hook_s`` above 0 and the face allowed on the first
   kept sentence (``first_beat_s`` 0, a face in the camera), that sentence is pinned too: the face opens the video,
   whatever the screen stretches after it (the beat holds the first sentence alone when the next would pass ``max_s``).
4. **Vetoes** (edits.json ``layout`` ``{t, hide}``) come off after the solve, so every other appearance keeps its
   place and id; **pins** (``{t0, t1, layout}`` in take time) enter it: ``face`` units must show the face, ``screen``
   units must not.
5. **Warnings** (qa notices, each with the decision ids): the share outside ``share_band``, a screen stretch over
   ``max_screen_s`` that could not be broken, no beat in the last ``outro_share``, and no beat at all while ``share``
   is above 0 (with the sentences each rule ruled out, or "no kept sentence" without a transcript).

Ids are R2 decision ids, ``layout:<hash>`` over ``["face", ms(take time of the appearance's first word)]``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from .broll import Kept, kept_words, norm
from .decision_id import decision_key, ms
from .timeline import Piece

MODES = ("auto", "screen", "face")
TRANSITIONS = ("morph", "crossfade")
VETO_TOL = 0.0015
MAX_ZOOM = 2.0  # the chest-up crop never zooms further into the camera than this
FACE_Y = 0.42  # the face centre sits this far down the full-frame face crop (when the camera is taller than needed)
HOLD = 2.0  # value lost by a face segment of max_s, growing with its square: shorter appearances, more of them
SWITCH = 1e-6  # value lost per segment: of two equal plans, the one with fewer switches
PULL = 0.25  # value lost per second of face time off the target share, among the plans inside its band
REPAIR_SPAN = 3  # a repair step flips one sentence, or two at most this many apart
BUCKETS = 4000  # face time is counted in at most this many buckets (one frame each on short videos)
BAND_WORK = 3_000_000  # maximum estimated state updates for the exact global band fallback
NUMBERS = (
    "share", "share_band", "min_s", "max_s", "target_gap_s", "max_screen_s", "min_screen_s", "first_beat_s", "hook_s",
    "outro_share", "busy", "face_height", "spread",
)  # fmt: skip
CUE_LISTS = ("opinion", "address", "demo", "cta", "visual")

DEFAULTS: dict = {
    "mode": "auto",
    "share": 0.11,
    "share_band": 0.03,
    "min_s": 3.0,
    "max_s": 7.5,
    "target_gap_s": 30.0,
    "spread": 1.0,
    "max_screen_s": 67.0,
    "min_screen_s": 6.0,
    "first_beat_s": 45.0,
    "hook_s": 10.0,
    "outro_share": 0.10,
    "close_beat": True,
    "busy": 0.02,
    "face_height": 0.28,
    "opinion": [
        "i think", "i believe", "i feel", "i would", "my take", "my opinion", "in my opinion", "in my case",
        "honestly", "to be honest", "personally", "i'd say", "i love", "i hate", "i prefer", "i recommend",
        "my favourite", "my favorite", "if you ask me", "the way i see it", "i'm convinced",
    ],
    "address": ["you", "your", "you're", "you'll", "you've"],
    "demo": [
        "here", "click", "you can see", "as you can see", "over here", "right here", "this button", "this window",
        "this menu", "this tab", "this panel", "this field", "on the screen", "on screen", "type", "scroll", "select",
        "drag", "let's open", "open up", "hit enter", "press", "the cursor", "on the left", "on the right",
        "at the top", "at the bottom", "zoom in",
    ],
    "cta": [
        "subscribe", "thanks for watching", "thank you for watching", "let me know", "in the comments", "see you",
        "next video", "in the description", "hit the bell", "leave a comment",
    ],
    "visual": ["according to", "quote", "for example", "step one", "number one", "percent", "the chart", "the graph"],
}  # fmt: skip

# cue weights (value per second of the unit), scaled from the reference triggers (+4 conclusion, +3 chapter edge and
# punchline, +2 opinion, -3 a number / list / quote that needs a visual) by 1/4
W_HOOK, W_CLOSE, W_CTA, W_SECTION, W_OPINION, W_ADDRESS = 1.0, 1.0, 0.5, 0.75, 0.5, 0.15
W_SALIENCE = {"punchline": 0.75, "key_point": 0.6, "turn": 0.4, "emphasis": 0.3}
W_TAIL = 0.2  # the rest of the close: one beat there is enough (close_beat pins the best one)
W_OPEN = 1.5  # the first sentence, when the face may open the video
W_VISUAL = -0.75
W_DEMO, W_BUSY, W_DEMO_BUSY = -0.6, -0.3, -1.6
_NUMBER = re.compile(r"\d")


@dataclass
class Unit:
    sid: int
    out0: float  # first kept word start (output)
    out1: float  # last kept word end (output)
    src0: float  # take time of the first kept word
    src1: float
    text: str
    toks: list[str]
    f0: int = 0  # the unit's frames on the output: [f0, f1), back to back over all units
    f1: int = 0
    cues: list[dict] = field(default_factory=list)
    value: float = 0.0
    forbidden: str | None = None
    pinned: bool = False


def _screen_overrun(frames, max_screen_s: float, fps: float):  # noqa: ANN001, ANN202
    """Frames in a screen stretch beyond its rounded frame limit."""
    return np.maximum(0, frames - round(max_screen_s * fps))


@dataclass
class Result:
    mode: str
    share: float = 0.0
    timeline: list[dict] = field(default_factory=list)
    appearances: list[dict] = field(default_factory=list)
    dropped: list[dict] = field(default_factory=list)
    units: list[Unit] = field(default_factory=list)
    considered: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    warnings: list[dict] = field(default_factory=list)  # qa notices: {what, ids}


def config(raw: dict | None) -> dict:
    """The layout settings with defaults filled in (None values take the default)."""
    c = {**DEFAULTS, **{k: v for k, v in (raw or {}).items() if v is not None}}
    for k in NUMBERS:
        c[k] = float(c[k])
    c["max_s"] = max(c["max_s"], c["min_s"])
    c["close_beat"] = bool(c["close_beat"])
    for k in CUE_LISTS:
        c[k] = [str(x) for x in c[k] or []]
    if c["mode"] not in MODES:
        raise ValueError(f"layout.mode {c['mode']!r} is unknown (known: {', '.join(MODES)})")
    return c


# ------------------------------------------------------------------------------------------------- units and cues
def units_of(words: list[dict], sentences: list[dict], pieces: list[Piece]) -> list[Unit]:
    """Kept sentences on the output timeline, in output order (a sentence with no kept word is left out)."""
    kept = kept_words(words, pieces)
    text_of = {int(w.get("i", k)): str(w["w"]) for k, w in enumerate(words)}
    sent_of: dict[int, int] = {}
    for s in sentences or []:
        for i in range(int(s["w0"]), int(s["w1"]) + 1):
            sent_of[i] = int(s["id"])
    by: dict[int, list[Kept]] = {}
    for w in kept:
        sid = sent_of.get(w.i)
        if sid is not None:
            by.setdefault(sid, []).append(w)
    out = []
    for sid, ws in by.items():
        ws.sort(key=lambda w: w.out0)
        toks = [w.tok for w in ws if w.tok]
        out.append(Unit(sid, ws[0].out0, ws[-1].out1, ws[0].src, ws[-1].src, " ".join(text_of.get(w.i, "") for w in ws), toks))
    out.sort(key=lambda u: (u.out0, u.sid))
    return out


def frame_units(units: list[Unit], pieces: list[Piece], runtime: float, fps: float) -> None:
    """Give units back-to-back frames ``[f0, f1)`` over the whole runtime: each boundary is a cut join between the
    two sentences (the one nearest the middle of the pause) or else the middle of the pause."""
    total = round(runtime * fps)
    joins = sorted(p.out0 for p in pieces[1:])
    bounds = [0]
    for a, b in zip(units, units[1:]):
        lo, hi = min(a.out1, b.out0), max(a.out1, b.out0)
        mid = (lo + hi) / 2
        inside = [j for j in joins if lo - 1e-6 <= j <= hi + 1e-6]
        t = min(inside, key=lambda j: (abs(j - mid), j)) if inside else mid
        bounds.append(min(total, max(bounds[-1], round(t * fps))))
    bounds.append(total)
    for k, u in enumerate(units):
        u.f0, u.f1 = bounds[k], bounds[k + 1]


def _find(toks: list[str], phrase: str) -> int | None:
    """Index of the first token where ``phrase`` (normalised words) occurs as consecutive whole tokens."""
    pt = [t for t in (norm(x) for x in phrase.split()) if t]
    if not pt:
        return None
    for k in range(len(toks) - len(pt) + 1):
        if toks[k : k + len(pt)] == pt:
            return k
    return None


def _first(toks: list[str], phrases: list[str]) -> tuple[int, str] | None:
    """The earliest phrase of ``phrases`` in ``toks``: ``(token index, phrase)`` (ties: the longer phrase)."""
    hits = [(at, -len(ph), ph) for ph in phrases if (at := _find(toks, ph)) is not None]
    return (min(hits)[0], min(hits)[2]) if hits else None


def _quote(u: Unit, at: int, n: int = 6) -> str:
    words = u.text.split()
    q = " ".join(words[at : at + n]) if at < len(words) else u.text
    return q + (" ..." if at + n < len(words) else "")


def cue_units(
    units: list[Unit],
    cfg: dict,
    runtime: float,
    chapters: list[dict],
    salience: dict[int, dict] | None = None,
    activity: list[tuple[float, float]] | None = None,
) -> None:
    """Fill each unit's ``cues`` and ``value`` (see the module rules). ``chapters``: the EDL's ``{t, title}`` (output);
    ``salience``: sentence id -> ``{score, reason}``; ``activity``: ``(take second, value)`` of the screen rush."""
    ch = sorted((float(c["t"]), str(c.get("title") or "")) for c in chapters or [])
    act = dict(activity or [])
    first_of_chapter: dict[int, str] = {}
    last_before: dict[int, str] = {}
    for t, title in ch:
        k = next((k for k, u in enumerate(units) if u.out1 > t + 1e-6), None)
        if k is not None and units[k].sid not in first_of_chapter:
            first_of_chapter[units[k].sid] = title
            if k > 0 and t > 1e-6:
                last_before.setdefault(units[k - 1].sid, title)
    outro = runtime * (1 - cfg["outro_share"])
    for k, u in enumerate(units):
        cues: list[dict] = []
        if cfg["first_beat_s"] <= 0 and (u.out0 < cfg["hook_s"] or k == 0):
            w = W_OPEN if k == 0 else W_HOOK  # the presenter opens the video
            cues.append({"cue": "hook", "w": w, "why": "face for the hook"})
        if k == len(units) - 1:
            cues.append({"cue": "close", "w": W_CLOSE, "why": "face for the close"})
        elif u.out1 > outro:
            cues.append({"cue": "close", "w": W_TAIL, "why": "face for the close"})
        if hit := _first(u.toks, cfg["cta"]):
            cues.append({"cue": "cta", "w": W_CTA, "why": f"face for the call to action: '{_quote(u, hit[0])}'"})
        if u.sid in first_of_chapter and k > 0:
            title = first_of_chapter[u.sid]
            cues.append(
                {
                    "cue": "section",
                    "w": W_SECTION,
                    "why": f"face for the section '{title}'" if title else "face for a new section",
                }
            )
        elif u.sid in last_before:
            cues.append({"cue": "section", "w": W_SECTION, "why": f"face to close the section before '{last_before[u.sid]}'"})
        if hit := _first(u.toks, cfg["opinion"]):
            cues.append({"cue": "opinion", "w": W_OPINION, "why": f"face for an opinion: '{_quote(u, hit[0])}'"})
        demo = (_first(u.toks, cfg["demo"]) or (None, None))[1]
        secs = range(int(math.floor(u.src0)), int(math.floor(u.src1)) + 1)
        vals = [act[s] for s in secs if s in act]
        busy = bool(vals) and float(np.mean(vals)) > cfg["busy"]
        if demo and busy:
            cues.append({"cue": "demo", "w": W_DEMO_BUSY, "why": f"a demo: '{demo}' while the screen is busy"})
        elif demo:
            cues.append({"cue": "demo", "w": W_DEMO, "why": f"speech about the screen: '{demo}'"})
        elif busy:
            cues.append({"cue": "busy", "w": W_BUSY, "why": f"the screen is busy (activity {np.mean(vals):.3f})"})
        if not demo:
            if hit := _first(u.toks, cfg["address"]):
                cues.append({"cue": "address", "w": W_ADDRESS, "why": f"face for direct address: '{_quote(u, hit[0])}'"})
        vis = _first(u.toks, cfg["visual"])
        quoted = '"' in u.text or "\u201c" in u.text
        if _NUMBER.search(u.text) or quoted or vis or ((salience or {}).get(u.sid) or {}).get("reason") == "number":
            what = "a quote" if quoted else (f"'{vis[1]}'" if vis else "a number")
            cues.append({"cue": "visual", "w": W_VISUAL, "why": f"{what}: the picture carries it"})
        s = (salience or {}).get(u.sid)
        if s and s.get("reason") in W_SALIENCE:
            r = str(s["reason"])
            w = round(W_SALIENCE[r] * float(s.get("score") or 0.0), 6)
            if w > 0:
                cues.append({"cue": r, "w": w, "why": f"face for a {r.replace('_', ' ')}: '{_quote(u, 0)}'"})
        u.cues = cues
        u.value = round(sum(c["w"] for c in cues), 6)


# ------------------------------------------------------------------------------------------------- the solver
def _share(units: list[Unit], segs: list[tuple[int, int, str]], total: int) -> float:
    face = sum(units[j - 1].f1 - units[i].f0 for i, j, lay in segs if lay == "face")
    return face / total if total else 0.0


def _runs(units: list[Unit], ok) -> list[tuple[int, int, str]]:  # noqa: ANN001
    """Segments of maximal runs of units for which ``ok(unit)`` holds (face) and the rest (screen)."""
    segs: list[tuple[int, int, str]] = []
    for k, u in enumerate(units):
        lay = "face" if ok(u) else "screen"
        if segs and segs[-1][2] == lay:
            segs[-1] = (segs[-1][0], k + 1, lay)
        else:
            segs.append((k, k + 1, lay))
    return segs


def solve(
    words: list[dict],
    sentences: list[dict],
    pieces: list[Piece],
    chapters: list[dict],
    runtime: float,
    fps: float,
    cfg: dict | None = None,
    *,
    salience: dict[int, dict] | None = None,
    activity: list[tuple[float, float]] | None = None,
    blocked: list[tuple[float, float, str]] | None = None,
    vetoes: list[dict] | None = None,
    pins: list[dict] | None = None,
) -> Result:
    """Plan the presenter's appearances (see the module rules). ``blocked``: output intervals ``(out0, out1, why)``
    where the face may not show (a B-roll span, no camera or no face in it): a unit touching one is forbidden."""
    c = config(cfg)
    res = Result(mode=c["mode"])
    total = round(float(runtime) * fps)
    units = units_of(words, sentences, pieces)
    if total <= 0 or not units:
        res.timeline = [{"layout": "screen", "f0": 0, "f1": max(0, total), "out0": 0.0, "out1": round(max(0, total) / fps, 6)}]
        res.notes.append("no kept sentence: the screen throughout")
        if total > 0 and c["mode"] == "auto" and c["share"] > 0:
            res.warnings.append(
                {"what": "no face beat: no kept sentence (beats are whole sentences; is there a transcript?)", "ids": []}
            )
        return res
    frame_units(units, pieces, runtime, fps)
    cue_units(units, c, float(runtime), chapters, salience, activity)
    for u in units:
        a, b = u.f0 / fps, u.f1 / fps
        hit = next((w for x, y, w in blocked or [] if x < b - 1e-9 and a < y - 1e-9), None)
        if hit:
            u.forbidden = hit
        elif c["mode"] == "auto" and u.f0 / fps < c["first_beat_s"] - 1e-9:
            u.forbidden = f"before layout.first_beat_s ({c['first_beat_s']:g} s): the opening stays on the screen"
        elif (u.f1 - u.f0) / fps > c["max_s"] + 1e-9 and c["mode"] == "auto":
            u.forbidden = f"the sentence is longer than layout.max_s ({c['max_s']:g} s)"
    for p in pins or []:
        t0, t1, lay = float(p["t0"]), float(p["t1"]), str(p.get("layout", "face"))
        for u in units:
            if t0 - VETO_TOL <= u.src0 < t1:
                if lay == "screen":
                    u.forbidden = "kept on the screen in review"
                elif u.forbidden is None:
                    u.pinned = True
    res.units = units
    outro = float(runtime) * (1 - c["outro_share"])
    tail = [u for u in units if u.f0 / fps >= outro - 1e-9 and u.forbidden is None]
    if c["mode"] == "auto" and c["close_beat"] and tail and not any(u.pinned for u in tail):
        # the close always gets a beat: the best allowed unit of the last outro_share (ties: the last one)
        best = max(tail, key=lambda u: (u.value, u.f0))
        best.pinned = True
    hook = units[0]
    if c["mode"] == "auto" and c["hook_s"] > 0 and hook.forbidden is None:  # wherever the first sentence starts
        # the face opens the video: the first kept sentence is a hard beat (alone when the next one would pass max_s)
        hook.pinned = True
    if c["mode"] == "auto" and any(u.pinned for u in units) and _search(units, fps, c, total) is None:
        for u in units[1:]:  # pins no plan can hold (a pinned run longer than max_s, or too close together): dropped,
            u.pinned = False  # the hook last
        if hook.pinned and _search(units, fps, c, total) is None:
            hook.pinned = False
        res.notes.append("the pinned beats cannot all be held within layout.min_s / max_s / min_screen_s: pins ignored")
    if c["mode"] == "screen":
        segs = [(0, len(units), "screen")]
    elif c["mode"] == "face":
        segs = _runs(units, lambda u: u.forbidden is None)
    else:
        segs = _search(units, fps, c, total) or [(0, len(units), "screen")]
    _emit(res, units, segs, fps, c, total, vetoes)
    if c["mode"] == "auto" and c["share"] > 0 and not res.appearances:
        res.warnings.append({"what": _why_none(units, c), "ids": []})
    return res


def _why_none(units: list[Unit], c: dict) -> str:
    """Why no beat was placed: the units each rule ruled out, and those the cues count against."""
    from collections import Counter  # noqa: PLC0415

    rules = Counter((u.forbidden or "").split(" (")[0] for u in units if u.forbidden)
    free = [u for u in units if u.forbidden is None]
    why = [f"{r}: {k}" for r, k in sorted(rules.items(), key=lambda x: (-x[1], x[0]))]
    if free:
        why.append(f"allowed: {len(free)} ({sum(u.value < 0 for u in free)} with cues against the face)")
    return f"no face beat (target {c['share']:.0%}) over {len(units)} sentence(s); " + "; ".join(why)


def _search(units: list[Unit], fps: float, c: dict, total: int) -> list[tuple[int, int, str]] | None:
    """The best plan whose face share lies in ``share +/- share_band`` (by objective, less ``PULL`` per second off
    the target), else the plan whose share is nearest the target: a dynamic programme over (unit boundary, face time
    so far), so no legal in-band plan is missed. Face time is counted in buckets of ``g`` frames: one frame (exact)
    when the video has at most ``BUCKETS`` frames; above that each beat rounds to its bucket, so the pick is checked on its exact frames
    (the next candidate when it falls out of the band) and then repaired a sentence or two at a time (``_repair``):
    near-exact, not a guarantee. None when no
    plan holds the pins."""
    n = len(units)
    g = max(1, math.ceil(total / BUCKETS))
    K = total // g + 2
    fr = np.array([units[0].f0] + [u.f1 for u in units], np.int64)
    fr[0], fr[-1] = 0, total
    B = fr / fps
    val = np.array([u.value for u in units], float)
    gain = np.concatenate([[0.0], np.cumsum(val * np.diff(B))])
    bad = np.concatenate([[0], np.cumsum([u.forbidden is not None for u in units])])
    pin = np.concatenate([[0], np.cumsum([u.pinned for u in units])])
    mn, mx = c["min_s"], c["max_s"]
    gap, over, tgap = c["min_screen_s"], c["max_screen_s"], max(1.0, c["target_gap_s"])
    NEG, DEAD = -1e18, np.int32(2**30)
    start = np.full(K, NEG)
    start[0] = 0.0
    ostart = np.full(K, DEAD, np.int32)
    ostart[0] = 0
    idx = np.int16 if n < 2**15 else np.int32
    F = np.full((n + 1, K), NEG)  # best ending at boundary j with a face segment, by face buckets so far
    S = np.full((n + 1, K), NEG)  # ... with a screen segment
    OF = np.full((n + 1, K), DEAD, np.int32)  # frames of screen over max_screen_s on that path (ranked first)
    OS = np.full((n + 1, K), DEAD, np.int32)
    Fi = np.zeros((n + 1, K), idx)
    Si = np.zeros((n + 1, K), idx)
    # a screen stretch over max_screen_s with room for a beat inside it (a run of allowed sentences of min_s..max_s,
    # min_screen_s clear of both ends) is never best: splitting it there is legal and leaves less screen over the
    # limit. So a long stretch ending at j starts after the last such room: thr[j] (the start of the room's
    # beat, less min_screen_s); shorter stretches start anywhere.
    e0 = np.searchsorted(B, B[:-1] + mn - 1e-9, side="left")  # the shortest beat from each boundary
    e0c = np.minimum(e0, n)
    room = (e0 <= n) & (B[e0c] - B[:-1] <= mx + 1e-9) & (bad[e0c] == bad[:-1])
    a_s, b_s = B[:-1][room], B[e0c][room]
    o = np.argsort(b_s, kind="stable")
    a_s, b_s = np.maximum.accumulate(a_s[o]) if len(o) else a_s, b_s[o]
    liveF = np.zeros(n + 1, bool)  # a face segment can end at this boundary (the start counts as one)
    liveF[0] = True
    for j in range(1, n + 1):
        # face [i, j): after a screen segment ending at i (or the start); its frames move the bucket on
        best, arg, bo = np.full(K, NEG), np.zeros(K, idx), np.full(K, DEAD, np.int32)
        for i in range(j - 1, -1, -1):
            dur = B[j] - B[i]
            if dur > mx + 1e-9:
                break
            if dur < mn - 1e-9 or bad[j] - bad[i]:
                continue
            prev, po = (start, ostart) if i == 0 else (S[i], OS[i])
            sh = int(round((fr[j] - fr[i]) / g))
            if sh >= K:
                continue
            cand = prev[: K - sh] + ((gain[j] - gain[i]) - HOLD * (dur / mx) ** 2 - SWITCH)
            co = po[: K - sh]
            bs, ao, bt = best[sh:], bo[sh:], arg[sh:]  # views: updated in place
            better = (co < ao) | ((co == ao) & (cand >= bs))  # ties: the earlier start (i runs backwards)
            bs[better], ao[better], bt[better] = cand[better], co[better], i
        best[bo == DEAD] = NEG
        F[j], Fi[j], OF[j] = best, arg, bo
        liveF[j] = bool((bo < DEAD).any())
        # screen [i, j): after a face segment ending at i (or the start); short only at either end
        lo = int(np.searchsorted(B, B[j] - over - 1e-9, side="left"))  # from here on: not over max_screen_s
        k = int(np.searchsorted(b_s, B[j] - gap - 1e-9, side="right"))
        if k:
            lo = min(lo, int(np.searchsorted(B, a_s[k - 1] - gap - 1e-9, side="left")))
        else:
            lo = 0
        i = lo + np.flatnonzero(liveF[lo:j])  # only where a face segment can end (or the start): a no-face hour
        if not len(i):  # searches one start, not every boundary before it
            continue
        dur = B[j] - B[i]
        ok = (pin[j] - pin[i] == 0) & ((dur >= gap - 1e-9) | (i == 0) | (j == n))
        inner = (i > 0) & (j < n)
        excess = _screen_overrun(fr[j] - fr[i], over, fps)
        cost = np.where(inner, c["spread"] * (dur / tgap) ** 2, 0.0) + SWITCH
        if i[0]:  # what precedes a screen segment starting at i: a face segment ending there
            prev, po = F[i], OF[i]
        else:  # ... or the start of the video
            prev, po = np.vstack([start[None, :], F[i[1:]]]), np.vstack([ostart[None, :], OF[i[1:]]])
        oc = np.where(ok[:, None] & (po < DEAD), po + excess[:, None].astype(np.int32), DEAD)
        omin = oc.min(axis=0)
        cand = np.where(oc == omin[None, :], prev - cost[:, None], NEG)
        cand[:, omin >= DEAD] = NEG
        r = np.argmax(cand, axis=0)  # the least over the limit, then the best value; ties: the earliest start
        cols = np.arange(K)
        S[j], Si[j], OS[j] = cand[r, cols], i[r], np.minimum(omin, DEAD)
        S[j][OS[j] >= DEAD] = NEG
    endF = (OF[n] < OS[n]) | ((OF[n] == OS[n]) & (F[n] > S[n]))
    end = np.where(endF, F[n], S[n])
    o_end = np.where(endF, OF[n], OS[n])
    live = o_end < DEAD
    if not live.any():
        return None
    shares = np.arange(K) * g / total
    inband = np.abs(shares - c["share"]) <= c["share_band"] + 1e-9
    score = end - PULL * np.abs(shares - c["share"]) * total / fps
    dist = (np.abs(shares - c["share"]) - c["share_band"]) * total / g  # buckets off the band
    off = np.where(inband, 0, 1 + np.floor(np.maximum(0.0, dist)))
    # lexicographic: the least screen over max_screen_s (in frames), then the nearest the band (inside it: 0), then
    # the objective less the pull to the target, then the smaller face total
    ks = np.flatnonzero(live)
    order = ks[np.lexsort((ks, -score[ks], off[ks], o_end[ks]))]

    def plan(kk: int) -> tuple[list[tuple[int, int, str]], int]:
        cur = "F" if endF[kk] else "S"
        segs: list[tuple[int, int, str]] = []
        j, k, face = n, kk, 0
        while j > 0:
            i = int(Fi[j][k] if cur == "F" else Si[j][k])
            segs.append((i, j, "face" if cur == "F" else "screen"))
            if cur == "F":
                k -= int(round((fr[j] - fr[i]) / g))
                face += int(fr[j] - fr[i])
            j, cur = i, ("S" if cur == "F" else "F")
        segs.reverse()
        return segs, face

    # buckets round each beat's frames: a plan whose bucket is in the band is checked on its exact frames, and the
    # next candidate taken when it falls out
    first = None
    for kk in order[: max(64, K)]:
        segs, face = plan(int(kk))
        first = first or segs
        if not inband[kk] or abs(face / total - c["share"]) <= c["share_band"] + 1e-9:
            return segs if g == 1 else _repair(units, fr, segs, c, fps, total)
    return _repair(units, fr, first, c, fps, total)


def _repair(units: list[Unit], fr, segs: list[tuple[int, int, str]], c: dict, fps: float, total: int) -> list:  # noqa: ANN001
    """Coarse buckets (videos over ``BUCKETS`` frames) can miss the band: move the plan into it one sentence at a time
    (extend, shrink, add or drop a beat) or two within ``REPAIR_SPAN`` (a beat moves), each step legal, never adding
    screen over ``max_screen_s``, taking the step nearest the band (ties: the higher value, then the earlier
    sentence). If those local moves get stuck, a bucketed global DP finds the best-scoring reachable in-band total
    at the same minimum screen overrun and checks its reconstructed exact frames."""
    n = len(units)
    face = np.zeros(n, bool)
    for i, j, lay in segs:
        face[i:j] = lay == "face"
    forb = np.array([u.forbidden is not None for u in units])
    pin = np.array([u.pinned for u in units])
    val = np.array([u.value for u in units]) * np.diff(fr) / fps
    lo, hi = (c["share"] - c["share_band"]) * total, (c["share"] + c["share_band"]) * total

    def check(m: np.ndarray) -> tuple[bool, int, int]:
        edges = np.flatnonzero(np.diff(m.astype(np.int8))) + 1
        cuts = [0, *edges.tolist(), n]
        over = 0
        for r in range(len(cuts) - 1):
            i, j = cuts[r], cuts[r + 1]
            dur = (fr[j] - fr[i]) / fps
            if m[i]:
                if not (c["min_s"] - 1e-9 <= dur <= c["max_s"] + 1e-9) or forb[i:j].any():
                    return False, 0, 0
            else:
                if pin[i:j].any() or (0 < r < len(cuts) - 2 and dur < c["min_screen_s"] - 1e-9):
                    return False, 0, 0
                over += int(_screen_overrun(fr[j] - fr[i], c["max_screen_s"], fps))
        return True, over, int(np.diff(fr)[m].sum())

    def off(f: int) -> float:
        return max(0.0, lo - f, f - hi)

    ok, over, f = check(face)
    min_over = over
    while ok and off(f) > 1e-9:
        best = None
        for k in range(n):
            for k2 in range(k, min(n, k + 1 + REPAIR_SPAN)):  # one sentence, or two near each other (a beat moves)
                m = face.copy()
                m[k] = not m[k]
                if k2 > k:
                    m[k2] = not m[k2]
                ok2, over2, f2 = check(m)
                if ok2 and over2 <= over and off(f2) < off(f) - 1e-9:
                    key = (off(f2), -float(val[m].sum()), k, k2)
                    if best is None or key < best[0]:
                        best = (key, m, over2, f2)
        if best is None:
            break
        _, face, over, f = best
    if off(f) > 1e-9:
        exact = _band_plan(units, fr, c, fps, total, min_over)
        if exact is not None:
            return exact
    out, k = [], 0
    while k < n:
        m = k
        while m < n and face[m] == face[k]:
            m += 1
        out.append((k, m, "face" if face[k] else "screen"))
        k = m
    return out


def _band_plan(units: list[Unit], fr, c: dict, fps: float, total: int, max_over: int) -> list[tuple[int, int, str]] | None:  # noqa: ANN001
    """The best in-band plan with at most ``max_over`` frames of screen overrun.

    Exact backward reachability bitsets decide whether the band is feasible among the minimum-overrun plans. The
    score-carrying DP remains exact while its possible face-frame states times segment transitions fit ``BAND_WORK``
    and quantizes its objective search on longer takes. Every score state is pruned unless an exact in-band
    completion remains; if quantization nevertheless loses the final path, the reachability graph reconstructs one
    greedily. Segment starts are limited by the same face / screen stretch proof as ``_search``.
    """
    n = len(units)
    lo = max(0, math.ceil((c["share"] - c["share_band"]) * total - 1e-9))
    hi = min(total, math.floor((c["share"] + c["share_band"]) * total + 1e-9))
    if lo > hi:
        return None
    unit_frames = np.diff(fr)
    if int(unit_frames[[u.forbidden is None for u in units]].sum()) < lo:
        return None
    if int(unit_frames[[u.pinned for u in units]].sum()) > hi:
        return None
    B = fr / fps
    val = np.array([u.value for u in units], float)
    gain = np.concatenate([[0.0], np.cumsum(val * np.diff(B))])
    bad = np.concatenate([[0], np.cumsum([u.forbidden is not None for u in units])])
    pin = np.concatenate([[0], np.cumsum([u.pinned for u in units])])
    cap = int(round(c["max_screen_s"] * fps))
    mx, gap, tgap = c["max_s"], c["min_screen_s"], max(1.0, c["target_gap_s"])

    # A screen stretch longer than max_screen_s is useful only when no legal face beat fits inside it. Once a beat
    # can fit with min_screen_s on both sides, starting before that room can only add overrun. This is the bounded
    # transition window used by the main search as well.
    e0 = np.searchsorted(B, B[:-1] + c["min_s"] - 1e-9, side="left")
    e0c = np.minimum(e0, n)
    room = (e0 <= n) & (B[e0c] - B[:-1] <= mx + 1e-9) & (bad[e0c] == bad[:-1])
    a_s, b_s = B[:-1][room], B[e0c][room]
    order = np.argsort(b_s, kind="stable")
    a_s, b_s = np.maximum.accumulate(a_s[order]) if len(order) else a_s, b_s[order]

    face_starts: list[list[int]] = [[] for _ in range(n + 1)]
    screen_starts: list[list[int]] = [[] for _ in range(n + 1)]
    face_ends: list[list[int]] = [[] for _ in range(n + 1)]
    screen_ends: list[list[int]] = [[] for _ in range(n + 1)]
    transitions = 0
    for j in range(1, n + 1):
        first_face = int(np.searchsorted(B, B[j] - mx - 1e-9, side="left"))
        last_face = int(np.searchsorted(B, B[j] - c["min_s"] + 1e-9, side="right"))
        face_starts[j] = [
            i for i in range(first_face, min(j, last_face)) if c["min_s"] - 1e-9 <= B[j] - B[i] <= mx + 1e-9 and bad[j] == bad[i]
        ]

        first_screen = int(np.searchsorted(B, B[j] - c["max_screen_s"] - 1e-9, side="left"))
        k = int(np.searchsorted(b_s, B[j] - gap - 1e-9, side="right"))
        if k:
            first_screen = min(first_screen, int(np.searchsorted(B, a_s[k - 1] - gap - 1e-9, side="left")))
        else:
            first_screen = 0
        # A single stretch cannot consume more than the entire remaining overrun allowance.
        first_screen = max(first_screen, int(np.searchsorted(fr, fr[j] - cap - max_over, side="left")))
        screen_starts[j] = [
            i for i in range(first_screen, j) if pin[j] == pin[i] and (i == 0 or j == n or B[j] - B[i] >= gap - 1e-9)
        ]
        for i in face_starts[j]:
            face_ends[i].append(j)
        for i in screen_starts[j]:
            screen_ends[i].append(j)
        transitions += len(face_starts[j]) + len(screen_starts[j])

    # Restrict reachability to the first objective: globally minimum screen overrun. A suffix of a minimum-overrun
    # plan is itself a minimum-overrun suffix, so this leaves a boundary-only DAG and needs no overrun dimension.
    unreachable = total + max_over + 1
    suffix_face = [unreachable] * (n + 1)
    suffix_screen = [unreachable] * (n + 1)
    suffix_face[n] = suffix_screen[n] = 0
    for i in range(n - 1, -1, -1):
        suffix_face[i] = min((suffix_screen[j] for j in face_ends[i]), default=unreachable)
        suffix_screen[i] = min(
            (int(_screen_overrun(int(fr[j] - fr[i]), c["max_screen_s"], fps)) + suffix_face[j] for j in screen_ends[i]),
            default=unreachable,
        )
    minimum_over = min(suffix_face[0], suffix_screen[0])
    if minimum_over > max_over:
        return None

    # Bit k means that exactly k more face frames can be placed from this boundary to the end. Values above the
    # band's upper edge can never complete into the band and are clipped to keep hour-long bitsets small.
    reach_face = [0] * (n + 1)
    reach_screen = [0] * (n + 1)
    reach_face[n] = reach_screen[n] = 1
    useful = (1 << (hi + 1)) - 1
    for i in range(n - 1, -1, -1):
        bits = 0
        for j in face_ends[i]:
            if suffix_screen[j] == suffix_face[i]:
                bits |= reach_screen[j] << int(fr[j] - fr[i])
        reach_face[i] = bits & useful
        bits = 0
        for j in screen_ends[i]:
            excess = int(_screen_overrun(int(fr[j] - fr[i]), c["max_screen_s"], fps))
            if excess + suffix_face[j] == suffix_screen[i]:
                bits |= reach_face[j]
        reach_screen[i] = bits

    band_mask = ((1 << (hi - lo + 1)) - 1) << lo
    reach_start = 0
    if suffix_face[0] == minimum_over:
        reach_start |= reach_face[0]
    if suffix_screen[0] == minimum_over:
        reach_start |= reach_screen[0]
    if not reach_start & band_mask:
        return None

    def completes(reach: int, face: int) -> bool:
        """Whether this exact prefix face total has a suffix that finishes inside the band."""
        return face <= hi and bool(reach & (band_mask >> face))

    def viable(over: int, face: int, suffix: int, reach: int) -> bool:
        return over + suffix == minimum_over and completes(reach, face)

    exact = (hi + 1) * max(1, transitions) <= BAND_WORK
    share_step = 0.005 if c["share_band"] <= 0 else min(0.005, c["share_band"] / 4)
    quantum = 1 if exact else max(1, math.floor(total * share_step + 1e-9))

    def bucket(face: int) -> int:
        return face if exact else (face - lo) // quantum

    State = tuple[int, float, int, int, int]  # overrun, objective, previous boundary/face total, exact face frames
    Store = dict[int, dict[int, State]]  # bucket -> exact face frames -> state
    F: list[Store] = [{} for _ in range(n + 1)]
    S: list[Store] = [{} for _ in range(n + 1)]

    def rank(item: tuple[int, State]) -> tuple:
        face, state = item
        return state[0], -state[1], state[2], face

    def keep(states: Store, candidate: State) -> None:
        face = candidate[4]
        group = states.setdefault(bucket(face), {})
        old = group.get(face)
        if old is not None and rank((face, old)) <= rank((face, candidate)):
            return
        group[face] = candidate
        if exact or len(group) <= 3:
            return
        items = group.items()
        near_lo = min(items, key=lambda item: (abs(item[0] - lo), rank(item)))[0]
        near_hi = min(
            (item for item in group.items() if item[0] != near_lo),
            key=lambda item: (abs(item[0] - hi), rank(item)),
        )[0]
        best = min(group.items(), key=rank)[0]
        wanted = {near_lo, near_hi, best}
        states[bucket(face)] = {value: group[value] for value in wanted}

    def entries(states: Store):  # noqa: ANN202
        return (item for group in states.values() for item in group.items())

    def state_at(states: Store, face: int) -> State:
        return states[bucket(face)][face]

    initial: Store = {}
    keep(initial, (0, 0.0, 0, 0, 0))
    # Advance the score representative through its own lane. Letting an edge representative replace it upstream can
    # improve one approximate bucket locally while losing the score path that reaches a later exact total.
    best_initial = {bucket(0): (0, 0.0, 0, 0, 0)}
    best_F: list[dict[int, State]] = [{} for _ in range(n + 1)]
    best_S: list[dict[int, State]] = [{} for _ in range(n + 1)]

    def keep_best(states: dict[int, State], candidate: State) -> None:
        key = bucket(candidate[4])
        old = states.get(key)
        if old is None or rank((candidate[4], candidate)) < rank((old[4], old)):
            states[key] = candidate

    def protect_best(states: Store, best_states: dict[int, State]) -> None:
        if exact:
            return
        for key, candidate in best_states.items():
            face = candidate[4]
            group = states.setdefault(key, {})
            old = group.get(face)
            if old is None or rank((face, candidate)) < rank((face, old)):
                group[face] = candidate
            near_lo = min(group.items(), key=lambda item: (abs(item[0] - lo), rank(item)))[0]
            near_hi = min(
                (item for item in group.items() if item[0] != near_lo),
                key=lambda item: (abs(item[0] - hi), rank(item)),
                default=(near_lo, group[near_lo]),
            )[0]
            wanted = {near_lo, near_hi, face}
            states[key] = {value: group[value] for value in wanted}

    live_face = np.zeros(n + 1, bool)
    live_face[0] = True

    for j in range(1, n + 1):
        for i in face_starts[j]:
            dur = B[j] - B[i]
            frames = int(fr[j] - fr[i])
            bonus = (gain[j] - gain[i]) - HOLD * (dur / mx) ** 2 - SWITCH
            prev = initial if i == 0 else S[i]
            for previous_face, (over, score, _, _, previous_exact) in entries(prev):
                face = previous_exact + frames
                if viable(over, face, suffix_screen[j], reach_screen[j]):
                    keep(F[j], (over, score + bonus, i, previous_face, face))
            if not exact:
                best_prev = best_initial if i == 0 else best_S[i]
                for over, score, _, _, previous_face in best_prev.values():
                    face = previous_face + frames
                    if viable(over, face, suffix_screen[j], reach_screen[j]):
                        keep_best(best_F[j], (over, score + bonus, i, previous_face, face))
        protect_best(F[j], best_F[j])
        live_face[j] = bool(F[j])

        for i in screen_starts[j]:
            if not live_face[i]:
                continue
            dur = B[j] - B[i]
            excess = int(_screen_overrun(int(fr[j] - fr[i]), c["max_screen_s"], fps))
            cost = (c["spread"] * (dur / tgap) ** 2 if i > 0 and j < n else 0.0) + SWITCH
            prev = initial if i == 0 else F[i]
            for face, (over, score, _, _, _) in entries(prev):
                next_over = over + excess
                if viable(next_over, face, suffix_face[j], reach_face[j]):
                    keep(S[j], (next_over, score - cost, i, face, face))
            if not exact:
                best_prev = best_initial if i == 0 else best_F[i]
                for over, score, _, _, face in best_prev.values():
                    next_over = over + excess
                    if viable(next_over, face, suffix_face[j], reach_face[j]):
                        keep_best(best_S[j], (next_over, score - cost, i, face, face))
        protect_best(S[j], best_S[j])

    choices = []
    target = c["share"] * total
    for lay, states in (("screen", S[n]), ("face", F[n])):
        for face, (over, score, _, _, _) in entries(states):
            if lo <= face <= hi:
                adjusted = score - PULL * abs(face - target) / fps
                choices.append(((over, -adjusted, face, lay == "face"), face, lay))
    if not choices:
        # Quantization is allowed to approximate the objective, never feasibility. Each greedy choice retains an
        # exact in-band suffix; choosing the best local edge only decides which of those guaranteed paths to return.
        out: list[tuple[int, int, str]] = []
        i, face, lay = 0, 0, ""
        while i < n:
            candidates = []
            layouts = ("face", "screen") if not lay else (lay,)
            for candidate_layout in layouts:
                if candidate_layout == "face":
                    state_over = suffix_face[i]
                    if i == 0 and state_over != minimum_over:
                        continue
                    for j in face_ends[i]:
                        frames = int(fr[j] - fr[i])
                        if suffix_screen[j] != state_over or not completes(reach_screen[j], face + frames):
                            continue
                        dur = B[j] - B[i]
                        local = (gain[j] - gain[i]) - HOLD * (dur / mx) ** 2 - SWITCH
                        candidates.append((-local, j, candidate_layout, face + frames))
                else:
                    state_over = suffix_screen[i]
                    if i == 0 and state_over != minimum_over:
                        continue
                    for j in screen_ends[i]:
                        excess = int(_screen_overrun(int(fr[j] - fr[i]), c["max_screen_s"], fps))
                        if excess + suffix_face[j] != state_over or not completes(reach_face[j], face):
                            continue
                        dur = B[j] - B[i]
                        local = -((c["spread"] * (dur / tgap) ** 2 if i > 0 and j < n else 0.0) + SWITCH)
                        candidates.append((-local, j, candidate_layout, face))
            if not candidates:
                return None
            _, j, chosen_layout, face = min(candidates)
            out.append((i, j, chosen_layout))
            i, lay = j, ("screen" if chosen_layout == "face" else "face")
        return out
    _, face, lay = min(choices)

    out: list[tuple[int, int, str]] = []
    j = n
    while j:
        states = F if lay == "face" else S
        state = state_at(states[j], face)
        i, previous_face = state[2], state[3]
        out.append((i, j, lay))
        j, face, lay = i, previous_face, ("screen" if lay == "face" else "face")
    out.reverse()
    exact_face = sum(int(fr[j] - fr[i]) for i, j, lay in out if lay == "face")
    return out if lo <= exact_face <= hi else None


def _emit(res: Result, units: list[Unit], segs: list, fps: float, c: dict, total: int, vetoes: list[dict] | None) -> None:
    vs = [float(v["t"]) for v in vetoes or [] if v.get("hide", True) and v.get("t") is not None]
    timeline: list[dict] = []
    prev_screen = 0.0
    for i, j, lay in segs:
        f0 = 0 if i == 0 else units[i].f0
        f1 = total if j == len(units) else units[j - 1].f1
        seg_units = units[i:j]
        if lay == "face":
            src = round(seg_units[0].src0, 6)
            app = {
                "key": ["face", ms(src)],
                "f0": f0,
                "f1": f1,
                "out0": round(f0 / fps, 6),
                "out1": round(f1 / fps, 6),
                "src": src,
                "src1": round(seg_units[-1].src1, 6),
                "sids": [u.sid for u in seg_units],
                "text": " ".join(u.text for u in seg_units),
            }
            app["id"] = decision_key("layout", app["key"])
            app["reason"], app["cues"] = _reason(seg_units, prev_screen, c)
            if any(abs(t - src) < VETO_TOL for t in vs):
                res.dropped.append(app | {"dropped": f"vetoed in review ({app['id']})"})
                lay = "screen"
            else:
                res.appearances.append(app)
        if lay == "screen":
            prev_screen = (f1 - f0) / fps
        if timeline and timeline[-1]["layout"] == lay:
            timeline[-1]["f1"] = f1
        else:
            timeline.append({"layout": lay, "f0": f0, "f1": f1})
    for seg in timeline:
        seg["out0"], seg["out1"] = round(seg["f0"] / fps, 6), round(seg["f1"] / fps, 6)
    res.timeline = timeline
    face_frames = sum(a["f1"] - a["f0"] for a in res.appearances)
    exact_share = face_frames / total if total else 0.0
    res.share = round(exact_share, 6)
    longest = max((s["f1"] - s["f0"] for s in timeline if s["layout"] == "screen"), default=0) / fps
    if c["mode"] == "auto" and longest > c["max_screen_s"] + 1e-6:
        res.notes.append(
            f"a screen stretch of {longest:.0f} s is over layout.max_screen_s ({c['max_screen_s']:g} s): no allowed "
            "sentence to break it (B-roll, no face in the camera, or a review veto)"
        )
    if c["mode"] == "auto":
        ids = [a["id"] for a in res.appearances]
        if abs(exact_share - c["share"]) > c["share_band"] + 1e-9:
            res.warnings.append(
                {"what": f"face share {res.share:.0%} is outside {c['share']:.0%} +/- {c['share_band']:.0%}", "ids": ids}
            )
        if longest > c["max_screen_s"] + 1e-6:
            res.warnings.append({"what": res.notes[-1], "ids": ids})
        if c["close_beat"] and not any(a["f1"] / fps > float(total / fps) * (1 - c["outro_share"]) for a in res.appearances):
            res.warnings.append({"what": f"no face beat in the last {c['outro_share']:.0%} of the runtime", "ids": ids[-1:]})
    for u in units:
        if u.forbidden:
            res.dropped.append({"sid": u.sid, "out0": round(u.f0 / fps, 6), "out1": round(u.f1 / fps, 6), "dropped": u.forbidden})
    for a in res.appearances:
        res.considered.append(_record(a, True))
    for a in res.dropped:
        if "id" in a:
            res.considered.append(_record(a, False))


def _reason(seg: list[Unit], prev_screen: float, c: dict) -> tuple[str, list[str]]:
    """The appearance's reason: its strongest positive cue, else the screen stretch it breaks, else the share."""
    pos = [(cue["w"], -k, cue) for k, u in enumerate(seg) for cue in u.cues if cue["w"] > 0]
    cues = sorted({cue["cue"] for u in seg for cue in u.cues})
    best = max(pos, key=lambda x: (x[0], x[1]))[2] if pos else None
    if best is not None and best["w"] >= 0.3:
        return best["why"], cues
    if prev_screen >= c["target_gap_s"]:
        return f"face after {prev_screen:.0f} s of screen", cues
    if best is not None:
        return best["why"], cues
    return "face to keep the presenter in view (layout.share)", cues


def _record(a: dict, chosen: bool) -> dict:
    return {
        "subject": f"presenter full frame at {a['out0']:.2f} s",
        "candidates": [{"layout": "face", "out0": a["out0"], "out1": a["out1"]}, {"layout": "screen"}],
        "criteria": [
            "whole sentences",
            "cues (hook, opinion, section, close)",
            "demo / busy screen",
            "share",
            "max screen stretch",
            "review vetoes",
        ],
        "scores": [1.0, 0.0] if chosen else [0.0, 1.0],
        "chosen": {"layout": "face"} if chosen else None,
        "reason": a["reason"] if chosen else "screen: " + a["dropped"],
        "rejected": [] if chosen else [{"layout": "face"}],
        "confidence": 1.0,
        "decision_id": a["id"] if chosen else None,
    }


def layout_at(timeline: list[dict], f: int) -> str:
    """The layout of output frame ``f`` (``screen`` outside the timeline)."""
    return next((s["layout"] for s in timeline if int(s["f0"]) <= f < int(s["f1"])), "screen")


def face_ranges(doc: dict | None) -> list[tuple[int, int]]:
    """Output frame ranges ``[f0, f1)`` of the face layout in a layout.json document (empty without one)."""
    return [(int(s["f0"]), int(s["f1"])) for s in (doc or {}).get("timeline") or [] if s.get("layout") == "face"]


def fill_crop(
    face_track: dict | None, src_w: int, src_h: int, W: int, H: int, face_height: float = 0.0
) -> tuple[int, int, int, int]:
    """The camera crop ``(x, y, w, h)`` (camera px, even sizes) that fills a ``W`` x ``H`` frame: a window of the
    output's aspect, centred across on the median face, with the face centre ``FACE_Y`` down it. ``face_height`` > 0
    frames chest-up: the face box is that share of the crop's height (never more than ``MAX_ZOOM`` x into the camera);
    0 takes the largest window. Without a face track: the centre, the largest window."""
    boxes = [s["box"] for s in (face_track or {}).get("faces") or [] if s.get("box")]
    aspect = W / H
    if src_w / src_h >= aspect:
        h = float(src_h)
        w = min(float(src_w), h * aspect)
    else:
        w = float(src_w)
        h = min(float(src_h), w / aspect)
    fx, fy = 0.5, 0.45
    if boxes:
        fx = float(np.median([b[0] + b[2] / 2 for b in boxes]))
        fy = float(np.median([b[1] + b[3] / 2 for b in boxes]))
        if face_height > 0:
            want = float(np.median([b[3] for b in boxes])) * src_h / face_height
            s = min(1.0, max(1.0 / MAX_ZOOM, want / h))
            w, h = w * s, h * s
    wi, hi = max(2, int(w) // 2 * 2), max(2, int(h) // 2 * 2)
    x = int(round(min(max(0.0, fx * src_w - wi / 2), src_w - wi)))
    y = int(round(min(max(0.0, fy * src_h - FACE_Y * hi), src_h - hi)))
    return x, y, wi, hi
