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
3. **Solve** (``auto``). A dynamic programme over (unit boundary, face time so far) proposes alternating face / screen
   segments. Within the exact-work budget, the final ordering is exact and lexicographic: (1) the minimum achievable sum of screen
   frames over the shared, rounded ``max_screen_s`` cap; (2) among only those plans, an exact face-frame total inside
   ``share +/- share_band`` when one is reachable, otherwise the exact total nearest that band; (3) the best
   integer cue score, ``sum(cue_int * face frames)``; then (4) the best spacing score, including
   ``-(spread * x ** 2 + x ** 4 / 4)`` for an interior screen gap where ``x = seconds / target_gap_s``, the face-hold
   and switch costs, and a small pull toward the target share. Thus spacing cannot displace a cue, while ``spread``
   changes the relative weight of even gaps in the spacing tie-break. A face segment lasts ``min_s``..``max_s`` and holds no
   forbidden unit; a screen segment between two faces lasts at least ``min_screen_s`` and holds no pinned unit. A
   cheap up-front estimate counts the legal graph transitions across their possible face-frame states. Within its
   budget the unpruned legal graph is searched exactly. Above it, screen edges are pruned only when both the face and
   separating-screen minima round to at least one frame; otherwise the graph remains unpruned. A screen stretch only
   starts where a face segment can legally end. An exact suffix DAG computes rank (1), and backward bitsets restricted
   to that overrun compute rank (2). Above the budget only those two ranks remain exact: cue and spacing selection is
   approximate, using the best bucketed hint validated against the exact overrun and share ranks (or a validated
   reachable plan when no hint qualifies). The exact score includes ``PULL`` per second
   off the target, with the smaller face total breaking score ties. So whenever a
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
from heapq import heappop, heappush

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
BUCKETS = 4000  # face time is counted in at most this many buckets (one frame each on short videos)
FAST_BUCKETS = 1000  # above the exact-graph budget, bound the score-hint DP without changing either exact leading rank
EXACT_WORK_BUDGET = 600_000  # calibrated to keep exact cue/spacing search near 1.5 CPU seconds on the reference box
CUE_SCALE = 1000  # cue values are ranked in exact thousandths times integer face frames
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
    cue_int: int = 0  # value quantized to CUE_SCALE; plan cue scores are cue_int * face frames
    forbidden: str | None = None
    pinned: bool = False


def _frame_limit(seconds: float, fps: float) -> int:
    """A seconds limit in the frame domain used by every duration comparison."""
    return round(seconds * fps)


def _frames_at_most(frames, seconds: float, fps: float):  # noqa: ANN001, ANN202
    """Whether frame durations/positions are at most a rounded seconds limit."""
    return frames <= _frame_limit(seconds, fps)


def _frames_at_least(frames, seconds: float, fps: float):  # noqa: ANN001, ANN202
    """Whether frame durations/positions are at least a rounded seconds limit."""
    return frames >= _frame_limit(seconds, fps)


def _screen_overrun(frames, max_screen_s: float, fps: float):  # noqa: ANN001, ANN202
    """Frames in a screen stretch beyond its rounded frame limit."""
    return np.maximum(0, frames - _frame_limit(max_screen_s, fps))


def _gap_cost(duration: float, c: dict) -> float:
    """Convex interior-screen cost; spread changes its relative quadratic weight."""
    scaled = duration / max(1.0, c["target_gap_s"])
    return c["spread"] * scaled**2 + scaled**4 / 4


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
    fps: float,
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
        if _frame_limit(cfg["first_beat_s"], fps) <= 0 and (u.f0 < _frame_limit(cfg["hook_s"], fps) or k == 0):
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
        u.cue_int = round(u.value * CUE_SCALE)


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
    cue_units(units, c, float(runtime), chapters, fps, salience, activity)
    for u in units:
        a, b = u.f0 / fps, u.f1 / fps
        hit = next((w for x, y, w in blocked or [] if x < b - 1e-9 and a < y - 1e-9), None)
        if hit:
            u.forbidden = hit
        elif c["mode"] == "auto" and not _frames_at_least(u.f0, c["first_beat_s"], fps):
            u.forbidden = f"before layout.first_beat_s ({c['first_beat_s']:g} s): the opening stays on the screen"
        elif c["mode"] == "auto" and not _frames_at_most(u.f1 - u.f0, c["max_s"], fps):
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
        best = max(tail, key=lambda u: (u.cue_int, u.f0))
        best.pinned = True
    hook = units[0]
    if (
        c["mode"] == "auto" and _frame_limit(c["hook_s"], fps) > 0 and hook.forbidden is None
    ):  # wherever the first sentence starts
        # the face opens the video: the first kept sentence is a hard beat (alone when the next one would pass max_s)
        hook.pinned = True
    auto_plan = None
    if c["mode"] == "auto" and any(u.pinned for u in units):
        auto_plan = _search(units, fps, c, total)
        if auto_plan is None:
            for u in units[1:]:  # pins no plan can hold (a pinned run longer than max_s, or too close together): dropped,
                u.pinned = False  # the hook last
            if hook.pinned:
                auto_plan = _search(units, fps, c, total)
                if auto_plan is None:
                    hook.pinned = False
            res.notes.append("the pinned beats cannot all be held within layout.min_s / max_s / min_screen_s: pins ignored")
    if c["mode"] == "screen":
        segs = [(0, len(units), "screen")]
    elif c["mode"] == "face":
        segs = _runs(units, lambda u: u.forbidden is None)
    else:
        segs = auto_plan or _search(units, fps, c, total) or [(0, len(units), "screen")]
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


def _coarse_plans(
    units: list[Unit], fps: float, c: dict, total: int, limit: int = 512, *, fast: bool = False
) -> list[list[tuple[int, int, str]]]:
    """Bucketed tuple-score hints. Quantized share and overrun never decide the returned plan."""
    n = len(units)
    bucket_limit = min(BUCKETS, FAST_BUCKETS) if fast else BUCKETS
    g = max(1, math.ceil(total / bucket_limit))
    K = total // g + 2
    fr = np.array([units[0].f0] + [u.f1 for u in units], np.int64)
    fr[0], fr[-1] = 0, total
    B = fr / fps
    val = np.array([u.cue_int for u in units], np.int64)
    gain = np.concatenate([np.zeros(1, np.int64), np.cumsum(val * np.diff(fr), dtype=np.int64)])
    bad = np.concatenate([[0], np.cumsum([u.forbidden is not None for u in units])])
    pin = np.concatenate([[0], np.cumsum([u.pinned for u in units])])
    mn, mx = c["min_s"], c["max_s"]
    gap, over, tgap = c["min_screen_s"], c["max_screen_s"], max(1.0, c["target_gap_s"])
    mn_frames, mx_frames = _frame_limit(mn, fps), _frame_limit(mx, fps)
    gap_frames, over_frames = _frame_limit(gap, fps), _frame_limit(over, fps)
    CUE_DEAD, NEG, DEAD = np.iinfo(np.int64).min, -1e18, np.int32(2**30)
    start = np.full(K, CUE_DEAD, np.int64)
    start[0] = 0
    estart = np.full(K, NEG, np.float32)
    estart[0] = 0.0
    ostart = np.full(K, DEAD, np.int32)
    ostart[0] = 0
    idx = np.int16 if n < 2**15 else np.int32
    F = np.full((n + 1, K), CUE_DEAD, np.int64)  # exact cue score ending with face, by face buckets so far
    S = np.full((n + 1, K), CUE_DEAD, np.int64)  # ... with a screen segment
    EF = np.full((n + 1, K), NEG, np.float32)  # spacing/hold score for the cue winner
    ES = np.full((n + 1, K), NEG, np.float32)
    OF = np.full((n + 1, K), DEAD, np.int32)  # frames of screen over max_screen_s on that path (ranked first)
    OS = np.full((n + 1, K), DEAD, np.int32)
    Fi = np.zeros((n + 1, K), idx)
    Si = np.zeros((n + 1, K), idx)
    # Inserting a beat strictly lowers overrun only when it leaves a positive-frame screen segment on both sides.
    # With either rounded minimum at zero it can instead merge with an adjacent face span, so retain every edge.
    prune_screen = mn_frames > 0 and gap_frames > 0
    if prune_screen:
        e0 = np.searchsorted(fr, fr[:-1] + mn_frames, side="left")
        e0c = np.minimum(e0, n)
        room = (e0 <= n) & (fr[e0c] - fr[:-1] <= mx_frames) & (bad[e0c] == bad[:-1])
        a_f, b_f = fr[:-1][room], fr[e0c][room]
        o = np.argsort(b_f, kind="stable")
        a_f, b_f = np.maximum.accumulate(a_f[o]) if len(o) else a_f, b_f[o]
    else:
        a_f = b_f = np.empty(0, dtype=np.int64)
    liveF = np.zeros(n + 1, bool)  # a face segment can end at this boundary (the start counts as one)
    liveF[0] = True
    for j in range(1, n + 1):
        # face [i, j): after a screen segment ending at i (or the start); its frames move the bucket on
        best = np.full(K, CUE_DEAD, np.int64)
        even, arg, bo = np.full(K, NEG, np.float32), np.zeros(K, idx), np.full(K, DEAD, np.int32)
        for i in range(j - 1, -1, -1):
            frames = fr[j] - fr[i]
            dur = B[j] - B[i]
            if frames > mx_frames:
                break
            if frames < mn_frames or bad[j] - bad[i]:
                continue
            prev, pe, po = (start, estart, ostart) if i == 0 else (S[i], ES[i], OS[i])
            sh = int(round((fr[j] - fr[i]) / g))
            if sh >= K:
                continue
            cand = np.full(K - sh, CUE_DEAD, np.int64)
            reachable = po[: K - sh] < DEAD
            cand[reachable] = prev[: K - sh][reachable] + (gain[j] - gain[i])
            ce = pe[: K - sh] - HOLD * (dur / mx) ** 2 - SWITCH
            co = po[: K - sh]
            bs, be, ao, bt = best[sh:], even[sh:], bo[sh:], arg[sh:]  # views: updated in place
            better = (co < ao) | ((co == ao) & ((cand > bs) | ((cand == bs) & (ce >= be))))
            bs[better], be[better], ao[better], bt[better] = cand[better], ce[better], co[better], i
        best[bo == DEAD] = CUE_DEAD
        even[bo == DEAD] = NEG
        F[j], EF[j], Fi[j], OF[j] = best, even, arg, bo
        liveF[j] = bool((bo < DEAD).any())
        # screen [i, j): after a face segment ending at i (or the start); short only at either end
        lo = int(np.searchsorted(fr, fr[j] - over_frames, side="left"))  # from here on: not over max_screen_s
        k = int(np.searchsorted(b_f, fr[j] - gap_frames, side="right"))
        if k:
            lo = min(lo, int(np.searchsorted(fr, a_f[k - 1] - gap_frames, side="left")))
        else:
            lo = 0
        i = lo + np.flatnonzero(liveF[lo:j])  # only where a face segment can end (or the start): a no-face hour
        if not len(i):  # searches one start, not every boundary before it
            continue
        dur = B[j] - B[i]
        ok = (pin[j] - pin[i] == 0) & ((fr[j] - fr[i] >= gap_frames) | (i == 0) | (j == n))
        inner = (i > 0) & (j < n)
        excess = _screen_overrun(fr[j] - fr[i], over, fps)
        scaled = dur / tgap
        cost = np.where(inner, c["spread"] * scaled**2 + scaled**4 / 4, 0.0) + SWITCH
        if i[0]:  # what precedes a screen segment starting at i: a face segment ending there
            prev, pe, po = F[i], EF[i], OF[i]
        else:  # ... or the start of the video
            prev = np.vstack([start[None, :], F[i[1:]]])
            pe = np.vstack([estart[None, :], EF[i[1:]]])
            po = np.vstack([ostart[None, :], OF[i[1:]]])
        oc = np.where(ok[:, None] & (po < DEAD), po + excess[:, None].astype(np.int32), DEAD)
        omin = oc.min(axis=0)
        cues = np.where(oc == omin[None, :], prev, CUE_DEAD)
        best_cue = cues.max(axis=0)
        cand = np.where((oc == omin[None, :]) & (cues == best_cue[None, :]), pe - cost[:, None], NEG)
        cand[:, omin >= DEAD] = NEG
        r = np.argmax(cand, axis=0)  # least overrun, most cue value, then evenness; ties: earliest start
        cols = np.arange(K)
        S[j], ES[j], Si[j], OS[j] = cues[r, cols], cand[r, cols], i[r], np.minimum(omin, DEAD)
        S[j][OS[j] >= DEAD] = CUE_DEAD
        ES[j][OS[j] >= DEAD] = NEG
    endF = (OF[n] < OS[n]) | ((OF[n] == OS[n]) & ((F[n] > S[n]) | ((F[n] == S[n]) & (EF[n] > ES[n]))))
    cue = np.where(endF, F[n], S[n])
    even = np.where(endF, EF[n], ES[n])
    o_end = np.where(endF, OF[n], OS[n])
    live = o_end < DEAD
    if not live.any():
        return []
    shares = np.arange(K) * g / total
    inband = np.abs(shares - c["share"]) <= c["share_band"] + 1e-9
    score = even - PULL * np.abs(shares - c["share"]) * total / fps
    dist = (np.abs(shares - c["share"]) - c["share_band"]) * total / g  # buckets off the band
    off = np.where(inband, 0, 1 + np.floor(np.maximum(0.0, dist)))
    # lexicographic: the least screen over max_screen_s (in frames), then the nearest the band (inside it: 0), then
    # the cue score, then the spacing objective less the pull to the target, then the smaller face total
    ks = np.flatnonzero(live)
    order = ks[np.lexsort((ks, -score[ks], -cue[ks], off[ks], o_end[ks]))]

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

    return [plan(int(k))[0] for k in order[:limit]]


def _coarse_plan(units: list[Unit], fps: float, c: dict, total: int) -> list[tuple[int, int, str]] | None:
    """The first bucketed hint (compatibility wrapper for focused tests)."""
    plans = _coarse_plans(units, fps, c, total, 1)
    return plans[0] if plans else None


def _search(units: list[Unit], fps: float, c: dict, total: int) -> list[tuple[int, int, str]] | None:
    """Return the lexicographic winner, using the unpruned reference graph throughout the exact work budget."""
    fr = np.array([units[0].f0] + [u.f1 for u in units], np.int64)
    fr[0], fr[-1] = 0, total
    exact = _exact_work_estimate(units, fr, c, fps) <= EXACT_WORK_BUDGET
    hints = [] if exact else _coarse_plans(units, fps, c, total, fast=True)
    return _band_plan(units, fr, c, fps, total, total, hints=hints, prune=not exact, accept_hint=not exact)


@dataclass
class _PlanGraph:
    """Legal segment edges used by all four exact ordering ranks."""

    fr: np.ndarray
    seconds: np.ndarray
    gain: np.ndarray
    face_ends: list[list[int]]
    screen_ends: list[list[int]]


def _exact_work_estimate(units: list[Unit], fr: np.ndarray, c: dict, fps: float) -> int:
    """Cheap upper estimate of exact lane relaxations: legal transitions across frame-domain states.

    At boundary ``i``, either lane can have used any integer face total from zero through ``fr[i]``. Each legal
    outgoing edge may therefore be relaxed once for every one of those states. Count the edges without allocating the
    unpruned graph; this stays quadratic in unit boundaries rather than in video frames.
    """
    n = len(units)
    bad = np.concatenate([[0], np.cumsum([unit.forbidden is not None for unit in units])])
    pin = np.concatenate([[0], np.cumsum([unit.pinned for unit in units])])
    min_frames, max_frames = _frame_limit(c["min_s"], fps), _frame_limit(c["max_s"], fps)
    min_screen_frames = _frame_limit(c["min_screen_s"], fps)
    face_out = [0] * (n + 1)
    can_end_face = [False] * (n + 1)
    for j in range(1, n + 1):
        first = int(np.searchsorted(fr, fr[j] - max_frames, side="left"))
        last = int(np.searchsorted(fr, fr[j] - min_frames, side="right"))
        for i in range(first, min(j, last)):
            frames = int(fr[j] - fr[i])
            if frames >= min_frames and frames <= max_frames and bad[j] == bad[i]:
                face_out[i] += 1
                can_end_face[j] = True

    screen_out = [0] * (n + 1)
    for j in range(1, n + 1):
        if j < n and not face_out[j]:
            continue
        for i in range(j):
            if i and not can_end_face[i]:
                continue
            frames = int(fr[j] - fr[i])
            if pin[j] == pin[i] and (frames >= min_screen_frames or i == 0 or j == n):
                screen_out[i] += 1
    return sum((int(fr[i]) + 1) * (face_out[i] + screen_out[i]) for i in range(n))


def _plan_graph(units: list[Unit], fr: np.ndarray, c: dict, fps: float, *, prune: bool = False) -> _PlanGraph:
    """Build the alternating-segment DAG; the default is the unpruned frame-domain reference graph."""
    n = len(units)
    seconds = fr / fps
    values = np.array([unit.cue_int for unit in units], np.int64)
    gain = np.concatenate([np.zeros(1, np.int64), np.cumsum(values * np.diff(fr), dtype=np.int64)])
    bad = np.concatenate([[0], np.cumsum([unit.forbidden is not None for unit in units])])
    pin = np.concatenate([[0], np.cumsum([unit.pinned for unit in units])])
    min_frames, max_frames = _frame_limit(c["min_s"], fps), _frame_limit(c["max_s"], fps)
    min_screen_frames = _frame_limit(c["min_screen_s"], fps)
    max_screen_frames = _frame_limit(c["max_screen_s"], fps)

    face_starts: list[list[int]] = [[] for _ in range(n + 1)]
    face_ends: list[list[int]] = [[] for _ in range(n + 1)]
    for j in range(1, n + 1):
        first = int(np.searchsorted(fr, fr[j] - max_frames, side="left"))
        last = int(np.searchsorted(fr, fr[j] - min_frames, side="right"))
        face_starts[j] = [
            i
            for i in range(first, min(j, last))
            if _frames_at_least(fr[j] - fr[i], c["min_s"], fps)
            and _frames_at_most(fr[j] - fr[i], c["max_s"], fps)
            and bad[j] == bad[i]
        ]
        for i in face_starts[j]:
            face_ends[i].append(j)

    # The room-for-a-beat proof requires positive-frame face and screen separators. Otherwise a nominal separator can
    # disappear and the inserted beat can merge with its neighbour; disabling the window keeps the full exact graph.
    prune_screen = prune and min_frames > 0 and min_screen_frames > 0
    if prune_screen:
        shortest = np.searchsorted(fr, fr[:-1] + min_frames, side="left")
        clipped = np.minimum(shortest, n)
        room = (shortest <= n) & (fr[clipped] - fr[:-1] <= max_frames) & (bad[clipped] == bad[:-1])
        room_starts, room_ends = fr[:-1][room], fr[clipped][room]
        order = np.argsort(room_ends, kind="stable")
        room_starts = np.maximum.accumulate(room_starts[order]) if len(order) else room_starts
        room_ends = room_ends[order]
    else:
        room_starts = room_ends = np.empty(0, dtype=np.int64)

    screen_ends: list[list[int]] = [[] for _ in range(n + 1)]
    can_end_face = [bool(starts) for starts in face_starts]
    for j in range(1, n + 1):
        if j < n and not face_ends[j]:
            continue
        first = 0
        if prune_screen:
            first = int(np.searchsorted(fr, fr[j] - max_screen_frames, side="left"))
            k = int(np.searchsorted(room_ends, fr[j] - min_screen_frames, side="right"))
            if k:
                first = min(
                    first,
                    int(np.searchsorted(fr, room_starts[k - 1] - min_screen_frames, side="left")),
                )
            else:
                first = 0
        for i in range(first, j):
            if i and not can_end_face[i]:
                continue
            if pin[j] != pin[i] or (i > 0 and j < n and not _frames_at_least(fr[j] - fr[i], c["min_screen_s"], fps)):
                continue
            screen_ends[i].append(j)
    return _PlanGraph(fr, seconds, gain, face_ends, screen_ends)


def _minimum_overrun(graph: _PlanGraph, c: dict, fps: float) -> tuple[int, list[int], list[int]]:
    """Exact minimum screen overrun in frames, plus the two alternating suffix tables that prove it."""
    n = len(graph.fr) - 1
    unreachable = int(graph.fr[-1]) + 1
    face = [unreachable] * (n + 1)
    screen = [unreachable] * (n + 1)
    face[n] = screen[n] = 0
    for i in range(n - 1, -1, -1):
        face[i] = min((screen[j] for j in graph.face_ends[i]), default=unreachable)
        screen[i] = min(
            (
                int(_screen_overrun(int(graph.fr[j] - graph.fr[i]), c["max_screen_s"], fps)) + face[j]
                for j in graph.screen_ends[i]
            ),
            default=unreachable,
        )
    return min(face[0], screen[0]), face, screen


def _minimum_reach(
    graph: _PlanGraph,
    c: dict,
    fps: float,
    minimum: int,
    suffix_face: list[int],
    suffix_screen: list[int],
) -> tuple[list[int], list[int], int]:
    """Exact face-frame bitsets for only the plans at ``minimum`` overrun."""
    n = len(graph.fr) - 1
    reach_face = [0] * (n + 1)
    reach_screen = [0] * (n + 1)
    reach_face[n] = reach_screen[n] = 1
    useful = (1 << (int(graph.fr[-1]) + 1)) - 1
    for i in range(n - 1, -1, -1):
        bits = 0
        for j in graph.face_ends[i]:
            if suffix_screen[j] == suffix_face[i]:
                bits |= reach_screen[j] << int(graph.fr[j] - graph.fr[i])
        reach_face[i] = bits & useful
        bits = 0
        for j in graph.screen_ends[i]:
            excess = int(_screen_overrun(int(graph.fr[j] - graph.fr[i]), c["max_screen_s"], fps))
            if excess + suffix_face[j] == suffix_screen[i]:
                bits |= reach_face[j]
        reach_screen[i] = bits
    start = 0
    if suffix_face[0] == minimum:
        start |= reach_face[0]
    if suffix_screen[0] == minimum:
        start |= reach_screen[0]
    return reach_face, reach_screen, start


def _range_mask(lo: int, hi: int) -> int:
    """Bits ``lo..hi`` inclusive."""
    return 0 if lo > hi else ((1 << (hi - lo + 1)) - 1) << lo


def _wanted_totals(reachable: int, c: dict, total: int) -> int:
    """Reachable exact face totals at rank two: in-band if any, otherwise exactly nearest to the band."""
    lo = (c["share"] - c["share_band"]) * total
    hi = (c["share"] + c["share_band"]) * total
    first = max(0, math.ceil(lo - 1e-9))
    last = min(total, math.floor(hi + 1e-9))
    in_band = reachable & _range_mask(first, last)
    if in_band:
        return in_band

    choices: list[tuple[float, int]] = []
    below_last = min(total, math.ceil(lo - 1e-9) - 1)
    if below_last >= 0:
        below = reachable & ((1 << (below_last + 1)) - 1)
        if below:
            face = below.bit_length() - 1
            choices.append((max(0.0, lo - face, face - hi), face))
    above_first = max(0, math.floor(hi + 1e-9) + 1)
    if above_first <= total:
        above = reachable >> above_first
        if above:
            face = above_first + ((above & -above).bit_length() - 1)
            choices.append((max(0.0, lo - face, face - hi), face))
    if not choices:
        return 0
    distance = min(item[0] for item in choices)
    return sum(1 << face for off, face in choices if abs(off - distance) <= 1e-9)


def _reachable_plan(
    graph: _PlanGraph,
    c: dict,
    fps: float,
    minimum: int,
    suffix_face: list[int],
    suffix_screen: list[int],
    reach_face: list[int],
    reach_screen: list[int],
    wanted: int,
) -> list[tuple[int, int, str]]:
    """A rank-one/two exact plan used when the above-budget score hints miss every wanted exact total."""
    n = len(graph.fr) - 1
    target = c["share"] * int(graph.fr[-1])
    pivot = min(int(graph.fr[-1]), max(0, math.floor(target)))
    candidates = []
    below = wanted & ((1 << (pivot + 1)) - 1)
    if below:
        face = below.bit_length() - 1
        candidates.append((abs(face - target), face))
    above = wanted >> (pivot + 1)
    if above:
        face = pivot + 1 + ((above & -above).bit_length() - 1)
        candidates.append((abs(face - target), face))
    remaining = min(candidates)[1]

    starts = []
    if suffix_face[0] == minimum and (reach_face[0] >> remaining) & 1:
        starts.append((int(graph.gain[-1]), 0))
    if suffix_screen[0] == minimum and (reach_screen[0] >> remaining) & 1:
        starts.append((0, 1))
    _, layout = max(starts)
    plan = []
    i = 0
    while i < n:
        if layout == 0:
            edges = []
            for j in graph.face_ends[i]:
                frames = int(graph.fr[j] - graph.fr[i])
                if frames <= remaining and suffix_screen[j] == suffix_face[i] and (reach_screen[j] >> (remaining - frames)) & 1:
                    edges.append((int(graph.gain[j] - graph.gain[i]), -j, j, frames))
            _, _, j, frames = max(edges)
            plan.append((i, j, "face"))
            remaining -= frames
        else:
            edges = []
            for j in graph.screen_ends[i]:
                excess = int(_screen_overrun(int(graph.fr[j] - graph.fr[i]), c["max_screen_s"], fps))
                if excess + suffix_face[j] == suffix_screen[i] and (reach_face[j] >> remaining) & 1:
                    edges.append((-j, j))
            _, j = max(edges)
            plan.append((i, j, "screen"))
        i, layout = j, 1 - layout
    return plan


Score = tuple[int, float]


_SCORE_DEAD: Score = (-(1 << 100), float("-inf"))
_SCORE_ZERO: Score = (0, 0.0)


def _score_add(left: Score, right: Score) -> Score:
    """Add cue and spacing lanes without ever collapsing them into one float."""
    if left == _SCORE_DEAD or right == _SCORE_DEAD:
        return _SCORE_DEAD
    return left[0] + right[0], left[1] + right[1]


def _score_better(left: Score, right: Score) -> bool:
    return left[0] > right[0] or (left[0] == right[0] and left[1] > right[1] + 1e-12)


def _score_no_better(left: Score, right: Score) -> bool:
    return left[0] < right[0] or (left[0] == right[0] and left[1] <= right[1] + 1e-12)


def _plan_metrics(
    graph: _PlanGraph,
    segs: list[tuple[int, int, str]],
    c: dict,
    fps: float,
) -> tuple[int, int, Score]:
    """Exact overrun frames, face frames, and separate integer-cue/spacing scores for a plan."""
    n = len(graph.fr) - 1
    overrun, face = 0, 0
    score = _SCORE_ZERO
    for i, j, layout in segs:
        duration = graph.seconds[j] - graph.seconds[i]
        if layout == "face":
            frames = int(graph.fr[j] - graph.fr[i])
            face += frames
            local = (
                int(graph.gain[j] - graph.gain[i]),
                -HOLD * (duration / c["max_s"]) ** 2 - SWITCH,
            )
        else:
            overrun += int(_screen_overrun(int(graph.fr[j] - graph.fr[i]), c["max_screen_s"], fps))
            local = (0, -((_gap_cost(duration, c) if i > 0 and j < n else 0.0) + SWITCH))
        score = _score_add(score, local)
    return overrun, face, score


def _best_lane(
    graph: _PlanGraph,
    c: dict,
    fps: float,
    minimum: int,
    suffix_face: list[int],
    suffix_screen: list[int],
    reach_face: list[int],
    reach_screen: list[int],
    wanted: int,
    sign: int,
    hint: list[tuple[int, int, str]] | None,
) -> tuple[list[tuple[int, int, str]], Score, int] | None:
    """Exact cue/spacing winner in one linear half of the share pull, using reachability-pruned A*."""
    n = len(graph.fr) - 1
    wanted_min = (wanted & -wanted).bit_length() - 1
    wanted_max = wanted.bit_length() - 1
    pull = sign * PULL / fps

    def face_local(i: int, j: int, lam: float = 0.0) -> Score:
        duration = graph.seconds[j] - graph.seconds[i]
        frames = int(graph.fr[j] - graph.fr[i])
        return (
            int(graph.gain[j] - graph.gain[i]),
            -HOLD * (duration / c["max_s"]) ** 2 - SWITCH + (pull + lam) * frames,
        )

    def screen_local(i: int, j: int) -> Score:
        duration = graph.seconds[j] - graph.seconds[i]
        return 0, -((_gap_cost(duration, c) if i > 0 and j < n else 0.0) + SWITCH)

    def suffix_scores(lam: float) -> tuple[list[Score], list[Score]]:
        best_face = [_SCORE_DEAD] * (n + 1)
        best_screen = [_SCORE_DEAD] * (n + 1)
        best_face[n] = best_screen[n] = _SCORE_ZERO
        for i in range(n - 1, -1, -1):
            best_face[i] = max(
                (
                    _score_add(face_local(i, j, lam), best_screen[j])
                    for j in graph.face_ends[i]
                    if suffix_screen[j] == suffix_face[i] and best_screen[j] != _SCORE_DEAD
                ),
                default=_SCORE_DEAD,
            )
            best_screen[i] = max(
                (
                    _score_add(screen_local(i, j), best_face[j])
                    for j in graph.screen_ends[i]
                    if int(_screen_overrun(int(graph.fr[j] - graph.fr[i]), c["max_screen_s"], fps)) + suffix_face[j]
                    == suffix_screen[i]
                    and best_face[j] != _SCORE_DEAD
                ),
                default=_SCORE_DEAD,
            )
        return best_face, best_screen

    best_face, best_screen = suffix_scores(0.0)

    # Each tuple bound keeps cue exact and applies its Lagrange multiplier only to spacing. For the maximum-cue lane,
    # subtracting lambda times the required remaining face frames is an admissible spacing bound.
    suffix_bounds: list[tuple[float, list[Score], list[Score]]] = [(0.0, best_face, best_screen)]
    for lam in (
        -0.128,
        -0.064,
        -0.032,
        -0.016,
        -0.008,
        -0.004,
        -0.002,
        -0.001,
        0.001,
        0.002,
        0.004,
        0.008,
        0.016,
        0.032,
        0.064,
        0.128,
    ):
        bound_face, bound_screen = suffix_scores(lam)
        suffix_bounds.append((lam, bound_face, bound_screen))

    def crossing_bound(
        lam: float,
    ) -> tuple[list[Score], list[Score], int, list[tuple[int, int, str]], Score]:
        bound_face = [_SCORE_DEAD] * (n + 1)
        bound_screen = [_SCORE_DEAD] * (n + 1)
        frames_face = [0] * (n + 1)
        frames_screen = [0] * (n + 1)
        bound_face[n] = bound_screen[n] = _SCORE_ZERO
        for i in range(n - 1, -1, -1):
            candidates = [
                (
                    _score_add(face_local(i, j, lam), bound_screen[j]),
                    int(graph.fr[j] - graph.fr[i]) + frames_screen[j],
                )
                for j in graph.face_ends[i]
                if suffix_screen[j] == suffix_face[i] and bound_screen[j] != _SCORE_DEAD
            ]
            if candidates:
                bound_face[i], frames_face[i] = max(candidates)
            candidates = [
                (_score_add(screen_local(i, j), bound_face[j]), frames_face[j])
                for j in graph.screen_ends[i]
                if int(_screen_overrun(int(graph.fr[j] - graph.fr[i]), c["max_screen_s"], fps)) + suffix_face[j]
                == suffix_screen[i]
                and bound_face[j] != _SCORE_DEAD
            ]
            if candidates:
                bound_screen[i], frames_screen[i] = max(candidates)

        starts = []
        if suffix_face[0] == minimum:
            starts.append((bound_face[0], frames_face[0], 0))
        if suffix_screen[0] == minimum:
            starts.append((bound_screen[0], frames_screen[0], 1))
        modified, frames, layout = max(starts)
        plan = []
        i = 0
        while i < n:
            if layout == 0:
                candidates = [
                    (_score_add(face_local(i, j, lam), bound_screen[j]), -j, j, "face")
                    for j in graph.face_ends[i]
                    if suffix_screen[j] == suffix_face[i] and bound_screen[j] != _SCORE_DEAD
                ]
            else:
                candidates = [
                    (_score_add(screen_local(i, j), bound_face[j]), -j, j, "screen")
                    for j in graph.screen_ends[i]
                    if int(_screen_overrun(int(graph.fr[j] - graph.fr[i]), c["max_screen_s"], fps)) + suffix_face[j]
                    == suffix_screen[i]
                    and bound_face[j] != _SCORE_DEAD
                ]
            _, _, j, chosen = max(candidates)
            plan.append((i, j, chosen))
            i, layout = j, 1 - layout
        unmodified = modified[0], modified[1] - lam * frames
        return bound_face, bound_screen, frames, plan, unmodified

    low, high = -0.5, 0.5
    goal = (wanted_min + wanted_max) // 2
    dual_hints: list[tuple[Score, int, list[tuple[int, int, str]]]] = []
    for _ in range(20):
        lam = (low + high) / 2
        bound_face, bound_screen, frames, plan, score = crossing_bound(lam)
        suffix_bounds.append((lam, bound_face, bound_screen))
        if (wanted >> frames) & 1:
            dual_hints.append((score, frames, plan))
        if frames < goal:
            low = lam
        else:
            high = lam

    def completes(reach: int, face: int) -> bool:
        return face <= int(graph.fr[-1]) and bool(reach & (wanted >> face))

    incumbent = _SCORE_DEAD
    incumbent_plan = None
    incumbent_face = 0
    if hint is not None:
        overrun, face, raw = _plan_metrics(graph, hint, c, fps)
        if overrun == minimum and (wanted >> face) & 1:
            incumbent = _score_add(raw, (0, pull * face))
            incumbent_plan, incumbent_face = hint, face
    if dual_hints:
        score, face, plan = max(dual_hints, key=lambda item: (item[0], -item[1]))
        if _score_better(score, incumbent):
            incumbent, incumbent_face, incumbent_plan = score, face, plan

    # Seed branch-and-bound with an exact-total greedy path. Reachability keeps every step within the wanted totals,
    # while tuple suffix scores ensure a spacing gain can never compensate for a cue loss.
    starts = []
    if suffix_face[0] == minimum and completes(reach_face[0], 0):
        starts.append((best_face[0], 0))
    if suffix_screen[0] == minimum and completes(reach_screen[0], 0):
        starts.append((best_screen[0], 1))
    if starts:
        _, layout = max(starts)
        greedy: list[tuple[int, int, str]] = []
        i = face = 0
        score = _SCORE_ZERO
        while i < n:
            if layout == 0:
                candidates = []
                for j in graph.face_ends[i]:
                    if suffix_screen[j] != suffix_face[i]:
                        continue
                    frames = int(graph.fr[j] - graph.fr[i])
                    if not completes(reach_screen[j], face + frames):
                        continue
                    local = face_local(i, j)
                    candidates.append((_score_add(local, best_screen[j]), -j, j, "face", face + frames, local))
            else:
                candidates = []
                for j in graph.screen_ends[i]:
                    excess = int(_screen_overrun(int(graph.fr[j] - graph.fr[i]), c["max_screen_s"], fps))
                    if excess + suffix_face[j] != suffix_screen[i] or not completes(reach_face[j], face):
                        continue
                    local = screen_local(i, j)
                    candidates.append((_score_add(local, best_face[j]), -j, j, "screen", face, local))
            if not candidates:
                break
            _, _, j, chosen, face, local = max(candidates)
            greedy.append((i, j, chosen))
            score = _score_add(score, local)
            i, layout = j, 1 - layout
        if i == n and (_score_better(score, incumbent) or (not _score_better(incumbent, score) and face < incumbent_face)):
            incumbent, incumbent_plan, incumbent_face = score, greedy, face

    # node: parent, incoming edge, boundary, next layout (0 face / 1 screen), face frames, tuple prefix score
    nodes: list[tuple[int, tuple[int, int, str] | None, int, int, int, Score]] = []
    heap: list[tuple[int, float, int, int]] = []
    seen: dict[tuple[int, int, int], Score] = {}
    serial = 0

    def push(
        parent: int,
        edge: tuple[int, int, str] | None,
        i: int,
        layout: int,
        face: int,
        score: Score,
    ) -> None:
        nonlocal serial
        reach = reach_face[i] if layout == 0 else reach_screen[i]
        possible = reach & (wanted >> face) if face <= int(graph.fr[-1]) else 0
        if not possible:
            return
        suffix = best_face[i] if layout == 0 else best_screen[i]
        if suffix == _SCORE_DEAD:
            return
        upper = _score_add(score, suffix)
        remaining_min = (possible & -possible).bit_length() - 1
        remaining_max = possible.bit_length() - 1
        for lam, bound_face, bound_screen in suffix_bounds[1:]:
            bound = bound_face[i] if layout == 0 else bound_screen[i]
            remaining = remaining_min if lam > 0 else remaining_max
            combined = _score_add(score, bound)
            candidate = combined[0], combined[1] - lam * remaining
            upper = min(upper, candidate)
        if _score_no_better(upper, incumbent):
            return
        state = (i, layout, face)
        previous = seen.get(state)
        if previous is not None and _score_no_better(score, previous):
            return
        seen[state] = score
        nodes.append((parent, edge, i, layout, face, score))
        heappush(heap, (-upper[0], -upper[1], serial, len(nodes) - 1))
        serial += 1

    if suffix_face[0] == minimum:
        push(-1, None, 0, 0, 0, _SCORE_ZERO)
    if suffix_screen[0] == minimum:
        push(-1, None, 0, 1, 0, _SCORE_ZERO)

    while heap:
        neg_cue, neg_spacing, _, node_index = heappop(heap)
        upper = -neg_cue, -neg_spacing
        if _score_no_better(upper, incumbent):
            break
        parent, edge, i, layout, face, score = nodes[node_index]
        previous = seen.get((i, layout, face), _SCORE_DEAD)
        if _score_better(previous, score):
            continue
        if i == n:
            if _score_better(score, incumbent) or (not _score_better(incumbent, score) and face < incumbent_face):
                incumbent, incumbent_face = score, face
                path = []
                while node_index >= 0:
                    parent, edge, *_ = nodes[node_index]
                    if edge is not None:
                        path.append(edge)
                    node_index = parent
                incumbent_plan = list(reversed(path))
            continue
        if layout == 0:
            for j in graph.face_ends[i]:
                if suffix_screen[j] != suffix_face[i]:
                    continue
                frames = int(graph.fr[j] - graph.fr[i])
                push(
                    node_index,
                    (i, j, "face"),
                    j,
                    1,
                    face + frames,
                    _score_add(score, face_local(i, j)),
                )
        else:
            for j in graph.screen_ends[i]:
                excess = int(_screen_overrun(int(graph.fr[j] - graph.fr[i]), c["max_screen_s"], fps))
                if excess + suffix_face[j] != suffix_screen[i]:
                    continue
                push(
                    node_index,
                    (i, j, "screen"),
                    j,
                    0,
                    face,
                    _score_add(score, screen_local(i, j)),
                )
    if incumbent_plan is None:
        return None
    constant = -sign * PULL * c["share"] * int(graph.fr[-1]) / fps
    adjusted = incumbent[0], incumbent[1] + constant
    return incumbent_plan, adjusted, incumbent_face


def _band_plan(
    units: list[Unit],
    fr,
    c: dict,
    fps: float,
    total: int,
    max_over: int,
    *,
    hint: list[tuple[int, int, str]] | None = None,
    hints: list[list[tuple[int, int, str]]] | None = None,
    prune: bool = False,
    accept_hint: bool = False,
) -> list[tuple[int, int, str]] | None:  # noqa: ANN001
    """Four-rank winner; ``accept_hint`` is the bounded score approximation used only above the work budget."""
    frame_array = np.asarray(fr, dtype=np.int64)
    graph = _plan_graph(units, frame_array, c, fps, prune=prune)
    minimum, suffix_face, suffix_screen = _minimum_overrun(graph, c, fps)
    if minimum > max_over:
        return None
    reach_face, reach_screen, reachable = _minimum_reach(graph, c, fps, minimum, suffix_face, suffix_screen)
    wanted = _wanted_totals(reachable, c, total)
    if not wanted:
        return None
    valid_hints = []
    for candidate in hints or ([hint] if hint is not None else []):
        hint_overrun, hint_face, hint_score = _plan_metrics(graph, candidate, c, fps)
        if hint_overrun == minimum and (wanted >> hint_face) & 1:
            adjusted = hint_score[0], hint_score[1] - PULL * abs(hint_face - c["share"] * total) / fps
            valid_hints.append((adjusted, -hint_face, candidate))
    hint = max(valid_hints, key=lambda item: (item[0], item[1]))[2] if valid_hints else hint
    if accept_hint:
        return (
            hint
            if valid_hints
            else _reachable_plan(
                graph,
                c,
                fps,
                minimum,
                suffix_face,
                suffix_screen,
                reach_face,
                reach_screen,
                wanted,
            )
        )
    target = c["share"] * total
    lower_limit = min(total, math.floor(target + 1e-9))
    lower = wanted & ((1 << (lower_limit + 1)) - 1) if lower_limit >= 0 else 0
    upper = wanted ^ lower
    choices = []
    if lower:
        plan = _best_lane(
            graph,
            c,
            fps,
            minimum,
            suffix_face,
            suffix_screen,
            reach_face,
            reach_screen,
            lower,
            1,
            hint,
        )
        if plan is not None:
            choices.append(plan)
    if upper:
        plan = _best_lane(
            graph,
            c,
            fps,
            minimum,
            suffix_face,
            suffix_screen,
            reach_face,
            reach_screen,
            upper,
            -1,
            hint,
        )
        if plan is not None:
            choices.append(plan)
    return max(choices, key=lambda item: (item[1], -item[2]))[0] if choices else None


def _repair(units: list[Unit], fr, segs: list[tuple[int, int, str]], c: dict, fps: float, total: int) -> list:  # noqa: ANN001
    """Compatibility entry point using the same exact-budget boundary as production."""
    frame_array = np.asarray(fr, dtype=np.int64)
    exact = _exact_work_estimate(units, frame_array, c, fps) <= EXACT_WORK_BUDGET
    hints = [segs] if exact else [segs, *_coarse_plans(units, fps, c, total, fast=True)]
    return (
        _band_plan(
            units,
            fr,
            c,
            fps,
            total,
            total,
            hints=hints,
            prune=not exact,
            accept_hint=not exact,
        )
        or segs
    )


def _emit(res: Result, units: list[Unit], segs: list, fps: float, c: dict, total: int, vetoes: list[dict] | None) -> None:
    vs = [float(v["t"]) for v in vetoes or [] if v.get("hide", True) and v.get("t") is not None]
    timeline: list[dict] = []
    prev_screen_frames = 0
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
            app["reason"], app["cues"] = _reason(seg_units, prev_screen_frames, c, fps)
            if any(abs(t - src) < VETO_TOL for t in vs):
                res.dropped.append(app | {"dropped": f"vetoed in review ({app['id']})"})
                lay = "screen"
            else:
                res.appearances.append(app)
        if lay == "screen":
            prev_screen_frames = f1 - f0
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
    longest_frames = max((s["f1"] - s["f0"] for s in timeline if s["layout"] == "screen"), default=0)
    longest = longest_frames / fps
    over_screen_limit = not _frames_at_most(longest_frames, c["max_screen_s"], fps)
    if c["mode"] == "auto" and over_screen_limit:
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
        if over_screen_limit:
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


def _reason(seg: list[Unit], prev_screen_frames: int, c: dict, fps: float) -> tuple[str, list[str]]:
    """The appearance's reason: its strongest positive cue, else the screen stretch it breaks, else the share."""
    pos = [(cue["w"], -k, cue) for k, u in enumerate(seg) for cue in u.cues if cue["w"] > 0]
    cues = sorted({cue["cue"] for u in seg for cue in u.cues})
    best = max(pos, key=lambda x: (x[0], x[1]))[2] if pos else None
    if best is not None and best["w"] >= 0.3:
        return best["why"], cues
    if _frames_at_least(prev_screen_frames, c["target_gap_s"], fps):
        return f"face after {prev_screen_frames / fps:.0f} s of screen", cues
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
