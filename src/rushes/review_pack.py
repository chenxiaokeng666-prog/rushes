"""``rushes review-pack``: every reviewable decision of an edit with a stable id (review-loop.md, point 2).

The pack is ``work/draft/review.json`` (``rushes.review_pack/1``) plus ``review.md``, a readable summary. It lists the
kept pieces (``cut:``), the sentences the edit left out (``removed:``), the word-level trims inside kept sentences
(``trim:``: fillers, repeats, false starts, cut or kept), chapters (``chapter:``), caption cues
(``caption:``), graphics (``graphic:<kind>:``), the other overlays (``overlay:<kind>:``), when the moves stage placed
any, the camera moves (``move:``; push-in, punch-in, ken-burns; ``cover:``; the quiet cut covers, static reframe and dissolve), and the soundscape's choices (``sound``: ``music:``
per section, ``ambience:``, ``sfx:`` per sound), each with its source and output times.
Feedback refers to decisions by these ids.

Scheme ``rushes.decision-id/1`` (docs/reference/review-pack.md). Every entry has two hashes:

- ``id`` answers *which decision*: ``<kind>:<h>``, ``h`` the first 10 hex digits of SHA-256 over the canonical JSON of
  the decision's ``key``, a take-time anchor only (never output time, never list position):
  cut = rush + source span; removed = the sentence's span; trim = rush + the removed words' span; chapter = the plan's sentence (its start word);
  caption = the source word it starts on; graphic = kind + the word (or sentence, or the end) it is tied to;
  overlay = owner + kind + source start; move = kind + rush + the Take time of its first frame;
  music = its section (intro / body / outro); ambience = the bed (one); sfx = the event kind + rush + the take time
  of the event.
- ``rev`` answers *what it is now*: 8 hex digits over everything a person can change about it (text, title, params,
  box, placement, duration, end ...). Editing a caption's text keeps its id and changes its rev.

Distinct keys whose hashes share a prefix all get longer hashes until they differ (as git abbreviates); only truly
identical keys are numbered ``-2``, ``-3`` ..., ordered by rev. Neither depends on position. Each entry carries its
``key``, so a consumer can refuse an id whose anchor no longer matches. Entries with no take-time anchor (outside
every piece) have ``anchor: "out"`` and ``src: null``.

The pack reads only files a run already wrote; it never runs a stage. Entries from a file older than the current
``work/edl.json`` (a stage that has not re-run since the cut changed) are marked ``stale``. ``rushes review``
(``out/review/``: filmstrips at each cut, the gate table) is a different artifact for checking a finished master.
"""

from __future__ import annotations

import bisect
import math
import re
from pathlib import Path
from typing import Callable

from .artifacts import read_artifact, write_artifact
from .contract import RushesError
from .decision_id import HASH_LEN, ID_SCHEME, REV_LEN, _ord_key, assign_ids, canon, decision_key, digest, ms, rev_of  # noqa: F401
from .timeline import _EPS, Piece, from_dicts, master_offset_s, output_fps
from .util import jload

KINDS = (
    "cuts",
    "removed",
    "trims",
    "chapters",
    "captions",
    "graphics",
    "overlays",
    "moves",
    "sound",
    "broll",
    "cards",
    "layout",
    "intro",
)
PREFIX = {
    "cuts": "cut",
    "removed": "removed",
    "trims": "trim",
    "chapters": "chapter",
    "captions": "caption",
    "intro": "intro",
}
SNAP_TOL = 0.005  # a take time within 5 ms of a word start is that word
DRAFT_DIR = "draft"  # work/draft/: where the draft tier (R1) writes, and the pack's default home


def norm_kind(kind: object) -> str:
    """A kind as it appears in an id: lower case, ``[a-z0-9-]`` only (never ':')."""
    return re.sub(r"[^a-z0-9]+", "-", str(kind).lower()).strip("-") or "item"


def text_key(text: str) -> str:
    return " ".join(re.findall(r"\w+", str(text).casefold()))


class Anchors:
    """Output frames and times -> take time, for anchoring decisions that live in output time."""

    def __init__(self, pieces: list[Piece], fps: float, words: list[dict] | None = None):
        self.pieces, self.fps = pieces, float(fps)
        ws = sorted((float(w["t0"]), float(w["t1"])) for w in words or [])
        self.starts = [a for a, _ in ws]
        self.ends = [b for _, b in ws]

    def piece_of_out(self, t_out: float) -> Piece | None:
        """The piece showing output time ``t_out``, as ``timeline.to_take`` picks it (at a cut instant: the next)."""
        for i, p in enumerate(self.pieces):
            last = i == len(self.pieces) - 1
            if p.out0 - _EPS <= t_out and (t_out < p.out1 or (last and t_out <= p.out1 + _EPS)):
                return p
        return None

    def take_of_out(self, t_out: float) -> tuple[str, float] | None:
        """Output time -> (rush, take time), rush and time from the same piece."""
        p = self.piece_of_out(t_out)
        return None if p is None else (p.rush, min(p.src1, max(p.src0, p.src0 + (t_out - p.out0))))

    def _piece_of_frame(self, f: int, end: bool) -> Piece | None:
        for p in self.pieces:
            if (p.f0 < f <= p.f1) if end else (p.f0 <= f < p.f1):
                return p
        return None

    def src_of_frame(self, f: int, end: bool = False) -> tuple[str, float] | None:
        """Take time of output frame ``f`` (``end``: the frame a span ends on belongs to the piece it closes). Integer
        frame offsets inside the piece, so the value is bit-identical while that piece is unchanged."""
        p = self._piece_of_frame(int(f), end)
        return None if p is None else (p.rush, p.src0 + (int(f) - p.f0) / self.fps)

    def at_frame(self, f: int, end: bool = False) -> tuple[str, int] | None:
        s = self.src_of_frame(f, end)
        return None if s is None else (s[0], ms(s[1]))

    def word_at(self, t: float, tol: float = SNAP_TOL) -> float | None:
        """The start of the source word at take time ``t``: the word that contains it (the latest start at or before
        ``t + tol`` whose end is not before ``t - tol``; its start may lie before a piece when the word is clipped),
        else the next word to start. None past the last word or without words."""
        k = bisect.bisect_right(self.starts, t + tol) - 1
        if k >= 0 and self.ends[k] >= t - tol:
            return self.starts[k]
        return self.starts[k + 1] if k + 1 < len(self.starts) else None

    def snap_ms(self, t: float, tol: float = SNAP_TOL) -> int:
        """ms of the word at take time ``t``; without words the time itself, past the last word on a 100 ms grid."""
        if not self.starts:
            return ms(t)
        w = self.word_at(t, tol)
        return ms(w) if w is not None else 100 * math.floor(t * 10 + 0.4863)

    def snap(self, rush: str, t: float, tol: float = SNAP_TOL) -> tuple[str, int]:
        """(rush, ms) of the word at ``t`` (``snap_ms``)."""
        return (rush, self.snap_ms(t, tol))

    def at_out(self, t_out: float, tol: float = SNAP_TOL) -> tuple[str, int] | None:
        s = self.take_of_out(t_out)
        return None if s is None else self.snap(s[0], s[1], tol)

    def at_graphic(self, f0: int) -> tuple[str, int] | None:
        """A graphic's first frame -> the word it opens on (half a frame of slack: the graphics stage rounds its start
        to the output frame grid). For graphics.json files without the stage's own ``anchor``."""
        s = self.src_of_frame(f0)
        return None if s is None else self.snap(s[0], s[1], 0.5 / self.fps + 0.001)


def caption_cues(words_out: list[list], max_chars: int, lines: int, cuts: list[float] | None = None) -> list[dict]:
    """The captions stage's cues (``t0``, ``t1``, ``text``) rebuilt from the output-time words, chunked as the stage
    does (``cuts``: the output times of the joins between pieces). Only for captions.json files without their own
    ``cues`` list (older runs)."""
    from .stages.captions import chunk_words, cue_records  # noqa: PLC0415

    chunks = chunk_words(words_out, int(max_chars), int(lines), cuts=cuts or ())
    recs = cue_records(chunks, [], max_chars, lines)
    # t0 is the first word's start (how older runs timed it): the id anchor snaps to that word, never to a frame-snapped
    # or pushed cue start
    return [{"t0": ch[0][0], "t1": c["t1"], "text": c["text"]} for ch, c in zip(chunks, recs)]


# ------------------------------------------------------------------------------------------------ ids
def _r(x: float) -> float:
    return round(float(x), 6)


def pack(
    edl: dict,
    *,
    words: list[dict] | None = None,
    sentences: list[dict] | None = None,
    cues: list[dict] | None = None,
    placement: list[dict] | None = None,
    graphics: list[dict] | None = None,
    overlays: list[dict] | None = None,
    plan: list[dict] | None = None,
    flags: dict | None = None,
    edits_cut: set[int] | None = None,
    stale: set[str] | None = None,
    sound: list[dict] | None = None,
    trims: list[dict] | None = None,
    moves: list[dict] | None = None,
    broll: list[dict] | None = None,
    cards: list[dict] | None = None,
    master: dict | None = None,
    layout: list[dict] | None = None,
) -> dict:
    """The review pack of one edit (pure: no file access). ``master``: ``master.json`` (what the render joined in front of
    the edit; every time in the pack is edit time, ``master_offset_s`` is what a player adds).

    ``cues``: caption cues in output time (``captions.json`` ``cues``, with source words ``w0``/``w1``, or
    ``caption_cues``); ``placement``: the placed boxes, one per cue; ``graphics``: ``graphics.json`` cues;
    ``overlays``: the registered overlays of other stages (each with ``owner``); ``plan``: ``plan.json`` chapters;
    ``flags``: ``flags.json`` (sid -> flags); ``trims``: ``trims.json`` items (word-level trims); ``edits_cut``: sentence ids ``edits.json`` cuts; ``stale``: the
    sections whose source file is older than the EDL (``captions``, ``graphics``, ``overlays:<owner>``)."""
    from .stages.cut import CUT_FLAGS, plan_sentence  # noqa: PLC0415

    fps = output_fps(edl)
    pieces = from_dicts(edl["pieces"], fps)
    an = Anchors(pieces, fps, words)
    S = {int(s["id"]): s for s in sentences or []}
    W = {int(w.get("i", k)): w for k, w in enumerate(words or [])}
    stale = set(stale or ())
    warnings: list[str] = []

    def entry(key: list, rev_props: object, anchor: str, **fields: object) -> dict:
        return {"key": key, "rev": rev_of(rev_props), "anchor": anchor, **fields}

    cuts = []
    for p, raw in zip(pieces, edl["pieces"]):
        sids = [int(x) for x in raw.get("sids") or []]
        e = entry(
            [p.rush, ms(p.src0), ms(p.src1)],
            [sids],
            "take",
            rush=p.rush,
            src0=_r(p.src0),
            src1=_r(p.src1),
            out0=_r(p.out0),
            out1=_r(p.out1),
            f0=p.f0,
            f1=p.f1,
            frames=p.frames,
            sids=sids,
            stale=False,
        )
        if S and sids:
            e["text"] = " ".join(str(S[s].get("text", "")) for s in sids if s in S)
        cuts.append(e)

    # removed: every sentence not in the kept list (the words engine keeps all but the cut ones; the silence and
    # auto-editor engines keep a sentence only when it lies wholly inside a piece), with why it is out
    kept = {int(x) for x in edl.get("kept_sentences") or []}
    out_sids = sorted(set(S) - kept) if "kept_sentences" in edl else sorted(int(x) for x in edl.get("cut_sentences") or [])
    flags = {int(k): list(v) for k, v in (flags or {}).items()}
    removed = []
    for sid in out_sids:
        s = S.get(sid)
        if s is None:
            continue
        why = sorted(set(flags.get(sid, [])) & CUT_FLAGS)
        if sid in (edits_cut or set()):
            why.append("edits.json")
        if not why:
            why = [f"not wholly inside a kept piece ({edl.get('engine', 'cut')} engine)"]
        removed.append(
            entry(
                [ms(float(s["t0"])), ms(float(s["t1"]))],
                [str(s.get("text", "")), why],
                "take",
                sid=sid,
                src0=_r(s["t0"]),
                src1=_r(s["t1"]),
                text=str(s.get("text", "")),
                reasons=why,
                stale=False,
            )
        )
    removed.sort(key=lambda e: (e["src0"], e["sid"]))

    # trims: every word-level trim candidate (rushes.trims). The key is the removed words' take-time span, the same
    # anchor trims.json writes (trim:<rush>:<ms0>-<ms1>); the rev changes when it is vetoed or its cut points move.
    trim_entries = []
    for t in trims or []:
        cut = t.get("action") == "cut"
        trim_entries.append(
            entry(
                [str(t["rush"]), ms(float(t["t0"])), ms(float(t["t1"]))],
                [t.get("action"), t.get("why"), ms(float(t["cut0"])) if cut else None, ms(float(t["cut1"])) if cut else None],
                "take",
                rush=str(t["rush"]),
                reason=str(t["reason"]),
                text=" ".join(str(w) for w in t.get("words") or []),
                action=str(t.get("action")),
                why=t.get("why"),
                src0=_r(t["t0"]),
                src1=_r(t["t1"]),
                cut0=_r(t["cut0"]) if cut else None,
                cut1=_r(t["cut1"]) if cut else None,
                ref=str(t.get("anchor", "")),
                stale=False,
                _ord=[_r(t["t0"]), str(t["reason"])],
            )
        )
    trim_entries.sort(key=lambda e: (e["src0"], e["src1"]))

    chapters = []
    for c in edl.get("chapters") or []:
        psid = plan_sentence(c, plan or [], kept) if plan else c.get("id")
        s = S.get(int(psid)) if psid is not None else None
        if s is not None:
            t = float(s["t0"])
            key, src, anchor = [ms(t)], _r(t), "take"
        elif psid is not None:
            key, src, anchor = ["sid", int(psid)], None, "sentence"
        else:
            key, src, anchor = ["out", ms(float(c["t"])), str(c["title"])], None, "out"
        chapters.append(
            entry(
                key,
                [str(c["title"]), c.get("id")],
                anchor,
                t=_r(c["t"]),
                title=str(c["title"]),
                sid=c.get("id"),
                plan_sid=psid,
                src=src,
                stale=False,
                _ord=[_r(c["t"]), c.get("id")],
            )
        )
    chapters.sort(key=lambda e: e["t"])

    cues = list(cues or [])
    placed = list(placement or [])
    if placed and len(placed) != len(cues):
        warnings.append(f"caption placement has {len(placed)} boxes for {len(cues)} cues: placement left out")
        placed = []
    captions = []
    for i, c in enumerate(cues):
        w0 = W.get(int(c["w0"])) if c.get("w0") is not None else None
        if w0 is not None:
            t = float(w0["t0"])
            at: int | None = ms(t)
        else:
            snapped = an.at_out(float(c["t0"]))
            at = snapped[1] if snapped else None
        pl = {k: placed[i][k] for k in ("baseline", "style", "box") if k in placed[i]} if placed else None
        key = [at] if at is not None else ["out", ms(float(c["t0"]))]
        reason = str(c.get("reason") or "")
        e = entry(
            key,
            [" ".join(str(c["text"]).split()), c.get("w1"), pl] + ([reason] if reason else []),
            "take" if at is not None else "out",
            t0=_r(c["t0"]),
            t1=_r(c["t1"]),
            src=at / 1000 if at is not None else None,
            text=str(c["text"]),
            **({"reason": reason} if reason else {}),
            stale="captions" in stale,
            _ord=[_r(c["t0"]), c.get("w0"), i],
        )
        if pl is not None:
            e["placement"] = pl
        captions.append(e)
    captions.sort(key=lambda e: e["t0"])

    gfx = []
    for g in graphics or []:
        kind = norm_kind(g["kind"])
        a = g.get("anchor") or {}
        anchor = "take"
        if a.get("end"):
            key, src, anchor = [kind, "end"], None, "end"
        elif "sid" in a and int(a["sid"]) in S:
            t = float(S[int(a["sid"])]["t0"])
            key, src = [kind, ms(t), *([int(a["k"])] if "k" in a else [])], _r(t)
        elif "sid" in a:
            key, src, anchor = [kind, "sid", int(a["sid"]), *([int(a["k"])] if "k" in a else [])], None, "sentence"
        elif "t" in a:
            m = an.snap_ms(float(a["t"]))
            key, src = [kind, m], m / 1000
        else:
            at = an.at_graphic(int(g["f0"]))
            key, src = ([kind, at[1]], at[1] / 1000) if at else ([kind, "out", int(g["f0"])], None)
            anchor = "take" if at else "out"
        box = g.get("box")
        gfx.append(
            entry(
                key,
                [
                    str(g.get("template", "")),
                    g.get("params") or {},
                    _box(box),
                    int(g["f0"]),
                    _r(g["out0"]),
                    int(g["f1"]) - int(g["f0"]),
                    str(g.get("reason") or ""),
                ],
                anchor=anchor,
                kind=kind,
                template=str(g.get("template", "")),
                params=g.get("params") or {},
                reason=str(g.get("reason") or ""),
                out0=_r(g["out0"]),
                out1=_r(g["out1"]),
                f0=int(g["f0"]),
                f1=int(g["f1"]),
                src=src,
                box=box,
                ref=str(g.get("id", "")),
                clip=g.get("clip"),
                stale="graphics" in stale,
                _ord=[int(g["f0"]), str(g.get("id", ""))],
            )
        )
    gfx.sort(key=lambda e: (e["f0"], e["kind"], e["key"] and canon(e["key"])))

    ovs = []
    for o in overlays or []:
        f0, f1 = round(float(o["out0"]) * fps), round(float(o["out1"]) * fps)
        a0, a1 = an.at_frame(f0), an.at_frame(f1, end=True)
        box = o.get("box")
        kind, owner = norm_kind(o.get("kind", "overlay")), str(o.get("owner", ""))
        key = [owner, kind, a0[0], a0[1]] if a0 else [owner, kind, "out", f0]
        decision = {k: o[k] for k in ("corner", "reason", "params") if k in o}
        ovs.append(
            entry(
                key,
                [list(a1) if a1 else ["out", f1], _box(box), _box(o.get("content")), decision],
                "take" if a0 else "out",
                kind=kind,
                owner=owner,
                out0=_r(o["out0"]),
                out1=_r(o["out1"]),
                src0=a0[1] / 1000 if a0 else None,
                src1=a1[1] / 1000 if a1 else None,
                **({"box": box} if box else {}),
                ref=str(o.get("id", "")),
                stale=f"overlays:{owner}" in stale,
                _ord=[_r(o["out0"]), str(o.get("id", ""))],
                **decision,
            )
        )
    ovs.sort(key=lambda e: (e["out0"], e["owner"], canon(e["key"])))

    out = {
        "cuts": cuts,
        "removed": removed,
        "trims": trim_entries,
        "chapters": chapters,
        "captions": captions,
        "graphics": gfx,
        "overlays": ovs,
    }
    if intro := edl.get("intro"):
        key = list(intro.get("key") or ["requested", "after_hook"])
        out["intro"] = [
            entry(
                key,
                [intro["place"], intro["frames"], intro["reason"]],
                "take" if intro.get("at_take") is not None else "out",
                place=str(intro["place"]),
                requested=str(intro.get("requested", "after_hook")),
                src=intro.get("at_take"),
                out0=intro.get("at", 0.0),
                hook_sid=intro.get("hook_sid"),
                duration=float(intro["duration"]),
                reason=str(intro["reason"]),
                stale=False,
            )
        ]
    if moves:  # camera moves (work/moves.json): the same ids the moves stage gave them
        mv = []
        for m in moves:
            src = m.get("src0")
            key = m.get("key") or [m["kind"], m.get("rush", "main"), ms(float(src)) if src is not None else None]
            e = entry(
                key,
                [m["scale0"], m["scale1"], m["ease"], int(m["f1"]) - int(m["f0"]), m["centre"]],
                "take" if src is not None else "out",
                kind=str(m["kind"]),
                out0=_r(m["out0"]),
                out1=_r(m["out1"]),
                src=_r(src) if src is not None else None,
                scale0=float(m["scale0"]),
                scale1=float(m["scale1"]),
                ease=str(m["ease"]),
                reason=str(m.get("reason", "")),
                ref=str(m.get("id", "")),
                stale="moves" in stale,
                _ord=[int(m["f0"])],
            )
            if m.get("centre"):  # the framing, so the studio can draw and drag the crop
                e["centre"] = [[_r(c[0]), _r(c[1])] for c in m["centre"]]
            mv.append(e)
        mv.sort(key=lambda e: e["out0"])
        out["moves"] = mv
    if sound:  # the soundscape (work/audio.json sound.decisions, work/sfx.json events): ids as the stages gave them
        snd = []
        for d in sound:
            kind = str(d["kind"])
            key = list(d["key"])
            e = entry(
                key,
                [d.get("choice"), d.get("t0"), d.get("t1")],
                "take" if kind == "sfx" and "out" not in key else ("out" if kind == "sfx" else "section"),
                kind=kind,
                choice=str(d.get("choice") or "none"),
                out0=None if d.get("t0") is None else _r(d["t0"]),
                out1=None if d.get("t1") is None else _r(d["t1"]),
                reason=str(d.get("reason") or ""),
                ref=str(d.get("ref") or ""),
                stale=f"sound:{'sfx' if kind == 'sfx' else 'beds'}" in stale,
                _ord=[d.get("t0") or 0.0, kind],
                **({"candidates": [str(c) for c in d["candidates"]]} if d.get("candidates") else {}),
            )
            snd.append(e)
        snd.sort(key=lambda e: (e["out0"] or 0.0, e["kind"]))
        out["sound"] = snd
    if broll:  # B-roll spans (work/broll.json): the same ids the broll stage gave them
        bl = []
        for b in broll:
            e = entry(
                list(b["key"]),
                # rev: everything a person can change; the window (which part of the clip shows) and its speed too
                [
                    int(b["f1"]) - int(b["f0"]),
                    b["layout"],
                    b["playback"],
                    b["overrun"],
                    int(b.get("clip_f0") or 0),
                    float(b.get("speed") or 1.0),
                ],
                "take",
                kind=str(b["insert"]),
                insert=str(b["insert"]),
                phrase=str(b.get("phrase", "")),
                layout=str(b["layout"]),
                out0=_r(b["out0"]),
                out1=_r(b["out1"]),
                src=_r(b["src"]),
                reason=str(b.get("reason", "")),
                ref=str(b.get("id", "")),
                stale="broll" in stale,
                _ord=[int(b["f0"])],
            )
            bl.append(e)
        bl.sort(key=lambda e: e["out0"])
        out["broll"] = bl
    if cards:
        from .cards import safe_card_data  # noqa: PLC0415

        cs = []
        for raw_card in cards:
            c = safe_card_data(raw_card)
            cs.append(
                entry(
                    list(c["key"]),
                    [int(c["f1"]) - int(c["f0"]), c["url"], c["phrase"]],
                    "take",
                    url=str(c["url"]),
                    phrase=str(c["phrase"]),
                    out0=_r(c["out0"]),
                    out1=_r(c["out1"]),
                    src=_r(c["src"]),
                    reason=str(c.get("reason", "")),
                    ref=str(c.get("id", "")),
                    stale="cards" in stale,
                    _ord=[int(c["f0"])],
                )
            )
        cs.sort(key=lambda e: e["out0"])
        out["cards"] = cs
    if layout:  # face beats (work/layout.json): the same ids the layout stage gave them
        ly = []
        for a in layout:
            e = entry(
                list(a["key"]),
                [int(a["f1"]) - int(a["f0"]), a.get("sids") or []],
                "take",
                kind="face",
                out0=_r(a["out0"]),
                out1=_r(a["out1"]),
                src=_r(a["src"]),
                text=str(a.get("text", "")),
                reason=str(a.get("reason", "")),
                cues=[str(c) for c in a.get("cues") or []],
                ref=str(a.get("id", "")),
                stale="layout" in stale,
                _ord=[int(a["f0"])],
            )
            ly.append(e)
        ly.sort(key=lambda e: e["out0"])
        out["layout"] = ly
    for name, entries in out.items():
        if name == "cards":
            assign_ids(entries, lambda e: "card")
        elif name == "broll":
            assign_ids(entries, lambda e: "broll")
        elif name == "layout":
            assign_ids(entries, lambda e: "layout")
        elif name == "moves":
            assign_ids(entries, lambda e: "cover" if e["kind"] in ("cut-cover", "dissolve") else "move")
        elif name == "sound":
            assign_ids(entries, lambda e: e["kind"])
        elif name in PREFIX:
            assign_ids(entries, lambda e, p=PREFIX[name]: p)
        else:
            base = "graphic" if name == "graphics" else "overlay"
            assign_ids(entries, lambda e, b=base: f"{b}:{e['kind']}")
        for k, e in enumerate(entries, 1):
            e["n"] = k
    return {
        "id_scheme": ID_SCHEME,
        "out_fps": fps,
        "runtime": _r(edl.get("runtime") or (pieces[-1].out1 if pieces else 0.0)),
        **({"master_offset_s": off} if (off := master_offset_s(edl, master)) else {}),
        "source_duration": _r(edl.get("source_duration") or 0.0),
        "counts": {k: len(v) for k, v in out.items()},
        **{k: [_order(e) for e in v] for k, v in out.items()},
        "warnings": warnings,
    }


def _box(b: dict | None) -> list[float] | None:
    return [round(float(b.get(k, 0.0)), 4) for k in ("x", "y", "w", "h")] if b else None


_FIRST = ("id", "rev", "n", "anchor", "key")


def _order(e: dict) -> dict:
    return {**{k: e[k] for k in _FIRST}, **{k: v for k, v in e.items() if k not in _FIRST and k != "_ord"}}


# ------------------------------------------------------------------------------------------------ files
def _opt(work: Path, name: str, artifact: str, inputs: list[str], missing: list[str], why: str):  # noqa: ANN202
    p = work / f"{name}.json"
    if not p.exists():
        missing.append(f"work/{name}.json ({why})")
        return None
    inputs.append(f"work/{name}.json")
    return read_artifact(p, artifact)


def _sound(work: Path, inputs: list[str]) -> list[dict]:
    """The soundscape's decisions: music sections and the ambience (work/audio.json), each placed SFX (work/sfx.json)."""
    out: list[dict] = []
    if (work / "audio.json").exists():
        for d in (read_artifact(work / "audio.json", "audio").get("sound") or {}).get("decisions") or []:
            cands = [c["id"] if isinstance(c, dict) else c for c in d.get("candidates") or []]
            out.append(
                {
                    "kind": d["kind"],
                    "key": d["key"],
                    "choice": d.get("chosen"),
                    "t0": d.get("t0"),
                    "t1": d.get("t1"),
                    "reason": d.get("reason"),
                    "ref": d.get("id"),
                    "candidates": cands,
                }  # fmt: skip
            )
        if out:
            inputs.append("work/audio.json")
    if (work / "sfx.json").exists():
        evs = read_artifact(work / "sfx.json", "sfx").get("events") or []
        for e in evs:
            reason = f"{e['asset']} on the {e['kind']} ({e.get('ref') or 'event'})"
            out.append(
                {"kind": "sfx", "key": e["key"], "choice": e["asset"], "t0": e["t"], "t1": None, "reason": reason, "ref": e["id"]}
            )
        if evs:
            inputs.append("work/sfx.json")
    return out


def _state(run: Path) -> dict:
    try:
        st = jload(run / "state.json")
    except (OSError, ValueError):
        return {}
    return st if isinstance(st, dict) else {}


DEFAULT_PRODUCER = {"work/captions.json": "captions", "work/words_out.json": "captions", "work/graphics.json": "graphics"}


def stale_against_edl(run: Path, rel: str, state: dict) -> tuple[bool, str, str]:
    """Is ``rel`` (a stage output) older than the current ``work/edl.json``? Returns (stale, producing stage, how).

    1. ``inputs``: the producing stage recorded the fingerprint of ``work/edl.json`` it last ran on
       (``state.json`` ``stages.<stage>.inputs``); stale when that differs from the fingerprint now (the same
       ``run_file_fp`` the cache key uses). A forced re-run of the cut that rewrites an identical EDL under the same
       key leaves its consumers fresh, as their cache does.
    2. ``mtime``: runs from before stages recorded their inputs: the file is older than edl.json."""
    from .pipeline import run_file_fp  # noqa: PLC0415

    files = state.get("files") or {}
    rec = files.get(rel) if isinstance(files.get(rel), dict) else {}
    stage = str(rec.get("stage") or DEFAULT_PRODUCER.get(rel) or Path(rel).stem)
    edl = run / "work" / "edl.json"
    got = ((state.get("stages") or {}).get(stage) or {}).get("inputs")
    if isinstance(got, dict) and "work/edl.json" in got:
        return got["work/edl.json"] != run_file_fp(run, files, edl, stage), stage, "inputs"
    p = run / rel
    return p.exists() and p.stat().st_mtime_ns < edl.stat().st_mtime_ns, stage, "mtime"


def build(
    run: Path,
    dest: Path | None = None,
    *,
    take: Path | None = None,
    max_chars: int = 32,
    lines: int = 1,
    live: Callable[[str], bool] | None = None,
) -> dict:
    """Read a run folder's work files, write ``<dest>/review.json`` and ``<dest>/review.md`` (``dest`` defaults to
    ``<run>/work/draft``) and return the pack with ``path`` and ``summary``. ``take`` is the take folder (its
    ``edits.json`` names sentences a person cut); ``max_chars``/``lines`` rebuild caption cues for runs whose
    captions.json has no cue list; ``live(owner)`` filters overlay files the way the render does. Needs
    ``work/edl.json``; everything else is optional and listed under ``missing`` when absent."""
    run = Path(run)
    work = run / "work"
    edl_path = work / "edl.json"
    if not edl_path.exists():
        raise RushesError(
            "usage",
            f"no edit to review: {edl_path} not found",
            fix="run the pipeline up to the cut first: rushes run <take> --to cut (or rushes draft <take>)",
            file=str(edl_path),
        )
    inputs, missing, warnings = ["work/edl.json"], [], []
    edl = read_artifact(edl_path, "edl")
    words = _opt(work, "words", "words", inputs, missing, "caption and graphic anchors fall back to snapped times")
    sentences = _opt(work, "sentences", "sentences", inputs, missing, "no sentence text or removed sentences")
    plan = _opt(work, "plan", "plan", inputs, missing, "chapters are anchored on their first kept sentence")
    flags = _opt(work, "flags", "flags", inputs, missing, "removed sentences carry no retake reasons")
    cap = _opt(work, "captions", "captions", inputs, missing, "no caption cues or placement")
    gfx = _opt(work, "graphics", "graphics", inputs, missing, "no graphics")
    sound = _sound(work, inputs)
    trims = None  # optional and quiet when absent: runs cut before word-level trims existed have none to list
    if (work / "trims.json").exists():
        trims = read_artifact(work / "trims.json", "trims")
        inputs.append("work/trims.json")
    mvs = read_artifact(work / "moves.json", "moves") if (work / "moves.json").exists() else None
    if mvs and mvs.get("dissolves"):  # the quiet cut covers by dissolve are listed (and vetoable) beside the moves
        flat = {"scale0": 1.0, "scale1": 1.0, "ease": "hold", "centre": [[0.5, 0.5], [0.5, 0.5]]}
        mvs = {**mvs, "moves": [*(mvs.get("moves") or []), *({**flat, **d} for d in mvs["dissolves"])]}
    if mvs and mvs.get("moves"):
        inputs.append("work/moves.json")
    brs = read_artifact(work / "broll.json", "broll") if (work / "broll.json").exists() else None
    if brs and brs.get("spans"):
        inputs.append("work/broll.json")
    cards_doc = read_artifact(work / "cards.json", "cards") if (work / "cards.json").exists() else None
    if cards_doc and cards_doc.get("cards"):
        inputs.append("work/cards.json")
    lay = read_artifact(work / "layout.json", "layout") if (work / "layout.json").exists() else None
    if lay and lay.get("appearances"):
        inputs.append("work/layout.json")
    edits_cut: set[int] = set()
    if take is not None and (Path(take) / "edits.json").exists():
        edits_cut = {int(x) for x in read_artifact(Path(take) / "edits.json", "edits").get("cut") or []}
        inputs.append("<take>/edits.json")

    state = _state(run)
    stale: set[str] = set()

    def check(rel: str, section: str, what: str) -> None:
        old, stage, how = stale_against_edl(run, rel, state)
        if old:
            stale.add(section)
            why = "ran on an older work/edl.json" if how == "inputs" else "is older than work/edl.json"
            warnings.append(
                f"{rel} ({stage} stage) {why}: its {what} are marked stale; refresh them with "
                f"`rushes run <take> --profile <profile> --force --only {stage}`"
            )

    cues = (cap or {}).get("cues")
    cap_src = "work/captions.json"
    if cap is not None and cues is None:
        wp = work / "words_out.json"
        if wp.exists():
            cuts = [float(p["out1"]) for p in edl["pieces"][:-1]]
            cues = caption_cues(read_artifact(wp, "words_out"), max_chars, lines, cuts)
            inputs.append("work/words_out.json")
            cap_src = "work/words_out.json"
            warnings.append(
                "captions.json has no cue list (written by an older rushes): cues rebuilt from words_out.json with "
                f"captions.max_chars={max_chars}, lines={lines} and today's caption reading rules (the older run may "
                "have grouped and timed them differently); ids anchor on snapped times; re-run captions for exact cues"
            )
    if cues:
        check(cap_src, "captions", "captions")
    if gfx and gfx.get("cues"):
        check("work/graphics.json", "graphics", "graphics")
    if mvs and mvs.get("moves"):
        check("work/moves.json", "moves", "camera moves")
    if sound:
        if any(d["kind"] != "sfx" for d in sound):
            check("work/audio.json", "sound:beds", "music and ambience choices")
        if any(d["kind"] == "sfx" for d in sound):
            check("work/sfx.json", "sound:sfx", "sound effects")
    if brs and brs.get("spans"):
        check("work/broll.json", "broll", "B-roll spans")
    if cards_doc and cards_doc.get("cards"):
        check("work/cards.json", "cards", "source cards")
    if lay and lay.get("appearances"):
        check("work/layout.json", "layout", "face beats")
    placement = ((cap or {}).get("placement") or {}).get("cues") or None
    ovs = []
    odir = work / "overlays"
    for f in sorted(odir.glob("*.json")) if odir.is_dir() else []:
        if f.stem in ("graphics", "broll", "cards", "layout", "captions") or (live is not None and not live(f.stem)):
            continue  # these stages are listed from their own artifacts, with their own ids
        rel = f"work/overlays/{f.name}"
        inputs.append(rel)
        got = [dict(o, owner=o.get("owner") or f.stem) for o in read_artifact(f, "overlays").get("overlays") or []]
        if got:
            check(rel, f"overlays:{f.stem}", f"{f.stem} overlays")
        ovs += got
    p = pack(
        edl,
        words=words,
        sentences=sentences,
        cues=cues,
        placement=placement if cues else None,
        graphics=(gfx or {}).get("cues") if gfx else None,
        overlays=ovs,
        plan=(plan or {}).get("chapters") if plan else None,
        flags=flags,
        edits_cut=edits_cut,
        stale=stale,
        sound=sound or None,
        trims=(trims or {}).get("items") if trims else None,
        moves=(mvs or {}).get("moves") or None,
        broll=(brs or {}).get("spans") or None,
        cards=(cards_doc or {}).get("cards") or None,
        master=jload(run / "out" / "master.json") if (run / "out" / "master.json").exists() else None,
        layout=(lay or {}).get("appearances") or None,
    )
    sj = run / "out" / "shorts.json"
    if sj.exists():  # derived from a passed master: listed when the shorts stage ran
        p["shorts"] = shorts_entries(read_artifact(sj, "shorts"))
        inputs.append("out/shorts.json")
        if any(e.get("legacy") for e in p["shorts"]):
            warnings.append("out/shorts.json was written by an older rushes (no review ids): re-run the shorts stage")
        for e in read_artifact(sj, "shorts"):
            if e.get("mezzanine_fallback"):
                warnings.append(
                    f"short {e.get('id') or e.get('file')}: built from the source, not the mezzanine ({e['mezzanine_fallback']})"
                )
    dest = Path(dest) if dest else work / DRAFT_DIR
    draft = sorted((work / DRAFT_DIR).glob("*.mp4")) if (work / DRAFT_DIR).is_dir() else []
    review_md = run / "out" / "review" / "review.md"
    p["warnings"] = warnings + p["warnings"]
    p["inputs"] = inputs
    p["missing"] = missing
    p["links"] = {
        "draft": str(draft[0].relative_to(run)) if draft else None,
        "review": str(review_md.relative_to(run)) if review_md.exists() else None,
    }
    dest.mkdir(parents=True, exist_ok=True)
    write_artifact(dest / "review.json", "review_pack", p)
    (dest / "review.md").write_text(markdown(p))
    return {**p, "path": str(dest / "review.json"), "summary": str(dest / "review.md")}


def shorts_entries(items: list[dict]) -> list[dict]:
    """Review entries for the Shorts (``short:<h>``, with each crop hold's ``crop:<h>``) from ``out/shorts.json``."""
    out = []
    for k, it in enumerate(items, 1):
        f = Path(str(it.get("file", "")))
        e = {
            "n": k,
            "id": it.get("id") or f"short:legacy-{k}",
            "rev": it.get("rev") or "",
            "key": it.get("key") or [],
            "anchor": "take",
            "from": it.get("from"),
            "to": it.get("to"),
            "out0": _r(float(it["t0"])),
            "out1": _r(float(it["t1"])),
            "fit": it.get("fit", "blur"),
            "file": f"out/{f.name}",  # the Shorts live in the run's out/ (never an absolute path: the pack moves)
            "text": it.get("text", ""),
        }
        if not it.get("id"):
            e["legacy"] = True
        crop = it.get("crop") or {}
        if crop:
            e["crop"] = [{k2: g.get(k2) for k2 in ("id", "out0", "x", "face", "reason")} for g in crop.get("groups") or []]
            e["moves"] = [{k2: m.get(k2) for k2 in ("kind", "f0", "f1", "reason")} for m in crop.get("moves") or []]
        out.append(e)
    return out


# ------------------------------------------------------------------------------------------------ summary
def _tc(t: float) -> str:
    m, s = divmod(max(0.0, float(t)), 60)
    return f"{int(m)}:{s:06.3f}"


def _cell(s: object, n: int = 70) -> str:
    t = str(s).replace("\n", " / ").replace("|", "\\|")
    return t if len(t) <= n else t[: n - 1] + "…"


def _idc(e: dict) -> str:
    return f"`{e['id']}`" + (" (stale)" if e.get("stale") else "")


def markdown(p: dict) -> str:
    """``review.md``: the decisions as tables, ids first, for a person or an agent reading the draft."""
    c = p["counts"]
    L = [
        "# Review pack",
        "",
        f"Runtime {_tc(p['runtime'])} at {p['out_fps']:g} fps. Decision ids ({p['id_scheme']}) name a decision and stay "
        "the same across re-runs while its anchor does; refer to them in feedback. `n` is only a position.",
        "",
        " · ".join(f"{k}: {v}" for k, v in c.items()),
        "",
    ]
    if p.get("links", {}).get("draft"):
        L += [f"Draft: `{p['links']['draft']}`", ""]
    if p.get("links", {}).get("review"):
        L += [f"Filmstrips at each cut and the gate table: `{p['links']['review']}` (`rushes review`)", ""]
    for w in p.get("warnings") or []:
        L.append(f"> warning: {w}")
    for m in p.get("missing") or []:
        L.append(f"> missing: {m}")
    if p.get("warnings") or p.get("missing"):
        L.append("")

    def table(title: str, head: list[str], rows: list[list]) -> None:
        if not rows:
            return
        L.extend([f"## {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)])
        L.extend("| " + " | ".join(_cell(x) for x in r) + " |" for r in rows)
        L.append("")

    table(
        "Cuts (kept pieces)",
        ["n", "id", "output", "source", "text"],
        [
            [
                e["n"],
                _idc(e),
                f"{_tc(e['out0'])}-{_tc(e['out1'])}",
                f"{e['rush']} {_tc(e['src0'])}-{_tc(e['src1'])}",
                e.get("text", ""),
            ]
            for e in p["cuts"]
        ],
    )
    table(
        "Removed sentences",
        ["n", "id", "source", "why", "text"],
        [[e["n"], _idc(e), f"{_tc(e['src0'])}-{_tc(e['src1'])}", ", ".join(e["reasons"]), e["text"]] for e in p["removed"]],
    )
    table(
        "Word-level trims (fillers, repeats, false starts)",
        ["n", "id", "source", "reason", "action", "words"],
        [
            [
                e["n"],
                _idc(e),
                f"{_tc(e['src0'])}-{_tc(e['src1'])}",
                e["reason"],
                e["action"] + (f" ({e['why']})" if e.get("why") else ""),
                e["text"],
            ]
            for e in p["trims"]
        ],
    )
    table("Chapters", ["n", "id", "output", "title"], [[e["n"], _idc(e), _tc(e["t"]), e["title"]] for e in p["chapters"]])
    table(
        "Graphics",
        ["n", "id", "output", "template", "text", "reason"],
        [
            [
                e["n"],
                _idc(e),
                f"{_tc(e['out0'])}-{_tc(e['out1'])}",
                e["template"],
                " / ".join(str(v) for v in e["params"].values()),
                e["reason"],
            ]
            for e in p["graphics"]
        ],
    )
    table(
        "Overlays",
        ["n", "id", "output", "owner", "placement", "why"],
        [
            [
                e["n"],
                _idc(e),
                f"{_tc(e['out0'])}-{_tc(e['out1'])}",
                e["owner"],
                e.get("corner") or ", ".join(f"{e['box'].get(k, 0):.2f}" for k in "xywh"),
                e.get("reason", ""),
            ]
            for e in p["overlays"]
        ],
    )
    table(
        "Shorts",
        ["n", "id", "output", "fit", "crop holds", "text"],
        [
            [e["n"], _idc(e), f"{_tc(e['out0'])}-{_tc(e['out1'])}", e["fit"], len(e.get("crop") or []), e["text"]]
            for e in p.get("shorts") or []
        ],
    )
    table(
        "Short crop holds",
        ["short", "id", "from (output)", "crop x", "why"],
        [
            [e["n"], f"`{g['id']}`", _tc(g["out0"]), g["x"], g["reason"]]
            for e in p.get("shorts") or []
            for g in e.get("crop") or []
        ],
    )
    table(
        "Camera moves",
        ["n", "id", "output", "move", "why"],
        [
            [
                e["n"],
                _idc(e),
                f"{_tc(e['out0'])}-{_tc(e['out1'])}",
                f"{e['kind']} {e['scale0']:.2f}-{e['scale1']:.2f}x",
                e["reason"],
            ]
            for e in p.get("moves") or []
        ],
    )
    table(
        "Sound",
        ["n", "id", "output", "choice", "why"],
        [
            [e["n"], _idc(e), "-" if e["out0"] is None else _tc(e["out0"]), f"{e['kind']}: {e['choice']}", e["reason"]]
            for e in p.get("sound") or []
        ],
    )
    table(
        "B-roll",
        ["n", "id", "output", "insert", "why"],
        [
            [e["n"], _idc(e), f"{_tc(e['out0'])}-{_tc(e['out1'])}", f"{e['insert']} ({e['layout']})", e["reason"]]
            for e in p.get("broll") or []
        ],
    )
    table(
        "Source cards",
        ["n", "id", "output", "source", "why"],
        [
            [e["n"], _idc(e), f"{_tc(e['out0'])}-{_tc(e['out1'])}", f"{e['phrase']} / {e['url']}", e["reason"]]
            for e in p.get("cards") or []
        ],
    )
    table(
        "Face beats",
        ["n", "id", "output", "why"],
        [[e["n"], _idc(e), f"{_tc(e['out0'])}-{_tc(e['out1'])}", e["reason"]] for e in p.get("layout") or []],
    )
    if any(e.get("reason") for e in p["captions"]):
        table(
            "Captions",
            ["n", "id", "output", "why", "text"],
            [[e["n"], _idc(e), f"{_tc(e['t0'])}-{_tc(e['t1'])}", e.get("reason", ""), e["text"]] for e in p["captions"]],
        )
    else:
        table(
            "Captions",
            ["n", "id", "output", "text"],
            [[e["n"], _idc(e), f"{_tc(e['t0'])}-{_tc(e['t1'])}", e["text"]] for e in p["captions"]],
        )
    return "\n".join(L).rstrip() + "\n"
