"""B-roll placement (``docs/stages/broll.md``): where a short clip covers the A-roll picture, on the output timeline.

Pure: no file access. The ``broll`` stage feeds it the kept words (take time, mapped onto the cut), the sentences, the
EDL pieces and chapters and the profile's inserts, and writes what it returns to ``work/broll.json``.

Rules, in order:

1. **Match.** A phrase matches a run of kept words, case-insensitively: every phrase word but the last equals its
   word, the last is a prefix of its word (``"temperature anomal"`` matches "temperature anomalies").
2. **Span.** It starts ``lead_s`` before the first matched word and runs to the end of that word's sentence (its last
   kept word), then is clamped to ``[min_s, max_s]``, to the chapter it starts in and to the runtime. A start within
   ``join_guard_s`` of a cut join moves to just after the join. Edges snap to output frames.
3. **Merge.** Spans of one insert that overlap or sit within ``merge_gap_s`` of each other become one (at most
   ``max_s`` long).
4. **Spacing.** In time order, a span is kept only ``min_gap_s`` or more after the previous kept span ends, and while
   fewer than ``max_per_min`` spans start in the 60 s before it.
5. **Vetoes** (edits.json ``broll``, from a review reject) come off last, so every other span keeps its place and id.

Ids are R2 decision ids, ``broll:<hash>`` over the insert name and the Take time of the first matched word.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from .decision_id import decision_key, ms
from .timeline import Piece, words_in_pieces

WINDOW_S = 60.0
VETO_TOL = 0.0015  # a veto's take time (3 decimals in edits.json) matches the span anchored within this
DEFAULTS = {
    "max_per_min": 2.0,
    "min_gap_s": 15.0,
    "lead_s": 0.2,
    "merge_gap_s": 2.0,
    "join_guard_s": 0.3,
}
INSERT_DEFAULTS = {
    "phrases": [],
    "min_s": 4.0,
    "max_s": 14.0,
    "playback": "restart",
    "overrun": "hold",
    "layout": "screen+cam",
}
PLAYBACK = ("restart", "continue")
OVERRUN = ("hold", "loop")
LAYOUTS = ("screen+cam", "screen")


def norm(word: str) -> str:
    """A word as phrases compare it: lower case, letters, digits and inner apostrophes only."""
    return re.sub(r"[^\w']+", "", str(word).casefold()).strip("'")


def phrase_tokens(phrase: str) -> list[str]:
    return [t for t in (norm(x) for x in str(phrase).split()) if t]


def matches(tokens: list[str], words: list[str]) -> bool:
    """``tokens`` against the same number of normalised ``words``: exact except the last, which is a prefix."""
    if not tokens or len(words) < len(tokens):
        return False
    *head, last = tokens
    return all(a == b for a, b in zip(head, words)) and words[len(tokens) - 1].startswith(last)


@dataclass
class Kept:
    """A kept word: its index in words.json, take start, output interval, normalised text."""

    i: int
    src: float
    out0: float
    out1: float
    tok: str


def kept_words(words: list[dict], pieces: list[Piece]) -> list[Kept]:
    """The words the output plays (``timeline.words_in_pieces`` rules), with their take index and time."""
    out = []
    for k, w in enumerate(words):
        got = words_in_pieces([w], pieces)
        if got:
            out.append(Kept(int(w.get("i", k)), float(w["t0"]), float(got[0][0]), float(got[0][1]), norm(w["w"])))
    return out


@dataclass
class Plan:
    spans: list[dict] = field(default_factory=list)
    dropped: list[dict] = field(default_factory=list)
    considered: list[dict] = field(default_factory=list)  # agent-mind records (``considering`` / ``decided``)


def insert_cfg(raw: dict | None) -> dict:
    """An insert's settings with the defaults filled in."""
    c = {**INSERT_DEFAULTS, **(raw or {})}
    c["min_s"], c["max_s"] = float(c["min_s"]), float(c["max_s"])
    if c["max_s"] < c["min_s"]:
        c["max_s"] = c["min_s"]
    return c


def _sentence_end(kept: list[Kept], k: int, sent_of: dict[int, int]) -> float:
    """Output end of the sentence of kept word ``k``: its last kept word (the word itself without sentences)."""
    sid = sent_of.get(kept[k].i)
    end = kept[k].out1
    for w in kept[k + 1 :]:
        if sid is None or sent_of.get(w.i) != sid:
            break
        end = w.out1
    return end


def _guard(f0: int, joins: list[float], guard: float, fps: float) -> int:
    """The first frame at or after ``f0`` that is not within ``guard`` seconds of a join."""
    moved = True
    while moved:
        moved = False
        for j in joins:
            if abs(f0 / fps - j) < guard - 1e-9:
                f0 = max(f0, math.ceil((j + guard) * fps - 1e-9))
                moved = True
    return f0


def _record(subject: str, chosen: dict | None, reason: str, decision_id: str | None, cand: dict) -> dict:
    return {
        "subject": subject,
        "candidates": [{"insert": cand["insert"], "out0": cand["out0"], "out1": cand["out1"]}, {"insert": None}],
        "criteria": ["phrase spoken", "sentence length", "min_s / max_s", "chapter and join edges", "spacing", "review vetoes"],
        "scores": [1.0 if chosen else 0.0, 0.0 if chosen else 1.0],
        "chosen": chosen,
        "reason": reason,
        "rejected": [] if chosen else [{"insert": cand["insert"]}],
        "confidence": 1.0,
        "decision_id": decision_id,
    }


def plan(
    words: list[dict],
    sentences: list[dict],
    pieces: list[Piece],
    chapters: list[dict],
    runtime: float,
    fps: float,
    inserts: dict[str, dict],
    cfg: dict | None = None,
    vetoes: list[dict] | None = None,
    clip_frames: dict[str, int] | None = None,
) -> Plan:
    """Place the B-roll spans of ``inserts`` (name -> settings) on the output of ``pieces`` (see the module rules).

    ``words``: words.json (take time, ``i``); ``sentences``: ``{id, w0, w1}`` word-index ranges; ``chapters``: the
    EDL's (output ``t``); ``vetoes``: edits.json ``broll`` entries ``{insert, t, hide}``; ``clip_frames``: each insert
    clip's length in output frames (``continue`` playback carries the position across spans)."""
    c = {**DEFAULTS, **{k: v for k, v in (cfg or {}).items() if v is not None}}
    guard, lead, merge_gap = float(c["join_guard_s"]), float(c["lead_s"]), float(c["merge_gap_s"])
    min_gap, per_min = float(c["min_gap_s"]), float(c["max_per_min"])
    total = round(float(runtime) * fps)
    out = Plan()
    if total <= 0 or not inserts:
        return out
    kept = kept_words(words, pieces)
    toks = [w.tok for w in kept]
    sent_of = {}
    for s in sentences or []:
        for i in range(int(s["w0"]), int(s["w1"]) + 1):
            sent_of[i] = int(s["id"])
    joins = [p.out0 for p in pieces[1:]]
    ch_starts = sorted(float(ch["t"]) for ch in chapters or [])

    def chapter_end(t: float) -> float:
        nxt = [x for x in ch_starts if x > t + 1e-9]
        return nxt[0] if nxt else float(runtime)

    # 1-2: every match becomes a candidate span
    cands: list[dict] = []
    for name in sorted(inserts):
        ic = insert_cfg(inserts[name])
        for phrase in ic["phrases"]:
            pt = phrase_tokens(phrase)
            for k in range(len(kept) - len(pt) + 1 if pt else 0):
                if not matches(pt, toks[k : k + len(pt)]):
                    continue
                w = kept[k]
                f0 = _guard(max(0, round((w.out0 - lead) * fps)), joins, guard, fps)
                end = _sentence_end(kept, k + len(pt) - 1, sent_of)
                start = f0 / fps
                end = min(max(end, start + ic["min_s"]), start + ic["max_s"], chapter_end(start), float(runtime))
                f1 = min(total, round(end * fps))
                cand = {"insert": name, "phrase": phrase, "src": round(w.src, 6), "word_out": round(w.out0, 6)}
                cand |= {
                    "f0": f0,
                    "f1": f1,
                    "out0": round(f0 / fps, 6),
                    "out1": round(f1 / fps, 6),
                    "max_f": round(ic["max_s"] * fps),
                }
                cand |= {"layout": ic["layout"], "playback": ic["playback"], "overrun": ic["overrun"]}
                cand["key"] = [name, ms(w.src)]
                cand["id"] = decision_key("broll", cand["key"])
                if f1 - f0 < round(ic["min_s"] * fps):
                    why = "the chapter or the video ends" if f0 < total else "no clean start before the end"
                    out.dropped.append(cand | {"reason": f"shorter than min_s ({ic['min_s']:g} s): {why}"})
                    continue
                cand["reason"] = f"{phrase!r} spoken at {w.out0:.2f} s; runs to the end of its sentence"
                cands.append(cand)
    cands.sort(key=lambda x: (x["f0"], x["insert"], x["src"]))
    # dedupe: one candidate per (insert, anchor word); two phrases on the same words keep the first
    seen: set[tuple] = set()
    uniq = []
    for x in cands:
        if (x["insert"], x["src"]) in seen:
            continue
        seen.add((x["insert"], x["src"]))
        uniq.append(x)
    # 3: merge one insert's nearby spans
    merged: list[dict] = []
    for x in uniq:
        last = next((m for m in reversed(merged) if m["insert"] == x["insert"]), None)
        if last is not None and x["f0"] <= last["f1"] + round(merge_gap * fps):
            last["f1"] = min(max(last["f1"], x["f1"]), last["f0"] + last["max_f"])
            last["out1"] = round(last["f1"] / fps, 6)
            last.setdefault("merged", []).append(x["id"])
            last["reason"] += f"; merged with {x['phrase']!r} at {x['word_out']:.2f} s"
            continue
        merged.append(x)
    merged.sort(key=lambda x: (x["f0"], x["insert"]))
    # 4: spacing and the per-minute cap, in time order
    taken: list[dict] = []
    for x in merged:
        prev = taken[-1] if taken else None
        if prev is not None and x["f0"] < prev["f1"]:
            out.dropped.append(x | {"reason": f"overlaps {prev['id']}"})
            continue
        if prev is not None and (x["f0"] - prev["f1"]) / fps < min_gap - 1e-9:
            out.dropped.append(x | {"reason": f"within broll.min_gap_s ({min_gap:g} s) of {prev['id']}"})
            continue
        if per_min > 0 and sum(x["f0"] - t["f0"] < WINDOW_S * fps for t in taken) + 1 > per_min:
            out.dropped.append(x | {"reason": f"over broll.max_per_min ({per_min:g} per minute)"})
            continue
        taken.append(x)
    # 5: review vetoes last, so every other span keeps its place and id
    vs = [(str(v.get("insert")), float(v["t"])) for v in vetoes or [] if v.get("hide", True)]
    spans = []
    for x in taken:
        if any(n == x["insert"] and abs(t - x["src"]) < VETO_TOL for n, t in vs):
            out.dropped.append(x | {"reason": f"vetoed in review ({x['id']})"})
            continue
        spans.append(x)
    # playback position: restart from the clip's start, or continue where the insert's last span stopped
    pos: dict[str, int] = {}
    for x in spans:
        n = int((clip_frames or {}).get(x["insert"]) or 0)
        p = pos.get(x["insert"], 0) if x["playback"] == "continue" else 0
        if n and p >= n:
            p = 0
        x["clip_f0"] = p
        pos[x["insert"]] = p + (x["f1"] - x["f0"])
        x.pop("max_f", None)
    for x in out.dropped:
        x.pop("max_f", None)
    out.spans = spans
    for x in spans:
        out.considered.append(
            _record(f"B-roll {x['insert']} at {x['out0']:.2f} s", {"insert": x["insert"]}, x["reason"], x["id"], x)
        )
    for x in out.dropped:
        out.considered.append(_record(f"B-roll {x['insert']} at {x['out0']:.2f} s", None, "no B-roll: " + x["reason"], None, x))
    return out


def opaque_frames(span: dict, fps: float) -> tuple[int, int] | None:
    """Output frames ``[a, b)`` where the span's picture is fully opaque as rendered: from two frames after the first
    frame at or after ``out0 + fade``, through the last frame at or before ``out1 - fade``. None when the fades meet. One rule for moves, bokeh and captions (a symmetric frame rounding of the fade would call a still
    translucent frame opaque at a fractional rate such as 29.97)."""
    f0, f1 = int(span["f0"]), int(span["f1"])
    fade = float(span.get("fade") or 0.0)
    if fade <= 0:
        return (f0, f1) if f1 > f0 else None
    out0 = float(span.get("out0", f0 / fps))
    out1 = float(span.get("out1", f1 / fps))
    # ffmpeg's fade evaluates its ramp on coarse timestamps: the rendered alpha lags the ideal curve by up to two
    # frames at a fade-in's end (measured: 243/255 two frames past it at 59.94, 246/255 one frame past it at 29.97),
    # and a fade-out never starts early. So the entry keeps two frames of margin; the exit is exact.
    # (``tests/test_broll.py`` measures the rendered alpha at 23.976, 29.97 and 59.94 fps.)
    a = max(f0, math.ceil((out0 + fade) * fps - 1e-4) + 2)
    b = min(f1, math.floor((out1 - fade) * fps + 1e-4) + 1)
    return (a, b) if b > a else None


def covered(spans: list[dict], f0: int, f1: int) -> dict | None:
    """The span covering output frames ``[f0, f1)`` entirely, if any."""
    return next((s for s in spans if int(s["f0"]) <= f0 and f1 <= int(s["f1"])), None)


def touching(spans: list[dict], f0: int, f1: int) -> dict | None:
    """A span that shares any frame with ``[f0, f1)``, if any."""
    return next((s for s in spans if int(s["f0"]) < f1 and f0 < int(s["f1"])), None)
