"""B-roll placement (``docs/stages/broll.md``): where a short clip covers the A-roll picture, on the output timeline.

Pure: no file access. The ``broll`` stage feeds it the kept words (take time, mapped onto the cut), the sentences, the
EDL pieces and chapters and the profile's inserts, and writes what it returns to ``work/broll.json``.

Rules, in order:

1. **Match.** A phrase matches a run of kept words, case-insensitively: every phrase word but the last equals its
   word, the last is a prefix of its word (``"temperature anomal"`` matches "temperature anomalies").
2. **Span.** It starts ``lead_s`` before the first matched word and runs to the end of that word's sentence (its last
   kept word). A ``data`` insert (the default ``kind``: a chart or map to read) runs on through the following
   sentences until it has been up ``min_read_s`` (8 s by default), then through every further sentence that speaks
   one of its phrases again (the same thought), while that stays within the clip's length. It is then clamped to
   ``[min_s, max_s]``, to the chapter it starts in and to the runtime; a data span still shorter than ``min_read_s``
   is left out (too quick to read). ``footage`` inserts keep the sentence and ``min_s``. A start within
   ``join_guard_s`` of a cut join moves to just after the join. Edges snap to output frames.
3. **Merge.** Spans of one insert that overlap or sit within ``merge_gap_s`` of each other become one (at most
   ``max_s`` long).
4. **Spacing.** In time order, a span is kept only ``min_gap_s`` or more after the previous kept span ends, and while
   fewer than ``max_per_min`` spans start in the 60 s before it.
5. **Vetoes** (edits.json ``broll``, from a review reject) come off last, so every other span keeps its place and id.

After placement each span picks its **window** of the clip: ``at_s`` (a clip-time hint) first; else, with
``years = [first, last]`` (the years the clip runs through), the latest year or decade spoken in the span sets where
the window ends; else ``window = "end"`` (or ``"auto"`` on a ``cumulative`` animation) shows the clip's end; else the
clip plays from its ``playback`` position. A window shorter than the span holds its last frame (``hold``), slows down
to fill it (``slow``, never below ``MIN_SPEED``, then holds) or loops (``loop``). Data spans ease in and out over
``transition_s`` (1 s by default, smoothstep); footage keeps ``broll.transition_s`` and a linear crossfade.

Ids are R2 decision ids, ``broll:<hash>`` over the insert name and the Take time of the first matched word: the
length and window choices never change them, so a review veto still finds its span.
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
MIN_SPEED = 0.5  # ``slow`` overrun: the slowest a window plays before it holds
DATA_READ_S = 8.0  # a data visual's default min_read_s
DATA_TRANSITION_S = 1.0  # and its eased crossfade
YEAR = re.compile(r"^(\d{4})('?s)?[.,!?;:]*$")  # "2023", "1950s", "1950's,"; never "2,000" or "2.5"
INSERT_DEFAULTS = {
    "kind": "data",
    "phrases": [],
    "min_s": 4.0,
    "max_s": 14.0,
    "playback": "restart",
    "overrun": "hold",
    "layout": "screen+cam",
    "min_read_s": None,
    "window": "auto",
    "at_s": None,
    "years": [],
    "cumulative": False,
    "transition_s": None,
}
KINDS = ("data", "footage")
WINDOWS = ("auto", "start", "end")
PLAYBACK = ("restart", "continue")
OVERRUN = ("hold", "slow", "loop")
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
    raw: str = ""


def kept_words(words: list[dict], pieces: list[Piece]) -> list[Kept]:
    """The words the output plays (``timeline.words_in_pieces`` rules), with their take index and time."""
    out = []
    for k, w in enumerate(words):
        got = words_in_pieces([w], pieces)
        if got:
            out.append(Kept(int(w.get("i", k)), float(w["t0"]), float(got[0][0]), float(got[0][1]), norm(w["w"]), str(w["w"])))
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
    data = c["kind"] == "data"
    if c["min_read_s"] is None or float(c["min_read_s"]) < 0:
        c["min_read_s"] = DATA_READ_S if data else 0.0
    c["min_read_s"] = min(float(c["min_read_s"]), c["max_s"])
    if c["at_s"] is not None and float(c["at_s"]) < 0:
        c["at_s"] = None
    if c["transition_s"] is not None and float(c["transition_s"]) < 0:
        c["transition_s"] = None
    if c["transition_s"] is None and data:
        c["transition_s"] = DATA_TRANSITION_S
    c["ease"] = "smooth" if data else "linear"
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


def _sentences_after(kept: list[Kept], k: int, sent_of: dict[int, int]) -> list[tuple[float, int, int]]:
    """``(output end, first kept index, last kept index)`` of each kept sentence after the one of kept word ``k``."""
    sid = sent_of.get(kept[k].i)
    out: list[tuple[float, int, int]] = []
    j = k + 1
    while j < len(kept) and sid is not None and sent_of.get(kept[j].i) == sid:
        j += 1
    while j < len(kept):
        cur, a = sent_of.get(kept[j].i), j
        while j + 1 < len(kept) and cur is not None and sent_of.get(kept[j + 1].i) == cur:
            j += 1
        out.append((kept[j].out1, a, j))
        j += 1
    return out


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
    joins = sorted({edge for a, b in zip(pieces, pieces[1:]) for edge in (a.out1, b.out0)})
    gaps = [(a.f1, b.f0) for a, b in zip(pieces, pieces[1:]) if b.f0 > a.f1]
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
                own_end = end  # a later match merged into an earlier span extends it to this sentence's end only
                start = f0 / fps
                length = "to the end of its sentence"
                read = float(ic["min_read_s"])
                nfr = int((clip_frames or {}).get(name) or 0)
                useful = (nfr / fps / (MIN_SPEED if ic["overrun"] == "slow" else 1.0)) if nfr else ic["max_s"]
                if read > 0:
                    limit = min(start + ic["max_s"], chapter_end(start), float(runtime))  # output time
                    more = _sentences_after(kept, k + len(pt) - 1, sent_of)
                    n_on = 0
                    while end - start < read - 1e-9 and n_on < len(more) and more[n_on][0] <= limit + 1e-9:
                        end = more[n_on][0]
                        n_on += 1
                    if n_on:
                        length = f"on through {n_on} more sentence(s) to stay up min_read_s ({read:g} s)"
                    n_topic = 0
                    for e, a, b in more[n_on:]:
                        said = any(
                            matches(q, toks[i : i + len(q)]) for q in map(phrase_tokens, ic["phrases"]) for i in range(a, b + 1)
                        )
                        if not said or e > min(limit, start + max(read, useful)) + 1e-9:
                            break
                        end, n_topic = e, n_topic + 1
                    if n_topic:
                        length += f"; on through {n_topic} more sentence(s) that speak of it again"
                    if end - start < read - 1e-9 and end < limit - 1e-9:
                        end = start + read  # no sentence end in reach: pad to min_read_s
                        length += f"; padded to min_read_s ({read:g} s)"
                end = min(max(end, start + ic["min_s"]), start + ic["max_s"], chapter_end(start), float(runtime))
                f1 = min(total, round(end * fps))
                f1 = min([f1, *(a for a, _b in gaps if f0 < a < f1)])
                cand = {"insert": name, "phrase": phrase, "src": round(w.src, 6), "word_out": round(w.out0, 6)}
                cand |= {
                    "f0": f0,
                    "f1": f1,
                    "out0": round(f0 / fps, 6),
                    "out1": round(f1 / fps, 6),
                    "max_f": round((min(ic["max_s"], max(read, useful)) if read > 0 else ic["max_s"]) * fps),
                    "own_f": min(f1, round(own_end * fps)) if read > 0 else f1,
                }
                cand |= {"layout": ic["layout"], "playback": ic["playback"], "overrun": ic["overrun"], "kind": ic["kind"]}
                cand |= {"transition_s": ic["transition_s"], "ease": ic["ease"], "length": length}
                cand["key"] = [name, ms(w.src)]
                cand["id"] = decision_key("broll", cand["key"])
                if f1 - f0 < round(ic["min_s"] * fps):
                    why = "the chapter or the video ends" if f0 < total else "no clean start before the end"
                    out.dropped.append(cand | {"reason": f"shorter than min_s ({ic['min_s']:g} s): {why}"})
                    continue
                if f1 - f0 < round(read * fps):
                    out.dropped.append(
                        cand | {"reason": f"shorter than min_read_s ({read:g} s), too quick to read: the chapter or video ends"}
                    )
                    continue
                cand["reason"] = f"{phrase!r} spoken at {w.out0:.2f} s; runs {length}"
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
        across_gap = last is not None and any(last["f1"] <= a and b <= x["f0"] for a, b in gaps)
        if last is not None and not across_gap and x["f0"] <= last["f1"] + round(merge_gap * fps):
            last["f1"] = min(max(last["f1"], x["own_f"]), last["f0"] + last["max_f"])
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
    # the clip window: a time hint, a spoken year, the end of a cumulative animation, else the playback position
    pos: dict[str, int] = {}
    for x in spans:
        ic = insert_cfg(inserts[x["insert"]])
        n = int((clip_frames or {}).get(x["insert"]) or 0)
        need = x["f1"] - x["f0"]
        p = pos.get(x["insert"], 0) if x["playback"] == "continue" else 0
        if n and p >= n:
            p = 0
        stop = n  # the window's end (exclusive clip frame): past it the clip holds, slows or loops
        win = {"mode": "start", "reason": "from the clip's start" if p == 0 else f"continues at clip frame {p}"}
        yr = _spoken_years(kept, x, ic.get("years") or [])
        if ic["at_s"] is not None:
            p = max(0, min(round(float(ic["at_s"]) * fps), max(0, n - 1))) if n else round(float(ic["at_s"]) * fps)
            win = {"mode": "at_s", "reason": f"the insert's time hint at_s = {float(ic['at_s']):g} s"}
        elif yr and n and ic["window"] != "start":
            y0, y1 = (int(v) for v in ic["years"][:2])
            at = lambda y, y0=y0, y1=y1, n=n: round((min(max(y, y0), y1) - y0) / max(1, y1 - y0) * n)  # noqa: E731
            (said, ylast), first = yr[-1], yr[0][1] if len(yr) > 1 else None
            stop = max(1, at(ylast))
            p = max(0, stop - need) if first is None else max(at(first), stop - need)
            p = min(p, stop - 1)
            win = {"mode": "year", "reason": f"{said!r} spoken: the window ends at {ylast} of {y0}-{y1}"}
            if first is not None:
                win["reason"] = f"{yr[0][0]!r} to {said!r} spoken: the window runs {first}-{ylast} of {y0}-{y1}"
        elif n and (ic["window"] == "end" or (ic["window"] == "auto" and ic["cumulative"])):
            p = max(0, n - need)
            why = "window = end" if ic["window"] == "end" else "a cumulative animation"
            win = {"mode": "end", "reason": f"{why}: shows the clip's end, where the data is latest"}
        x["clip_f0"] = p
        if n:
            x["clip_f1"] = stop
        if n and x["overrun"] == "slow" and stop - p < need:
            x["speed"] = round(max(MIN_SPEED, (stop - p) / need), 6)
            win["reason"] += f"; slowed to {x['speed']:.2f}x to fill the span"
        if n and stop - p < need and x["overrun"] != "loop":
            win["reason"] += f"; holds clip frame {stop - 1} past the window"
        win |= {"clip_f0": p, "speed": x.get("speed", 1.0)} | ({"clip_f1": stop} if n else {})
        x["window"] = win
        x["reason"] += f"; window: {win['reason']}"
        pos[x["insert"]] = p + need
        x.pop("max_f", None)
        x.pop("own_f", None)
    for x in out.dropped:
        x.pop("max_f", None)
        x.pop("own_f", None)
    out.spans = spans
    for x in spans:
        out.considered.append(
            _record(f"B-roll {x['insert']} at {x['out0']:.2f} s", {"insert": x["insert"]}, x["reason"], x["id"], x)
        )
    for x in out.dropped:
        out.considered.append(_record(f"B-roll {x['insert']} at {x['out0']:.2f} s", None, "no B-roll: " + x["reason"], None, x))
    return out


def _spoken_years(kept: list[Kept], span: dict, years: list) -> list[tuple[str, int]]:
    """The years spoken inside the span within ``years = [first, last]``, as ``(word, year)`` sorted by year: the
    first and last set the window (one year: where it ends). A decade ("1950s") counts as its last year. Only a bare
    four-digit word is a year ("2,000" and "2.5" are not)."""
    if len(years) < 2:
        return []
    y0, y1 = int(years[0]), int(years[1])
    out = []
    for w in kept:
        if not (span["out0"] - 0.5 <= w.out0 < span["out1"]):
            continue
        m = YEAR.match((w.raw or w.tok).strip().strip("\"'(\u201c\u201d"))
        if not m:
            continue
        y = int(m.group(1))
        if y0 <= y <= y1:
            out.append((w.tok, min(y + (9 if m.group(2) else 0), y1)))
    uniq = {y: tok for tok, y in sorted(out, key=lambda t: t[1])}  # a year said twice is one year, not a range
    return [(tok, y) for y, tok in sorted(uniq.items())]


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
