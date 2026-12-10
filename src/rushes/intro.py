"""Frame-exact placement of an intro sting after a spoken hook."""

from __future__ import annotations

import math
from copy import deepcopy

from .decision_id import decision_key, ms
from .timeline import from_dicts, to_output

MIN_HOOK_S = 4.0
MAX_HOOK_S = 20.0


def _salience_sid(salience: object) -> int | None:
    """Read the deliberately small hook contract, tolerating common salience artifact shapes."""
    if isinstance(salience, list):
        ranked = [x for x in salience if isinstance(x, dict) and ("sid" in x or "id" in x)]
        if ranked:
            best = max(ranked, key=lambda x: float(x.get("salience", x.get("score", 0.0))))
            return int(best.get("sid", best.get("id")))
        return None
    if not isinstance(salience, dict):
        return None
    for key in ("hook_sid", "sid"):
        if key in salience:
            return int(salience[key])
    hook = salience.get("hook")
    if isinstance(hook, int):
        return hook
    if isinstance(hook, dict) and ("sid" in hook or "id" in hook):
        return int(hook.get("sid", hook.get("id")))
    for key in ("sentences", "items", "ranked"):
        sid = _salience_sid(salience.get(key))
        if sid is not None:
            return sid
    return None


def _sentence_boundary(sentence: dict, words: list[dict], pieces: list[dict], fps: float) -> tuple[int, float, float] | None:
    """Return ``(output frame, take time, spoken end in output time)`` in the clean word gap after ``sentence``."""
    ps = from_dicts(pieces, fps)
    w1 = int(sentence["w1"])
    if w1 >= len(words):
        return None
    last = words[w1]
    spoken_end = to_output(ps, float(last["t1"]))
    if spoken_end is None:
        return None
    nxt = words[w1 + 1] if w1 + 1 < len(words) else None
    lo = float(last["t1"])
    hi = float(nxt["t0"]) if nxt is not None else lo
    take = lo
    p = next((p for p in ps if p.src0 - 1e-6 <= take <= p.src1 + 1e-6), None)
    if p is None:
        # A cut already exists in this gap: use its output edge. It is safe by the cut validator.
        p = next((p for p in ps if p.src1 + 1e-6 >= lo), None)
        if p is None:
            return None
        return p.f1, p.src1, float(spoken_end)
    f = math.ceil((p.out0 + take - p.src0) * fps - 1e-9)
    f = min(p.f1, max(p.f0, f))
    take = p.src0 + (f - p.f0) / fps
    if nxt is not None and take > hi + 1e-6:
        return None
    if any(float(w["t0"]) + 1e-6 < take < float(w["t1"]) - 1e-6 for w in words):
        return None
    return f, take, float(spoken_end)


def _split_and_shift(
    pieces: list[dict], sentences: list[dict], at_frame: int, at_take: float, intro_frames: int, fps: float
) -> list[dict]:
    out: list[dict] = []
    before_sids = {int(s["id"]) for s in sentences if float(s["t1"]) <= at_take + 1e-6}
    for raw in deepcopy(pieces):
        f0, f1 = int(raw["f0"]), int(raw["f1"])
        if f0 < at_frame < f1:
            left = dict(raw)
            left["src1"] = round(at_take, 6)
            left["out1"] = round(at_frame / fps, 6)
            left["f1"] = at_frame
            left["sids"] = [s for s in raw.get("sids", []) if int(s) in before_sids]
            right = dict(raw)
            right["src0"] = round(at_take, 6)
            right["f0"], right["f1"] = at_frame + intro_frames, f1 + intro_frames
            right["out0"], right["out1"] = round(right["f0"] / fps, 6), round(right["f1"] / fps, 6)
            right["sids"] = [s for s in raw.get("sids", []) if int(s) not in before_sids]
            out.extend((left, right))
        elif f0 >= at_frame:
            raw["f0"], raw["f1"] = f0 + intro_frames, f1 + intro_frames
            raw["out0"], raw["out1"] = round(raw["f0"] / fps, 6), round(raw["f1"] / fps, 6)
            out.append(raw)
        else:
            out.append(raw)
    return out


def place_intro(
    words: list[dict],
    sentences: list[dict],
    pieces: list[dict],
    fps: float,
    intro_frames: int,
    *,
    requested: str,
    salience: object = None,
) -> tuple[list[dict], dict | None]:
    """Place a sting after a complete kept sentence, or record why ``after_hook`` fell back to the start.

    ``start`` returns the pieces byte-shape unchanged and no decision, preserving pre-feature EDLs.
    """
    if requested != "after_hook" or intro_frames <= 0:
        return deepcopy(pieces), None
    kept = {int(s) for p in pieces for s in p.get("sids", [])}
    candidates: list[tuple[dict, tuple[int, float, float]]] = []
    for s in sentences:
        if int(s["id"]) not in kept:
            continue
        b = _sentence_boundary(s, words, pieces, fps)
        if b is not None and b[2] <= MAX_HOOK_S + 1e-6:
            candidates.append((s, b))
    sal_sid = _salience_sid(salience)
    chosen = next(((s, b) for s, b in candidates if int(s["id"]) == sal_sid), None) if sal_sid is not None else None
    source = "salience" if chosen is not None else "rules"
    if chosen is None:
        first_two = [int(s["id"]) for s in sentences if int(s["id"]) in kept][:2]
        chosen = next(((s, b) for s, b in candidates if int(s["id"]) in first_two and b[2] >= MIN_HOOK_S - 1e-6), None)
    if chosen is None:
        reason = "after_hook fell back to start: no complete one- or two-sentence hook ends between 4 and 20 seconds"
        key = ["requested", "after_hook"]
        return deepcopy(pieces), {
            "id": decision_key("intro", key),
            "key": key,
            "place": "start",
            "requested": "after_hook",
            "fallback": True,
            "reason": reason,
            "frames": int(intro_frames),
            "duration": round(intro_frames / fps, 6),
        }
    sentence, (at_frame, at_take, spoken_end) = chosen
    sid = int(sentence["id"])
    reason = (
        f"salience picked sentence {sid}; sting at its clean sentence boundary {at_frame / fps:.2f} s"
        if source == "salience"
        else f"first sentence end after 4 s (sentence {sid}); sting at its clean sentence boundary {at_frame / fps:.2f} s"
    )
    key = ["main", ms(at_take)]
    decision = {
        "id": decision_key("intro", key),
        "key": key,
        "place": "after_hook",
        "requested": "after_hook",
        "fallback": False,
        "source": source,
        "hook_sid": sid,
        "hook_end": round(spoken_end, 6),
        "at_frame": int(at_frame),
        "at": round(at_frame / fps, 6),
        "at_take": round(at_take, 6),
        "frames": int(intro_frames),
        "duration": round(intro_frames / fps, 6),
        "reason": reason,
    }
    return _split_and_shift(pieces, sentences, at_frame, at_take, intro_frames, fps), decision
