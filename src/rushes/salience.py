"""Per-sentence salience: how much each kept sentence matters, for stages that should act only on what is said
(camera moves, emphasis). Written by ``plan`` as ``work/salience.json`` (``rushes.salience/1``).

Each kept sentence gets ``score`` (0-1), one ``reason`` and the ``cues`` behind it. Reasons:

- ``number``: a figure, a year, a percentage, a quantity word;
- ``turn``: a contrast or reveal ("but", "however", "turns out", "actually", "instead");
- ``emphasis``: a superlative or intensifier ("most", "biggest", "never", "really important"), an exclamation;
- ``punchline``: the sentence that ends a topic (the last before a chapter starts, or the last of the video);
- ``key_point``: a signposted point ("the point is", "that's why") or a sentence dense in the transcript's keywords;
- ``none``: score under 0.15.

Rules always give a complete, deterministic answer. A model may propose scores for some sentences (``merge_model``);
a proposal for an unknown id, out of range or with an unknown reason is dropped, and every sentence it does not name
keeps its rules score capped at 0.4, so the model's picks stand out (ADR 0002).
"""

from __future__ import annotations

import re

from .phrases import is_function, stem, tokens

REASONS = ("key_point", "emphasis", "number", "punchline", "turn", "none")
NONE_BELOW = 0.15
UNLISTED_CAP = 0.4

_NUMBER_WORDS = re.compile(
    r"\b(\d[\d,.]*|hundred|hundreds|thousand|thousands|million|millions|billion|billions|percent|per cent|degrees?|"
    r"twice|double|triple|half|a third|a quarter|dozen|decades?|centur(?:y|ies))\b",
    re.I,
)
_TURN = (
    "but", "however", "turns out", "turned out", "it turns out", "actually", "instead", "although", "yet",
    "on the other hand", "the thing is", "the problem is", "surprisingly", "in fact", "except",
)  # fmt: skip
_EMPHASIS = (
    "most", "least", "best", "worst", "biggest", "largest", "smallest", "highest", "lowest", "fastest", "never",
    "always", "every single", "really important", "crucial", "critical", "huge", "enormous", "incredible",
    "remarkable", "absolutely", "extremely", "the only",
)  # fmt: skip
_KEY = (
    "the point is", "the key", "what matters", "the important thing", "that's why", "that is why", "in short",
    "the bottom line", "the reason", "the main", "the whole idea", "this means", "which means",
)  # fmt: skip
_NOT_SUPERLATIVE = {"interest", "suggest", "request", "forest", "honest", "test", "latest", "modest", "rest", "west"}


def _has(text: str, phrases: tuple[str, ...]) -> list[str]:
    low = " " + re.sub(r"[^a-z0-9' ]+", " ", text.lower()) + " "
    return [p for p in phrases if f" {p} " in low]


def _sentence_score(text: str, keywords: set[str], ends_topic: bool) -> tuple[float, str, list[str]]:
    parts: dict[str, float] = {}
    cues: list[str] = []
    nums = _NUMBER_WORDS.findall(text)
    if nums:
        parts["number"] = 0.35 + 0.05 * min(len(nums) - 1, 2)
        cues += [f"number: {n}" for n in dict.fromkeys(n.lower() for n in nums)][:3]
    turns = _has(text, _TURN)
    if turns:
        lead = text.strip().lower().startswith(tuple(turns))
        parts["turn"] = 0.35 if lead or any(" " in t for t in turns) else 0.25
        cues += turns[:3]
    emph = _has(text, _EMPHASIS) + [
        w for w in tokens(text) if len(w) > 5 and w.lower().endswith("est") and w.lower() not in _NOT_SUPERLATIVE
    ]
    if emph or text.rstrip().endswith("!"):
        parts["emphasis"] = 0.3
        cues += (emph or ["!"])[:3]
    if ends_topic:
        parts["punchline"] = 0.25
        cues.append("ends a topic")
    key = _has(text, _KEY)
    content = [stem(w) for w in tokens(text) if not is_function(w) and len(w) > 2]
    dense = len({w for w in content if w in keywords})
    if key or dense >= 2:
        parts["key_point"] = (0.3 if key else 0.0) + 0.1 * min(dense, 3)
        cues += key[:2] + ([f"{dense} keywords"] if dense >= 2 else [])
    if len(content) < 2:  # filler, "okay", a fragment: nothing to act on
        parts = {k: v * 0.3 for k, v in parts.items()}
    score = round(min(1.0, sum(parts.values())), 3)
    if score < NONE_BELOW or not parts:
        return score, "none", cues
    order = ("number", "turn", "emphasis", "key_point", "punchline")  # ties: the most concrete cue
    reason = max(parts, key=lambda k: (parts[k], -order.index(k)))
    return score, reason, cues


def rules_salience(kept: list[dict], chapter_starts: set[int], keywords: list[str]) -> list[dict]:
    """Salience of every kept sentence, in order: ``{id, score, reason, cues, source: "rules"}``.
    ``chapter_starts``: sentence ids where a chapter starts (the sentence before one ends a topic)."""
    kw = {stem(k) for k in keywords}
    out = []
    for i, s in enumerate(kept):
        nxt = kept[i + 1]["id"] if i + 1 < len(kept) else None
        ends = i > 0 and (nxt is None or nxt in chapter_starts)
        score, reason, cues = _sentence_score(str(s.get("text", "")), kw, ends)
        out.append({"id": s["id"], "score": score, "reason": reason, "cues": cues, "source": "rules"})
    return out


def merge_model(rules: list[dict], proposals: list[dict], tier: str) -> tuple[list[dict], list[dict]]:
    """(merged, dropped): a model's ``{id, score, reason}`` picks replace the rules entry for those ids; the other
    sentences keep their rules score capped at ``UNLISTED_CAP``. Unknown ids, scores outside 0-1 and unknown reasons
    are dropped."""
    by_id = {r["id"]: r for r in rules}
    picks: dict[int, dict] = {}
    dropped = []
    for p in proposals or []:
        ok = (
            isinstance(p, dict)
            and p.get("id") in by_id
            and isinstance(p.get("score"), (int, float))
            and 0.0 <= float(p["score"]) <= 1.0
            and p.get("reason") in REASONS
        )
        if not ok:
            dropped.append(p)
            continue
        picks[p["id"]] = p
    if not picks:
        return rules, dropped
    out = []
    for r in rules:
        p = picks.get(r["id"])
        if p:
            sc = round(float(p["score"]), 3)
            reason = p["reason"] if sc >= NONE_BELOW else "none"
            out.append({"id": r["id"], "score": sc, "reason": reason, "cues": ["model pick"], "source": tier})
        else:
            sc = min(r["score"], UNLISTED_CAP)
            out.append({**r, "score": sc, "reason": r["reason"] if sc >= NONE_BELOW else "none"})
    return out, dropped
