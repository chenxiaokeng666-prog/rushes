"""plan: structure of the edit: chapters (rule-based, or LLM titles validated by code) and a topic line."""

from __future__ import annotations

import re

from ..artifacts import read_artifact, write_artifact
from ..llm import LLMError, Provider, ask_json
from ..pipeline import TAKE_EDITS, Ctx, stage
from ..util import log, norm_words

STOP = set("a an the and or but so of to in on at for with my your our this that it is was i we you they he she".split())


def title_from(text: str, n: int = 4) -> str:
    """A plain chapter title from a sentence: the first content words, sentence case."""
    ws = [w for w in re.findall(r"[A-Za-z0-9'][A-Za-z0-9'\-]*", text)]
    content = [w for w in ws if w.lower() not in STOP] or ws
    t = " ".join(content[:n])
    return (t[:1].upper() + t[1:]) if t else "Part"


def rule_chapters(sents: list[dict], cut: set[int], every: float) -> list[dict]:
    """Chapter starts every ~`every` seconds of kept speech, snapped to sentence starts."""
    kept = [s for s in sents if s["id"] not in cut]
    if not kept:
        return []
    chs = [{"id": kept[0]["id"], "title": "Intro"}]
    acc, last = 0.0, kept[0]["t0"]
    for a, b in zip(kept, kept[1:]):
        acc += a["t1"] - a["t0"]
        if acc >= every:
            chs.append({"id": b["id"], "title": title_from(b["text"])})
            acc = 0.0
        last = b["t1"]
    return chs if len(chs) > 1 else chs[:1] + ([] if last - kept[0]["t0"] < every else [])


@stage(
    "plan",
    reads=["plan", "llm", "retakes.enabled"],
    inputs=["work/sentences.json", "work/flags.json", TAKE_EDITS],
    outputs=["work/plan.json"],
    writes=["work/plan_llm.json"],
)
def plan(ctx: Ctx) -> None:
    """Chapters and topic. The LLM (optional) picks sentence ids and titles; code supplies timestamps and enforces the rules."""
    sents = read_artifact(ctx.w("sentences.json"), "sentences")
    flags = {int(k): v for k, v in read_artifact(ctx.w("flags.json"), "flags").items()} if ctx.w("flags.json").exists() else {}
    cut = {k for k, v in flags.items() if v}
    ed = ctx.edits()
    if ed.get("chapters"):
        chs = [{"id": int(c["id"]), "title": str(c["title"])} for c in ed["chapters"]]
        src = "edits.json"
    elif not ctx.p("plan.chapters", True):
        chs, src = [], "disabled"
    else:
        chs, src = rule_chapters(sents, cut, float(ctx.p("plan.chapter_every", 120))), "rules"
        prov = Provider(ctx.profile.section("llm"))
        if ctx.p("plan.llm") and prov.enabled and sents:
            ids = {s["id"] for s in sents if s["id"] not in cut}
            system = (
                "You structure a video from its transcript. Choose 3-8 chapters: the sentence id where each starts and a "
                "short plain title (2-5 words, sentence case). The first chapter starts at the first kept sentence. "
                'Also give a 4-8 word topic. Reply with JSON only: {"topic": "...", "chapters": [{"id": n, "title": "..."}]}'
            )
            schema = {
                "type": "object",
                "required": ["chapters"],
                "properties": {
                    "topic": {"type": "string", "maxLength": 80},
                    "chapters": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 12,
                        "items": {
                            "type": "object",
                            "required": ["id", "title"],
                            "properties": {
                                "id": {"type": "integer"},
                                "title": {"type": "string", "minLength": 1, "maxLength": 60},
                            },
                        },
                    },
                },
            }

            def check(d: dict) -> list[str]:
                errs = [f"chapter id {c['id']} is not a kept sentence" for c in d["chapters"] if c["id"] not in ids]
                ordered = [c["id"] for c in d["chapters"]]
                if ordered != sorted(ordered):
                    errs.append("chapters must be in order")
                return errs

            try:
                r = ask_json(
                    prov, system, "\n".join(f"[{s['id']}] {s['text']}" for s in sents if s["id"] not in cut), schema, check
                )
                chs, src = r["chapters"], "llm"
                write_artifact(ctx.w("plan_llm.json"), "plan_llm", r)
            except LLMError as e:
                log(f"plan: LLM chapters skipped ({e}); using rule-based chapters")
    words = [w for s in sents for w in norm_words(s["text"]) if w not in STOP]
    freq: dict[str, int] = {}
    for w in words:
        if len(w) > 3:
            freq[w] = freq.get(w, 0) + 1
    topic = " ".join(sorted(freq, key=lambda k: -freq[k])[:3])
    write_artifact(
        ctx.w("plan.json"),
        "plan",
        {"chapters": chs, "source": src, "topic": topic, "keywords": sorted(freq, key=lambda k: -freq[k])[:10]},
    )
    log(f"plan: {len(chs)} chapters ({src}): {[c['title'] for c in chs]}")
