"""package: title, description, tags, chapters and upload metadata, from the transcript, the plan and the EDL.

It needs neither the master nor its gate, so it runs while the picture is made (ADR 0017); `rushes publish` still
refuses a master that failed qa.

An LLM (optional) proposes title variants, a description lead, tags and thumbnail text; code scores the titles, writes
the chapters (the model never supplies timestamps), enforces platform field rules and lints every string.
"""

from __future__ import annotations

import re

from ..artifacts import read_artifact, write_artifact
from ..lint import lint_text, youtube_metadata
from ..llm import LLMError, Provider, ask_json
from ..pipeline import Ctx, StageFailed, stage
from ..util import log, mmss, norm_words
from .captions import output_words

DOCTRINE = (
    "Write packaging for a video from its transcript. Titles: 5 variants (curiosity, result, search with the keyword "
    "early, contrarian, plain), 40-70 characters, true to the content, no clickbait words, no dates, no question-mark "
    "ending. Thumbnail text: 4 options of 1-4 words that complement (never repeat) a title. Description lead: 2 short "
    "plain sentences. Tags: up to 8. Never claim anything the transcript does not say."
)


def score_title(t: str, keywords: list[str], max_len: int) -> tuple[float, list[str]]:
    s, why = 1.0, []
    n = len(t)
    if n > max_len:
        return 0.0, [f"too long ({n})"]
    if not 40 <= n <= 70:
        s *= 0.85 if 25 <= n <= 85 else 0.7
        why.append(f"length {n}")
    kw = set(keywords[:3])
    if kw and kw & set(norm_words(t[:40])):
        s *= 1.1
        why.append("keyword in first 40 chars")
    if t.strip().endswith("?"):
        s *= 0.85
        why.append("question ending")
    if sum(1 for w in t.split() if len(w) > 3 and w.isupper()) >= 2:
        s *= 0.7
        why.append("shouting caps")
    if re.search(r"\b(part \d+|tutorial|update|20\d\d)\b", t, re.I):
        s *= 0.8
        why.append("weak pattern")
    return round(s, 3), why


def fallback_title(ctx: Ctx, topic: str) -> str:
    fixed = ctx.p("package.title") or ""
    if fixed:
        return fixed.replace("{topic}", topic).replace("{take}", ctx.take.name).strip()
    name = re.sub(r"[_\-]+", " ", ctx.take.name).strip()
    return (name[:1].upper() + name[1:]) if name else "Untitled"


def describe(template: str, lead: str, chapters: list[dict], links: dict, credits: str, hashtags: list[str]) -> str:
    ch = ("Chapters\n" + "\n".join(f"{mmss(c['t'])} {c['title']}" for c in chapters)) if chapters else ""
    ln = ("Links\n" + "\n".join(f"{k}: {v}" for k, v in links.items())) if links else ""
    d = template.format(lead=lead.strip(), chapters=ch, links=ln, credits=credits or "", hashtags=" ".join(hashtags[:3]))
    d = re.sub(r"\n{3,}", "\n\n", d).strip()
    return d


@stage(
    "package",
    reads=["package", "llm", "brand_values", "publish", "lint", "platforms", "thumbnails.max_words"],
    inputs=["work/edl.json", "work/words.json", "work/plan.json"],
    outputs=["out/meta.json"],
    writes=["work/copy.json", "work/titles.json", "work/thumb_text.json", "out/description.txt"],
    mem_gb=0.5,
)
def package(ctx: Ctx) -> None:
    """Title variants (scored), description with chapters and links, tags, upload metadata with explicit privacy."""
    edl = read_artifact(ctx.w("edl.json"), "edl")
    words = read_artifact(ctx.w("words.json"), "words") if ctx.w("words.json").exists() else []
    ow = output_words(words, edl["pieces"], set(edl.get("trimmed_words") or []))  # captions' words_out, made here
    plan = read_artifact(ctx.w("plan.json"), "plan") if ctx.w("plan.json").exists() else {}
    P = ctx.profile.section("package")
    keywords = plan.get("keywords", [])
    transcript = " ".join(w[2] for w in ow)
    copy: dict = {}
    prov = Provider(ctx.profile.section("llm"))
    if P["llm"] and prov.enabled and transcript:
        schema = {
            "type": "object",
            "required": ["titles", "lead", "tags"],
            "properties": {
                "titles": {"type": "array", "minItems": 1, "maxItems": 8, "items": {"type": "string", "minLength": 5}},
                "lead": {"type": "string", "minLength": 10, "maxLength": 600},
                "tags": {"type": "array", "maxItems": 15, "items": {"type": "string", "maxLength": 60}},
                "thumb_text": {"type": "array", "maxItems": 8, "items": {"type": "string", "maxLength": 40}},
            },
        }

        def check(d: dict) -> list[str]:
            errs = [f"title too long: {t}" for t in d["titles"] if len(t) > P["title_max"]]
            errs += [f"banned text: {h}" for s in d["titles"] + [d["lead"]] for h in lint_text(s, ctx.p("lint.banned") or [])[0]]
            errs += [f"'<' or '>' in: {s}" for s in d["titles"] + [d["lead"]] if "<" in s or ">" in s]
            return errs

        try:
            copy = ask_json(
                prov,
                DOCTRINE,
                f"Chapters: {[c['title'] for c in edl.get('chapters', [])]}\nTranscript:\n{transcript[:24000]}\n\n"
                'Reply with JSON only: {"titles": [...], "lead": "...", "tags": [...], "thumb_text": [...]}',
                schema,
                check,
            )
            write_artifact(ctx.w("copy.json"), "copy", copy)
        except LLMError as e:
            log(f"package: LLM copy skipped ({e}); using deterministic copy")
    cands = copy.get("titles", []) + [fallback_title(ctx, plan.get("topic", ""))]
    if P["title"]:
        cands = [fallback_title(ctx, plan.get("topic", ""))]
    scored = sorted(
        ({"title": t, **dict(zip(("score", "why"), score_title(t, keywords, int(P["title_max"]))))} for t in cands),
        key=lambda x: -x["score"],
    )
    write_artifact(ctx.w("titles.json"), "titles", scored)
    title = scored[0]["title"]
    sents = re.split(r"(?<=[.!?])\s+", transcript)
    lead = copy.get("lead") or " ".join(sents[:2])[:300]
    B = ctx.profile.section("brand_values")
    desc = describe(
        P["description"], lead, edl.get("chapters", []), B.get("links") or {}, B.get("credits", ""), P.get("hashtags") or []
    )
    proper = ctx.p("lint.proper") or {}
    for k, v in proper.items():
        title = re.sub(rf"\b{re.escape(k)}\b", v, title, flags=re.I)
        desc = re.sub(rf"(?<![/.\w]){re.escape(k)}\b", v, desc, flags=re.I)
    tags = list(dict.fromkeys((P.get("tags") or []) + copy.get("tags", []) + keywords[:5]))[:15]
    while tags and sum(len(t) + 1 for t in tags) > 480:
        tags.pop()
    errs = youtube_metadata(title, desc, tags)
    hard = []
    for s in (title, desc, " ".join(tags)):
        hard += lint_text(s, ctx.p("lint.banned") or [])[0]
    thumb = [
        t
        for t in copy.get("thumb_text", [])
        if len(t.split()) <= int(ctx.p("thumbnails.max_words", 4))
        and not set(norm_words(t)) & (set(norm_words(title)) - {"a", "the", "i", "my", "to", "of"})
    ]
    write_artifact(ctx.w("thumb_text.json"), "thumb_text", thumb)
    privacy = ctx.p("publish.privacy", "private")
    status = {
        "privacyStatus": privacy,
        "selfDeclaredMadeForKids": bool(ctx.p("publish.made_for_kids")),
        "containsSyntheticMedia": bool(ctx.p("publish.synthetic_media")),
        "embeddable": True,
        "license": "youtube",
    }
    if ctx.p("publish.publish_at"):
        status["publishAt"] = ctx.p("publish.publish_at")
    meta = {
        "video": str(ctx.o("master.mp4")),
        "thumbnail": str(ctx.o("thumbnail_1.jpg")),
        "captions": str(ctx.o("captions.srt")),
        "snippet": {
            "title": title,
            "description": desc,
            "tags": tags,
            "categoryId": str(P["category"]),
            "defaultLanguage": P["language"],
            "defaultAudioLanguage": P["language"],
        },
        "status": status,
        "paidProductPlacementDetails": {"hasPaidProductPlacement": bool(ctx.p("publish.paid_placement"))},
        "playlist": ctx.p("publish.playlist") or None,
        "chapters": edl.get("chapters", []),
        "runtime": edl["runtime"],
    }
    write_artifact(ctx.o("meta.json"), "meta", meta)
    ctx.o("description.txt").write_text(title + "\n\n" + desc + "\n")
    log(f"package: '{title}' ({len(desc)} chars, {len(tags)} tags, privacy {privacy})")
    if errs or hard:
        raise StageFailed(f"metadata fails platform rules or lint: {errs + [h[1] for h in hard]}")
