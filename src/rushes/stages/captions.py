"""captions: output-time words -> readable caption chunks -> styled ASS (burn-in via libass) + SRT/VTT tracks.

Chunking rules (deterministic): phrases split at punctuation and natural pauses (> 0.28 s); at most max_chars per line;
a chunk never ends on a function word (it moves to the next chunk); tiny or function-word-only chunks join a neighbour.
"""

from __future__ import annotations

import re

import pysubs2

from ..lint import captions as lint_captions
from ..pipeline import Ctx, stage
from ..util import jload, jsave, log

STOP = set(
    "and the of to my i a an in on at for with but or so that this is was it as from by be are like your our their his her".split()
)


def bare(w: str) -> str:
    return re.sub(r"[^\w']", "", w).lower()


def output_words(words: list[dict], pieces: list[dict]) -> list[list]:
    """[[t0, t1, text]] in output time for every word that lies fully inside a kept piece."""
    ow = []
    for w in words:
        for p in pieces:
            if p["src0"] - 0.01 <= w["t0"] and w["t1"] <= p["src1"] + 0.01:
                ow.append(
                    [
                        round(p["out0"] + max(0.0, w["t0"] - p["src0"]), 3),
                        round(p["out0"] + min(w["t1"], p["src1"]) - p["src0"], 3),
                        w["w"],
                    ]
                )
                break
    for i, w in enumerate(ow[:-1]):  # a word before a long break (cut tail) closes the sentence
        if ow[i + 1][0] - w[1] > 1.0 and not re.search(r"[.?!,;:]$", w[2]) and ow[i + 1][2][:1].isupper():
            w[2] += "."
    if ow and not re.search(r"[.?!]$", ow[-1][2]):
        ow[-1][2] += "."
    for i, w in enumerate(ow):  # sentence-initial capital after a cut
        if (i == 0 or re.search(r"[.?!]$", ow[i - 1][2])) and w[2][:1].islower():
            w[2] = w[2][:1].upper() + w[2][1:]
    return ow


def chunk_words(words: list[list], max_chars: int = 32, lines: int = 1) -> list[list[list]]:
    lim = max_chars * lines
    txt = lambda c: " ".join(x[2] for x in c)
    chunks: list[list[list]] = []
    cur: list[list] = []
    for i, w in enumerate(words):
        nxt = words[i + 1] if i + 1 < len(words) else None
        cur.append(w)
        t = txt(cur)
        brk = nxt is None or re.search(r"[.?!;:]$", w[2]) or (nxt[0] - w[1] > 0.28) or (w[2].endswith(",") and len(t) >= 12)
        if not brk and nxt and len(t + " " + nxt[2]) > lim:
            brk = True
        if brk:
            carry = []
            while len(cur) > 1 and bare(cur[-1][2]) in STOP and not re.search(r"[.?!;:]$", cur[-1][2]) and nxt is not None:
                carry.insert(0, cur.pop())
            chunks.append(cur)
            cur = carry
    if cur:
        chunks.append(cur)
    k = 0
    while k < len(chunks):  # weak chunks ("And", "I have") join a neighbour when it still fits
        c = chunks[k]
        t = txt(c)
        weak = all(bare(x[2]) in STOP for x in c) or len(t) < 9
        if (
            weak
            and not re.search(r"[.?!]$", c[-1][2])
            and k + 1 < len(chunks)
            and len(t + " " + txt(chunks[k + 1])) <= lim + 4
            and chunks[k + 1][0][0] - c[-1][1] < 1.2
        ):
            chunks[k + 1] = c + chunks[k + 1]
            chunks.pop(k)
            continue
        if weak and k > 0 and not re.search(r"[.?!]$", chunks[k - 1][-1][2]) and len(txt(chunks[k - 1]) + " " + t) <= lim + 4:
            chunks[k - 1] += c
            chunks.pop(k)
            continue
        k += 1
    for k in range(len(chunks) - 1):  # hard rule: never end on a function word
        while len(chunks[k]) > 1 and bare(chunks[k][-1][2]) in STOP and not re.search(r"[.?!]$", chunks[k][-1][2]):
            chunks[k + 1].insert(0, chunks[k].pop())
    chunks = [c for c in chunks if c]
    out = []
    for c in chunks:  # re-split anything that grew past the limit at the best non-stopword point
        while len(txt(c)) > lim + 4:
            cuts = [j for j in range(1, len(c)) if bare(c[j - 1][2]) not in STOP and len(txt(c[:j])) <= lim]
            if not cuts:
                break
            j = max(cuts, key=lambda j: (bool(re.search(r"[,;:]$", c[j - 1][2])), j))
            out.append(c[:j])
            c = c[j:]
        out.append(c)
    return out


def split_lines(c: list[list], max_chars: int, lines: int) -> list[list[list]]:
    if lines < 2 or len(" ".join(x[2] for x in c)) <= max_chars or len(c) < 2:
        return [c]
    best = None
    for k in range(1, len(c)):
        if bare(c[k - 1][2]) in STOP:
            continue
        sc = max(len(" ".join(x[2] for x in c[:k])), len(" ".join(x[2] for x in c[k:])))
        if best is None or sc < best[0]:
            best = (sc, k)
    k = best[1] if best else len(c) // 2
    return [c[:k], c[k:]]


def cue_end(chunks: list[list[list]], i: int, hold: float = 0.18) -> float:
    """A cue holds a beat after its last word but never overlaps the next cue."""
    end = chunks[i][-1][1] + hold
    if i + 1 < len(chunks):
        end = min(end, chunks[i + 1][0][0] - 0.02)
    return max(end, chunks[i][0][0] + 0.05)


def _color(hexs: str, alpha: int = 0) -> pysubs2.Color:
    h = hexs.lstrip("#")
    return pysubs2.Color(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha)


def build_subs(chunks: list[list[list]], ctx_cfg: dict, W: int, H: int) -> pysubs2.SSAFile:
    C, B = ctx_cfg["captions"], ctx_cfg["brand"]
    subs = pysubs2.SSAFile()
    subs.info.update({"PlayResX": str(W), "PlayResY": str(H), "WrapStyle": "2", "ScaledBorderAndShadow": "yes"})
    fs = int(round(H * C["size"]))
    st = pysubs2.SSAStyle(
        fontname=B.get("font") or "DejaVu Sans",
        fontsize=fs,
        primarycolor=_color(B.get("text_color") or "#FFFFFF"),
        outlinecolor=_color(B.get("outline_color") or "#101010", 0x40),
        backcolor=_color("#000000", 0x90),
        bold=False,
        outline=round(fs * C["outline"], 1),
        shadow=round(fs * 0.025, 1),
        alignment=pysubs2.Alignment.BOTTOM_CENTER,
        marginl=0,
        marginr=0,
        marginv=0,
    )
    subs.styles["Cap"] = st
    y = int(H * C["position"])
    pos = f"{{\\an2\\pos({W // 2},{y})}}"
    accent = (B.get("accent_color") or "#FFFFFF").lstrip("#")
    acc_ass = f"&H00{accent[4:6]}{accent[2:4]}{accent[0:2]}&"
    esc = lambda s: s.replace("{", "(").replace("}", ")").replace("\\", "/")
    for ci, c in enumerate(chunks):
        lines = split_lines(c, C["max_chars"], C["lines"])
        t0, t1 = c[0][0], cue_end(chunks, ci)
        if C["style"] == "clean":
            text = "\\N".join(esc(" ".join(x[2] for x in ln)) for ln in lines)
            subs.append(
                pysubs2.SSAEvent(start=int(t0 * 1000), end=int(t1 * 1000), style="Cap", text=pos + "{\\fad(80,80)}" + text)
            )
            continue
        flat = [w for ln in lines for w in ln]
        for i, w in enumerate(flat):
            s0 = t0 if i == 0 else w[0]
            s1 = flat[i + 1][0] if i + 1 < len(flat) else t1
            if s1 <= s0:
                continue
            parts, k = [], 0
            for ln in lines:
                seg = []
                for x in ln:
                    seg.append(f"{{\\1c{acc_ass}\\b1}}{esc(x[2])}{{\\1c&H00FFFFFF&\\b0}}" if k == i else esc(x[2]))
                    k += 1
                parts.append(" ".join(seg))
            subs.append(pysubs2.SSAEvent(start=int(s0 * 1000), end=int(s1 * 1000), style="Cap", text=pos + "\\N".join(parts)))
    return subs


def caption_cfg(ctx: Ctx, W: int, H: int, overrides: dict | None = None) -> dict:
    C = ctx.profile.section("captions") | (overrides or {})
    for plat in ctx.profile.platforms.values():  # vertical platforms: keep captions above the UI safe zone
        sb = plat.get("safe_bottom_px")
        if sb and H > W:
            C["position"] = min(C["position"], 1 - sb / 1920)
    return {"captions": C, "brand": ctx.profile.section("brand_values")}


@stage(
    "captions",
    reads=["captions", "brand_values", "render.width", "render.height", "platforms"],
    inputs=["work/edl.json", "work/words.json"],
    outputs=["work/words_out.json", "work/captions.ass"],
)
def captions(ctx: Ctx) -> None:
    """Output-time words, readable chunks, styled ASS for burn-in, SRT/VTT tracks and a caption lint report."""
    edl = jload(ctx.w("edl.json"))
    words = jload(ctx.w("words.json")) if ctx.w("words.json").exists() else []
    ow = output_words(words, edl["pieces"])
    jsave(ctx.w("words_out.json"), ow)
    W, H = int(ctx.p("render.width")), int(ctx.p("render.height"))
    cfg = caption_cfg(ctx, W, H)
    C = cfg["captions"]
    chunks = chunk_words(ow, int(C["max_chars"]), int(C["lines"]))
    subs = build_subs(chunks, cfg, W, H)
    subs.save(str(ctx.w("captions.ass")))
    plain = pysubs2.SSAFile()
    for ci, c in enumerate(chunks):
        plain.append(
            pysubs2.SSAEvent(
                start=int(c[0][0] * 1000),
                end=int(cue_end(chunks, ci) * 1000),
                text="\\N".join(" ".join(x[2] for x in ln) for ln in split_lines(c, C["max_chars"], C["lines"])),
            )
        )
    if C["srt"]:
        plain.save(str(ctx.o("captions.srt")))
    if C["vtt"]:
        plain.save(str(ctx.o("captions.vtt")), format_="vtt")
    cues = [
        (c[0][0], cue_end(chunks, ci), "\n".join(" ".join(x[2] for x in ln) for ln in split_lines(c, C["max_chars"], C["lines"])))
        for ci, c in enumerate(chunks)
    ]
    probs = lint_captions(cues, int(C["max_chars"]), float(C["max_cps"]), int(C["lines"]))
    ends = sum(bare(c[-1][2]) in STOP for c in chunks[:-1])
    jsave(
        ctx.w("captions.json"),
        {
            "chunks": len(chunks),
            "lint": probs,
            "ends_on_function_word": ends,
            "max_line": max((len(ln) for _, _, t in cues for ln in t.split("\n")), default=0),
        },
    )
    log(f"captions: {len(ow)} words, {len(chunks)} cues, {len(probs)} lint notes")
