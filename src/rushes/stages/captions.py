"""captions: output-time words -> readable caption chunks -> styled ASS (burn-in via libass) + SRT/VTT tracks.

Chunking rules (deterministic): phrases split at punctuation and natural pauses (> 0.28 s); at most max_chars per line;
a chunk never ends on a function word (it moves to the next chunk); tiny or function-word-only chunks join a neighbour.
The take's edits.json ``captions`` overrides (``{t, text?, hide?}``, `apply_overrides`) then change or hide single cues.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pysubs2

from .. import overlays as overlays_mod
from ..artifacts import read_artifact, schema_id, write_artifact
from ..captions_place import frame_activity, place_cues
from ..contract import RushesError
from ..lint import captions as lint_captions
from ..pipeline import Ctx, stage
from ..render.camera import moved_box
from ..render.moves_io import load_segments, moves_input
from ..timeline import from_dicts, output_fps, to_take, words_in_pieces
from ..util import log

STOP = set(
    "and the of to my i a an in on at for with but or so that this is was it as from by be are like your our their his her".split()
)


def bare(w: str) -> str:
    return re.sub(r"[^\w']", "", w).lower()


def output_words(words: list[dict], pieces: list[dict], trimmed: set[int] | frozenset[int] = frozenset()) -> list[list]:
    """[[t0, t1, text]] in output time for every word at least half inside kept pieces (timeline.words_in_pieces),
    except the words a word-level trim removed (the EDL's ``trimmed_words``)."""
    words = [w for k, w in enumerate(words) if int(w.get("i", k)) not in trimmed] if trimmed else words
    ow = [[round(t0, 3), round(t1, 3), w] for t0, t1, w in words_in_pieces(words, from_dicts(pieces))]
    for i, w in enumerate(ow[:-1]):  # a word before a long break (cut tail) closes the sentence
        if ow[i + 1][0] - w[1] > 1.0 and not re.search(r"[.?!,;:]$", w[2]) and ow[i + 1][2][:1].isupper():
            w[2] += "."
    if ow and not re.search(r"[.?!]$", ow[-1][2]):
        ow[-1][2] += "."
    for i, w in enumerate(ow):  # sentence-initial capital after a cut
        if (i == 0 or re.search(r"[.?!]$", ow[i - 1][2])) and w[2][:1].islower():
            w[2] = w[2][:1].upper() + w[2][1:]
    return ow


def source_indices(words: list[dict], pieces: list[dict]) -> list[int]:
    """The source word index (``i``) behind each entry of ``output_words``: a word's fate does not depend on its
    neighbours, so the kept words in take order line up one to one with the output words."""
    ps = from_dicts(pieces)
    return [int(w.get("i", k)) for k, w in enumerate(words) if words_in_pieces([w], ps)]


def chunk_spans(chunks: list[list[list]], src_idx: list[int]) -> list[tuple[int | None, int | None]]:
    """``(w0, w1)`` per chunk: the first and last source word (``words.json`` ``i``) behind it."""
    out, k = [], 0
    for c in chunks:
        out.append((src_idx[k] if k < len(src_idx) else None, src_idx[k + len(c) - 1] if k + len(c) - 1 < len(src_idx) else None))
        k += len(c)
    return out


def cue_records(
    chunks: list[list[list]], src_idx: list[int], max_chars: int, lines: int, spans: list[tuple] | None = None
) -> list[dict]:
    """One record per cue for ``captions.json``: output ``t0``/``t1``, the shown ``text`` (rows joined by a newline)
    and ``w0``/``w1``, the first and last source word (``words.json`` ``i``), which the review pack anchors on.
    ``spans`` (from ``apply_overrides``) gives each chunk its source words when overrides changed the chunks."""
    spans = spans if spans is not None else chunk_spans(chunks, src_idx)
    out = []
    for ci, c in enumerate(chunks):
        rows = split_lines(c, int(max_chars), int(lines))
        w0, w1 = spans[ci]
        out.append(
            {
                "t0": c[0][0],
                "t1": cue_end(chunks, ci),
                "text": "\n".join(" ".join(x[2] for x in ln) for ln in rows),
                "w0": w0,
                "w1": w1,
            }
        )
    return out


def apply_overrides(
    chunks: list[list[list]], src_idx: list[int], words: list[dict], overrides: list[dict]
) -> tuple[list[list[list]], list[tuple]]:
    """edits.json ``captions`` (``{t, text?, hide?}``) applied to the chunks. An override matches the cue whose first
    source word starts at take time ``t`` (to the millisecond, as the review pack's caption ``src``). ``hide`` drops
    the cue; ``text`` replaces its words, spread evenly over the cue's span when the word count differs, so the ASS,
    SRT/VTT, the lint and the cue list agree. The cue keeps its source span (``w0``/``w1``): its review-pack id
    stays, its rev changes. Returns the chunks and their spans (for ``cue_records``)."""
    spans = chunk_spans(chunks, src_idx)
    if not overrides:
        return chunks, spans
    from ..review_pack import ms  # noqa: PLC0415

    start = {int(w.get("i", k)): ms(float(w["t0"])) for k, w in enumerate(words)}
    by_t = {ms(float(o["t"])): o for o in overrides}
    out_c, out_s = [], []
    for c, sp in zip(chunks, spans):
        o = by_t.get(start.get(sp[0])) if sp[0] is not None else None
        if o is not None and o.get("hide"):
            continue
        if o is not None and o.get("text"):
            toks = str(o["text"]).split()
            if len(toks) == len(c):
                c = [[w[0], w[1], tok] for w, tok in zip(c, toks)]
            else:
                a, b = float(c[0][0]), float(c[-1][1])
                d = (b - a) / len(toks)
                c = [
                    [round(a + i * d, 3), round(a + (i + 1) * d, 3) if i + 1 < len(toks) else b, tok]
                    for i, tok in enumerate(toks)
                ]
        out_c.append(c)
        out_s.append(sp)
    return out_c, out_s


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


def build_subs(
    chunks: list[list[list]], ctx_cfg: dict, W: int, H: int, placed: list[dict] | None = None, cx: int | None = None
) -> pysubs2.SSAFile:
    """ASS for the chunks. ``placed`` (one dict per chunk from ``captions_place.place_cues``) gives each cue its own
    baseline and style (``halo`` = wide soft dark glow); without it every cue sits at ``captions.position``. ``cx``
    centres the block elsewhere than the middle (a Short keeps it clear of the right-hand platform buttons)."""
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
    halo = st.copy()
    halo.outline = round(fs * 0.2, 1)
    halo.shadow = 0
    halo.outlinecolor = _color(B.get("outline_color") or "#101010", 0x50)
    subs.styles["CapHalo"] = halo
    blur = f"\\blur{round(fs * 0.15, 1)}"

    def at(ci: int) -> tuple[str, str]:
        p = placed[ci] if placed else None
        y = int(H * (p["baseline"] if p else C["position"]))
        glow = bool(p) and p.get("style") == "halo"
        return f"{{\\an2\\pos({W // 2 if cx is None else cx},{y}){blur if glow else ''}}}", "CapHalo" if glow else "Cap"

    accent = (B.get("accent_color") or "#FFFFFF").lstrip("#")
    acc_ass = f"&H00{accent[4:6]}{accent[2:4]}{accent[0:2]}&"
    esc = lambda s: s.replace("{", "(").replace("}", ")").replace("\\", "/")
    for ci, c in enumerate(chunks):
        lines = split_lines(c, C["max_chars"], C["lines"])
        t0, t1 = c[0][0], cue_end(chunks, ci)
        pos, sty = at(ci)
        if C["style"] == "clean":
            text = "\\N".join(esc(" ".join(x[2] for x in ln)) for ln in lines)
            subs.append(pysubs2.SSAEvent(start=int(t0 * 1000), end=int(t1 * 1000), style=sty, text=pos + "{\\fad(80,80)}" + text))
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
            subs.append(pysubs2.SSAEvent(start=int(s0 * 1000), end=int(s1 * 1000), style=sty, text=pos + "\\N".join(parts)))
    return subs


def caption_cfg(ctx: Ctx, W: int, H: int, overrides: dict | None = None) -> dict:
    C = ctx.profile.section("captions") | (overrides or {})
    for plat in ctx.profile.platforms.values():  # vertical platforms: keep captions above the UI safe zone
        sb = plat.get("safe_bottom_px")
        if sb and H > W:
            limit = 1 - sb / 1920
            C["position"] = min(C["position"], limit)
            C["candidates"] = [min(c, limit) for c in C.get("candidates") or []]  # alternatives stay in the safe zone too
    return {"captions": C, "brand": ctx.profile.section("brand_values")}


PROBE_FPS = 2.0  # the busy-UI / brightness probe samples the base picture at this rate
PROBE_WIDTH = 320


def _inputs(ctx: Ctx) -> list[Path]:
    paths = [ctx.w("edl.json"), ctx.w("words.json"), ctx.w("ingest.json"), ctx.w("analysis.json"), *overlays_mod.files(ctx)]
    paths += moves_input(ctx)  # faces move with the camera moves (only when one is placed)
    paths.append(_caption_edits(ctx))  # caption overrides only: other edits reach captions through the EDL
    try:
        main = json.loads(ctx.w("ingest.json").read_text()).get("main")
    except (OSError, ValueError):
        main = None
    return paths + ([Path(main)] if main and Path(main).is_file() else [])


def _caption_edits(ctx: Ctx) -> Path:
    """``work/edits_captions.json``: the caption overrides of the take's edits.json (``captions``) alone, rewritten
    only when they change, so the captions key follows them and not every other edit (a cut reaches captions through
    the EDL already)."""
    p = ctx.w("edits_captions.json")
    want = {"schema": schema_id("edits_captions"), "captions": ctx.edits().get("captions") or []}
    try:
        same = json.loads(p.read_text()) == want
    except (OSError, ValueError):
        same = False
    if not same:
        write_artifact(p, "edits_captions", want)
    return p


def faces_in_output(analysis: dict | None, pieces: list, role: str = "main", segs: list | None = None) -> dict:
    """The face track of one rush in output time: ``{"samples": [{"t", "box"}]}`` for the kept pieces (boxes normalised).
    ``segs``: the camera moves of the main picture; each box is where the moved frame shows it (``moved_box``)."""
    track = (((analysis or {}).get("rushes") or {}).get(role) or {}).get("faces") or []
    out = []
    for p in pieces:
        rate = p.frames / max(1e-9, p.out1 - p.out0)
        for s in track:
            if s.get("box") and p.src0 <= s["t"] < p.src1:
                box = s["box"][:4]
                if segs:
                    box = moved_box(box, segs, p.f0 + int(round((s["t"] - p.src0) * rate)))
                    if box is None:
                        continue
                out.append({"t": round(p.out0 + s["t"] - p.src0, 4), "box": box})
    return {"samples": sorted(out, key=lambda x: x["t"])}


def _probe(ctx: Ctx, cues: list[dict], pieces: list):  # noqa: ANN202
    """``activity`` over the base picture (busy UI and brightness behind each cue) or None without a picture."""
    from ..engines.face import decode  # noqa: PLC0415
    from ..media import probe, video_stream  # noqa: PLC0415

    try:
        ing = read_artifact(ctx.w("ingest.json"), "ingest")
        rush = Path(ing["main"])
        offset = float((ing.get("offsets") or {}).get("main", 0.0) or 0.0)
        if video_stream(probe(rush)) is None:
            return None
        to_rush = lambda t: None if (tk := to_take(pieces, t)) is None else tk + offset  # noqa: E731
        want = {int(round(r * PROBE_FPS)) for c in cues if (r := to_rush((c["t0"] + c["t1"]) / 2)) is not None}
        frames = {}
        for i, g in enumerate(decode(rush, PROBE_FPS, PROBE_WIDTH, "gray")):
            if i in want:
                frames[i] = g
            if i >= max(want, default=-1):
                break
        return frame_activity(frames, PROBE_FPS, to_rush) if frames else None
    except (RushesError, OSError, ValueError, KeyError) as e:
        log(f"captions: no picture probe ({e}); placement uses faces and overlays only")
        return None


@stage(
    "captions",
    reads=["captions", "brand_values", "render.width", "render.height", "platforms"],
    inputs=_inputs,
    outputs=["work/words_out.json", "work/captions.ass"],
)
def captions(ctx: Ctx) -> None:
    """Output-time words, readable chunks, styled ASS for burn-in (placed clear of faces and overlays), SRT/VTT tracks and a lint report."""
    edl = read_artifact(ctx.w("edl.json"), "edl")
    words = read_artifact(ctx.w("words.json"), "words") if ctx.w("words.json").exists() else []
    ow = output_words(words, edl["pieces"], set(edl.get("trimmed_words") or []))
    write_artifact(ctx.w("words_out.json"), "words_out", ow)
    W, H = int(ctx.p("render.width")), int(ctx.p("render.height"))
    cfg = caption_cfg(ctx, W, H)
    C = cfg["captions"]
    chunks = chunk_words(ow, int(C["max_chars"]), int(C["lines"]))
    ov = ctx.edits().get("captions") or []  # edits.json caption overrides (rushes feedback apply writes them)
    chunks, spans = apply_overrides(chunks, source_indices(words, edl["pieces"]), words, ov)
    cue_list = [
        {
            "t0": c[0][0],
            "t1": cue_end(chunks, ci),
            "lines": [" ".join(x[2] for x in ln) for ln in split_lines(c, C["max_chars"], C["lines"])],
        }
        for ci, c in enumerate(chunks)
    ]
    ing_ok = ctx.w("ingest.json").exists()
    ing = read_artifact(ctx.w("ingest.json"), "ingest") if ing_ok else None
    pieces = from_dicts(edl["pieces"], output_fps(edl, ing))
    analysis = read_artifact(ctx.w("analysis.json"), "analysis") if ctx.w("analysis.json").exists() else None
    ovs = overlays_mod.load(ctx)
    auto = C.get("place", "auto") == "auto"
    activity = _probe(ctx, cue_list, pieces) if auto and ing_ok and cue_list else None
    segs = load_segments(ctx)  # the base picture's camera moves: faces sit where the moved frame shows them
    placed = place_cues(cue_list, faces_in_output(analysis, pieces, segs=segs), ovs, activity, C, W, H) if auto else None
    subs = build_subs(chunks, cfg, W, H, placed)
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
    write_artifact(
        ctx.w("captions.json"),
        "captions",
        {
            "chunks": len(chunks),
            "lint": probs,
            "ends_on_function_word": ends,
            "max_line": max((len(ln) for _, _, t in cues for ln in t.split("\n")), default=0),
            "cues": cue_records(chunks, [], int(C["max_chars"]), int(C["lines"]), spans=spans),
            "placement": {
                "mode": "auto" if auto else "off",
                "lifted": sum(1 for p in placed or [] if p["baseline"] != float(C["position"])),
                "halo": sum(1 for p in placed or [] if p["style"] == "halo"),
                "no_luma_probe": sum(1 for p in placed or [] if p.get("luma") is None),  # halo could not be decided
                "warnings": [p["warning"] for p in placed or [] if p.get("warning")],
                "cues": [
                    {"t0": p["t0"], "t1": p["t1"], "baseline": p["baseline"], "style": p["style"], "box": list(p["box"])}
                    for p in placed or []
                ],
            },
        },
    )
    log(f"captions: {len(ow)} words, {len(chunks)} cues, {len(probs)} lint notes")
