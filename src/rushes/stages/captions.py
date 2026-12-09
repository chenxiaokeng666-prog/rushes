"""captions: output-time words -> readable caption chunks -> styled ASS (burn-in via libass) + SRT/VTT tracks.

Chunking rules (deterministic): phrases split at punctuation and natural pauses (> ``pause_split``, 0.5 s); at most
max_chars per line; a chunk never ends on a function word (it moves to the next chunk); tiny or function-word-only chunks
join a neighbour.

Reading rules (``Reading``, after chunking): a cue lasts at least ``min_duration`` (0.83 s) and at most
``max_duration`` (7 s); consecutive cues are at least ``min_gap_frames`` (2) frames apart, and smaller gaps (under
``Reading.chain_s``) close to exactly that (chained cues, no fade between them); reading speed is at most ``max_cps``
(17). A chunk too long is split; a chunk whose window cannot hold its minimum or its characters at the limit merges with
a neighbour when the result still fits; the rest extends into the gap. A cue that still reads faster than the limit is
the speech itself outrunning it: it keeps its words and is flagged ``fast`` (``late`` when a neighbour's minimum pushed
its start), never hidden.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import pysubs2

from .. import overlays as overlays_mod
from ..artifacts import read_artifact, write_artifact
from ..captions_place import frame_activity, place_cues
from ..contract import RushesError
from ..lint import captions as lint_captions
from ..pipeline import Ctx, stage
from ..timeline import from_dicts, output_fps, to_take, words_in_pieces
from ..util import log

STOP = set(
    "and the of to my i a an in on at for with but or so that this is was it as from by be are like your our their his her".split()
)


def bare(w: str) -> str:
    return re.sub(r"[^\w']", "", w).lower()


def output_words(words: list[dict], pieces: list[dict]) -> list[list]:
    """[[t0, t1, text]] in output time for every word at least half inside kept pieces (timeline.words_in_pieces)."""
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


@dataclass(frozen=True)
class Reading:
    """Caption reading rules (Netflix / BBC subtitle practice). Times in seconds; gaps in frames of ``fps``."""

    min_s: float = 0.83  # shortest cue (5/6 s)
    max_s: float = 7.0  # longest cue
    max_cps: float = 17.0  # reading speed, characters per second (spaces count)
    gap_frames: int = 2  # smallest gap between consecutive cues
    fps: float = 30.0  # output frame rate: cue times snap to its frames
    pause_s: float = 0.5  # a pause longer than this ends a phrase
    hold_s: float = 0.18  # a cue holds this long after its last word when there is room
    chain_s: float = 0.5  # a gap shorter than this closes to gap_frames (back-to-back cues)


MERGE_GAP = 1.2  # never merge two cues across a pause longer than this (s)


def reading_rules(C: dict, fps: float | None = None) -> Reading:
    """The reading rules from a ``[captions]`` profile section (missing keys keep the defaults) at ``fps``."""
    d = Reading()
    return Reading(
        min_s=float(C.get("min_duration", d.min_s)),
        max_s=float(C.get("max_duration", d.max_s)),
        max_cps=float(C.get("max_cps", d.max_cps)),
        gap_frames=int(C.get("min_gap_frames", d.gap_frames)),
        fps=float(fps or d.fps),
        pause_s=float(C.get("pause_split", d.pause_s)),
    )


def _txt(c: list[list]) -> str:
    return " ".join(x[2] for x in c)


def _need_f(chars: int, r: Reading) -> int:
    """Frames a cue of ``chars`` characters needs: its minimum duration, or its characters at the reading limit."""
    return max(math.ceil(r.min_s * r.fps - 1e-6), math.ceil(chars / r.max_cps * r.fps - 1e-6))


def _too_long(c: list[list], r: Reading) -> bool:
    return len(c) > 1 and (c[-1][1] + r.hold_s - c[0][0] > r.max_s or len(_txt(c)) / r.max_cps > r.max_s)


def _split_point(c: list[list]) -> int:
    """Where to split an over-long chunk: after punctuation first, then at the widest pause; never after a function
    word unless nothing else is possible."""
    ok = [j for j in range(1, len(c)) if bare(c[j - 1][2]) not in STOP]
    if not ok:
        return len(c) // 2
    return max(ok, key=lambda j: (bool(re.search(r"[.?!,;:]$", c[j - 1][2])), round(c[j][0] - c[j - 1][1], 3), -j))


def fit_reading(chunks: list[list[list]], lim: int, r: Reading, cuts: Sequence[float] = ()) -> list[list[list]]:
    """Split chunks longer than ``max_s`` (or needing more than ``max_s`` at ``max_cps``); merge a chunk whose window
    up to the next cue cannot hold ``max(min_s, chars / max_cps)`` with the neighbour across the smaller pause, when the
    merged text fits ``lim`` characters, the merged cue fits ``max_s`` and the pause is under ``MERGE_GAP``.

    ``cuts`` (output times of the joins between pieces) are hard edges: no merge across one, and a window that ends at
    one never asks for a merge (the cue extends or pushes instead). Trimming a cut by a frame then never regroups
    captions, so review-pack caption ids stay stable. Decisions use seconds, not frames, for the same reason."""
    out: list[list[list]] = []
    todo = list(chunks)
    while todo:
        c = todo.pop(0)
        if _too_long(c, r):
            j = _split_point(c)
            todo[0:0] = [c[:j], c[j:]]
        else:
            out.append(c)
    mid = lambda w: (w[0] + w[1]) / 2  # noqa: E731
    across = lambda a: any(mid(out[a][-1]) < c <= mid(out[a + 1][0]) for c in cuts)  # noqa: E731

    def short(i: int) -> bool:
        if i + 1 >= len(out) or across(i):
            return False  # the last cue extends freely; a cue before a cut extends (or pushes) rather than merges
        room = out[i + 1][0][0] - out[i][0][0] - r.gap_frames / r.fps
        return room < max(r.min_s, len(_txt(out[i])) / r.max_cps) - 1e-9

    def fits(a: int) -> bool:
        m = out[a] + out[a + 1]
        gap_ok = out[a + 1][0][0] - out[a][-1][1] <= MERGE_GAP and not across(a)
        return gap_ok and len(_txt(m)) <= lim and not _too_long(m, r)

    i = 0
    while i < len(out):
        if short(i):
            cands = [(out[a + 1][0][0] - out[a][-1][1], a) for a in (i - 1, i) if 0 <= a < len(out) - 1 and fits(a)]
            if cands:
                a = min(cands)[1]
                out[a : a + 2] = [out[a] + out[a + 1]]
                i = max(a - 1, 0)  # the merged cue (and the one before it) are re-checked
                continue
        i += 1
    return out


def cue_times(chunks: list[list[list]], r: Reading = Reading()) -> list[tuple[float, float, list[str]]]:  # noqa: B008
    """``(t0, t1, flags)`` per chunk, snapped to frames of ``r.fps``. ``t0`` is the first word (or ``gap_frames``
    after the previous cue when that one needed its minimum); ``t1`` the latest of last word + hold, ``t0 + min_s`` and
    ``t0 + chars / max_cps``, capped ``gap_frames`` before the next cue and at ``t0 + max_s``, and never under
    ``t0 + min_s`` (which may push the next cue: ``late``). Gaps under ``chain_s`` close to ``gap_frames``. ``fast``:
    the shown reading speed still exceeds ``max_cps`` (the speech outruns the limit)."""
    fps, g = r.fps, r.gap_frames
    fr = lambda t: round(t * fps)  # noqa: E731
    min_f, max_f = math.ceil(r.min_s * fps - 1e-6), math.floor(r.max_s * fps + 1e-6)
    chain_f = round(r.chain_s * fps)
    out: list[tuple[float, float, list[str]]] = []
    prev1: int | None = None
    for i, c in enumerate(chunks):
        w0 = fr(c[0][0])
        f0 = w0 if prev1 is None else max(w0, prev1 + g)
        chars = len(_txt(c))
        f1 = max(fr(c[-1][1] + r.hold_s), f0 + _need_f(chars, r))
        if i + 1 < len(chunks):
            limit = fr(chunks[i + 1][0][0]) - g
            if limit - f1 < chain_f:  # close a small gap (chain), or stop before the next cue
                f1 = limit
        f1 = max(min(f1, f0 + max_f), f0 + min_f)
        t0, t1 = round(f0 / fps, 3), round(f1 / fps, 3)
        flags = (["late"] if f0 > w0 + 1 else []) + (["fast"] if chars / (t1 - t0) > r.max_cps else [])
        out.append((t0, t1, flags))
        prev1 = f1
    return out


def cue_records(
    chunks: list[list[list]],
    src_idx: list[int],
    max_chars: int,
    lines: int,
    rules: Reading = Reading(),  # noqa: B008
) -> list[dict]:
    """One record per cue for ``captions.json``: output ``t0``/``t1``, the shown ``text`` (rows joined by a newline)
    and ``w0``/``w1``, the first and last source word (``words.json`` ``i``), which the review pack anchors on; ``flags``
    (``fast``, ``late``) when a reading rule could not be met."""
    out, k = [], 0
    for c, (t0, t1, flags) in zip(chunks, cue_times(chunks, rules)):
        rows = split_lines(c, int(max_chars), int(lines))
        rec = {
            "t0": t0,
            "t1": t1,
            "text": "\n".join(" ".join(x[2] for x in ln) for ln in rows),
            "w0": src_idx[k] if k < len(src_idx) else None,
            "w1": src_idx[k + len(c) - 1] if k + len(c) - 1 < len(src_idx) else None,
        }
        if flags:
            rec["flags"] = flags
        out.append(rec)
        k += len(c)
    return out


def chunk_words(
    words: list[list],
    max_chars: int = 32,
    lines: int = 1,
    rules: Reading = Reading(),  # noqa: B008
    cuts: Sequence[float] = (),
) -> list[list[list]]:
    """Readable chunks of output words: phrase rules, then the reading rules (``fit_reading``; ``cuts`` are the output
    times of the joins between pieces)."""
    lim = max_chars * lines
    txt = lambda c: " ".join(x[2] for x in c)
    chunks: list[list[list]] = []
    cur: list[list] = []
    for i, w in enumerate(words):
        nxt = words[i + 1] if i + 1 < len(words) else None
        cur.append(w)
        t = txt(cur)
        brk = (
            nxt is None
            or re.search(r"[.?!;:]$", w[2])
            or (nxt[0] - w[1] > rules.pause_s)
            or (w[2].endswith(",") and len(t) >= 12)
        )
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
    return fit_reading(out, lim, rules, cuts)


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


def cue_end(chunks: list[list[list]], i: int, rules: Reading = Reading()) -> float:  # noqa: B008
    """The end of cue ``i`` under the reading rules (``cue_times``)."""
    return cue_times(chunks, rules)[i][1]


def _color(hexs: str, alpha: int = 0) -> pysubs2.Color:
    h = hexs.lstrip("#")
    return pysubs2.Color(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha)


def build_subs(
    chunks: list[list[list]],
    ctx_cfg: dict,
    W: int,
    H: int,
    placed: list[dict] | None = None,
    rules: Reading | None = None,
) -> pysubs2.SSAFile:
    """ASS for the chunks. ``placed`` (one dict per chunk from ``captions_place.place_cues``) gives each cue its own
    baseline and style (``halo`` = wide soft dark glow); without it every cue sits at ``captions.position``. Cue times
    follow ``rules`` (default: the ``[captions]`` keys at 30 fps). The clean style fades a cue in only at the start of a
    chained block and out only at its end: back-to-back cues cut, they never dip."""
    C, B = ctx_cfg["captions"], ctx_cfg["brand"]
    rules = rules or reading_rules(C)
    times = cue_times(chunks, rules)
    touch = [
        round(times[k + 1][0] * rules.fps) - round(times[k][1] * rules.fps) <= rules.gap_frames for k in range(len(times) - 1)
    ]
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
        return f"{{\\an2\\pos({W // 2},{y}){blur if glow else ''}}}", "CapHalo" if glow else "Cap"

    ass_c = lambda h: f"&H00{h[4:6]}{h[2:4]}{h[0:2]}&"  # noqa: E731  (ASS colours are BGR)
    acc_ass = ass_c((B.get("accent_color") or "#FFFFFF").lstrip("#"))
    txt_ass = ass_c((B.get("text_color") or "#FFFFFF").lstrip("#"))
    esc = lambda s: s.replace("{", "(").replace("}", ")").replace("\\", "/")
    for ci, c in enumerate(chunks):
        lines = split_lines(c, C["max_chars"], C["lines"])
        t0, t1 = times[ci][0], times[ci][1]
        pos, sty = at(ci)
        if C["style"] == "clean":
            text = "\\N".join(esc(" ".join(x[2] for x in ln)) for ln in lines)
            fin = 0 if ci > 0 and touch[ci - 1] else 80
            fout = 0 if ci < len(touch) and touch[ci] else 80
            fad = f"{{\\fad({fin},{fout})}}" if fin or fout else ""
            subs.append(pysubs2.SSAEvent(start=round(t0 * 1000), end=round(t1 * 1000), style=sty, text=pos + fad + text))
            continue
        flat = [w for ln in lines for w in ln]
        for i, w in enumerate(flat):  # word states inside the cue (a late cue starts after its first words)
            s0 = t0 if i == 0 else min(max(w[0], t0), t1)
            s1 = min(max(flat[i + 1][0], t0), t1) if i + 1 < len(flat) else t1
            if s1 <= s0:
                continue
            parts, k = [], 0
            for ln in lines:
                seg = []
                for x in ln:
                    # colour only, same weight: a bold active word is wider and reflows the centred line (jitter)
                    seg.append(f"{{\\1c{acc_ass}}}{esc(x[2])}{{\\1c{txt_ass}}}" if k == i else esc(x[2]))
                    k += 1
                parts.append(" ".join(seg))
            subs.append(pysubs2.SSAEvent(start=round(s0 * 1000), end=round(s1 * 1000), style=sty, text=pos + "\\N".join(parts)))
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
    try:
        main = json.loads(ctx.w("ingest.json").read_text()).get("main")
    except (OSError, ValueError):
        main = None
    return paths + ([Path(main)] if main and Path(main).is_file() else [])


def faces_in_output(analysis: dict | None, pieces: list, role: str = "main") -> dict:
    """The face track of one rush in output time: ``{"samples": [{"t", "box"}]}`` for the kept pieces (boxes normalised)."""
    track = (((analysis or {}).get("rushes") or {}).get(role) or {}).get("faces") or []
    out = []
    for p in pieces:
        for s in track:
            if s.get("box") and p.src0 <= s["t"] < p.src1:
                out.append({"t": round(p.out0 + s["t"] - p.src0, 4), "box": s["box"][:4]})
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
    ow = output_words(words, edl["pieces"])
    write_artifact(ctx.w("words_out.json"), "words_out", ow)
    W, H = int(ctx.p("render.width")), int(ctx.p("render.height"))
    cfg = caption_cfg(ctx, W, H)
    C = cfg["captions"]
    ing_ok = ctx.w("ingest.json").exists()
    ing = read_artifact(ctx.w("ingest.json"), "ingest") if ing_ok else None
    fps = output_fps(edl, ing)
    rules = reading_rules(C, fps)
    pieces = from_dicts(edl["pieces"], fps)
    chunks = chunk_words(ow, int(C["max_chars"]), int(C["lines"]), rules, [p.out1 for p in pieces[:-1]])
    times = cue_times(chunks, rules)
    cue_list = [
        {
            "t0": times[ci][0],
            "t1": times[ci][1],
            "lines": [" ".join(x[2] for x in ln) for ln in split_lines(c, C["max_chars"], C["lines"])],
        }
        for ci, c in enumerate(chunks)
    ]
    analysis = read_artifact(ctx.w("analysis.json"), "analysis") if ctx.w("analysis.json").exists() else None
    ovs = overlays_mod.load(ctx)
    auto = C.get("place", "auto") == "auto"
    activity = _probe(ctx, cue_list, pieces) if auto and ing_ok and cue_list else None
    placed = place_cues(cue_list, faces_in_output(analysis, pieces), ovs, activity, C, W, H) if auto else None
    subs = build_subs(chunks, cfg, W, H, placed, rules)
    subs.save(str(ctx.w("captions.ass")))
    plain = pysubs2.SSAFile()
    for ci, c in enumerate(chunks):
        plain.append(
            pysubs2.SSAEvent(
                start=round(times[ci][0] * 1000),
                end=round(times[ci][1] * 1000),
                text="\\N".join(" ".join(x[2] for x in ln) for ln in split_lines(c, C["max_chars"], C["lines"])),
            )
        )
    if C["srt"]:
        plain.save(str(ctx.o("captions.srt")))
    if C["vtt"]:
        plain.save(str(ctx.o("captions.vtt")), format_="vtt")
    cues = [
        (times[ci][0], times[ci][1], "\n".join(" ".join(x[2] for x in ln) for ln in split_lines(c, C["max_chars"], C["lines"])))
        for ci, c in enumerate(chunks)
    ]
    # reading speed is a timing rule now (fast cues are flagged in the cue records; qa gate caption_timing)
    probs = lint_captions(cues, int(C["max_chars"]), float(C["max_cps"]), int(C["lines"]), check_cps=False)
    ends = sum(bare(c[-1][2]) in STOP for c in chunks[:-1])
    write_artifact(
        ctx.w("captions.json"),
        "captions",
        {
            "chunks": len(chunks),
            "lint": probs,
            "ends_on_function_word": ends,
            "max_line": max((len(ln) for _, _, t in cues for ln in t.split("\n")), default=0),
            "cues": cue_records(chunks, source_indices(words, edl["pieces"]), int(C["max_chars"]), int(C["lines"]), rules),
            "reading": asdict(rules),
            "fast": sum("fast" in f for *_, f in times),
            "late": sum("late" in f for *_, f in times),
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
    n_fast = sum("fast" in f for *_, f in times)
    log(f"captions: {len(ow)} words, {len(chunks)} cues, {len(probs)} lint notes, {n_fast} faster than {rules.max_cps:g} chars/s")
