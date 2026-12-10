"""shorts: find self-contained vertical clips in the passed master and render them with vertical captions.

Window finder (deterministic): runs of whole kept sentences between min_s and max_s of output time that start on a
strong opener (not a connective), end on a full stop, avoid back-references ("as I said") and are low on filler.
"""

from __future__ import annotations

import re

from .. import redact as redact_mod
from ..artifacts import read_artifact, write_artifact
from ..media import output_colour, probe, video_stream
from ..pipeline import TAKE_EDITS, Ctx, stage
from ..render.fastpath import cut_chain, encode, piece_starts
from ..timeline import frame_pieces
from ..util import log, norm_words, run
from .captions import build_subs, caption_cfg, chunk_words, reading_rules
from .cut import out_time
from .picture import fit_chain

CONN = re.compile(r"^(and|so|but|this|that|it|which|also|then|or|because)\b", re.I)
REFS = re.compile(r"\b(as i said|earlier|like i mentioned|that one|this one|these|those)\b", re.I)


def find_windows(spans: list[dict], min_s: float, max_s: float, count: int) -> list[dict]:
    """spans: [{id, t0, t1, text}] in output time, in order. Returns non-overlapping best windows."""
    cands = []
    for i, a in enumerate(spans):
        if CONN.match(a["text"]):
            continue
        for b in spans[i:]:
            dur = b["t1"] - a["t0"]
            if dur > max_s:
                break
            if dur < min_s or not re.search(r"[.!]$", b["text"].strip()):
                continue
            txt = " ".join(s["text"] for s in spans if a["t0"] <= s["t0"] and s["t1"] <= b["t1"])
            nw = len(norm_words(txt))
            fill = len(re.findall(r"\b(um|uh|like|kind of|sort of)\b", txt, re.I)) / max(nw, 1)
            hook = 1.0 if re.match(r"^(I|I'm|I've|my|here'?s|the|\d|you|what|why|how)\b", a["text"], re.I) else 0.5
            score = round(
                hook * 2
                + (1 - fill * 5)
                - 0.3 * len(REFS.findall(txt))
                + (0.5 if (min_s + max_s) / 2 - 10 <= dur <= (min_s + max_s) / 2 + 10 else 0),
                3,
            )
            cands.append(
                {"from": a["id"], "to": b["id"], "t0": a["t0"], "t1": b["t1"], "dur": round(dur, 2), "score": score, "text": txt}
            )
    cands.sort(key=lambda c: -c["score"])
    pick: list[dict] = []
    for c in cands:
        if all(c["t1"] <= u["t0"] or c["t0"] >= u["t1"] for u in pick):
            pick.append(c)
        if len(pick) == count:
            break
    return sorted(pick, key=lambda c: c["t0"])


@stage(
    "shorts",
    reads=[
        *("shorts", "captions", "brand_values", "picture", "platforms"),
        *("hardware.accel", "hardware.encode", "hardware.codec", "hardware.quality", "render.audio_bitrate"),
    ],
    inputs=[
        *("work/edl.json", "work/ingest.json", "work/words_out.json", "work/mix.wav", "work/picture.json"),
        *("work/sentences.json", "work/redact.json", TAKE_EDITS),
    ],
    outputs=["out/shorts.json"],
    tool="ffmpeg",
    writes=["work/short*.ass", "work/short*.wav", "work/short_*.filter", "out/short_*.mp4", "out/short_*.part.mp4"],
)
def shorts(ctx: Ctx) -> None:
    """Find stand-alone 9:16 clips (whole sentences, strong opener) and render them with word-highlight captions."""
    S = ctx.profile.section("shorts")
    n = int(S["count"])
    if n <= 0:
        write_artifact(ctx.o("shorts.json"), "shorts", [])
        return
    edl, ing = read_artifact(ctx.w("edl.json"), "edl"), read_artifact(ctx.w("ingest.json"), "ingest")
    sents = read_artifact(ctx.w("sentences.json"), "sentences")
    spans = []
    for s in sents:
        if s["id"] not in edl["kept_sentences"]:
            continue
        a, b = out_time(edl["pieces"], s["t0"]), out_time(edl["pieces"], s["t1"])
        if a is not None and b is not None:
            spans.append({"id": s["id"], "t0": round(a, 3), "t1": round(b, 3), "text": s["text"]})
    wins = find_windows(spans, float(S["min_s"]), float(S["max_s"]), n)
    ow = read_artifact(ctx.w("words_out.json"), "words_out")
    plan = read_artifact(ctx.w("picture.json"), "picture")
    W, H = int(S["width"]), int(S["height"])
    colour = output_colour(video_stream(probe(ing["main"])))  # the master's colour, tagged on every short
    boxes = redact_mod.load(ctx)
    src_size = redact_mod.frame_size(ing["main"]) if boxes else (0, 0)  # decoded (rotated) size, like the OCR stills
    res = []
    for k, win in enumerate(wins, 1):
        T0, T1 = max(0.0, win["t0"] - 0.2), min(edl["runtime"], win["t1"] + 0.35)
        sub, joins = [], []  # joins: the short's own cuts in its output time (the master's pieces run back to back)
        for p in edl["pieces"]:
            a, b = max(p["out0"], T0), min(p["out1"], T1)
            if b - a > 0.04:
                sub.append({"src0": p["src0"] + a - p["out0"], "src1": p["src0"] + b - p["out0"]})
                joins.append(b - T0)
        wds = [[w[0] - T0, w[1] - T0, w[2]] for w in ow if T0 <= w[0] and w[1] <= T1]
        cfg = caption_cfg(
            ctx,
            W,
            H,
            {
                "style": "highlight",
                "max_chars": min(int(ctx.p("captions.max_chars")), 18),
                "lines": 2,
                "size": 0.05,
                "position": 0.72,
            },
        )
        ass = ctx.w(f"short{k}.ass")
        rules, rt = reading_rules(cfg["captions"], ing["fps"]), T1 - T0  # the short renders at the ingest rate
        build_subs(chunk_words(wds, 18, 2, rules, joins[:-1], rt), cfg, W, H, rules=rules, runtime=rt).save(str(ass))
        aud = ctx.w(f"short{k}.wav")
        run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                ctx.w("mix.wav"),
                "-af",
                f"atrim=start={T0:.3f}:end={T1:.3f},asetpts=PTS-STARTPTS,afade=t=in:d=0.05,afade=t=out:st={T1 - T0 - 0.25:.3f}:d=0.25",
                "-c:a",
                "pcm_f32le",
                aud,
            ]
        )
        fps = ing["fps"]
        a_ = str(ass).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
        fd = ctx.p("brand_values.font_dir")
        main_off = float(ing.get("offsets", {}).get("main", 0.0))
        sp = frame_pieces([(x["src0"], x["src1"]) for x in sub], fps)  # frame-exact, like the master
        blur = redact_mod.short_graph(boxes, "bin", "bout", *src_size, T0, T1, fps)
        pre = "".join("," + f for f in plan["pre"])
        graph = (  # redaction blurs run on the source frame, before the plan and the fit
            cut_chain("0:v", piece_starts(sp, fps, main_off), fps, "cut", "m")
            + (f";[cut]{colour.tag()}[bin];{';'.join(blur)};[bout]null{pre}[in];" if blur else f";[cut]{colour.tag()}{pre}[in];")
            + fit_chain(S["fit"], W, H)
            + f";[out]ass='{a_}'"
            + (f":fontsdir='{fd}'" if fd else "")
            + ",format=yuv420p[v]"
        )
        dst = ctx.o(f"short_{k}.mp4")
        used = encode(ctx, graph, [["-i", ing["main"]]], aud, fps, sum(x.frames for x in sp), dst, colour)
        res.append(dict(win, file=str(dst), encoder=used, title=(win["text"].split(".")[0][:90]).strip()))
        log(f"shorts: short_{k}.mp4 {T1 - T0:.1f}s (score {win['score']})")
    if not wins:
        log(f"shorts: no window of whole sentences between {S['min_s']} and {S['max_s']} s")
    write_artifact(ctx.o("shorts.json"), "shorts", res)
