"""shorts: find self-contained vertical clips in the passed master and render them for 9:16 platforms (DESIGN 10.17).

Window finder (deterministic): runs of whole kept sentences between min_s and max_s of output time that start on a
strong opener (not a connective), end on a full stop, avoid back-references ("as I said") and are low on filler.

Picture (``shorts.fit``):

- ``reframe`` (default): built from the master's own picture, not the raw source. The render's window path composes the
  Short's frames: mezzanine pieces (bokeh, skin) or source pieces with redaction and the picture plan. Then a
  face-centred 9:16 crop (`shorts_reframe`: static per sentence group, eased or cut between groups, the face inside on
  every frame) and one lanczos scale. The long-form overlays (camera card, graphics) are re-placed for vertical
  (`shorts_layout`) rather than cropped in half. The vertical word-highlight captions are burned last, in the caption
  band above the platforms' bottom UI zone and clear of the right-hand buttons. Lossless FFV1 parts, one delivery
  encode. Applying the crop path with ``sendcmd`` on a ``crop`` is this stage's own small renderer: the moves stage's
  renderer (``render.camera``) crops at the frame's own aspect, not 9:16. Shorts ignore work/moves.json (no second
  move on top of the reframe).
- ``blur`` / ``crop`` / ``pad``: the v0.1 single pass from the source (letterbox on a blurred fill, centre crop, bars).

Audio: the finished mix for the window, with 50 ms / 250 ms fades, renormalised to ``shorts.target_lufs`` /
``shorts.true_peak`` through the audio chain's gain solver with the limiter in the loop (`short_audio`).

Every Short carries a review id (``short:<h>``, anchored on the take time it starts at) and its crop path's groups
(``crop:<h>``), so the review pack lists them and feedback can name one.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np
import pysubs2

from .. import mezzanine
from .. import overlays as overlays_mod
from .. import redact as redact_mod
from ..artifacts import read_artifact, write_artifact
from ..contract import RushesError
from ..hardware import mezzanine_encoder, mezzanine_pix_fmt
from ..media import audio_streams, count_frames, fps_rational, output_colour, probe, video_stream
from ..pipeline import MEZZANINE_KEYS, Ctx, StageFailed, mezzanine_writer, stage
from ..render.compose import Source, WindowSources, _esc, compose_window, concat_windows, encode_delivery, run_chain
from ..render.fastpath import cut_chain, delivery_choices, encode, piece_starts
from ..render.windows import limit_runs, overlay_frames, split_windows
from ..shorts_layout import caption_band, place_overlays, safe_box
from ..shorts_reframe import crop_path, crop_y, sendcmd_lines
from ..timeline import frame_pieces, from_dicts, intro_frame_range, output_fps, video_offset_s, video_tail_clone_frames
from ..util import log, norm_words
from .captions import build_emphasis_subs, build_subs, caption_cfg, chunk_words, faces_in_output, reading_rules
from .cut import out_time
from .picture import fit_chain
from .render import caption_fontsdir

CONN = re.compile(r"^(and|so|but|this|that|it|which|also|then|or|because)\b", re.I)
REFS = re.compile(r"\b(as i said|earlier|like i mentioned|that one|this one|these|those)\b", re.I)
PAD_IN, PAD_OUT = 0.2, 0.35  # s of the master kept before the first and after the last word of a window
FADE_IN, FADE_OUT = 0.05, 0.25  # s
CAP_SIZE = 0.045  # caption font, a share of the Short's height
CAP_CHARS = 16  # characters per caption line in a Short
MAX_RUNS = 8  # pieces (open decoders) per window part, as the master's render
PIP_DROPPED = (
    "picture.layout = pip: the camera picture-in-picture is not carried into a reframed Short "
    "(use the camoverlay stage, whose camera card is re-placed for vertical)"
)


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


def short_audio(mix: Path, t0: float, t1: float, dst: Path, target: float, tp: float) -> dict:
    """The finished mix from ``t0`` to ``t1`` (s), faded in and out, renormalised to ``target`` LUFS with the master
    limiter at ``tp`` dBTP (the chain's gain solver: limiter in the loop). Writes float WAV; returns what it measured."""
    import soundfile as sf  # noqa: PLC0415

    from ..audio.chain import master_limit, solve_gain  # noqa: PLC0415
    from ..audio.dsp import integrated_loudness, true_peak_db, undb  # noqa: PLC0415

    sr = sf.info(str(mix)).samplerate
    a, b = max(0, round(t0 * sr)), max(0, round(t1 * sr))
    x, _ = sf.read(str(mix), start=a, stop=b, dtype="float32")
    if len(x) < b - a:  # the mix ends early: silence to the end, so the picture and the sound last as long
        x = np.concatenate([x, np.zeros((b - a - len(x), *x.shape[1:]), np.float32)])
    env = np.ones(len(x), np.float32)
    fi, fo = min(len(x), round(FADE_IN * sr)), min(len(x), round(FADE_OUT * sr))
    if fi:
        env[:fi] = np.linspace(0, 1, fi, dtype=np.float32)
    if fo:
        env[len(x) - fo :] = np.minimum(env[len(x) - fo :], np.linspace(1, 0, fo, dtype=np.float32))
    x = x * (env[:, None] if x.ndim > 1 else env)
    g = solve_gain(x, sr, target, tp)
    y, _ = master_limit(x * np.float32(undb(g)), sr, tp)
    y = y.astype(np.float32)
    sf.write(str(dst), y, sr, subtype="FLOAT")
    return {
        "target": target,
        "gain_db": round(float(g), 2),
        "lufs": round(integrated_loudness(y, sr), 2),
        "true_peak": round(true_peak_db(y, sr), 2),
    }


def sentence_bounds(spans: list[dict], t0: float, fps: float, n: int, group_s: float) -> list[int]:
    """Frames of the Short (starting at output time ``t0``) where a sentence group starts: consecutive sentences are
    joined until a group lasts at least ``group_s``."""
    out, start = [0], None
    for s in spans:
        if start is None:
            start = s["t0"]
        if s["t1"] - start >= group_s:
            f = round((s["t1"] - t0) * fps)
            if 0 < f < n:
                out.append(f)
            start = None
    return sorted(set(out))


def _ids(win: dict, sents: dict, crop: dict | None, fit: str) -> dict:
    """The Short's review id (``short:<h>``: the take time of its first sentence) and one per crop group."""
    from ..review_pack import decision_key, ms, rev_of  # noqa: PLC0415

    s = sents.get(int(win["from"]))
    key = ["short", ms(float(s["t0"])) if s else ms(float(win["t0"]))]
    holds = [[g.get("take_ms"), g.get("x")] for g in (crop or {}).get("groups") or []]  # what a person could change
    moves = [[m.get("kind"), m.get("f0"), m.get("f1")] for m in (crop or {}).get("moves") or []]
    out = {"id": decision_key("short", key), "key": key, "rev": rev_of([win["from"], win["to"], fit, holds, moves])}
    for g in (crop or {}).get("groups") or []:
        g["id"] = decision_key("crop", [*key, g["take_ms"]])
    return out


def vertical_platforms(ctx: Ctx) -> list[dict]:
    """The profile's 9:16 platforms; the built-in ``shorts`` one when it lists none (a Short is always vertical)."""
    from ..profiles import ProfileError, _read, find  # noqa: PLC0415

    got = [p for p in ctx.profile.platforms.values() if p.get("aspect") == "9:16"]
    if got:
        return got
    try:
        return [_read(find("shorts", sub="platforms"))]
    except (ProfileError, OSError):
        return []


def _inputs(ctx: Ctx) -> list[Path]:
    fixed = [
        "edl.json",
        "ingest.json",
        "words_out.json",
        "captions.json",
        "mix.wav",
        "picture.json",
        "sentences.json",
        "redact.json",
    ]
    fixed.append("analysis.json")
    if mezzanine_writer(ctx):
        fixed.append(mezzanine.MANIFEST)
    try:
        clips = [Path(o["clip"]) for o in overlays_mod.composited(overlays_mod.load(ctx)) if o.get("clip")]
    except Exception:  # noqa: BLE001 - a broken manifest is reported by the stage itself
        clips = []
    intro = [Path(str(ctx.p("render.intro"))).expanduser()] if ctx.p("render.intro") else []
    return [ctx.w(f) for f in fixed] + overlays_mod.files(ctx) + clips + intro + [ctx.o("qa.json"), ctx.take / "edits.json"]


def drop_mezzanine(ctx: Ctx) -> None:
    """The mezzanine qa kept for the reframe (``qa.shorts_need_mezzanine``) goes once the shorts stage is through
    with it: after a run, and on a cache hit or ``stages.skip`` (``idle``), unless ``render.keep_mezzanine``. Only
    after a passed master: a failed or ungated one keeps it for the re-render (``--only shorts`` hits included)."""
    if ctx.p("render.keep_mezzanine", False):
        return
    try:
        passed = read_artifact(ctx.o("qa.json"), "qa").get("pass") is True
    except (OSError, ValueError, RushesError):  # no verdict (yet), or an unreadable one: keep it
        passed = False
    if passed:
        shutil.rmtree(ctx.w(mezzanine.DIR), ignore_errors=True)


@stage(
    "shorts",
    reads=[
        *("shorts", "captions", "brand_values", "picture", "platforms"),
        *("hardware.accel", "hardware.encode", "hardware.codec", "hardware.quality", "render.audio_bitrate"),
        *(
            "cache.range_max_gb",
            "camoverlay.enabled",
            "graphics.enabled",
            "render.intro",
            "render.keep_mezzanine",
            *MEZZANINE_KEYS,
        ),
    ],
    inputs=_inputs,
    outputs=["out/shorts.json"],
    tool="ffmpeg",
    idle=drop_mezzanine,
    # the reframe reads the mezzanine qa keeps for it and qa's verdict, so shorts follow qa (ADR 0020)
    needs=[
        *(
            f"work/{f}"
            for f in ("edl.json", "ingest.json", "words_out.json", "captions.json", "mix.wav", "picture.json", "sentences.json")
        ),
        *("work/redact.json", "work/analysis.json", "work/mezz.json", "work/mezz/**", "work/overlays/*.json"),
        *("work/camoverlay/**", "work/graphics/**", "work/broll/**", "work/layout/**", "out/qa.json"),
    ],
    writes=[
        "work/short*.ass",
        "work/short*.wav",
        "work/short*.crop",
        "work/short*/**",
        "work/short_*.filter",
        "out/short_*.mp4",
        "out/short_*.part.mp4",
    ],
)
def shorts(ctx: Ctx) -> None:
    """Find stand-alone 9:16 clips (whole sentences, strong opener) and render them from the master's picture."""
    S = ctx.profile.section("shorts")
    n = int(S["count"]) if S.get("enabled", True) is not False else 0
    if n <= 0:
        write_artifact(ctx.o("shorts.json"), "shorts", [])
        drop_mezzanine(ctx)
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
    fps = output_fps(edl, ing)
    f = float(fps_rational(fps))
    by_id = {int(s["id"]): s for s in sents}
    res = []
    for k, win in enumerate(wins, 1):
        S0 = round(max(0.0, win["t0"] - PAD_IN) * f)
        S1 = round(min(float(edl["runtime"]), win["t1"] + PAD_OUT) * f)
        T0, T1 = S0 / f, S1 / f
        aud = ctx.w(f"short{k}.wav")
        loud = short_audio(ctx.w("mix.wav"), T0, T1, aud, float(S["target_lufs"]), float(S["true_peak"]))
        if S["fit"] == "reframe":
            info = render_reframe(ctx, k, win, S0, S1, spans, aud)
        else:
            info = render_fit(ctx, k, T0, T1, aud)
        item = dict(win, **info, audio=loud, fit=S["fit"], title=(win["text"].split(".")[0][:90]).strip())
        item.update(_ids(win, by_id, item.get("crop"), S["fit"]))
        res.append(item)
        log(f"shorts: short_{k}.mp4 {T1 - T0:.1f}s (score {win['score']}, {S['fit']}, {loud['lufs']:.1f} LUFS)")
    if not wins:
        log(f"shorts: no window of whole sentences between {S['min_s']} and {S['max_s']} s")
    write_artifact(ctx.o("shorts.json"), "shorts", res)
    drop_mezzanine(ctx)


def _face_band(samples: list[dict], sh: int, ch: int, H: int, y0: int = 0) -> tuple[int, int] | None:
    """The face's vertical extent in the Short (px), from the 5th percentile of its top to the 95th of its bottom;
    ``y0`` is the crop's top in the source."""
    if not samples:
        return None
    tops = [(float(s["box"][1]) * sh - y0) * H / ch for s in samples]
    bots = [(float(s["box"][1] + s["box"][3]) * sh - y0) * H / ch for s in samples]
    return int(np.percentile(tops, 5)), int(np.ceil(np.percentile(bots, 95)))


def _caption_words(ctx: Ctx, T0: float, T1: float) -> list[list]:
    ow = read_artifact(ctx.w("words_out.json"), "words_out")
    return [[w[0] - T0, w[1] - T0, w[2]] for w in ow if T0 <= w[0] and w[1] <= T1]


def short_caption_subs(
    ctx: Ctx,
    T0: float,
    T1: float,
    cfg: dict,
    W: int,
    H: int,
    joins: list[float],
    runtime: float,
    *,
    rules=None,  # noqa: ANN001
    cx: int | None = None,
) -> pysubs2.SSAFile:
    """Caption events for one Short, respecting the long-form caption mode and using Short-local times."""
    mode = str(ctx.p("captions.mode", "running"))
    if mode == "off":
        return pysubs2.SSAFile()
    if mode == "emphasis":
        report = read_artifact(ctx.w("captions.json"), "captions") if ctx.w("captions.json").exists() else {}
        cards = []
        for cue in report.get("cues") or []:
            if float(cue["t0"]) >= T1 or float(cue["t1"]) <= T0 or not cue.get("words"):
                continue
            words = [[float(w[0]) - T0, float(w[1]) - T0, str(w[2])] for w in cue["words"]]
            cards.append(
                {
                    **cue,
                    "t0": max(0.0, float(cue["t0"]) - T0),
                    "t1": min(runtime, float(cue["t1"]) - T0),
                    "words": words,
                    "accent_i": int(cue.get("accent_i", 0)),
                }
            )
        local_cfg = {**cfg, "captions": {**cfg["captions"], "emphasis_position": cfg["captions"]["position"]}}
        return build_emphasis_subs(cards, local_cfg, W, H, cx=cx)
    rules = rules or reading_rules(cfg["captions"])
    words = _caption_words(ctx, T0, T1)
    chunks = chunk_words(words, int(cfg["captions"]["max_chars"]), int(cfg["captions"]["lines"]), rules, joins, runtime)
    return build_subs(chunks, cfg, W, H, rules=rules, runtime=runtime, cx=cx)


def _check(dst: Path, frames: int, fps: float) -> None:
    """The frame-exact and A/V gates of the master, on the Short."""
    got = count_frames(dst)
    if got != frames:
        raise StageFailed(f"{dst.name} has {got} frames, the window needs exactly {frames}", kind="gate_failed")
    a = (audio_streams(probe(dst)) or [{}])[0]
    da, dv = float(a.get("duration") or 0), frames / float(fps_rational(fps))
    if abs(dv - da) > 1 / fps:
        raise StageFailed(f"{dst.name}: audio lasts {da:.3f} s, the picture {dv:.3f} s", kind="gate_failed")


def _intro_run(ctx: Ctx, edl: dict, f0: int, f1: int) -> tuple[int, Source] | None:
    """The part of an after-hook sting intersecting ``[f0, f1)``, in that window's frame coordinates."""
    span = intro_frame_range(edl)
    if span is None:
        return None
    clip = Path(str(ctx.p("render.intro") or "")).expanduser()
    if not clip.is_file():
        raise StageFailed(f"intro clip not found: {clip}", fix="fix render.intro or set it to an empty string")
    a, b = max(f0, span[0]), min(f1, span[1])
    if b <= a:
        return None
    return a - f0, Source(str(clip), a - span[0], b - a)


def _fit_redactions(
    boxes: list[dict], t0: float, t1: float, f0: int, f1: int, intro: tuple[int, int] | None, fps: float
) -> tuple[list[dict], float]:
    """Map output-time redactions onto the legacy fit path's A-roll-only stream.

    That stream has an intersecting after-hook sting removed until the fitted A-roll and sting are joined. Split a
    box at the removed span and shift its post-sting frames left; source-frame box coordinates stay unchanged.
    """
    if intro is None:
        return boxes, t1
    n = f1 - f0
    a, b = max(0, intro[0] - f0), min(n, intro[1] - f0)
    if b <= a:
        return boxes, t1
    gap = b - a
    mapped = []
    for box in boxes:
        q0 = max(0, round((float(box["t0"]) - t0) * fps))
        q1 = min(n, round((float(box["t1"]) - t0) * fps))
        for x0, x1, shift in ((q0, min(q1, a), 0), (max(q0, b), q1, gap)):
            if x1 > x0:
                hit = dict(box)
                hit["t0"], hit["t1"] = t0 + (x0 - shift) / fps, t0 + (x1 - shift) / fps
                mapped.append(hit)
    return mapped, t0 + (n - gap) / fps


def render_fit(ctx: Ctx, k: int, T0: float, T1: float, aud: Path) -> dict:
    """The v0.1 single pass from the source: ``shorts.fit`` blur (letterbox on a blurred fill), crop or pad."""
    S = ctx.profile.section("shorts")
    edl, ing = read_artifact(ctx.w("edl.json"), "edl"), read_artifact(ctx.w("ingest.json"), "ingest")
    plan = read_artifact(ctx.w("picture.json"), "picture")
    W, H = int(S["width"]), int(S["height"])
    colour = output_colour(video_stream(probe(ing["main"])))
    boxes = redact_mod.load(ctx)
    src_size = redact_mod.frame_size(ing["main"]) if boxes else (0, 0)
    fps = output_fps(edl, ing)
    f = float(fps_rational(fps))
    F0, F1 = round(T0 * f), round(T1 * f)
    sub, joins = [], set()
    for p in edl["pieces"]:
        a, b = max(p["out0"], T0), min(p["out1"], T1)
        if b - a > 0.04:
            sub.append({"src0": p["src0"] + a - p["out0"], "src1": p["src0"] + b - p["out0"]})
        for edge in (float(p["out0"]), float(p["out1"])):
            if T0 < edge < T1:
                joins.add(edge - T0)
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
    rules, rt = reading_rules(cfg["captions"], f), T1 - T0
    short_caption_subs(ctx, T0, T1, cfg, W, H, sorted(joins), rt, rules=rules).save(str(ass))
    fd = caption_fontsdir(ctx)
    main_off = video_offset_s(ing, "main")
    sp = frame_pieces([(x["src0"], x["src1"]) for x in sub], fps)  # frame-exact, like the master
    intro = _intro_run(ctx, edl, F0, F1)
    fit_boxes, fit_t1 = _fit_redactions(boxes, T0, T1, F0, F1, intro_frame_range(edl), f)
    blur = redact_mod.short_graph(fit_boxes, "bin", "bout", *src_size, T0, fit_t1, fps)
    pre = "".join("," + x for x in plan["pre"])
    graph = (  # redaction blurs run on the source frame, before the plan and the fit
        cut_chain(
            "0:v",
            piece_starts(sp, fps, main_off),
            fps,
            "cut",
            "m",
            tail_clone=video_tail_clone_frames(ing, "main", fps),
        )
        + (f";[cut]{colour.tag()}[bin];{';'.join(blur)};[bout]null{pre}[in];" if blur else f";[cut]{colour.tag()}{pre}[in];")
        + fit_chain(S["fit"], W, H)
    )
    inputs = [["-i", ing["main"]]]
    last = "out"
    if intro is not None:
        at, src = intro
        before, after = at, sum(x.frames for x in sp) - at
        labels = []
        if before:
            if after:
                graph += f";[out]split=2[ar0][ar1];[ar0]trim=end_frame={before},setpts=PTS-STARTPTS[before]"
            else:
                graph += f";[out]trim=end_frame={before},setpts=PTS-STARTPTS[before]"
            labels.append("[before]")
        graph += ";" + run_chain("1:v", src.start, src.frames, fps, "sting_in", colour)
        graph += ";" + fit_chain("pad", W, H).replace("[in]", "[sting_in]").replace("[out]", "[sting]")
        labels.append("[sting]")
        if after:
            if before:
                graph += f";[ar1]trim=start_frame={before},setpts=PTS-STARTPTS[after]"
            else:
                graph += ";[out]null[after]"
            labels.append("[after]")
        graph += f";{''.join(labels)}concat=n={len(labels)}:v=1:a=0[joined]"
        last = "joined"
        inputs.append(["-i", src.path])
    graph += f";[{last}]ass='{_esc(ass)}'" + (f":fontsdir='{_esc(fd)}'" if fd else "") + ",format=yuv420p[v]"
    dst = ctx.o(f"short_{k}.mp4")
    frames = F1 - F0
    used = encode(ctx, graph, inputs, aud, fps, frames, dst, colour)
    _check(dst, frames, fps)
    return {"file": str(dst), "encoder": used, "frames": frames}


def render_reframe(ctx: Ctx, k: int, win: dict, S0: int, S1: int, spans: list[dict], aud: Path) -> dict:
    """Output frames ``[S0, S1)`` of the master as a 9:16 Short: the master's base picture (mezzanine or source,
    redaction, plan) cropped on the face path and scaled once, the overlays re-placed, vertical captions last."""
    from ..engines.face import display_size  # noqa: PLC0415

    S = ctx.profile.section("shorts")
    edl, ing = read_artifact(ctx.w("edl.json"), "edl"), read_artifact(ctx.w("ingest.json"), "ingest")
    plan = read_artifact(ctx.w("picture.json"), "picture")
    W, H = int(S["width"]), int(S["height"])
    fps = output_fps(edl, ing)
    r = fps_rational(fps)
    f = float(r)
    N = S1 - S0
    T0 = S0 / f
    pieces = from_dicts(edl["pieces"], fps)
    colour = output_colour(video_stream(probe(ing["main"])))
    off = video_offset_s(ing, "main")
    main_tail = video_tail_clone_frames(ing, "main", fps)
    writer = mezzanine_writer(ctx)
    fallback = None
    try:
        mezz = mezzanine.resolve(ctx, writer, pieces, fps) if writer else {}
    except RushesError as e:  # pruned from the range cache, or cleaned up: the source, loudly, rather than no Short
        mezz, fallback = {}, f"{e.message}; the Short is built from the source pieces, without the {writer} stage's look"
        log(f"WARNING: shorts: {fallback} (fix: {e.fix})")
        ctx.events.notice("warning", f"short {k}: {fallback}", fix=e.fix)  # the run's event stream shows it
    base: list[tuple[int, Source]] = []
    for i, p in enumerate(pieces):
        a, b = max(p.f0, S0), min(p.f1, S1)
        if b <= a:
            continue
        m = mezz.get(i)
        src = (
            Source(str(m), a - p.f0, b - a)
            if m
            else Source(ing["main"], max(0, round((p.src0 + off) * f)) + a - p.f0, b - a, main_tail)
        )
        base.append((a - S0, src))
    intro = _intro_run(ctx, edl, S0, S1)
    if intro is not None:
        base.append(intro)
        base.sort(key=lambda item: item[0])
    sw, sh = display_size(Path(ing["main"]))
    sw, sh = sw // 2 * 2, sh // 2 * 2
    # the crop path: the face track in Short time, sentence groups, the edit's cuts
    analysis = read_artifact(ctx.w("analysis.json"), "analysis") if ctx.w("analysis.json").exists() else None
    samples = [
        {"t": s["t"] - T0, "box": s["box"]}
        for s in faces_in_output(analysis, pieces)["samples"]
        if -1.0 <= s["t"] - T0 <= N / f + 1.0
    ]
    inside = [s for s in spans if win["t0"] <= s["t0"] and s["t1"] <= win["t1"]]
    bounds = sentence_bounds(inside, T0, f, N, float(S["group_s"]))
    # every piece boundary near the Short (the face samples reach 1 s past its ends): no face is read across one
    reach = round(f)
    cuts = sorted({b - S0 for p in pieces for b in (p.f0, p.f1) if -reach <= b - S0 <= N + reach})
    safe = safe_box(W, H, vertical_platforms(ctx))
    aim = (safe[0] + safe[2]) / 2 / W  # the face goes to the middle of the safe width, clear of the buttons
    path = crop_path(N, f, sw, sh, samples, bounds, cuts, float(S["move_s"]), float(S["max_speed"]), centre=aim)
    cw, ch = path.crop
    cy = crop_y(samples, sh, ch)  # a source taller than 9:16: the crop's top on the face (static)
    cmds = ctx.w(f"short{k}.crop")
    cmds.write_text(sendcmd_lines(path.x, f, "crop@rf"))
    post = [
        "format=yuv444p",
        f"sendcmd=f='{_esc(cmds)}'",
        f"crop@rf=w={cw}:h={ch}:x={int(path.x[0])}:y={cy}",
        f"scale={W}:{H}:flags=lanczos",
        "setsar=1",
    ]
    # the layout: safe zones of the vertical platforms, the caption band, the overlays re-placed
    band = caption_band(safe, W, H, CAP_SIZE, 2)
    master = (int(plan["width"]), int(plan["height"]))
    shown = []
    for o in overlays_mod.composited(overlays_mod.load(ctx)):
        if o.get("owner") == "chapterstrip":  # the long-form current-chapter label is never carried into a Short
            continue
        a, b = overlay_frames(o, f, round(float(edl["runtime"]) * f))
        if min(b, S1) > max(a, S0):
            shown.append({**o, "out0": float(o["out0"]) - T0, "out1": float(o["out1"]) - T0})
    shown.sort(key=lambda o: (int(o.get("z", 0) or 0), o["out0"], str(o["id"])))
    if plan.get("pip"):
        log(f"shorts: {PIP_DROPPED}")
    placed = place_overlays(shown, master, W, H, safe, band["top"], avoid=_face_band(samples, sh, ch, H, cy))
    ovs, skipped = {}, []
    for o in placed:
        if o["px"] is None:
            skipped.append({"id": o["id"], "kind": o.get("kind"), "owner": o.get("owner"), "reason": o.get("skipped")})
            log(f"shorts: overlay {o['id']} left out of short_{k} ({o.get('skipped')})")
            continue
        x, y, w, h = o.pop("px")
        ovs[str(o["id"])] = {**o, "box": {"x": x / W, "y": y / H, "w": w / W, "h": h / H}, "px": [x, y, w, h]}
    # captions: the vertical style, in Short time, in the caption band
    cfg = caption_cfg(
        ctx,
        W,
        H,
        {"style": "highlight", "max_chars": min(int(ctx.p("captions.max_chars")), CAP_CHARS), "lines": 2, "size": CAP_SIZE},
    )
    cfg["captions"]["position"] = band["baseline"]
    ass = ctx.w(f"short{k}.ass")
    rules, rt = reading_rules(cfg["captions"], f), N / f  # cue edges on the Short's own (output) frames
    joins = [c / f for c in cuts if 0 < c < N]  # the edit's cuts inside the Short
    subs = short_caption_subs(ctx, T0, S1 / f, cfg, W, H, joins, rt, rules=rules, cx=band["cx"])
    subs.save(str(ass))
    src_pix = video_stream(probe(ing["main"])).get("pix_fmt")
    enc = mezzanine_encoder("ffv1", mezzanine_pix_fmt(src_pix))
    sources = WindowSources(
        fps=fps,
        rate=f"{r.numerator}/{r.denominator}",
        width=W,
        height=H,
        pix_fmt=enc.pix_fmt or "yuv420p",
        base=base,
        overlays=ovs,
        pre=list(plan.get("pre") or []),
        fit="pad",
        fontsdir=caption_fontsdir(ctx),
        colour=colour,
        base_size=(sw, sh),  # no camera moves: Shorts ignore work/moves.json (the base picture, reframed here)
        post=post,
    )
    boxes = redact_mod.load(ctx)
    sources.src_size = redact_mod.frame_size(ing["main"]) if boxes else (0, 0)
    blur = [
        {**o, "out0": float(o["out0"]) - T0, "out1": float(o["out1"]) - T0}
        for o in redact_mod.as_windows(boxes, *sources.src_size)
    ]
    sources.redact = {str(o["id"]): o for o in blur}
    windows = split_windows(N / f, f, [*ovs.values(), *blur])
    windows = limit_runs(windows, [a for a, _ in base], f, MAX_RUNS)
    rd = ctx.w(f"short{k}")
    rd.mkdir(parents=True, exist_ok=True)
    parts = []
    try:
        for i, w in enumerate(windows):
            dst = rd / f"window_{i:04d}.mkv"
            compose_window(w, sources, ass, enc, dst)
            parts.append((dst, w.frames))
        listing = rd / "joined.ffconcat"
        concat_windows(parts, f, listing)
        dst, used, last = ctx.o(f"short_{k}.mp4"), None, None
        for choice in delivery_choices(ctx):
            try:
                encode_delivery(
                    listing,
                    aud,
                    choice,
                    dst,
                    fps=fps,
                    frames=N,
                    audio_bitrate=ctx.p("render.audio_bitrate", "384k"),
                    colour=colour,
                )
                used = {"accel": choice.accel, "encoder": choice.encoder}
                break
            except StageFailed as e:
                last = e
                log(
                    f"shorts: {choice.encoder} failed; "
                    + ("falling back to CPU" if choice.accel != "cpu" else "no fallback left")
                )
        if used is None:
            raise last or StageFailed("delivery encode failed")
    finally:
        shutil.rmtree(rd, ignore_errors=True)  # window parts and the concat list (it names absolute paths)
    _check(dst, N, fps)
    from ..review_pack import Anchors, ms  # noqa: PLC0415

    an = Anchors(pieces, fps)
    groups = []
    for g in path.groups:
        at = an.src_of_frame(S0 + g["f0"])
        groups.append({**g, "take_ms": ms(at[1]) if at else None, "out0": round((S0 + g["f0"]) / f, 3)})
    crop = {
        "size": [cw, ch],
        "y": cy,
        "source": [sw, sh],
        "groups": groups,
        "moves": path.moves,
        "faces": len(samples),
        "path": str(cmds.relative_to(ctx.outdir)),
    }
    return {
        "file": str(dst),
        "encoder": used,
        "frames": N,
        "windows": len(windows),
        "mezzanine_writer": writer,
        **({"mezzanine_fallback": fallback} if fallback else {}),
        "safe": list(safe),
        "captions": {"baseline": band["baseline"], "cx": band["cx"], "top": band["top"]},
        "overlays": [{"id": i, "kind": o.get("kind"), "owner": o.get("owner"), "px": o["px"]} for i, o in ovs.items()],
        "overlays_skipped": skipped,
        **({"pip": PIP_DROPPED} if plan.get("pip") else {}),
        "crop": crop,
    }
