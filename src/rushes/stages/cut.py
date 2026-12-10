"""cut: build and validate the edit decision list (EDL).

Engines:
  words        kept sentences -> pieces cut on word boundaries with breath/beat padding (needs a transcript)
  silence      ffmpeg silencedetect on the master audio (no transcript needed)
  auto-editor  auto-editor's audio analysis, read back from its v3 timeline export
  none         keep everything

Every engine's result goes through the same validator: whole sentences only, no boundary inside a kept word, no pause
left above max_pause, no stutter pieces, frame-accurate boundaries (so picture and sound stay in sync after the cut).
"""

from __future__ import annotations

import importlib
import math
import re
from pathlib import Path

from .. import trims as trimlib
from ..artifacts import read_artifact, write_artifact
from ..intro import place_intro
from ..lint import chapters as lint_chapters
from ..media import conformed_frame_count, probe, video_stream
from ..pipeline import Ctx, StageFailed, stage
from ..timeline import frame_pieces, from_dicts, to_output
from ..util import jload, log, run, stderr_of, which

CUT_FLAGS = {"retake", "filler", "editor", "fragment", "false_start", "tangent", "aside_to_editor", "scan"}


def build_pieces(words: list[dict], kept_sids: set[int], sents: list[dict], E: dict) -> list[dict]:
    """Kept words -> pieces [{src0, src1, sids}]. Pauses above max_pause are tightened; cut speech is never re-included."""
    sent_of = {}
    for s in sents:
        for i in range(s["w0"], s["w1"] + 1):
            sent_of[i] = s["id"]
    kw = [w for w in words if sent_of.get(w["i"]) in kept_sids]
    cutw = sorted((w["t0"], w["t1"]) for w in words if sent_of.get(w["i"]) not in kept_sids)
    pre, post, maxp = E["pre_roll"], E["post_roll"], E["max_pause"]

    def lo_bound(t: float) -> float:
        b = 0.0
        for _a, z in cutw:
            if z <= t:
                b = max(b, z + 0.03)
        return b

    def hi_bound(t: float) -> float:
        for a, _z in cutw:
            if a >= t:
                return a - 0.03
        return 1e12

    pieces: list[dict] = []
    cur: dict | None = None
    for w in kw:
        sid = sent_of[w["i"]]
        if cur is None:
            cur = {"src0": max(0.0, w["t0"] - pre, lo_bound(w["t0"])), "sids": [sid], "last": w}
            continue
        p = cur["last"]
        contiguous = w["i"] == p["i"] + 1
        gap = w["t0"] - p["t1"]
        if contiguous and gap <= maxp:
            cur["last"] = w
            if sid != cur["sids"][-1]:
                cur["sids"].append(sid)
            continue
        cur["src1"] = min(p["t1"] + post, hi_bound(p["t1"]), (w["t0"] - 0.05) if contiguous else 1e12)
        pieces.append(cur)
        cur = {"src0": max(w["t0"] - pre, lo_bound(w["t0"]), cur["src1"] if contiguous else 0.0), "sids": [sid], "last": w}
    if cur:
        cur["src1"] = min(cur["last"]["t1"] + post, hi_bound(cur["last"]["t1"]))
        pieces.append(cur)
    for p in pieces:
        p.pop("last", None)
    return pieces


def silence_pieces(wav: Path, duration: float, E: dict, db: float) -> list[dict]:
    e = stderr_of(
        ["ffmpeg", "-hide_banner", "-i", wav, "-af", f"silencedetect=noise={db}dB:d={E['max_pause']}", "-f", "null", "-"]
    )
    starts = [float(x) for x in re.findall(r"silence_start: (-?[\d.]+)", e)]
    ends = [float(x) for x in re.findall(r"silence_end: (-?[\d.]+)", e)]
    if len(ends) < len(starts):
        ends.append(duration)
    speech, t = [], 0.0
    for a, b in zip(starts, ends):
        if a > t:
            speech.append((t, a))
        t = b
    if t < duration:
        speech.append((t, duration))
    out: list[dict] = []
    for a, b in speech:
        a, b = max(0.0, a - E["pre_roll"]), min(duration, b + E["post_roll"])
        if out and a <= out[-1]["src1"]:
            out[-1]["src1"] = b
        else:
            out.append({"src0": a, "src1": b, "sids": []})
    return out


def auto_editor_pieces(src: Path, ctx: Ctx, E: dict, db: float) -> list[dict]:
    if not which("auto-editor"):
        raise StageFailed(
            'cut engine auto-editor: install it (pip install "rushes[cut]")', kind="missing_tool", fix='pip install "rushes[cut]"'
        )
    thr = round(10 ** (db / 20), 4)
    v3 = ctx.w("auto-editor.v3")
    run(
        [
            "auto-editor",
            src,
            "--edit",
            f"audio:threshold={thr}",
            "--margin",
            f"{E['pre_roll']}s,{E['post_roll']}s",
            "--export",
            "v3",
            "-o",
            v3,
            "--no-open",
        ],
        capture_output=True,
    )
    d = jload(v3)
    num, den = (int(x) for x in str(d.get("timebase", "30/1")).split("/"))
    tb = num / den
    track = (d.get("a") or d.get("v") or [[]])[0]
    return [{"src0": c["offset"] / tb, "src1": (c["offset"] + c["dur"]) / tb, "sids": []} for c in track]


def snap(pieces: list[dict], fps: float, duration: float) -> None:
    """Frame-accurate boundaries: start rounds down, end rounds up, never overlapping the next piece."""
    for i, p in enumerate(pieces):
        p["src0"] = max(0.0, math.floor(p["src0"] * fps + 1e-6) / fps)
        p["src1"] = min(duration, math.ceil(p["src1"] * fps - 1e-6) / fps)
        if i and p["src0"] < pieces[i - 1]["src1"]:
            p["src0"] = pieces[i - 1]["src1"]
        p["src0"], p["src1"] = round(p["src0"], 4), round(p["src1"], 4)


def drop_slivers(
    pieces: list[dict], words: list[dict], fps: float, duration: float, forbidden: list[tuple[float, float]] | None = None
) -> list[dict]:
    """Drop sub-120 ms pause remnants; keep ones holding a whole word and grow them into safe adjacent gaps."""
    forbidden = forbidden or []
    out = [
        p
        for p in pieces
        if p["src1"] - p["src0"] >= 0.12 - 1e-6 or any(p["src0"] <= w["t0"] and w["t1"] <= p["src1"] for w in words)
    ]
    for k, p in enumerate(out):
        short = 0.12 - (p["src1"] - p["src0"])
        if short <= 1e-6:  # float noise: 0.12 s at 25/50 fps can read 0.11999999999999988
            continue
        lo = out[k - 1]["src1"] if k else 0.0
        hi = out[k + 1]["src0"] if k + 1 < len(out) else duration
        for a, b in forbidden:
            if b <= p["src0"]:
                lo = max(lo, b)
            elif a < p["src0"] < b:
                lo = p["src0"]
            if a >= p["src1"]:
                hi = min(hi, a)
            elif a < p["src1"] < b:
                hi = p["src1"]
        need = math.ceil(short * fps - 1e-6)
        left_avail = max(0, math.floor((p["src0"] - lo) * fps + 1e-6))
        right_avail = max(0, math.floor((hi - p["src1"]) * fps + 1e-6))
        left = min(left_avail, need // 2)
        right = min(right_avail, need - left)
        left += min(left_avail - left, need - left - right)
        right += min(right_avail - right, need - left - right)
        p["src0"] = round(p["src0"] - left / fps, 4)
        p["src1"] = round(p["src1"] + right / fps, 4)
    return out


def merge_small(pieces: list[dict], E: dict, forbidden: list[tuple[float, float]] | None = None) -> list[dict]:
    """Join abutting pieces; grow pieces shorter than min_piece into the free space around them (never into cut speech)."""
    forbidden = forbidden or []

    out: list[dict] = []
    for p in pieces:
        if out and p["src0"] - out[-1]["src1"] <= 0.02:
            out[-1]["src1"] = p["src1"]
            out[-1]["sids"] += [s for s in p["sids"] if s not in out[-1]["sids"]]
        else:
            out.append(dict(p, sids=list(p["sids"])))
    for k, p in enumerate(out):
        short = E["min_piece"] - (p["src1"] - p["src0"])
        if short <= 1e-6:  # float noise: 0.12 s at 25/50 fps can read 0.11999999999999988
            continue
        hi = out[k + 1]["src0"] if k + 1 < len(out) else p["src1"] + short
        lo = out[k - 1]["src1"] if k > 0 else 0.0
        hi = min([hi] + [x for x, _y in forbidden if x >= p["src1"]])
        lo = max([lo] + [y for _x, y in forbidden if y <= p["src0"]])
        grow = min(short / 2, max(0.0, hi - p["src1"]))
        p["src1"] += grow
        p["src0"] = max(lo, p["src0"] - (short - grow))
    return out


def timeline(pieces: list[dict], fps: float = 30.0, rush: str = "main") -> float:
    """Place the pieces on the output (timeline.frame_pieces): adds rush, out0, out1 and output-rate frames f0, f1."""
    for p, q in zip(pieces, frame_pieces([(p["src0"], p["src1"]) for p in pieces], fps, rush)):
        p.update(rush=q.rush, out0=q.out0, out1=q.out1, f0=q.f0, f1=q.f1)
    return pieces[-1]["out1"] if pieces else 0.0


def place(pieces: list[dict], fps: float, rush: str = "main") -> list[dict]:
    """``timeline`` without zero-frame pieces: a piece that rounds to no output frame is dropped and the rest re-placed
    (dropping one shifts the later ones, so repeat until none is empty). Frame counts still sum to the runtime."""
    while True:
        timeline(pieces, fps, rush)
        keep = [p for p in pieces if p["f1"] > p["f0"]]
        if len(keep) == len(pieces):
            return pieces
        pieces = keep


def validate(
    pieces: list[dict],
    words: list[dict],
    kept_sids: set[int],
    sents: list[dict],
    E: dict,
    removed: set[int] | None = None,
    trim_spans: list[tuple[float, float]] | None = None,
) -> tuple[list[str], list[str]]:
    """``removed``: indices of words a word-level trim takes out of a kept sentence: none may lie half or more inside
    the pieces, beyond ``rushes.trims.removed_slack`` (two frames, at most a quarter of the word)."""
    removed = removed or set()
    rej, warn = [], []
    for a, b in zip(pieces, pieces[1:]):
        if b["src0"] < a["src1"] - 1e-6:
            rej.append(f"pieces overlap at {b['src0']:.2f}s")
    if any(p["src1"] - p["src0"] < 0.12 - 1e-6 for p in pieces):
        rej.append("stutter: a piece shorter than 120 ms")
    for i in sorted(removed):
        w = words[i]
        t0, t1 = trimlib.sound_span(w)
        d = t1 - t0
        inside = sum(max(0.0, min(p["src1"], t1) - max(p["src0"], t0)) for p in pieces)
        if d > 0 and inside - trimlib.removed_slack(d) >= 0.5 * d:
            rej.append(f"removed word '{w['w']}' at {w['t0']:.2f}s is at least half inside the pieces")
            break
    S = {s["id"]: s for s in sents}
    for sid in kept_sids:
        s = S[sid]
        for w in words[s["w0"] : s["w1"] + 1]:
            if w["i"] in removed:
                continue
            if not any(p["src0"] - 0.01 <= w["t0"] and w["t1"] <= p["src1"] + 0.01 for p in pieces):
                rej.append(f"sentence {sid} is only partly kept (word '{w['w']}' at {w['t0']:.2f}s)")
                break
    for p in pieces:
        for b in (p["src0"], p["src1"]):
            for w in words:
                if (
                    w["i"] not in removed
                    and w["t0"] + 0.03 < b < w["t1"] - 0.03
                    and any(s["w0"] <= w["i"] <= s["w1"] for s in sents if s["id"] in kept_sids)
                ):
                    rej.append(f"boundary {b:.2f}s falls inside kept word '{w['w']}'")
                    break
    inside = [
        round(w2["t0"] - w1["t1"], 2)
        for p in pieces
        for w1, w2 in zip(words, words[1:])
        if p["src0"] <= w1["t1"] and w2["t0"] <= p["src1"] and w2["t0"] - w1["t1"] > E["max_pause"] + 0.05
    ]
    if inside:
        rej.append(f"{len(inside)} pauses above {E['max_pause']}s left inside pieces: {inside[:5]}")
    runtime = sum(p["src1"] - p["src0"] for p in pieces)
    cpm = (len(pieces) - 1 - trim_joins(pieces, trim_spans)) / max(runtime / 60, 1e-6)  # trim joins: their own count
    if runtime > 60 and cpm > E["max_cuts_per_min"]:
        warn.append(f"{cpm:.1f} cuts per minute (profile cut.max_cuts_per_min = {E['max_cuts_per_min']})")
    return rej, warn


def trim_joins(pieces: list[dict], spans: list[tuple[float, float]] | None) -> int:
    """Joins a word-level trim made: consecutive pieces whose gap overlaps a trim's removal (``cut0``-``cut1``).
    Reported on their own (trims.json ``joins``), not in the ``max_cuts_per_min`` warning, which is about cuts
    between sentences."""
    if not spans:
        return 0
    return sum(any(max(a["src1"], c0) < min(b["src0"], c1) for c0, c1 in spans) for a, b in zip(pieces, pieces[1:]))


def out_time(pieces: list[dict], t: float) -> float | None:
    return to_output(from_dicts(pieces), t)


def chapters_out(
    plan: dict, pieces: list[dict], sents: list[dict], kept: set[int], total: float, ctx: Ctx
) -> tuple[list[dict], list[str]]:
    S = {s["id"]: s for s in sents}
    gap, pre = float(ctx.p("plan.chapter_min_gap", 10)), float(ctx.p("cut.pre_roll", 0.25))
    chs: list[dict] = []
    for c in plan.get("chapters", []):
        sid = c["id"]
        while sid in S and sid not in kept:
            sid += 1
        if sid not in S:
            continue
        t = out_time(pieces, S[sid]["t0"])
        if t is None:
            continue
        t = 0.0 if not chs else round(max(0.0, t - pre), 2)
        if chs and t - chs[-1]["t"] < gap:
            continue
        chs.append({"t": t, "title": c["title"], "id": sid})
    if chs and total - chs[-1]["t"] < gap and len(chs) > 1:
        chs.pop()
    probs = lint_chapters(chs, total, int(ctx.p("plan.min_chapters", 3)), gap)
    if probs:
        return [], probs
    return chs, []


def plan_sentence(ch: dict, plan: list[dict], kept: set[int]) -> int | None:
    """The plan's sentence behind an EDL chapter (the inverse of ``chapters_out``'s walk, which moves a planned
    sentence forward past cut sentences to the first kept one): the latest planned sentence with the same title at or
    before the chapter's sentence whose sentences in between were all cut; the chapter's own sentence without a
    match. The review pack and the graphics stage anchor chapters on it."""
    sid, title = ch.get("id"), str(ch.get("title"))
    if sid is None:
        return None
    best = None
    for c in plan:
        p = int(c["id"])
        if str(c.get("title")) == title and p <= int(sid) and all(s not in kept for s in range(p, int(sid))):
            best = p if best is None else max(best, p)
    return best if best is not None else int(sid)


def write_cmx_edl(pieces: list[dict], fps: float, reel: str, path: Path, intro: dict | None = None, intro_file: str = "") -> None:
    def tc(t: float) -> str:
        f = int(round(t * fps))
        r = int(round(fps))
        return f"{f // (3600 * r):02d}:{f // (60 * r) % 60:02d}:{f // r % 60:02d}:{f % r:02d}"

    lines = ["TITLE: rushes edit", "FCM: NON-DROP FRAME", ""]
    events = [(float(p["out0"]), p, reel) for p in pieces]
    if intro and intro.get("place") == "after_hook":
        a, b = float(intro["at"]), float(intro["at"]) + float(intro["duration"])
        events.append((a, {"src0": 0, "src1": intro["duration"], "out0": a, "out1": b}, Path(intro_file).name))
    for i, (_at, p, clip_name) in enumerate(sorted(events, key=lambda x: x[0]), 1):
        lines.append(f"{i:03d}  AX       AA/V  C        {tc(p['src0'])} {tc(p['src1'])} {tc(p['out0'])} {tc(p['out1'])}")
        lines.append(f"* FROM CLIP NAME: {clip_name}")
    path.write_text("\n".join(lines) + "\n")


def write_otio(pieces: list[dict], fps: float, src: str, path: Path, intro: dict | None = None, intro_file: str = "") -> bool:
    try:
        import opentimelineio as otio  # noqa: PLC0415
    except ImportError:
        return False
    tl = otio.schema.Timeline(name="rushes edit")
    tr = otio.schema.Track(name="V1")
    tl.tracks.append(tr)
    intro_at = int(intro["at_frame"]) if intro and intro.get("place") == "after_hook" else None
    added_intro = False
    for p in pieces:
        if intro_at is not None and not added_intro and int(p["f0"]) >= intro_at + int(intro["frames"]):
            tr.append(
                otio.schema.Clip(
                    name=Path(intro_file).name,
                    media_reference=otio.schema.ExternalReference(target_url=intro_file),
                    source_range=otio.opentime.TimeRange(
                        otio.opentime.RationalTime(0, fps), otio.opentime.RationalTime(intro["frames"], fps)
                    ),
                )
            )
            added_intro = True
        rng = otio.opentime.TimeRange(
            otio.opentime.RationalTime(p["src0"] * fps, fps), otio.opentime.RationalTime((p["src1"] - p["src0"]) * fps, fps)
        )
        tr.append(
            otio.schema.Clip(name=Path(src).name, media_reference=otio.schema.ExternalReference(target_url=src), source_range=rng)
        )
    if intro_at is not None and not added_intro:
        tr.append(
            otio.schema.Clip(
                name=Path(intro_file).name,
                media_reference=otio.schema.ExternalReference(target_url=intro_file),
                source_range=otio.opentime.TimeRange(
                    otio.opentime.RationalTime(0, fps), otio.opentime.RationalTime(intro["frames"], fps)
                ),
            )
        )
    otio.adapters.write_to_file(tl, str(path))
    return True


TRIM_KEYS = (("filler", "fillers"), ("repeat", "repeats"), ("false_start", "false_starts"))


def pf5_notice(profile) -> None:  # noqa: ANN001 - rushes.profiles.Profile
    """One log line when ``cut.fillers`` / ``cut.false_starts`` = remove comes from a built-in profile and no layer of
    the user's set it: v0.3 turned them on in talking-head, short-vertical and screen-tutorial (PF5), and nobody should be surprised."""
    from ..profiles import BUILTIN  # noqa: PLC0415

    on = []
    for key in ("cut.fillers", "cut.false_starts"):
        src = str(profile.source.get(key, ""))
        if profile.get(key) == "remove" and src.endswith(".toml") and Path(src).resolve().parent == BUILTIN.resolve():
            on.append((key, Path(src).stem))
    if on:
        what = " and ".join(k.split(".")[1].replace("_", " ") for k, _ in on)
        keys = " and ".join(f'{k} = "keep"' for k, _ in on)
        log(f"cut: the built-in {on[0][1]} profile now removes {what} inside sentences (v0.3); set {keys} to opt out")


def unaligned_notice(ctx: Ctx, tr: dict) -> None:
    """Trims the profile removes stay in because the word times are not aligned: one log line and one ``notice``
    event per run (findings #34/#37: never a silent skip), unless transcribe already said so this run. The hint names
    only what is missing: transcribe.json ``align`` records it (problem, fix, ``rerun``: the next run after the fix
    re-transcribes and aligns, ``level``, ``missing`` model ids: the event's ``models``). A transcript without the record predates it: the advice then follows
    transcribe.align and the language, and `rushes doctor` names what the install lacks."""
    if trimlib.UNALIGNED_TOLD in ctx.model_notices:
        return
    rec = tr.get("align") or {}
    lang = str(ctx.p("transcribe.language", "en")).split("-")[0].lower()
    current = rec
    if rec and not all(k in rec for k in ("problem", "fix", "rerun", "level")):
        # Schema /1 predates the complete align record. Its advice describes the old run, not today's language,
        # setting or install, so derive it again; keep its old model id below as event metadata for compatibility.
        # Notice-only compatibility lookup: keep the optional aligner tree out of cut's stage code fingerprint.
        align = importlib.import_module("rushes.align")
        note = align.language_note(lang)
        if note:
            current = {"problem": note[0], "fix": note[1], "rerun": False, "level": "notice"}
        elif str(ctx.p("transcribe.align", "auto")) == "none":
            blocked = align.readiness()
            fix = 'set transcribe.align = "auto"' + (f" and {blocked[1]}" if blocked else "")
            current = {"problem": "transcribe.align = none", "fix": fix, "rerun": True, "level": "warning"}
        elif (blocked := align.readiness()) is not None:
            current = {"problem": blocked[0], "fix": blocked[1], "rerun": True, "level": "warning"}
        else:
            current = {}
    level = str(current.get("level") or "warning")
    if current.get("fix"):
        problem = str(current.get("problem") or "")
        fix = str(current["fix"]) + (", then run the take again (transcribe re-runs and aligns)" if current.get("rerun") else "")
    elif lang not in trimlib.ALIGN_LANGS:  # first: no setting or install aligns this language
        level, problem = "notice", f"no word aligner for language {lang!r}"
        fix = 'set cut.fillers = "keep" (and cut.repeats, cut.false_starts) to drop this note'
    elif str(ctx.p("transcribe.align", "auto")) == "none":
        problem = "transcribe.align = none"
        fix = 'set transcribe.align = "auto" (rushes doctor shows whether alignment can run here)'
    else:
        problem = "this transcript was made without alignment"
        fix = "rushes doctor names what filler cuts need here; then rushes run <take> --from transcribe"
    ctx.model_notices.add(trimlib.UNALIGNED_TOLD)
    msg = f"cut: filler, repeat and false-start cuts stay in: word times are not aligned (timing {tr.get('timing') or 'asr'}"
    msg += f"; {problem})" if problem else ")"
    log(f"{'WARNING' if level == 'warning' else 'note'}: {msg}; {fix}")
    missing = rec.get("missing") or ([rec["model"]] if rec.get("model") else [])
    ctx.events.notice(level, msg, fix=fix, models=[str(m) for m in missing] or None)


def word_trims(
    ctx: Ctx, words: list[dict], sent_of: dict[int, int], kept: set[int], ed: dict, E: dict
) -> tuple[list[dict], set[int], str, list[str]]:
    """Fillers, repeats and false starts inside kept sentences (``rushes.trims``) -> (candidates, indices of the words
    the active ones remove, word timing, edits.json ``keep_trims`` entries that name no trim). Every candidate is listed; only the kinds the profile removes, not vetoed in
    edits.json ``keep_trims``, on aligned (or sidecar) word times, are cut."""
    kinds = {k for k, key in TRIM_KEYS if ctx.p(f"cut.{key}", "keep") == "remove"}
    pf5_notice(ctx.profile)
    tr = read_artifact(ctx.w("transcribe.json"), "transcribe") if ctx.w("transcribe.json").exists() else {}
    timing = str(tr.get("timing") or ("sidecar" if tr.get("engine") == "sidecar" else "asr"))
    if not words:
        return [], set(), timing, []
    found = trimlib.detect(
        words,
        str(ctx.p("transcribe.language", "en")),
        extra_fillers=list(ctx.p("cut.filler_words") or []),
        max_fs_words=int(ctx.p("cut.max_false_start_words", 5)),
        sent_of=sent_of,
    )
    found = [t for t in found if all(sent_of.get(k) in kept for k in range(t["w0"], t["w1"] + 1))]
    previous = []
    if ctx.w("trims.json").exists():  # the last run's trims: resolves vetoes whose words moved since (annotate)
        try:
            previous = read_artifact(ctx.w("trims.json"), "trims").get("items") or []
        except Exception:  # noqa: BLE001 - a hint only; an unreadable old file just resolves nothing
            previous = []
    refs = [str(x) for x in ed.get("keep_trims", [])]
    unmatched = trimlib.annotate(found, "main", keep=refs, kinds=kinds, previous=previous)
    if unmatched:
        log(
            f"cut: {len(unmatched)} edits.json keep_trims entries name no trim (listed in trims.json unmatched_vetoes): "
            + ", ".join(unmatched[:8])
        )
    if not any(t["action"] == "cut" for t in found):
        return found, set(), timing, unmatched
    if timing == "aligned":  # per word: a trim is cut only when its words and both neighbours aligned
        for t in found:
            near = range(max(0, t["w0"] - 1), min(len(words), t["w1"] + 2))
            if t["action"] == "cut" and not all(words[k].get("aligned", True) for k in near):
                t["action"], t["why"] = "keep", "unaligned"
    if timing not in ("aligned", "sidecar"):
        unaligned_notice(ctx, {**tr, "timing": timing})
        for t in found:
            if t["action"] == "cut":
                t["action"], t["why"] = "keep", "unaligned"
        return found, set(), timing, unmatched
    env = trimlib.envelope_file(ctx.w("voice.wav"), 0.01)
    trimlib.refine(
        found,
        words,
        env,
        0.01,
        min_gap=float(ctx.p("cut.min_gap", 0.2)),
        max_pause=E["max_pause"],
        min_trim=float(ctx.p("cut.min_trim", 0.12)),
        fps=float(read_artifact(ctx.w("ingest.json"), "ingest")["fps"]),
    )
    removed = {k for t in found if t["action"] == "cut" for k in range(t["w0"], t["w1"] + 1)}
    return found, removed, timing, unmatched


def aligned_share(words: list[dict]) -> float | None:
    """Share of the words alignment placed (``aligned: true``), or None when alignment did not run."""
    flags = [w["aligned"] for w in words if "aligned" in w]
    return round(sum(flags) / len(flags), 4) if flags else None


def write_trims(
    ctx: Ctx,
    found: list[dict],
    timing: str,
    joins: int = 0,
    unmatched: list[str] | None = None,
    share: float | None = None,
) -> None:
    keys = ("anchor", "id", "rush", "reason", "w0", "w1", "t0", "t1", "words", "action", "why", "vetoed_by", "cut0", "cut1")
    items = [{k: t[k] for k in keys if k in t} for t in found]
    spans = sorted({(t["cut0"], t["cut1"]) for t in found if t["action"] == "cut"})
    doc = {
        "timing": timing,
        "kinds": [k for k, key in TRIM_KEYS if ctx.p(f"cut.{key}", "keep") == "remove"],
        "removed_s": round(sum(b - a for a, b in spans), 3),
        "joins": joins,
        "items": items,
    }
    if unmatched:
        doc["unmatched_vetoes"] = list(unmatched)
    if share is not None:
        doc["aligned_share"] = share
    write_artifact(ctx.w("trims.json"), "trims", doc)


def build_edl(ctx: Ctx, extra_cut: set[int] | None = None) -> dict:
    ing = read_artifact(ctx.w("ingest.json"), "ingest")
    words = read_artifact(ctx.w("words.json"), "words")
    sents = read_artifact(ctx.w("sentences.json"), "sentences")
    flags = {int(k): v for k, v in read_artifact(ctx.w("flags.json"), "flags").items()} if ctx.w("flags.json").exists() else {}
    plan = read_artifact(ctx.w("plan.json"), "plan") if ctx.w("plan.json").exists() else {"chapters": []}
    E = {k: float(ctx.p(f"cut.{k}")) for k in ("max_pause", "pre_roll", "post_roll", "min_piece", "max_cuts_per_min")}
    eng = ctx.p("cut.engine", "words")
    if eng == "words" and not words:
        log("cut: no transcript; using the silence engine")
        eng = "silence"
    ed = ctx.edits()
    cut = {k for k, v in flags.items() if CUT_FLAGS & set(v)} | {int(x) for x in ed.get("cut", [])} | set(extra_cut or ())
    cut -= {int(x) for x in ed.get("keep", [])}
    kept = {s["id"] for s in sents if s["id"] not in cut}
    db = float(ctx.p("cut.silence_db", -35))
    sent_of = {i: s["id"] for s in sents for i in range(s["w0"], s["w1"] + 1)}
    found, removed, timing, unmatched = (
        word_trims(ctx, words, sent_of, kept, ed, E) if eng == "words" else ([], set(), "none", [])
    )
    if eng == "words" and removed:
        pieces, removed = trimlib.apply(words, kept, sents, E, found, ing["duration"])
    elif eng == "words":
        pieces = build_pieces(words, kept, sents, E)
    elif eng == "silence":
        pieces = silence_pieces(ctx.w("voice.wav"), ing["duration"], E, db)
    elif eng == "auto-editor":
        pieces = auto_editor_pieces(ctx.w("voice.wav"), ctx, E, db)
    else:
        pieces = [{"src0": 0.0, "src1": ing["duration"], "sids": [s["id"] for s in sents]}]
    forbidden = [(w["t0"], w["t1"]) for w in words if sent_of.get(w["i"]) not in kept] if eng == "words" else []
    forbidden += [(t["cut0"], t["cut1"]) for t in found if t["action"] == "cut"]
    pieces = merge_small(pieces, E, forbidden)
    snap(pieces, ing["fps"], ing["duration"])
    kept_words = [w for w in words if sent_of.get(w["i"]) in kept and w["i"] not in removed]
    pieces = drop_slivers(pieces, kept_words, ing["fps"], ing["duration"], forbidden)
    if not pieces:
        raise StageFailed("the edit is empty (everything was cut); check edits.json, [retakes] and the transcript")
    out_fps = float(ctx.p("render.fps", 0) or 0) or float(ing["fps"])  # frame indices at the output rate
    pieces = place(pieces, out_fps)  # no piece with zero output frames
    if not pieces:
        raise StageFailed("the edit is empty (every kept piece is shorter than one frame)")
    total = pieces[-1]["out1"]
    if eng == "words":
        spans = [(t["cut0"], t["cut1"]) for t in found if t["action"] == "cut"]
        rej, warn = validate(pieces, words, kept, sents, E, removed, spans)
    else:
        rej, warn = [], []
        kept = {s["id"] for s in sents if any(p["src0"] - 0.01 <= s["t0"] and s["t1"] <= p["src1"] + 0.01 for p in pieces)}
    intro = None
    intro_file = str(ctx.p("render.intro") or "")
    if ctx.p("intro.place", "after_hook") == "after_hook" and intro_file:
        ip = Path(intro_file).expanduser()
        if not ip.exists():
            raise StageFailed(f"intro clip not found: {ip}", fix="fix render.intro or set it to an empty string")
        pr = probe(ip)
        if video_stream(pr) is None:
            raise StageFailed(f"intro clip has no video stream: {ip}")
        intro_frames = conformed_frame_count(ip, out_fps)
        if intro_frames <= 0:
            raise StageFailed(f"intro clip has no video frames after conforming to {out_fps:g} fps: {ip}")
        salience = jload(ctx.w("salience.json")) if ctx.w("salience.json").exists() else None
        pieces, intro = place_intro(words, sents, pieces, out_fps, intro_frames, requested="after_hook", salience=salience)
        total = max(p["out1"] for p in pieces)
        ctx.events.decided(
            "intro placement",
            intro["reason"],
            chosen=intro["place"],
            decision_id=intro.get("id"),
            rejected=["start"] if intro["place"] == "after_hook" else ["after_hook"],
            confidence=1.0,
        )
    chs, ch_probs = chapters_out(plan, pieces, sents, kept, total, ctx) if plan.get("chapters") else ([], [])
    if ch_probs:
        warn.append("chapters dropped: " + "; ".join(ch_probs))
    edl = {
        "schema": "rushes.edl/2",
        "engine": eng,
        "fps": ing["fps"],
        "out_fps": out_fps,
        "source": ing["main"],
        "pieces": pieces,
        "runtime": total,
        "source_duration": ing["duration"],
        "cut_sentences": sorted(cut),
        "kept_sentences": sorted(kept),
        "chapters": chs,
        "topic": plan.get("topic", ""),
        "reject": rej,
        "warnings": warn,
    }
    if intro is not None:
        edl["intro"] = intro
    if removed:
        edl["trimmed_words"] = sorted(removed)  # word-level trims (work/trims.json): captions leave these words out
    write_artifact(ctx.w("edl.json"), "edl", edl)
    joins = trim_joins(pieces, [(t["cut0"], t["cut1"]) for t in found if t["action"] == "cut"])
    share = aligned_share(words)
    write_trims(ctx, found, timing, joins, unmatched, share)
    if ctx.p("render.export_timeline", True):
        if not write_otio(pieces, out_fps, ing["main"], ctx.o("timeline.otio"), intro, intro_file):
            write_cmx_edl(pieces, out_fps, Path(ing["main"]).name, ctx.o("timeline.edl"), intro, intro_file)
    log(
        f"cut ({eng}): {len(pieces)} pieces, {ing['duration']:.1f}s -> {total:.1f}s, {len(cut)} sentences cut, "
        f"{len(chs)} chapters"
        + (f", {sum(t['action'] == 'cut' for t in found)} of {len(found)} word-level trims cut ({joins} joins)" if found else "")
        + (f", {share:.0%} of words aligned" if share is not None else "")
        + (f"; warnings: {warn}" if warn else "")
    )
    if rej:
        raise StageFailed("EDL rejected by the validator:\n  " + "\n  ".join(rej))
    return edl


def _cut_inputs(ctx: Ctx) -> list[Path]:
    files = [
        ctx.w(f)
        for f in ("ingest.json", "words.json", "sentences.json", "flags.json", "plan.json", "transcribe.json", "voice.wav")
    ]
    files += [ctx.w("salience.json"), ctx.take / "edits.json"]
    if ctx.p("intro.place", "after_hook") == "after_hook" and ctx.p("render.intro"):
        files.append(Path(str(ctx.p("render.intro"))).expanduser())
    return files


@stage(
    "cut",
    reads=[
        "cut",
        "plan.chapter_min_gap",
        "plan.min_chapters",
        "intro.place",
        "render.intro",
        "render.export_timeline",
        "render.fps",
        "transcribe.language",
    ],
    inputs=_cut_inputs,
    outputs=["work/edl.json", "work/trims.json"],
    needs=[
        *(f"work/{n}.json" for n in ("ingest", "words", "sentences", "flags", "plan", "transcribe", "salience")),
        "work/voice.wav",
    ],
    tool="ffmpeg",
    writes=["work/auto-editor.v3", "out/timeline.edl", "out/timeline.otio"],
)
def cut(ctx: Ctx) -> None:
    """Build the EDL (word-boundary, silence or auto-editor engine), validate it, place chapters, export an editable timeline."""
    build_edl(ctx)
