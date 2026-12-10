"""graphics: designed cards rendered once per cue as alpha clips, placed clear of the face and other overlays
(DESIGN 10.13, ADR 0008).

Cues (`cues`), all in output time and snapped to the output frame grid:

- **lower third** (``graphics.lower_third``: ``template``, ``at = "first_sentence"``, ``title``, ``subtitle``; the
  title falls back to ``brand_values.name``): at the start of the first kept sentence;
- **link cards** (``graphics.link_cards``, phrases in ``graphics.links``: phrase -> ``{label, url}``): when a
  registered phrase is spoken, at most once per link and at least ``graphics.min_gap`` seconds after the previous
  link card (a mention too soon waits for the link's next mention); the address is shown without its scheme;
- **chapter cards** (``graphics.chapter_cards``): at each chapter after the first, "Chapter N" and its title;
- **end card** (``graphics.end_card``: ``template``, ``title``, ``subtitle``): over the last ``graphics.hold`` seconds;
- **subscribe** (``graphics.subscribe``): one silent three-second subscribe-and-bell click after the first salient
  sentence, or near 30%, clear of B-roll and other graphics and outside the first/last 15 seconds;
- the edits file's ``overlays`` (``{sid, kind, params}``): a card of that kind at sentence ``sid``.

The edits file's ``graphics`` overrides (``{kind, sid?, k?, t?, end?, params?, hold?, place?, time?, hide?}``, written by
``rushes feedback apply``) match a cue by kind and anchor (`_override`): ``params`` merge into the card's, ``hold``
replaces ``graphics.hold`` for it, ``place`` is tried first, ``time`` moves it in output time, ``hide`` skips it with
the reason.

A cue lasts ``graphics.hold`` seconds, clamped to its template's ``hold`` window and to the end of the video.

Placement (`place`) tries the template's anchors in order and takes the first box that overlaps neither a face
(the analyze face track of the main rush over the cue's window, padded) nor any overlay registered by other stages or
by an earlier cue (``rushes.overlays``: a camera picture-in-picture, another card). A cue with no clear box is
skipped with the reason. Each clip is rendered by the ``graphics`` port at the box's pixel size (ProRes 4444 with
alpha, exactly the cue's frames at the output rate), copied to ``work/graphics/<id>.mov`` and registered in
``work/overlays/graphics.json`` (z 20) so the render composites it and captions keep clear of it. Every template used
passes the template lint first. Off by default (``graphics.enabled = false``): then only an empty record is written.
On, with cues, but HyperFrames not ready (no Node 22.19+, not installed): a ``notice`` event (kind warning, fix
``rushes tools install hyperframes``), a WARNING, and every cue skipped with the reason; never silently empty.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from .. import overlays, tools
from ..artifacts import read_artifact, write_artifact
from ..engines.graphics import GraphicsReq
from ..engines.ports import EngineError
from ..media import count_frames
from ..pipeline import TAKE_EDITS, Ctx, StageFailed, stage
from ..render.camera import moved_box
from ..render.moves_io import load_segments, moves_input
from ..templates import BUILTIN_DIR, FONTS_DIR, fill_params, load_spec, resolve
from ..templates.lint import MIN_CONTRAST, accent_is_text, lint_template, surface_contrast
from ..timeline import Piece, from_dicts, output_fps, to_output, to_take, words_in_pieces
from ..util import log, run
from .cut import plan_sentence

DIR = "graphics"
Z = 20  # above a camera picture-in-picture (camoverlay), below captions (burned last)
MARGIN_X, MARGIN_Y = 0.04, 0.06  # title-safe margins, share of the frame
FACE_PAD = 0.02  # a face box grows by this much on each side before the overlap test
_NDIGITS = 6
SUBSCRIBE_DUR = 3.0
SUBSCRIBE_EDGE_GUARD = 15.0
SUBSCRIBE_SALIENCE_MIN = 0.7


# ------------------------------------------------------------------------------------------------- cues
def _read(ctx: Ctx, name: str, default: Any) -> Any:
    p = ctx.w(f"{name}.json")
    return read_artifact(p, name) if p.exists() else default


def _toks(s: str) -> list[str]:
    return [t for t in re.sub(r"[^\w']+", " ", s.lower()).split() if t]


def _display_url(url: str) -> str:
    return re.sub(r"^[a-z][a-z0-9+.-]*://", "", str(url).strip(), flags=re.I).rstrip("/")


def _fit(spec: dict, params: dict) -> dict:
    """Strings longer than the template allows are shortened with an ellipsis (rule cues never fail on length)."""
    props = spec.get("params") or {}
    out = dict(params)
    for k, v in params.items():
        n = (props.get(k) or {}).get("maxLength")
        if isinstance(v, str) and n and len(v) > n:
            out[k] = v[: max(1, n - 1)].rstrip() + "…"
    return out


def _phrase_times(words: list[list], phrase: str) -> list[float]:
    """Output start times of every mention of ``phrase`` in output words ``[[t0, t1, w]]``."""
    want = _toks(phrase)
    toks = [(_toks(w[2]) or [""])[0] for w in words]
    n = len(want)
    if not n:
        return []
    return [float(words[i][0]) for i in range(len(toks) - n + 1) if toks[i : i + n] == want]


def _sentence_start(sents: list[dict], pieces: list[Piece], sid: int) -> float | None:
    for s in sents:
        if int(s["id"]) == int(sid):
            return to_output(pieces, float(s["t0"]))
    return None


def _override(overrides: list[dict], kind: str, anchor: dict | None) -> dict | None:
    """The edits.json ``graphics`` override of the cue of ``kind`` tied to ``anchor`` (the last that matches), or None.
    A cue matches by kind (as the review pack writes it) and anchor: ``end``; ``sid`` with ``k``; ``t`` to the ms."""
    from ..review_pack import ms, norm_kind  # noqa: PLC0415

    if not anchor:
        return None
    hit = None
    for o in overrides:
        if norm_kind(o["kind"]) != norm_kind(kind):
            continue
        if o.get("end"):
            ok = bool(anchor.get("end"))
        elif "sid" in o:
            ok = anchor.get("sid") == int(o["sid"]) and anchor.get("k") == o.get("k")
        elif "t" in o:
            ok = "t" in anchor and ms(float(anchor["t"])) == ms(float(o["t"]))
        else:
            ok = False
        if ok:
            hit = o
    return hit


def _salience(ctx: Ctx) -> dict[int, float]:
    """Sentence salience from an optional ``work/salience.json``. Accept the common list and sid-map shapes so the
    graphics rule stays useful while the salience producer remains an optional sidecar rather than a core artifact."""
    p = ctx.w("salience.json")
    if not p.exists():
        return {}
    try:
        raw = json.loads(p.read_text())
    except (OSError, ValueError):
        return {}
    rows = raw.get("sentences", raw.get("scores", raw)) if isinstance(raw, dict) else raw
    out: dict[int, float] = {}
    if isinstance(rows, dict):
        rows = [({"sid": sid, **v} if isinstance(v, dict) else {"sid": sid, "score": v}) for sid, v in rows.items()]
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        sid = row.get("sid", row.get("id", row.get("sentence_id")))
        score = row.get("score", row.get("salience"))
        try:
            out[int(sid)] = float(score)
        except (TypeError, ValueError):
            continue
    return out


def _subscribe_points(sents: list[dict], words: list[dict], pieces: list[Piece]) -> list[dict]:
    """Kept sentence ends followed by a measured pause, or word pauses without sentence timing, in output time."""
    points = []
    ow = words_in_pieces(words, pieces)
    sentence_times = sorted(
        (float(t0), float(t1), int(s["id"]))
        for s in sents
        if (t0 := to_output(pieces, float(s["t0"]))) is not None and (t1 := to_output(pieces, float(s["t1"]))) is not None
    )
    for i, (_start, end, sid) in enumerate(sentence_times):
        if ow:
            next_speech = next((float(w[0]) for w in ow if float(w[0]) >= end - 1e-9), None)
        else:
            next_speech = sentence_times[i + 1][0] if i + 1 < len(sentence_times) else None
        if next_speech is None or next_speech - end >= 0.35:
            points.append({"t": end, "sid": sid})
    if points:
        return sorted(points, key=lambda p: (p["t"], p["sid"]))
    for i, word in enumerate(ow):
        end = float(word[1])
        if i == len(ow) - 1 or float(ow[i + 1][0]) - end >= 0.35:
            points.append({"t": end, "src": to_take(pieces, end)})
    return points


def _subscribe_cue(
    ctx: Ctx, runtime: float, pieces: list[Piece], sents: list[dict], existing: list[dict]
) -> tuple[dict | None, str]:
    """The one subscribe cue anchor and its reason, after timing exclusions; ``None`` carries a reviewable skip reason."""
    latest = runtime - SUBSCRIBE_EDGE_GUARD - SUBSCRIBE_DUR
    if latest < SUBSCRIBE_EDGE_GUARD:
        return None, "video is too short to keep the animation outside the first and last 15 s"
    points = [p for p in _subscribe_points(sents, _read(ctx, "words", []), pieces) if SUBSCRIBE_EDGE_GUARD <= p["t"] <= latest]
    if not points:
        return None, "no sentence end or pause is clear of the first and last 15 s"

    scores = _salience(ctx)
    salient = [p for p in points if p.get("sid") in scores and scores[p["sid"]] >= SUBSCRIBE_SALIENCE_MIN]
    salient = [p for p in salient if p["t"] >= runtime * 0.20]
    if salient:
        start = min(salient, key=lambda p: (p["t"], p.get("sid", -1)))
        base = f"after the first salient sentence (salience {scores[start['sid']]:.2f}) after 20% of the video"
    else:
        target = runtime * 0.30
        after_value = [p for p in points if p["t"] >= runtime * 0.25]
        if not after_value:
            return None, "no sentence end or pause is available at or after 25% of the video"
        start = min(after_value, key=lambda p: (abs(p["t"] - target), p["t"] < target, p["t"]))
        base = "near 30% of the video, snapped to a sentence end or pause"

    blocked = [(float(c["out0"]), float(c["out1"]), c["kind"]) for c in existing]
    for span in (_read(ctx, "broll", {}) or {}).get("spans") or []:
        blocked.append((float(span["out0"]), float(span["out1"]), "B-roll"))
    for o in overlays.load(ctx):
        if o.get("owner") == "broll" or o.get("layer") == "base" or o.get("kind") == "broll":
            blocked.append((float(o["out0"]), float(o["out1"]), "B-roll"))

    def clear(p: dict) -> bool:
        return not any(p["t"] < b and a < p["t"] + SUBSCRIBE_DUR for a, b, _kind in blocked)

    candidates = [p for p in points if p["t"] >= start["t"] - 1e-9]
    chosen = next((p for p in candidates if clear(p)), None)
    if chosen is None:
        return None, f"{base}; no later sentence end or pause avoids B-roll and other graphics"
    moved = chosen["t"] > start["t"] + 1e-9
    reason = f"{base}; moved to the first clear sentence end" if moved else base
    # The decision is the one subscribe cue after the value point. Keep its id tied to that point even when collision
    # avoidance moves the pixels to a later sentence; otherwise adding unrelated B-roll would rename the decision.
    anchor = {"sid": start["sid"]} if "sid" in start else {"t": round(float(start["src"]), 6)}
    return {"t": chosen["t"], "anchor": anchor}, reason


def _cues(ctx: Ctx) -> tuple[list[dict], list[dict]]:
    edl = read_artifact(ctx.w("edl.json"), "edl")
    fps = output_fps(edl)
    runtime = float(edl["runtime"])
    pieces = from_dicts(edl["pieces"], fps)
    style = str(ctx.p("graphics.style", "clean") or "clean")
    hold = float(ctx.p("graphics.hold", 5.0))
    out: list[dict] = []
    skipped: list[dict] = []
    edits = ctx.edits() if (ctx.take / "edits.json").exists() else {}
    overrides = edits.get("graphics") or []

    def add(
        kind: str,
        template: str,
        params: dict,
        t0: float | None,
        why: str,
        anchor: dict | None,
        end_at: float | None = None,
    ) -> bool:
        """Append the cue; False (with the reason in ``skipped``) when it cannot be shown. ``anchor`` is what the cue
        is tied to in take time (``{"sid"}`` with ``k``, the card's ordinal at that sentence in edits.json, ``{"t"}``
        or ``{"end": True}``), kept for the review pack's ids; None when there is nothing to tie it to."""
        if t0 is None:
            skipped.append({"kind": kind, "reason": f"{why}: not in the edit"})
            return False
        ov = _override(overrides, kind, anchor) or {}
        if ov.get("hide"):  # consumed: a hidden link card does not wait for the link's next mention
            skipped.append({"kind": kind, "reason": f"{why}: hidden by edits.json", "t": round(t0, 3)})
            return True
        params = {**params, **(ov.get("params") or {})}
        if "time" in ov:
            t0 = float(ov["time"])
        tdir = resolve(template)
        spec = load_spec(tdir)
        h = spec.get("hold") or {}
        lo, hi = float(h.get("min", 1.0)), float(h.get("max", 30.0))
        dur = min(max(float(ov.get("hold", hold)), lo), hi)
        if kind == "subscribe":
            if t0 < SUBSCRIBE_EDGE_GUARD or t0 + dur > runtime - SUBSCRIBE_EDGE_GUARD:
                skipped.append(
                    {"kind": kind, "reason": f"{why}: time override crosses the first or last 15 s", "t": round(t0, 3)}
                )
                return False
            temporal = [(float(c["out0"]), float(c["out1"])) for c in out]
            temporal += [(float(s["out0"]), float(s["out1"])) for s in ((_read(ctx, "broll", {}) or {}).get("spans") or [])]
            temporal += [
                (float(o["out0"]), float(o["out1"]))
                for o in overlays.load(ctx)
                if o.get("owner") == "broll" or o.get("layer") == "base" or o.get("kind") == "broll"
            ]
            if any(t0 < b and a < t0 + dur for a, b in temporal):
                skipped.append(
                    {"kind": kind, "reason": f"{why}: time override overlaps B-roll or another graphic", "t": round(t0, 3)}
                )
                return False
        anchors = list(spec.get("anchors") or ["bottom-left"])
        if ov.get("place"):
            anchors = [ov["place"], *[a for a in anchors if a != ov["place"]]]
        if end_at is not None:  # an end card ends with the video
            t0 = max(0.0, end_at - dur)
        f0, f1 = round(max(0.0, t0) * fps), min(round((t0 + dur) * fps), round(runtime * fps))
        if (f1 - f0) / fps < lo - 1e-6:
            skipped.append({"kind": kind, "reason": f"{why}: under {lo} s before the end", "t": round(t0, 3)})
            return False
        out.append(
            {
                "kind": kind,
                "template": template,
                "template_dir": str(tdir),
                "params": fill_params(spec, _fit(spec, params)),
                "f0": f0,
                "f1": f1,
                "out0": round(f0 / fps, _NDIGITS),
                "out1": round(f1 / fps, _NDIGITS),
                "size": (float(spec["box"]["w"]), float(spec["box"]["h"])),
                "anchors": anchors,
                "why": why,
                **({"anchor": anchor} if anchor else {}),
            }
        )
        return True

    sents = _read(ctx, "sentences", [])
    lt = ctx.p("graphics.lower_third") or {}
    if lt.get("template") and lt.get("at", "first_sentence") == "first_sentence":
        title = lt.get("title") or ctx.p("brand_values.name") or ""
        starts = [(t, int(s["id"])) for s in sents if (t := to_output(pieces, float(s["t0"]))) is not None]
        first = min(starts, default=None)
        if not title:
            skipped.append({"kind": "lower-third", "reason": "no title (graphics.lower_third.title or brand name)"})
        else:
            add(
                "lower-third",
                lt["template"],
                {"title": title, "subtitle": lt.get("subtitle", "")},
                first[0] if first else None,
                "first sentence",
                {"sid": first[1]} if first else None,
            )

    if ctx.p("graphics.chapter_cards", False):
        plan = (_read(ctx, "plan", {}) or {}).get("chapters") or []
        kept = {int(x) for x in edl.get("kept_sentences") or []}
        for i, ch in enumerate(edl.get("chapters") or [], 1):
            if float(ch["t"]) > 0.5:  # the first chapter opens the video
                add(
                    "chapter-card",
                    f"chapter-card/{style}",
                    {"eyebrow": f"Chapter {i}", "title": ch["title"]},
                    float(ch["t"]),
                    f"chapter {i}",
                    {"sid": psid} if (psid := plan_sentence(ch, plan, kept)) is not None else None,
                )

    links = ctx.p("graphics.links") or {}
    if ctx.p("graphics.link_cards", False) and links:
        ow = words_in_pieces(_read(ctx, "words", []), pieces)
        mentions = sorted((t, phrase) for phrase in links for t in _phrase_times(ow, phrase))
        gap, last, shown = float(ctx.p("graphics.min_gap", 20.0)), None, set()
        for t, phrase in mentions:
            if phrase in shown or (last is not None and t - last < gap):
                continue
            ln = links[phrase] or {}
            params = {"label": ln.get("label") or phrase, "url": _display_url(ln.get("url", ""))}
            src = to_take(pieces, t)
            anchor = {"t": round(src, 6)} if src is not None else None
            if add(
                "link-card", f"link-card/{style}", params, t, f"link {phrase!r}", anchor
            ):  # a skipped mention waits for the next
                shown.add(phrase)
                last = t
        for phrase in links:
            if phrase not in shown:
                said = any(p == phrase for _, p in mentions)
                why = "no mention could be shown (min_gap, end of the video)" if said else "never said in the edit"
                skipped.append({"kind": "link-card", "reason": f"link {phrase!r}: {why}"})

    ec = ctx.p("graphics.end_card") or {}
    if ec.get("template") and ec.get("title"):
        add(
            "end-card",
            ec["template"],
            {"title": ec["title"], "subtitle": ec.get("subtitle", "")},
            runtime,
            "end",
            {"end": True},
            end_at=runtime,
        )

    at_sid: dict[int, int] = {}  # cards per sentence so far, in edits.json order: two cards at one sentence differ
    for o in edits.get("overlays") or []:
        kind = str(o.get("kind") or "lower-third")
        params = dict(o.get("params") or {})
        template = str(params.pop("template", "") or f"{kind}/{style}")
        if "url" in params:
            params["url"] = _display_url(params["url"])
        sid = int(o["sid"])
        k = at_sid.get(sid, 0)
        at_sid[sid] = k + 1
        anchor = {"sid": sid, "k": k}
        add(kind, template, params, _sentence_start(sents, pieces, sid), f"edits.json sentence {sid}", anchor)

    if ctx.p("graphics.subscribe", False) and not any(c["kind"] == "subscribe" for c in out):
        kept = {int(sid) for sid in edl.get("kept_sentences") or []}
        subscribe_sents = [s for s in sents if int(s["id"]) in kept] if "kept_sentences" in edl else sents
        picked, why = _subscribe_cue(ctx, runtime, pieces, subscribe_sents, out)
        if picked is None:
            skipped.append({"kind": "subscribe", "reason": why})
        else:
            add("subscribe", "subscribe/clean", {}, picked["t"], why, picked["anchor"])

    out.sort(key=lambda c: (c["f0"], c["kind"]))
    for i, c in enumerate(out):
        c["id"] = f"gfx-{i:03d}-{c['kind']}"
    return out, skipped


def cues(ctx: Ctx) -> list[dict]:
    """Every graphic cue of the edit (rules, then the edits file), in output order."""
    return _cues(ctx)[0]


# ------------------------------------------------------------------------------------------------- placement
def _overlaps(a: tuple, b: tuple) -> bool:
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def _anchor_box(anchor: str, w: float, h: float) -> tuple[float, float, float, float]:
    vert, _, horiz = anchor.partition("-")
    if anchor == "center":
        vert, horiz = "middle", "center"
    x = {"left": MARGIN_X, "right": 1 - MARGIN_X - w}.get(horiz, (1 - w) / 2)
    y = {"top": MARGIN_Y, "bottom": 1 - MARGIN_Y - h}.get(vert, (1 - h) / 2)
    return (x, y, w, h)


def place(cue: dict, faces: list, overlays: list, W: int, H: int) -> tuple[float, float, float, float] | None:
    """The first of the cue's anchors whose box (its template size, even pixels, inside title-safe margins) overlaps
    no face (padded by ``FACE_PAD``) and no overlay box; None when every anchor is taken. Boxes are ``(x, y, w, h)``
    normalised to the frame."""
    w_px = max(2, round(float(cue["size"][0]) * W / 2) * 2)
    h_px = max(2, round(float(cue["size"][1]) * H / 2) * 2)
    w, h = min(1.0, w_px / W), min(1.0, h_px / H)
    blocked = [(f[0] - FACE_PAD, f[1] - FACE_PAD, f[2] + 2 * FACE_PAD, f[3] + 2 * FACE_PAD) for f in faces]
    blocked += [tuple(o) for o in overlays]
    for a in cue.get("anchors") or ["bottom-left"]:
        x, y, _, _ = _anchor_box(a, w, h)
        x_px, y_px = round(x * W), round(y * H)
        box = (x_px / W, y_px / H, w, h)
        if not any(_overlaps(box, b) for b in blocked):
            return box
    return None


def _faces(ctx: Ctx, pieces: list[Piece], out0: float, out1: float, segs: list | None = None) -> list[tuple]:
    """Face boxes of the main rush shown between output times ``out0`` and ``out1`` (analyze face track); ``segs``,
    the base picture's camera moves, put each box where the moved frame shows it."""
    ana = _read(ctx, "analysis", {})
    rush = (ana.get("rushes") or {}).get("main") or {}
    boxes = []
    for s in rush.get("faces") or []:
        if not s.get("box"):
            continue
        t = to_output(pieces, float(s["t"]))
        if t is None or not out0 - 0.5 <= t <= out1 + 0.5:
            continue
        box = [float(v) for v in s["box"]]
        if segs:
            p = next((p for p in pieces if p.src0 <= float(s["t"]) < p.src1), None)
            if p is not None:
                rate = p.frames / max(1e-9, p.out1 - p.out0)
                box = moved_box(box, segs, p.f0 + int(round((float(s["t"]) - p.src0) * rate)))
                if box is None:
                    continue
        boxes.append(tuple(box))
    return boxes


# ------------------------------------------------------------------------------------------------- the stage
_PRIOR_OVERLAY_OWNERS = frozenset({"broll", "cards", "camoverlay"})


def _overlay_files(ctx: Ctx) -> list[Path]:
    """Overlay manifests produced before graphics; later stale manifests must not affect its key."""
    return [f for f in overlays.files(ctx) if f.stem in _PRIOR_OVERLAY_OWNERS]


def _overlay_boxes(ctx: Ctx, out0: float, out1: float) -> list[tuple]:
    """Overlay boxes produced before graphics; later stale manifests must not move cards."""
    return overlays.boxes_between(ctx, out0, out1, owners=_PRIOR_OVERLAY_OWNERS)


def _inputs(ctx: Ctx) -> list[Path]:
    names = ("edl", "words", "sentences", "analysis", "ingest", "plan", "salience", "broll")
    tpl = sorted(p for p in BUILTIN_DIR.rglob("*") if p.is_file()) + sorted(p for p in FONTS_DIR.iterdir() if p.is_file())
    others = _overlay_files(ctx)
    fd = ctx.p("brand_values.font_dir")
    brand_fonts = sorted(p for p in Path(fd).iterdir() if p.is_file()) if fd and Path(fd).is_dir() else []
    edits = [ctx.take / TAKE_EDITS.removeprefix("<take>/")]
    return [ctx.w(f"{n}.json") for n in names] + [ctx.w("qa-heal.json")] + moves_input(ctx) + edits + others + tpl + brand_fonts


def _trim_clip(clip: Path, head: int, tail: int, frames: int) -> int:
    """Remove QA-proven blank edge frames while preserving the alpha clip."""
    end = frames - tail
    if head < 0 or tail < 0 or end <= head:
        return 0
    tmp = clip.with_name(f"{clip.stem}.trim.mov")
    run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            clip,
            "-vf",
            f"trim=start_frame={head}:end_frame={end},setpts=PTS-STARTPTS",
            "-an",
            "-c:v",
            "prores_ks",
            "-profile:v",
            "4444",
            "-pix_fmt",
            "yuva444p10le",
            tmp,
        ]
    )
    tmp.replace(clip)
    return end - head


def _extra_for(c: dict, extra: dict) -> dict:
    """``extra`` for one cue: the brand accent is dropped (the template's own kept) when the template paints text in the
    accent and the brand accent reads under the lint's contrast against the template's surface."""
    accent = (extra.get("colors") or {}).get("accent")
    if not accent:
        return extra
    tdir = Path(c["template_dir"])
    if not accent_is_text((tdir / "index.html").read_text()):
        return extra
    surface = (load_spec(tdir).get("colors") or {}).get("surface", "")
    worst = surface_contrast(accent, surface)
    if worst is not None and worst >= MIN_CONTRAST:
        return extra
    log(
        f"graphics: {c['id']}: brand accent {accent} is too faint as text on {c['template']} ({worst or 0:.2f}); template accent kept"
    )
    return {k: v for k, v in extra.items() if k != "colors"}


def _record(ctx: Ctx, doc: dict) -> None:
    write_artifact(ctx.w("graphics.json"), "graphics", doc)


@stage(
    "graphics",
    reads=["graphics", "brand_values", "render.width", "render.height"],
    inputs=_inputs,
    outputs=["work/graphics.json"],
    engine="graphics",
    tool="ffmpeg",
    needs=[
        *(f"work/{n}.json" for n in ("edl", "words", "sentences", "analysis", "ingest", "plan", "salience", "broll", "moves")),
        "work/qa-heal.json",
        *(f"work/overlays/{o}.json" for o in sorted(_PRIOR_OVERLAY_OWNERS)),  # only the earlier owners (not chapterstrip)
    ],
    writes=["work/graphics/**", "work/overlays/graphics.json"],
)
def graphics(ctx: Ctx) -> None:
    """Designed cards (lower third, link, chapter, end) as alpha clips placed clear of the face and other overlays."""
    gdir = ctx.w(DIR)
    if not ctx.p("graphics.enabled", False):
        shutil.rmtree(gdir, ignore_errors=True)
        _record(ctx, {"engine": None, "reason": "graphics.enabled = false", "cues": [], "skipped": []})
        log("graphics: disabled (graphics.enabled = false)")
        return
    edl = read_artifact(ctx.w("edl.json"), "edl")
    fps = output_fps(edl)
    pieces = from_dicts(edl["pieces"], fps)
    W, H = int(ctx.p("render.width")), int(ctx.p("render.height"))
    todo, skipped = _cues(ctx)
    shutil.rmtree(gdir, ignore_errors=True)
    if not todo:
        _record(ctx, {"engine": None, "reason": "no cues", "cues": [], "skipped": skipped})
        log(f"graphics: no cues ({len(skipped)} skipped)")
        return
    for tdir in sorted({c["template_dir"] for c in todo}):
        errs = lint_template(Path(tdir))
        if errs:
            raise StageFailed(
                f"template {tdir} fails the lint: {'; '.join(errs[:5])}", kind="gate_failed", fix="fix the template"
            )
    try:
        eng = ctx.engines.select("graphics")
    except EngineError as e:
        choice = ctx.p("graphics.engine", "auto") or "auto"
        st = tools.hyperframes_status()
        if e.kind != "unavailable" or st["ok"] or choice not in ("auto", "hyperframes", "graphics/hyperframes"):
            raise  # another engine's problem: its own error, not HyperFrames'

        g = tools.graphics_status(st)  # HyperFrames not ready (Node too old, not installed): loud, never silent
        msg = f"graphics: off, {g['reason']}; {len(todo)} card(s) not drawn"
        log(f"WARNING: {msg}; run: {g['fix']}")
        ctx.events.notice("warning", msg, fix=g["fix"])
        skipped += [{"kind": c["kind"], "reason": f"{c['why']}: {g['reason']}", "t": c["out0"]} for c in todo]
        _record(ctx, {"engine": None, "reason": msg, "cues": [], "skipped": skipped})
        return
    brand = ctx.profile.section("brand_values")
    extra: dict[str, Any] = {"scale": H / 1080}
    if brand.get("accent_color"):
        extra["colors"] = {"accent": brand["accent_color"]}
    if brand.get("font") and brand.get("font_dir"):
        extra |= {"font_family": brand["font"], "font_dir": str(brand["font_dir"])}
    gdir.mkdir(parents=True, exist_ok=True)
    segs = load_segments(ctx)  # cards keep clear of the face where the camera moves put it
    heal = json.loads(ctx.w("qa-heal.json").read_text()).get("overlays", {}) if ctx.w("qa-heal.json").exists() else {}
    done = []
    for c in todo:
        fix = heal.get(c["id"]) or {}
        if fix.get("drop"):
            skipped.append({"kind": c["kind"], "reason": f"{c['why']}: QA removed a blank cue", "t": c["out0"]})
            continue
        others = _overlay_boxes(ctx, c["out0"], c["out1"])
        box = place(c, _faces(ctx, pieces, c["out0"], c["out1"], segs), others, W, H)
        if box is None:
            skipped.append({"kind": c["kind"], "reason": f"{c['why']}: no anchor clear of the face and overlays", "t": c["out0"]})
            continue
        n = c["f1"] - c["f0"]
        req = GraphicsReq(
            Path(c["template_dir"]), {**c["params"], **_extra_for(c, extra)}, n / fps, fps, round(box[2] * W), round(box[3] * H)
        )
        res, _backend, scratch = eng.attempt(req, ctx)
        clip = gdir / f"{c['id']}.mov"
        shutil.copyfile(res.clip, clip)
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
        got = count_frames(clip)
        if got != n:
            raise StageFailed(f"{clip.name}: {got} frames, the cue needs {n}", kind="gate_failed", fix="report the engine bug")
        head, tail = int(fix.get("head_frames", 0)), int(fix.get("tail_frames", 0))
        if head or tail:
            trimmed = _trim_clip(clip, head, tail, n)
            if trimmed <= 0:
                clip.unlink(missing_ok=True)
                skipped.append({"kind": c["kind"], "reason": f"{c['why']}: QA found no non-blank frames", "t": c["out0"]})
                continue
            got = count_frames(clip)
            if got != trimmed:
                raise StageFailed(
                    f"{clip.name}: QA trim made {got} frames, expected {trimmed}",
                    kind="gate_failed",
                    fix="report the ffmpeg trim bug",
                )
            c["f0"], c["f1"] = c["f0"] + head, c["f1"] - tail
            c["out0"], c["out1"] = round(c["f0"] / fps, _NDIGITS), round(c["f1"] / fps, _NDIGITS)
            n = trimmed
        overlays.register(ctx, c["id"], "graphic", c["out0"], c["out1"], box, clip, Z)
        bx = {"x": box[0], "y": box[1], "w": box[2], "h": box[3]}
        keep = ("id", "kind", "template", "params", "f0", "f1", "out0", "out1", "anchor")
        done.append(
            {
                **{k: c[k] for k in keep if k in c},
                "reason": c["why"],
                "frames": n,
                "box": bx,
                "clip": str(clip),
                **({"auto_trim": {"head_frames": head, "tail_frames": tail}} if head or tail else {}),
            }
        )
        log(f"graphics: {c['id']} {c['out0']:.2f}-{c['out1']:.2f}s at ({box[0]:.2f}, {box[1]:.2f})")
    _record(ctx, {"engine": eng.manifest.id, "reason": None, "cues": done, "skipped": skipped})
    log(f"graphics: {len(done)} placed, {len(skipped)} skipped")
