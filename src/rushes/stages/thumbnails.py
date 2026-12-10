"""thumbnails: real frames, real cut-outs, HTML templates, a feed-size scorecard (DESIGN 10.17, ADR 0010).

1. **Pick** (`rushes.thumbs.pick`): frames inside the kept pieces with eye contact relative to the take's median pose,
   a good face size and sharpness, from the analyze stage's face track; frames inside a redaction window
   (``work/redact.json``, when present) are never candidates. With no face in the take, sharp, well-exposed frames.
2. **Cut out** (`rushes.thumbs.cutout`): the subject of each picked frame through the ``matte`` port on one still,
   when the frame has a face and a matte engine can run; otherwise the candidate is a text layout (the reason is
   recorded).
3. **Compose** (`rushes.thumbs.layout`) one candidate per template in ``thumbnails.templates`` (different templates
   for different candidates), rendered by the ``thumbnails`` port (``thumbnails.engine``: HyperFrames still, else
   Pillow) with a mask pass that locates every glyph.
4. **Score** (`rushes.thumbs.score`) at full size and at 320 px; candidates are ranked (passing first, then score) and
   written as ``out/thumbnail_1.jpg`` (the best) ... with ``out/thumbnails.json``. Faces are never generated,
   restored, relit or upscaled.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

from .. import redact
from ..artifacts import read_artifact, write_artifact
from ..contract import RushesError
from ..engines.ports import BoundEngine
from ..engines.thumbnail_render import ThumbReq, font_file
from ..models import degraded
from ..phrases import NEUTRAL_TITLE
from ..pipeline import TAKE_EDITS, Ctx, stage
from ..templates import BUILTIN_DIR, FONTS_DIR, load_spec, resolve
from ..templates.lint import lint_template
from ..thumbs.cutout import cutout
from ..thumbs.layout import build, decode_words, occlusion, public_words
from ..thumbs.pick import pick_frames
from ..thumbs.score import FEED_W, plain, scorecard
from ..util import log, run

DIR = "thumbs"
FACE_NEAR_S = 0.6  # a pick uses the face track sample at most this far away


MATTE_FP = "thumbs_matte.fp"  # the cut-out's matte engine fingerprint, as a key input (see `_matte_fp_file`)


def _cutout_local_gap(ctx: Ctx) -> str:
    """Why this machine cannot cut out a subject itself with the profile's matte engine (BiRefNet without onnxruntime
    or without its model), or "" when it can (or the engine is not BiRefNet: its own probe decides)."""
    choice = ctx.p("matte.engine", "auto") or "auto"
    if choice not in ("auto", "birefnet", "matte/birefnet"):
        return ""
    from ..engines.matte_birefnet import unavailable_reason  # noqa: PLC0415

    return unavailable_reason(str(ctx.p("matte.params.model", "auto") or "auto"), "cpu")


def _cutout_matte(ctx: Ctx) -> BoundEngine:
    """The matte engine for the cut-out. With ``matte.enabled = false`` the profile never asked for matting, so a
    remote worker is consulted only when it helps: when this machine cannot run the cut-out itself (`_cutout_local_gap`:
    BiRefNet's runtime or model missing), the profile's remote settings apply; otherwise one still per candidate is
    cheap here (``hardware.remote`` off for this selection). With matte on, the profile's own remote settings apply,
    as for the matte stage."""
    helps = ctx.p("matte.enabled", False) or bool(_cutout_local_gap(ctx))
    return ctx.engines.select("matte", remote=None if helps else "off")


def _cutout_missing(ctx: Ctx, matte: BoundEngine) -> str | None:
    """The model id the cut-out's local BiRefNet run needs and does not have (a download fixes it), else None."""
    if matte.manifest.id != "matte/birefnet":
        return None
    from ..engines.matte_birefnet import missing_model  # noqa: PLC0415

    local = next((b for b in matte.backends if not b.startswith("remote:")), "cpu")
    return missing_model(str(matte.params(ctx, local, record=False).get("model") or "auto"), local)


def _cutout_engine(ctx: Ctx) -> tuple[BoundEngine | None, str | None]:
    """``(matte engine, None)`` for the cut-out, or ``(None, reason)``. A configured worker that offers the engine
    goes first (`_cutout_matte`). When the work stays here and BiRefNet's model is missing, `models.degraded` fetches
    it (``models.auto_fetch_core``) or warns once with the fix and a ``notice`` event, and the cut-out is skipped."""
    try:
        matte = _cutout_matte(ctx)
    except RushesError as e:
        return None, f"no matte engine: {e.message}"
    if matte.backend.startswith("remote:"):
        return matte, None
    mid = _cutout_missing(ctx, matte)
    if mid and not degraded(ctx, [mid], "thumbnails: no subject cut-out (text layouts only)"):
        return None, f"model {mid} is not downloaded"
    return matte, None


def _cutout_unused(ctx: Ctx) -> str | None:
    """Why no cut-out can run for this take (no face in the selected presenter rush's analysis track), else None. Read
    leniently: an analysis that cannot be read counts as possibly having a face."""
    f = ctx.w("analysis.json")
    try:
        rushes = json.loads(f.read_text()).get("rushes") or {}
    except (OSError, ValueError, AttributeError):
        return None if f.exists() else "no analysis"
    source = str(ctx.p("thumbnails.presenter_source", "auto") or "auto")
    roles = ("cam", "main") if source in ("auto", "cam") else ("main",)
    return (
        None
        if any(s.get("box") for role in roles for s in (rushes.get(role) or {}).get("faces") or [] if isinstance(s, dict))
        else "no face in the take"
    )


def _matte_fp_file(ctx: Ctx) -> Path:
    """``work/thumbs_matte.fp`` (one text line, not an artifact): the fingerprint of the matte engine the cut-out
    would use (id, version, weights, backend class) and the params its resolver changed (the concrete model behind
    ``"auto"``). The stage key holds one engine family's fingerprint (``thumbnails``); the cut-out is a second engine,
    so its fingerprint enters the key as this small input file, rewritten only when it changes. When no cut-out can
    run (no face in the take) no matte engine is selected at all."""
    why = _cutout_unused(ctx)
    if why:
        body = f"matte unused: {why}\n"
    else:
        try:
            bound = _cutout_matte(ctx)
            changed = bound.resolved_changes(ctx)
            body = f"matte {bound.fingerprint()} {json.dumps(changed, sort_keys=True)}\n"
        except RushesError as e:
            body = f"matte unavailable:{e.kind}\n"
    f = ctx.w(MATTE_FP)
    if not f.is_file() or f.read_text() != body:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(body)
    return f


def _inputs(ctx: Ctx) -> list[Path]:
    names = ("edl", "ingest", "analysis", "thumb_text", "redact", "words")
    tpl = sorted(p for p in (BUILTIN_DIR / "thumbnail").rglob("*") if p.is_file())
    tpl += sorted(p for p in (BUILTIN_DIR / "_runtime").iterdir() if p.is_file())
    tpl += sorted(p for p in FONTS_DIR.iterdir() if p.is_file())
    fd = ctx.p("brand_values.font_dir")
    tpl += sorted(p for p in Path(fd).iterdir() if p.is_file()) if fd and Path(fd).is_dir() else []
    extra = [_matte_fp_file(ctx)] if int(ctx.p("thumbnails.count", 0) or 0) > 0 else []
    return [ctx.w(f"{n}.json") for n in names] + [ctx.o("meta.json"), ctx.take / TAKE_EDITS.removeprefix("<take>/")] + tpl + extra


# ------------------------------------------------------------------------------------------------- which times
def _out_windows_to_src(pieces: list[dict], t0: float, t1: float) -> list[tuple[float, float]]:
    """Output seconds [t0, t1) -> source (take) second windows, through the EDL pieces."""
    out, at = [], 0.0
    for p in pieces:
        o0 = float(p.get("out0", at))
        o1 = float(p.get("out1", o0 + p["src1"] - p["src0"]))
        at = o1
        a, b = max(t0, o0), min(t1, o1)
        if b > a:
            out.append((p["src0"] + a - o0, p["src0"] + b - o0))
    return out


def redaction_windows(ctx: Ctx, pieces: list[dict]) -> list[tuple[float, float]]:
    """Take-time windows that show something redacted: the boxes of ``work/redact.json`` (``rushes.redact/1``, output
    seconds, `rushes.redact.load`; none when the file is missing) mapped back through the EDL pieces.

    Deliberately over-excludes: a box carries the rush it was found on, but the window is applied to every rush's
    frames at that time (a secret on the screen recording also keeps the camera frame of that moment out)."""
    out: list[tuple[float, float]] = []
    for b in redact.load(ctx):
        out += _out_windows_to_src(pieces, float(b["t0"]), float(b["t1"]))
    return out


def usable(t: float, pieces: list[dict], redacted: list[tuple[float, float]], margin: float = 0.2) -> bool:
    kept = any(p["src0"] + margin <= t <= p["src1"] - margin for p in pieces)
    return kept and not any(a - margin <= t <= b + margin for a, b in redacted)


def candidate_analysis(ctx: Ctx, edl: dict, ing: dict, redacted: list[tuple[float, float]], role: str = "main") -> dict:
    """One rush's analysis limited to usable times (kept, not redacted); a 1 s grid when there is no analysis."""
    ana = read_artifact(ctx.w("analysis.json"), "analysis") if ctx.w("analysis.json").exists() else {}
    main = dict(((ana.get("rushes") or {}).get(role)) or {})
    off = float((ing.get("offsets") or {}).get(role, main.get("offset", 0.0)) or 0.0)
    pieces = edl["pieces"]
    if not main:
        grid = [{"t": round(t, 3), "value": 0.0} for p in pieces for t in np.arange(p["src0"] + 0.5, p["src1"], 1.0)]
        main = {"rush": Path(ing[role]).name, "offset": off, "faces": [], "activity": grid, "face_reason": "no analysis"}
    main["faces"] = [s for s in main.get("faces") or [] if usable(float(s["t"]), pieces, redacted)]
    main["activity"] = [a for a in main.get("activity") or [] if usable(float(a["t"]), pieces, redacted)]
    return {"fps": ana.get("fps", 1.0), "rushes": {role: main}}


def presenter_role(ctx: Ctx, ing: dict, ana: dict) -> str:
    """The rush that supplies the cut-out. Auto uses cam when main has no face; an explicit cam request falls back."""
    source = str(ctx.p("thumbnails.presenter_source", "auto") or "auto")
    main = (ana.get("rushes") or {}).get("main") or {}
    cam = (ana.get("rushes") or {}).get("cam") or {}
    main_ok = any(s.get("box") for s in main.get("faces") or [])
    cam_ok = bool(ing.get("cam")) and any(s.get("box") for s in cam.get("faces") or [])
    return "cam" if cam_ok and (source == "cam" or (source == "auto" and not main_ok)) else "main"


def context_frames(analysis: dict, rush: Path, n: int, words: list[dict] | None = None) -> list[float]:
    """Salient screen times: highest analyzed activity first, spaced out; quality picker as the static-screen fallback."""
    main = (analysis.get("rushes") or {}).get("main") or {}
    off = float(main.get("offset") or 0.0)
    ranked = sorted(main.get("activity") or [], key=lambda a: (-float(a.get("value") or 0.0), float(a["t"])))
    picks: list[float] = []
    for a in ranked:
        t = round(float(a["t"]) + off, 3)
        if all(abs(t - old) >= 2.0 for old in picks):
            picks.append(t)
        if len(picks) >= n:
            break
    return picks or pick_frames(analysis, rush, n, words=words)


def subject_on_frame(subject: Image.Image, face: list[float], size: tuple[int, int]) -> tuple[Image.Image, list[float]]:
    """Put a camera cut-out and its face box on a screen-sized transparent canvas, preserving the camera aspect."""
    sw, sh = subject.size
    W, H = size
    scale = max(W / sw, H / sh)
    nw, nh = max(1, round(sw * scale)), max(1, round(sh * scale))
    ox, oy = (W - nw) // 2, (H - nh) // 2
    resized = subject.convert("RGBA").resize((nw, nh), Image.LANCZOS)
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    canvas.alpha_composite(resized, (ox, oy))
    box = [face[0] * scale + ox, face[1] * scale + oy, face[2] * scale, face[3] * scale]
    return canvas, box


def _face_at(track: list[dict], take_t: float) -> list[float] | None:
    near = [s for s in track if s.get("box") and abs(float(s["t"]) - take_t) <= FACE_NEAR_S]
    return min(near, key=lambda s: abs(float(s["t"]) - take_t))["box"] if near else None


def _text(ctx: Ctx, T: dict) -> str:
    text = str(T["text"])
    ed = (ctx.edits().get("thumbnail") or {}) if (ctx.take / "edits.json").exists() else {}
    if ed.get("text"):
        text = str(ed["text"])
    elif text == "auto":
        tt = read_artifact(ctx.w("thumb_text.json"), "thumb_text") if ctx.w("thumb_text.json").exists() else []
        if tt:
            text = tt[0]
        else:  # no text from package: the title, if short enough to read at feed size (never the neutral title)
            meta = read_artifact(ctx.o("meta.json"), "meta") if ctx.o("meta.json").exists() else {}
            title = (meta.get("snippet") or {}).get("title", "")
            text = title if len(title.split()) <= int(T["max_words"]) and title != NEUTRAL_TITLE else ""
    return " ".join(text.split()[: int(T["max_words"])])


def assign_frames(specs: list[dict], picks: list[float], track: list[dict], off: float) -> list[float | None]:
    """The frame (rush time) of each candidate. Text-behind templates (``layout.depth = behind``) take the pick with
    the most headroom (the highest face-box top in the frame, so the crown has room for the tucked words); the others
    take the remaining picks in rank order. Picks are reused only when there are fewer picks than candidates."""
    if not picks:
        return [None] * len(specs)

    def headroom(t: float) -> float:
        box = _face_at(track, t - off)
        return float(box[1]) if box else -1.0

    out: list[float | None] = [None] * len(specs)
    free = list(picks)
    for i, sp in enumerate(specs):
        if (sp.get("layout") or {}).get("depth") == "behind":
            pool = free or list(picks)
            best = max(pool, key=headroom)
            out[i] = best
            if best in free:
                free.remove(best)
    for i in range(len(specs)):
        if out[i] is None:
            out[i] = free.pop(0) if free else picks[i % len(picks)]
    return out


def _grab(src: str, t: float, dst: Path) -> Path:
    run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-ss", f"{max(0.0, t):.3f}", "-i", src, "-frames:v", "1", str(dst)])
    return dst


# ------------------------------------------------------------------------------------------------- the stage
@stage(
    "thumbnails",
    reads=[
        "thumbnails",
        "brand_values",
        "matte.enabled",  # the cut-out's engine: not matte.refine, which the cut-out never uses
        "matte.engine",
        "matte.params",
        "plugins.allow",
        "hardware.accel",
        "hardware.remote",
        "hardware.remote_families",
        "models.auto_fetch_core",
    ],
    inputs=_inputs,
    outputs=["out/thumbnails.json"],
    tool="ffmpeg",
    engine="thumbnails",
    needs=[
        *(f"work/{n}.json" for n in ("edl", "ingest", "analysis", "thumb_text", "redact", "words")),
        "out/meta.json",
    ],
    writes=["work/thumbs/**", f"work/{MATTE_FP}", "out/thumbnail_*.jpg"],
)
def thumbnails(ctx: Ctx) -> None:
    """Real frames, real cut-outs, HTML templates; every candidate scored at feed size and ranked."""
    T = ctx.profile.section("thumbnails")
    n = int(T["count"])
    work = ctx.w(DIR)
    shutil.rmtree(work, ignore_errors=True)
    for old in ctx.o("thumbnails.json").parent.glob("thumbnail_*.jpg"):
        old.unlink()
    if n <= 0:
        write_artifact(ctx.o("thumbnails.json"), "thumbnails", [])
        return
    work.mkdir(parents=True)
    W, H = int(T["width"]), int(T["height"])
    edl, ing = read_artifact(ctx.w("edl.json"), "edl"), read_artifact(ctx.w("ingest.json"), "ingest")
    redacted = redaction_windows(ctx, edl["pieces"])
    raw_ana = read_artifact(ctx.w("analysis.json"), "analysis") if ctx.w("analysis.json").exists() else {}
    role = presenter_role(ctx, ing, raw_ana)
    ana = candidate_analysis(ctx, edl, ing, redacted, role)
    presenter = ana["rushes"][role]
    off = float(presenter.get("offset") or 0.0)
    rush = Path(ing[role])
    context_ana = candidate_analysis(ctx, edl, ing, redacted, "main")
    context_rush = Path(ing["main"])
    words = read_artifact(ctx.w("words.json"), "words") if ctx.w("words.json").exists() else None
    picks = pick_frames(ana, rush, n, words=words)
    backgrounds = context_frames(context_ana, context_rush, n, words=words)
    ed = (ctx.edits().get("thumbnail") or {}) if (ctx.take / "edits.json").exists() else {}
    if ed.get("frame") is not None and usable(float(ed["frame"]), edl["pieces"], redacted):
        picks = [float(ed["frame"]) + off, *[p for p in picks if abs(p - float(ed["frame"]) - off) > 0.5]][:n]
    no_frame_reason = None
    if not picks:
        no_frame_reason = "every candidate frame is inside a redaction window" if redacted else "no usable frame"
        log(f"thumbnails: {no_frame_reason}; text layouts on a plain surface")
    text = _text(ctx, T)
    B = ctx.profile.section("brand_values")
    family, fdir = str(B.get("font") or ""), str(B.get("font_dir") or "")
    font = font_file(family, fdir)
    accent = B.get("accent_color") or None
    names = list(T["templates"])
    if not names:
        raise RushesError("profile_invalid", "thumbnails.templates is empty", fix='e.g. ["thumbnail/split"]')
    tdirs = []
    for name in names:
        d = resolve(name)
        errs = lint_template(d)
        if errs:
            raise RushesError("stage_failed", f"template {name} fails the lint: {errs[0]}", fix="fix the template")
        tdirs.append((name, d, load_spec(d)))
    engine = ctx.engines.select("thumbnails")
    face_track = [s for s in presenter.get("faces") or [] if s.get("box")]
    matte, matte_reason = None, None
    if face_track and picks:
        matte, matte_reason = _cutout_engine(ctx)
    base_reason = presenter.get("face_reason") or ("no face in the kept footage" if not face_track else None)
    cuts: dict[float, tuple[Path, dict] | None] = {}
    cards = []
    order = assign_frames([tdirs[i % len(tdirs)][2] for i in range(n)], picks, face_track, off)
    context_order = [backgrounds[i % len(backgrounds)] if backgrounds else None for i in range(n)]
    for i in range(n):
        name, tdir, spec = tdirs[i % len(tdirs)]
        t, context_t = order[i], context_order[i]
        cdir = work / f"cand_{i + 1}"
        frame_img, subject, face_px, cut_info, reason = None, None, None, None, no_frame_reason or base_reason
        if t is not None:
            fpath = _grab(str(rush), t, work / f"{role}_{t:.3f}.png")
            bg_path = _grab(str(context_rush), context_t, work / f"main_{context_t:.3f}.png") if context_t is not None else fpath
            frame_img = Image.open(bg_path).convert("RGB")
            if role == "cam":
                frame_img = ImageEnhance.Brightness(frame_img).enhance(0.72)
            subject_frame = Image.open(fpath).convert("RGB")
            fw, fh = subject_frame.size
            box = _face_at(face_track, t - off)
            if box is not None:
                face_px = [box[0] * fw, box[1] * fh, box[2] * fw, box[3] * fh]
                if matte is None:
                    reason = matte_reason or "no matte engine"
                else:
                    if t not in cuts:
                        try:
                            cuts[t] = cutout(fpath, matte)
                        except RushesError as e:
                            cuts[t] = None
                            log(f"thumbnails: cut-out at {t:.2f} s failed: {e.message}")
                            mid = _cutout_missing(ctx, matte)  # the worker fell back here, where the model is missing
                            if mid:
                                degraded(ctx, [mid], "thumbnails: no subject cut-out (text layouts only)")
                    got = cuts[t]
                    if got is None or got[1].get("reason"):
                        reason = (got[1].get("reason") if got else None) or "the cut-out failed"
                    else:
                        subject = Image.open(got[0])
                        cut_info = {k: v for k, v in got[1].items() if k != "file"} | {"file": str(got[0])}
                        if got[1].get("face"):
                            face_px = got[1]["face"]
                        if role != "main" or subject.size != frame_img.size:
                            subject, face_px = subject_on_frame(subject, face_px, frame_img.size)
                        reason = None
            elif not reason:
                reason = "no face at this frame"
        face_max = float(T["face_range"][1])
        scene, assets = build(spec, frame_img, subject, face_px, text, cdir, W, H, font=font, accent=accent, face_max=face_max)
        if scene["reasons"].get("layout"):
            reason = scene["reasons"]["layout"]
        res = engine.run(ThumbReq(tdir, scene, assets, W, H, family, fdir), ctx)
        words = decode_words(res.mask, scene)
        png = cdir / "thumb.png"
        shutil.copyfile(res.png, png)
        shutil.rmtree(Path(res.png).parent, ignore_errors=True)
        spec_s = {"text": text, "max_words": T["max_words"], "min_contrast": T["min_contrast"], "face_range": T["face_range"]}
        card = scorecard(png, words, spec_s | {"face_box": scene["face_box"]})
        sub_a = np.asarray(Image.open(assets["subject.png"]))[..., 3] / 255.0 if scene.get("subject") else None
        occ = occlusion(words, sub_a) if scene["depth"] == "behind" else scene["occlusion"]
        if occ["max_letter_hidden"] > 0.30 or occ["first_letter_hidden"] > 0:
            card["pass"] = False
            card["fails"].append("occlusion")
        feed = cdir / "feed_320.jpg"
        im = Image.open(png)
        im.resize((FEED_W, round(H * FEED_W / W)), Image.LANCZOS).save(feed, quality=92)
        card.update(
            template=name,
            layout=scene["layout"],
            depth=scene["depth"],
            depth_reason=scene["reasons"].get("depth"),
            occlusion=occ,
            engine=engine.manifest.id,
            text=text,
            source_t=round(t, 3) if t is not None else None,
            context_t=round(context_t, 3) if context_t is not None else None,
            subject_role=role if scene["layout"] == "subject" else None,
            cutout=cut_info,
            face_reason=reason if scene["layout"] == "text" else None,
            callout=scene.get("callout"),
            word_boxes=public_words(words),
            _png=str(png),
            _feed=str(feed),
        )
        cards.append(card)
    cards.sort(key=lambda c: (c["pass"], c["score"]), reverse=True)
    for k, c in enumerate(cards, 1):
        dst = ctx.o(f"thumbnail_{k}.jpg")
        Image.open(c.pop("_png")).convert("RGB").save(dst, quality=92)
        feed = ctx.w(DIR) / f"thumbnail_{k}_320.jpg"
        shutil.move(c.pop("_feed"), feed)
        c["file"], c["feed"] = str(dst), str(feed)
        ctx.events.preview(dst)
    write_artifact(ctx.o("thumbnails.json"), "thumbnails", plain(cards))
    passed = sum(c["pass"] for c in cards)
    log(
        f"thumbnails: {len(cards)} candidates ({passed} pass), engine {engine.manifest.id}" + (f", text '{text}'" if text else "")
    )
