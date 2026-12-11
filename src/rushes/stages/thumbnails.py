"""thumbnails: real frames, real cut-outs, HTML templates, a feed-size scorecard (DESIGN 10.17, ADR 0010).

1. **Pick** (`rushes.thumbs.pick`): flattering, distinct expressions across the whole presenter rush, scored for
   eye contact, open eyes, a resting mouth, sharpness, exposure, motion clarity and transcript pauses. Redacted
   moments are never candidates.
2. **Cut out** (`rushes.thumbs.cutout`): the subject of each picked frame through the ``matte`` port on one still,
   when the frame has a face and a matte engine can run; otherwise the candidate is a text layout (the reason is
   recorded).
3. **Compose** (`rushes.thumbs.layout`) three different concepts, all with real screen context: a dimmed card/grid,
   a 2--3x chrome-free detail with a marker, and a transcript-backed reaction/stat. Text is depth-layered with the
   real cut-out, whose full face stays inside the canvas with margin.
4. **Gate** (`rushes.thumbs.score`) face size, chrome, unique copy, OCR at 320/168 px, local contrast and pHash
   distance; a failing concept retries the next frame/crop/copy and records every attempt in ``thumbnails.json``.
   Faces are never generated or restored.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from .. import redact
from ..artifacts import read_artifact, write_artifact
from ..contract import RushesError
from ..engines.ports import BoundEngine
from ..engines.thumbnail_render import ThumbReq, font_file
from ..models import degraded
from ..pipeline import TAKE_EDITS, Ctx, stage
from ..templates import BUILTIN_DIR, FONTS_DIR, load_spec, resolve
from ..templates.lint import lint_template
from ..thumbs.context import salient_crop, screen_backdrop, tesseract_available
from ..thumbs.cutout import cutout
from ..thumbs.layout import build, decode_words, occlusion, public_words
from ..thumbs.pick import pick_frame_scores, pick_frames
from ..thumbs.score import FEED_W, hash_distance, layout_distance, layout_signature, perceptual_hash, plain, scorecard
from ..timeline import video_offset_s
from ..util import log, run

DIR = "thumbs"
FACE_NEAR_S = 0.6  # a pick uses the face track sample at most this far away
NUMBER = re.compile(r"^(?:[$€£]?\d[\d,.]*(?:%|x)?|zero|one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand)$", re.I)


MATTE_FP = "thumbs_matte.fp"  # the cut-out's matte engine fingerprint, as a key input (see `_matte_fp_file`)


def _cutout_matte(ctx: Ctx) -> BoundEngine:
    """Best configured matte engine for a portrait still, including a configured remote BiRefNet worker."""
    return ctx.engines.select("matte", remote=None)


def _worker_models(matte: BoundEngine) -> set[str]:
    """Registry model ids the selected worker advertises for this matte engine (empty for local/older workers)."""
    client = getattr(matte.engine, "client", None)
    if client is None:
        return set()
    try:
        info = (client.health_or_known().get("engines") or {}).get(matte.manifest.id) or {}
    except (AttributeError, RushesError):
        return set()
    return {str(x) for x in info.get("models") or []}


def _quality_matte_model(matte: BoundEngine, backend: str) -> str | None:
    """Best BiRefNet still model: HR when the worker advertises it, portrait everywhere else."""
    if matte.manifest.id != "matte/birefnet":
        return None
    if backend.startswith("remote:") and "birefnet-hr-matting" in _worker_models(matte):
        return "hr-matting"
    return "portrait"


def _thumbnail_matte_params(ctx: Ctx, matte: BoundEngine) -> dict[str, dict]:
    """Resolved engine params per backend, upgraded from video-auto to the quality still model."""
    out = {}
    for backend in matte.backends:
        params = matte.params(ctx, backend)
        model = _quality_matte_model(matte, backend)
        out[backend] = {**params, **({"model": model} if model else {})}
    if matte.local is not None:
        for backend in matte.local.backends:
            params = matte.local.params(ctx, backend)
            model = _quality_matte_model(matte.local, backend)
            out[backend] = {**params, **({"model": model} if model else {})}
    return out


def _cutout_missing(ctx: Ctx, matte: BoundEngine, model: str | None = None) -> str | None:
    """The model id the cut-out's local BiRefNet run needs and does not have (a download fixes it), else None."""
    if matte.manifest.id != "matte/birefnet":
        return None
    from ..engines.matte_birefnet import missing_model  # noqa: PLC0415

    local = next((b for b in matte.backends if not b.startswith("remote:")), "cpu")
    chosen = model or str(matte.params(ctx, local, record=False).get("model") or "auto")
    return missing_model(chosen, local)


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
    mid = _cutout_missing(ctx, matte, _quality_matte_model(matte, matte.backend))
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
            params = (
                _thumbnail_matte_params(ctx, bound) if hasattr(bound, "backends") else {"resolved": bound.resolved_changes(ctx)}
            )
            body = f"matte {bound.fingerprint()} {json.dumps(params, sort_keys=True)}\n"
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
    optional = [ctx.w("copy.json")] if ctx.w("copy.json").is_file() else []
    return (
        [ctx.w(f"{n}.json") for n in names]
        + optional
        + [ctx.o("meta.json"), ctx.take / TAKE_EDITS.removeprefix("<take>/")]
        + tpl
        + extra
    )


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


def candidate_analysis(
    ctx: Ctx,
    edl: dict,
    ing: dict,
    redacted: list[tuple[float, float]],
    role: str = "main",
    *,
    whole_take: bool = False,
) -> dict:
    """One rush's analysis; presenter portraits use the whole take, screen context stays in kept footage."""
    ana = read_artifact(ctx.w("analysis.json"), "analysis") if ctx.w("analysis.json").exists() else {}
    main = dict(((ana.get("rushes") or {}).get(role)) or {})
    off = video_offset_s(ing, role) if ing.get(role) else float(main.get("offset", 0.0) or 0.0)
    pieces = edl["pieces"]
    if not main:
        grid = [{"t": round(t, 3), "value": 0.0} for p in pieces for t in np.arange(p["src0"] + 0.5, p["src1"], 1.0)]
        main = {"rush": Path(ing[role]).name, "offset": off, "faces": [], "activity": grid, "face_reason": "no analysis"}
    if whole_take:
        main["faces"] = [s for s in main.get("faces") or [] if not any(a - 0.2 <= float(s["t"]) <= b + 0.2 for a, b in redacted)]
        main["activity"] = [
            a for a in main.get("activity") or [] if not any(x - 0.2 <= float(a["t"]) <= y + 0.2 for x, y in redacted)
        ]
    else:
        main["faces"] = [s for s in main.get("faces") or [] if usable(float(s["t"]), pieces, redacted)]
        main["activity"] = [a for a in main.get("activity") or [] if usable(float(a["t"]), pieces, redacted)]
    return {"fps": ana.get("fps", 1.0), "rushes": {role: main}}


def presenter_role(ctx: Ctx, ing: dict, ana: dict) -> str:
    """The rush that supplies the cut-out. Auto prefers the dedicated camera whenever it has a face track."""
    source = str(ctx.p("thumbnails.presenter_source", "auto") or "auto")
    cam = (ana.get("rushes") or {}).get("cam") or {}
    cam_ok = bool(ing.get("cam")) and any(s.get("box") for s in cam.get("faces") or [])
    return "cam" if cam_ok and source in ("auto", "cam") else "main"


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


def _title(ctx: Ctx) -> str:
    meta = read_artifact(ctx.o("meta.json"), "meta") if ctx.o("meta.json").exists() else {}
    return str((meta.get("snippet") or {}).get("title") or "")


def _text_options(ctx: Ctx, T: dict, title: str) -> tuple[list[dict], str | None]:
    """Distinct 2--4 word proposals with their package/model tier; configured copy is a separate one-use source."""
    configured = None
    ed = (ctx.edits().get("thumbnail") or {}) if (ctx.take / "edits.json").exists() else {}
    if ed.get("text"):
        configured = str(ed["text"])
    elif str(T["text"]) not in ("", "auto"):
        configured = str(T["text"])
    proposed = read_artifact(ctx.w("thumb_text.json"), "thumb_text") if ctx.w("thumb_text.json").exists() else []
    copy = read_artifact(ctx.w("copy.json"), "copy") if ctx.w("copy.json").exists() else {}
    llm_configured = bool((copy.get("thumb_source") or {}).get("llm_configured"))
    sources = {str(row.get("text") or "").lower(): str(row.get("source") or "rules") for row in copy.get("thumb_scores") or []}
    raw = ([{"text": configured, "source": "configured"}] if configured else []) + [
        {"text": text, "source": sources.get(str(text).lower(), str((copy.get("thumb_source") or {}).get("tier") or "rules"))}
        for text in proposed
    ]
    title_words = {w.lower() for w in re.findall(r"[\w'-]+", title)} - {"a", "the", "i", "my", "to", "of"}
    out = []
    for row in raw:
        clean = " ".join(str(row["text"]).split()[: int(T["max_words"])])
        words = re.findall(r"[\w$€£%.'-]+", clean)
        if not 2 <= len(words) <= int(T["max_words"]):
            continue
        if {w.lower() for w in words} & title_words and clean != configured:
            continue
        if clean.lower() not in {x["text"].lower() for x in out}:
            out.append({"text": clean, "source": row["source"]})
    # Package normally supplies four; this keeps direct stage tests and old cached artifacts deterministic.
    for text in (
        () if llm_configured else ("Look closer", "The key detail", "What changed", "The real result", "Before you start")
    ):
        if len(out) >= 6:
            break
        words = set(re.findall(r"[\w'-]+", text.lower()))
        if words & title_words or text.lower() in {x["text"].lower() for x in out}:
            continue
        out.append({"text": text, "source": "rules"})
    return out, (" ".join(configured.split()[: int(T["max_words"])]) if configured else None)


def quantity_text(words: list[dict], title: str, max_words: int = 4) -> tuple[str | None, dict | None]:
    """A 2--4 word phrase beginning with a quantity actually spoken in the transcript."""
    title_words = {w.lower() for w in re.findall(r"[\w$€£%.,'-]+", title)}
    for i, row in enumerate(words):
        token = str(row.get("w") or "").strip("!?;:")
        bare = token.rstrip(".")
        if not NUMBER.match(bare) or bare.lower() in title_words:
            continue
        phrase = [bare]
        for nxt in words[i + 1 : i + max_words]:
            word = str(nxt.get("w") or "").strip()
            clean = word.strip(".,!?;:")
            if clean:
                phrase.append(clean)
            if word.endswith((".", "?", "!")) or len(phrase) >= max_words:
                break
        if len(phrase) >= 2:
            text = " ".join(phrase[:max_words])
            return text, {"word": str(row.get("w") or ""), "t0": row.get("t0"), "t1": row.get("t1")}
    return None, None


def brand_background(size: tuple[int, int], accent: str | None, variant: int = 0) -> Image.Image:
    """Clean dark surface with a restrained brand-colour glow; no source desktop is visible."""
    W, H = size
    h = (accent or "#5965f2").lstrip("#")
    color = np.array([int(h[i : i + 2], 16) for i in (0, 2, 4)], np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx = (0.82 if variant % 2 == 0 else 0.18) * W
    cy = (0.22 if variant % 3 == 0 else 0.78) * H
    glow = np.exp(-(((xx - cx) / max(1, 0.55 * W)) ** 2 + ((yy - cy) / max(1, 0.75 * H)) ** 2))
    base = np.array([9, 12, 20], np.float32)
    arr = base + glow[..., None] * (0.20 * color + 5) + (yy / max(1, H - 1))[..., None] * 5
    return Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), "RGB")


def readable_accent(accent: str | None) -> str:
    """Lift a brand accent enough to remain legible on the dark surface while preserving its hue."""
    h = str(accent or "#5965f2").lstrip("#")
    if len(h) != 6:
        h = "5965f2"
    color = np.array([int(h[i : i + 2], 16) for i in (0, 2, 4)], np.float32)
    lifted = np.rint(color * 0.38 + 255 * 0.62).astype(int)
    return "#" + "".join(f"{v:02x}" for v in lifted)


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
        "work/copy.json",  # package's scores and tier for each line (same producer as thumb_text)
        "out/meta.json",
    ],
    writes=["work/thumbs/**", f"work/{MATTE_FP}", "out/thumbnail_*.jpg"],
)
def thumbnails(ctx: Ctx) -> None:
    """Three distinct professional concepts, regenerated through the next frame/crop/copy option until their gates pass."""
    T = ctx.profile.section("thumbnails")
    n, attempts = int(T["count"]), int(T.get("attempts", 6))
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
    ana = candidate_analysis(ctx, edl, ing, redacted, role, whole_take=role == "cam")
    presenter = ana["rushes"][role]
    off = float(presenter.get("offset") or 0.0)
    rush = Path(ing[role])
    context_ana = candidate_analysis(ctx, edl, ing, redacted, "main")
    context_rush = Path(ing["main"])
    transcript = read_artifact(ctx.w("words.json"), "words") if ctx.w("words.json").exists() else []
    pool_n = max(n, n * attempts)
    pick_rows = pick_frame_scores(ana, rush, pool_n, words=transcript)
    picks = [float(row["t"]) for row in pick_rows]
    pick_scores = {round(float(row["t"]), 3): row for row in pick_rows}
    backgrounds = context_frames(context_ana, context_rush, pool_n, words=transcript)
    ed = (ctx.edits().get("thumbnail") or {}) if (ctx.take / "edits.json").exists() else {}
    if ed.get("frame") is not None and not any(a <= float(ed["frame"]) <= b for a, b in redacted):
        manual = float(ed["frame"]) + off
        picks = [manual, *[p for p in picks if abs(p - manual) > 0.5]][:pool_n]
        pick_scores.setdefault(round(manual, 3), {"t": round(manual, 3), "manual": True})
    no_frame_reason = None
    if not picks:
        no_frame_reason = "every presenter frame is inside a redaction window" if redacted else "no usable presenter frame"
        log(f"WARNING: thumbnails: {no_frame_reason}; face gates will fail")
    title = _title(ctx)
    texts, configured = _text_options(ctx, T, title)
    copy_record = read_artifact(ctx.w("copy.json"), "copy") if ctx.w("copy.json").exists() else {}
    llm_configured = bool((copy_record.get("thumb_source") or {}).get("llm_configured"))
    stat_text, stat_source = quantity_text(transcript, title, int(T["max_words"]))
    B = ctx.profile.section("brand_values")
    family, fdir = str(B.get("font") or ""), str(B.get("font_dir") or "")
    font = font_file(family, fdir)
    brand_accent = B.get("accent_color") or "#5965f2"
    accent = readable_accent(brand_accent)
    main_size = (max(1, int(ing.get("width") or W)), max(1, int(ing.get("height") or H)))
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
    matte, matte_reason = (None, None)
    matte_params: dict[str, dict] = {}
    if face_track and picks:
        matte, matte_reason = _cutout_engine(ctx)
        if matte is not None:
            matte_params = _thumbnail_matte_params(ctx, matte)
    base_reason = presenter.get("face_reason") or ("no face in the whole camera take" if not face_track else None)
    if not tesseract_available():
        log("WARNING: thumbnails: pytesseract/Tesseract unavailable; screen chrome and text density use geometry heuristics")
    if stat_text is None:
        log(
            "WARNING: thumbnails: transcript has no usable quantity; the reaction-stat concept uses a non-numeric fallback and fails stat_grounded"
        )
    cuts: dict[float, tuple[Path, dict] | None] = {}
    chosen_hashes: list[str] = []
    chosen_signatures: list[dict] = []
    chosen_texts: set[str] = set()
    configured_used = 0
    cards = []
    zooms = [float(v) for v in T.get("context_zoom", [2.0, 3.0])]
    min_hash = int(T.get("min_phash_distance", 10))
    for i in range(n):
        name, tdir, spec = tdirs[i % len(tdirs)]
        concept = str(spec.get("concept") or ("screen-grid", "screen-callout", "reaction-stat")[i % 3])
        llm_active = llm_configured or any(x["source"] in ("local", "hosted") for x in texts)
        pool = [x for x in texts if x["source"] != "configured" or (i == 0 and configured_used == 0)]
        if concept != "reaction-stat" and stat_text:
            pool = [x for x in pool if x["text"].lower() != stat_text.lower()]
        if concept == "reaction-stat" and stat_text:
            number = stat_text.split()[0].lower()
            model_stats = [x for x in pool if x["text"].split() and x["text"].split()[0].lower() == number]
            if llm_active:
                stat_record = None
                pool = model_stats or pool
            else:
                matched = next((x for x in texts if x["text"].lower() == stat_text.lower()), None)
                stat_record = matched or {"text": stat_text, "source": "transcript"}
                pool = [stat_record, *[x for x in pool if x["text"].lower() != stat_text.lower()]]
        else:
            stat_record = None
        pool = [x for x in pool if " ".join(re.findall(r"[\w$€£%'-]+", x["text"].lower())) not in chosen_texts]
        if not pool:
            pool = [{"text": "", "source": "none"}]
        history, best = [], None
        for attempt in range(max(1, attempts)):
            t = picks[(i + attempt * max(1, n)) % len(picks)] if picks else None
            frame_score = pick_scores.get(round(t, 3)) if t is not None else None
            context_t = backgrounds[(i + attempt) % len(backgrounds)] if backgrounds else None
            text_record = stat_record if stat_record is not None else pool[(i + attempt) % len(pool)]
            text, text_source = text_record["text"], text_record["source"]
            cdir = work / f"cand_{i + 1}" / f"attempt_{attempt + 1}"
            frame_img = subject = face_px = cut_info = context_info = focus = None
            reason = no_frame_reason or base_reason
            subject_frame = None
            if t is not None:
                fpath = _grab(str(rush), t, work / f"{role}_{t:.3f}.png")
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
                                cuts[t] = cutout(
                                    fpath,
                                    matte,
                                    face_box=face_px,
                                    skin_strength=float(T.get("skin_finish", 0.18)),
                                    accent=brand_accent,
                                    engine_params=matte_params,
                                )
                            except RushesError as e:
                                cuts[t] = None
                                log(f"thumbnails: cut-out at {t:.2f} s failed: {e.message}")
                                mid = _cutout_missing(ctx, matte, _quality_matte_model(matte, matte.backend))
                                if mid:
                                    degraded(ctx, [mid], "thumbnails: no professional subject cut-out")
                        got = cuts[t]
                        if got is None or got[1].get("reason"):
                            reason = (got[1].get("reason") if got else None) or "the cut-out failed"
                        else:
                            subject = Image.open(got[0]).convert("RGBA")
                            cut_info = {k: v for k, v in got[1].items() if k != "file"} | {"file": str(got[0])}
                            face_px = got[1].get("face") or face_px
                            reason = None
                elif not reason:
                    reason = "no face at this frame"
            backdrop_info = None
            if context_t is not None:
                bg_path = _grab(str(context_rush), context_t, work / f"main_{context_t:.3f}.png")
                source = Image.open(bg_path).convert("RGB")
                lo, hi = min(zooms), max(zooms)
                zoom = lo + (hi - lo) * (attempt % max(1, attempts)) / max(1, attempts - 1)
                frame_img, context_info = salient_crop(
                    source,
                    zoom=zoom,
                    aspect=W / H,
                    grade_variant=attempt % 3,
                    focus_max_x=0.58 if concept == "screen-callout" else None,
                )
                if concept != "screen-callout":
                    frame_img, backdrop_info = screen_backdrop(frame_img, stat=concept == "reaction-stat")
                    context_info["backdrop"] = backdrop_info
                frame_img = frame_img.resize(main_size, Image.LANCZOS)
                focus = context_info["focus"] if concept == "screen-callout" else None
            else:
                frame_img = brand_background(main_size, brand_accent, i + attempt)
            if subject is not None and face_px is not None and subject.size != frame_img.size:
                subject, face_px = subject_on_frame(subject, face_px, frame_img.size)
            scene, assets = build(
                spec,
                frame_img,
                subject,
                face_px,
                text,
                cdir,
                W,
                H,
                font=font,
                accent=accent,
                face_max=float(T["face_range"][1]),
                focus=focus,
            )
            if scene["reasons"].get("layout"):
                reason = scene["reasons"]["layout"]
            res = engine.run(ThumbReq(tdir, scene, assets, W, H, family, fdir), ctx)
            rendered_words = decode_words(res.mask, scene)
            png = cdir / "thumb.png"
            shutil.copyfile(res.png, png)
            shutil.rmtree(Path(res.png).parent, ignore_errors=True)
            spec_s = {
                "text": text,
                "max_words": T["max_words"],
                "min_contrast": T["min_contrast"],
                "face_range": T["face_range"],
                "face_box": scene["face_box"],
                "require_face": True,
                "shoulder_crop": concept == "reaction-stat",
            }
            card = scorecard(png, rendered_words, spec_s)
            sub_a = np.asarray(Image.open(assets["subject.png"]))[..., 3] / 255.0 if scene.get("subject") else None
            occ = occlusion(rendered_words, sub_a) if scene["depth"] == "behind" else scene["occlusion"]
            if occ["max_letter_hidden"] > 0.25 or occ["max_word_height_hidden"] > 0.25 or occ["first_letter_hidden"] > 0:
                card["fails"].append("occlusion")
            phash, phash_engine = perceptual_hash(png)
            distances = [hash_distance(phash, old) for old in chosen_hashes]
            signature = layout_signature(scene["face_box"], scene["text_box"], W, H)
            signature_distances = [layout_distance(signature, old) for old in chosen_signatures]
            normalized = " ".join(re.findall(r"[\w$€£%'-]+", text.lower()))
            title_words = set(re.findall(r"[\w$€£%'-]+", title.lower())) - {"a", "the", "i", "my", "to", "of"}
            text_words = set(normalized.split())
            fb = signature["face"]
            tb = signature["text"]
            concept_layout = bool(
                fb
                and (
                    (concept == "screen-grid" and fb[0] < 0.50 and tb[0] > 0.60)
                    or (concept == "screen-callout" and fb[0] > 0.62 and tb[0] < 0.62)
                    or (concept == "reaction-stat" and fb[0] > 0.58 and tb[0] < 0.52)
                )
            )
            configured_ok = text_source != "configured" or configured_used == 0
            tier_ok = not llm_active or text_source in ("local", "hosted", "configured")
            grade = (context_info or {}).get("grade") or {}
            gates = {
                "face_present": scene["layout"] == "subject" and scene["face_box"] is not None,
                "face_size": card["face_h"] is not None
                and float(T["face_range"][0]) <= card["face_h"] <= float(T["face_range"][1]),
                "head_margin": bool((card.get("head_margin") or {}).get("pass")),
                "depth_layered": scene["depth"] == "flat"
                or (
                    0.05 <= occ["max_letter_hidden"] <= 0.25
                    and occ["max_word_height_hidden"] <= 0.25
                    and occ["first_letter_hidden"] == 0.0
                ),
                "no_os_chrome": context_info is None or not context_info["chrome_present"],
                "screen_context": context_info is not None and 2.0 <= context_info["zoom"] <= 3.0,
                "screen_grade": bool(grade.get("bright") and grade.get("high_contrast")),
                "callout_clear": concept != "screen-callout" or scene.get("marker") is not None,
                "text_2_to_4_words": 2 <= len(normalized.split()) <= int(T["max_words"]),
                "text_unique": bool(normalized) and normalized not in chosen_texts,
                "configured_text_once": configured_ok,
                "text_from_llm_tier": tier_ok,
                "complements_title": not bool(text_words & title_words),
                "ocr_320": card["ocr_320"] == 1.0,
                "ocr_168": card["ocr_168"] == 1.0,
                "text_contrast": (card["contrast_min"] or 0.0) >= float(T["min_contrast"]),
                "distinct_pattern": (not distances or min(distances) >= min_hash)
                and (not signature_distances or min(signature_distances) >= 0.18),
                "concept_layout": concept_layout,
                "stat_grounded": concept != "reaction-stat"
                or (
                    stat_source is not None
                    and bool(text.split())
                    and text.split()[0].lower() == str(stat_text or "").split()[0].lower()
                ),
            }
            extra_fails = [k for k, ok in gates.items() if not ok]
            card["fails"] = list(dict.fromkeys([*card["fails"], *extra_fails]))
            card["pass"] = not card["fails"]
            card.update(
                template=name,
                concept=concept,
                layout=scene["layout"],
                depth=scene["depth"],
                depth_reason=scene["reasons"].get("depth"),
                occlusion=occ,
                engine=engine.manifest.id,
                text=text,
                text_source=text_source,
                source_t=round(t, 3) if t is not None else None,
                context_t=round(context_t, 3) if context_t is not None else None,
                subject_role=role if scene["layout"] == "subject" else None,
                cutout=cut_info,
                face_reason=reason if scene["layout"] == "text" else None,
                context=context_info,
                frame_scores=frame_score,
                marker=scene.get("marker"),
                stat_source=stat_source if concept == "reaction-stat" else None,
                gates=gates,
                perceptual_hash=phash,
                perceptual_hash_engine=phash_engine,
                perceptual_hash_distances=distances,
                layout_signature=signature,
                layout_signature_distances=signature_distances,
                word_boxes=public_words(rendered_words),
                _png=str(png),
            )
            history.append(
                {
                    "attempt": attempt + 1,
                    "source_t": card["source_t"],
                    "context_t": card["context_t"],
                    "text": text,
                    "text_source": text_source,
                    "frame_scores": frame_score,
                    "gates": gates,
                    "fails": card["fails"],
                    "score": card["score"],
                }
            )
            quality = (sum(gates.values()), card["score"])
            if best is None or quality > best[0]:
                best = (quality, card)
            if card["pass"]:
                best = (quality, card)
                break
        assert best is not None
        chosen = best[1]
        chosen["attempts"] = history
        chosen["regenerated"] = len(history) - 1
        if not chosen["pass"]:
            failed = ", ".join(chosen["fails"])
            chosen["warning"] = f"all {len(history)} hands-off attempts failed; shipping the best-scoring option ({failed})"
            log(f"WARNING: thumbnails: slot {i + 1}: {chosen['warning']}")
        cards.append(chosen)
        chosen_hashes.append(chosen["perceptual_hash"])
        chosen_signatures.append(chosen["layout_signature"])
        chosen_texts.add(" ".join(re.findall(r"[\w$€£%'-]+", chosen["text"].lower())))
        if chosen["text_source"] == "configured":
            configured_used += 1
    cards.sort(key=lambda c: (c["pass"], c["score"]), reverse=True)
    for k, c in enumerate(cards, 1):
        dst = ctx.o(f"thumbnail_{k}.jpg")
        im = Image.open(c.pop("_png")).convert("RGB")
        im.save(dst, quality=92)
        feed = ctx.w(DIR) / f"thumbnail_{k}_320.jpg"
        phone = ctx.w(DIR) / f"thumbnail_{k}_168.jpg"
        im.resize((FEED_W, round(H * FEED_W / W)), Image.LANCZOS).save(feed, quality=92)
        im.resize((168, round(H * 168 / W)), Image.LANCZOS).save(phone, quality=92)
        c["file"], c["feed"], c["phone"] = str(dst), str(feed), str(phone)
        ctx.events.preview(dst)
    write_artifact(ctx.o("thumbnails.json"), "thumbnails", plain(cards))
    passed = sum(c["pass"] for c in cards)
    log(
        f"thumbnails: {len(cards)} distinct concepts ({passed} pass), engine {engine.manifest.id}, {sum(c['regenerated'] for c in cards)} regeneration(s)"
    )
