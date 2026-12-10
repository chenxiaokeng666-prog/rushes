"""moves: camera moves on the base picture (DESIGN 10.10b) and jump-cut cover (PF1), planned after the cut.

Reads the EDL, the transcript, the analyze face track of the main rush, the picture plan (fit) and the source size;
plans slow push-ins, punch-ins at jump cuts and Ken Burns on screen pieces (``rushes.picture.moves``), only where
what is said (``work/salience.json``) and how (pause, loudness, pitch: ``rushes.picture.prosody``) call for one, under
``moves.style`` (``subtle`` / ``energetic`` / ``off``), ``moves.max_per_min``, ``moves.min_gap_s``,
``moves.min_salience``, ``moves.max_upscale`` and ``moves.over_headroom``; writes ``work/moves.json`` (``rushes.moves/1``). The render stage applies the moves to the
base layer only, before the overlays (``rushes.render.camera``); camoverlay, graphics and captions never zoom.

Every move is an R2 decision (``move:<hash>``) with a reason, listed in the review pack, and reported as a
``considering`` / ``decided`` event pair (the agent mind). qa runs ``moves_gates`` (jitter, softness, jump-cut
framing) and ``notices`` (effective upscale, planning warnings) on the artifact.
"""

from __future__ import annotations

from ..artifacts import read_artifact, schema_id, write_artifact
from ..picture import moves as M
from ..pipeline import Ctx, stage
from ..render.moves_io import load_segments, moves_input  # noqa: F401 (re-exported)
from ..timeline import output_fps
from ..util import log

HEADROOM_SIZE = "moves.headroom_size"  # set by the draft tier only: the master's frame, so the draft plans its moves
LEGIBLE_PX = 18.0  # on-screen text lines shorter than this (output pixels) keep Ken Burns inside the headroom
INPUTS = ["ingest", "edl", "analysis", "words", "sentences", "flags", "picture", "scan", "salience"]


def _read(ctx: Ctx, name: str):  # noqa: ANN202
    f = ctx.w(f"{name}.json")
    return read_artifact(f, name) if f.exists() else None


def legible_cap(line_px: float | None, head: float, kb: float) -> float | None:
    """The largest legible Ken Burns scale from the OCR line height in output pixels (None: no OCR lines known)."""
    if line_px is None:
        return None
    if line_px < LEGIBLE_PX:
        return max(1.0, min(head, kb))  # small text: lossless only
    return kb


def _line_px(scan: dict | None, src_h: int, head: float) -> float | None:
    hs = sorted(float(h["box"]["h"]) for h in (scan or {}).get("hits") or [] if h.get("source") == "ocr" and h.get("box"))
    if not hs or not src_h:
        return None
    return hs[len(hs) // 2] * src_h / max(1e-9, head)


def master_size(ctx: Ctx) -> tuple[int, int]:
    """The frame the moves are planned for: the master's, also in the draft tier (which renders smaller and sets
    ``moves.headroom_size``), so a draft shows exactly the moves the master will have."""
    hs = ctx.p(HEADROOM_SIZE)
    if hs:
        return int(hs[0]), int(hs[1])
    return int(ctx.p("render.width")), int(ctx.p("render.height"))


def decoded_size(ing: dict) -> tuple[int, int]:
    """The main rush as the render decodes it, after its rotation (phone footage): ffmpeg's own display size when the
    file is there (it also reads a display matrix), else ingest's size swapped for a quarter turn."""
    from pathlib import Path  # noqa: PLC0415

    main = Path(str(ing.get("main") or ""))
    if ing.get("main") and main.is_file():
        try:
            from ..redact import frame_size  # noqa: PLC0415

            w, h = frame_size(main)
            if w and h:
                return int(w), int(h)
        except Exception as e:  # noqa: BLE001 - the stored size and rotation below are the fallback
            log(f"moves: no display size for {main.name} ({type(e).__name__}); using ingest's size and rotation")
    w, h = int(ing.get("width") or 0), int(ing.get("height") or 0)
    return (h, w) if int(ing.get("rotation") or 0) % 180 == 90 else (w, h)


def moves_gates(doc: dict) -> tuple[dict, dict]:
    """qa's picture-layer gates on work/moves.json (nothing to check when the style is off)."""
    if doc.get("style") == "off":
        return {}, {}
    return M.gates(doc)


def notices(doc: dict) -> list[str]:
    return M.notices(doc) if doc.get("style") != "off" else []


def move_edits(ctx: Ctx) -> list:
    """``[work/edits_moves.json]``: the take's move vetoes (edits.json ``moves``, written by ``rushes feedback apply``
    for a rejected ``move:`` id) alone, rewritten only when they change, so the moves key follows them and no other
    edit; nothing (and no file) without a veto."""
    import json  # noqa: PLC0415

    p = ctx.w("edits_moves.json")
    vetoes = ctx.edits().get("moves") or []
    if not vetoes:
        p.unlink(missing_ok=True)
        return []
    want = {"schema": schema_id("edits_moves"), "moves": vetoes}
    try:
        same = json.loads(p.read_text()) == want
    except (OSError, ValueError):
        same = False
    if not same:
        write_artifact(p, "edits_moves", want)
    return [p]


def _covered(ctx: Ctx) -> list:
    """``[a, b, id, fade_frames]`` for B-roll, source-card and face-beat ranges that hide the moving A-roll.

    B-roll and layout ranges are already reduced to their frame-exact opaque intervals; source cards carry their fade
    length so ``rushes.picture.moves.opaque_ranges`` can remove the translucent edges.
    """
    import math  # noqa: PLC0415

    from ..broll import opaque_frames as broll_opaque_frames  # noqa: PLC0415
    from .broll import load_spans  # noqa: PLC0415
    from .cards import opaque_frames as card_opaque_frames  # noqa: PLC0415
    from .layout import face_spans  # noqa: PLC0415

    edl = _read(ctx, "edl") or {}
    fps = output_fps(edl, _read(ctx, "ingest"))
    card = bool(ctx.p("camoverlay.enabled", False))  # a screen+cam span shows the A-roll in a presenter card: it hides nothing
    out = [
        [*ab, str(s["id"]), 0]
        for s in load_spans(ctx)
        if not (card and s.get("layout") == "screen+cam") and (ab := broll_opaque_frames(s, fps))
    ]
    out.extend(card_opaque_frames(ctx))
    for f in face_spans(ctx):
        f0, f1 = int(f["f0"]), int(f["f1"])
        n_in, n_out = (int(x) for x in f.get("transition_frames") or [0, 0])
        fin, fout = (float(x) for x in f.get("fade") or [0.0, 0.0])
        a0 = f0 + n_in if fin <= 0 else max(f0, math.ceil((float(f["out0"]) + fin) * fps - 1e-4) + 2)
        b0 = f1 - n_out if fout <= 0 else min(f1, math.floor((float(f["out1"]) - fout) * fps + 1e-4) + 1)
        if b0 > a0:
            out.append([a0, b0, str(f["id"]), 0])
    return sorted(out)


def _cards(ctx: Ctx) -> list:
    """``[f0, f1, id]`` of every ``screen+cam`` B-roll span whose presenter card camoverlay draws from the A-roll (a take
    without a camera rush): the card shows the A-roll's own cuts, which camoverlay dissolves where moves covered them."""
    from .broll import load_spans  # noqa: PLC0415

    if not ctx.p("camoverlay.enabled", False) or (_read(ctx, "ingest") or {}).get("cam"):
        return []
    return [[int(s["f0"]), int(s["f1"]), str(s["id"])] for s in load_spans(ctx) if s.get("layout") == "screen+cam"]


def _cam_cut_frames(ctx: Ctx, edl: dict, ing: dict, analysis: dict) -> list[int]:
    """Screen-cut frames where the separate camera has a face on both shots and no full-face layout hides the card."""
    if not ctx.p("camoverlay.enabled", False) or not ing.get("cam"):
        return []
    cam = (analysis.get("rushes") or {}).get("cam") or {}
    if not cam.get("face_engine"):
        return []
    faces = [s for s in cam.get("faces") or [] if s.get("box")]
    hidden = [(int(x["f0"]), int(x["f1"])) for x in (_read(ctx, "layout") or {}).get("appearances") or []]

    def shown(a: float, b: float) -> bool:
        return any(a <= float(s["t"]) < b for s in faces)

    out = []
    pieces = edl.get("pieces") or []
    for prev, cur in zip(pieces, pieces[1:]):
        f = int(cur["f0"])
        if any(a <= f - 1 and f < b for a, b in hidden):
            continue
        if shown(max(float(prev["src0"]), float(prev["src1"]) - 1.0), float(prev["src1"])) and shown(
            float(cur["src0"]), min(float(cur["src1"]), float(cur["src0"]) + 1.0)
        ):
            out.append(f)
    return out


def _voice_16k(path):  # noqa: ANN001, ANN202
    """The voice track as mono float32 at 16 kHz, read in blocks (a long take at 48 kHz is never held as float64)."""
    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415
    from scipy.signal import resample_poly  # noqa: PLC0415

    info = sf.info(str(path))
    up, down = 16000, int(info.samplerate)
    g = np.gcd(up, down)
    parts = []
    for b in sf.blocks(str(path), blocksize=down * 30, dtype="float32", always_2d=True):
        m = b.mean(axis=1)
        parts.append(resample_poly(m, up // g, down // g).astype("float32") if down != up else m)
    return np.concatenate(parts) if parts else np.zeros(0, "float32")


def delivery(ctx: Ctx, sentences: list[dict], words: list[dict]) -> dict[int, dict]:
    """How each sentence is said (pause before, loudness peak, pitch peak) from the voice track, cheap and on the CPU:
    the cut stage's own RMS envelope and a short autocorrelation pitch estimate. Nothing without a voice track."""

    from .. import trims  # noqa: PLC0415
    from ..picture import prosody  # noqa: PLC0415

    env = pitch = None
    voice = ctx.w("voice.wav")  # always from ingest's voice track (never a derived copy that could go stale)
    try:
        if voice.exists():
            env = trims.envelope_file(voice, 0.01)
            pitch = prosody.pitch_track(_voice_16k(voice), 16000)
    except Exception as e:  # noqa: BLE001 - delivery only tips borderline sentences; what is said still drives the moves
        log(f"moves: no delivery cues ({type(e).__name__}: {e}); using what is said and the pauses only")
        env = pitch = None
    return prosody.sentence_prosody(sentences, words, env, pitch)


def _inputs(ctx: Ctx) -> list:
    # move_edits writes work/edits_moves.json while the key is computed (as captions does with edits_captions.json)
    from .broll import broll_input  # noqa: PLC0415
    from .cards import cards_input  # noqa: PLC0415
    from .layout import layout_input  # noqa: PLC0415

    voice = [ctx.w("voice.wav")] if ctx.w("voice.wav").exists() else []  # the delivery cues read the voice track
    return (
        [ctx.w(f"{n}.json") for n in INPUTS] + voice + move_edits(ctx) + broll_input(ctx) + cards_input(ctx) + layout_input(ctx)
    )


@stage(
    "moves",
    reads=["moves", "render.width", "render.height", "camoverlay.enabled", "layout.transition_s"],
    inputs=_inputs,
    outputs=["work/moves.json"],
    needs=[*(f"work/{n}.json" for n in (*INPUTS, "broll", "cards", "layout")), "work/voice.wav"],
    writes=["work/edits_moves.json"],
)
def moves(ctx: Ctx) -> None:
    """Plan camera moves on the base picture: push-ins, punch-ins at jump cuts, Ken Burns (applied by render)."""
    style = str(ctx.p("moves.style", "subtle"))
    ing, edl = _read(ctx, "ingest"), _read(ctx, "edl")
    fps = output_fps(edl, ing)
    W, H = master_size(ctx)
    pic = _read(ctx, "picture") or {}
    src = decoded_size(ing)
    head = M.headroom(src, (W, H), str(pic.get("fit", "pad")))
    cfg = {
        "style": style,
        "max_per_min": float(ctx.p("moves.max_per_min", 0) or 0),
        "max_upscale": float(ctx.p("moves.max_upscale", 0) or 0),
        "min_gap_s": float(ctx.p("moves.min_gap_s", 0) or 0) or None,  # 0 = the style's
        "min_salience": float(ctx.p("moves.min_salience", 0) or 0) or None,
        "over_headroom": str(ctx.p("moves.over_headroom", "cap")),
        "headroom": head,
        "vetoes": (_read(ctx, "edits_moves") or {}).get("moves") or [],
        "covered": _covered(ctx),
        "cards": _cards(ctx),
    }
    if style != "off":
        kb = M.STYLES[style].kb
        cfg["text_cap"] = legible_cap(_line_px(_read(ctx, "scan"), src[1], head), head, kb)
    an = _read(ctx, "analysis") or {}
    main = (an.get("rushes") or {}).get("main") or {}
    faces = main.get("faces") if main.get("face_engine") else None
    cfg["cover_screen_cuts"] = bool(ctx.p("moves.cover_screen_cuts", True))
    cfg["screen_main"] = not any(s.get("box") for s in main.get("faces") or [])
    cfg["cam_cuts"] = _cam_cut_frames(ctx, edl, ing, an)
    cfg["transition_s"] = float(ctx.p("layout.transition_s", 0.25) or 0.0)
    words, sentences = _read(ctx, "words") or [], _read(ctx, "sentences") or []
    sal = _read(ctx, "salience")
    pro = delivery(ctx, sentences, words) if style != "off" and faces is not None and sal is not None else None
    plan = M.plan(
        edl["pieces"],
        words,
        faces,
        fps,
        cfg,
        chapters=edl.get("chapters") or [],
        flags=_read(ctx, "flags") or {},
        sentences=sentences,
        cut_sids=edl.get("cut_sentences") or [],
        salience=(sal or {}).get("sentences") if sal is not None else None,
        prosody=pro,
    )
    for k, c in enumerate(plan.considered):  # agent mind: one considering + decided pair per choice
        ctx.events.considering(c["subject"], c["candidates"], c["criteria"], c["scores"])
        ctx.events.decided(
            c["subject"],
            c["reason"],
            chosen=c["chosen"],
            decision_id=c["decision_id"],
            rejected=c["rejected"],
            confidence=c["confidence"],
        )
        ctx.events.progress(piece=k, pieces=len(plan.considered))
    doc = plan.doc()
    write_artifact(ctx.w("moves.json"), "moves", doc)
    kinds = {}
    for m in plan.moves:
        kinds[m["kind"]] = kinds.get(m["kind"], 0) + 1
    log(
        f"moves ({style}): {len(plan.moves)} move(s) {kinds or ''}, headroom {head:.2f}x, "
        f"{sum(c['exempt'] is None for c in plan.cuts)}/{len(plan.cuts)} jump cuts covered"
        + (f"; {'; '.join(plan.warnings)}" if plan.warnings else "")
    )
