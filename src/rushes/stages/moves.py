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

from pathlib import Path

import numpy as np
from PIL import Image

from ..artifacts import read_artifact, schema_id, write_artifact
from ..decision_id import assign_ids, ms, rev_of
from ..picture import moves as M
from ..pipeline import Ctx, stage
from ..render.camera import clamp_centre
from ..render.moves_io import load_segments, moves_input  # noqa: F401 (re-exported)
from ..screen import median_chrome_bounds, ocr_boxes, select_salient_region, smooth_reframes
from ..timeline import output_fps
from ..util import log, run

HEADROOM_SIZE = "moves.headroom_size"  # set by the draft tier only: the master's frame, so the draft plans its moves
LEGIBLE_PX = 18.0  # on-screen text lines shorter than this (output pixels) keep Ken Burns inside the headroom
INPUTS = ["ingest", "edl", "analysis", "words", "sentences", "flags", "picture", "scan", "salience"]
SCREEN_SAMPLE_W = 960
SCREEN_SAMPLES = 18
SCREEN_CHROME_SAMPLES = 7
SCREEN_REFLOW_S = 4.0
SCREEN_TRANSITION_S = 0.8
SCREEN_TEXT_SHARE = 0.012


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
    if doc.get("style") == "off" and not doc.get("moves"):
        return {}, {}
    return M.gates(doc)


def notices(doc: dict) -> list[str]:
    return M.notices(doc) if doc.get("style") != "off" or doc.get("moves") else []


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
    source = []
    if str(ctx.p("screen.reframe", "auto")) != "off":
        ing = _read(ctx, "ingest") or {}
        p = Path(str(ing.get("main") or ""))
        if p.is_file():
            source = [p]
    return (
        [ctx.w(f"{n}.json") for n in INPUTS]
        + voice
        + move_edits(ctx)
        + broll_input(ctx)
        + cards_input(ctx)
        + layout_input(ctx)
        + source
    )


def _decode_screen_frame(path: Path, t: float, size: tuple[int, int]) -> Image.Image | None:
    """One display-oriented RGB proxy frame. A bad sample is skipped; the stage still has the other samples."""
    sw, sh = size
    if not sw or not sh:
        return None
    w = min(SCREEN_SAMPLE_W, sw)
    h = max(2, round(sh * w / sw / 2) * 2)
    try:
        raw = run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                f"{max(0.0, t):.6f}",
                "-i",
                path,
                "-map",
                "0:v:0",
                "-an",
                "-vf",
                f"scale={w}:{h}:flags=area",
                "-frames:v",
                "1",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "-",
            ],
            capture_output=True,
        ).stdout
    except Exception as e:  # noqa: BLE001 - individual screen samples degrade to the remaining evidence
        log(f"moves: screen sample at {t:.2f}s failed ({type(e).__name__}); skipped")
        return None
    return Image.frombytes("RGB", (w, h), raw) if len(raw) == w * h * 3 else None


def _has_face(faces: list[dict], t0: float, t1: float) -> bool:
    inside = [f for f in faces if t0 <= float(f["t"]) < t1]
    return bool(inside) and 2 * sum(bool(f.get("box")) for f in inside) > len(inside)


def _candidate_points(pieces: list[dict], screen_pieces: set[int]) -> list[dict]:
    points = []
    for k, p in enumerate(pieces):
        if k not in screen_pieces:
            continue
        a, b = float(p["out0"]), float(p["out1"])
        if b <= a:
            continue
        t = a + min(1.0, (b - a) / 2)
        while t < b - 0.1:
            points.append(
                {
                    "piece": k,
                    "out": t,
                    "src": float(p["src0"]) + (t - a),
                    "f": int(p["f0"]) + round((t - a) * (int(p["f1"]) - int(p["f0"])) / max(1e-9, b - a)),
                }
            )
            t += SCREEN_REFLOW_S
        if not any(q["piece"] == k for q in points):
            points.append({"piece": k, "out": (a + b) / 2, "src": (float(p["src0"]) + float(p["src1"])) / 2, "f": (int(p["f0"]) + int(p["f1"])) // 2})  # fmt: skip
    if len(points) <= SCREEN_SAMPLES:
        return points
    keep = np.linspace(0, len(points) - 1, SCREEN_SAMPLES).round().astype(int)
    return [points[i] for i in sorted(set(keep))]


def _overlay_box(ctx: Ctx) -> list[float] | None:
    if not bool(ctx.p("camoverlay.enabled", False)):
        return None
    size, margin = float(ctx.p("camoverlay.size", 0.22)), float(ctx.p("camoverlay.margin", 0.025))
    corner = str(ctx.p("camoverlay.corner", "auto"))
    left = corner in ("left", "bottom-left")
    # Auto placement is usually bottom-right; reserving that box also feeds the same calmer-corner bias to camoverlay.
    return [margin if left else 1 - margin - size, 1 - margin - size, size, size]


def _terms(words: list[dict], t: float) -> list[str]:
    return [str(w.get("w") or "") for w in words if float(w.get("t0", -99)) <= t + 3 and float(w.get("t1", 99)) >= t - 3]


def _screen_move(
    piece: dict, k: int, f0: int, f1: int, s0: float, s1: float, c0, c1, ease: str, head: float, score: float
) -> dict:  # noqa: ANN001, PLR0913
    fps = (int(piece["f1"]) - int(piece["f0"])) / max(1e-9, float(piece["out1"]) - float(piece["out0"]))
    out0 = float(piece["out0"]) + (f0 - int(piece["f0"])) / fps
    out1 = float(piece["out0"]) + (f1 - int(piece["f0"])) / fps
    src0 = float(piece["src0"]) + (f0 - int(piece["f0"])) / fps
    move = {
        "kind": "screen-reframe",
        "piece": k,
        "out0": round(out0, 6),
        "out1": round(out1, 6),
        "f0": int(f0),
        "f1": int(f1),
        "scale0": round(float(s0), 6),
        "scale1": round(float(s1), 6),
        "centre": [[round(float(v), 6) for v in c0], [round(float(v), 6) for v in c1]],
        "ease": ease,
        "reason": "screen reframe: chrome-free readable UI, following changed/cursor/text salience",
        "score": round(float(score), 3),
        "upscale": round(max(s0, s1) / max(1e-9, head), 6),
        "rush": str(piece.get("rush", "main")),
        "src0": round(src0, 6),
        "key": ["screen-reframe", str(piece.get("rush", "main")), ms(src0)],
        "_ord": [int(f0)],
    }
    move["rev"] = rev_of([move["scale0"], move["scale1"], move["ease"], f1 - f0, move["centre"]])
    return move


def _moves_for_targets(pieces: list[dict], targets: list[dict], head: float, fps: float) -> list[dict]:
    """Static holds joined by short eased pans; every screen frame has exactly one absolute transform."""
    out = []
    for k in sorted({int(t["piece"]) for t in targets}):
        p = pieces[k]
        pts = sorted((t for t in targets if int(t["piece"]) == k), key=lambda t: t["f"])
        if not pts:
            continue
        if all(abs(float(t["zoom"]) - 1.0) < 1e-6 and max(abs(float(t["centre"][i]) - 0.5) for i in (0, 1)) < 1e-6 for t in pts):
            continue
        cur_f, cur = int(p["f0"]), pts[0]
        for nxt in pts[1:]:
            transition = max(2, min(round(SCREEN_TRANSITION_S * fps), (int(nxt["f"]) - cur_f) // 2))
            a, b = max(cur_f, int(nxt["f"]) - transition // 2), min(int(p["f1"]), int(nxt["f"]) + transition // 2)
            if a > cur_f:
                out.append(
                    _screen_move(
                        p, k, cur_f, a, cur["zoom"], cur["zoom"], cur["centre"], cur["centre"], "hold", head, cur["score"]
                    )
                )
            if b > a:
                out.append(
                    _screen_move(
                        p, k, a, b, cur["zoom"], nxt["zoom"], cur["centre"], nxt["centre"], "ease-in-out", head, nxt["score"]
                    )
                )
            cur_f, cur = b, nxt
        if int(p["f1"]) > cur_f:
            out.append(
                _screen_move(
                    p, k, cur_f, int(p["f1"]), cur["zoom"], cur["zoom"], cur["centre"], cur["centre"], "hold", head, cur["score"]
                )
            )
    assign_ids(out, lambda _m: "move")
    for m in out:
        m.pop("_ord", None)
    return out


def screen_plan(
    ctx: Ctx, ing: dict, edl: dict, analysis: dict, words: list[dict], head: float, src: tuple[int, int], fps: float
) -> tuple[dict, list[dict], set[int]]:
    """Analyze the screen rush once and return its artifact body, absolute moves, and screen piece indices."""
    mode = str(ctx.p("screen.reframe", "auto"))
    base = {
        "enabled": mode != "off",
        "reframe": mode,
        "crop_chrome": bool(ctx.p("screen.crop_chrome", True)),
        "max_zoom": float(ctx.p("screen.max_zoom", 2.5)),
        "source_size": list(src),
        "content_rect": [0, 0, src[0], src[1]],
        "samples": [],
        "segments": [],
        "warnings": [],
    }
    if mode == "off" or not edl.get("pieces") or not Path(str(ing.get("main") or "")).is_file():
        return base, [], set()
    main = (analysis.get("rushes") or {}).get("main") or {}
    faces = main.get("faces") or []
    known_faces = bool(main.get("face_engine"))
    screen_pieces = {
        k for k, p in enumerate(edl["pieces"]) if not known_faces or not _has_face(faces, float(p["src0"]), float(p["src1"]))
    }
    points = _candidate_points(edl["pieces"], screen_pieces)
    if not points:
        return base, [], set()
    path = Path(ing["main"])
    off = float((ing.get("offsets") or {}).get("main") or 0.0)
    frames = [_decode_screen_frame(path, q["src"] + off, src) for q in points]
    valid = [(q, f) for q, f in zip(points, frames) if f is not None]
    if not valid:
        base["warnings"].append("screen analysis could not decode a sampled frame")
        return base, [], set()
    # OCR all selected target frames when the optional stack is present; otherwise boxes are empty and geometry wins.
    boxes, engines = [], []
    for _q, frame in valid:
        b, engine = ocr_boxes(frame) if src[0] >= 1280 else ([], "heuristic")
        boxes.append(b)
        engines.append(engine)
    chrome_idx = np.linspace(0, len(valid) - 1, min(SCREEN_CHROME_SAMPLES, len(valid))).round().astype(int)
    chrome_frames = [valid[i][1] for i in sorted(set(chrome_idx))]
    chrome_boxes = [boxes[i] for i in sorted(set(chrome_idx))]
    detected = median_chrome_bounds(chrome_frames, chrome_boxes)
    pw, ph = valid[0][1].size
    explicit_screen = bool(ing.get("cam")) or str(ctx.p("picture.layout", "single")) == "pip"
    definitely_screen = (
        explicit_screen or (known_faces and bool(screen_pieces)) or detected["detected"] or sum(map(len, boxes)) >= 3
    )
    if not definitely_screen:
        base["warnings"].append("screen layout was not confirmed (no camera role, face-free track, chrome or OCR UI)")
        return base, [], set()
    proxy_rect = detected["content"] if base["crop_chrome"] else [0, 0, pw, ph]
    sx, sy = src[0] / pw, src[1] / ph
    base["content_rect"] = [
        round(proxy_rect[0] * sx),
        round(proxy_rect[1] * sy),
        round(proxy_rect[2] * sx),
        round(proxy_rect[3] * sy),
    ]
    base["chrome"] = {**detected, "content": base["content_rect"]}
    base["ocr_engine"] = "tesseract" if "tesseract" in engines else "heuristic"
    chrome_scale = max(pw / max(1, proxy_rect[2]), ph / max(1, proxy_rect[3]))
    quality_cap = max(1.0, base["max_zoom"] * min(1.0, src[0] / 3840, src[1] / 2160))
    max_zoom = max(chrome_scale, quality_cap)
    planned = []
    prev_gray = None
    for (q, frame), b in zip(valid, boxes):
        heights = sorted(float(x["box"][3]) for x in b if not x["box"][1] < proxy_rect[1])
        line = heights[len(heights) // 2] if heights else None
        readable = SCREEN_TEXT_SHARE / max(1e-9, line / ph) if line else (1.6 if src[0] >= 3000 else 1.0)
        desired = min(max_zoom, max(chrome_scale, readable, 1.6 if src[0] >= 3000 else 1.0))
        gray = np.asarray(frame.convert("L"), np.float32)
        changed = None if prev_gray is None else np.clip(np.abs(gray - prev_gray) / 48.0, 0, 1)
        prev_gray = gray
        picked = select_salient_region(
            frame,
            proxy_rect,
            desired,
            boxes=b,
            terms=_terms(words, q["src"]),
            changed=changed,
            overlay_box=_overlay_box(ctx),
            aspect=src[0] / max(1, src[1]),
        )
        zoom = min(max_zoom, max(chrome_scale, float(picked["zoom"])))
        centre = clamp_centre(tuple(picked["centre"]), zoom)
        planned.append({**q, "t": q["out"], "zoom": zoom, "centre": list(centre), "score": picked["score"], "line_px": picked["line_px"], "ocr_words": picked["ocr_words"]})  # fmt: skip
    planned = [
        q
        for k in sorted(screen_pieces)
        for q in smooth_reframes([x for x in planned if int(x["piece"]) == k], min_interval_s=SCREEN_REFLOW_S, max_zoom=max_zoom)
    ]
    moves = _moves_for_targets(edl["pieces"], planned, head, fps)
    base["samples"] = [
        {
            "src_t": round(q["src"], 3),
            "out_t": round(q["out"], 3),
            "piece": q["piece"],
            "ocr_words": q["ocr_words"],
            "line_px": q["line_px"],
        }
        for q in planned
    ]
    base["segments"] = [
        {
            "f0": m["f0"],
            "f1": m["f1"],
            "piece": m["piece"],
            "zoom0": m["scale0"],
            "zoom1": m["scale1"],
            "centre": m["centre"],
            "ease": m["ease"],
        }
        for m in moves
    ]
    return base, moves, screen_pieces


@stage(
    "moves",
    reads=[
        "moves",
        "screen",
        "render.width",
        "render.height",
        "picture.layout",
        "camoverlay.enabled",
        "camoverlay.corner",
        "camoverlay.size",
        "camoverlay.margin",
        "layout.transition_s",
    ],
    inputs=_inputs,
    outputs=["work/moves.json", "work/screen.json"],
    needs=[*(f"work/{n}.json" for n in (*INPUTS, "broll", "cards", "layout")), "work/voice.wav"],
    writes=["work/edits_moves.json"],
    tool="ffmpeg",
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
    screen_doc, screen_moves, screen_pieces = screen_plan(ctx, ing, edl, an, words, head, src, fps)
    if screen_moves:
        plan.moves = [
            m
            for m in plan.moves
            if not (int(m.get("piece", -1)) in screen_pieces and m.get("kind") in ("ken-burns", "cut-cover"))
        ] + screen_moves
        plan.moves.sort(key=lambda m: (int(m["f0"]), int(m["f1"]), str(m["kind"])))
        # The screen path itself covers a cut when its framing changes there. A held salient view is an intentional
        # exemption; a dissolve planned by the existing cut-cover path remains authoritative.
        segs = M.segments(plan.moves)
        sc, _cx, _cy = M.sample(segs, int(plan.frames)) if plan.frames else ([], [], [])
        dissolved = {int(d["f"]) for d in plan.dissolves}
        for cut in plan.cuts:
            f = int(cut["f"])
            if not cut.get("screen") or f in dissolved:
                continue
            if sc and 0 < f < len(sc) and abs(sc[f] - sc[f - 1]) >= M.MIN_STEP - 1e-9:
                cut["exempt"] = None
                cut["coverage"] = "screen-reframe"
            else:
                cut["exempt"] = "screen reframe holds the salient region across this cut"
                cut.pop("coverage", None)
    plan.warnings.extend(screen_doc.get("warnings") or [])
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
    doc["screen_max_zoom"] = float(screen_doc["max_zoom"])
    write_artifact(ctx.w("screen.json"), "screen", screen_doc)
    write_artifact(ctx.w("moves.json"), "moves", doc)
    kinds = {}
    for m in plan.moves:
        kinds[m["kind"]] = kinds.get(m["kind"], 0) + 1
    log(
        f"moves ({style}): {len(plan.moves)} move(s) {kinds or ''}, headroom {head:.2f}x, "
        f"{sum(c['exempt'] is None for c in plan.cuts)}/{len(plan.cuts)} jump cuts covered"
        + (f"; {'; '.join(plan.warnings)}" if plan.warnings else "")
    )
