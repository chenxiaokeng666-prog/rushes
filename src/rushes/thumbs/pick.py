"""Which real frames become thumbnails (ADR 0010).

``pick_frames(analysis, rush, n, words=None, measure=None) -> list[float]``: up to ``n`` times **in the rush's own
time** (the analysis track is in take time; the rush's ``offset`` is added back), at least ``MIN_GAP_S`` apart.

With a face track (the ``analyze`` stage):

1. **Eye contact, as a normal hard gate.** Iris position inside both eye outlines is used when Face Landmarker provides it.
   Otherwise head yaw/pitch is combined with bilateral eye-region symmetry; pose-only is the last deterministic
   fallback. A camera beside the screen may give the take a small constant yaw, so pose combines absolute frontalness
   with distance from the take's usual lens pose. Only the explicitly recorded closed-mouth last resort may relax it.
2. **Candidates spread over the take:** the take is cut into ``CANDIDATES`` time bins and each bin keeps its best
   sample (look, face size, and a bonus when the moment is a pause between words or just after a sentence end, from
   ``words``, where the mouth is at rest); a candidate within ``GAP_SNAP_S`` of a word gap moves into it.
3. **Eyes open, mouth closed and brow relaxed, relative to the take.** ``measure(t, rgb)`` returns EAR, MAR, iris
   gaze, eye symmetry, smile, cheek raise, jaw opening, and brow geometry/blendshapes. A blink, MAR over the closed-mouth
   limit, ``jawOpen`` over 0.25, or a brow furrow is rejected. Brow furrow combines ``browDown`` with inner-brow
   distance and brow height against the take's neutral baseline. Closed-mouth smiles rank first, then a confident
   closed-mouth neutral with eye contact. Pauses are searched densely because that is where closed mouths occur; an
   open mouth is never rewarded merely because its timestamp falls in a transcript gap. On each decoded frame, EAR
   is the smaller eye aspect ratio of the two eyes (the six-point formula on MediaPipe Face
   Landmarker points 33/160/158/133/153/144 and 362/385/387/263/373/380), MAR the inner-lip gap over the mouth width
   (points 13-14 over 78-308), smile the landmarker's mouthSmile blendshapes. The take's median and MAD of EAR and MAR
   come from a sparse sample of ``SAMPLE`` face frames plus the candidates. A candidate with EAR under ``EAR_REJECT``
   x median is rejected (a blink or a squint), the rest are weighted by ``clip(EAR / median, 0, 1)``; MAR above
   the fixed closed-mouth limit is rejected. Each candidate first moves to the best of ``NUDGE_S`` offsets by this
   weight. If every flattering expression fails, the last resort relaxes brow, blink and eye-contact gates across the
   take's time bins and pauses, but still requires the best **closed-mouth** frame; a mid-syllable frame is never returned.
4. Ranked by eye-contact squared x expression-energy squared x pause x sharpness x exposure x motion clarity. The
   first pass keeps expressions apart by a normalised landmark/blendshape embedding as well as ``MIN_GAP_S``; only
   when the take has no three distinct expressions does it fill from the remaining flattering frames. Each pick is
   then refined to the best of the ``REFINE`` source frames on either side by EAR (mouth penalty kept).

``measure`` defaults to the MediaPipe Face Landmarker (``rushes models fetch mediapipe-face-landmarker``, the face
extra); without it, a YuNet fallback (eye openness as the luma contrast of a patch at each eye point, mouth not
measured), relative to the median in the same way; with neither, the expression terms are left out. Without any face
sample the picker falls back to sharp, well-exposed frames over the analysed span, preferring pauses.
"""

from __future__ import annotations

import functools
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from ..util import log

MIN_GAP_S = 2.0
POSE_FLOOR = 0.06  # pose proxies are 0..1: at least this much spread before a deviation counts
MIN_LOOK = 0.3
CANDIDATES = 24
SAMPLE = 16  # face frames sampled across the take for the EAR / MAR medians
SCORE_W = 320  # sharpness is measured at this width
MEASURE_W = 960  # frames are decoded this wide for the landmarker
EAR_REJECT = 0.75
MOUTH_SPREAD_FLOOR = 0.005  # landmark noise must not make a nearly constant mouth's MAD hypersensitive
MAR_OPEN = 0.12  # inner-lip gap / mouth width: above this is visibly mid-syllable, even in a transcript pause
JAW_OPEN_MAX = 0.25
BROW_FURROW_MAX = 0.35
NUDGE_S = (-0.4, -0.2, 0.0, 0.2, 0.4)  # each candidate also tries these offsets (mouths change within a word)
PAUSE_DENSE_S = (-0.24, -0.12, 0.0, 0.12, 0.24)
PAUSE_BONUS = 1.25
GAP_MIN_S = 0.12  # a pause between words at least this long counts
SENTENCE_TAIL_S = 0.6  # this long after a sentence-ending word counts as a pause
GAP_SNAP_S = 0.5
REFINE = 2  # source frames on either side tried when refining a pick
EXPRESSION_DISTANCE = 0.08  # RMS distance of normalised landmark/blendshape vectors
YAW_FRONTAL = 0.35
PITCH_FRONTAL = 0.5
IRIS_GAZE_MAX = 0.42  # iris-centre displacement in eye-half-widths; beyond this is a definite side-look
EYE_SYMMETRY_MIN = 0.55

LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)
LANDMARKER_MODEL = "mediapipe-face-landmarker"

Measure = Callable[[float, np.ndarray], "dict | None"]
_WARNED: set[str] = set()


# ------------------------------------------------------------------------------------------------- frames
def grab_rgb(src: Path | str, t: float, w: int = MEASURE_W) -> np.ndarray | None:
    """The frame at rush time ``t`` as RGB, ``w`` px wide (never upscaled)."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{max(0.0, t):.3f}", "-i", str(src), "-frames:v", "1"]
    cmd += ["-vf", f"scale='min({w},iw)':-2", "-f", "image2pipe", "-c:v", "png", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    if not raw:
        return None
    import io  # noqa: PLC0415

    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))


def quality(rgb: np.ndarray) -> dict:
    """Laplacian sharpness, exposure and directional motion clarity, plus their combined quality ``q``."""
    im = Image.fromarray(rgb).convert("L")
    w, h = im.size
    g = np.asarray(im.resize((SCORE_W, max(3, round(h * SCORE_W / w))), Image.BOX), np.float32)
    lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    sharp = float(lap.var())
    expo = max(0.05, 1.0 - abs(float(g.mean()) - 120.0) / 120.0)
    gx, gy = float(np.var(np.diff(g, axis=1))), float(np.var(np.diff(g, axis=0)))
    isotropy = min(gx, gy) / max(1e-6, max(gx, gy))
    # A blurred frame loses Laplacian energy; a directional smear also loses detail across one axis. Keep the latter a
    # gentle term because a sharp UI or striped shirt can legitimately be directional.
    motion_clarity = float(np.clip(np.log1p(sharp) / np.log1p(80.0), 0.15, 1.0) * (0.82 + 0.18 * np.sqrt(isotropy)))
    return {
        "sharpness": sharp,
        "exposure": expo,
        "motion_clarity": motion_clarity,
        "q": float(np.log1p(sharp) * expo * motion_clarity),
    }


def frame_scores(src: Path | str, times: list[float], w: int = SCORE_W) -> dict[float, dict]:
    """``quality`` of the frame at each rush time."""
    out = {}
    for t in times:
        rgb = grab_rgb(src, t, w)
        if rgb is not None:
            out[t] = quality(rgb)
    return out


# ------------------------------------------------------------------------------------------------- expression
def ear6(p: np.ndarray, idx: tuple[int, ...]) -> float:
    p1, p2, p3, p4, p5, p6 = (p[i] for i in idx)
    den = 2.0 * float(np.linalg.norm(p1 - p4))
    return (float(np.linalg.norm(p2 - p6)) + float(np.linalg.norm(p3 - p5))) / den if den > 1e-6 else 0.0


def expression(points: np.ndarray, blend: dict[str, float] | None = None) -> dict:
    """Eye/mouth geometry, iris gaze, expressive blendshapes and a scale-free landmark embedding."""
    ears = (ear6(points, LEFT_EYE), ear6(points, RIGHT_EYE))
    ear = min(ears)
    width = float(np.linalg.norm(points[78] - points[308]))
    mar = float(np.linalg.norm(points[13] - points[14])) / width if width > 1e-6 else 0.0
    symmetry = min(ears) / max(ears) if max(ears) > 1e-6 else None
    gaze = None
    if len(points) >= 478:
        offsets = []
        for eye, iris in ((LEFT_EYE, range(468, 473)), (RIGHT_EYE, range(473, 478))):
            a, b = points[eye[0]], points[eye[3]]
            half = 0.5 * float(np.linalg.norm(a - b))
            if half <= 1e-6:
                continue
            centre = (a + b + points[eye[1]] + points[eye[2]] + points[eye[4]] + points[eye[5]]) / 6
            ic = points[list(iris)].mean(0)
            offsets.append(float(np.linalg.norm(ic - centre)) / half)
        if len(offsets) == 2:
            gaze = float(np.mean(offsets))
    mouth_mid = (points[13] + points[14]) / 2
    corner_mid = (points[61] + points[291]) / 2
    smile = float(np.clip(((mouth_mid[1] - corner_mid[1]) / max(width, 1e-6) - 0.01) / 0.08, 0.0, 1.0))
    smile_method = "geometry"
    surprise = cheek = jaw_open = brow_raise = brow_down = None
    if blend:
        if "mouthSmileLeft" in blend or "mouthSmileRight" in blend:
            smile = (blend.get("mouthSmileLeft", 0.0) + blend.get("mouthSmileRight", 0.0)) / 2
            smile_method = "blendshape"
        cheek = (blend.get("cheekSquintLeft", 0.0) + blend.get("cheekSquintRight", 0.0)) / 2
        eye_wide = (blend.get("eyeWideLeft", 0.0) + blend.get("eyeWideRight", 0.0)) / 2
        jaw_open = blend.get("jawOpen", 0.0)
        brow_raise = blend.get("browInnerUp", 0.0)
        brow_down = (blend.get("browDownLeft", 0.0) + blend.get("browDownRight", 0.0)) / 2
        surprise = (eye_wide + jaw_open) / 2  # raised brows alone are not an expressive thumbnail
    centre = (points[33] + points[263]) / 2
    scale = max(1e-6, float(np.linalg.norm(points[33] - points[263])))
    brow_distance = float(np.linalg.norm(points[107] - points[336])) / scale
    brow_height = float(((points[133, 1] - points[107, 1]) + (points[362, 1] - points[336, 1])) / (2 * scale))
    idx = (10, 33, 133, 159, 145, 263, 362, 386, 374, 61, 291, 78, 308, 13, 14, 152)
    embedding = ((points[list(idx)] - centre) / scale).reshape(-1).astype(float).tolist()
    embedding += [float(smile or 0.0), float(cheek or 0.0), float(surprise or 0.0)]
    return {
        "ear": ear,
        "mar": mar,
        "gaze": gaze,
        "eye_symmetry": symmetry,
        "smile": smile,
        "smile_method": smile_method,
        "cheek": cheek,
        "jaw_open": jaw_open,
        "brow_raise": brow_raise,
        "brow_down": brow_down,
        "brow_distance": brow_distance,
        "brow_height": brow_height,
        "surprise": surprise,
        "embedding": embedding,
    }


def _landmarker_measure() -> Measure | None:
    import importlib.util  # noqa: PLC0415

    if importlib.util.find_spec("mediapipe") is None:
        return None
    try:
        from ..models import model_path  # noqa: PLC0415

        path = model_path(LANDMARKER_MODEL)
    except Exception:  # noqa: BLE001 - not downloaded
        return None
    import mediapipe as mp  # noqa: PLC0415
    from mediapipe.tasks.python import BaseOptions, vision  # noqa: PLC0415

    opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(path)), num_faces=1, output_face_blendshapes=True
    )
    lm = vision.FaceLandmarker.create_from_options(opts)

    def measure(t: float, rgb: np.ndarray) -> dict | None:
        H, W = rgb.shape[:2]
        r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if not r.face_landmarks:
            return None
        pts = np.array([(q.x * W, q.y * H) for q in r.face_landmarks[0]], np.float32)
        blend = {c.category_name: c.score for c in r.face_blendshapes[0]} if r.face_blendshapes else None
        return expression(pts, blend)

    measure.close = lm.close  # type: ignore[attr-defined]
    measure.name = "mediapipe-face-landmarker"  # type: ignore[attr-defined]
    return measure


def _yunet_measure() -> Measure | None:
    from ..engines import face as F  # noqa: PLC0415

    if not F._yunet_probe("cpu"):  # noqa: SLF001
        return None
    sess = F._yunet_session(str(F._model(F.YUNET_MODEL)), "cpu")  # noqa: SLF001

    def measure(t: float, rgb: np.ndarray) -> dict | None:
        faces = F.yunet_detect(sess, rgb, 0.6, 0.3)
        if not faces or not faces[0][1]:
            return None
        box, pts = faces[0]
        g = np.asarray(Image.fromarray(rgb).convert("L"), np.float32)
        span = abs(pts["eye_a"][0] - pts["eye_b"][0])
        r = max(2, int(0.18 * span))
        opens = []
        for e in (pts["eye_a"], pts["eye_b"]):
            x, y = int(e[0]), int(e[1])
            patch = g[max(0, y - r) : y + r, max(0, x - r) : x + r]
            if patch.size:
                opens.append(float(np.abs(np.diff(patch, axis=0)).mean()))  # lids and iris: vertical luma steps
        symmetry = min(opens) / max(opens) if len(opens) == 2 and max(opens) > 1e-6 else None
        return {"ear": min(opens) if opens else None, "mar": None, "gaze": None, "eye_symmetry": symmetry, "smile": None}

    measure.name = "yunet-points"  # type: ignore[attr-defined]
    return measure


def default_measure() -> Measure | None:
    """The MediaPipe Face Landmarker measure, else the YuNet-points fallback, else None."""
    landmarker = _landmarker_measure()
    if landmarker is not None:
        return landmarker
    yunet = _yunet_measure()
    key = "landmarker" if yunet is not None else "expression"
    if key not in _WARNED:
        if yunet is not None:
            log(
                "WARNING: thumbnails: MediaPipe Face Landmarker/model unavailable; eye openness uses YuNet and "
                "smile/surprise/expression-distance scoring is reduced (install rushes[face] and fetch mediapipe-face-landmarker)"
            )
        else:
            log(
                "WARNING: thumbnails: no optional face landmark engine is available; using analyzed pose plus sharpness/exposure "
                "only (install rushes[face] and fetch mediapipe-face-landmarker)"
            )
        _WARNED.add(key)
    return yunet


def _stats(v: list[float]) -> tuple[float, float] | None:
    a = np.array([x for x in v if x is not None], float)
    if not len(a):
        return None
    med = float(np.median(a))
    return med, max(1e-6, 1.4826 * float(np.median(np.abs(a - med))))


def _neutral_stats(v: list[float]) -> tuple[float, float] | None:
    """Upper-middle geometry is the relaxed baseline: furrowing only makes these two brow measures smaller."""
    stats = _stats(v)
    if stats is None:
        return None
    a = np.asarray(v, float)
    return float(np.percentile(a, 65)), max(stats[1], 0.008)


# ------------------------------------------------------------------------------------------------- pauses
def pause_at(t: float, words: list[dict] | None) -> bool:
    """True when take time ``t`` falls in a pause between words or just after a sentence end."""
    if not words:
        return False
    for w in words:
        if float(w["t0"]) <= t <= float(w["t1"]):
            return False
    for a, b in zip(words, words[1:]):
        if float(a["t1"]) <= t <= float(b["t0"]) and float(b["t0"]) - float(a["t1"]) >= GAP_MIN_S:
            return True
    for w in words:
        if str(w.get("w", "")).rstrip().endswith((".", "?", "!")) and float(w["t1"]) <= t <= float(w["t1"]) + SENTENCE_TAIL_S:
            return True
    return t > float(words[-1]["t1"]) or t < float(words[0]["t0"])


def snap_to_pause(t: float, words: list[dict] | None) -> float:
    """The middle of the nearest pause within ``GAP_SNAP_S`` of ``t`` (or ``t``)."""
    if not words or pause_at(t, words):
        return t
    best = None
    for a, b in zip(words, words[1:]):
        g0, g1 = float(a["t1"]), float(b["t0"])
        if g1 - g0 >= GAP_MIN_S:
            mid = (g0 + g1) / 2
            if abs(mid - t) <= GAP_SNAP_S and (best is None or abs(mid - t) < abs(best - t)):
                best = mid
    return round(best, 3) if best is not None else t


def pause_candidates(words: list[dict] | None, t0: float, t1: float) -> list[float]:
    """Dense take-time samples around real word gaps and sentence tails, clipped to the analyzed face span."""
    if not words:
        return []
    centres = []
    for a, b in zip(words, words[1:]):
        g0, g1 = float(a["t1"]), float(b["t0"])
        if g1 - g0 >= GAP_MIN_S:
            centres.append((g0 + g1) / 2)
    centres += [float(w["t1"]) + min(0.18, SENTENCE_TAIL_S / 2) for w in words if str(w.get("w", "")).endswith((".", "?", "!"))]
    return sorted({round(c + d, 3) for c in centres for d in PAUSE_DENSE_S if t0 <= c + d <= t1})


# ------------------------------------------------------------------------------------------------- picking
def _rush_entry(analysis: dict, rush: Path) -> dict:
    rushes = analysis.get("rushes") or {}
    for r in rushes.values():
        if r.get("rush") == Path(rush).name:
            return r
    return rushes.get("main") or {}


def _spread(v: np.ndarray) -> float:
    return max(POSE_FLOOR, 1.4826 * float(np.median(np.abs(v - np.median(v)))))


def look_scores(faces: list[dict]) -> list[float]:
    """Eye contact combining the take's usual lens pose with an absolute near-frontal preference."""
    yaws = np.array([s["yaw"] for s in faces if s.get("yaw") is not None], float)
    pitches = np.array([s["pitch"] for s in faces if s.get("pitch") is not None], float)
    my, sy = (float(np.median(yaws)), _spread(yaws)) if len(yaws) else (0.0, 1.0)
    mp_, sp = (float(np.median(pitches)), _spread(pitches)) if len(pitches) else (0.0, 1.0)
    out = []
    for s in faces:
        dy = 0.0 if s.get("yaw") is None else (s["yaw"] - my) / sy
        dp = 0.0 if s.get("pitch") is None else (s["pitch"] - mp_) / sp
        relative = float(np.exp(-(dy * dy + dp * dp) / 2))
        ay = 0.0 if s.get("yaw") is None else float(s["yaw"]) / YAW_FRONTAL
        ap = 0.0 if s.get("pitch") is None else float(s["pitch"]) / PITCH_FRONTAL
        frontal = float(np.exp(-(ay * ay + ap * ap) / 2))
        out.append(float(np.sqrt(relative * frontal)))
    return out


def _spaced(ranked: list[float], n: int, gap: float) -> list[float]:
    out: list[float] = []
    for t in ranked:
        if all(abs(t - q) >= gap for q in out):
            out.append(t)
        if len(out) == n:
            break
    return out


@functools.cache
def _src_fps(rush: str) -> float:
    from ..media import fps_of, probe, video_stream  # noqa: PLC0415

    try:
        return float(fps_of(video_stream(probe(Path(rush))) or {})) or 25.0
    except Exception:  # noqa: BLE001
        return 25.0


def eye_contact(m: dict | None, pose: float) -> dict:
    """Hard eye-contact decision and score: iris first, pose plus eye symmetry as the fallback."""
    symmetry = None if not m else m.get("eye_symmetry")
    gaze = None if not m else m.get("gaze")
    if gaze is not None:
        score = float(np.exp(-0.5 * (float(gaze) / 0.26) ** 2) * np.sqrt(max(0.0, pose)))
        return {
            "pass": bool(float(gaze) <= IRIS_GAZE_MAX and pose >= 0.20),
            "score": score,
            "method": "iris-landmarks",
            "iris_offset": round(float(gaze), 4),
            "eye_symmetry": None if symmetry is None else round(float(symmetry), 4),
        }
    sym_ok = symmetry is None or float(symmetry) >= EYE_SYMMETRY_MIN
    sym_score = 0.82 if symmetry is None else float(np.clip(symmetry, 0.0, 1.0))
    return {
        "pass": bool(pose >= MIN_LOOK and sym_ok),
        "score": float(pose * sym_score),
        "method": "pose-eye-symmetry" if symmetry is not None else "pose-only",
        "iris_offset": None,
        "eye_symmetry": None if symmetry is None else round(float(symmetry), 4),
    }


def _brow_state(m: dict, brow: dict[str, tuple[float, float] | None] | None) -> dict:
    """Auditable furrow estimate from blendshapes and deviations below the take's neutral brow geometry."""
    down = m.get("brow_down")
    inner_up = m.get("brow_raise")
    blend_furrow = max(0.0, float(down or 0.0) - 0.35 * float(inner_up or 0.0))
    terms = [blend_furrow]
    for key in ("brow_distance", "brow_height"):
        stats = (brow or {}).get(key)
        value = m.get(key)
        if stats is None or value is None:
            continue
        baseline, spread = stats
        z = (baseline - float(value)) / max(spread, 0.008)
        terms.append(float(np.clip((z - 1.5) / 2.0, 0.0, 1.0)))
    furrow = max(terms)
    return {
        "pass": bool(furrow <= BROW_FURROW_MAX),
        "furrow": round(furrow, 4),
        "down": None if down is None else round(float(down), 4),
        "inner_up": None if inner_up is None else round(float(inner_up), 4),
        "inner_distance": None if m.get("brow_distance") is None else round(float(m["brow_distance"]), 4),
        "height": None if m.get("brow_height") is None else round(float(m["brow_height"]), 4),
    }


def expression_score(
    m: dict | None,
    ear: tuple | None,
    mar: tuple | None,
    brow: dict[str, tuple[float, float] | None] | None = None,
    *,
    between_words: bool = False,
    closed_mouth_fallback: bool = False,
) -> dict:
    """Hard expression gate. Smiles win; the last resort may relax every gate except an open mouth."""
    if not m:
        return {
            "pass": True,
            "score": 0.72,
            "energy": 0.0,
            "eyes": None,
            "mar": None,
            "mouth_rel": None,
            "mouth_open": None,
            "smile": None,
            "brow": None,
        }
    eyes = 1.0
    if ear and m.get("ear") is not None:
        r = m["ear"] / ear[0] if ear[0] > 1e-9 else 1.0
        if r < EAR_REJECT and not closed_mouth_fallback:
            return {
                "pass": False,
                "score": 0.0,
                "energy": 0.0,
                "eyes": round(float(r), 4),
                "mar": m.get("mar"),
                "mouth_rel": None,
                "mouth_open": False,
                "smile": m.get("smile"),
                "brow": _brow_state(m, brow),
                "reason": "blink",
            }
        eyes = float(np.clip(r, 0.12 if closed_mouth_fallback else 0.0, 1.0))
    mouth_rel = None
    if mar and m.get("mar") is not None:
        spread = max(mar[1], MOUTH_SPREAD_FLOOR, 0.05 * mar[0])
        rel = (m["mar"] - mar[0]) / spread  # 0 = this speaker's usual mouth, negative = more closed
        mouth_rel = float(rel)
    mar_value = m.get("mar")
    jaw = m.get("jaw_open")
    mouth_open = bool((mar_value is not None and float(mar_value) > MAR_OPEN) or (jaw is not None and float(jaw) > JAW_OPEN_MAX))
    brow_state = _brow_state(m, brow)
    smile = max(
        float(np.clip(m.get("smile") or 0.0, 0.0, 1.0)),
        0.75 * float(np.clip(m.get("cheek") or 0.0, 0.0, 1.0)),
    )
    energy = smile
    common = {
        "energy": round(energy, 4),
        "eyes": round(eyes, 4),
        "mar": None if mar_value is None else round(float(mar_value), 4),
        "mouth_rel": None if mouth_rel is None else round(mouth_rel, 4),
        "mouth_open": mouth_open,
        "jaw_open": None if jaw is None else round(float(jaw), 4),
        "smile": None if m.get("smile") is None else round(float(m["smile"]), 4),
        "smile_method": m.get("smile_method"),
        "brow": brow_state,
        "pause": bool(between_words),
    }
    if mouth_open:
        return {"pass": False, "score": 0.0, **common, "reason": "open_mouth"}
    if not brow_state["pass"] and not closed_mouth_fallback:
        return {"pass": False, "score": 0.0, **common, "reason": "brow_furrow"}
    score = eyes * (0.72 + 1.28 * energy)
    if closed_mouth_fallback and not brow_state["pass"]:
        score *= 0.55
    return {"pass": True, "score": float(score), **common, "expression": "smile" if smile >= 0.25 else "neutral"}


def expression_weight(m: dict | None, ear: tuple | None, mar: tuple | None, *, between_words: bool = False) -> float:
    """Compatibility scalar for callers/tests; ``expression_score`` supplies the auditable components."""
    return float(expression_score(m, ear, mar, between_words=between_words)["score"])


def expression_distance(a: dict | None, b: dict | None) -> float | None:
    """RMS landmark/blendshape distance, or a compact metric-vector fallback."""
    if not a or not b:
        return None
    if a.get("embedding") is not None and b.get("embedding") is not None:
        x, y = np.asarray(a["embedding"], float), np.asarray(b["embedding"], float)
        if x.shape == y.shape and x.size:
            return float(np.sqrt(np.mean((x - y) ** 2)))
    pairs = [
        (float(a[k]), float(b[k])) for k in ("ear", "mar", "smile", "surprise") if a.get(k) is not None and b.get(k) is not None
    ]
    return float(np.sqrt(np.mean([(x - y) ** 2 for x, y in pairs]))) if pairs else None


def pick_frames(
    analysis: dict, rush: Path, n: int, words: list[dict] | None = None, measure: Measure | None | bool = True
) -> list[float]:
    """Up to ``n`` rush times of eyes-to-camera, eyes-open, energetic sharp real frames (see the module doc).
    ``words``: the take's words (take time) for pause preference; ``measure``: an expression measure, ``True`` for
    `default_measure`, ``None``/``False`` for none."""
    return [float(row["t"]) for row in pick_frame_scores(analysis, rush, n, words, measure)]


def pick_frame_scores(
    analysis: dict, rush: Path, n: int, words: list[dict] | None = None, measure: Measure | None | bool = True
) -> list[dict]:
    """The same picks as :func:`pick_frames`, with the auditable components used to rank every returned frame."""
    if n <= 0:
        return []
    r = _rush_entry(analysis, rush)
    off = float(r.get("offset") or 0.0)
    track = list(r.get("faces") or [])
    faces = [s for s in track if s.get("box")]
    if faces:
        meas = default_measure() if measure is True else (measure or None)
        try:
            return _pick_faces(faces, rush, n, off, words, meas)
        finally:
            close = getattr(meas, "close", None)
            if close:
                close()
    times = sorted({float(s["t"]) for s in track} | {float(a["t"]) for a in r.get("activity") or []})
    if not times:
        return []
    step = max(1, len(times) // CANDIDATES)
    cand = sorted({snap_to_pause(t, words) for t in times[::step]})
    scores = frame_scores(rush, [round(t + off, 3) for t in cand])
    bonus = {round(t + off, 3): (PAUSE_BONUS if pause_at(t, words) else 1.0) for t in cand}
    ranked = sorted(scores, key=lambda t: -scores[t]["q"] * bonus.get(t, 1.0))
    selected = _spaced(ranked, n, MIN_GAP_S) or ranked[:1]
    return [
        {
            "t": round(t, 3),
            "total": round(scores[t]["q"] * bonus.get(t, 1.0), 4),
            "eye_contact": {"pass": False, "score": 0.0, "method": "no-face"},
            "expression": {"pass": False, "score": 0.0, "energy": 0.0},
            "pause": bonus.get(t, 1.0) > 1.0,
            **{k: round(float(scores[t][k]), 4) for k in ("sharpness", "exposure", "motion_clarity")},
        }
        for t in selected
    ]


def _pick_faces(faces: list[dict], rush: Path, n: int, off: float, words: list[dict] | None, meas: Measure | None) -> list[dict]:
    looks = look_scores(faces)
    t0, t1 = float(faces[0]["t"]), float(faces[-1]["t"])
    span = max(1e-6, t1 - t0)
    bins: dict[int, tuple[float, float, dict]] = {}
    fallback_bins: dict[int, tuple[float, float, dict]] = {}
    for lk, s in zip(looks, faces):
        b = min(CANDIDATES - 1, int((float(s["t"]) - t0) / span * CANDIDATES))
        pre = (lk + min(float(s["box"][3]), 0.6)) * (PAUSE_BONUS if pause_at(float(s["t"]), words) else 1.0)
        if b not in fallback_bins or pre > fallback_bins[b][0]:
            fallback_bins[b] = (pre, lk, s)
        if lk < MIN_LOOK:
            continue
        if b not in bins or pre > bins[b][0]:
            bins[b] = (pre, lk, s)
    cand = [(lk, snap_to_pause(float(s["t"]), words)) for _, lk, s in bins.values()]
    fallback_cand = [(lk, snap_to_pause(float(s["t"]), words)) for _, lk, s in fallback_bins.values()]
    for t in pause_candidates(words, t0, t1):
        j = min(range(len(faces)), key=lambda i: abs(float(faces[i]["t"]) - t))
        fallback_cand.append((looks[j], t))
        if looks[j] >= MIN_LOOK:
            cand.append((looks[j], t))
    # The same pause can be reached from a bin snap and from the dense search. Keep the strongest pose for that time.
    by_time: dict[float, float] = {}
    for lk, t in cand:
        key = round(t, 3)
        by_time[key] = max(by_time.get(key, 0.0), lk)
    cand = [(lk, t) for t, lk in sorted(by_time.items())]
    fallback_by_time: dict[float, float] = {}
    for lk, t in fallback_cand:
        key = round(t, 3)
        fallback_by_time[key] = max(fallback_by_time.get(key, 0.0), lk)
    fallback_cand = [(lk, t) for t, lk in sorted(fallback_by_time.items())]
    frames: dict[float, np.ndarray] = {}

    def frame(t: float) -> np.ndarray | None:
        key = round(t + off, 3)
        if key not in frames:
            got = grab_rgb(rush, key)
            if got is None:
                return None
            frames[key] = got
        return frames[key]

    measured: dict[float, dict | None] = {}

    def m_at(t: float) -> dict | None:
        key = round(t, 3)
        if key not in measured:
            rgb = frame(t)
            measured[key] = meas(t + off, rgb) if (meas and rgb is not None) else None
        return measured[key]

    ear = mar = None
    brow: dict[str, tuple[float, float] | None] | None = None
    if meas:
        idx = np.linspace(0, len(faces) - 1, min(SAMPLE, len(faces))).round().astype(int)
        sample = [float(faces[i]["t"]) for i in sorted(set(idx))] + [t for _, t in cand]
        ms = [m_at(t) for t in sample]
        ear = _stats([m["ear"] for m in ms if m and m.get("ear") is not None])
        mar = _stats([m["mar"] for m in ms if m and m.get("mar") is not None])
        brow = {
            key: _neutral_stats([m[key] for m in ms if m and m.get(key) is not None]) for key in ("brow_distance", "brow_height")
        }

    def scored(t: float, lk: float, *, closed_mouth_fallback: bool = False) -> tuple[float, dict, dict | None]:
        m = m_at(t)
        contact = eye_contact(m, lk)
        pause = pause_at(t, words)
        expr = expression_score(m, ear, mar, brow, between_words=pause, closed_mouth_fallback=closed_mouth_fallback)
        rgb = frame(t)
        if rgb is None or (not contact["pass"] and not closed_mouth_fallback) or not expr["pass"]:
            return 0.0, {}, m
        q = quality(rgb)
        pause_weight = PAUSE_BONUS if pause else 1.0
        contact_score = max(0.12, contact["score"]) if closed_mouth_fallback else contact["score"]
        total = contact_score**2 * expr["score"] ** 2 * pause_weight * max(0.01, q["q"])
        record = {
            "t": round(t + off, 3),
            "total": round(float(total), 4),
            "pose": round(float(lk), 4),
            "eye_contact": contact,
            "expression": expr,
            "pause": pause,
            **{k: round(float(q[k]), 4) for k in ("sharpness", "exposure", "motion_clarity")},
        }
        if closed_mouth_fallback:
            record["expression"]["fallback_closed_mouth"] = True
        return float(total), record, m

    if meas and ear:
        nudged = []
        for lk, t in cand:
            opts = [round(t + d, 3) for d in NUDGE_S if t + d >= 0]
            best = max(opts, key=lambda u: (scored(u, lk)[0], -abs(u - t)))
            nudged.append((lk, best))
        cand = nudged
    ranked = []
    for lk, t in cand:
        total, record, measured_at = scored(t, lk)
        if total <= 0:
            continue
        ranked.append((total, t, measured_at, record, lk))
    ranked.sort(key=lambda x: -x[0])
    if meas and len(ranked) < n:
        already = {round(t, 3) for _, t, _, _, _ in ranked}
        fallback = []
        for lk, t in fallback_cand:
            if round(t, 3) in already:
                continue
            total, record, measured_at = scored(t, lk, closed_mouth_fallback=True)
            if total > 0:
                fallback.append((total, t, measured_at, record, lk))
        ranked += sorted(fallback, key=lambda x: -x[0])
    # First keep both time and expression apart. A second pass fills from the remaining flattering frames when the
    # speaker simply did not make enough different expressions; absence of landmarks never costs a candidate.
    picks: list[tuple[float, dict, float]] = []
    picked_m: list[dict | None] = []
    for _score, t, m, record, lk in ranked:
        distances = [expression_distance(m, old) for old in picked_m]
        if all(abs(t - old[0]) >= MIN_GAP_S for old in picks) and all(d is None or d >= EXPRESSION_DISTANCE for d in distances):
            picks.append((t, record, lk))
            picked_m.append(m)
        if len(picks) == n:
            break
    if len(picks) < n:
        for _score, t, m, record, lk in ranked:
            if all(t != old[0] for old in picks) and all(abs(t - old[0]) >= MIN_GAP_S for old in picks):
                picks.append((t, record, lk))
                picked_m.append(m)
            if len(picks) == n:
                break
    if meas and ear:
        dt = 1.0 / _src_fps(str(rush))
        refined = []
        for t, record, lk in picks:
            opts = [t + k * dt for k in range(-REFINE, REFINE + 1)]
            closed_fallback = bool(record.get("expression", {}).get("fallback_closed_mouth"))
            best = max(opts, key=lambda u: (scored(u, lk, closed_mouth_fallback=closed_fallback)[0], -abs(u - t)))
            total, better, _m = scored(best, lk, closed_mouth_fallback=closed_fallback)
            refined.append((best, better, lk) if total > 0 else (t, record, lk))
        picks = refined
    return [record for _t, record, _lk in picks]
