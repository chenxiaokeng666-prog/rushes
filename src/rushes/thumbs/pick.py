"""Which real frames become thumbnails (ADR 0010).

``pick_frames(analysis, rush, n, words=None, measure=None) -> list[float]``: up to ``n`` times **in the rush's own
time** (the analysis track is in take time; the rush's ``offset`` is added back), at least ``MIN_GAP_S`` apart.

With a face track (the ``analyze`` stage):

1. **Eye contact relative to this take's median pose.** A camera beside the screen gives a speaker a constant yaw,
   so "looking at the viewer" is the pose the speaker holds most, not yaw 0. Each face sample's distance from the
   median yaw and pitch, in units of the take's own spread (MAD, floored at ``POSE_FLOOR``), gives a Gaussian
   ``look``; samples under ``MIN_LOOK`` are dropped.
2. **Candidates spread over the take:** the take is cut into ``CANDIDATES`` time bins and each bin keeps its best
   sample (look, face size, and a bonus when the moment is a pause between words or just after a sentence end, from
   ``words``, where the mouth is at rest); a candidate within ``GAP_SNAP_S`` of a word gap moves into it.
3. **Eyes open, mouth at rest, relative to the take.** ``measure(t, rgb)`` returns ``{ear, mar, smile}`` for a
   decoded frame. EAR is the smaller eye aspect ratio of the two eyes (the six-point formula on MediaPipe Face
   Landmarker points 33/160/158/133/153/144 and 362/385/387/263/373/380), MAR the inner-lip gap over the mouth width
   (points 13-14 over 78-308), smile the landmarker's mouthSmile blendshapes. The take's median and MAD of EAR and MAR
   come from a sparse sample of ``SAMPLE`` face frames plus the candidates. A candidate with EAR under ``EAR_REJECT``
   x median is rejected (a blink or a squint), the rest are weighted by ``clip(EAR / median, 0, 1)``; MAR above
   median + 2 robust spreads (mid-word, mouth wide) is rejected, and below that the mouth term rises as the mouth
   closes (``MOUTH_SLOPE`` per spread, between ``MOUTH_MIN`` and ``MOUTH_MAX``: a talker's median mouth is mid-word, so
   "at rest" is below it); smile adds up to ``SMILE_BONUS``. Each candidate first moves to the best of ``NUDGE_S``
   offsets by this weight (a mouth closes and opens within a word).
4. Ranked by near-frontal pose x eyes x mouth x smile/surprise x pause x sharpness x exposure x motion clarity. The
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
MOUTH_SLOPE = 0.25  # per robust spread: a closed mouth gains, an open one loses (a talker's median is mid-word)
MOUTH_MIN, MOUTH_MAX = 0.5, 1.5
MOUTH_SPREAD_FLOOR = 0.005  # landmark noise must not make a nearly constant mouth's MAD hypersensitive
NUDGE_S = (-0.4, -0.2, 0.0, 0.2, 0.4)  # each candidate also tries these offsets (mouths change within a word)
SMILE_BONUS = 0.2
SURPRISE_BONUS = 0.12
PAUSE_BONUS = 1.25
GAP_MIN_S = 0.12  # a pause between words at least this long counts
SENTENCE_TAIL_S = 0.6  # this long after a sentence-ending word counts as a pause
GAP_SNAP_S = 0.5
REFINE = 2  # source frames on either side tried when refining a pick
EXPRESSION_DISTANCE = 0.08  # RMS distance of normalised landmark/blendshape vectors
YAW_FRONTAL = 0.35
PITCH_FRONTAL = 0.5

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
    """EAR, MAR, smile/surprise and a scale-free expression embedding from Face Landmarker points."""
    ear = min(ear6(points, LEFT_EYE), ear6(points, RIGHT_EYE))
    width = float(np.linalg.norm(points[78] - points[308]))
    mar = float(np.linalg.norm(points[13] - points[14])) / width if width > 1e-6 else 0.0
    smile = surprise = None
    if blend:
        smile = (blend.get("mouthSmileLeft", 0.0) + blend.get("mouthSmileRight", 0.0)) / 2
        eye_wide = (blend.get("eyeWideLeft", 0.0) + blend.get("eyeWideRight", 0.0)) / 2
        surprise = (eye_wide + blend.get("browInnerUp", 0.0) + blend.get("jawOpen", 0.0)) / 3
    centre = (points[33] + points[263]) / 2
    scale = max(1e-6, float(np.linalg.norm(points[33] - points[263])))
    idx = (10, 33, 133, 159, 145, 263, 362, 386, 374, 61, 291, 78, 308, 13, 14, 152)
    embedding = ((points[list(idx)] - centre) / scale).reshape(-1).astype(float).tolist()
    embedding += [float(smile or 0.0), float(surprise or 0.0)]
    return {"ear": ear, "mar": mar, "smile": smile, "surprise": surprise, "embedding": embedding}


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
        return {"ear": min(opens) if opens else None, "mar": None, "smile": None}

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


def expression_weight(m: dict | None, ear: tuple | None, mar: tuple | None) -> float:
    """0 = rejected (eyes closing), else the eyes x mouth x smile weight relative to the take."""
    if not m:
        return 1.0
    w = 1.0
    if ear and m.get("ear") is not None:
        r = m["ear"] / ear[0] if ear[0] > 1e-9 else 1.0
        if r < EAR_REJECT:
            return 0.0
        w *= float(np.clip(r, 0.0, 1.0))
    if mar and m.get("mar") is not None:
        spread = max(mar[1], MOUTH_SPREAD_FLOOR, 0.05 * mar[0])
        rel = (m["mar"] - mar[0]) / spread  # 0 = this speaker's usual mouth, negative = more closed
        w *= float(np.clip(1.0 - MOUTH_SLOPE * rel, MOUTH_MIN, MOUTH_MAX))
        if rel > 2:
            return 0.0  # hard reject: a thumbnail never keeps a clearly mid-word mouth merely for diversity
    if m.get("smile") is not None:
        w *= 1.0 + SMILE_BONUS * float(np.clip(m["smile"], 0.0, 1.0))
    if m.get("surprise") is not None:
        w *= 1.0 + SURPRISE_BONUS * float(np.clip(m["surprise"], 0.0, 1.0))
    return w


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
    """Up to ``n`` rush times of eyes-to-camera, eyes-open, mouth-at-rest, sharp real frames (see the module doc).
    ``words``: the take's words (take time) for pause preference; ``measure``: an expression measure, ``True`` for
    `default_measure`, ``None``/``False`` for none."""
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
    return _spaced(ranked, n, MIN_GAP_S) or ranked[:1]


def _pick_faces(faces: list[dict], rush: Path, n: int, off: float, words: list[dict] | None, meas: Measure | None) -> list[float]:
    looks = look_scores(faces)
    t0, t1 = float(faces[0]["t"]), float(faces[-1]["t"])
    span = max(1e-6, t1 - t0)
    bins: dict[int, tuple[float, float, dict]] = {}
    for lk, s in zip(looks, faces):
        if lk < MIN_LOOK:
            continue
        b = min(CANDIDATES - 1, int((float(s["t"]) - t0) / span * CANDIDATES))
        pre = (lk + min(float(s["box"][3]), 0.6)) * (PAUSE_BONUS if pause_at(float(s["t"]), words) else 1.0)
        if b not in bins or pre > bins[b][0]:
            bins[b] = (pre, lk, s)
    cand = [(lk, snap_to_pause(float(s["t"]), words)) for _, lk, s in bins.values()]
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
    if meas:
        idx = np.linspace(0, len(faces) - 1, min(SAMPLE, len(faces))).round().astype(int)
        sample = [float(faces[i]["t"]) for i in sorted(set(idx))] + [t for _, t in cand]
        ms = [m_at(t) for t in sample]
        ear = _stats([m["ear"] for m in ms if m and m.get("ear") is not None])
        mar = _stats([m["mar"] for m in ms if m and m.get("mar") is not None])
    if meas and ear:
        nudged = []
        for lk, t in cand:
            opts = [round(t + d, 3) for d in NUDGE_S if t + d >= 0]
            best = max(
                opts,
                key=lambda u: (expression_weight(m_at(u), ear, mar) * (PAUSE_BONUS if pause_at(u, words) else 1.0), -abs(u - t)),
            )
            nudged.append((lk, best))
        cand = nudged
    ranked = []
    for lk, t in cand:
        rgb = frame(t)
        if rgb is None:
            continue
        w = expression_weight(m_at(t), ear, mar)
        if w <= 0:
            continue
        pause = PAUSE_BONUS if pause_at(t, words) else 1.0
        ranked.append((lk * w * pause * quality(rgb)["q"], t, m_at(t)))
    ranked.sort(key=lambda x: -x[0])
    # First keep both time and expression apart. A second pass fills from the remaining flattering frames when the
    # speaker simply did not make enough different expressions; absence of landmarks never costs a candidate.
    picks: list[float] = []
    picked_m: list[dict | None] = []
    for _score, t, m in ranked:
        distances = [expression_distance(m, old) for old in picked_m]
        if all(abs(t - old) >= MIN_GAP_S for old in picks) and all(d is None or d >= EXPRESSION_DISTANCE for d in distances):
            picks.append(t)
            picked_m.append(m)
        if len(picks) == n:
            break
    if len(picks) < n:
        for _score, t, m in ranked:
            if t not in picks and all(abs(t - old) >= MIN_GAP_S for old in picks):
                picks.append(t)
                picked_m.append(m)
            if len(picks) == n:
                break
    if meas and ear:
        dt = 1.0 / _src_fps(str(rush))
        refined = []
        for t in picks:
            opts = [t + k * dt for k in range(-REFINE, REFINE + 1)]
            best = max(opts, key=lambda u: (expression_weight(m_at(u), ear, mar), -abs(u - t)))
            refined.append(round(best, 3) if expression_weight(m_at(best), ear, mar) > 0 else t)
        picks = refined
    return [round(t + off, 3) for t in picks]
