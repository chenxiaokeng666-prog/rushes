"""The ``face`` port: frames in, face boxes, a landmarks summary and head pose out (DESIGN 8.6, 10.2).

``FaceReq(rush, fps, width)`` -> ``FaceRes(path)``: ``path`` is a JSON Lines file with one object per sampled frame,

    {"t": 0.4, "boxes": [[x, y, w, h, score], ...], "landmarks": {...} | null, "yaw": 0.03 | null, "pitch": -0.1 | null}

``t`` is the frame's time in the rush (frame index / fps); boxes are normalised to the frame (0..1), largest first;
``landmarks`` (largest face only) holds ``eye_l``, ``eye_r`` (image left / right), ``nose`` and ``mouth`` points;
``yaw`` and ``pitch`` are dimensionless head-pose proxies from those points, 0 = facing the camera (see `pose`).

Engines, in ``auto`` order: ``face/yunet`` (YuNet 2023mar ONNX on onnxruntime, decoded with numpy: no OpenCV needed)
and ``face/mediapipe`` (MediaPipe Tasks face detector, BlazeFace short range). Both need the ``face`` extra and their
model (``rushes models fetch yunet`` / ``mediapipe-face-detector``). ``fake_engine`` builds a weightless test engine.
"""

from __future__ import annotations

import functools
import importlib.util
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..events import tick
from ..ffpipe import Pipe
from ..media import fps_rational, probe, video_stream
from .ports import EngineCtx, EngineError, FnEngine, Manifest, Port


@dataclass(frozen=True)
class FaceReq:
    rush: Path
    fps: float
    width: int


@dataclass(frozen=True)
class FaceRes:
    path: Path


FACE: Port[FaceReq, FaceRes] = Port("face")

_PARAMS = {
    "min_score": {
        "type": "number",
        "minimum": 0,
        "maximum": 1,
        "default": 0.6,
        "description": "Detection confidence below which a face is ignored.",
    },
    "nms": {
        "type": "number",
        "minimum": 0,
        "maximum": 1,
        "default": 0.3,
        "description": "Overlap (IoU) above which two detections count as the same face.",
    },
}

# Registry model ids, with the pinned sha256 prefix so a reviewed model change changes the engine fingerprint.
YUNET_MODEL = "yunet"
MEDIAPIPE_MODEL = "mediapipe-face-detector"
_WEIGHTS = {YUNET_MODEL: "8f2383e4dd3c", MEDIAPIPE_MODEL: "b4578f35940b"}


# ------------------------------------------------------------------------------------------------- decoding
def display_size(path: Path) -> tuple[int, int]:
    """Width and height as ffmpeg decodes the picture (after its automatic rotation)."""
    vs = video_stream(probe(path))
    if vs is None:
        raise EngineError("bad_input", f"{Path(path).name} has no video stream")
    w, h = int(vs.get("width") or 0), int(vs.get("height") or 0)
    rot = int((vs.get("tags") or {}).get("rotate", 0) or 0)
    for sd in vs.get("side_data_list") or []:
        if "rotation" in sd:
            rot = int(sd["rotation"])
    return (h, w) if abs(rot) % 180 == 90 else (w, h)


def proxy_size(src: tuple[int, int], width: int) -> tuple[int, int]:
    """Even width and height at most ``width`` wide, keeping the aspect ratio (never upscaled)."""
    sw, sh = src
    w = max(2, min(int(width), sw) // 2 * 2)
    h = max(2, int(round(w * sh / sw / 2)) * 2)
    return w, h


def decode(path: Path, fps: float, width: int, pix_fmt: str = "rgb24") -> Iterator[np.ndarray]:
    """Frames sampled at ``fps`` on a grid from the rush start, ``width`` px wide at most: ``rgb24`` (H, W, 3) or
    ``gray`` (H, W) uint8 arrays, streamed from an ffmpeg pipe (a frame's time is its index / fps)."""
    w, h = proxy_size(display_size(path), width)
    ch = {"rgb24": 3, "gray": 1}[pix_fmt]
    r = fps_rational(fps)
    vf = f"fps={r.numerator}/{r.denominator},scale={w}:{h}:flags=area,format={pix_fmt}"
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:v:0", "-an", "-vf", vf, "-f", "rawvideo", "-"]
    proc = Pipe(cmd, stdout=True)  # stderr to a file: it can never fill a pipe and stall the stream
    n = w * h * ch
    try:
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            a = np.frombuffer(buf, np.uint8)
            yield a.reshape(h, w, 3) if ch == 3 else a.reshape(h, w)
    finally:
        code, err = proc.finish()
    if code != 0:
        raise EngineError("bad_input", f"ffmpeg could not decode {Path(path).name}: {err[-400:]}")


# ------------------------------------------------------------------------------------------------- shared output
def pose(eye_a: tuple[float, float], eye_b: tuple[float, float], nose: tuple[float, float], mouth: tuple[float, float]):  # noqa: ANN201
    """Head-pose proxies from four points, 0 = facing the camera, clipped to [-1, 1].

    yaw: where the nose sits between the eyes (+1 = over the image-right eye). pitch: where the nose sits between the eye
    line and the mouth, against the frontal midpoint (positive = nose towards the mouth, the head tilted down).
    """
    el, er = sorted((eye_a, eye_b))
    span = er[0] - el[0]
    yaw = (2 * nose[0] - el[0] - er[0]) / span if span > 1e-6 else 0.0
    ey = (el[1] + er[1]) / 2
    drop = mouth[1] - ey
    pitch = 2 * ((nose[1] - ey) / drop - PITCH_MID) if drop > 1e-6 else 0.0
    clip = lambda v: float(max(-1.0, min(1.0, v)))  # noqa: E731
    return clip(yaw), clip(pitch), (el, er)


PITCH_MID = 0.5  # nose halfway between the eye line and the mouth on a frontal face


def row(t: float, faces: list[tuple[list[float], dict | None]], size: tuple[int, int]) -> dict[str, Any]:
    """One JSONL row: ``faces`` are (pixel [x, y, w, h, score], pixel points {eye_a, eye_b, nose, mouth} or None)."""
    W, H = size
    boxes = []
    for b, pts in faces:
        x0, y0 = max(0.0, b[0] / W), max(0.0, b[1] / H)
        x1, y1 = min(1.0, (b[0] + b[2]) / W), min(1.0, (b[1] + b[3]) / H)
        if x1 > x0 and y1 > y0:
            boxes.append(([x0, y0, x1 - x0, y1 - y0, float(min(1.0, max(0.0, b[4])))], pts))
    boxes.sort(key=lambda bp: -bp[0][2] * bp[0][3])
    out: dict[str, Any] = {"t": round(t, 4), "boxes": [[round(v, 5) for v in b] for b, _ in boxes]}
    out.update(landmarks=None, yaw=None, pitch=None)
    if boxes and boxes[0][1]:
        p = boxes[0][1]
        n = lambda q: (float(q[0]) / W, float(q[1]) / H)  # noqa: E731
        yaw, pitch, (el, er) = pose(n(p["eye_a"]), n(p["eye_b"]), n(p["nose"]), n(p["mouth"]))
        pts = {"eye_l": el, "eye_r": er, "nose": n(p["nose"]), "mouth": n(p["mouth"])}
        out.update(
            landmarks={k: [round(v[0], 5), round(v[1], 5)] for k, v in pts.items()}, yaw=round(yaw, 4), pitch=round(pitch, 4)
        )
    return out


def _write_rows(req: FaceReq, ctx: EngineCtx, detect, *, workers: int = 1) -> FaceRes:  # noqa: ANN001
    """Decode ``req`` and write one row per frame; ``detect(rgb)`` returns pixel faces for `row`."""
    out = ctx.scratch / "faces.jsonl"
    n = 0
    with open(out, "w") as fh:
        from ..frame_pool import ordered_frame_pool  # noqa: PLC0415

        def one(item):  # noqa: ANN001, ANN202
            i, rgb = item
            return i, row(i / req.fps, detect(rgb), (rgb.shape[1], rgb.shape[0]))

        for _i, result in ordered_frame_pool(
            enumerate(decode(req.rush, req.fps, req.width)), one, workers=workers, thread_name_prefix="rushes-face"
        ):
            fh.write(json.dumps(result, separators=(",", ":")) + "\n")
            n += 1
            tick(n)  # samples done (in-piece progress; a no-op outside a run)
    ctx.log(f"{n} frames at {req.fps:g} fps")
    return FaceRes(path=out)


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    """Greedy non-maximum suppression on [x, y, w, h] boxes; indices kept, best score first."""
    order = list(np.argsort(-scores, kind="stable"))
    keep: list[int] = []
    x0, y0 = boxes[:, 0], boxes[:, 1]
    x1, y1 = x0 + boxes[:, 2], y0 + boxes[:, 3]
    area = np.maximum(boxes[:, 2], 0) * np.maximum(boxes[:, 3], 0)
    while order:
        i = order.pop(0)
        keep.append(int(i))
        if not order:
            break
        rest = np.array(order)
        iw = np.maximum(0, np.minimum(x1[i], x1[rest]) - np.maximum(x0[i], x0[rest]))
        ih = np.maximum(0, np.minimum(y1[i], y1[rest]) - np.maximum(y0[i], y0[rest]))
        inter = iw * ih
        ov = inter / np.maximum(area[i] + area[rest] - inter, 1e-9)
        order = [int(j) for j, o in zip(rest, ov) if o <= iou]
    return keep


def _have(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def _model(mid: str) -> Path:
    from ..models import model_path  # noqa: PLC0415

    try:
        return model_path(mid)
    except Exception as e:  # noqa: BLE001 - RushesError(missing_tool) and registry problems alike
        raise EngineError("unavailable", f"model {mid} is not downloaded", fix=f"rushes models fetch {mid}") from e


def _model_ok(mid: str) -> bool:
    try:
        _model(mid)
        return True
    except EngineError:
        return False


def unavailable_reason(engine_id: str | None = None) -> str:
    """Why the core face engines (or just ``engine_id``) cannot run here, with the fix; "" for an engine it does not know.

    What the analyze stage records instead of failing under ``face.engine = "auto"``, and the fix when a named engine
    is unavailable."""
    parts = []
    for eid, module, model in (("face/yunet", "onnxruntime", YUNET_MODEL), ("face/mediapipe", "mediapipe", MEDIAPIPE_MODEL)):
        if engine_id not in (None, eid):
            continue
        if not _have(module):
            parts.append(f"{eid} needs {module}: install the face extra (pip install 'rushes[face]')")
        elif not _model_ok(model):
            parts.append(f"{eid} needs its model: rushes models fetch {model}")
    if engine_id is not None:
        return "; ".join(parts)
    return "; ".join(parts) or "no face engine passed its probe"


_RUNTIME = {"face/yunet": "onnxruntime", "face/mediapipe": "mediapipe"}  # built-in engines: the module they import


def missing_models() -> list[str]:
    """Core-set models a registered face engine needs here and that are not downloaded, for engines whose runtime is
    installed (a missing runtime is not fixed by a download). What `rushes.models.degraded` names when the analyze
    stage finds no face engine."""
    from ..models import core_ids  # noqa: PLC0415

    try:
        core = set(core_ids())
    except Exception:  # noqa: BLE001 - an unreadable registry: nothing to offer
        return []
    out: list[str] = []
    for eid, eng in FACE.engines().items():
        mod = _RUNTIME.get(eid)
        if mod and not _have(mod):
            continue
        for w in eng.manifest.weights:
            mid = str(w).split(":")[0]
            if mid in core and mid not in out and not _model_ok(mid):
                out.append(mid)
    return out


# ------------------------------------------------------------------------------------------------- YuNet
YUNET_SIZE = 640  # the 2023mar ONNX export has a fixed 640x640 input; frames are letterboxed into it
_STRIDES = (8, 16, 32)


@functools.lru_cache(maxsize=2)
def _yunet_session(model: str, backend: str):  # noqa: ANN202
    from ..hardware import ort_session  # noqa: PLC0415

    return ort_session(Path(model), [backend], threads=1)


def yunet_detect(sess, rgb: np.ndarray, min_score: float, iou: float) -> list[tuple[list[float], dict]]:  # noqa: ANN001
    """YuNet on one RGB frame: [x, y, w, h, score] boxes and 5-point landmarks in frame pixels.

    Same maths as OpenCV's FaceDetectorYN: BGR 0..255 input, per stride a grid of cells, score = sqrt(cls * obj),
    centre = (cell + offset) * stride, size = exp(log-size) * stride, landmarks = (cell + offset) * stride, then NMS.
    """
    from PIL import Image  # noqa: PLC0415

    H, W = rgb.shape[:2]
    s = YUNET_SIZE / max(H, W)
    w, h = max(1, round(W * s)), max(1, round(H * s))
    small = np.asarray(Image.fromarray(rgb).resize((w, h), Image.BILINEAR)) if (w, h) != (W, H) else rgb
    blob = np.zeros((1, 3, YUNET_SIZE, YUNET_SIZE), np.float32)
    blob[0, :, :h, :w] = small[:, :, ::-1].transpose(2, 0, 1)
    outs = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, {sess.get_inputs()[0].name: blob})))
    boxes, scores, kps = [], [], []
    for st in _STRIDES:
        n = YUNET_SIZE // st
        cls = np.clip(outs[f"cls_{st}"].reshape(-1), 0, 1)
        obj = np.clip(outs[f"obj_{st}"].reshape(-1), 0, 1)
        sc = np.sqrt(cls * obj)
        idx = np.nonzero(sc >= min_score)[0]
        if not len(idx):
            continue
        r, c = (idx // n).astype(np.float32), (idx % n).astype(np.float32)
        bb = outs[f"bbox_{st}"].reshape(-1, 4)[idx]
        kp = outs[f"kps_{st}"].reshape(-1, 10)[idx]
        cx, cy = (c + bb[:, 0]) * st, (r + bb[:, 1]) * st
        bw, bh = np.exp(bb[:, 2]) * st, np.exp(bb[:, 3]) * st
        boxes.append(np.stack([cx - bw / 2, cy - bh / 2, bw, bh], 1))
        scores.append(sc[idx])
        kx = (kp[:, 0::2] + c[:, None]) * st
        ky = (kp[:, 1::2] + r[:, None]) * st
        kps.append(np.stack([kx, ky], 2))
    if not boxes:
        return []
    B, S, K = np.concatenate(boxes) / s, np.concatenate(scores), np.concatenate(kps) / s
    faces = []
    for i in nms(B, S, iou):
        p = K[i]  # right eye, left eye, nose tip, right mouth corner, left mouth corner (subject's sides)
        pts = {"eye_a": tuple(p[0]), "eye_b": tuple(p[1]), "nose": tuple(p[2]), "mouth": tuple((p[3] + p[4]) / 2)}
        faces.append(([*map(float, B[i]), float(S[i])], pts))
    return faces


@FACE.engine(
    "face/yunet",
    licence="MIT",
    backends=("cpu",),
    params=_PARAMS,
    weights=(f"{YUNET_MODEL}:{_WEIGHTS[YUNET_MODEL]}",),
    mem_gb=0.5,
)
def yunet(req: FaceReq, ctx: EngineCtx) -> FaceRes:
    sess = _yunet_session(str(_model(YUNET_MODEL)), ctx.backend)
    ms, iou = float(ctx.params["min_score"]), float(ctx.params["nms"])
    from ..compute import thread_count  # noqa: PLC0415

    return _write_rows(req, ctx, lambda rgb: yunet_detect(sess, rgb, ms, iou), workers=thread_count(ctx.threads))


@yunet.prober
def _yunet_probe(backend: str) -> bool:
    return backend == "cpu" and _have("onnxruntime") and _model_ok(YUNET_MODEL)


# ------------------------------------------------------------------------------------------------- MediaPipe
@FACE.engine(
    "face/mediapipe",
    licence="Apache-2.0",
    backends=("cpu",),
    params=_PARAMS,
    weights=(f"{MEDIAPIPE_MODEL}:{_WEIGHTS[MEDIAPIPE_MODEL]}",),
    mem_gb=0.5,
)
def mediapipe(req: FaceReq, ctx: EngineCtx) -> FaceRes:
    import mediapipe as mp  # noqa: PLC0415 - optional extra
    from mediapipe.tasks.python import BaseOptions, vision  # noqa: PLC0415

    opts = vision.FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=str(_model(MEDIAPIPE_MODEL))),
        min_detection_confidence=float(ctx.params["min_score"]),
        min_suppression_threshold=float(ctx.params["nms"]),
    )
    import queue  # noqa: PLC0415
    from contextlib import ExitStack  # noqa: PLC0415

    from ..compute import thread_count  # noqa: PLC0415

    workers = thread_count(ctx.threads)
    with ExitStack() as stack:
        free: queue.Queue = queue.Queue()
        for _ in range(workers):
            free.put(stack.enter_context(vision.FaceDetector.create_from_options(opts)))

        def detect(rgb: np.ndarray) -> list[tuple[list[float], dict | None]]:
            H, W = rgb.shape[:2]
            det = free.get()
            try:
                res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
            finally:
                free.put(det)
            faces = []
            for d in res.detections:
                bb = d.bounding_box
                score = d.categories[0].score if d.categories else 0.0
                kp = [(k.x * W, k.y * H) for k in d.keypoints]  # right eye, left eye, nose tip, mouth, ears
                pts = {"eye_a": kp[0], "eye_b": kp[1], "nose": kp[2], "mouth": kp[3]} if len(kp) >= 4 else None
                faces.append(([float(bb.origin_x), float(bb.origin_y), float(bb.width), float(bb.height), float(score)], pts))
            return faces

        return _write_rows(req, ctx, detect, workers=workers)


@mediapipe.prober
def _mediapipe_probe(backend: str) -> bool:
    return backend == "cpu" and _have("mediapipe") and _model_ok(MEDIAPIPE_MODEL)


# ------------------------------------------------------------------------------------------------- fake
def fake_engine(box: list[float], *, outlier_every: int = 0, id: str = "face/fake") -> FnEngine:  # noqa: A002
    """A weightless engine for tests: the same frontal face ``box`` ([x, y, w, h], normalised) on every frame, and
    every ``outlier_every``-th frame a far-away false hit instead. Not registered: tests call ``FACE.register``."""
    x, y, w, h = box

    def run(req: FaceReq, ctx: EngineCtx) -> FaceRes:
        def detect(rgb: np.ndarray) -> list[tuple[list[float], dict | None]]:
            H, W = rgb.shape[:2]
            detect.i += 1  # type: ignore[attr-defined]
            if outlier_every and detect.i % outlier_every == 0:  # type: ignore[attr-defined]
                return [([0.0, 0.0, 0.05 * W, 0.05 * H, 0.7], None)]
            pts = {
                "eye_a": ((x + 0.3 * w) * W, (y + 0.4 * h) * H),
                "eye_b": ((x + 0.7 * w) * W, (y + 0.4 * h) * H),
                "nose": ((x + 0.5 * w) * W, (y + 0.4 * h + PITCH_MID * 0.4 * h) * H),
                "mouth": ((x + 0.5 * w) * W, (y + 0.8 * h) * H),
            }
            return [([x * W, y * H, w * W, h * H, 0.9], pts)]

        detect.i = 0  # type: ignore[attr-defined]
        return _write_rows(req, ctx, detect)

    m = Manifest(
        id=id,
        family="face",
        version="1",
        licence="MIT",
        isolation="inproc",
        backends=("cpu",),
        params_schema={"type": "object", "additionalProperties": False, "properties": {}},
        mem_gb=0.1,
    )
    return FnEngine(m, run)
