"""analyze: per rush with picture, a face track and screen activity, shared by later stages (DESIGN 10.2).

One decode of each rush makes a low-rate proxy (``[analyze] fps`` frames per second, at most ``width`` px wide); the
``face`` port runs on it, and the same proxy at half width gives screen activity (mean absolute luma difference between
samples, 0..1) per second and hard cuts (refined to the source frame). Everything is in **Take time**
(rush time minus the rush's sync offset from ingest).

The face track follows the largest face per sample, median-filtered over about one second that never crosses a scene
cut: a sample counts as having a face when most of its window does (one missed detection inside a run is bridged, one
isolated hit is dropped); the window's boxes are gated to one face (two people seen in turn are never averaged) and
its box, score, yaw and pitch are their per-value medians. With ``face.engine = "auto"`` and no face engine available
(the ``face`` extra or its model missing) the rush gets an empty track and ``face_reason`` says why and how to fix it;
an engine named explicitly that cannot run fails the stage with that fix.

Writes ``work/analysis.json`` (``rushes.analysis/1``). Informational: no gates; ``face_stats`` and ``frontal`` give
coverage numbers. Consumers: plan (face share), matte (skip pieces without a face), camoverlay (framing, corners),
captions (placement), thumbnails (frame picking), shorts (reframe).
"""

from __future__ import annotations

import json
import math
import os  # noqa: F401 - compatibility for callers/tests that patch analyze.os.cpu_count
import shutil
import subprocess
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Callable

import numpy as np

from .. import ffprogress
from ..artifacts import read_artifact, write_artifact
from ..cache import code_fingerprint, hashes_memo, rush_hash
from ..contract import RushesError
from ..engines.face import FaceReq, decode, display_size, missing_models, proxy_size, unavailable_reason
from ..events import relay
from ..hardware import max_memory_gb, workers_for
from ..media import fps_of, fps_rational, probe, video_stream
from ..models import degraded
from ..pipeline import Ctx, StageFailed, stage, tool_fingerprint
from ..timeline import video_offset_s
from ..util import jsave, log, run, vhash

ROLES = ("main", "cam")
# Frontal: nose within this share of the half eye span from the eyes' midpoint, and the pitch proxy within its bound.
YAW_FRONTAL = 0.35
PITCH_FRONTAL = 0.5
# Hard cut: the luma difference between two samples is at least SCENE_MIN (0..1) and SCENE_RATIO times the median
# difference of the samples around it (so steady motion such as scrolling is not a cut).
SCENE_MIN = 0.08
SCENE_RATIO = 3.0
SCENE_CONTEXT = 5  # samples on each side for that median
# Two boxes in one track window are the same face when their centres are within GATE x the larger box side.
GATE = 0.5
ANALYZE_JOB_MEMORY_GB = 2.0  # one source decoder plus its scaled frames and FFmpeg buffers
FFMPEG_THREADS = 1  # concurrency is controlled at stage level, not multiplied inside each FFmpeg process
ROLE_CACHE = "analyze-roles"
DECODE_TAIL_GRACE_S = 0.25  # do not restart a peer that is completing on the same progress-poll interval


class _RestartDecode(Exception):
    pass


def _inputs(ctx: Ctx) -> list[Path]:
    f = ctx.w("ingest.json")
    paths = [f]
    try:
        ing = json.loads(f.read_text())
    except (OSError, ValueError):
        return paths
    return paths + [Path(ing[r]) for r in ROLES if ing.get(r) and Path(ing[r]).is_file()]


# ------------------------------------------------------------------------------------------------- face track
def _window(fps: float) -> int:
    return max(1, int(round(fps))) | 1  # odd, about one second


def _centre(b) -> np.ndarray:  # noqa: ANN001
    return np.array([b[0] + b[2] / 2, b[1] + b[3] / 2])


def same_face(a, b) -> bool:  # noqa: ANN001
    """Two boxes are the same face when their centres are closer than half the larger box side."""
    return float(np.linalg.norm(_centre(a) - _centre(b))) <= GATE * max(a[2], a[3], b[2], b[3])


def _scene_bounds(n: int, cuts: list[int]) -> list[tuple[int, int]]:
    """Per sample: [start, end) of the scene it belongs to (a cut index starts a new scene)."""
    edges = [0, *sorted(c for c in set(cuts) if 0 < c < n), n]
    out: list[tuple[int, int]] = []
    for a, b in zip(edges, edges[1:]):
        out += [(a, b)] * (b - a)
    return out


def build_track(rows: list[dict], fps: float, cuts: list[int] | None = None) -> list[dict]:
    """Median-filtered track of the largest face: one entry per sample, ``box`` None where there is no face.

    The window (about one second) never crosses a scene cut. A sample has a face when most of its window does. The
    window's boxes are gated to one face before the median: the anchor is the box that the most other boxes in the
    window agree with (`same_face`), ties to the one nearest in time, so two people seen in turn are never averaged.
    """
    k = _window(fps) // 2
    prim = []
    for r in rows:
        b = r["boxes"][0] if r.get("boxes") else None
        prim.append(None if b is None else (b, r.get("yaw"), r.get("pitch")))
    bounds = _scene_bounds(len(rows), cuts or [])
    out = []
    for i, r in enumerate(rows):
        lo, hi = bounds[i]
        idx = range(max(lo, i - k), min(hi, i + k + 1))
        hits = [(j, prim[j]) for j in idx if prim[j] is not None]
        n = int(r.get("n", len(r.get("boxes") or [])))
        if 2 * len(hits) <= len(idx):
            out.append({"t": r["t"], "box": None, "score": None, "yaw": None, "pitch": None, "frontal": False, "n": n})
            continue
        support = [sum(same_face(h[0], o[0]) for _, o in hits) for _, h in hits]
        best = max(range(len(hits)), key=lambda q: (support[q], -abs(hits[q][0] - i)))
        anchor = hits[best][1][0]
        hits = [(j, h) for j, h in hits if same_face(anchor, h[0])]
        box = np.median(np.array([h[0][:4] for _, h in hits], float), axis=0)
        score = float(np.median([h[0][4] for _, h in hits]))
        yaws = [h[1] for _, h in hits if h[1] is not None]
        pitches = [h[2] for _, h in hits if h[2] is not None]
        yaw = round(float(np.median(yaws)), 4) if yaws else None
        pitch = round(float(np.median(pitches)), 4) if pitches else None
        frontal = yaw is not None and pitch is not None and abs(yaw) <= YAW_FRONTAL and abs(pitch) <= PITCH_FRONTAL
        out.append(
            {
                "t": r["t"],
                "box": [round(float(v), 5) for v in box],
                "score": round(score, 4),
                "yaw": yaw,
                "pitch": pitch,
                "frontal": bool(frontal),
                "n": n,
            }
        )
    return out


def face_stats(rows: list[dict], track: list[dict]) -> dict:
    """Coverage: raw detection share, track share, median box and how much the track's centre moves per sample."""
    n = len(track)
    have = [s for s in track if s["box"]]
    med = [round(float(v), 5) for v in np.median(np.array([s["box"] for s in have]), axis=0)] if have else None
    moves = [
        float(np.linalg.norm(_centre(b["box"]) - _centre(a["box"]))) for a, b in zip(track, track[1:]) if a["box"] and b["box"]
    ]
    return {
        "samples": n,
        "found": round(sum(bool(r["boxes"]) for r in rows) / n, 4) if n else 0.0,
        "present": round(len(have) / n, 4) if n else 0.0,
        "median_box": med,
        "jitter": round(float(np.median(moves)), 5) if moves else None,
    }


def read_rows(path: Path) -> list[dict]:
    """Stream the engine's JSONL, keeping only what the track needs (the largest face, its pose, the face count)."""
    rows = []
    with open(path) as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                b = r.get("boxes") or []
                rows.append({"t": r["t"], "boxes": b[:1], "yaw": r.get("yaw"), "pitch": r.get("pitch"), "n": len(b)})
    return rows


# ------------------------------------------------------------------------------------------------- activity
def frame_diffs(frames) -> np.ndarray:  # noqa: ANN001
    """Mean absolute luma difference to the previous frame, 0..1 (0 for the first frame)."""
    out, prev = [], None
    for g in frames:
        f = g.astype(np.int16)
        out.append(0.0 if prev is None else float(np.abs(f - prev).mean()) / 255.0)
        prev = f
    return np.array(out, float)


def activity_per_second(diffs: np.ndarray, fps: float) -> list[float]:
    """Mean sample difference within each whole second of the rush (a sample's difference belongs to its own time)."""
    if not len(diffs):
        return []
    secs = (np.arange(len(diffs)) / fps).astype(int)
    n = int(secs[-1]) + 1
    tot = np.bincount(secs, weights=diffs, minlength=n)
    cnt = np.bincount(secs, minlength=n)
    return [round(float(v), 5) for v in np.divide(tot, np.maximum(cnt, 1))]


def cut_samples(diffs: np.ndarray) -> list[int]:
    """Sample indices that start a new scene (hard cuts)."""
    cuts = []
    for i in range(1, len(diffs)):
        ctxv = np.concatenate([diffs[max(1, i - SCENE_CONTEXT) : i], diffs[i + 1 : i + 1 + SCENE_CONTEXT]])
        base = float(np.median(ctxv)) if len(ctxv) else 0.0
        if diffs[i] >= SCENE_MIN and diffs[i] >= SCENE_RATIO * base:
            cuts.append(i)
    return cuts


def _thread_caps(threads: int | tuple[int, int, int]) -> tuple[int, int, int]:
    if isinstance(threads, tuple):
        return tuple(max(1, int(n)) for n in threads)
    n = max(1, int(threads))
    return n, n, n


def _ffmpeg(
    cmd: list, *, slots: threading.Semaphore | None = None, threads: int | tuple[int, int, int] = FFMPEG_THREADS
) -> bytes:
    if slots is not None:
        slots.acquire()
    try:
        dec, filt, enc = _thread_caps(threads)
        body = [*map(str, cmd[:-1]), "-threads", str(enc), str(cmd[-1])]
        return run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-xerror",
                "-nostdin",
                "-threads",
                str(dec),
                "-filter_threads",
                str(filt),
                *body,
            ],
            capture_output=True,
        ).stdout
    except subprocess.CalledProcessError as e:
        err = (e.stderr or b"").decode(errors="replace").strip()[-400:]
        raise StageFailed(f"ffmpeg failed in analyze: {err}", fix="check that the rush plays; re-run ingest") from e
    finally:
        if slots is not None:
            slots.release()


def refine_cut(
    rush: Path,
    t0: float,
    t1: float,
    src_fps: float,
    size: tuple[int, int],
    slots: threading.Semaphore | None = None,
    threads: int | tuple[int, int, int] = FFMPEG_THREADS,
) -> tuple[int, float]:
    """The source frame where the picture changes most between sample times ``t0`` and ``t1``: (frame index, diff).

    Times count from the rush's first frame (ffmpeg's input seek adds the stream start). Decodes only that stretch (an
    accurate input seek to one frame before ``t0``) at 160 px, grey. ``size`` is the rush's display size."""
    f0 = max(0, int(np.floor(t0 * src_fps)) - 1)
    f1 = int(np.ceil(t1 * src_fps)) + 1
    w, h = proxy_size(size, 160)
    ss = max(0.0, (f0 - 0.25) / src_fps)
    vf = f"scale={w}:{h}:flags=area,format=gray"
    raw = _ffmpeg(
        ["-ss", f"{ss:.6f}", "-i", rush, "-map", "0:v:0", "-an", "-vf", vf, "-frames:v", f1 - f0 + 1, "-f", "rawvideo", "-"],
        slots=slots,
        threads=threads,
    )
    n = len(raw) // (w * h)
    if n < 2:
        return int(round(t1 * src_fps)), 0.0
    d = frame_diffs(np.frombuffer(raw[: n * w * h], np.uint8).reshape(n, h, w))
    k = int(np.argmax(d[1:])) + 1
    return f0 + k, float(d[k])


# ------------------------------------------------------------------------------------------------- the stage
def _select_face(ctx: Ctx):  # noqa: ANN202
    """(bound engine, None) or (None, reason).

    Under ``face.engine = "auto"`` a machine without any face engine gets a recorded reason, not a failure. An engine
    named explicitly that cannot run fails the stage with the fix; profile errors always fail."""
    try:
        return ctx.engines.select("face"), None
    except RushesError as e:
        if e.kind not in ("engine_unavailable", "unavailable", "missing_tool"):
            raise
        choice = ctx.p("face.engine", "auto") or "auto"
        if choice != "auto":
            e.fix = unavailable_reason(choice) or e.fix
            raise
        return None, unavailable_reason()


def decoders(accel: str, rotated: bool = False, pix_fmt: str | None = "yuv420p", color_range: str | None = None) -> list[str]:
    """The analysis proxy always uses the software decoder.

    Hardware decoders and scalers do not promise the same rounding, range conversion, or corrupt-frame behaviour.
    Analysis decisions sit close to face and cut thresholds, so one explicit CPU path is part of their identity.
    The arguments stay visible here because they document that accel, rotation, depth and range do not alter it.
    """
    del accel, rotated, pix_fmt, color_range
    return ["cpu"]


def proxy_args(
    rush: Path,
    out: Path,
    fps: float,
    size: tuple[int, int],
    dec: str,
    threads: int | tuple[int, int, int] = FFMPEG_THREADS,
) -> list[str]:
    """The deterministic software proxy command with explicit full-range normalization and area scaling."""
    if dec != "cpu":
        raise ValueError(f"analysis decoder must be cpu, got {dec}")
    w, h = size
    r = fps_rational(fps)
    dec_threads, filter_threads, encode_threads = _thread_caps(threads)
    rate = f"fps={r.numerator}/{r.denominator}"
    vf = f"{rate},scale={w}:{h}:in_range=auto:out_range=full:flags=area,format=yuvj420p"
    head = [
        "ffmpeg",
        "-v",
        "error",
        "-xerror",
        "-nostdin",
        "-y",
        "-threads",
        str(dec_threads),
        "-i",
        str(rush),
        "-map",
        "0:v:0",
        "-an",
        "-filter_threads",
        str(filter_threads),
        "-vf",
        vf,
    ]
    return [*head, "-c:v", "mjpeg", "-q:v", "2", "-threads", str(encode_threads), str(out)]


def validate_proxy(path: Path, *, expected_samples: int, fps: float) -> None:
    """Reject a successful FFmpeg run that omitted samples or produced a broken sample timeline."""
    try:
        r = run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "packet=pts_time",
                "-of",
                "csv=p=0",
                str(path),
            ],
            capture_output=True,
            text=True,
        )
        pts = [float(line.strip().strip(",")) for line in r.stdout.splitlines() if line.strip().strip(",")]
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        raise StageFailed(
            f"ffmpeg produced an invalid analyze proxy ({e})", fix="check that the rush plays; re-run ingest"
        ) from e
    if len(pts) != expected_samples:
        raise StageFailed(
            f"ffmpeg produced {len(pts)} analyze samples; expected {expected_samples}",
            fix="check the rush for corrupt frames; re-run ingest",
        )
    step = 1.0 / fps
    start = pts[0] if pts else 0.0
    tolerance = max(0.002, step / 50)
    if any(abs((t - start) - i * step) > tolerance for i, t in enumerate(pts)):
        raise StageFailed("ffmpeg produced irregular analyze sample timestamps", fix="check that the rush plays; re-run ingest")


def _proxy(
    ctx: Ctx,
    rush: Path,
    role: str,
    fps: float,
    size: tuple[int, int],
    tried: list[str],
    expected_samples: int,
    slots: threading.Semaphore,
    threads: int | tuple[int, int, int] = FFMPEG_THREADS,
    cancel: threading.Event | None = None,
) -> Path:
    """One decode of the rush: ``fps`` samples at ``size``, MJPEG 4:2:0 at high quality (about 50-100 kB a sample at
    960 px, so a one-hour rush needs 1-2 GB in the run folder while the stage runs; removed after). The decoder used
    is appended to ``tried``."""
    out = ctx.w("analyze") / f"{role}.mkv"
    out.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for dec in decoders("cpu"):
        with slots:
            r = ffprogress.run(proxy_args(rush, out, fps, size, dec, threads), text=True, scratch=ctx.w("scratch"), cancel=cancel)
            if r.returncode == 0 and out.is_file() and out.stat().st_size > 0:
                validate_proxy(out, expected_samples=expected_samples, fps=fps)
                tried.append(dec)
                return out
            if cancel is not None and cancel.is_set():
                out.unlink(missing_ok=True)
                raise _RestartDecode
        errors.append(f"{dec}: {(r.stderr or '').strip()[-300:]}")
    raise StageFailed(f"ffmpeg failed in analyze: {'; '.join(errors)[-600:]}", fix="check that the rush plays; re-run ingest")


class _Progress:
    """The stage's progress over all rushes: proxy samples decoded plus face samples scanned, with a message naming
    the rush and step (``main: face 1200/2787``). Fed by `rushes.events.relay` from each rush's thread."""

    def __init__(self, ctx: Ctx, plan: dict[str, tuple[int, bool]]):
        self.ctx, self.plan = ctx, plan
        self.stage = ctx.events.open_stage  # made in the stage's thread; the rush threads report for it (dag runs)
        self.total = max(1, sum(n * (2 if face else 1) for n, face in plan.values()))
        self.done: dict[tuple[str, str], int] = {}
        self.lock = threading.Lock()

    def step(self, role: str, what: str):  # noqa: ANN201
        n = self.plan[role][0]

        def send(msg: dict) -> None:
            with self.lock:
                key = (role, what)
                self.done[key] = max(self.done.get(key, 0), min(n, int(msg.get("frames") or 0)))
                done = sum(self.done.values())
            self.ctx.events.progress(
                fraction=done / self.total,
                frames=done,
                message=f"{role}: {what} {self.done[key]}/{n}",
                stage=self.stage,
            )

        return relay(send)

    def finish(self, role: str, what: str) -> None:
        with self.lock:
            n = self.plan[role][0]
            self.done[(role, what)] = n
            done = sum(self.done.values())
        self.ctx.events.progress(
            fraction=done / self.total, frames=done, message=f"{role}: {what} {n}/{n}", force=True, stage=self.stage
        )


def analysis_workers(ctx: Ctx) -> int:
    """One memory/CPU-derived cap shared by proxy decoding and every cut-refinement subprocess."""
    budget = max_memory_gb(float(ctx.p("hardware.max_memory_gb", 0) or 0))
    cpus = ctx.compute_threads()
    configured = max(0, int(ctx.p("analyze.workers", 0) or 0))
    # A live job owns one coordinator plus FFmpeg decoder, filter and encoder pools.
    return min(configured or cpus, workers_for(ANALYZE_JOB_MEMORY_GB, budget, cpus), max(1, cpus // 4))


def role_key(
    *,
    source_hash: str,
    offset: float,
    settings: dict,
    engine_fp: str | None,
    engine_params: dict,
    ffmpeg_fp: str | None,
    code_fp: str,
    decoder: str,
) -> str:
    """Exact identity of one independently reusable analysis role."""
    return vhash(
        {
            "source": source_hash,
            "offset": offset,
            "settings": settings,
            "face_engine": engine_fp,
            "face_params": engine_params,
            "ffmpeg": ffmpeg_fp,
            "code": code_fp,
            "decoder": decoder,
        }
    )


def _role_key(ctx: Ctx, rush: Path, offset: float, bound) -> str:  # noqa: ANN001
    return role_key(
        source_hash=f"{rush.name}:{rush_hash(rush, hashes_memo(ctx.outdir))}",
        offset=offset,
        settings={"fps": float(ctx.p("analyze.fps")), "width": int(ctx.p("analyze.width"))},
        engine_fp=bound.fingerprint() if bound is not None else None,
        engine_params=bound.params(ctx, record=False) if bound is not None else {},
        ffmpeg_fp=tool_fingerprint("ffmpeg"),
        code_fp=code_fingerprint(__name__),
        decoder="cpu",
    )


def _checkpoint(ctx: Ctx, role: str) -> Path:
    return ctx.w(ROLE_CACHE) / f"{role}.json"


def _load_checkpoint(ctx: Ctx, role: str, key: str) -> dict | None:
    try:
        doc = json.loads(_checkpoint(ctx, role).read_text())
    except (OSError, ValueError):
        return None
    result = doc.get("result")
    return result if doc.get("key") == key and isinstance(result, dict) else None


def _save_checkpoint(ctx: Ctx, role: str, key: str, result: dict) -> None:
    jsave(_checkpoint(ctx, role), {"key": key, "result": result})


def _decode_rush(
    ctx: Ctx,
    rush: Path,
    role: str,
    expected_samples: int,
    prog: _Progress,
    slots: threading.Semaphore,
    ffmpeg_threads: int | tuple[int, int, int] = FFMPEG_THREADS,
    cancel: threading.Event | None = None,
) -> dict:
    fps, width = float(ctx.p("analyze.fps")), int(ctx.p("analyze.width"))
    vs = video_stream(probe(rush))
    if vs is None:
        raise StageFailed(f"{rush.name} has no video stream")
    disp = display_size(rush)
    size = proxy_size(disp, width)
    used: list[str] = []
    with prog.step(role, "decode"):
        proxy = _proxy(ctx, rush, role, fps, size, used, expected_samples, slots, ffmpeg_threads, cancel)
    prog.finish(role, "decode")
    return {
        "rush": rush,
        "proxy": proxy,
        "src_fps": fps_of(vs),
        "disp": disp,
        "size": size,
        "decoder": used[0],
    }


def proxy_threads(cpu_share: int, live_decodes: int) -> tuple[int, int, int]:
    """Decoder, filter and encoder caps for one proxy among the decodes that are live in this wave.

    The three FFmpeg pools share one lease: the encoder keeps FFMPEG_THREADS, the scaler a quarter of the rest and the
    decoder what remains, so their sum stays within the per-decode share (a share under 3 still gets one thread each).
    """
    per_decode = max(1, int(cpu_share) // max(1, int(live_decodes)))
    rest = max(2, per_decode - FFMPEG_THREADS)
    filt = max(1, rest // 4)
    return max(1, rest - filt), filt, FFMPEG_THREADS


def _decode_roles(
    roles: list[str],
    cpu_share: int,
    max_jobs: int,
    decode: Callable[[str, tuple[int, int, int], threading.Event], dict],
) -> dict[str, dict]:
    """Decode roles concurrently, restarting a real unfinished tail with the CPU released by completed peers."""
    remaining = list(roles)
    prepared: dict[str, dict] = {}
    while remaining:
        live = min(max(1, max_jobs), len(remaining))
        wave = remaining[:live]
        caps = proxy_threads(cpu_share, live)
        cancel = {role: threading.Event() for role in wave}
        with ThreadPoolExecutor(max_workers=live) as pool:
            futures = {pool.submit(decode, role, caps, cancel[role]): role for role in wave}
            done, unfinished = wait(futures, return_when=FIRST_COMPLETED)
            error: BaseException | None = None
            for future in done:
                try:
                    prepared[futures[future]] = future.result()
                except BaseException as exc:  # preserve the original decode failure after stopping its peers
                    error = exc
                    break
            if error is None and unfinished:
                near_done, unfinished = wait(unfinished, timeout=DECODE_TAIL_GRACE_S)
                for future in near_done:
                    try:
                        prepared[futures[future]] = future.result()
                    except BaseException as exc:
                        error = exc
                        break
            for future in unfinished:
                cancel[futures[future]].set()
            for future in unfinished:
                try:
                    result = future.result()
                except _RestartDecode:
                    pass
                except BaseException as exc:
                    error = error or exc
                else:
                    prepared[futures[future]] = result
            if error is not None:
                raise error
        remaining = [role for role in remaining if role not in prepared]
    return prepared


def _sample_count(rush: Path, fps: float) -> int:
    """Samples on the source duration, using the fps filter's default nearest rounding.

    A stream duration reported on its timestamp grid may include a positive stream start (notably Matroska's
    ``DURATION`` tag), so remove that start. A format duration is already the container's duration and is used as-is.
    """
    pr = probe(rush)
    vs = video_stream(pr) or {}
    raw = vs.get("duration")
    if raw not in (None, "N/A"):
        start = vs.get("start_time")
        raw = max(0.0, float(raw) - max(0.0, float(start or 0.0)))
    else:
        tagged = (vs.get("tags") or {}).get("DURATION")
        try:
            hours, minutes, seconds = map(float, str(tagged).split(":"))
            raw = hours * 3600 + minutes * 60 + seconds - max(0.0, float(vs.get("start_time") or 0.0))
        except (TypeError, ValueError):
            fmt = pr.get("format") or {}
            raw = fmt.get("duration") or 0.0
    return max(1, math.floor(float(raw) * fps + 0.5))


def analyze_rush(
    ctx: Ctx,
    prepared: dict,
    role: str,
    offset: float,
    bound,
    reason: str | None,
    prog: _Progress,
    refine_pool: ThreadPoolExecutor,
    slots: threading.Semaphore,
    ffmpeg_threads: int | tuple[int, int, int] = FFMPEG_THREADS,
) -> dict:  # noqa: ANN001
    fps, width = float(ctx.p("analyze.fps")), int(ctx.p("analyze.width"))
    rush, proxy = prepared["rush"], prepared["proxy"]
    src_fps, disp, size = prepared["src_fps"], prepared["disp"], prepared["size"]
    try:
        rows: list[dict] = []
        if bound is not None:
            with prog.step(role, "face"):
                res = bound.run(FaceReq(rush=proxy, fps=fps, width=width), ctx)
            prog.finish(role, "face")
            try:
                rows = read_rows(Path(res.path))
            finally:
                scratch = Path(res.path).parent
                if scratch.parent == ctx.work / "scratch":
                    shutil.rmtree(scratch, ignore_errors=True)
        diffs = frame_diffs(decode(proxy, fps, max(2, width // 2), "gray"))
    finally:
        proxy.unlink(missing_ok=True)
    cuts = cut_samples(diffs)
    track = build_track(rows, fps, cuts)
    for s in track:
        s["t"] = round(s["t"] - offset, 4)
    stats = face_stats(rows, track)
    fr = [s for s in track if s["box"]]
    refined = list(
        refine_pool.map(lambda i: refine_cut(rush, (i - 1) / fps, i / fps, src_fps, disp, slots, ffmpeg_threads), cuts)
    )
    scenes = []
    for i, (frame, score) in zip(cuts, refined):
        scenes.append({"t": round(frame / src_fps - offset, 4), "frame": frame, "score": round(max(score, float(diffs[i])), 4)})
    act = activity_per_second(diffs, fps)
    return {
        "rush": rush.name,
        "offset": offset,
        "samples": len(diffs),
        "size": list(size),
        "face_engine": bound.manifest.id if bound is not None else None,
        "face_reason": reason,
        "faces": track,
        "face_stats": stats,
        "frontal": {
            "share": round(sum(s["frontal"] for s in fr) / len(track), 4) if track else 0.0,
            "of_faces": round(sum(s["frontal"] for s in fr) / len(fr), 4) if fr else 0.0,
            "yaw_max": YAW_FRONTAL,
            "pitch_max": PITCH_FRONTAL,
        },
        "activity": [{"t": round(s - offset, 4), "value": v} for s, v in enumerate(act)],
        "scenes": scenes,
    }


@stage(
    "analyze",
    reads=[
        "analyze",
        "face",
        "plugins.allow",
        "hardware.accel",
        "hardware.max_memory_gb",
        "hardware.remote",
        "hardware.remote_families",
        "models.auto_fetch_core",
    ],
    inputs=_inputs,
    outputs=["work/analysis.json"],
    tool="ffmpeg",
    engine="face",
    needs=["work/ingest.json"],
    writes=["work/analyze/**", f"work/{ROLE_CACHE}/**"],
    share=True,
    cpu_cost=4,
)
def analyze(ctx: Ctx) -> None:
    """Face track (face port) and screen activity per rush with picture, on a low-rate proxy."""
    ing = read_artifact(ctx.w("ingest.json"), "ingest")
    bound, reason = _select_face(ctx)
    if reason and (ctx.p("face.engine", "auto") or "auto") == "auto":
        need = missing_models()
        if need and degraded(ctx, need, "analyze: no face engine, face tracks stay empty"):
            bound, reason = _select_face(ctx)  # models.auto_fetch_core fetched them
    if reason:
        log(f"analyze: no face engine ({reason}); face tracks stay empty")
        ctx.state.setdefault("stages", {}).setdefault("analyze", {})["face_reason"] = reason
    roles = [r for r in ROLES if ing.get(r)]
    fps = float(ctx.p("analyze.fps"))
    plan = {r: (_sample_count(Path(ing[r]), fps), bound is not None) for r in roles}
    prog = _Progress(ctx, plan)
    jobs = analysis_workers(ctx)
    from ..compute import split  # noqa: PLC0415 - resource sizing is outside the stage fingerprint

    cpu_share = ctx.compute_threads()
    per_job = max(1, cpu_share // jobs)
    _, *ffmpeg_threads = split((1, 1, 1, 1), total=per_job)
    ffmpeg_threads = tuple(ffmpeg_threads)
    slots = threading.BoundedSemaphore(jobs)
    offsets = {role: video_offset_s(ing, role) for role in roles}
    keys = {role: _role_key(ctx, Path(ing[role]), offsets[role], bound) for role in roles}
    results: dict[str, dict] = {}
    pending = []
    for role in roles:
        hit = _load_checkpoint(ctx, role, keys[role])
        if hit is None:
            pending.append(role)
            continue
        results[role] = hit
        prog.finish(role, "decode")
        if bound is not None:
            bound.params(ctx)  # restore resolved parameter and engine provenance for a checkpoint-only stage run
            bound.note_engine(ctx, bound.backend)
            prog.finish(role, "face")

    def decode_role(role: str, threads: tuple[int, int, int], cancel: threading.Event) -> dict:
        return _decode_rush(ctx, Path(ing[role]), role, plan[role][0], prog, slots, threads, cancel)

    prepared: dict[str, dict] = {}
    if pending:
        prepared = _decode_roles(pending, cpu_share, jobs, decode_role)

    rec = ctx.state.setdefault("stages", {}).setdefault("analyze", {})
    decode_state = rec.setdefault("decode", {})
    for role in roles:
        decode_state[role] = prepared[role]["decoder"] if role in prepared else "cpu"

    with ThreadPoolExecutor(max_workers=jobs) as refine_pool:
        for role in roles:  # stable order: shared face sessions and fallback state are coordinator-thread only
            if role in results:
                continue
            offset = offsets[role]
            result = analyze_rush(ctx, prepared[role], role, offset, bound, reason, prog, refine_pool, slots, ffmpeg_threads)
            results[role] = result
            final_key = _role_key(ctx, Path(ing[role]), offset, bound)
            _save_checkpoint(ctx, role, final_key, result)
    out: dict[str, dict] = {}
    for role in roles:
        r = results[role]
        out[role] = r
        st = r["face_stats"]
        log(
            f"analyze: {role} {r['samples']} samples, face {st['present']:.0%} (raw {st['found']:.0%}),"
            f" frontal {r['frontal']['share']:.0%}, {len(r['scenes'])} cut(s)"
        )
    shutil.rmtree(ctx.w("analyze"), ignore_errors=True)
    doc = {"fps": float(ctx.p("analyze.fps")), "width": int(ctx.p("analyze.width")), "rushes": out}
    write_artifact(ctx.w("analysis.json"), "analysis", doc)
