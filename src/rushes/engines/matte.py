"""The ``matte`` port: a rush range in, a soft subject alpha out (DESIGN 8.6, 10.6, ADR 0009).

``MatteReq(rush, f0, f1, fps, seed_mask)`` -> ``MatteRes(alpha, frames)``. ``f0``/``f1`` index the rush's frames
**after the constant frame rate conform at** ``fps`` (end exclusive): the grid render cuts on. The matte stage asks
at the output rate, ``rushes.range_cache.piece_range(piece, out_fps, out_fps, offset)``: rush positions, not output
positions, which shift whenever an earlier piece changes, so a cached range survives edits elsewhere. ``alpha`` is an
FFV1 ``gray16le`` file at the rush's display size and rate ``fps`` holding ``frames`` frames (at most 2 past the end
of the rush, cloned as render's ``tpad`` clones them); 0 = background, 65535 = subject.

Matte engines are ``unit = "range"``: ``BoundEngine.run`` pads the request by ``overlap_s`` so the temporal filter is
warm at a piece's first frame, serves cached ranges and trims the result to exactly ``f1 - f0`` frames.

Every core engine shares `run_matte`: decode the range at full size, ``infer`` a low-resolution alpha per frame, lift
it onto the full-resolution luma (`rushes.picture.alpha.guided_upsample`), smooth it over time
(``temporal_filter``, strength ``params.temporal``), feather 0.8 px at 1920 px wide (scaled to the width) and encode.
Engines: ``matte/birefnet`` (``matte_birefnet``) and ``matte/mediapipe`` (``matte_mediapipe``), registered in that
(``auto``) order. ``fake_engine`` builds a weightless test engine.
"""

from __future__ import annotations

import itertools
import subprocess
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar

import numpy as np

from ..media import cfr_filter, fps_rational, probe, video_stream
from ..picture.alpha import feather, guided_upsample, temporal_filter
from .face import display_size
from .ports import EngineCtx, EngineError, FnEngine, Manifest, Port

ALPHA_PIX_FMT = "gray16le"
FEATHER_PX_AT_1080P = 0.8  # Gaussian sigma in px at 1920 px wide; scaled to the rush width
GUIDED_EPS = 1e-3  # guided filter regularisation on 0..1 luma (smaller follows weaker edges)
GUIDED_R_DIV = 192  # guided filter radius = low-res width / this (5 px at 1024 wide), at least 2
OVERLAP_S = 0.5  # temporal context on each side of a piece (warms the temporal filter)
TAIL_CLONE = 2  # frames cloned past the end of a rush, as render's run_chain (tpad) clones them
PREROLL_S = 1.0  # decode starts this long before a range, so the conform grid is settled at its first frame

TEMPORAL = {
    "temporal": {
        "type": "number",
        "minimum": 0,
        "maximum": 1,
        "default": 0.6,
        "description": "Strength of the motion-adaptive temporal alpha filter: 0 = per-frame mattes, 1 = strongest "
        "smoothing on still pixels (moving pixels always follow the new frame).",
    },
}


@dataclass(frozen=True)
class MatteReq:
    """``f0``/``f1``: frame indices of ``rush`` conformed to ``fps`` from its start (end exclusive), not output frames.

    ``seed_mask``: an optional first-frame subject mask (a greyscale image) for engines that take one."""

    rush: Path
    f0: int
    f1: int
    fps: float
    seed_mask: Path | None = None


@dataclass(frozen=True)
class MatteRes:
    alpha: Path
    frames: int
    range_field: ClassVar[str] = "alpha"

    def trim(self, lead: int, keep: int, dst: Path) -> MatteRes:
        """Frames ``[lead, lead + keep)`` copied losslessly to ``dst`` (FFV1 is intra-only: every frame is a key)."""
        vs = video_stream(probe(self.alpha)) or {}
        size = (int(vs.get("width") or 0), int(vs.get("height") or 0))
        fps = float(fps_rational(_rate(vs)))
        n = write_alpha(dst, itertools.islice(read_alpha(self.alpha, raw=True), lead, lead + keep), size, fps, raw=True)
        return replace(self, alpha=dst, frames=n)


MATTE: Port[MatteReq, MatteRes] = Port("matte")

# Callables that drop what engines keep between pieces (ONNX sessions); the stage calls `release_models` at its end.
_RELEASE: list[Callable[[], None]] = []


def on_release(fn: Callable[[], None]) -> Callable[[], None]:
    """Register ``fn`` to run when the matte stage ends (free a cached model session)."""
    _RELEASE.append(fn)
    return fn


def release_models() -> None:
    for fn in _RELEASE:
        fn()


def _rate(vs: dict) -> float:
    num, _, den = str(vs.get("r_frame_rate") or "30/1").partition("/")
    return float(num) / float(den or 1) if float(den or 1) else 30.0


# ------------------------------------------------------------------------------------------------- alpha files
def read_alpha(path: Path, raw: bool = False) -> Iterator[np.ndarray]:
    """Frames of an alpha file as float32 0..1 (HxW), or as the stored uint16 with ``raw``."""
    vs = video_stream(probe(path))
    if vs is None:
        raise EngineError("bad_input", f"{Path(path).name} has no video stream")
    w, h = int(vs["width"]), int(vs["height"])
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-f",
        "rawvideo",
        "-pix_fmt",
        ALPHA_PIX_FMT,
        "-",
    ]
    n = w * h * 2
    for buf in _frames_from(cmd, n, f"ffmpeg could not read {Path(path).name}"):
        a = np.frombuffer(buf, "<u2").reshape(h, w)
        yield a.copy() if raw else a.astype(np.float32) / np.float32(65535)


def write_alpha(path: Path, frames: Iterable[np.ndarray], size: tuple[int, int], fps: float, raw: bool = False) -> int:
    """Encode float 0..1 frames (or uint16 with ``raw``) as FFV1 gray16le at ``size`` (w, h); returns the frame count."""
    w, h = size
    r = fps_rational(fps)
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", ALPHA_PIX_FMT, "-s", f"{w}x{h}"]
    cmd += ["-framerate", f"{r.numerator}/{r.denominator}", "-i", "-", "-c:v", "ffv1", "-level", "3", "-g", "1"]
    cmd += ["-pix_fmt", ALPHA_PIX_FMT, str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    n = 0
    assert proc.stdin is not None
    try:
        for a in frames:
            q = np.asarray(a, "<u2") if raw else np.rint(np.clip(a, 0.0, 1.0) * 65535.0).astype("<u2")
            if q.shape != (h, w):
                raise EngineError("failed", f"alpha frame is {q.shape[1]}x{q.shape[0]}, the file is {w}x{h}")
            try:
                proc.stdin.write(q.tobytes())
            except BrokenPipeError:
                break  # ffmpeg stopped: _finish reports why
            n += 1
    except BaseException:
        _abort(proc)
        raise
    try:
        proc.stdin.close()
    except BrokenPipeError:
        pass
    _finish(proc, f"ffmpeg could not write {Path(path).name}")
    return n


def _frames_from(cmd: list[str], size: int, what: str) -> Iterator[bytes]:
    """Fixed-size raw frames from an ffmpeg pipe. A consumer that stops early kills ffmpeg quietly; a failed decode
    raises ``EngineError(failed)`` once the stream ends."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield buf
    except BaseException:
        _abort(proc)
        raise
    proc.stdout.close()
    _finish(proc, what)


def _abort(proc: subprocess.Popen) -> None:
    proc.kill()
    for f in (proc.stdin, proc.stdout, proc.stderr):
        if f:
            try:
                f.close()
            except OSError:
                pass
    proc.wait()


def _finish(proc: subprocess.Popen, what: str) -> None:
    err = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
    if proc.stderr:
        proc.stderr.close()
    if proc.wait() != 0:
        raise EngineError("failed", f"{what}: {err.strip()[-400:]}")


# ------------------------------------------------------------------------------------------------- shared pipeline
def decode_range(rush: Path, f0: int, f1: int, fps: float) -> Iterator[np.ndarray]:
    """RGB frames ``[f0, f1)`` of ``rush`` conformed to ``fps``, at its display size, exactly as render cuts them.

    The conform (`rushes.media.cfr_filter`) runs on the rush's own timestamps from its start, so frame ``k`` is the one
    render's ``run_chain`` takes for index ``k`` (VFR sources and rate changes included): the input seek lands
    ``PREROLL_S`` before ``f0`` and ``setpts`` adds the seek back. Like render, up to ``TAIL_CLONE`` frames past the
    end of the rush are clones of its last frame; fewer frames come out only beyond that."""
    w, h = display_size(rush)
    ss = max(0.0, f0 / fps - PREROLL_S)
    seek = ["-ss", f"{ss:.6f}"] if ss > 0 else []
    vf = f"setpts=PTS+{ss:.6f}/TB," if ss > 0 else ""
    vf += f"{cfr_filter(fps)},tpad=stop_mode=clone:stop={TAIL_CLONE},trim=start_pts={f0}:end_pts={f1},setpts=PTS-STARTPTS"
    cmd = ["ffmpeg", "-v", "error", "-nostdin", *seek, "-i", str(rush), "-map", "0:v:0", "-an", "-vf", vf]
    cmd += ["-fps_mode", "passthrough", "-frames:v", str(f1 - f0), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    try:
        for buf in _frames_from(cmd, w * h * 3, f"ffmpeg could not decode {Path(rush).name}"):
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    except EngineError as e:
        raise EngineError("bad_input", e.message) from None


def luma(rgb: np.ndarray) -> np.ndarray:
    return (rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)) / np.float32(255)


def resize(a: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Bilinear resize of a float HxW map to ``size`` (w, h)."""
    from PIL import Image  # noqa: PLC0415

    if (a.shape[1], a.shape[0]) == size:
        return np.asarray(a, np.float32)
    return np.asarray(Image.fromarray(np.asarray(a, np.float32), "F").resize(size, Image.BILINEAR), np.float32)


def low_size(src: tuple[int, int], width: int) -> tuple[int, int]:
    """The low-resolution matte size: ``width`` px wide at most, the source's aspect ratio."""
    w = max(2, min(int(width), src[0]))
    return w, max(2, round(w * src[1] / src[0]))


Infer = Callable[[np.ndarray], np.ndarray]


def run_matte(req: MatteReq, ctx: EngineCtx, infer: Infer, work_width: int) -> MatteRes:
    """Decode ``req``'s range, ``infer(rgb) -> alpha`` (any size, 0..1) per frame, then upsample, smooth, feather, encode.

    The low-resolution matte is ``infer``'s output resized to ``work_width`` px wide (the source aspect ratio), so an
    engine whose model squashes the frame to a square gets its aspect back here."""
    if req.f1 <= req.f0 or req.f0 < 0:
        raise EngineError("bad_input", f"bad range {req.f0}..{req.f1}")
    W, H = display_size(req.rush)
    lo = low_size((W, H), work_width)
    r = max(2, round(lo[0] / GUIDED_R_DIV))
    px = FEATHER_PX_AT_1080P * W / 1920.0
    strength = float(ctx.params.get("temporal", TEMPORAL["temporal"]["default"]))

    def lifted() -> Iterator[tuple[np.ndarray, np.ndarray]]:
        for rgb in decode_range(req.rush, req.f0, req.f1, req.fps):
            y = luma(rgb)
            a = np.clip(resize(infer(rgb), lo), 0.0, 1.0)
            yield guided_upsample(a, y, r, GUIDED_EPS), y

    # temporal_filter zips (alphas, lumas) left to right: the luma of the alpha just pulled is handed over through
    # ``cur``, so no frame is buffered (itertools.tee keeps whole 57-item blocks alive: about 1 MB a frame at 270p).
    cur: list[np.ndarray] = []

    def alphas() -> Iterator[np.ndarray]:
        for a, y in lifted():
            cur[:] = [y]
            yield a

    def lumas() -> Iterator[np.ndarray]:
        while True:
            yield cur[0]

    smooth = temporal_filter(alphas(), lumas(), strength)
    out = ctx.scratch / "alpha.mkv"
    n = write_alpha(out, (feather(a, px) for a in smooth), (W, H), req.fps)
    if n == 0:
        raise EngineError("bad_input", f"{Path(req.rush).name} has no frames in {req.f0}..{req.f1}")
    ctx.log(f"{n} frames {req.f0}..{req.f0 + n} at {W}x{H} (low-res {lo[0]}x{lo[1]}, temporal {strength:g})")
    return MatteRes(alpha=out, frames=n)


# ------------------------------------------------------------------------------------------------- fake
def fake_engine(pattern: str = "disc", *, id: str = "matte/fake") -> FnEngine:  # noqa: A002
    """A weightless range engine for tests: ``disc`` (an ellipse in the middle of every frame), ``flicker`` (the
    ellipse with 5 % of its pixels flipped on every other frame) or ``luma`` (alpha = the frame's luma, so a frame's
    value tells which source frame it came from). Not registered: tests call ``MATTE.register``."""
    if pattern not in ("disc", "flicker", "luma"):
        raise ValueError(f"unknown fake pattern {pattern!r}")

    def run(req: MatteReq, ctx: EngineCtx) -> MatteRes:
        count = itertools.count()

        def infer(rgb: np.ndarray) -> np.ndarray:
            i = next(count)
            if pattern == "luma":
                return luma(rgb)
            h, w = rgb.shape[:2]
            yy, xx = np.mgrid[0:h, 0:w]
            a = ((((xx - w / 2) / (0.2 * w)) ** 2 + ((yy - h / 2) / (0.4 * h)) ** 2) <= 1).astype(np.float32)
            if pattern == "flicker" and (req.f0 + i) % 2:
                flip = np.random.default_rng(req.f0 + i).random(a.shape) < 0.05
                a = np.where(flip, 1 - a, a)
            return a

        return run_matte(req, ctx, infer, work_width=160)

    m = Manifest(
        id=id,
        family="matte",
        version="1",
        licence="MIT",
        isolation="inproc",
        backends=("cpu",),
        params_schema={"type": "object", "additionalProperties": False, "properties": dict(TEMPORAL)},
        unit="range",
        overlap_s=OVERLAP_S,
        mem_gb=0.1,
    )
    return _FakeEngine(m, run, pattern)


class _FakeEngine(FnEngine):
    """`fake_engine`'s result; it pickles as its recipe, so a spawned process (``rushes bench``) can rebuild it."""

    def __init__(self, manifest: Manifest, fn, pattern: str):
        super().__init__(manifest, fn)
        self.pattern = pattern

    def __reduce__(self):
        return (_rebuild_fake, (self.pattern, self.manifest))


def _rebuild_fake(pattern: str, manifest: Manifest) -> FnEngine:
    eng = fake_engine(pattern, id=manifest.id)
    eng.manifest = manifest
    return eng
