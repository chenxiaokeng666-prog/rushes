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
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path, PureWindowsPath
from typing import ClassVar

import numpy as np

from ..events import tick
from ..ffpipe import Pipe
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


SEED_ENGINES = ("matte/birefnet", "matte/mediapipe")  # seed = "auto": the first of these that runs, best first
SEED_THRESHOLD = 0.5  # a seed alpha above this is subject


def _take_file(take: Path | None, rel: object, eid: str) -> Path:
    """``rel``, a file inside the take folder; anything else (absolute, ``..``, a link out, missing) is bad input."""
    fix = "set matte.params.seed_mask to an image path relative to the take folder, e.g. masks/first-frame.png"
    if not isinstance(rel, str) or not rel.strip():
        raise EngineError("bad_input", f"{eid}: seed = 'mask' needs matte.params.seed_mask", fix=fix)
    if take is None:
        raise EngineError("bad_input", f"{eid}: seed_mask {rel!r} needs a take folder (rushes run)", fix=fix)
    root = Path(take).resolve()
    p, w = Path(rel), PureWindowsPath(rel)  # a profile written on Windows: C:x, \\host\share, ..\ are refused too
    if p.is_absolute() or w.is_absolute() or w.drive or w.root or ".." in p.parts or ".." in w.parts:
        raise EngineError("bad_input", f"{eid}: seed_mask {rel!r} must be a path inside the take folder", fix=fix)
    full = (root / p).resolve()
    if not full.is_relative_to(root):
        raise EngineError("bad_input", f"{eid}: seed_mask {rel!r} leads outside the take folder", fix=fix)
    if not full.is_file():
        raise EngineError("bad_input", f"{eid}: seed_mask {rel!r} not found in the take folder", fix=fix)
    return full


def _seed_params(eng: object, backend: str) -> dict:
    """The seed engine's own defaults, resolved for ``backend`` (``model = "auto"``); the user's ``matte.params`` are
    the plugin's, so they never reach the seed engine."""
    defaults = eng.manifest.param_defaults()  # type: ignore[attr-defined]
    resolve = getattr(eng, "resolve_params", None)
    return resolve(defaults, backend)[0] if callable(resolve) else defaults


def _seed_choice(ctx: EngineCtx) -> tuple[str, object, str] | None:
    """The first `SEED_ENGINES` engine that is registered and probes on ``ctx.backend`` (else CPU): ``(id, engine,
    backend)``. `_builtin_seed` tries the same order; `seed_key` keys the range cache by it."""
    for sid in SEED_ENGINES:
        eng = MATTE.engines().get(sid)
        if eng is None:
            continue
        for b in dict.fromkeys((ctx.backend, "cpu")):
            if b in eng.manifest.backends and eng.probe(b):
                return sid, eng, b
    return None


def seed_key(req: MatteReq, ctx: EngineCtx, m: Manifest) -> dict | None:
    """Range-cache key material for what `seed_request` will add: the seed mask's content (a request mask, or the
    ``mask`` file in the take folder) or the id and fingerprint of the ``auto`` seed engine. None for other engines."""
    from ..util import fhash  # noqa: PLC0415
    from .ports import engine_fingerprint  # noqa: PLC0415

    if not m.first_frame_mask:
        return None
    mode = ctx.params.get("seed", "auto")
    if req.seed_mask is not None:
        return {"seed": mode, "mask": fhash([req.seed_mask])}
    if mode == "mask":
        try:
            return {"seed": mode, "mask": fhash([_take_file(ctx.take, ctx.params.get("seed_mask"), m.id)])}
        except EngineError:
            return {"seed": mode, "mask": None}  # the run itself reports the bad path
    if mode == "auto":
        got = _seed_choice(ctx)
        if got is None:
            return {"seed": mode, "engine": None}
        sid, eng, b = got
        return {"seed": mode, "engine": sid, "fingerprint": engine_fingerprint(eng.manifest, b)}  # type: ignore[attr-defined]
    return {"seed": mode}


def _builtin_seed(req: MatteReq, ctx: EngineCtx, eid: str) -> Path:
    """Matte the range's first frame with the first `SEED_ENGINES` engine that runs; write it thresholded at
    `SEED_THRESHOLD` as ``seed-<engine>.png`` in the job folder."""
    from PIL import Image  # noqa: PLC0415

    if not Path(req.rush).is_file():
        raise EngineError("bad_input", f"{eid}: {Path(req.rush).name} not found")
    tried = []
    for sid in SEED_ENGINES:
        eng = MATTE.engines().get(sid)
        if eng is None:
            tried.append(f"{sid} not installed")
            continue
        backends = [b for b in dict.fromkeys((ctx.backend, "cpu")) if b in eng.manifest.backends]
        for b in backends:
            if not eng.probe(b):
                tried.append(f"{sid} unavailable on {b}")
                continue
            scratch = ctx.scratch / f"seed-{sid.split('/')[-1]}-{b}"
            scratch.mkdir(parents=True, exist_ok=True)
            params = _seed_params(eng, b)
            sctx = EngineCtx(backend=b, scratch=scratch, params=params, log=ctx.log, take=ctx.take)
            try:
                res = eng.run(MatteReq(rush=req.rush, f0=req.f0, f1=req.f0 + 1, fps=req.fps), sctx)
                first = next(read_alpha(Path(res.alpha)))
            except EngineError as e:
                tried.append(f"{sid} on {b}: {e.kind}")
                continue
            except StopIteration:
                tried.append(f"{sid} on {b}: no frame")
                continue
            mask = (first > SEED_THRESHOLD).astype(np.uint8) * 255
            out = ctx.scratch / f"seed-{sid.split('/')[-1]}.png"
            Image.fromarray(mask).save(out)
            ctx.log(f"seeded frame {req.f0} with {sid} on {b} (alpha > {SEED_THRESHOLD})")
            return out
    raise EngineError(
        "unavailable",
        f"{eid}: no built-in matte engine could seed frame {req.f0} (seed = 'auto'): {'; '.join(tried) or 'none'}",
        fix='fetch the BiRefNet or MediaPipe model (rushes models fetch), or set matte.params.seed = "mask" '
        "and matte.params.seed_mask = a first-frame mask image in the take folder",
    )


def seed_request(req: MatteReq, ctx: EngineCtx, m: Manifest) -> MatteReq:
    """The request an engine that declares ``first_frame_mask`` gets (``params.seed``):

    - ``auto`` (default): the request's own ``seed_mask`` (``rushes bench --seed-mask``), else the range's first frame
      matted by the best built-in engine available (`SEED_ENGINES`), thresholded at `SEED_THRESHOLD`;
    - ``mask``: the request's ``seed_mask``, else ``params.seed_mask``, a file inside the take folder;
    - anything else (``sam3``): unchanged; the engine seeds itself.
    """
    if not m.first_frame_mask:
        return req
    mode = ctx.params.get("seed", "auto")
    if mode not in ("auto", "mask") or req.seed_mask is not None:
        return req
    if mode == "mask":
        return replace(req, seed_mask=_take_file(ctx.take, ctx.params.get("seed_mask"), m.id))
    return replace(req, seed_mask=_builtin_seed(req, ctx, m.id))


MATTE: Port[MatteReq, MatteRes] = Port("matte", result=MatteRes, prepare=seed_request, key=seed_key)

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
    proc = Pipe(cmd, stdin=True)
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
        proc.abort()
        raise
    _finish(proc, f"ffmpeg could not write {Path(path).name}")
    return n


def _frames_from(cmd: list[str], size: int, what: str) -> Iterator[bytes]:
    """Fixed-size raw frames from an ffmpeg pipe. A consumer that stops early kills ffmpeg quietly; a failed decode
    raises ``EngineError(failed)`` once the stream ends."""
    proc = Pipe(cmd, stdout=True)
    assert proc.stdout is not None
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield buf
    except BaseException:
        proc.abort()
        raise
    _finish(proc, what)


def _finish(proc: Pipe, what: str) -> None:
    """Wait for the process (stderr went to a file, never a pipe); a failure raises with its stderr's tail."""
    code, err = proc.finish()
    if code != 0:
        raise EngineError("failed", f"{what}: {err[-400:]}")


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
        for i, rgb in enumerate(decode_range(req.rush, req.f0, req.f1, req.fps)):
            y = luma(rgb)
            a = np.clip(resize(infer(rgb), lo), 0.0, 1.0)
            up = guided_upsample(a, y, r, GUIDED_EPS)
            tick(i + 1, image=rgb, alpha=up)  # progress inside the piece (throttled; a no-op outside a run)
            yield up, y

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
