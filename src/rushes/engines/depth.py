"""The ``depth`` port: a rush range in, relative depth out (DESIGN 8.6, 10.8, ADR 0009).

``DepthReq(rush, f0, f1, fps)`` -> ``DepthRes(depth, frames)``. Like matte, ``f0``/``f1`` index the rush's frames
after the constant frame rate conform at ``fps`` (the output grid: the bokeh stage asks for
`rushes.range_cache.piece_range(piece, out_fps, out_fps, offset)`). ``depth`` is an FFV1 ``gray16le`` file of relative
**disparity** (inverse depth: near = 65535, the farthest point of the range = 0, normalised over the range) at the
model's working size, one map per frame; or None: no depth, the bokeh is a flat blur of the clean plate.

Engines (``depth.engine``; the profile's default is ``depth/flat``):

- ``depth/flat`` (Apache-2.0, this code): no model; ``depth`` is None.
- ``depth/vda-small``: Video Depth Anything Small (Apache-2.0 code and weights; Base and Large are non-commercial and
  never used), the community ONNX export of the upstream Small checkpoint (``rushes models fetch
  video-depth-anything-small-onnx``; upstream publishes PyTorch weights only). It takes windows of 32 frames at a
  short side of ``vda_short_side`` px (a multiple of 14; 280 = its native CPU size, 504x280 for 16:9); windows overlap
  by 10 frames and each one's scale and shift is fitted to the previous one on the overlap (`stitch_windows`), so a
  range comes back on one relative scale. ONNX Runtime on CUDA, ROCm, CoreML, DirectML or CPU; a remote worker runs it
  on its GPU like any other engine. ``unit = "range"``: cached per source range.
"""

from __future__ import annotations

import functools
import importlib.util
import itertools
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar

import numpy as np

from ..timeline import TAIL_CLONE
from .face import display_size
from .matte import _rate, decode_range, read_alpha, write_alpha
from .ports import EngineCtx, EngineError, Port

__all__ = ["DEPTH", "DepthReq", "DepthRes", "flat", "read_depth", "release_models", "stitch_windows", "vda_small"]


@dataclass(frozen=True)
class DepthReq:
    """``f0``/``f1``: frame indices of ``rush`` conformed to ``fps`` from its start (end exclusive)."""

    rush: Path
    f0: int
    f1: int
    fps: float
    tail_clone: int = TAIL_CLONE


@dataclass(frozen=True)
class DepthRes:
    depth: Path | None
    frames: int
    range_field: ClassVar[str] = "depth"

    def trim(self, lead: int, keep: int, dst: Path) -> DepthRes:
        """Frames ``[lead, lead + keep)`` copied losslessly to ``dst`` (FFV1 is intra-only)."""
        if self.depth is None:
            return replace(self, frames=keep)
        from ..media import fps_rational, probe, video_stream  # noqa: PLC0415

        vs = video_stream(probe(self.depth)) or {}
        size = (int(vs.get("width") or 0), int(vs.get("height") or 0))
        fps = float(fps_rational(_rate(vs)))
        n = write_alpha(dst, itertools.islice(read_alpha(self.depth, raw=True), lead, lead + keep), size, fps, raw=True)
        return replace(self, depth=dst, frames=n)


DEPTH: Port[DepthReq, DepthRes] = Port("depth")

_RELEASE: list[Callable[[], None]] = []


def release_models() -> None:
    """Drop cached model sessions (the bokeh stage calls this at its end)."""
    for fn in _RELEASE:
        fn()


def read_depth(path: Path, threads_: int | None = None) -> Iterator[np.ndarray]:
    """Disparity maps of a depth file, float32 in [0, 1] (near = 1)."""
    return read_alpha(path, threads_=threads_)


def _check(req: DepthReq) -> None:
    if req.f1 <= req.f0 or req.f0 < 0:
        raise EngineError("bad_input", f"bad range {req.f0}..{req.f1}")


# ------------------------------------------------------------------------------------------------- flat
@DEPTH.engine("depth/flat", licence="Apache-2.0", backends=("cpu",), params={}, mem_gb=0.1)
def flat(req: DepthReq, ctx: EngineCtx) -> DepthRes:
    """No depth model: the bokeh blurs the whole clean plate at one strength."""
    _check(req)
    return DepthRes(depth=None, frames=req.f1 - req.f0)


# ------------------------------------------------------------------------------------------------- vda-small
MODEL = "video-depth-anything-small-onnx"
_SHA = "eb5926ad3674"
WINDOW = 32  # the export's fixed temporal window
STEP = 22  # 10 frames of overlap between windows
MULTIPLE = 14  # ViT patch size: both sides must be multiples
MAX_PIXELS = 141120  # 504 x 280: the export's recommended CPU budget per frame
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
# Peak resident memory of one worker on CPU at 504x280 (measured on a 60-frame 1080p range, see docs/stages/bokeh.md):
# the session and one 32-frame window's activations, plus the range's small frames and maps.
MEM_GB = 3.0

PARAMS = {
    "vda_short_side": {
        "type": "integer",
        "minimum": 140,
        "maximum": 518,
        "multipleOf": 14,
        "default": 280,
        "description": "depth/vda-small: the short side of the frames the model sees, px (a multiple of 14; 280 is its "
        "native CPU size, 504x280 for 16:9). The long side follows the aspect ratio, capped at 504x280 pixels' worth.",
    },
}


def model_size(src: tuple[int, int], short: int) -> tuple[int, int]:
    """(w, h) for the model: the source aspect ratio, short side ``short``, both multiples of 14, at most
    `MAX_PIXELS` pixels (shrunk in steps of 14 until it fits)."""
    w, h = src
    s = max(MULTIPLE, (int(short) // MULTIPLE) * MULTIPLE)
    while True:
        if w >= h:
            out = (max(MULTIPLE, round(s * w / h / MULTIPLE) * MULTIPLE), s)
        else:
            out = (s, max(MULTIPLE, round(s * h / w / MULTIPLE) * MULTIPLE))
        if out[0] * out[1] <= MAX_PIXELS or s <= MULTIPLE:
            return out
        s -= MULTIPLE


def stitch_windows(n: int, window: Callable[[list[int]], np.ndarray], size: int = WINDOW, step: int = STEP) -> np.ndarray:
    """Relative maps for ``n`` frames from a model that sees ``size`` frames at a time, each window at its own
    unknown scale and shift: ``window(frame indices) -> (size, h, w)``.

    Windows start every ``step`` frames (the last one ends on the last frame); each later window's scale and shift are
    fitted by least squares to the stitched maps on the frames it shares with them, then blended in linearly over that
    overlap. Ranges shorter than a window are padded with their last frame."""
    if n <= 0:
        raise ValueError("stitch_windows needs at least one frame")
    if n <= size:
        return np.asarray(window(list(range(n)) + [n - 1] * (size - n)), np.float32)[:n]
    starts = list(range(0, n - size + 1, step))
    if starts[-1] != n - size:
        starts.append(n - size)
    out: np.ndarray | None = None
    done = 0  # frames [0, done) are stitched
    for s in starts:
        d = np.asarray(window(list(range(s, s + size))), np.float32)
        if out is None:
            out = np.empty((n, *d.shape[1:]), np.float32)
            out[:size] = d
            done = size
            continue
        ov = done - s
        prev, cur = out[s:done].ravel(), d[:ov].ravel()
        var = float(cur.var())
        scale = float(((cur - cur.mean()) * (prev - prev.mean())).mean() / var) if var > 1e-12 else 1.0
        shift = float(prev.mean() - scale * cur.mean())
        d = d * scale + shift
        ramp = np.linspace(0.0, 1.0, ov + 2, dtype=np.float32)[1:-1].reshape(-1, *([1] * (d.ndim - 1)))
        out[s:done] = (1.0 - ramp) * out[s:done] + ramp * d[:ov]
        out[done : s + size] = d[ov:]
        done = s + size
    assert out is not None
    return out


def _model() -> Path:
    from ..models import model_path  # noqa: PLC0415

    try:
        return model_path(MODEL)
    except Exception as e:  # noqa: BLE001 - missing_tool and registry problems alike
        raise EngineError("unavailable", f"model {MODEL} is not downloaded", fix=f"rushes models fetch {MODEL}") from e


def unavailable_reason() -> str:
    """Why ``depth/vda-small`` cannot run here (with the fix), or ""."""
    if importlib.util.find_spec("onnxruntime") is None:
        return "depth/vda-small needs onnxruntime: install the matte extra (pip install 'rushes[matte]')"
    try:
        _model()
    except EngineError as e:
        return f"depth/vda-small needs its model: {e.fix}"
    return ""


@functools.lru_cache(maxsize=1)
def _session(model: str, backend: str, threads: int = 1):  # noqa: ANN202
    """The VDA session on ``backend`` (kept between pieces; `release_models` drops it). A remote worker runs this same
    function with its local GPU backend."""
    from ..hardware import ort_session  # noqa: PLC0415

    return ort_session(Path(model), [backend], threads=threads)


_RELEASE.append(_session.cache_clear)


@DEPTH.engine(
    "depth/vda-small",
    licence="Apache-2.0",
    backends=("cuda", "rocm", "coreml", "directml", "cpu"),
    params=PARAMS,
    unit="range",
    overlap_s=0.5,
    weights=(f"{MODEL}:{_SHA}",),
    mem_gb=MEM_GB,
)
def vda_small(req: DepthReq, ctx: EngineCtx) -> DepthRes:
    from PIL import Image  # noqa: PLC0415

    _check(req)
    from ..compute import thread_count  # noqa: PLC0415

    sess = _session(str(_model()), ctx.backend, thread_count(ctx.threads))
    size = model_size(display_size(req.rush), int(ctx.params.get("vda_short_side") or PARAMS["vda_short_side"]["default"]))
    small: list[np.ndarray] = [
        np.asarray(Image.fromarray(rgb).resize(size, Image.BILINEAR))
        for rgb in decode_range(req.rush, req.f0, req.f1, req.fps, tail_clone=req.tail_clone)
    ]
    if not small:
        raise EngineError("bad_input", f"{Path(req.rush).name} has no frames in {req.f0}..{req.f1}")
    name = sess.get_inputs()[0].name

    def window(idx: Sequence[int]) -> np.ndarray:
        x = (np.stack([small[i] for i in idx]).astype(np.float32) / np.float32(255) - _MEAN) / _STD
        x = np.ascontiguousarray(x.transpose(0, 3, 1, 2)[None], np.float32)
        return np.asarray(sess.run(None, {name: x})[0][0], np.float32)

    d = stitch_windows(len(small), window)
    lo, hi = float(d.min()), float(d.max())
    d = (d - lo) / max(hi - lo, 1e-6)
    out = ctx.scratch / "depth.mkv"
    n = write_alpha(out, iter(d), size, req.fps)
    ctx.log(f"{n} frames {req.f0}..{req.f0 + n} at {size[0]}x{size[1]} on {ctx.backend}")
    return DepthRes(depth=out, frames=n)


@vda_small.prober
def _probe(backend: str) -> bool:
    """onnxruntime is installed and offers this backend's execution provider (the model is checked at run time)."""
    from ..hardware import ort_backend_available  # noqa: PLC0415

    return ort_backend_available(backend)


def fake_engine(id: str = "depth/fake") -> object:  # noqa: A002
    """A weightless range engine for tests: disparity falls from 1 at the bottom of the frame to 0 at the top (a floor
    receding into the distance). Not registered: tests call ``DEPTH.register``."""
    from .ports import FnEngine, Manifest  # noqa: PLC0415

    def run(req: DepthReq, ctx: EngineCtx) -> DepthRes:
        _check(req)
        w, h = 32, 18
        ramp = np.repeat(np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None], w, axis=1)
        out = ctx.scratch / "depth.mkv"
        n = write_alpha(out, (ramp for _ in range(req.f1 - req.f0)), (w, h), req.fps)
        return DepthRes(depth=out, frames=n)

    m = Manifest(
        id=id,
        family="depth",
        version="1",
        licence="MIT",
        isolation="inproc",
        backends=("cpu",),
        params_schema={"type": "object", "additionalProperties": False, "properties": {}},
        unit="range",
        mem_gb=0.1,
    )
    return FnEngine(m, run)
