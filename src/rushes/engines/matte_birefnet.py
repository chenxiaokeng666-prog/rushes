"""``matte/birefnet``: BiRefNet (MIT code and weights) on ONNX Runtime, plus the Rushes temporal alpha filter.

``matte.params.model``: ``auto`` (default; chosen from the backend and the GPU's total memory, `auto_model`, ADR 0009
addendum), or one named explicitly, which always wins: ``hr-matting`` (2048 px square input, the best hair),
``portrait`` (1024 px) or ``general-lite`` (1024 px, swin-tiny, fastest). They are the registry's ``birefnet-<name>``
ONNX exports (``rushes models fetch birefnet-general-lite``). rembg is not used: its default model (BRIA RMBG) is
non-commercial and it downloads its own weights; neither may ever happen implicitly (ADR 0009).

Per frame: the RGB frame squashed to the model's square input, ImageNet-normalised, one inference, a sigmoid
(`birefnet_model`; the CPU steps run on a thread pool so the session never waits), then
`rushes.engines.matte.run_matte` restores the aspect ratio at the model's width (at most the source width), lifts the
matte onto the full-resolution luma and smooths it over time. Needs the ``matte`` extra (onnxruntime). The ONNX
session is kept between pieces and released at the end of the stage (`rushes.engines.matte.release_models`).

On a remote worker (protocol 3) only the squashed S x S frames travel, as a lossless proxy made by the client, and
only the low-resolution alpha comes back (`rushes.engines.matte.run_matte_remote`); the client lifts it onto its own
full-resolution frames. The session's providers are logged with every piece; a GPU backend that onnxruntime cannot
really run on is ``unavailable`` (`rushes.hardware.ort_session`), never a silent CPU run.
"""

from __future__ import annotations

import functools
import importlib.util
from pathlib import Path

import numpy as np

from .face import display_size
from .matte import (
    MATTE,
    OVERLAP_S,
    TEMPORAL,
    Infer,
    MatteLowBatchReq,
    MatteLowBatchRes,
    MatteLowReq,
    MatteLowRes,
    MatteReq,
    MatteRes,
    Model,
    low_size,
    matte_batch_for_backend,
    matte_budget,
    matte_effective_batch,
    on_release,
    prep,
    run_matte,
    run_matte_low,
    run_matte_low_batch,
    run_matte_remote,
)
from .ports import EngineCtx, EngineError

# params.model -> registry model id; the sha256 prefix pins the weights into the engine fingerprint
MODELS = {"hr-matting": "birefnet-hr-matting", "portrait": "birefnet-portrait", "general-lite": "birefnet-general-lite"}
_SHA = {"hr-matting": "45b7d92ce0e2", "portrait": "1ba1c8ff5a7b", "general-lite": "5600024376f5"}
# The square input each export was made with (the ONNX files declare it; used when an export leaves it dynamic).
INPUT_SIZE = {"hr-matting": 2048, "portrait": 1024, "general-lite": 1024}
# Peak memory of one worker on CPU, measured at 1024 px (low_memory session, 8 intra-op threads): general-lite
# 6.0 GB and portrait 7.6 GB for the session alone (weights + activations, about 5.8 GB of them at 1024 px), plus
# about 0.4 GB for decode, guided upsample and encode at 1080p; a portrait run was killed under an 8 GB cap.
# hr-matting's 2048 px input needs about four times the activations (estimated 24 GB; not measured).
MEM_GB = 9.0
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)

# model = "auto" (ADR 0009 addendum): chosen from the backend and the total memory of the GPU ONNX Runtime uses
# (`rushes.hardware.gpu_vram_gb`), against the measured peaks per worker.
AUTO_PORTRAIT_VRAM_GB = 10.0  # portrait needs about 7.6 GB for the session at 1024 px
AUTO_HR_VRAM_GB = 24.0  # hr-matting's 2048 px input needs about four times the activations

PARAMS = {
    "model": {
        "type": "string",
        "enum": ["auto", *MODELS],
        "default": "auto",
        "description": "BiRefNet model: auto (CPU or a GPU with under 10 GB of memory -> general-lite; 10 GB or more "
        "-> portrait; 24 GB or more -> hr-matting), or one named explicitly (always wins): hr-matting (2048 px input, best "
        "hair), portrait (1024 px) or general-lite (1024 px, fastest). Fetch it first: rushes models fetch birefnet-<model>.",
    },
    **TEMPORAL,
}


def _model(name: str) -> Path:
    from ..models import model_path  # noqa: PLC0415

    mid = MODELS[name]
    try:
        return model_path(mid)
    except Exception as e:  # noqa: BLE001 - missing_tool and registry problems alike
        raise EngineError("unavailable", f"model {mid} is not downloaded", fix=f"rushes models fetch {mid}") from e


def missing_model(model: str = "auto", backend: str = "cpu") -> str | None:
    """The registry id of the BiRefNet model ``model`` (``auto``: what `auto_model` picks on ``backend``) when
    onnxruntime is installed here but the model is not downloaded (a download fixes it); None otherwise."""
    if importlib.util.find_spec("onnxruntime") is None:
        return None
    name = auto_model(backend)[0] if model == "auto" else model
    try:
        _model(name)
    except EngineError:
        return MODELS.get(name)
    return None


def unavailable_reason(model: str = "auto", backend: str = "cpu") -> str:
    """Why ``matte/birefnet`` with ``model`` (``auto``: what `auto_model` picks on ``backend``) cannot run here (with
    the fix), or ""."""
    if model == "auto":
        model = auto_model(backend)[0]
    if importlib.util.find_spec("onnxruntime") is None:
        return "matte/birefnet needs onnxruntime: install the matte extra (pip install 'rushes[matte]')"
    try:
        _model(model)
    except EngineError as e:
        return f"matte/birefnet needs its model: {e.fix}"
    return ""


@functools.lru_cache(maxsize=1)
def _session(model: str, backend: str, threads: int = 1):  # noqa: ANN202
    """The BiRefNet session on ``backend``. Low-memory options (no arena, no memory pattern, no graph optimisation)
    only on CPU, where they save about 0.6 GB; on a GPU they cost about 2.3x per inference (measured on CUDA, portrait:
    540 vs 230 ms), so GPU backends keep onnxruntime's default optimisation. Speed and memory only: the output and
    the engine version are unchanged. A remote worker runs this same function with its local GPU backend."""
    from ..hardware import model_backend, ort_session  # noqa: PLC0415

    low = model_backend(backend) == "cpu"
    return ort_session(Path(model), [backend], low_memory=low, threads=threads)


on_release(_session.cache_clear)


def birefnet_model(sess, default_size: int = 1024) -> tuple[Model, int]:  # noqa: ANN001
    """(`Model`, S) for a BiRefNet session with a square input S (the one the model declares, else ``default_size``,
    the model's `INPUT_SIZE`). The model is given the frame already squashed to S x S (``in_size``); ``pre`` normalises
    it (ImageNet), ``run`` is one inference, ``post`` the sigmoid: the CPU steps run on the matte pool, so the session
    (the GPU) never waits for them. Dynamic-batch exports use one call for several frames; fixed-batch exports keep
    their one-frame calls."""
    inp = sess.get_inputs()[0]
    size = int(inp.shape[-1]) if isinstance(inp.shape[-1], int) else int(default_size)

    def pre(rgb: np.ndarray) -> np.ndarray:
        x = np.asarray(rgb, np.float32) / np.float32(255)
        return np.ascontiguousarray(((x - _MEAN) / _STD).transpose(2, 0, 1)[None], np.float32)

    def run(x: np.ndarray) -> np.ndarray:
        return sess.run(None, {inp.name: x})[0][0, 0]

    can_batch = not (isinstance(inp.shape[0], int) and inp.shape[0] == 1)

    def batch(xs: list[object]) -> list[object]:
        """Use one ONNX call when this export accepts a batch; remember fixed-batch exports and keep their bytes."""
        nonlocal can_batch
        arrays = [np.asarray(x) for x in xs]
        if not can_batch or len(arrays) == 1:
            return [run(x) for x in arrays]
        try:
            out = sess.run(None, {inp.name: np.concatenate(arrays, axis=0)})[0]
        except Exception as e:  # fixed-batch ONNX exports reject N > 1; do not pay that exception again
            if "dimension" not in str(e).lower() and "shape" not in str(e).lower():
                raise
            can_batch = False
            return [run(x) for x in arrays]
        return [out[i, 0] for i in range(len(arrays))]

    def post(out: np.ndarray) -> np.ndarray:
        return (1.0 / (1.0 + np.exp(-out))).astype(np.float32)

    return Model(run=run, pre=pre, post=post, batch=batch), size


def birefnet_infer(sess, default_size: int = 1024) -> tuple[Infer, int]:  # noqa: ANN001
    """(``rgb (H, W, 3) uint8 -> alpha (S, S) float32``, S): `birefnet_model` as one call on a frame of any size."""
    model, size = birefnet_model(sess, default_size)

    def infer(rgb: np.ndarray) -> np.ndarray:
        return model.post(model.run(model.pre(prep(rgb, (size, size)))))

    return infer, size


def _name(ctx: EngineCtx) -> str:
    name = str(ctx.params.get("model") or "")
    if name == "auto":  # BoundEngine.params resolves it; a direct call (tests, plugins) resolves here
        name = auto_model(ctx.backend)[0]
    if name not in MODELS:
        raise EngineError(
            "bad_input",
            f"matte/birefnet: model {name!r} is not allowed; name one of {', '.join(MODELS)} explicitly",
            fix='set matte.params.model, e.g. "hr-matting" (rembg\'s default model is non-commercial and never used)',
        )
    return name


@MATTE.engine(
    "matte/birefnet",
    licence="MIT",
    backends=("cuda", "rocm", "coreml", "directml", "cpu"),
    params=PARAMS,
    unit="range",
    overlap_s=OVERLAP_S,
    weights=tuple(f"{MODELS[k]}:{v}" for k, v in _SHA.items()),
    mem_gb=MEM_GB,
)
def birefnet(req: MatteReq | MatteLowReq | MatteLowBatchReq, ctx: EngineCtx) -> MatteRes | MatteLowRes | MatteLowBatchRes:
    name = _name(ctx)  # source-version boundary includes the per-piece remote-batch and cache contract
    from dataclasses import replace  # noqa: PLC0415

    from ..compute import split, thread_count  # noqa: PLC0415

    ort_threads, pipeline_threads = split((2, 3), total=thread_count(ctx.threads))
    if ctx.infer_lock is None:
        sess = _session(str(_model(name)), ctx.backend, ort_threads)
    else:
        with ctx.infer_lock:  # two in-flight worker requests must not race the several-GB session construction
            sess = _session(str(_model(name)), ctx.backend, ort_threads)
    pipeline_ctx = replace(ctx, threads=pipeline_threads)
    get = getattr(sess, "get_providers", None)
    ctx.log(f"onnxruntime providers on {ctx.backend}: {', '.join(get()) if callable(get) else 'unknown'}")
    model, size = birefnet_model(sess, INPUT_SIZE[name])
    if isinstance(req, MatteLowBatchReq):
        return run_matte_low_batch(req, pipeline_ctx, model, in_size=(size, size))
    if isinstance(req, MatteLowReq):  # a remote worker's half (protocol 3): the client sent the S x S proxy
        return run_matte_low(req, pipeline_ctx, model, in_size=(size, size))
    return run_matte(req, pipeline_ctx, model, work_width=size, in_size=lambda w, h: (size, size))


def _remote_split(req: object, ctx: EngineCtx, send) -> object:  # noqa: ANN001
    """`rushes.engines.remote.RemoteEngine` calls this instead of sending ``req`` whole: only the S x S proxy goes to
    the worker and only the low-resolution alpha comes back (`run_matte_remote`)."""
    if not isinstance(req, MatteReq):
        return send(req, None)
    size = INPUT_SIZE[_name(ctx)]
    return run_matte_remote(req, ctx, send, work_width=size, in_size=lambda w, h: (size, size))


birefnet.remote_split = _remote_split  # type: ignore[attr-defined]
birefnet.remote_batch = True  # type: ignore[attr-defined]  # protocol 3: one pipeline over tiny proxy pieces


def _remote_cache_material(backend: str) -> dict[str, int]:
    """Worker settings needed to derive the exact width for a request before it is sent."""
    return {"inference_batch_limit": matte_batch_for_backend(backend), "frame_budget": matte_budget()}


def _remote_request_cache_material(req: object, backend: str, params: dict, advertised: dict[str, object]) -> dict[str, int]:
    """The exact ONNX width for this model and source geometry, using the worker's advertised settings."""
    if not isinstance(req, MatteReq):
        return {k: int(v) for k, v in advertised.items() if isinstance(v, int)}
    name = str(params.get("model") or "")
    if name not in INPUT_SIZE:
        return {k: int(v) for k, v in advertised.items() if isinstance(v, int)}
    side = INPUT_SIZE[name]
    lo = low_size(display_size(req.rush), side)
    limit = int(advertised.get("inference_batch_limit") or advertised.get("inference_batch") or 1)
    budget = int(advertised.get("frame_budget") or matte_budget())
    return {"inference_batch": matte_effective_batch(side, lo[0] * lo[1], backend, budget=budget, limit=limit)}


birefnet.remote_cache_material = _remote_cache_material  # type: ignore[attr-defined]
birefnet.remote_request_cache_material = _remote_request_cache_material  # type: ignore[attr-defined]


@birefnet.prober
def _probe(backend: str) -> bool:
    """onnxruntime is installed and offers this backend's execution provider (models are checked at run time)."""
    from ..hardware import ort_backend_available  # noqa: PLC0415

    return ort_backend_available(backend)


def auto_model(backend: str, vram_gb: float | None = None) -> tuple[str, str]:
    """``(model, why)`` for ``model = "auto"``: CPU, or a GPU whose memory is unknown or under 10 GB -> general-lite;
    10 GB or more -> portrait; 24 GB or more -> hr-matting. ``vram_gb`` defaults to the total memory of the GPU ONNX
    Runtime runs on (`rushes.hardware.gpu_vram_gb`, device `rushes.hardware.ort_device`): total, not free, so the
    choice is the same on every run of the machine."""
    from .. import hardware  # noqa: PLC0415

    b = hardware.model_backend(backend)
    if b == "cpu":
        return "general-lite", "auto on CPU: general-lite, about 6.2 GB peak per worker; portrait and hr-matting do not fit"
        " a typical CPU budget"
    mem = hardware.gpu_vram_gb(b) if vram_gb is None else vram_gb
    # this machine's ONNX Runtime device; a remote worker's GPU (assumed memory from its health) is named by the caller
    dev = b if hardware.assumed_device_memory(b) else f"{b} device {hardware.ort_device(b)}"
    if mem is None:
        return "general-lite", f"auto on {dev}: GPU memory unknown, so general-lite"
    if mem >= AUTO_HR_VRAM_GB:
        return "hr-matting", f"auto on {dev}: {mem:.0f} GB >= {AUTO_HR_VRAM_GB:.0f} GB, so hr-matting"
    if mem >= AUTO_PORTRAIT_VRAM_GB:
        return "portrait", f"auto on {dev}: {mem:.0f} GB >= {AUTO_PORTRAIT_VRAM_GB:.0f} GB, so portrait"
    return "general-lite", f"auto on {dev}: {mem:.1f} GB < {AUTO_PORTRAIT_VRAM_GB:.0f} GB, so general-lite"


@birefnet.resolver
def _resolve(params: dict, backend: str) -> tuple[dict, str]:
    """``model = "auto"`` -> a concrete model for this backend; an explicit model always wins. `BoundEngine.params`
    calls it once per backend per stage, so every piece of a run gets the same model."""
    if params.get("model", "auto") != "auto":
        return params, ""
    model, why = auto_model(backend)
    return {**params, "model": model}, why


@birefnet.models
def _required_models(params: dict, backend: str) -> tuple[str, ...]:
    """The one concrete registry model selected after ``model = auto`` resolution."""
    name = str(params.get("model") or "auto")
    if name == "auto":
        name = auto_model(backend)[0]
    return (MODELS[name],)
