"""``matte/birefnet``: BiRefNet (MIT code and weights) on ONNX Runtime, plus the Rushes temporal alpha filter.

The model is always named explicitly (``matte.params.model``): ``hr-matting`` (default; 2048 px square input, the
best hair), ``portrait`` (1024 px) or ``general-lite`` (1024 px, swin-tiny, fastest). They are the registry's
``birefnet-<name>`` ONNX exports (``rushes models fetch birefnet-hr-matting``). rembg is not used: its default model
(BRIA RMBG) is non-commercial and it downloads its own weights; neither may ever happen implicitly (ADR 0009).

Per frame: the RGB frame squashed to the model's square input, ImageNet-normalised, one inference, a sigmoid, then
`rushes.engines.matte.run_matte` restores the aspect ratio at the model's width (at most the source width), lifts the
matte onto the full-resolution luma and smooths it over time. Needs the ``matte`` extra (onnxruntime).
"""

from __future__ import annotations

import functools
import importlib.util
import os
from pathlib import Path

import numpy as np

from .matte import MATTE, OVERLAP_S, TEMPORAL, Infer, MatteReq, MatteRes, run_matte
from .ports import EngineCtx, EngineError

# params.model -> registry model id; the sha256 prefix pins the weights into the engine fingerprint
MODELS = {"hr-matting": "birefnet-hr-matting", "portrait": "birefnet-portrait", "general-lite": "birefnet-general-lite"}
_SHA = {"hr-matting": "45b7d92ce0e2", "portrait": "1ba1c8ff5a7b", "general-lite": "5600024376f5"}
# Peak memory of one worker on CPU, measured at 1024 px (low_memory session, 8 intra-op threads): general-lite
# 6.0 GB and portrait 7.6 GB for the session alone (weights + activations, about 5.8 GB of them at 1024 px), plus
# about 0.4 GB for decode, guided upsample and encode at 1080p; a portrait run was killed under an 8 GB cap.
# hr-matting's 2048 px input needs about four times the activations (estimated 24 GB; not measured).
MEM_GB = 9.0
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)

# model = "auto" (ADR 0009 addendum): chosen from the backend and free GPU memory, measured peaks per worker.
AUTO_PORTRAIT_VRAM_GB = 10.0  # portrait needs about 7.6 GB for the session at 1024 px
AUTO_HR_VRAM_GB = 24.0  # hr-matting's 2048 px input needs about four times the activations

PARAMS = {
    "model": {
        "type": "string",
        "enum": ["auto", *MODELS],
        "default": "auto",
        "description": "BiRefNet model: auto (CPU or a GPU with under 10 GB free -> general-lite; 10 GB or more -> "
        "portrait; 24 GB or more -> hr-matting), or one named explicitly (always wins): hr-matting (2048 px input, best "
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


def unavailable_reason(model: str = "hr-matting") -> str:
    """Why ``matte/birefnet`` with ``model`` cannot run here (with the fix), or ""."""
    if importlib.util.find_spec("onnxruntime") is None:
        return "matte/birefnet needs onnxruntime: install the matte extra (pip install 'rushes[matte]')"
    try:
        _model(model)
    except EngineError as e:
        return f"matte/birefnet needs its model: {e.fix}"
    return ""


@functools.lru_cache(maxsize=1)
def _session(model: str, backend: str):  # noqa: ANN202
    from ..hardware import ort_session  # noqa: PLC0415

    return ort_session(Path(model), [backend], low_memory=True, threads=min(8, os.cpu_count() or 1))


def birefnet_infer(sess) -> tuple[Infer, int]:  # noqa: ANN001
    """(``rgb (H, W, 3) uint8 -> alpha (S, S) float32``, S) for a BiRefNet session with a fixed square input S."""
    from PIL import Image  # noqa: PLC0415

    inp = sess.get_inputs()[0]
    size = int(inp.shape[-1]) if isinstance(inp.shape[-1], int) else 1024

    def infer(rgb: np.ndarray) -> np.ndarray:
        x = np.asarray(Image.fromarray(rgb).resize((size, size), Image.BILINEAR), np.float32) / np.float32(255)
        x = ((x - _MEAN) / _STD).transpose(2, 0, 1)[None]
        out = sess.run(None, {inp.name: np.ascontiguousarray(x, np.float32)})[0][0, 0]
        return (1.0 / (1.0 + np.exp(-out))).astype(np.float32)

    return infer, size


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
def birefnet(req: MatteReq, ctx: EngineCtx) -> MatteRes:
    name = str(ctx.params.get("model") or "")
    if name == "auto":
        name = auto_model(ctx.backend)[0]
    if name not in MODELS:
        raise EngineError(
            "bad_input",
            f"matte/birefnet: model {name!r} is not allowed; name one of {', '.join(MODELS)} explicitly",
            fix='set matte.params.model, e.g. "hr-matting" (rembg\'s default model is non-commercial and never used)',
        )
    infer, size = birefnet_infer(_session(str(_model(name)), ctx.backend))
    return run_matte(req, ctx, infer, work_width=size)


@birefnet.prober
def _probe(backend: str) -> bool:
    """onnxruntime is installed and offers this backend's execution provider (models are checked at run time)."""
    from ..hardware import ort_backend_available  # noqa: PLC0415

    return ort_backend_available(backend)


def auto_model(backend: str, vram_gb: float | None = None) -> tuple[str, str]:
    """``(model, why)`` for ``model = "auto"``: CPU, or a GPU whose free memory is unknown or under 10 GB ->
    general-lite; 10 GB or more -> portrait; 24 GB or more -> hr-matting. ``vram_gb`` defaults to the measured free
    memory of the backend's largest GPU (`rushes.hardware.gpu_free_vram_gb`)."""
    from ..hardware import gpu_free_vram_gb, model_backend  # noqa: PLC0415

    b = model_backend(backend)
    if b == "cpu":
        return "general-lite", "auto on CPU: general-lite, about 6.2 GB peak per worker; portrait and hr-matting do not fit"
        " a typical CPU budget"
    free = gpu_free_vram_gb(b) if vram_gb is None else vram_gb
    if free is None:
        return "general-lite", f"auto on {b}: free GPU memory unknown, so general-lite"
    if free >= AUTO_HR_VRAM_GB:
        return "hr-matting", f"auto on {b}: {free:.0f} GB free >= {AUTO_HR_VRAM_GB:.0f} GB, so hr-matting"
    if free >= AUTO_PORTRAIT_VRAM_GB:
        return "portrait", f"auto on {b}: {free:.0f} GB free >= {AUTO_PORTRAIT_VRAM_GB:.0f} GB, so portrait"
    return "general-lite", f"auto on {b}: {free:.1f} GB free < {AUTO_PORTRAIT_VRAM_GB:.0f} GB, so general-lite"


@birefnet.resolver
def _resolve(params: dict, backend: str) -> tuple[dict, str]:
    """``model = "auto"`` -> a concrete model for this backend; an explicit model always wins."""
    if params.get("model", "auto") != "auto":
        return params, ""
    model, why = auto_model(backend)
    return {**params, "model": model}, why
