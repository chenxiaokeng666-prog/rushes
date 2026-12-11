"""``matte/birefnet``: BiRefNet (MIT code and weights) on ONNX Runtime, plus the Rushes temporal alpha filter.

``matte.params.model``: ``auto`` (default; chosen from the backend and the GPU's total memory, `auto_model`, ADR 0009
addendum), or one named explicitly, which always wins: ``hr-matting`` (2048 px square input, the best hair),
``portrait`` (1024 px) or ``general-lite`` (1024 px, swin-tiny, fastest). They are the registry's ``birefnet-<name>``
ONNX exports (``rushes models fetch birefnet-general-lite``). rembg is not used: its default model (BRIA RMBG) is
non-commercial and it downloads its own weights; neither may ever happen implicitly (ADR 0009).

On CUDA, ``matte.params.precision = "auto"`` uses an atomically cached keep-I/O-float32 fp16 model and tuned CUDA EP
options; a remote worker compares the first fp16 alpha with fp32 before keeping it. TensorRT EP is opt-in because its
engine build is slow. Other ONNX Runtime backends stay fp32.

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
import gc
import hashlib
import importlib.metadata
import importlib.util
import re
import threading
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
FP32_OPS = ("Resize", "ReduceMean", "Softmax", "Sigmoid")
FP16_RECIPE = 2  # bump when the conversion recipe (block list, output casts) changes: a new cached copy
# fp16 vs fp32 self-check on one frame. A handful of edge pixels always move a few percent in half precision (the
# sigmoid is steepest exactly at the matte edge), so the gate is on the bulk of the frame, not its single worst pixel:
# the mean and the 99.9th percentile must be tiny, and the worst pixel only has to rule out garbage (NaN, inverted or
# collapsed alpha).
MEAN_FP16_ALPHA_DIFF = 0.5 / 255
P999_FP16_ALPHA_DIFF = 4 / 255
MAX_FP16_ALPHA_DIFF = 64 / 255
_FP16_LOCK = threading.Lock()
_NUMERIC_LOCK = threading.Lock()
_NUMERIC_CHECKS: dict[tuple[str, str, str, bool], bool] = {}

# Device memory one more frame in a CUDA inference batch costs, in MiB at a 1024 px input (a worker sizes its batch to
# the GPU memory free when a job starts: `rushes.engines.matte.plan_batch`). Estimated from the measured CPU peak above
# (about 5.8 GB of activations per 1024 px frame in fp32, half that in fp16), and consistent with the 16 GB worker
# log: portrait fp16 at batch 4 (about 11.6 GB plus weights) fits an idle card but spills once desktop apps hold
# 3-4 GB. general-lite (swin-tiny) is smaller; the same figure keeps it safe. 2048 px (hr-matting) costs four times as
# much. Refine with measured CUDA peaks per model when a worker reports them.
BATCH_FRAME_MIB = {"fp16": 2900.0, "fp32": 5900.0}


def batch_frame_mib(size: int, precision: str) -> float:
    """`BATCH_FRAME_MIB` for an S x S input (activations grow with the pixel count)."""
    return BATCH_FRAME_MIB.get(precision, BATCH_FRAME_MIB["fp32"]) * (size / 1024) ** 2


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
    "precision": {
        "type": "string",
        "enum": ["auto", "fp32", "fp16"],
        "default": "auto",
        "description": "ONNX precision. auto uses fp16 on CUDA when onnxconverter-common is installed, otherwise "
        "fp32. FP16 is never used on non-CUDA backends; the first remote-worker frame is checked against fp32.",
    },
    "cuda_algo": {
        "type": "string",
        "enum": ["exhaustive", "heuristic"],
        "default": "exhaustive",
        "description": "CUDA EP cuDNN convolution search. exhaustive gives the fastest steady state; heuristic starts faster.",
    },
    "trt": {
        "type": "boolean",
        "default": False,
        "description": "Use TensorRT EP ahead of CUDA when ONNX Runtime exposes it. Off by default because engine build is slow.",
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


def _converter_version() -> str:
    """Installed converter version, or ``""`` when the optional converter cannot be imported."""
    try:
        if importlib.util.find_spec("onnxconverter_common") is None:
            return ""
        return importlib.metadata.version("onnxconverter-common")
    except (ImportError, importlib.metadata.PackageNotFoundError, ValueError):
        return ""


def _effective_precision(requested: str, backend: str, *, auto: str | None = None) -> str:
    """Resolve a requested precision. Only CUDA can use fp16; an explicit unavailable fp16 is an engine error."""
    from ..hardware import model_backend  # noqa: PLC0415

    if model_backend(backend) != "cuda":
        return "fp32"
    if requested == "fp32":
        return "fp32"
    if requested == "auto" and auto in ("fp16", "fp32"):
        return auto
    if requested == "fp16" and auto == "fp16":
        return "fp16"
    if requested == "fp16" and auto == "fp32":
        raise EngineError(
            "unavailable",
            "the remote CUDA worker cannot build the requested fp16 BiRefNet model",
            fix='install the matte extra on the worker, or set matte.params.precision = "fp32"',
        )
    if _converter_version():
        return "fp16"
    if requested == "auto":
        return "fp32"
    raise EngineError(
        "unavailable",
        "matte/birefnet fp16 needs onnxconverter-common",
        fix="install the matte extra (pip install 'rushes[matte]'), or set matte.params.precision = \"fp32\"",
    )


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _source_sha(path: Path) -> str:
    """The verified model-fetch stamp when present; otherwise a full hash (used by synthetic tests and user models)."""
    stamp = path.with_name(path.name + ".sha256")
    try:
        value = stamp.read_text().strip().lower()
    except OSError:
        value = ""
    return value if re.fullmatch(r"[0-9a-f]{64}", value) else _sha256(path)


def _fp16_cache_path(model: Path, source_sha: str, converter_version: str) -> Path:
    version = re.sub(r"[^A-Za-z0-9_.-]+", "-", converter_version).strip("-") or "unknown"
    return model.with_name(f"{model.stem}.rushes-fp16-{source_sha}-occ-{version}-r{FP16_RECIPE}.onnx")


def _float32_outputs(model):  # noqa: ANN001, ANN202 - onnx.ModelProto
    """Every graph output declared float32, whatever the converter left. With ``keep_io_types`` and an output produced
    by a blocked (fp32) op, onnxconverter-common can still declare that output float16, which then fails to load or
    hands back half floats. A final Cast to float32 per such output makes the declared type true either way (a Cast
    from float32 to float32 is a no-op)."""
    from onnx import TensorProto, helper  # noqa: PLC0415

    graph = model.graph
    for out in graph.output:
        tt = out.type.tensor_type
        if tt.elem_type != TensorProto.FLOAT16:
            continue
        pre = f"{out.name}__rushes_fp16_out"
        for node in graph.node:
            node.output[:] = [pre if o == out.name else o for o in node.output]
            node.input[:] = [pre if i == out.name else i for i in node.input]
        graph.node.append(helper.make_node("Cast", [pre], [out.name], to=TensorProto.FLOAT, name=f"{pre}_cast"))
        tt.elem_type = TensorProto.FLOAT
    return model


def _fp16_model(model: Path) -> tuple[Path, str]:
    """Build or verify the atomic fp16 model cache next to ``model``; return its path and content hash."""
    source_sha, version = _source_sha(model), _converter_version()
    if not version:
        raise EngineError(
            "unavailable",
            "matte/birefnet fp16 needs onnxconverter-common",
            fix="install the matte extra (pip install 'rushes[matte]'), or set matte.params.precision = \"fp32\"",
        )
    dest = _fp16_cache_path(model, source_sha, version)
    stamp = dest.with_name(dest.name + ".sha256")

    def intact() -> str:
        try:
            digest = stamp.read_text().strip().lower()
        except OSError:
            return ""
        return digest if dest.is_file() and re.fullmatch(r"[0-9a-f]{64}", digest) and _sha256(dest) == digest else ""

    with _FP16_LOCK:
        if digest := intact():
            return dest, digest
        try:
            import onnx  # noqa: PLC0415 - optional matte dependency
            from onnxconverter_common import float16  # noqa: PLC0415 - optional matte dependency
        except ImportError as e:
            raise EngineError(
                "unavailable",
                "matte/birefnet fp16 needs onnx and onnxconverter-common",
                fix="install the matte extra (pip install 'rushes[matte]'), or set matte.params.precision = \"fp32\"",
            ) from e
        from ..cache import atomic_write, file_lock  # noqa: PLC0415

        with file_lock(dest.with_name(dest.name + ".lock")):
            if digest := intact():
                return dest, digest
            converted = _float32_outputs(
                float16.convert_float_to_float16(onnx.load_model(str(model)), keep_io_types=True, op_block_list=list(FP32_OPS))
            )
            with atomic_write(dest) as tmp:
                onnx.save_model(converted, str(tmp))
            digest = _sha256(dest)
            with atomic_write(stamp) as tmp:
                tmp.write_text(digest + "\n")
            return dest, digest


def _trt_cache_dir(model: Path, source_sha: str) -> Path:
    from ..models import models_dir  # noqa: PLC0415

    path = models_dir() / "tensorrt" / f"{model.stem}-{source_sha}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _new_session(model: Path, source: Path, backend: str, threads: int, cuda_algo: str, trt: bool):  # noqa: ANN202
    from ..hardware import model_backend, ort_session  # noqa: PLC0415

    low = model_backend(backend) == "cpu"
    if model_backend(backend) != "cuda":
        return ort_session(model, [backend], low_memory=low, threads=threads)
    cuda = {
        "cudnn_conv_algo_search": cuda_algo.upper(),
        "use_tf32": "1",
        "arena_extend_strategy": "kSameAsRequested",
    }
    prepend: list[str] = []
    options: dict[str, dict[str, object]] = {"CUDAExecutionProvider": cuda}
    if trt:
        prepend.append("TensorrtExecutionProvider")
        options["TensorrtExecutionProvider"] = {
            "trt_fp16_enable": "1" if model != source else "0",
            "trt_engine_cache_enable": "1",
            "trt_engine_cache_path": str(_trt_cache_dir(source, _source_sha(source))),
        }
    return ort_session(
        model,
        [backend],
        low_memory=False,
        threads=threads,
        graph_optimization="all",
        provider_options=options,
        prepend_providers=prepend,
    )


def _ort_run(sess, inp: str, out: str, x: np.ndarray, *, io_binding: bool) -> np.ndarray:  # noqa: ANN001
    """One ONNX call. CUDA binds the CPU input and GPU output explicitly, then performs the one required readback."""
    if not io_binding or not all(hasattr(sess, name) for name in ("io_binding", "run_with_iobinding")):
        return np.asarray(sess.run([out], {inp: x})[0])
    binding = sess.io_binding()
    binding.bind_cpu_input(inp, x)
    binding.bind_output(out, "cuda", 0)
    sess.run_with_iobinding(binding)
    return np.asarray(binding.copy_outputs_to_cpu()[0])


class _GuardedFp16Session:
    """An fp16 CUDA session with a one-frame fp32 alpha check on first remote-worker use."""

    def __init__(self, fp16, reference, fallback, key: tuple[str, str, str, bool]):  # noqa: ANN001
        self._fp16, self._reference, self._fallback, self._key = fp16, reference, fallback, key
        self._fp32 = None

    def __getattr__(self, name: str):  # noqa: ANN204
        active = self._fp16 if self._fp16 is not None else self._fp32
        return getattr(active, name)

    def _fp32_fallback(self):  # noqa: ANN202
        if self._fp32 is None:
            fp16, self._fp16 = self._fp16, None
            del fp16
            gc.collect()  # release the CUDA arena before allocating the full fp32 session
            self._fp32 = self._fallback()
            self._fallback = None
        return self._fp32

    def run_array(self, inp: str, out: str, x: np.ndarray, log) -> np.ndarray:  # noqa: ANN001
        with _NUMERIC_LOCK:
            safe = _NUMERIC_CHECKS.get(self._key)
        if safe is not None:
            if safe:
                self._reference = None
                return _ort_run(self._fp16, inp, out, x, io_binding=True)
            return _ort_run(self._fp32_fallback(), inp, out, x, io_binding=True)

        fp16_raw = _ort_run(self._fp16, inp, out, x[:1], io_binding=True)
        reference = self._reference()
        try:
            fp32_raw = _ort_run(reference, inp, out, x[:1], io_binding=False)
        finally:
            del reference
            gc.collect()
        self._reference = None
        a16 = 1.0 / (1.0 + np.exp(-fp16_raw.astype(np.float32)))
        a32 = 1.0 / (1.0 + np.exp(-fp32_raw.astype(np.float32)))
        diff = np.abs(a16 - a32)
        finite = bool(np.isfinite(a16).all())
        maximum, mean = float(diff.max(initial=0)), float(diff.mean())
        p999 = float(np.quantile(diff, 0.999)) if diff.size else 0.0
        safe = finite and maximum <= MAX_FP16_ALPHA_DIFF and p999 <= P999_FP16_ALPHA_DIFF and mean <= MEAN_FP16_ALPHA_DIFF
        with _NUMERIC_LOCK:
            _NUMERIC_CHECKS[self._key] = safe
        if safe:
            log(
                f"fp16 numerics check passed (max {maximum * 255:.3f}, p99.9 {p999 * 255:.3f}, mean {mean * 255:.3f} alpha codes)"
            )
            return fp16_raw if len(x) == 1 else _ort_run(self._fp16, inp, out, x, io_binding=True)
        log(
            f"fp16 numerics check failed (max {maximum * 255:.3f}, p99.9 {p999 * 255:.3f}, mean {mean * 255:.3f} alpha codes"
            f"{'' if finite else ', non-finite'}); "
            "falling back to fp32 for this model and device"
        )
        return _ort_run(self._fp32_fallback(), inp, out, x, io_binding=True)


@functools.lru_cache(maxsize=1)
def _session(
    model: str,
    backend: str,
    threads: int = 1,
    precision: str = "fp32",
    cuda_algo: str = "exhaustive",
    trt: bool = False,
    guard: bool = False,
):  # noqa: ANN202
    """The cached BiRefNet session on ``backend``. CPU uses the low-memory ORT configuration; CUDA uses full graph
    optimisation and its provider tuning, plus the selected fp32/fp16 model and optional TensorRT provider. A remote
    worker asks for the guarded fp16 session so its first frame is compared with a temporary fp32 reference."""
    from ..hardware import model_backend, ort_device  # noqa: PLC0415

    source = Path(model)
    effective = _effective_precision(precision, backend)
    if effective == "fp32":
        return _new_session(source, source, backend, threads, cuda_algo, trt)
    fp16, fp16_sha = _fp16_model(source)
    primary = _new_session(fp16, source, backend, threads, cuda_algo, trt)
    if not guard or model_backend(backend) != "cuda":
        return primary
    key = (_source_sha(source), ort_device(backend), fp16_sha, bool(trt))
    reference = functools.partial(_new_session, source, source, "cpu", threads, cuda_algo, False)
    fallback = functools.partial(_new_session, source, source, backend, threads, cuda_algo, False)
    return _GuardedFp16Session(primary, reference, fallback, key)


on_release(_session.cache_clear)


def birefnet_model(sess, default_size: int = 1024, log=lambda s: None) -> tuple[Model, int]:  # noqa: ANN001, B008
    """(`Model`, S) for a BiRefNet session with a square input S (the one the model declares, else ``default_size``,
    the model's `INPUT_SIZE`). The model is given the frame already squashed to S x S (``in_size``); ``pre`` normalises
    it (ImageNet), ``run`` is one inference, ``post`` the sigmoid: the CPU steps run on the matte pool, so the session
    (the GPU) never waits for them. Dynamic-batch exports use one call for several frames; fixed-batch exports keep
    their one-frame calls."""
    inp = sess.get_inputs()[0]
    output = sess.get_outputs()[0]
    size = int(inp.shape[-1]) if isinstance(inp.shape[-1], int) else int(default_size)
    get_providers = getattr(sess, "get_providers", None)
    providers = list(get_providers() or []) if callable(get_providers) else []
    use_io_binding = any(p in providers for p in ("CUDAExecutionProvider", "TensorrtExecutionProvider"))

    def pre(rgb: np.ndarray) -> np.ndarray:
        x = np.asarray(rgb, np.float32) / np.float32(255)
        return np.ascontiguousarray(((x - _MEAN) / _STD).transpose(2, 0, 1)[None], np.float32)

    def run(x: np.ndarray) -> np.ndarray:
        if isinstance(sess, _GuardedFp16Session):
            result = sess.run_array(inp.name, output.name, x, log)
        else:
            result = _ort_run(sess, inp.name, output.name, x, io_binding=use_io_binding)
        return result[0, 0]

    can_batch = not (isinstance(inp.shape[0], int) and inp.shape[0] == 1)

    def batch(xs: list[object]) -> list[object]:
        """Use one ONNX call when this export accepts a batch; remember fixed-batch exports and keep their bytes."""
        nonlocal can_batch
        arrays = [np.asarray(x) for x in xs]
        if not can_batch or len(arrays) == 1:
            return [run(x) for x in arrays]
        try:
            joined = np.concatenate(arrays, axis=0)
            if isinstance(sess, _GuardedFp16Session):
                result = sess.run_array(inp.name, output.name, joined, log)
            else:
                result = _ort_run(sess, inp.name, output.name, joined, io_binding=use_io_binding)
        except Exception as e:  # fixed-batch ONNX exports reject N > 1; do not pay that exception again
            if "dimension" not in str(e).lower() and "shape" not in str(e).lower():
                raise
            can_batch = False
            return [run(x) for x in arrays]
        return [result[i, 0] for i in range(len(arrays))]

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
    precision = _effective_precision(str(ctx.params.get("precision") or "auto"), ctx.backend)
    cuda_algo = str(ctx.params.get("cuda_algo") or "exhaustive")
    trt = bool(ctx.params.get("trt", False))
    session_args = (str(_model(name)), ctx.backend, ort_threads, precision, cuda_algo, trt, ctx.infer_lock is not None)
    if ctx.infer_lock is None:
        sess = _session(*session_args)
    else:
        with ctx.infer_lock:  # two in-flight worker requests must not race the several-GB session construction
            sess = _session(*session_args)
    pipeline_ctx = replace(ctx, threads=pipeline_threads)
    get = getattr(sess, "get_providers", None)
    ctx.log(f"onnxruntime providers on {ctx.backend}: {', '.join(get()) if callable(get) else 'unknown'}")
    ctx.log(f"effective precision on {ctx.backend}: {precision}")
    model, size = birefnet_model(sess, INPUT_SIZE[name], ctx.log)
    model = replace(model, frame_mib=batch_frame_mib(size, precision))  # a worker sizes its CUDA batch with it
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


def _trt_available(backend: str) -> bool:
    from ..hardware import model_backend  # noqa: PLC0415

    if model_backend(backend) != "cuda":
        return False
    try:
        import onnxruntime as ort  # noqa: PLC0415 - optional matte dependency
    except ImportError:
        return False

    return "TensorrtExecutionProvider" in ort.get_available_providers()


def _precision_material(
    requested: str, backend: str, *, auto: str | None = None, version: str | None = None
) -> dict[str, object]:
    precision = _effective_precision(requested, backend, auto=auto)
    out: dict[str, object] = {"precision": precision}
    converter = _converter_version() if version is None else version
    if precision == "fp16":
        out["fp16_converter"] = converter or "unknown"
    return out


def _cache_material(backend: str) -> dict[str, object]:
    """Backend choices that affect local range output even when the profile says ``auto``."""
    return _precision_material("auto", backend) | {"tensorrt_available": _trt_available(backend)}


def _request_cache_material(req: object, backend: str, params: dict, advertised: dict[str, object]) -> dict[str, object]:
    """The effective local precision and TensorRT choice for a concrete request."""
    del req
    precision = str(params.get("precision") or "auto")
    out = _precision_material(precision, backend)
    out["tensorrt"] = bool(params.get("trt", False) and _trt_available(backend))
    return out


def _remote_cache_material(backend: str) -> dict[str, object]:
    """Worker settings needed to derive the exact width for a request before it is sent."""
    return {
        "inference_batch_limit": matte_batch_for_backend(backend),
        "frame_budget": matte_budget(),
        **_cache_material(backend),
    }


def _remote_request_cache_material(req: object, backend: str, params: dict, advertised: dict[str, object]) -> dict[str, object]:
    """The exact ONNX width for this model and source geometry, using the worker's advertised settings."""
    precision = str(params.get("precision") or advertised.get("precision") or "fp32")
    version = str(advertised.get("fp16_converter") or "")
    out = _precision_material(precision, backend, auto=str(advertised.get("precision") or ""), version=version)
    out["tensorrt"] = bool(params.get("trt", False) and advertised.get("tensorrt_available", False))
    if not isinstance(req, MatteReq):
        return out
    name = str(params.get("model") or "")
    if name not in INPUT_SIZE:
        return out
    side = INPUT_SIZE[name]
    lo = low_size(display_size(req.rush), side)
    limit = int(advertised.get("inference_batch_limit") or advertised.get("inference_batch") or 1)
    budget = int(advertised.get("frame_budget") or matte_budget())
    out["inference_batch"] = matte_effective_batch(side, lo[0] * lo[1], backend, budget=budget, limit=limit)
    return out


birefnet.cache_material = _cache_material  # type: ignore[attr-defined]
birefnet.request_cache_material = _request_cache_material  # type: ignore[attr-defined]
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


def _resolve_values(params: dict, backend: str, *, remote_precision: str | None = None) -> tuple[dict, str]:
    """Resolve model and precision once for the backend; a remote worker may supply its own converter capability."""
    out, reasons = dict(params), []
    if out.get("model", "auto") == "auto":
        out["model"], why = auto_model(backend)
        reasons.append(why)
    requested = str(out.get("precision") or "auto")
    effective = _effective_precision(requested, backend, auto=remote_precision)
    if effective != requested:
        out["precision"] = effective
        if requested == "auto":
            detail = "onnxconverter-common is available" if effective == "fp16" else "fp16 conversion is unavailable"
            reasons.append(f"auto precision on {backend}: {effective} ({detail})")
        else:
            reasons.append(f"{requested} is CUDA-only; using fp32 on {backend}")
    return out, "; ".join(reasons)


@birefnet.resolver
def _resolve(params: dict, backend: str) -> tuple[dict, str]:
    """Resolve ``model`` and ``precision`` once per backend, including a later fallback backend."""
    return _resolve_values(params, backend)


def _remote_resolve(params: dict, backend: str, advertised: dict[str, object]) -> tuple[dict, str]:
    """Resolve ``precision = auto`` against the worker's converter capability advertised by health."""
    remote_precision = str(advertised.get("precision") or "")
    return _resolve_values(params, backend, remote_precision=remote_precision if remote_precision in ("fp16", "fp32") else None)


birefnet.remote_resolve_params = _remote_resolve  # type: ignore[attr-defined]


@birefnet.models
def _required_models(params: dict, backend: str) -> tuple[str, ...]:
    """The one concrete registry model selected after ``model = auto`` resolution."""
    name = str(params.get("model") or "auto")
    if name == "auto":
        name = auto_model(backend)[0]
    return (MODELS[name],)
