"""CUDA/FP16 mechanics for matte/birefnet; no portrait weights or GPU required."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest


def test_fp16_conversion_keeps_float32_io_and_caches_by_source_and_converter(tmp_path, monkeypatch):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxconverter_common")
    from onnx import TensorProto, helper, numpy_helper

    from rushes.engines import matte_birefnet as mb

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 2])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["n", 2])
    weight = numpy_helper.from_array(np.eye(2, dtype=np.float32), "weight")
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "weight"], ["logits"]), helper.make_node("Sigmoid", ["logits"], ["y"])],
        "tiny-matte",
        [x],
        [y],
        [weight],
    )
    source = tmp_path / "tiny.onnx"
    onnx.save_model(helper.make_model(graph), source)
    monkeypatch.setattr(mb, "_converter_version", lambda: "test.1")

    converted, digest = mb._fp16_model(source)
    before = converted.stat().st_mtime_ns
    again, again_digest = mb._fp16_model(source)
    model = onnx.load_model(converted)

    assert converted == again == mb._fp16_cache_path(source, hashlib.sha256(source.read_bytes()).hexdigest(), "test.1")
    assert digest == again_digest == hashlib.sha256(converted.read_bytes()).hexdigest()
    assert converted.with_name(converted.name + ".sha256").read_text().strip() == digest
    assert converted.stat().st_mtime_ns == before
    assert model.graph.input[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert model.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert any(item.data_type == TensorProto.FLOAT16 for item in model.graph.initializer)
    assert any(node.op_type == "Sigmoid" for node in model.graph.node)
    ort = pytest.importorskip("onnxruntime")
    out = ort.InferenceSession(str(converted), providers=["CPUExecutionProvider"]).run(
        None, {"x": np.array([[0.0, 2.0]], dtype=np.float32)}
    )[0]
    assert out.dtype == np.float32
    assert np.allclose(out, 1 / (1 + np.exp(-np.array([[0.0, 2.0]]))), atol=1e-3)


def test_cuda_session_options_and_tensorrt_cache_are_forwarded(tmp_path, monkeypatch):
    from rushes import hardware
    from rushes.engines import matte_birefnet as mb

    source = tmp_path / "model.onnx"
    source.write_bytes(b"model")
    models = tmp_path / "models"
    seen = {}
    monkeypatch.setattr("rushes.models.models_dir", lambda: models)
    monkeypatch.setattr(
        hardware, "ort_session", lambda model, providers, **kwargs: seen.update(model=model, providers=providers, **kwargs)
    )

    mb._session.cache_clear()
    mb._session(str(source), "cuda", 2, "fp32", "heuristic", True, False)
    mb._session.cache_clear()

    cuda = seen["provider_options"]["CUDAExecutionProvider"]
    trt = seen["provider_options"]["TensorrtExecutionProvider"]
    assert seen["providers"] == ["cuda"] and seen["graph_optimization"] == "all"
    assert cuda == {"cudnn_conv_algo_search": "HEURISTIC", "use_tf32": "1", "arena_extend_strategy": "kSameAsRequested"}
    assert seen["prepend_providers"] == ["TensorrtExecutionProvider"]
    assert trt["trt_engine_cache_enable"] == "1" and trt["trt_fp16_enable"] == "0"
    assert str(trt["trt_engine_cache_path"]).startswith(str(models))


class _ArraySession:
    def __init__(self, value: float):
        self.value = value
        self.calls = 0

    def run(self, outputs, feeds):  # noqa: ANN001
        self.calls += 1
        x = next(iter(feeds.values()))
        return [np.full((len(x), 1, 2, 2), self.value, np.float32)]


def test_runtime_numerics_guard_caches_failure_and_falls_back_to_fp32():
    from rushes.engines import matte_birefnet as mb

    mb._NUMERIC_CHECKS.clear()
    fp16, reference, fallback = _ArraySession(1.0), _ArraySession(0.0), _ArraySession(0.0)
    key = ("source", "device", "converted", False)
    guarded = mb._GuardedFp16Session(fp16, lambda: reference, lambda: fallback, key)
    logs = []
    x = np.zeros((1, 3, 2, 2), np.float32)

    got = guarded.run_array("x", "y", x, logs.append)
    again = guarded.run_array("x", "y", x, logs.append)

    assert np.array_equal(got, np.zeros_like(got)) and np.array_equal(again, got)
    assert mb._NUMERIC_CHECKS[key] is False and fp16.calls == 1 and reference.calls == 1 and fallback.calls == 2
    assert len(logs) == 1 and "falling back to fp32" in logs[0]


def test_cuda_inference_uses_io_binding():
    from rushes.engines.matte_birefnet import _ort_run

    class Binding:
        def bind_cpu_input(self, name, value):  # noqa: ANN001
            self.input = (name, value)

        def bind_output(self, name, device, device_id):  # noqa: ANN001
            self.output = (name, device, device_id)

        def copy_outputs_to_cpu(self):
            return [np.ones((1, 1, 2, 2), np.float32)]

    class Session:
        def __init__(self):
            self.binding = Binding()

        def io_binding(self):
            return self.binding

        def run_with_iobinding(self, binding):
            assert binding is self.binding

    session = Session()
    x = np.zeros((1, 3, 2, 2), np.float32)
    got = _ort_run(session, "input", "output", x, io_binding=True)
    assert np.array_equal(got, np.ones((1, 1, 2, 2), np.float32))
    assert session.binding.input[0] == "input" and session.binding.input[1] is x
    assert session.binding.output == ("output", "cuda", 0)


def test_effective_precision_changes_engine_fingerprint(ctx_factory, monkeypatch):
    from rushes.engines import BoundEngine
    from rushes.engines import matte_birefnet as mb

    monkeypatch.setattr(mb, "_trt_available", lambda backend: False)
    monkeypatch.setattr(mb, "_converter_version", lambda: "1.16.0")
    first = BoundEngine(mb.birefnet, ("cuda",)).fingerprint()
    monkeypatch.setattr(mb, "_converter_version", lambda: "1.17.0")
    second = BoundEngine(mb.birefnet, ("cuda",)).fingerprint()
    assert first != second

    auto_ctx = ctx_factory(**{"matte.params.precision": "auto"})
    fp32_ctx = ctx_factory(**{"matte.params.precision": "fp32"})
    auto = BoundEngine(mb.birefnet, ("cuda",))
    fp32 = BoundEngine(mb.birefnet, ("cuda",))
    assert fp32.params(fp32_ctx)["precision"] == "fp32"
    assert auto.fingerprint(ctx=auto_ctx, req=SimpleNamespace()) != fp32.fingerprint(ctx=fp32_ctx, req=SimpleNamespace())


class _EdgeSession:
    """Logits equal to the reference except a few pixels, as half precision moves a matte's steepest edge pixels."""

    def __init__(self, edge: float):
        self.edge = edge
        self.calls = 0

    def run(self, outputs, feeds):  # noqa: ANN001
        self.calls += 1
        x = next(iter(feeds.values()))
        y = np.zeros((len(x), 1, 64, 64), np.float32)
        y[:, 0, 0, :3] = self.edge
        return [y]


def test_runtime_numerics_guard_keeps_fp16_when_only_a_few_edge_pixels_move():
    from rushes.engines import matte_birefnet as mb

    mb._NUMERIC_CHECKS.clear()
    fp16, reference, fallback = _EdgeSession(0.35), _EdgeSession(0.0), _EdgeSession(0.0)
    key = ("source", "device", "converted-edge", False)
    guarded = mb._GuardedFp16Session(fp16, lambda: reference, lambda: fallback, key)
    logs = []

    guarded.run_array("x", "y", np.zeros((1, 3, 64, 64), np.float32), logs.append)

    assert mb._NUMERIC_CHECKS[key] is True and fallback.calls == 0  # max ~22 codes on 3 of 4096 pixels: fp16 kept
    assert len(logs) == 1 and "passed" in logs[0] and "p99.9" in logs[0]


def test_runtime_numerics_guard_rejects_non_finite_fp16():
    from rushes.engines import matte_birefnet as mb

    mb._NUMERIC_CHECKS.clear()
    fp16, reference, fallback = _EdgeSession(float("nan")), _EdgeSession(0.0), _EdgeSession(0.0)
    key = ("source", "device", "converted-nan", False)
    guarded = mb._GuardedFp16Session(fp16, lambda: reference, lambda: fallback, key)
    logs = []

    guarded.run_array("x", "y", np.zeros((1, 3, 64, 64), np.float32), logs.append)

    assert mb._NUMERIC_CHECKS[key] is False and "non-finite" in logs[0]
