"""Memory-aware workers, ONNX session helper and the per-stage plan (DESIGN 8.7, 13)."""

from __future__ import annotations

import json
import sys
import types

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rushes import hardware
from rushes.cli import main
from rushes.profiles import load

CPU_ONLY = {
    "os": "Linux",
    "machine": "x86_64",
    "cpu_count": 8,
    "gpus": {},
    "vulkan": False,
    "vaapi_device": None,
    "ffmpeg": {"present": True, "working_encoders": {}},
    "onnxruntime_providers": ["CPUExecutionProvider"],
}


@given(
    st.floats(min_value=0.0, max_value=512.0, allow_nan=False),
    st.floats(min_value=0.0, max_value=2048.0, allow_nan=False),
    st.integers(min_value=1, max_value=256),
)
def test_workers_never_zero_and_bounded(mem_gb, max_memory_gb, cpu_count):
    n = hardware.workers_for(mem_gb, max_memory_gb, cpu_count)
    assert 1 <= n <= cpu_count


def test_workers_floor_by_memory():
    assert hardware.workers_for(2.0, 7.9, 16) == 3
    assert hardware.workers_for(2.0, 100.0, 4) == 4
    assert hardware.workers_for(50.0, 8.0, 4) == 1


def test_max_memory_default_is_sixty_percent_of_ram():
    assert hardware.max_memory_gb(0, total_gb=32.0) == pytest.approx(19.2)
    assert hardware.max_memory_gb(None, total_gb=32.0) == pytest.approx(19.2)
    assert hardware.max_memory_gb(12, total_gb=32.0) == 12.0


def test_doctor_warns_cpu_birefnet():
    plan = hardware.stage_plan(load("talking-head"), CPU_ONLY)
    matte = plan["matte"]
    assert matte["backend"] == "cpu"
    assert any("matte" in w and "CPU" in w for w in matte["warnings"])


def test_plan_says_untested_for_unconfirmed_gpu_paths():
    caps = {
        **CPU_ONLY,
        "gpus": {"nvidia": {"devices": ["x"]}},
        "onnxruntime_providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    }
    m = hardware.stage_plan(load("talking-head"), caps)["matte"]
    assert m["backend"] == "cuda"
    assert any("untested" in w for w in m["warnings"])


def test_ort_provider_mapping_drops_unavailable_and_keeps_cpu_last():
    avail = ["CPUExecutionProvider", "CUDAExecutionProvider"]
    assert hardware.ort_provider_names(["rocm", "cuda", "cpu"], avail) == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert hardware.ort_provider_names(["coreml", "directml"], avail) == ["CPUExecutionProvider"]
    full = ["MIGraphXExecutionProvider", "ROCMExecutionProvider", "CPUExecutionProvider"]
    assert hardware.ort_provider_names(["rocm"], full) == [
        "MIGraphXExecutionProvider",
        "ROCMExecutionProvider",
        "CPUExecutionProvider",
    ]


def test_ort_session_disables_cpu_arena(monkeypatch, tmp_path):
    seen = {}

    class Opts:
        enable_cpu_mem_arena = True

    class Sess:
        def __init__(self, path, sess_options=None, providers=None):
            seen.update(path=path, arena=sess_options.enable_cpu_mem_arena, providers=providers)

    fake = types.SimpleNamespace(
        SessionOptions=Opts,
        InferenceSession=Sess,
        get_available_providers=lambda: ["CPUExecutionProvider", "CUDAExecutionProvider"],
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    hardware.ort_session(tmp_path / "m.onnx", ["cuda", "rocm"])
    assert seen["arena"] is False
    assert seen["providers"] == ["CUDAExecutionProvider", "CPUExecutionProvider"]


def test_doctor_json_carries_stage_plan(capsys):
    main(["doctor", "--json"])
    env = json.loads(capsys.readouterr().out)
    assert "stage_plan" in env["data"] and "matte" in env["data"]["stage_plan"]
    assert env["data"]["max_memory_gb"] > 0


def test_max_memory_key_in_schema():
    assert load("talking-head").get("hardware.max_memory_gb") == 0
