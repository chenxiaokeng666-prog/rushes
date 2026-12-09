"""Memory-aware workers, ONNX session helper and the per-stage plan (DESIGN 8.7, 13)."""

from __future__ import annotations

import importlib.util
import json
import sys
import types

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rushes import hardware
from rushes.cli import main
from rushes.engines import EngineError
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


def test_doctor_warns_cpu_birefnet(matte_port):
    plan = hardware.stage_plan(load("talking-head"), CPU_ONLY)
    matte = plan["matte"]
    assert matte["backend"] == "cpu" and matte["engine"] == "matte/birefnet"
    assert any("matte" in w and "CPU" in w for w in matte["warnings"])


@pytest.fixture
def matte_port():
    from rushes.engines import PORTS, Port, builtin_ports  # noqa: PLC0415

    builtin_ports()  # the real matte port is registered first; this test port stands in for it, then it is restored
    real = PORTS.pop("matte", None)
    port = Port("matte", core=True)

    params = real.params_schema()["properties"] if real is not None else {}  # base.toml sets matte.params

    @port.engine("matte/birefnet", licence="MIT", backends=("cuda", "cpu"), params=params, mem_gb=6.0)
    def birefnet(req, ctx):
        return None

    yield port
    del PORTS["matte"]
    if real is not None:
        PORTS["matte"] = real


def test_plan_uses_the_registered_engine_and_manifest(matte_port):
    plan = hardware.stage_plan(load("talking-head"), CPU_ONLY)
    m = plan["matte"]
    assert (m["engine"], m["backend"]) == ("matte/birefnet", "cpu")  # caps have no CUDA provider: dropped
    assert any("matte/birefnet on CPU" in w for w in m["warnings"])
    assert m["workers"] == hardware.workers_for(6.0, hardware.max_memory_gb(0), 8)
    gpu = {**CPU_ONLY, "onnxruntime_providers": ["CUDAExecutionProvider", "CPUExecutionProvider"]}
    g = hardware.stage_plan(load("talking-head"), gpu)["matte"]
    assert g["backend"] == "cuda" and any("implemented, untested" in w for w in g["warnings"])


def test_plan_and_select_agree_on_engine_and_backends(matte_port, tmp_path):
    from rushes.engines import select  # noqa: PLC0415
    from rushes.engines.select import plan_family  # noqa: PLC0415
    from rushes.pipeline import Ctx  # noqa: PLC0415
    from rushes.profiles import Profile  # noqa: PLC0415

    for accel in ("auto", "cpu", "vaapi", "cuda"):
        prof = Profile(name="t", path=tmp_path / "t.toml", values={"hardware.accel": accel, "plugins.allow": []})
        ctx = Ctx(take=tmp_path, outdir=tmp_path / "o", profile=prof)
        bound = select("matte", ctx)
        eid, backends, man = plan_family(matte_port, prof)
        assert (eid, backends, man.mem_gb) == (bound.manifest.id, bound.backends, 6.0)
    # an encoder-only accel value does not restrict model backends
    assert plan_family(matte_port, prof)[1] == ("cuda", "cpu")
    cpu = Profile(name="t", path=tmp_path / "t.toml", values={"hardware.accel": "vaapi", "plugins.allow": []})
    assert plan_family(matte_port, cpu)[1] == ("cuda", "cpu")


def test_plan_reports_unresolvable_family_as_warning(matte_port):
    prof = load("talking-head")
    object.__setattr__(prof, "values", {**prof.values, "matte.engine": "nope"})
    m = hardware.stage_plan(prof, CPU_ONLY)["matte"]
    assert m["engine"] is None and any("not a known engine" in w for w in m["warnings"])


def test_plan_says_untested_for_unconfirmed_gpu_paths(matte_port):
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

        def get_providers(self):
            return seen["providers"]

    fake = types.SimpleNamespace(
        SessionOptions=Opts,
        InferenceSession=Sess,
        get_available_providers=lambda: ["CPUExecutionProvider", "CUDAExecutionProvider"],
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    hardware.ort_session(tmp_path / "m.onnx", ["cuda", "rocm"])
    assert seen["arena"] is False
    fake.GraphOptimizationLevel = types.SimpleNamespace(ORT_DISABLE_ALL="off")
    Sess.__init__ = lambda self, path, sess_options=None, providers=None: seen.update(opts=sess_options)  # noqa: ARG005
    hardware.ort_session(tmp_path / "m.onnx", ["cpu"], low_memory=True, threads=8)
    o = seen["opts"]
    assert (o.enable_mem_pattern, o.graph_optimization_level, o.inter_op_num_threads) == (False, "off", 1)
    assert o.intra_op_num_threads == 8 and o.enable_cpu_mem_arena is False
    assert seen["providers"] == ["CUDAExecutionProvider", "CPUExecutionProvider"]


def _fake_ort(monkeypatch, available: list[str], active: list[str] | None):
    """A fake onnxruntime whose sessions report ``active`` providers (None: whatever was requested)."""

    class Opts:
        enable_cpu_mem_arena = True

    class Sess:
        def __init__(self, path, sess_options=None, providers=None):
            self.providers = list(providers or [])

        def get_providers(self):
            return list(active) if active is not None else self.providers

    fake = types.SimpleNamespace(SessionOptions=Opts, InferenceSession=Sess, get_available_providers=lambda: available)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)


def test_ort_session_silent_cpu_fallback_is_unavailable(monkeypatch, tmp_path):
    # CUDA is listed but its libraries are missing: onnxruntime quietly builds a CPU session
    _fake_ort(monkeypatch, ["CUDAExecutionProvider", "CPUExecutionProvider"], ["CPUExecutionProvider"])
    with pytest.raises(EngineError) as e:
        hardware.ort_session(tmp_path / "m.onnx", ["cuda"])
    assert e.value.kind == "unavailable"
    assert "CUDAExecutionProvider" in str(e.value)


def test_ort_session_gpu_provider_missing_is_unavailable(monkeypatch, tmp_path):
    _fake_ort(monkeypatch, ["CPUExecutionProvider"], None)
    with pytest.raises(EngineError) as e:
        hardware.ort_session(tmp_path / "m.onnx", ["cuda"])
    assert e.value.kind == "unavailable"


def test_ort_session_accepts_requested_provider_and_cpu(monkeypatch, tmp_path):
    _fake_ort(monkeypatch, ["CUDAExecutionProvider", "CPUExecutionProvider"], None)
    assert hardware.ort_session(tmp_path / "m.onnx", ["cuda"]).get_providers()[0] == "CUDAExecutionProvider"
    assert hardware.ort_session(tmp_path / "m.onnx", ["cpu"]).get_providers() == ["CPUExecutionProvider"]
    # a later provider of the same backend (MIGraphX failed, ROCm ran) is still the GPU the caller asked for
    _fake_ort(
        monkeypatch,
        ["MIGraphXExecutionProvider", "ROCMExecutionProvider", "CPUExecutionProvider"],
        ["ROCMExecutionProvider", "CPUExecutionProvider"],
    )
    assert hardware.ort_session(tmp_path / "m.onnx", ["rocm"]).get_providers()[0] == "ROCMExecutionProvider"


@pytest.mark.skipif(importlib.util.find_spec("onnxruntime") is None, reason="needs the matte extra (onnxruntime)")
def test_doctor_json_carries_stage_plan(capsys, monkeypatch):
    monkeypatch.setattr(hardware, "detect", lambda probe_encoders=True: dict(CPU_ONLY, tools={"ffmpeg": "/x/ffmpeg"}, python={}))
    main(["doctor", "--json"])
    env = json.loads(capsys.readouterr().out)
    assert env["data"]["stage_plan"]["matte"]["backend"] == "cpu"
    assert env["data"]["max_memory_gb"] > 0
    assert any("matte/birefnet on CPU" in w for w in env["warnings"])


def test_doctor_bad_profile_is_a_warning_not_a_crash(capsys, monkeypatch):
    monkeypatch.setattr(hardware, "detect", lambda probe_encoders=True: dict(CPU_ONLY, tools={"ffmpeg": "/x/ffmpeg"}, python={}))
    main(["doctor", "--json", "--profile", "no-such-profile"])
    env = json.loads(capsys.readouterr().out)
    assert env["ok"] is True and env["data"]["caps"]["cpu_count"] == 8
    assert any("per-stage plan unavailable" in w for w in env["warnings"])


def test_memory_detection_respects_cgroup_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(hardware.platform, "system", lambda: "Linux")
    monkeypatch.setattr(hardware.os, "sysconf", lambda k: {"SC_PAGE_SIZE": 4096, "SC_PHYS_PAGES": 64 * 1024**3 // 4096}[k])
    assert hardware.total_ram_gb(str(tmp_path)) == pytest.approx(64.0)
    (tmp_path / "memory.max").write_text(str(4 * 1024**3))
    assert hardware.total_ram_gb(str(tmp_path)) == pytest.approx(4.0)
    (tmp_path / "memory.max").write_text("max")  # unlimited: host RAM
    assert hardware.total_ram_gb(str(tmp_path)) == pytest.approx(64.0)


def test_memory_detection_falls_back_and_logs(monkeypatch):
    logged = []
    monkeypatch.setattr(hardware, "log", logged.append)
    monkeypatch.setattr(hardware.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hardware, "_cmd", lambda *a, **k: "")
    assert hardware.total_ram_gb() == 8.0
    assert any("could not detect physical RAM" in m for m in logged)


def test_memory_detection_macos_sysctl(monkeypatch):
    monkeypatch.setattr(hardware.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hardware, "_cmd", lambda *a, **k: str(16 * 1024**3) + "\n")
    assert hardware.total_ram_gb() == pytest.approx(16.0)


def test_max_memory_key_in_schema():
    assert load("talking-head").get("hardware.max_memory_gb") == 0
