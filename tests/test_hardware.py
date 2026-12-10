"""Memory-aware workers, ONNX session helper and the per-stage plan (DESIGN 8.7, 13)."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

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

        def add_session_config_entry(self, k, v):
            pass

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


def _fake_ort(monkeypatch, available: list[str], active: list[str] | None, raises: str = ""):
    """A fake onnxruntime whose sessions report ``active`` providers (None: whatever was requested); ``raises``: the
    error session creation fails with when CPU fallback is disabled. Returns the options of the last session."""
    last = {}

    class Opts:
        enable_cpu_mem_arena = True

        def __init__(self):
            self.config = {}
            last["opts"] = self

        def add_session_config_entry(self, k, v):
            self.config[k] = v

    class Sess:
        def __init__(self, path, sess_options=None, providers=None):
            if raises and sess_options.config.get("session.disable_cpu_ep_fallback") == "1":
                raise RuntimeError(raises)
            self.providers = list(providers or [])
            self.opts = sess_options
            self.runs = 0
            last["sess"] = self

        def run(self, outputs, feeds):
            self.runs += 1
            return ["out"]

        def end_profiling(self):
            """The profile of the runs so far: ``last["profile"](runs)`` gives each run's node events."""
            events, ts = [], 0
            for _ in range(self.runs):
                nodes, dur = last["profile"]()
                events.append({"cat": "Session", "name": "model_run", "ts": ts, "dur": dur})
                for name, provider, d in nodes:
                    events.append({"cat": "Node", "name": f"{name}_kernel_time", "ts": ts + 1, "dur": d,
                                   "args": {"op_name": name.split("_")[0], "provider": provider}})  # fmt: skip
                ts += dur + 10
            path = Path(last["dir"]) / f"profile-{id(self)}.json"
            path.write_text(json.dumps(events))
            last["profiled"] = True
            return str(path)

        def get_providers(self):
            return list(active) if active is not None else self.providers

    fake = types.SimpleNamespace(SessionOptions=Opts, InferenceSession=Sess, get_available_providers=lambda: available)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    return last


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


def _cgroup_tree(tmp_path, levels: dict[str, dict[str, str]], path: str = "/a/b/c"):
    """A fake cgroup v2 mount under tmp_path/cg with ``levels`` {relpath: {file: text}} and a /proc/self/cgroup."""
    root = tmp_path / "cg"
    (root / path.strip("/")).mkdir(parents=True, exist_ok=True)
    for rel, files in levels.items():
        d = root / rel.strip("/") if rel.strip("/") else root
        d.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            (d / name).write_text(text + "\n")
    proc = tmp_path / "proc-self-cgroup"
    proc.write_text(f"0::{path}\n")
    return str(proc), str(root)


GB = 1024**3


def test_cgroup_limit_walks_up_and_takes_the_lowest_of_max_and_high(tmp_path):
    proc, root = _cgroup_tree(
        tmp_path,
        {
            "": {"memory.max": "max"},  # the root has no limit files on a real host; "max" means none either
            "a": {"memory.max": str(26 * GB), "memory.high": str(22 * GB)},
            "a/b": {"memory.max": "max", "memory.high": "max"},
            "a/b/c": {"memory.max": str(30 * GB)},
        },
    )
    gb, where = hardware.cgroup_limit_gb(proc, root)
    assert gb == pytest.approx(22.0) and where.endswith("/a/memory.high")


def test_cgroup_limit_none_when_unlimited_or_absent(tmp_path):
    proc, root = _cgroup_tree(tmp_path, {"a/b/c": {"memory.max": "max", "memory.high": "max"}})
    assert hardware.cgroup_limit_gb(proc, root) is None
    assert hardware.cgroup_limit_gb(str(tmp_path / "no-such-proc"), str(tmp_path / "no-such-root")) is None


def test_cgroup_limit_ignores_v1_lines_and_reads_the_v2_one(tmp_path):
    proc, root = _cgroup_tree(tmp_path, {"x/y": {"memory.high": str(3 * GB)}}, path="/x/y")
    Path(proc).write_text("12:memory:/legacy\n0::/x/y\n")
    assert hardware.cgroup_limit_gb(proc, root)[0] == pytest.approx(3.0)


def test_budget_inside_a_cgroup_is_sixty_percent_of_the_cgroup_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(hardware.platform, "system", lambda: "Linux")
    monkeypatch.setattr(hardware.os, "sysconf", lambda k: {"SC_PAGE_SIZE": 4096, "SC_PHYS_PAGES": 64 * GB // 4096}[k])
    proc, root = _cgroup_tree(tmp_path, {"a": {"memory.high": str(10 * GB)}})
    monkeypatch.setattr(hardware, "PROC_CGROUP", proc)
    monkeypatch.setattr(hardware, "CGROUP_ROOT", root)
    assert hardware.total_ram_gb() == pytest.approx(10.0)
    assert hardware.max_memory_gb(0) == pytest.approx(6.0)
    assert hardware.memory_source()[1].endswith("/a/memory.high")
    big = _cgroup_tree(tmp_path / "big", {"a": {"memory.max": str(128 * GB)}})  # a limit above the host: the host wins
    monkeypatch.setattr(hardware, "PROC_CGROUP", big[0])
    monkeypatch.setattr(hardware, "CGROUP_ROOT", big[1])
    assert hardware.total_ram_gb() == pytest.approx(64.0)
    assert hardware.memory_source()[1] == "host RAM"


def test_doctor_names_the_cgroup_behind_the_budget(capsys, monkeypatch):
    monkeypatch.setattr(hardware, "detect", lambda probe_encoders=True: dict(CPU_ONLY, tools={"ffmpeg": "/x/ffmpeg"}, python={}))
    monkeypatch.setattr(hardware, "memory_source", lambda *a: (10.0, "cgroup /sys/fs/cgroup/a/memory.high"))
    main(["doctor", "--json"])
    env = json.loads(capsys.readouterr().out)
    assert env["data"]["max_memory_gb"] == pytest.approx(6.0)
    assert env["data"]["memory_limit"] == {"gb": 10.0, "source": "cgroup /sys/fs/cgroup/a/memory.high"}
    monkeypatch.setattr(
        hardware, "detect", lambda probe_encoders=True: dict(CPU_ONLY, ffmpeg={"present": False}, tools={}, python={}, node="")
    )
    main(["doctor"])
    out = capsys.readouterr().out
    assert "memory budget per stage: 6.0 GB" in out and "cgroup /sys/fs/cgroup/a/memory.high" in out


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


# ------------------------------------------------------------------------------------------------ encoder probe cache
@pytest.fixture
def probe_env(tmp_path, monkeypatch):
    """Fake GPU device nodes, group ids and ffmpeg: counts the test encodes the probe runs."""
    dev = tmp_path / "dev"
    (dev / "dri").mkdir(parents=True)
    node = dev / "dri" / "renderD128"
    node.write_text("")
    state = {"access": {str(node): False}, "groups": [100], "probes": 0}
    monkeypatch.setattr(hardware, "GPU_DEVICE_GLOBS", (str(dev / "dri" / "renderD*"), str(dev / "nvidia*")))
    monkeypatch.setattr(hardware, "_dev_access", lambda p: state["access"].get(str(p), False))
    monkeypatch.setattr(hardware, "_group_ids", lambda: sorted(state["groups"]))
    monkeypatch.setattr(hardware, "_is_char_device", lambda p: not Path(p).is_dir())  # fake nodes are plain files
    monkeypatch.setattr(hardware, "render_node", lambda: str(node))
    monkeypatch.setattr(hardware, "_cmd", lambda args, timeout=10: "ffmpeg version 7.1-test\n")

    def fake_run(cmd, **k):
        state["probes"] += 1
        ok = state["access"][str(node)]
        return types.SimpleNamespace(returncode=0 if ok else 1)

    monkeypatch.setattr(hardware.subprocess, "run", fake_run)
    state["node"] = node
    state["dev"] = dev
    return state


def test_encoder_probe_is_cached(probe_env):
    assert hardware.working_encoders(["h264_vaapi"]) == {"h264_vaapi": False}
    assert hardware.working_encoders(["h264_vaapi"]) == {"h264_vaapi": False}
    assert probe_env["probes"] == 1


def test_encoder_probe_reruns_when_device_access_changes(probe_env):
    assert hardware.working_encoders(["h264_vaapi"]) == {"h264_vaapi": False}
    probe_env["access"][str(probe_env["node"])] = True  # the user was added to the render group and logged in again
    assert hardware.working_encoders(["h264_vaapi"]) == {"h264_vaapi": True}
    assert probe_env["probes"] == 2


def test_encoder_probe_reruns_when_groups_change(probe_env):
    hardware.working_encoders(["h264_vaapi"])
    probe_env["groups"].append(105)
    hardware.working_encoders(["h264_vaapi"])
    assert probe_env["probes"] == 2


def test_encoder_probe_reruns_when_a_device_appears(probe_env):
    hardware.working_encoders(["h264_vaapi"])
    (probe_env["dev"] / "nvidia0").write_text("")
    hardware.working_encoders(["h264_vaapi"])
    assert probe_env["probes"] == 2


def test_encoder_probe_expires_after_seven_days(probe_env, monkeypatch):
    now = [1_000_000.0]
    monkeypatch.setattr(hardware, "_wall", lambda: now[0])
    hardware.working_encoders(["h264_vaapi"])
    now[0] += 6 * 86400
    hardware.working_encoders(["h264_vaapi"])
    assert probe_env["probes"] == 1
    now[0] += 2 * 86400
    hardware.working_encoders(["h264_vaapi"])
    assert probe_env["probes"] == 2


def test_an_old_cache_without_the_new_key_is_reprobed(probe_env):
    hardware.encoder_probe_file().parent.mkdir(parents=True, exist_ok=True)
    hardware.encoder_probe_file().write_text(json.dumps({"key": "old", "result": {"h264_vaapi": False}}))
    hardware.working_encoders(["h264_vaapi"])
    assert probe_env["probes"] == 1


def test_device_hint_names_the_devices_group(probe_env, monkeypatch):
    node = probe_env["node"]
    monkeypatch.setattr(hardware, "_dev_group", lambda p: ("render", 992))
    devs = hardware.gpu_devices()
    assert devs == [{"path": str(node), "access": False, "group": "render", "gid": 992, "in_group": False}]
    hints = hardware.device_hints(devs)
    assert len(hints) == 1
    h = hints[0]
    assert "VAAPI" in h and str(node) in h and "not in group render" in h and "sudo usermod -aG render $USER" in h
    probe_env["access"][str(node)] = True
    assert hardware.device_hints(hardware.gpu_devices()) == []


def test_nvidia_hint_and_a_group_member_without_access(probe_env, monkeypatch):
    nv = probe_env["dev"] / "nvidia0"
    nv.write_text("")
    monkeypatch.setattr(hardware, "_dev_group", lambda p: ("video", 44))
    probe_env["groups"].append(44)
    hints = hardware.device_hints(hardware.gpu_devices())
    assert any("NVENC" in h and str(nv) in h for h in hints)
    assert all("usermod" not in h for h in hints)  # already in the group: the permissions are the problem


def test_doctor_prints_the_device_hint(capsys, monkeypatch):
    hint = "VAAPI unavailable: /dev/dri/renderD128 is not accessible (not in group render): sudo usermod -aG render $USER"
    caps = dict(CPU_ONLY, tools={"ffmpeg": "/x/ffmpeg"}, python={}, gpu_devices=[], device_hints=[hint])
    monkeypatch.setattr(hardware, "detect", lambda probe_encoders=True: caps)
    main(["doctor", "--json"])
    env = json.loads(capsys.readouterr().out)
    assert hint in env["warnings"]
    monkeypatch.setattr(hardware, "detect", lambda probe_encoders=True: dict(caps, ffmpeg={"present": False}, tools={}, node=""))
    main(["doctor"])
    assert hint in capsys.readouterr().out


def test_nvidia_caps_directory_is_not_a_device(probe_env, monkeypatch):
    """Review round 1: /dev/nvidia* also matches the /dev/nvidia-caps directory (root:root): not a device node."""
    (probe_env["dev"] / "nvidia-caps").mkdir()
    monkeypatch.setattr(hardware, "_dev_group", lambda p: ("root", 0))
    assert [d["path"] for d in hardware.gpu_devices()] == [str(probe_env["node"])]


def test_char_device_check_uses_the_file_mode(tmp_path):
    f = tmp_path / "plain"
    f.write_text("")
    assert hardware._is_char_device(str(f)) is False and hardware._is_char_device(str(tmp_path)) is False
    import os

    if os.path.exists("/dev/null"):
        assert hardware._is_char_device("/dev/null") is True


def test_never_suggests_joining_the_root_group(probe_env, monkeypatch):
    monkeypatch.setattr(hardware, "_dev_group", lambda p: ("root", 0))
    (h,) = hardware.device_hints(hardware.gpu_devices())
    assert "usermod" not in h and "check its permissions" in h


def test_cgroup_v1_reads_the_process_memory_path(tmp_path):
    root = tmp_path / "cg"
    d = root / "memory" / "user" / "job"
    d.mkdir(parents=True)
    (d / "memory.limit_in_bytes").write_text(str(5 * GB))
    proc = tmp_path / "proc-cgroup"
    proc.write_text("7:memory:/user/job\n3:cpu:/user/job\n")
    gb, where = hardware.cgroup_limit_gb(str(proc), str(root))
    assert gb == pytest.approx(5.0) and where.endswith("memory/user/job/memory.limit_in_bytes")


def _profiled(monkeypatch, tmp_path, nodes, dur=1000):
    """A CUDA session whose runs place ``nodes`` [(name, provider, us)] and take ``dur`` us each; returns (sess, logs)."""
    last = _fake_ort(monkeypatch, ["CUDAExecutionProvider", "CPUExecutionProvider"], None)
    last.update(dir=tmp_path, profile=lambda: (nodes, dur))
    logs: list[str] = []
    monkeypatch.setattr(hardware, "log", logs.append)
    return hardware.ort_session(tmp_path / "m.onnx", ["cuda"]), logs, last


G, C = "CUDAExecutionProvider", "CPUExecutionProvider"


def test_ort_gpu_session_allows_a_few_cpu_nodes_and_names_them(monkeypatch, tmp_path):
    """CUDA listed first can still put nodes on the CPU. A small share of the run time is allowed but logged with the
    node names; the profile is read once (the second run, past warm-up) and profiling then stops."""
    for k in ("RUSHES_ORT_CPU_NODES", "RUSHES_ORT_MAX_CPU_SHARE"):
        monkeypatch.delenv(k, raising=False)
    sess, logs, last = _profiled(monkeypatch, tmp_path, [("Conv_1", G, 700), ("Shape_2", C, 20), ("Gather_3", C, 10)])
    assert last["opts"].enable_profiling is True
    for _ in range(4):
        assert sess.run(None, {}) == ["out"]
    assert last.get("profiled") and not list(tmp_path.glob("profile-*.json"))  # read, then removed
    assert any("Shape_2" in s and "Gather_3" in s and "3.0 %" in s for s in logs), logs
    sess, logs, _ = _profiled(monkeypatch, tmp_path, [("Conv_1", G, 700)])
    for _ in range(3):
        sess.run(None, {})
    assert not any("CPU" in s for s in logs), logs


def test_ort_gpu_session_with_too_much_cpu_time_is_unavailable(monkeypatch, tmp_path):
    """Above ``RUSHES_ORT_MAX_CPU_SHARE`` (default 5 % of the run time) the GPU session fails as ``unavailable``;
    the share is configurable, and ``RUSHES_ORT_CPU_NODES=1`` lifts the limit."""
    for k in ("RUSHES_ORT_CPU_NODES", "RUSHES_ORT_MAX_CPU_SHARE"):
        monkeypatch.delenv(k, raising=False)
    nodes = [("Conv_1", G, 500), ("GridSample_2", C, 200)]
    sess, _, _ = _profiled(monkeypatch, tmp_path, nodes)
    sess.run(None, {})
    with pytest.raises(EngineError) as e:
        sess.run(None, {})
    assert e.value.kind == "unavailable" and "GridSample_2" in str(e.value) and "20" in str(e.value)
    assert "RUSHES_ORT_MAX_CPU_SHARE" in (e.value.fix or "")
    monkeypatch.setenv("RUSHES_ORT_MAX_CPU_SHARE", "0.25")
    sess, _, _ = _profiled(monkeypatch, tmp_path, nodes)
    for _ in range(3):
        sess.run(None, {})
    monkeypatch.delenv("RUSHES_ORT_MAX_CPU_SHARE")
    monkeypatch.setenv("RUSHES_ORT_CPU_NODES", "1")
    sess, logs, _ = _profiled(monkeypatch, tmp_path, nodes)
    for _ in range(3):
        sess.run(None, {})
    assert any("GridSample_2" in s for s in logs)


def test_ort_gpu_session_with_every_node_on_the_cpu_always_fails(monkeypatch, tmp_path):
    """A whole-graph CPU fallback is never a GPU run, whatever the override says."""
    monkeypatch.setenv("RUSHES_ORT_CPU_NODES", "1")
    sess, _, _ = _profiled(monkeypatch, tmp_path, [("Conv_1", C, 600), ("Relu_2", C, 100)])
    sess.run(None, {})
    with pytest.raises(EngineError) as e:
        sess.run(None, {})
    assert e.value.kind == "unavailable" and "every node" in str(e.value)


def test_ort_gpu_session_run_once_leaves_no_profile(monkeypatch, tmp_path):
    import gc

    sess, _, last = _profiled(monkeypatch, tmp_path, [("Conv_1", G, 700)])
    sess.run(None, {})
    del sess
    gc.collect()
    assert last.get("profiled") and not list(tmp_path.glob("profile-*.json"))


def test_ort_cpu_session_is_not_profiled(monkeypatch, tmp_path):
    last = _fake_ort(monkeypatch, ["CUDAExecutionProvider", "CPUExecutionProvider"], None)
    sess = hardware.ort_session(tmp_path / "m.onnx", ["cpu"])
    assert not getattr(last["opts"], "enable_profiling", False)
    assert sess is last["sess"]
