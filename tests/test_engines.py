"""Engine ports, manifests, the subprocess protocol, the licence gate and backend fallback (ADR 0003, 0004, 0011)."""

import json
import sys
from pathlib import Path

import jsonschema
import pytest

from rushes.contract import RushesError
from rushes.engines import PERMISSIVE, EngineError, Port, select
from rushes.engines.subprocess_adapter import SubprocessEngine
from rushes.engines.testing import FAKE_PORT, FakeReq, engine_contract
from rushes.pipeline import Ctx
from rushes.profiles import Profile
from rushes.schema import json_schema

PORT = FAKE_PORT
ECHO = Path(__file__).resolve().parent / "fixtures" / "rushes-engine-echo"


def echo_engine(*args: str) -> SubprocessEngine:
    return SubprocessEngine([sys.executable, str(ECHO), *args])


@pytest.fixture
def ctx_factory(tmp_path):
    def make(**values):
        prof = Profile(name="t", path=tmp_path / "t.toml", values={"hardware.accel": "auto", "plugins.allow": [], **values})
        take = tmp_path / "take"
        take.mkdir(exist_ok=True)
        return Ctx(take=take, outdir=take / "_rushes" / "t", profile=prof)

    return make


def test_permissive_ids():
    assert {"MIT", "Apache-2.0", "BSD-3-Clause", "CC0-1.0"} <= PERMISSIVE
    assert "CC-BY-NC-4.0" not in PERMISSIVE and "GPL-3.0-only" not in PERMISSIVE


def test_nonpermissive_inproc_engine_refused():
    with pytest.raises(EngineError) as e:
        PORT.engine("x/nc", licence="CC-BY-NC-4.0", backends=("cpu",), params={})(lambda r, c: r)
    assert e.value.kind == "failed" and "subprocess" in e.value.message
    assert "x/nc" not in PORT.engines()


def test_engine_error_maps_to_envelope_kind():
    assert EngineError("unavailable", "no cuda").as_dict()["kind"] == "engine_unavailable"
    assert EngineError("oom", "x").as_dict()["kind"] == "stage_failed"
    assert isinstance(EngineError("failed", "x"), RushesError)
    with pytest.raises(ValueError):
        EngineError("nonsense", "x")


def test_plugin_requires_allow(ctx_factory):
    port = Port("plugtest", core=False)
    port.register(echo_engine("--family", "plugtest"))
    with pytest.raises(RushesError) as e:
        select("plugtest", ctx_factory(**{"plugtest.engine": "plugtest/echo"}))
    assert e.value.kind == "licence_blocked" and "plugins.allow" in e.value.fix
    with pytest.raises(RushesError) as e:  # auto skips it too, and says why
        select("plugtest", ctx_factory(**{"plugtest.engine": "auto"}))
    assert e.value.kind == "licence_blocked"
    ctx = ctx_factory(**{"plugtest.engine": "auto", "plugins.allow": ["plugtest/echo"]})
    assert select("plugtest", ctx).manifest.id == "plugtest/echo"


def test_backend_failure_falls_back_to_cpu_and_records(ctx_factory):
    # fake engine raises EngineError("unavailable") on "cuda", succeeds on "cpu"
    ctx = ctx_factory(**{"fake.engine": "fake/flaky-gpu"})
    req = FakeReq(value=3)
    bound = select("fake", ctx)
    assert bound.backend == "cuda"
    res = bound.run(req, ctx)
    assert res.ok and res.backend == "cpu"
    assert ctx.state["stages"]["fake"]["fallbacks"] == [{"from": "cuda", "to": "cpu", "kind": "unavailable"}]


def test_bad_input_does_not_fall_back(ctx_factory):
    ctx = ctx_factory(**{"fake.engine": "fake/flaky-gpu"})
    with pytest.raises(EngineError) as e:
        select("fake", ctx).run(FakeReq(value=-1), ctx)
    assert e.value.kind == "bad_input" and e.value.as_dict()["kind"] == "stage_failed"
    assert ctx.state["stages"]["fake"]["fallbacks"] == []


def test_accel_cpu_restricts_backends(ctx_factory):
    ctx = ctx_factory(**{"fake.engine": "fake/flaky-gpu", "hardware.accel": "cpu"})
    assert select("fake", ctx).backend == "cpu"


def test_fingerprint_changes_with_backend_class_only(ctx_factory):
    a = select("fake", ctx_factory(**{"fake.engine": "fake/flaky-gpu"}))
    b = select("fake", ctx_factory(**{"fake.engine": "fake/flaky-gpu", "hardware.accel": "cpu"}))
    assert a.fingerprint() != b.fingerprint() and a.fingerprint() == a.fingerprint()


def test_ctx_engines_select(ctx_factory):
    ctx = ctx_factory(**{"fake.engine": "auto"})
    assert ctx.engines.select("fake").manifest.family == "fake"


def test_subprocess_engine_roundtrip(tmp_path):
    eng = echo_engine()
    m = eng.manifest
    assert (m.id, m.family, m.isolation, m.backends) == ("fake/echo", "fake", "subprocess", ("cuda", "cpu"))
    assert eng.probe("cpu") is True and eng.probe("cuda") is False and eng.probe("bogus") is False
    lines: list[str] = []
    from rushes.engines import EngineCtx

    ectx = EngineCtx(backend="cpu", scratch=tmp_path / "scratch", params={"gain": 2}, log=lines.append)
    res = eng.run({"value": 21}, ectx)
    assert res["value"] == 42 and res["backend"] == "cpu"
    assert Path(res["out"]).read_text() == "42" and Path(res["out"]).parent == tmp_path / "scratch"
    assert any("0.5" in ln for ln in lines)  # progress reached the log


def test_subprocess_error_kind_passed_through(tmp_path):
    from rushes.engines import EngineCtx

    ectx = EngineCtx(backend="cpu", scratch=tmp_path, params={}, log=lambda s: None)
    with pytest.raises(EngineError) as e:
        echo_engine().run({"value": 1, "fail": "oom"}, ectx)
    assert e.value.kind == "oom"


def test_subprocess_protocol_garbage_is_protocol_error(tmp_path):
    from rushes.engines import EngineCtx

    ectx = EngineCtx(backend="cpu", scratch=tmp_path, params={}, log=lambda s: None)
    with pytest.raises(EngineError) as e:
        echo_engine().run({"value": 1, "garbage": True}, ectx)
    assert e.value.kind == "protocol"
    with pytest.raises(EngineError) as e:
        echo_engine("--garbage-manifest").manifest  # noqa: B018
    assert e.value.kind == "protocol"


def test_subprocess_env_is_scrubbed(tmp_path, monkeypatch):
    from rushes.engines import EngineCtx

    monkeypatch.setenv("RUSHES_TEST_SECRET", "s3cret")
    ectx = EngineCtx(backend="cpu", scratch=tmp_path, params={}, log=lambda s: None)
    res = echo_engine().run({"value": 1, "env": True}, ectx)
    assert "RUSHES_TEST_SECRET" not in res["env"] and "PATH" in res["env"]


def test_engine_params_merged_into_profile_schema():
    sch = json_schema(ports=[PORT])
    params = sch["properties"]["fake"]["properties"]["params"]
    assert params["properties"]["gain"]["type"] == "integer"
    v = jsonschema.Draft202012Validator(sch)
    assert not list(v.iter_errors({"fake": {"engine": "fake/ok", "params": {"gain": 3}}}))
    assert list(v.iter_errors({"fake": {"params": {"gain": "loud"}}}))
    # unknown keys are left to the selected engine's own schema (plugins add params the core schema cannot know)
    assert not list(v.iter_errors({"fake": {"params": {"nonsense": 1}}}))
    # test-only ports never leak into the committed schema
    assert "fake" not in json_schema()["properties"]
    assert json_schema()["properties"]["plugins"]["properties"]["allow"]["type"] == "array"


def test_fake_engines_pass_contract():
    assert PORT.engines()
    for eng in PORT.engines().values():
        engine_contract(eng, FakeReq(value=2))
    engine_contract(echo_engine(), {"value": 2})


def test_contract_catches_a_bad_engine():
    class Bad:
        manifest = PORT.engines()["fake/ok"].manifest.__class__(
            id="fake/bad", family="fake", version="1", licence="MIT", isolation="inproc", backends=("cuda",), params_schema={}
        )

        def probe(self, backend):
            raise RuntimeError("probe must never raise")

        def run(self, req, ctx):
            return None

    with pytest.raises(AssertionError):
        engine_contract(Bad(), FakeReq(value=1))


def test_state_json_records_fallbacks(ctx_factory):
    from rushes import pipeline

    ctx = ctx_factory(**{"fake.engine": "fake/flaky-gpu", "stages.skip": []})

    def fn(c):
        c.engines.select("fake").run(FakeReq(value=1), c)

    st = pipeline.Stage("engtest", fn, reads=["fake"], inputs=[], outputs=[], summary="")
    assert pipeline.run_stage(ctx, st)
    saved = json.loads((ctx.outdir / "state.json").read_text())
    assert saved["stages"]["engtest"]["fallbacks"] == [{"from": "cuda", "to": "cpu", "kind": "unavailable"}]


def _ectx(tmp_path, log=None):
    from rushes.engines import EngineCtx

    return EngineCtx(backend="cpu", scratch=tmp_path / "scratch", params={}, log=log or (lambda s: None))


def test_subprocess_non_dict_error_is_protocol(tmp_path):
    with pytest.raises(EngineError) as e:
        echo_engine().run({"value": 1, "bad_error": True}, _ectx(tmp_path))
    assert e.value.kind == "protocol" and "boom" in e.value.message


def test_subprocess_error_carries_stderr_tail(tmp_path):
    with pytest.raises(EngineError) as e:
        echo_engine().run({"value": 1, "fail": "failed"}, _ectx(tmp_path))
    assert e.value.kind == "failed" and "detail from stderr" in e.value.message


def test_subprocess_stray_bytes_are_protocol_error(tmp_path):
    with pytest.raises(EngineError) as e:
        echo_engine().run({"value": 1, "bytes": True}, _ectx(tmp_path))
    assert e.value.kind == "protocol"


def test_subprocess_bad_manifest_is_protocol_error():
    with pytest.raises(EngineError) as e:
        echo_engine("--bad-backends").manifest  # noqa: B018
    assert e.value.kind == "protocol" and "backends" in e.value.message
    assert echo_engine("--bad-backends").probe("cpu") is False


def test_subprocess_run_inactivity_timeout_kills_group(tmp_path):
    import os
    import time

    eng = echo_engine("--idle", "1")
    t = time.monotonic()
    with pytest.raises(EngineError) as e:
        eng.run({"value": 1, "hang": True}, _ectx(tmp_path))
    assert e.value.kind == "failed" and "no output for 1 s" in e.value.message
    assert time.monotonic() - t < 15
    pid = int((tmp_path / "scratch" / "child.pid").read_text())
    for _ in range(50):  # the grandchild went with the process group
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("plugin's child process survived")


def test_encoder_only_accel_does_not_restrict_engines(ctx_factory):
    for accel in ("vaapi", "qsv", "vulkan", "videotoolbox"):
        ctx = ctx_factory(**{"fake.engine": "fake/flaky-gpu", "hardware.accel": accel})
        assert select("fake", ctx).backend == "cuda", accel


def test_inproc_gpu_exception_falls_back_to_cpu(ctx_factory):
    ctx = ctx_factory(**{"fake.engine": "fake/raises-on-gpu"})
    res = select("fake", ctx).run(FakeReq(value=2), ctx)
    assert res.ok and res.backend == "cpu"
    # the original exception type is kept in the fallback record (state.json, read by qa and review)
    assert ctx.state["stages"]["fake"]["fallbacks"] == [
        {"from": "cuda", "to": "cpu", "kind": "unavailable", "error": "RuntimeError"}
    ]


def test_inproc_exception_on_cpu_propagates_and_gpu_oom_maps(tmp_path):
    from rushes.engines import EngineCtx

    eng = PORT.engines()["fake/raises-on-gpu"]
    with pytest.raises(RuntimeError):
        eng.run(FakeReq(value=-5), EngineCtx("cpu", tmp_path, {}, lambda s: None))
    with pytest.raises(EngineError) as e:
        eng.run(FakeReq(value=1), EngineCtx("cuda", tmp_path, {"oom": True}, lambda s: None))
    assert e.value.kind == "oom"


def test_stage_records_every_engine_used(ctx_factory):
    ctx = ctx_factory(**{"fake.engine": "fake/flaky-gpu"})
    select("fake", ctx).run(FakeReq(value=1), ctx)
    select("fake", ctx).run(FakeReq(value=1), ctx)  # same engine again: one entry
    ctx.profile.values["fake.engine"] = "fake/ok"
    select("fake", ctx).run(FakeReq(value=1), ctx)
    rec = ctx.state["stages"]["fake"]
    assert [e["engine"] for e in rec["engines"]] == ["fake/flaky-gpu", "fake/ok"]
    from rushes.engines.testing import FAKE_PORT

    assert rec["engines"][0] == {
        "family": "fake",
        "engine": "fake/flaky-gpu",
        "version": FAKE_PORT.engines()["fake/flaky-gpu"].manifest.version,
        "licence": "Apache-2.0",
        "isolation": "inproc",
        "backend": "cpu",
    }


def test_select_validates_params_against_engine_schema(ctx_factory):
    with pytest.raises(RushesError) as e:
        select("fake", ctx_factory(**{"fake.engine": "fake/ok", "fake.params.gain": "loud"}))
    assert e.value.kind == "profile_invalid" and "gain" in e.value.message
    with pytest.raises(RushesError) as e:
        select("fake", ctx_factory(**{"fake.engine": "fake/ok", "fake.params.gian": 2}))
    assert e.value.kind == "profile_invalid" and "gain" in e.value.fix
    ctx = ctx_factory(**{"fake.engine": "fake/ok", "fake.params.gain": 3})
    assert select("fake", ctx).run(FakeReq(value=2), ctx).value == 6


def test_profile_allows_plugin_family_sections():
    from rushes import profiles as P

    prof = P.load("talking-head")
    prof.values.update({"myplug.engine": "myplug/x", "myplug.params.steps": 4})
    assert not P.validate(prof)
    prof.values["myplug.colour"] = "red"
    prof.values["captoins.burn"] = True
    errs = P.validate(prof)
    assert any(e.startswith("myplug: unknown section") for e in errs)
    assert any("captoins" in e and "did you mean 'captions'" in e for e in errs)


def test_engine_version_kwarg_and_duplicate_port():
    eng = PORT.engines()["fake/ok"]
    assert eng.manifest.version and len(eng.manifest.version) == 12
    p = Port("vertest", core=False)
    e2 = p.engine("vertest/a", licence="MIT", backends=("cpu",), params={}, version="2.1")(lambda r, c: r)
    assert e2.manifest.version == "2.1"
    with pytest.raises(ValueError):
        Port("vertest")


def test_scrubbed_env_keeps_windows_startup_variables(monkeypatch):
    """On Windows a plugin needs SYSTEMROOT, TEMP, USERNAME (PyTorch's import calls getpass.getuser()); secrets and
    other variables still stay out, and a plugin's own RUSHES_ENGINE_<NAME>_* settings pass."""
    from rushes.engines import subprocess_adapter as sa

    for k, v in {"SYSTEMROOT": "C:\\Windows", "USERNAME": "u", "TEMP": "C:\\t", "AWS_SECRET_ACCESS_KEY": "x",
                 "RUSHES_ENGINE_DEMO_HOME": "h", "RUSHES_ENGINE_OTHER_HOME": "o"}.items():  # fmt: skip
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(sa.os, "name", "nt")
    env = sa.scrubbed_env((), ("RUSHES_ENGINE_DEMO_",))
    assert {"SYSTEMROOT", "USERNAME", "TEMP", "RUSHES_ENGINE_DEMO_HOME"} <= set(env)
    assert "AWS_SECRET_ACCESS_KEY" not in env and "RUSHES_ENGINE_OTHER_HOME" not in env
    monkeypatch.setattr(sa.os, "name", "posix")
    assert "SYSTEMROOT" not in sa.scrubbed_env()


def test_plugins_start_without_a_preexec_fn(monkeypatch):
    """Review (ADR 0020): stages start plugins from worker threads; a preexec_fn runs Python between fork and exec,
    which can deadlock in a threaded process. The death signal is armed by an exec launcher instead."""
    import subprocess

    from rushes.engines import subprocess_adapter as sa

    seen = []
    real = subprocess.Popen

    def spy(*a, **k):
        seen.append(k.get("preexec_fn"))
        return real(*a, **k)

    monkeypatch.setattr(sa.subprocess, "Popen", spy)
    assert echo_engine().manifest.id
    assert seen and all(f is None for f in seen)


def test_a_missing_plugin_program_is_unavailable():
    from rushes.engines.ports import EngineError

    with pytest.raises(EngineError) as e:
        SubprocessEngine(["/nonexistent/rushes-engine-nope"]).manifest  # noqa: B018
    assert e.value.kind == "unavailable"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Job Objects")
def test_windows_plugin_grandchild_goes_with_the_plugin(tmp_path):
    """Re-review: on Windows a plugin runs in a kill-on-close Job Object, so killing it takes what it started too."""
    import os
    import time

    eng = echo_engine("--idle", "1")
    with pytest.raises(EngineError):
        eng.run({"value": 1, "hang": True}, _ectx(tmp_path))
    pid = int((tmp_path / "scratch" / "child.pid").read_text())
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    k32.OpenProcess.restype = wintypes.HANDLE  # never truncated to a C int
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    for _ in range(50):
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:  # gone (ERROR_INVALID_PARAMETER); any other failure is the test's, not a pass
            assert ctypes.get_last_error() == 87, f"OpenProcess failed: {ctypes.get_last_error()}"
            break
        code = wintypes.DWORD()
        assert k32.GetExitCodeProcess(wintypes.HANDLE(h), ctypes.byref(code))
        k32.CloseHandle(wintypes.HANDLE(h))
        alive = code.value == 259  # STILL_ACTIVE
        if not alive:
            break
        time.sleep(0.1)
    else:
        pytest.fail("plugin's child process survived")
    assert os.name == "nt"


class _FakeWin:
    """Stands in for the Windows calls rushes.procs makes (so the order and the failure paths run on any OS)."""

    def __init__(self, assign_ok=True):
        self.calls, self.assign_ok = [], assign_ok

    def create_job(self):
        self.calls.append("create")
        return 77

    def assign(self, job, handle):
        self.calls.append(("assign", job, handle))
        return self.assign_ok

    def resume(self, handle):
        self.calls.append(("resume", handle))
        return True

    def terminate(self, job):
        self.calls.append(("terminate", job))

    def close(self, job):
        self.calls.append(("close", job))


class _FakeProc:
    pid, _handle = 4242, 99

    def __init__(self):
        self.killed = False

    def poll(self):
        return None

    def kill(self):
        self.killed = True


def test_a_windows_plugin_starts_suspended_and_runs_only_once_in_its_job(monkeypatch):
    """Re-review: the plugin is created suspended, assigned to its kill-on-close job, and only then resumed, so nothing
    it starts can escape the job; if the assignment fails it never runs."""
    from rushes import procs

    win = _FakeWin()
    monkeypatch.setattr(procs, "WINDOWS", True)
    monkeypatch.setattr(procs, "_api", lambda: win)
    assert procs.start_flags() & 0x4  # CREATE_SUSPENDED
    p = _FakeProc()
    procs.put_in_job(p)
    assert win.calls == ["create", ("assign", 77, 99), ("resume", 99)] and p._rushes_job == 77
    procs.close_job(p)  # after the plugin was waited for: the handle is released (once)
    procs.close_job(p)
    assert win.calls[-1] == ("close", 77) and win.calls.count(("close", 77)) == 1

    bad = _FakeWin(assign_ok=False)
    monkeypatch.setattr(procs, "_api", lambda: bad)
    q = _FakeProc()
    with pytest.raises(OSError):
        procs.put_in_job(q)
    assert q.killed and ("resume", 99) not in bad.calls and ("close", 77) in bad.calls


def test_off_windows_plugins_start_normally():
    from rushes import procs

    assert procs.start_flags() == 0 or procs.WINDOWS


def test_a_plugin_in_a_job_is_killed_through_its_job(monkeypatch):
    """The kill path on Windows terminates the plugin's Job Object (grandchildren included), not just the process."""
    from rushes import procs
    from rushes.engines import subprocess_adapter as sa

    killed = []

    class P:
        pid = 4242
        _rushes_job = object()

        def poll(self):
            return None

        def kill(self):
            killed.append("process")

    monkeypatch.setattr(sa, "POSIX", False)
    monkeypatch.setattr(procs, "terminate_job", lambda job: killed.append(("job", job)))
    p = P()
    sa._kill(p)
    procs._kill(p)
    assert killed == [("job", p._rushes_job), ("job", p._rushes_job)]
