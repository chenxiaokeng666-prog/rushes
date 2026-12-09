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
    assert list(v.iter_errors({"fake": {"params": {"nonsense": 1}}}))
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
