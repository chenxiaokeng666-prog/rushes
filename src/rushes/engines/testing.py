"""Fake engines and the engine contract every adapter and third-party engine must pass on CPU without weights."""

from __future__ import annotations

import dataclasses
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jsonschema

from .ports import EngineCtx, EngineError, Manifest, Port, is_permissive

FAKE_PORT: Port = Port("fake", core=False)

_GAIN = {"gain": {"type": "integer", "minimum": 1, "default": 1, "description": "Multiplier applied to the value."}}


@dataclass(frozen=True)
class FakeReq:
    value: int


@dataclass(frozen=True)
class FakeRes:
    ok: bool
    value: int
    backend: str


def _compute(req: FakeReq, ctx: EngineCtx) -> FakeRes:
    if req.value < 0:
        raise EngineError("bad_input", f"value must be >= 0, got {req.value}")
    return FakeRes(ok=True, value=req.value * int(ctx.params.get("gain", 1)), backend=ctx.backend)


@FAKE_PORT.engine("fake/ok", licence="MIT", backends=("cpu",), params=_GAIN)
def fake_ok(req: FakeReq, ctx: EngineCtx) -> FakeRes:
    return _compute(req, ctx)


@FAKE_PORT.engine("fake/flaky-gpu", licence="Apache-2.0", backends=("cuda", "cpu"), params=_GAIN)
def fake_flaky_gpu(req: FakeReq, ctx: EngineCtx) -> FakeRes:
    """Listed for CUDA, probes fine, then fails at run time on anything but CPU (a driver mismatch)."""
    if req.value >= 0 and ctx.backend != "cpu":
        raise EngineError("unavailable", f"fake driver mismatch on {ctx.backend}")
    return _compute(req, ctx)


@FAKE_PORT.engine("fake/raises-on-gpu", licence="MIT", backends=("cuda", "cpu"), params=_GAIN)
def fake_raises_on_gpu(req: FakeReq, ctx: EngineCtx) -> FakeRes:
    """Raises a plain runtime error on any GPU backend (an out-of-memory one when params.oom is set)."""
    if ctx.backend != "cpu":
        if ctx.params.get("oom"):
            raise type("OutOfMemoryError", (RuntimeError,), {})("fake GPU out of memory")
        raise RuntimeError(f"fake driver error on {ctx.backend}")
    if req.value < -1:
        raise RuntimeError("a bug on CPU stays a bug")
    return _compute(req, ctx)


def _normal(res: Any, scratch: Path) -> str:
    if dataclasses.is_dataclass(res) and not isinstance(res, type):
        res = dataclasses.asdict(res)
    return json.dumps(res, sort_keys=True, default=str).replace(str(scratch.resolve()), "<scratch>")


def engine_contract(engine: Any, sample_req: Any) -> None:
    """Assert the manifest is well formed, probes never raise, and a CPU run is deterministic. Raises AssertionError."""
    m = engine.manifest
    assert isinstance(m, Manifest), "manifest must be a rushes.engines.Manifest"
    assert m.family and m.id.startswith(m.family + "/"), f"id {m.id!r} must be <family>/<name>"
    assert m.version, "version must be set"
    assert m.isolation in ("inproc", "subprocess"), f"isolation {m.isolation!r}"
    assert m.isolation == "subprocess" or is_permissive(m.licence), f"{m.licence} engines must run as a subprocess"
    assert m.backends and m.backends[-1] == "cpu", "backends must end with cpu (the tested baseline)"
    assert m.unit in ("whole", "range"), f"unit {m.unit!r}"
    assert m.overlap_s >= 0 and (m.unit == "range" or m.overlap_s == 0), "overlap_s is for range engines only"
    assert m.mem_gb > 0, "mem_gb must be positive"
    jsonschema.Draft202012Validator.check_schema(m.params_schema)
    for b in (*m.backends, "no-such-backend"):
        try:
            r = engine.probe(b)
        except Exception as e:  # noqa: BLE001
            raise AssertionError(f"probe({b!r}) raised {e!r}; probes never raise") from e
        assert isinstance(r, bool), f"probe({b!r}) returned {r!r}, not a bool"
    assert engine.probe("no-such-backend") is False, "probe must refuse unknown backends"
    assert engine.probe("cpu") is True, "cpu must always be available"
    params = m.param_defaults()
    jsonschema.validate(params, m.params_schema)
    with tempfile.TemporaryDirectory() as d:
        outs = []
        for k in ("a", "b"):
            scratch = Path(d) / k
            scratch.mkdir()
            res = engine.run(sample_req, EngineCtx(backend="cpu", scratch=scratch, params=dict(params), log=lambda s: None))
            assert res is not None, "run returned nothing"
            outs.append(_normal(res, scratch))
        assert outs[0] == outs[1], "two CPU runs of the same request differ"
