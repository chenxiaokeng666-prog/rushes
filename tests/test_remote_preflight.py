"""Run-start planning for cold remote workers and registry-backed heavy models."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rushes.contract import RushesError
from rushes.engines import PORTS, builtin_ports
from rushes.engines import remote as rm
from rushes.pipeline import Stage, load_schedule, load_state, preflight_plan, run


def _matte_stage(fn=lambda ctx: None) -> Stage:  # noqa: B008
    return Stage("matte", fn, ["matte"], [], [], "", module="rushes.pipeline", engine="matte")


def _matte_ctx(ctx_factory, **values):  # noqa: ANN001
    return ctx_factory(
        **{
            "hardware.accel": "cpu",
            "hardware.remote": "auto",
            "hardware.remote_families": [],
            "hardware.remote_busy": "fallback",
            "hardware.remote_cold_start_s": 90,
            "matte.enabled": True,
            "matte.engine": "matte/birefnet",
            "matte.params.model": "auto",
            "models.auto_fetch_core": False,
            **values,
        }
    )


def _health(engine, *, models: list[str], memory: float = 8.0) -> dict:  # noqa: ANN001
    return {
        "rushes_worker": rm.PROTOCOL,
        "rushes_worker_minor": rm.PROTOCOL_MINOR,
        "version": "test",
        "busy": False,
        "machine": "Test GPU",
        "engines": {
            engine.manifest.id: {
                "version": engine.manifest.version,
                "backends": ["cuda"],
                "models": models,
            }
        },
        "device_memory_gb": {"cuda": memory},
    }


def _fake_client(monkeypatch, engine, answers, clock):  # noqa: ANN001
    client = rm.Client(
        rm.RemoteConfig("http://worker.invalid"),
        clock=lambda: clock[0],
        sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
    )
    queue = list(answers)

    def health(max_age=float("inf"), *, wait_s=0):  # noqa: ARG001
        answer = queue.pop(0) if queue else answers[-1]
        if isinstance(answer, BaseException):
            raise answer
        return answer

    monkeypatch.setattr(client, "health", health)
    monkeypatch.setattr(rm, "shared_client", lambda cfg: client)
    monkeypatch.setenv("RUSHES_REMOTE_URL", client.cfg.url)
    return client


def test_cold_worker_that_answers_inside_window_is_planned_without_fallback(ctx_factory, monkeypatch):
    builtin_ports()
    engine = PORTS["matte"].engines()["matte/birefnet"]
    monkeypatch.setattr(engine, "_probe", lambda backend: backend == "cpu")
    monkeypatch.setattr("rushes.models.model_path", lambda model: Path(f"/{model}"))
    down = rm.EngineError("unavailable", "worker is starting")
    clock = [0.0]
    client = _fake_client(
        monkeypatch,
        engine,
        [down, down, _health(engine, models=["birefnet-general-lite"])],
        clock,
    )
    ctx = _matte_ctx(ctx_factory, **{"hardware.accel": "auto", "hardware.remote_cold_start_s": 10})

    plan = preflight_plan(ctx, {"matte": _matte_stage()}, ["matte"])["matte"]

    assert plan["backend"] == "remote:cuda" and plan["model"] == "birefnet-general-lite"
    assert plan["decision"] == "remote" and plan["attempts"] == 3 and plan["waited_s"] == pytest.approx(3.0)
    assert client.blocked_engines == {}


def test_worker_missing_resolved_model_plans_local_and_doctor_explains_fix(ctx_factory, monkeypatch):
    from rushes import hardware
    from rushes.engines.remote import RemoteStatus

    from .test_hardware import CPU_ONLY

    builtin_ports()
    engine = PORTS["matte"].engines()["matte/birefnet"]
    monkeypatch.setattr(engine, "_probe", lambda backend: backend == "cpu")
    monkeypatch.setattr("rushes.models.model_path", lambda model: Path(f"/{model}"))
    answer = _health(engine, models=[])
    clock = [0.0]
    client = _fake_client(monkeypatch, engine, [answer], clock)
    ctx = _matte_ctx(ctx_factory, **{"hardware.accel": "auto"})

    planned = preflight_plan(ctx, {"matte": _matte_stage()}, ["matte"])["matte"]
    assert planned["backend"] == "cpu" and planned["decision"] == "local_remote_model_missing"
    rejected = planned["candidates"][0]
    assert rejected["model"] == "birefnet-general-lite" and "run on the worker" in rejected["fix"]
    assert "rushes models fetch birefnet-general-lite" in rejected["fix"]

    from rushes.profiles import load

    client.blocked_engines.clear()
    remote = RemoteStatus(
        "ok",
        worker="http://worker.invalid",
        machine="Test GPU",
        engines=answer["engines"],
        device_memory_gb=answer["device_memory_gb"],
        client=client,
    )
    doctor = hardware.stage_plan(load("talking-head"), CPU_ONLY, remote=remote)["matte"]
    assert doctor["backend"] == "cpu" and doctor["model"] == "birefnet-general-lite"
    assert any("run on the worker: rushes models fetch birefnet-general-lite" in warning for warning in doctor["warnings"])


def test_missing_auto_model_fails_in_preflight_with_exact_command(ctx_factory, monkeypatch):
    builtin_ports()
    engine = PORTS["matte"].engines()["matte/birefnet"]
    monkeypatch.setattr(engine, "_probe", lambda backend: backend == "cpu")

    def missing(model, **kwargs):  # noqa: ANN001,ARG001
        raise RushesError("missing_tool", f"model {model} is not downloaded", fix=f"rushes models fetch {model}")

    monkeypatch.setattr("rushes.models.model_path", missing)
    ran = []
    stages = {"matte": _matte_stage(lambda ctx: ran.append(True))}
    monkeypatch.setattr("rushes.pipeline.load_stages", lambda: stages)
    ctx = _matte_ctx(ctx_factory)

    assert run(ctx, only=["matte"]) is False and ran == []
    rec = load_state(ctx)["stages"]["matte"]
    assert rec["phase"] == "preflight" and rec["fix"] == "rushes models fetch birefnet-general-lite"
    assert "preflight" in rec["error"] and rec["secs"] == 0.0
    events = [json.loads(line) for line in ctx.w("events.ndjson").read_text().splitlines()]
    assert [event["type"] for event in events] == ["run_start", "run_end"]
    assert events[0]["stage_plan"]["matte"]["model"] == "birefnet-general-lite"
    scheduled = load_schedule(ctx.outdir)["stages"]["matte"]
    assert scheduled["state"] == "failed" and scheduled["model"] == "birefnet-general-lite"


def test_preflight_auto_fetches_allowed_registry_model(ctx_factory, monkeypatch):
    builtin_ports()
    engine = PORTS["matte"].engines()["matte/birefnet"]
    monkeypatch.setattr(engine, "_probe", lambda backend: backend == "cpu")
    monkeypatch.setattr(
        "rushes.models.model_path",
        lambda model: (_ for _ in ()).throw(RushesError("missing_tool", "missing")),
    )
    fetched = []
    monkeypatch.setattr("rushes.models.fetch", lambda model: fetched.append(model) or Path(f"/{model}"))
    ctx = _matte_ctx(ctx_factory, **{"models.auto_fetch_core": True})

    plan = preflight_plan(ctx, {"matte": _matte_stage()}, ["matte"])["matte"]
    assert plan["model"] == "birefnet-general-lite" and fetched == ["birefnet-general-lite"]
    assert plan["candidates"][0]["fetched"] is True


def test_preflight_reports_depth_and_asr_models(ctx_factory, monkeypatch):
    builtin_ports()
    depth = PORTS["depth"].engines()["depth/vda-small"]
    asr = PORTS["asr"].engines()["asr/faster-whisper"]
    monkeypatch.setattr(depth, "_probe", lambda backend: backend == "cpu")
    monkeypatch.setattr(asr, "_probe", lambda backend: backend == "cpu")
    monkeypatch.setattr("rushes.models.model_path", lambda model: Path(f"/{model}"))
    ctx = ctx_factory(
        **{
            "hardware.accel": "cpu",
            "plugins.allow": [],
            "bokeh.enabled": True,
            "depth.engine": "depth/vda-small",
            "transcribe.model": "large-v3-turbo",
            "models.auto_fetch_core": False,
        }
    )
    stages = {
        "bokeh": Stage("bokeh", lambda ctx: None, ["depth"], [], [], "", engine="depth"),
        "transcribe": Stage("transcribe", lambda ctx: None, ["asr"], [], [], "", engine="asr"),
    }

    plan = preflight_plan(ctx, stages, ["bokeh", "transcribe"])
    assert plan["bokeh"]["model"] == "video-depth-anything-small-onnx"
    assert plan["transcribe"]["model"] == "large-v3-turbo"


def test_worker_health_advertises_models_and_refreshes_after_fetch(tmp_path, monkeypatch):
    from rushes.worker import Worker

    builtin_ports()
    engine = PORTS["matte"].engines()["matte/birefnet"]
    monkeypatch.setattr(engine, "_probe", lambda backend: backend == "cuda")
    present = {"birefnet-general-lite"}

    def model_path(model):  # noqa: ANN001
        if model not in present:
            raise RushesError("missing_tool", "missing")
        return tmp_path / model

    monkeypatch.setattr("rushes.models.model_path", model_path)
    worker = Worker(
        token="test-token-0123456789",
        root=tmp_path / "worker",
        engines=[engine.manifest.id],
        device_memory=lambda backend: 8.0,
    )
    assert worker.health()["engines"][engine.manifest.id]["models"] == ["birefnet-general-lite"]
    present.add("birefnet-portrait")
    assert worker.health()["engines"][engine.manifest.id]["models"] == [
        "birefnet-portrait",
        "birefnet-general-lite",
    ]
