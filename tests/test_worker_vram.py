"""A remote worker under GPU memory pressure: cancelled jobs give their sessions back, the matte batch is sized to the
free device memory at lease time, and a matte that slows to a crawl shrinks its batch (same alpha either way)."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest

from rushes import hardware
from rushes import worker as W
from rushes.engines import EngineCtx, EngineError
from rushes.engines import matte as mt
from rushes.engines import remote as rm
from rushes.engines.ports import PORTS
from rushes.engines.testing import FakeReq
from rushes.worker import Worker, make_server

TOKEN = "test-token-0123456789"


class _Control:
    def __init__(self, reason: str = "") -> None:
        self.event = threading.Event()
        self.reason = reason

    def check(self) -> None:
        if self.event.is_set():
            raise EngineError("failed", "remote job cancelled")


@pytest.fixture
def released(monkeypatch):
    calls: list[float] = []
    monkeypatch.setattr(W, "release_sessions", lambda: calls.append(time.monotonic()))
    monkeypatch.setattr(W, "_gpu_memory", lambda: "1234/16303 MiB")
    return calls


# ---------------------------------------------------------------------------------------------- 1. cancel releases
def test_a_cancelled_job_releases_the_sessions_and_a_finished_one_keeps_them(released, capsys):
    sessions = W.DeviceSessions()
    with sessions.hold(("matte", "cuda", "fp16"), _Control(), lambda s: None):
        pass
    assert released == [] and sessions.users == 0  # a normal finish keeps the session for the next piece
    with (
        pytest.raises(EngineError),
        sessions.hold(("matte", "cuda", "fp16"), _Control("client request"), lambda s: None),
    ):
        raise EngineError("failed", "remote job cancelled (client request)")
    assert len(released) == 1 and sessions.users == 0 and sessions.key is None
    assert "GPU 1234/16303 MiB" in capsys.readouterr().err
    with sessions.hold(("matte", "cuda", "fp16"), _Control(), lambda s: None):  # rebuilt fresh, no second release
        pass
    assert len(released) == 1


def test_a_failed_job_keeps_the_sessions_while_another_job_shares_them(released):
    sessions, key = W.DeviceSessions(), ("matte", "cuda", "fp16")
    inside, let_go = threading.Event(), threading.Event()

    def other() -> None:
        with sessions.hold(key, _Control(), lambda s: None):
            inside.set()
            let_go.wait(5)

    t = threading.Thread(target=other)
    t.start()
    inside.wait(5)
    with pytest.raises(EngineError), sessions.hold(key, _Control(), lambda s: None):
        raise EngineError("failed", "boom")
    assert released == [] and sessions.users == 1
    let_go.set()
    t.join(5)
    assert released == []  # the other job finished normally: its session stays cached


STARTED = threading.Event()
if "fake/vram-wait-cancel" not in PORTS["fake"].engines():

    @PORTS["fake"].engine("fake/vram-wait-cancel", licence="MIT", backends=("cuda",), params={}, version="1")
    def _wait_cancel(req: FakeReq, ctx: EngineCtx):  # noqa: ANN202
        STARTED.set()
        while not ctx.cancelled():
            time.sleep(0.01)
        raise EngineError("failed", "cancelled")


def _msg(jid: str, engine: str, backend: str, version: str) -> dict:
    return {
        "rushes_worker": rm.PROTOCOL,
        "rushes_worker_minor": rm.PROTOCOL_MINOR,
        "job": jid,
        "lease_s": 20.0,
        "engine": engine,
        "version": version,
        "backend": backend,
        "params": {} if engine != "fake/ok" else {"gain": 1},
        "req": rm.encode_value(FakeReq(1), {}),
    }


def test_worker_cancel_releases_sessions_and_a_normal_job_does_not(tmp_path, released):
    w = Worker(token=TOKEN, root=tmp_path / "worker", engines=["fake/vram-wait-cancel", "fake/ok"], type_prefixes=("rushes.",))
    STARTED.clear()
    errors: list[BaseException] = []

    def run() -> None:
        try:
            w.run(_msg("b" * 32, "fake/vram-wait-cancel", "cuda", "1"), lambda item: None)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    t = threading.Thread(target=run)
    t.start()
    assert STARTED.wait(2)
    assert w.cancel_job("b" * 32)
    t.join(2)
    assert errors and "worker ended the job" in str(errors[0]) and len(released) == 1 and w.sessions.users == 0
    ok = w.engines()["fake/ok"]
    for jid in ("c" * 32, "d" * 32):  # nothing resident after the release: no switch; a normal finish keeps it
        w.run(_msg(jid, "fake/ok", "cpu", ok.manifest.version), lambda item: None)
    assert len(released) == 1 and w.sessions.key is not None


# ---------------------------------------------------------------------------------------------- 2./3. matte batch
S = 48
FRAME_MIB = 1000
BATCHES: list[int] = []
REMOTES: list[rm.RemoteEngine] = []
SECONDS_PER_FRAME = [0.0]


class FakeClock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


CLOCK = FakeClock()


def _alpha(x: np.ndarray) -> np.ndarray:
    y = x.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32) / np.float32(255)
    return np.clip((y - 0.35) * 4.0, 0.0, 1.0)


def _vram_model() -> mt.Model:
    def run(x):  # noqa: ANN001, ANN202
        BATCHES.append(1)
        CLOCK.t += SECONDS_PER_FRAME[0]
        return _alpha(x)

    def batch(xs):  # noqa: ANN001, ANN202
        BATCHES.append(len(xs))
        CLOCK.t += SECONDS_PER_FRAME[0] * len(xs)
        return [_alpha(x) for x in xs]

    return mt.Model(
        run=run, pre=lambda x: np.ascontiguousarray(x), post=lambda y: y.astype(np.float32), batch=batch, frame_mib=FRAME_MIB
    )


def _vram_engine():  # noqa: ANN202
    if "matte/fakevram" in mt.MATTE.engines():
        return mt.MATTE.engines()["matte/fakevram"]

    @mt.MATTE.engine(
        "matte/fakevram", licence="MIT", backends=("cuda", "cpu"), params=dict(mt.TEMPORAL), unit="range", version="1"
    )
    def fakevram(req, ctx):  # noqa: ANN001, ANN202
        if isinstance(req, mt.MatteLowReq):
            return mt.run_matte_low(req, ctx, _vram_model(), in_size=(S, S))
        return mt.run_matte(req, ctx, _vram_model(), work_width=40, in_size=lambda w, h: (S, S))

    def split(req, ctx, send):  # noqa: ANN001, ANN202
        if not isinstance(req, mt.MatteReq):
            return send(req, None)
        return mt.run_matte_remote(req, ctx, send, work_width=40, in_size=lambda w, h: (S, S))

    fakevram.remote_split = split
    return fakevram


@pytest.fixture
def clip(tmp_path) -> Path:
    import subprocess

    p = tmp_path / "rush.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=30", "-t", "1", "-c:v",
         "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(p)],
        check=True,
    )  # fmt: skip
    return p


@pytest.fixture
def served(tmp_path, monkeypatch):
    monkeypatch.setenv("RUSHES_MATTE_BATCH", "4")
    monkeypatch.setattr(mt, "_clock", CLOCK)
    BATCHES.clear()
    SECONDS_PER_FRAME[0] = 0.0
    mt.release_models()  # no batch plan or slow cap left over from another test
    worker = Worker(token=TOKEN, root=tmp_path / "worker", engines=["matte/fakevram"], type_prefixes=("rushes.",))
    server = make_server(worker, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()
    mt.release_models()


def _remote_and_local(url: str, clip: Path, tmp_path: Path) -> tuple[list[str], list[str]]:
    eng = _vram_engine()
    warnings: list[str] = []
    remote = rm.RemoteEngine(eng, rm.Client(rm.RemoteConfig(url=url, token=TOKEN)), warn=warnings.append)
    REMOTES.append(remote)
    req = mt.MatteReq(rush=clip, f0=3, f1=21, fps=30.0)
    logs: list[str] = []
    rctx = EngineCtx("remote:cuda", tmp_path / "r", {"temporal": 0.6}, logs.append)
    rctx.scratch.mkdir()
    got = remote.run(req, rctx)
    seen = list(BATCHES)
    lctx = EngineCtx("cpu", tmp_path / "l", {"temporal": 0.6}, lambda s: None)
    lctx.scratch.mkdir()
    want = eng.run(req, lctx)
    assert got.frames == want.frames == 18
    for a, b in zip(mt.read_alpha(got.alpha, raw=True), mt.read_alpha(want.alpha, raw=True), strict=True):
        assert np.array_equal(a, b)
    BATCHES[:] = seen
    return warnings, logs


def test_plan_batch_fits_free_memory_minus_the_margin():
    margin = mt.VRAM_MARGIN_MIB
    assert mt.plan_batch(4, free_mib=10 * FRAME_MIB + margin, frame_mib=FRAME_MIB)[0] == 4  # capped by the request
    assert mt.plan_batch(4, free_mib=3 * FRAME_MIB + margin + 10, frame_mib=FRAME_MIB)[0] == 3
    assert mt.plan_batch(4, free_mib=FRAME_MIB // 2, frame_mib=FRAME_MIB)[0] == 1  # not even one frame: 1, and warned
    assert "less than one frame" in mt.plan_batch(4, free_mib=FRAME_MIB // 2, frame_mib=FRAME_MIB)[1]
    # memory this session already holds (its arena from an earlier batch) counts as available to it
    assert mt.plan_batch(4, free_mib=margin, frame_mib=FRAME_MIB, held_mib=2 * FRAME_MIB)[0] == 2


def test_batch_is_sized_to_free_vram_and_the_client_gets_a_warning(served, clip, tmp_path, monkeypatch):
    free = 2 * FRAME_MIB + mt.VRAM_MARGIN_MIB + 100
    monkeypatch.setattr(hardware, "gpu_memory_mib", lambda backend: (free, 16303))
    warnings, logs = _remote_and_local(served, clip, tmp_path)
    assert BATCHES and max(BATCHES) == 2 and BATCHES[0] == 2, BATCHES
    assert any(f"{free} MiB free" in w and "batch 4 -> 2" in w for w in warnings), warnings
    assert any("inference batch 2" in s and f"{free} MiB free" in s for s in logs), logs


def test_enough_free_vram_keeps_the_requested_batch_without_a_warning(served, clip, tmp_path, monkeypatch):
    monkeypatch.setattr(hardware, "gpu_memory_mib", lambda backend: (14000, 16303))
    warnings, logs = _remote_and_local(served, clip, tmp_path)
    assert BATCHES[0] == 4 and warnings == []
    assert any("inference batch 4" in s and "14000 MiB free" in s for s in logs), logs


def test_a_slow_matte_halves_its_batch_and_keeps_the_alpha(served, clip, tmp_path, monkeypatch):
    probes: list[int] = []

    def probe(backend: str) -> tuple[int, int]:  # room at lease time; desktop apps take the GPU memory mid-job
        probes.append(1)
        return (14000 if len(probes) == 1 else 900), 16303

    monkeypatch.setattr(hardware, "gpu_memory_mib", probe)
    monkeypatch.setenv("RUSHES_MATTE_SLOW_SUSTAIN_S", "20")
    # slower than the 5 s/frame floor: the first call at each width is warm-up, the next 24 s of 4 (or 2 x 12 s of 2)
    # pass the 20 s sustain
    SECONDS_PER_FRAME[0] = 6.0
    warnings, logs = _remote_and_local(served, clip, tmp_path)
    assert BATCHES == [4, 4, 2, 2, 2, 1, 1, 1, 1], BATCHES
    slow = [w for w in warnings if "slowed to" in w]
    assert REMOTES[-1].run_diagnostics() == {"worker_inference_batches": [4, 2, 1]}
    assert any("inference batches used: 4, 2, 1" in s for s in logs), logs
    assert len(slow) == 2 and "6.0 s/frame" in slow[0] and "900 MiB free" in slow[0] and "batch 4 -> 2" in slow[0]
    assert "batch 2 -> 1" in slow[1]


def test_the_throughput_floor_is_configurable(served, clip, tmp_path, monkeypatch):
    monkeypatch.setattr(hardware, "gpu_memory_mib", lambda backend: None)  # unknown free memory: no plan
    monkeypatch.setenv("RUSHES_MATTE_SLOW_S_PER_FRAME", "10")
    SECONDS_PER_FRAME[0] = 6.0
    warnings, _ = _remote_and_local(served, clip, tmp_path)
    assert set(BATCHES[:4]) == {4} and not [w for w in warnings if "slowed to" in w]


def test_a_relayed_worker_warning_becomes_a_warning_event_of_its_stage(tmp_path):
    """`select` hands the remote wrapper ``ctx.events.notice("warning", s, stage=ctx.stage)``: the client thread that
    reads the worker's stream did not start the stage, so in a dag run it names it."""
    import io
    import json

    from rushes.events import Events, check_sequence

    sink = io.StringIO()
    ev = Events(sinks=[sink])
    ev.start_run(tmp_path / "run", ["matte", "skin"], take="take", profile="p", mode="dag", deps={})
    ev.stage_start("matte", "picture")
    ev.stage_start("skin", "picture")
    msg = "matte on the remote GPU slowed to 26.0 s/frame (likely VRAM pressure: 450 MiB free); batch 4 -> 2"
    t = threading.Thread(target=lambda: (ev.notice("warning", "dropped"), ev.notice("warning", msg, stage="matte")))
    t.start()
    t.join(5)
    ev.done("miss", stage="matte")
    ev.done("miss", stage="skin")
    ev.end_run(True, None)
    evs = [json.loads(x) for x in sink.getvalue().splitlines()]
    notices = [e for e in evs if e["type"] == "notice"]
    assert [(n["stage"], n["kind"], n["message"]) for n in notices] == [("matte", "warning", msg)]
    assert check_sequence(evs) == []
