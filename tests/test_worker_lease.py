"""Remote job leases: an expired lease while both sides are alive is re-leased instead of failing the stage, a
cancel this Rushes made is not, and every error says which side ended the job and why."""

from __future__ import annotations

import dataclasses
import threading
import time
from pathlib import Path

import pytest

from rushes.engines import EngineCtx, EngineError
from rushes.engines import remote as rm
from rushes.engines.ports import PORTS
from rushes.engines.testing import FakeReq, FakeRes
from rushes.worker import Worker, make_server

TOKEN = "test-token-0123456789"
RUNS: list[str] = []
RUN_FOR_S = [1.0]
STARTED = threading.Event()

if "fake/lease-slow" not in PORTS["fake"].engines():

    @PORTS["fake"].engine("fake/lease-slow", licence="MIT", backends=("cuda",), params={}, version="1")
    def _slow(req: FakeReq, ctx: EngineCtx) -> FakeRes:
        RUNS.append(ctx.backend)
        STARTED.set()
        end = time.monotonic() + RUN_FOR_S[0]
        while time.monotonic() < end:
            if ctx.cancelled():
                raise EngineError("failed", "remote matte job was cancelled or its lease expired")
            time.sleep(0.02)
        return FakeRes(True, req.value, ctx.backend)


@pytest.fixture
def served(tmp_path):
    RUNS.clear()
    STARTED.clear()
    RUN_FOR_S[0] = 1.0
    worker = Worker(token=TOKEN, root=tmp_path / "worker", engines=["fake/lease-slow"], type_prefixes=("rushes.",))
    server = make_server(worker, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield worker, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _remote(url: str, warnings: list[str], **cfg) -> rm.RemoteEngine:
    eng = PORTS["fake"].engines()["fake/lease-slow"]
    client = rm.Client(rm.RemoteConfig(url=url, token=TOKEN, **cfg))
    return rm.RemoteEngine(eng, client, warn=warnings.append)


def _ctx(tmp_path, logs: list[str]) -> EngineCtx:
    d = tmp_path / f"scratch-{time.monotonic_ns()}"
    d.mkdir()
    return EngineCtx("remote:cuda", d, {}, logs.append)


def test_default_lease_tolerates_a_stalled_client():
    assert rm.LEASE_S >= 60 and rm.HEARTBEAT_S == 5.0


def test_an_expired_lease_is_released_and_retried_with_a_warning(served, tmp_path, monkeypatch):
    _, url = served
    warnings: list[str] = []
    logs: list[str] = []
    remote = _remote(url, warnings, lease_s=2.0, heartbeat_s=0.2)
    real = rm.Client.heartbeat_job
    stalled = {"first": None}

    def heartbeat(self, job):  # noqa: ANN001, ANN202 - the first job's heartbeats never arrive (a stalled client)
        if stalled["first"] in (None, job):
            stalled["first"] = job
            raise EngineError("unavailable", "timed out")
        return real(self, job)

    monkeypatch.setattr(rm.Client, "heartbeat_job", heartbeat)
    logged: list[str] = []
    monkeypatch.setattr(rm, "log", lambda *a: logged.append(" ".join(map(str, a))))
    RUN_FOR_S[0] = 3.0  # longer than the 2 s lease
    res = remote.run(FakeReq(7), _ctx(tmp_path, logs))
    assert res.ok and res.value == 7 and len(RUNS) == 2
    assert any("lease expired" in w and "retry 1 of 2" in w for w in warnings), warnings
    assert any("lease expired: no heartbeat for" in w for w in warnings), warnings
    assert any("WARNING" in line and "no heartbeat accepted" in line for line in logged), logged


def test_a_lease_that_keeps_expiring_fails_after_two_retries(served, tmp_path, monkeypatch):
    _, url = served
    warnings: list[str] = []
    remote = _remote(url, warnings, lease_s=2.0, heartbeat_s=0.2)
    monkeypatch.setattr(
        rm.Client, "heartbeat_job", lambda self, job: (_ for _ in ()).throw(EngineError("unavailable", "timed out"))
    )
    RUN_FOR_S[0] = 3.0
    with pytest.raises(EngineError) as e:
        remote.run(FakeReq(1), _ctx(tmp_path, []))
    assert len(RUNS) == 3 and e.value.kind == "failed"
    assert "worker ended the job: lease expired: no heartbeat for" in e.value.message, e.value.message


def test_a_cancel_by_this_rushes_is_not_retried_and_says_so(served, tmp_path):
    _, url = served
    warnings: list[str] = []
    remote = _remote(url, warnings)
    RUN_FOR_S[0] = 5.0
    errors: list[BaseException] = []

    def run() -> None:
        try:
            remote.run(FakeReq(1), _ctx(tmp_path, []))
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    t = threading.Thread(target=run)
    t.start()
    assert STARTED.wait(3)
    remote.cancel_all("a peer piece failed")
    t.join(5)
    assert len(RUNS) == 1 and errors and isinstance(errors[0], EngineError)
    assert "cancelled by this Rushes (a peer piece failed)" in errors[0].message, errors[0].message
    assert not [w for w in warnings if "retry" in w]


def test_the_worker_names_its_side_and_reason(served):
    worker, _ = served
    RUN_FOR_S[0] = 5.0
    errors: list[BaseException] = []
    msg = {
        "rushes_worker": rm.PROTOCOL,
        "rushes_worker_minor": rm.PROTOCOL_MINOR,
        "job": "e" * 32,
        "lease_s": 20.0,
        "engine": "fake/lease-slow",
        "version": "1",
        "backend": "cuda",
        "params": {},
        "req": rm.encode_value(FakeReq(1), {}),
    }

    def run() -> None:
        try:
            worker.run(msg, lambda item: None)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    t = threading.Thread(target=run)
    t.start()
    assert STARTED.wait(3)
    worker.cancel_job("e" * 32, "client disconnected")
    t.join(5)
    assert errors and errors[0].message == "worker ended the job: client disconnected"


@dataclasses.dataclass(frozen=True)
class FileReq:
    src: Path


EVICT: list[Worker] = []
if "fake/lease-file" not in PORTS["fake"].engines():

    @PORTS["fake"].engine("fake/lease-file", licence="MIT", backends=("cuda",), params={}, version="1")
    def _file(req: FileReq, ctx: EngineCtx) -> FakeRes:
        RUNS.append(ctx.backend)
        data = Path(req.src).read_bytes()
        end = time.monotonic() + RUN_FOR_S[0]
        while time.monotonic() < end:
            if ctx.cancelled():
                for w in EVICT:  # the worker evicts the blob once the expired job's links are gone
                    for blob in (w.root / "blobs").iterdir():
                        blob.unlink()
                raise EngineError("failed", "cancelled")
            time.sleep(0.02)
        return FakeRes(True, len(data), ctx.backend)


def test_a_re_lease_uploads_again_a_blob_the_worker_evicted(tmp_path, monkeypatch):
    """Review 12-10: the retry must not trust the client's memo of uploaded blobs."""
    RUNS.clear()
    RUN_FOR_S[0] = 3.0
    worker = Worker(
        token=TOKEN,
        root=tmp_path / "worker",
        engines=["fake/lease-file"],
        type_prefixes=("rushes.", "tests.", "test_worker_lease"),
    )
    EVICT[:] = [worker]
    server = make_server(worker, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        src = tmp_path / "in.bin"
        src.write_bytes(b"x" * 1000)
        eng = PORTS["fake"].engines()["fake/lease-file"]
        client = rm.Client(
            rm.RemoteConfig(url=f"http://127.0.0.1:{server.server_address[1]}", token=TOKEN, lease_s=2.0, heartbeat_s=0.2)
        )
        warnings: list[str] = []
        remote = rm.RemoteEngine(eng, client, warn=warnings.append)
        real = rm.Client.heartbeat_job
        first: list[str] = []

        def heartbeat(self, job):  # noqa: ANN001, ANN202
            if not first or first[0] == job:
                first[:1] = [job]
                raise EngineError("unavailable", "timed out")
            EVICT.clear()  # the second job keeps its blob
            return real(self, job)

        monkeypatch.setattr(rm.Client, "heartbeat_job", heartbeat)
        res = remote.run(FileReq(src), _ctx(tmp_path, []))
        assert res.ok and res.value == 1000 and len(RUNS) == 2
    finally:
        EVICT.clear()
        server.shutdown()
        server.server_close()


def test_cancel_reasons_do_not_outlive_their_owner():
    import gc

    client = rm.Client(rm.RemoteConfig("http://worker.invalid"))
    owner = threading.Event()
    client.cancel_all(owner, "first reason")
    assert len(client._cancel_reasons) == 1
    del owner
    gc.collect()
    assert len(client._cancel_reasons) == 0


def test_a_client_with_cancel_reasons_still_pickles_for_a_spawned_process():
    import pickle

    client = rm.Client(rm.RemoteConfig("http://worker.invalid"))
    owner = threading.Event()
    client.cancel_all(owner, "why")
    copy = pickle.loads(pickle.dumps(client))
    assert len(copy._cancel_reasons) == 0 and copy._cancelled_here(owner, "x").message.startswith("cancelled by this Rushes")
