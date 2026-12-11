"""Remote workers: an engine run on another machine's GPU over HTTP (rushes.worker + rushes.engines.remote)."""

from __future__ import annotations

import dataclasses
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

from rushes.engines import EngineCtx, EngineError, Port, select
from rushes.engines import remote as rm
from rushes.engines.ports import PORTS
from rushes.engines.testing import FakeReq, engine_contract
from rushes.worker import Worker, make_server

TOKEN = "test-token-0123456789"


# ---------------------------------------------------------------------------------------------- a file engine
@dataclass(frozen=True)
class CopyReq:
    src: Path
    times: int
    note: Path | None = None


@dataclass(frozen=True)
class CopyRes:
    out: Path
    size: int
    backend: str


def _port() -> Port:
    return PORTS.get("remotetest") or Port("remotetest", core=False)


PORT = _port()
RUNS: list[str] = []  # backends the copy engine ran on, in this process (worker threads included)


if "remotetest/copy" not in PORT.engines():

    @PORT.engine(
        "remotetest/copy",
        licence="MIT",
        backends=("cuda", "cpu"),
        params={"suffix": {"type": "string", "default": ""}},
        version="1",
    )
    def copy_engine(req: CopyReq, ctx: EngineCtx) -> CopyRes:
        from rushes.events import tick

        RUNS.append(ctx.backend)
        for n in range(1, 6):  # frames done, as a real engine's loop reports them (a no-op outside a piece)
            tick(n * 10)
        if req.times < 0:
            raise EngineError("bad_input", "times must be >= 0")
        if req.times == 99:  # escape attempt: a result outside the job folder
            return CopyRes(out=Path(req.src), size=0, backend=ctx.backend)
        data = Path(req.src).read_bytes() * req.times + ctx.params.get("suffix", "").encode()
        sub = ctx.scratch / "nested"
        sub.mkdir(parents=True, exist_ok=True)
        out = sub / "out.bin"
        out.write_bytes(data)
        ctx.log("copied")
        return CopyRes(out=out, size=len(data), backend=ctx.backend)


ENGINE = PORT.engines()["remotetest/copy"]


if "remotetest/auto" not in PORT.engines():

    @PORT.engine(
        "remotetest/auto",
        licence="MIT",
        backends=("cuda", "cpu"),
        params={"model": {"type": "string", "enum": ["auto", "small", "big"], "default": "auto"}},
        version="1",
    )
    def auto_engine(req: CopyReq, ctx: EngineCtx) -> CopyRes:
        """Writes the model it was given: what the worker actually ran."""
        out = ctx.scratch / "model.txt"
        out.write_text(str(ctx.params.get("model")))
        return CopyRes(out=out, size=0, backend=ctx.backend)

    @auto_engine.resolver
    def _auto_resolve(params: dict, backend: str) -> tuple[dict, str]:
        from rushes import hardware

        if params.get("model", "auto") != "auto":
            return params, ""
        mem = hardware.gpu_vram_gb(backend)
        model = "big" if mem is not None and mem >= 12 else "small"
        return {**params, "model": model}, f"auto: {mem} GB -> {model}"


AUTO = PORT.engines()["remotetest/auto"]

WAIT_STARTED = threading.Event()
if "remotetest/wait-cancel" not in PORT.engines():

    @PORT.engine("remotetest/wait-cancel", licence="MIT", backends=("cuda",), params={}, version="1")
    def wait_cancel_engine(req: FakeReq, ctx: EngineCtx):  # noqa: ANN202
        WAIT_STARTED.set()
        while not ctx.cancelled():
            time.sleep(0.01)
        raise EngineError("failed", "cancelled")


INFLIGHT_BARRIER: threading.Barrier | None = None
INFER_SPANS: list[tuple[float, float]] = []
if "remotetest/split-inflight" not in PORT.engines():

    @PORT.engine("remotetest/split-inflight", licence="MIT", backends=("cuda",), params={}, version="1")
    def split_inflight_engine(req, ctx):  # noqa: ANN001,ANN202
        from rushes.engines.matte import MatteLowRes

        assert INFLIGHT_BARRIER is not None and ctx.infer_lock is not None
        INFLIGHT_BARRIER.wait(1)  # both requests decoded and entered the engine before either takes the model gate
        with ctx.infer_lock:
            start = time.monotonic()
            time.sleep(0.04)
            end = time.monotonic()
            INFER_SPANS.append((start, end))
        out = ctx.scratch / "alpha.mkv"
        out.write_bytes(b"alpha")
        return MatteLowRes(out, 1)


# ---------------------------------------------------------------------------------------------- fixtures
class Running:
    def __init__(self, worker: Worker):
        self.worker = worker
        self.server = make_server(worker, "127.0.0.1", 0)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def worker_factory(tmp_path):
    running: list[Running] = []

    def make(**kw) -> Running:
        kw.setdefault("token", TOKEN)
        kw.setdefault("root", tmp_path / f"worker{len(running)}")
        kw.setdefault("engines", ["remotetest/copy", "fake/ok", "fake/flaky-gpu"])
        kw.setdefault("type_prefixes", ("rushes.", "tests.", "test_remote"))
        r = Running(Worker(**kw))
        running.append(r)
        return r

    yield make
    for r in running:
        r.stop()


def cfg(url: str, **kw) -> rm.RemoteConfig:
    return rm.RemoteConfig(url=url, token=kw.pop("token", TOKEN), **kw)


def ectx(tmp_path: Path, backend: str, **params) -> EngineCtx:
    d = tmp_path / f"scratch-{backend.replace(':', '-')}-{time.monotonic_ns()}"
    d.mkdir(parents=True)
    return EngineCtx(backend=backend, scratch=d, params={"suffix": "", **params}, log=lambda s: None)


@pytest.fixture
def src(tmp_path) -> Path:
    p = tmp_path / "in" / "rush.bin"
    p.parent.mkdir()
    p.write_bytes(b"abc" * 1000)
    return p


# ---------------------------------------------------------------------------------------------- config
def test_config_from_env_off_without_url():
    assert rm.config_from_env({}) is None


def test_config_from_env_reads_url_token_families(tmp_path):
    tok = tmp_path / "tok"
    tok.write_text(TOKEN + "\n")
    c = rm.config_from_env(
        {
            "RUSHES_REMOTE_URL": "http://gpu.lan:8792/",
            "RUSHES_REMOTE_TOKEN_FILE": str(tok),
            "RUSHES_REMOTE_FAMILIES": "matte, depth",
        }
    )
    assert c.url == "http://gpu.lan:8792" and c.token == TOKEN and c.families == frozenset({"matte", "depth"})
    assert rm.config_from_env({"RUSHES_REMOTE_URL": "http://x", "RUSHES_REMOTE_TOKEN": "t"}).families is None


def test_config_refuses_non_http_url():
    with pytest.raises(ValueError):
        rm.config_from_env({"RUSHES_REMOTE_URL": "file:///etc/passwd"})


# ---------------------------------------------------------------------------------------------- wire format
def test_encode_decode_round_trip(src):
    blobs: dict[str, Path] = {}
    wire = rm.encode_value(CopyReq(src=src, times=2, note=None), blobs)
    assert wire["$type"].endswith(":CopyReq")
    ref = wire["fields"]["src"]
    assert set(ref) == {"$blob", "name"} and ref["name"] == "rush.bin" and blobs[ref["$blob"]] == src
    back = rm.decode_value(wire, lambda kind, v: src, ("tests.", "test_remote"))
    assert back == CopyReq(src=src, times=2, note=None)


def test_decode_refuses_types_outside_prefixes(src):
    wire = rm.encode_value(CopyReq(src=src, times=1), {})
    wire["$type"] = "os:PathLike"
    with pytest.raises(EngineError) as e:
        rm.decode_value(wire, lambda kind, v: src, ("rushes.",))
    assert e.value.kind == "bad_input"


@pytest.mark.parametrize("rel", ["../x", "/etc/passwd", "a/../../b", "C:\\x", ""])
def test_safe_relpath_rejects_escapes(rel):
    with pytest.raises(EngineError):
        rm.safe_relpath(rel)


# ---------------------------------------------------------------------------------------------- end to end
def test_remote_run_returns_downloaded_files(worker_factory, src, tmp_path):
    w = worker_factory()
    eng = rm.RemoteEngine(ENGINE, rm.Client(cfg(w.url)))
    assert eng.probe("remote:cuda") is True and eng.probe("remote:rocm") is False
    ctx = ectx(tmp_path, "remote:cuda", suffix="!")
    res = eng.run(CopyReq(src=src, times=2), ctx)
    assert isinstance(res, CopyRes) and res.backend == "cuda"  # ran on the worker's CUDA backend
    assert res.out.parent.is_relative_to(ctx.scratch) and res.out.read_bytes() == b"abc" * 2000 + b"!"
    assert not any((w.worker.root / "jobs").iterdir())  # the worker deleted the job after the download


def test_remote_run_relays_frame_counts(worker_factory, src, tmp_path, monkeypatch):
    """D2-progress: an engine's ticks on the worker come back as {"frames": n} lines and become progress here."""
    import io
    import json

    import rushes.events as E

    monkeypatch.setattr(E, "PIECE_EVERY_S", 0.0)
    w = worker_factory()
    eng = rm.RemoteEngine(ENGINE, rm.Client(cfg(w.url)))
    sink = io.StringIO()
    ev = E.Events(sinks=[sink], throttle_s=0.0, work_file=False)
    ev.start_run(tmp_path / "run", ["matte"], take="t", profile="p")
    ev.stage_start("matte", "picture")
    with ev.piece(piece=0, pieces=1, before=0, frames=50, total=100):
        eng.run(CopyReq(src=src, times=1), ectx(tmp_path, "remote:cuda"))
    prog = [json.loads(x) for x in sink.getvalue().splitlines() if '"progress"' in x]
    assert [e["frames"] for e in prog] == [10, 20, 30, 40, 50] and prog[-1]["fraction"] == 0.5


def test_remote_engine_runs_local_backends_in_process(worker_factory, src, tmp_path):
    w = worker_factory()
    eng = rm.RemoteEngine(ENGINE, rm.Client(cfg(w.url)))
    RUNS.clear()
    res = eng.run(CopyReq(src=src, times=1), ectx(tmp_path, "cpu"))
    assert res.backend == "cpu" and RUNS == ["cpu"] and w.worker.stats["runs"] == 0


def test_blob_uploaded_once_in_chunks(worker_factory, src, tmp_path):
    w = worker_factory()
    eng = rm.RemoteEngine(ENGINE, rm.Client(cfg(w.url, chunk_bytes=1000)))
    for _ in range(2):
        eng.run(CopyReq(src=src, times=1), ectx(tmp_path, "remote:cuda"))
    assert w.worker.stats["chunks"] == 3 and w.worker.stats["runs"] == 2


def test_corrupt_upload_is_refused(worker_factory, src):
    w = worker_factory()
    c = rm.Client(cfg(w.url))
    with pytest.raises(EngineError) as e:
        c.put_blob("0" * 64, src)
    assert e.value.kind == "bad_input" and not list((w.worker.root / "blobs").glob("0*"))


def test_wrong_token_is_unavailable(worker_factory, src, tmp_path):
    w = worker_factory()
    eng = rm.RemoteEngine(ENGINE, rm.Client(cfg(w.url, token="nope")))
    assert eng.probe("remote:cuda") is False
    with pytest.raises(EngineError) as e:
        eng.run(CopyReq(src=src, times=1), ectx(tmp_path, "remote:cuda"))
    assert e.value.kind == "unavailable" and "token" in e.value.fix


def test_unreachable_worker_is_unavailable(src, tmp_path):
    eng = rm.RemoteEngine(ENGINE, rm.Client(cfg("http://127.0.0.1:9", probe_timeout=1)))
    assert eng.probe("remote:cuda") is False
    with pytest.raises(EngineError) as e:
        eng.run(CopyReq(src=src, times=1), ectx(tmp_path, "remote:cuda"))
    assert e.value.kind == "unavailable"


def test_busy_worker_refuses_with_reason(worker_factory, src, tmp_path):
    w = worker_factory(busy_check=lambda: "a game is running")
    eng = rm.RemoteEngine(ENGINE, rm.Client(cfg(w.url)))
    with pytest.raises(EngineError) as e:
        eng.run(CopyReq(src=src, times=1), ectx(tmp_path, "remote:cuda"))
    assert e.value.kind == "unavailable" and "a game is running" in e.value.message


def test_busy_is_checked_again_once_the_job_holds_the_gpu(worker_factory, src, tmp_path):
    """A job that waited for the GPU behind another one is checked again before it runs: the owner may have started a
    game meanwhile (`--busy-cmd` stays in charge)."""
    holder: dict = {}
    w = worker_factory(busy_check=lambda: "a game started" if holder["w"].gpu.locked() else "")
    holder["w"] = w.worker
    eng = rm.RemoteEngine(ENGINE, rm.Client(cfg(w.url)))
    with pytest.raises(EngineError) as e:
        eng.run(CopyReq(src=src, times=1), ectx(tmp_path, "remote:cuda"))
    assert e.value.kind == "unavailable" and "a game started" in e.value.message
    assert w.worker.stats["runs"] == 0


def test_engine_errors_pass_through(worker_factory, src, tmp_path):
    w = worker_factory()
    eng = rm.RemoteEngine(ENGINE, rm.Client(cfg(w.url)))
    with pytest.raises(EngineError) as e:
        eng.run(CopyReq(src=src, times=-1), ectx(tmp_path, "remote:cuda"))
    assert e.value.kind == "bad_input" and "times" in e.value.message


def test_result_outside_job_folder_is_refused(worker_factory, src, tmp_path):
    w = worker_factory()
    eng = rm.RemoteEngine(ENGINE, rm.Client(cfg(w.url)))
    with pytest.raises(EngineError) as e:
        eng.run(CopyReq(src=src, times=99), ectx(tmp_path, "remote:cuda"))
    assert e.value.kind == "protocol"


def test_engine_not_offered_or_version_mismatch_fails_probe(worker_factory):
    w = worker_factory(engines=["fake/ok"])
    assert rm.RemoteEngine(ENGINE, rm.Client(cfg(w.url))).probe("remote:cuda") is False
    w2 = worker_factory()
    changed = dataclasses.replace(ENGINE.manifest, version="2")
    other = type("E", (), {"manifest": changed, "probe": lambda self, b: True, "run": lambda self, r, c: None})()
    assert rm.RemoteEngine(other, rm.Client(cfg(w2.url))).probe("remote:cuda") is False


def test_version_mismatch_preflight_names_the_worker_update(monkeypatch):
    logs = []
    monkeypatch.setattr(rm, "log", logs.append)

    class MismatchClient(rm.Client):
        def health(self, max_age=30.0, *, wait_s=0):
            return {
                "rushes_worker": rm.PROTOCOL,
                "engines": {ENGINE.manifest.id: {"version": "1", "backends": ["cuda"]}},
            }

    changed = dataclasses.replace(ENGINE.manifest, version="client-new")
    other = type("E", (), {"manifest": changed, "probe": lambda self, b: True, "run": lambda self, r, c: None})()
    assert rm.all_remote_backends(other, MismatchClient(cfg("http://worker.invalid"))) == ()
    assert logs == ["remote: worker remotetest/copy version 1, client client-new: update the worker"]


def test_cpu_only_worker_offers_no_remote_backend(worker_factory):
    w = worker_factory(engines=["fake/ok"])  # fake/ok lists only cpu
    c = rm.Client(cfg(w.url))
    assert rm.remote_backends(PORTS["fake"].engines()["fake/ok"], c) == ()


def test_remote_engine_passes_the_engine_contract(worker_factory):
    w = worker_factory()
    engine_contract(rm.RemoteEngine(PORTS["fake"].engines()["fake/ok"], rm.Client(cfg(w.url))), FakeReq(value=3))


# ---------------------------------------------------------------------------------------------- selection
def test_select_puts_remote_first_and_falls_back_locally(worker_factory, ctx_factory, monkeypatch):
    w = worker_factory(busy_check=lambda: "")
    monkeypatch.setenv("RUSHES_REMOTE_URL", w.url)
    monkeypatch.setenv("RUSHES_REMOTE_TOKEN", TOKEN)
    ctx = ctx_factory(**{"fake.engine": "fake/flaky-gpu"})
    ctx.stage = "fake"
    bound = select("fake", ctx)
    assert bound.backends == ("remote:cuda", "cuda", "cpu")
    # the worker's CUDA fails too (flaky-gpu), so the run walks remote -> local cuda -> cpu and records both steps
    res = bound.run(FakeReq(value=2), ctx)
    assert res.backend == "cpu"
    assert [f["from"] for f in ctx.state["stages"]["fake"]["fallbacks"]] == ["remote:cuda", "cuda"]


def test_select_skips_remote_for_cpu_accel_and_other_families(worker_factory, ctx_factory, monkeypatch):
    w = worker_factory()
    monkeypatch.setenv("RUSHES_REMOTE_URL", w.url)
    monkeypatch.setenv("RUSHES_REMOTE_TOKEN", TOKEN)
    ctx = ctx_factory(**{"fake.engine": "fake/flaky-gpu", "hardware.accel": "cpu"})
    assert "remote:cuda" not in select("fake", ctx).backends
    monkeypatch.setenv("RUSHES_REMOTE_FAMILIES", "matte")
    ctx = ctx_factory(**{"fake.engine": "fake/flaky-gpu"})
    assert "remote:cuda" not in select("fake", ctx).backends


def test_select_without_env_is_unchanged(ctx_factory, monkeypatch):
    monkeypatch.delenv("RUSHES_REMOTE_URL", raising=False)
    ctx = ctx_factory(**{"fake.engine": "fake/flaky-gpu"})
    assert select("fake", ctx).backends == ("cuda", "cpu")


# ---------------------------------------------------------------------------------------------- worker housekeeping
def test_idle_exit(tmp_path):
    w = Worker(token=TOKEN, root=tmp_path / "w", engines=["fake/ok"], idle_exit_s=0.3)
    srv = make_server(w, "127.0.0.1", 0)
    t = threading.Thread(target=w.serve, args=(srv,), daemon=True)
    t.start()
    t.join(5)
    assert not t.is_alive()


def test_ping_needs_no_token_but_health_does(worker_factory):
    import urllib.error
    import urllib.request

    w = worker_factory()
    with urllib.request.urlopen(w.url + "/v1/ping", timeout=5) as r:
        assert r.status == 200
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(w.url + "/v1/health", timeout=5)
    assert e.value.code == 401


def test_blob_store_is_capped(tmp_path, worker_factory):
    w = worker_factory(max_blob_gb=4000 / 1e9)  # 4000 bytes
    c = rm.Client(cfg(w.url))
    for i in range(3):
        p = tmp_path / f"b{i}"
        p.write_bytes(bytes([i]) * 1500)
        c.put_blob(rm.sha256_file(p), p)
    assert sum(f.stat().st_size for f in (w.worker.root / "blobs").iterdir()) <= 4000


def test_blob_store_cap_counts_partial_uploads_and_the_current_file(worker_factory):
    """Completed and partial uploads together stay under ``max_blob_gb``: a file larger than the cap is refused while
    it uploads (not kept as an exempt current blob), and partial uploads that would overflow it are refused too."""
    import hashlib

    w = worker_factory(max_blob_gb=4000 / 1e9).worker
    big = bytes(5000)
    sha = hashlib.sha256(big).hexdigest()
    w.put_chunk(sha, 0, big[:3000], final=False)
    with pytest.raises(EngineError) as e:
        w.put_chunk(sha, 3000, big[3000:], final=True)
    assert e.value.kind == "bad_input" and "max_blob_gb" in e.value.message
    assert not any((w.root / "blobs").iterdir())  # the partial upload is dropped

    a, b = bytes([1]) * 2500, bytes([2]) * 2500
    w.put_chunk(hashlib.sha256(a).hexdigest(), 0, a[:2000], final=False)
    with pytest.raises(EngineError) as e:
        w.put_chunk(hashlib.sha256(b).hexdigest(), 0, b[:2500], final=False)
    assert e.value.kind == "unavailable" and "full" in e.value.message
    assert sum(f.stat().st_size for f in (w.root / "blobs").iterdir()) <= 4000


def test_worker_dying_mid_run_is_unavailable(src, tmp_path):
    """A worker killed mid-job (its owner started a game) must make the run fall back, not crash the stage."""
    import socket

    lst = socket.socket()
    lst.bind(("127.0.0.1", 0))
    lst.listen(8)
    port = lst.getsockname()[1]

    def serve() -> None:
        while True:
            try:
                conn, _ = lst.accept()
            except OSError:
                return
            data = conn.recv(65536)
            if data.startswith(b"GET /v1/health"):
                body = (
                    b'{"rushes_worker": 2, "version": "x", "busy": false, "engines": {"remotetest/copy": '
                    b'{"version": "1", "backends": ["cuda", "cpu"]}}}'
                )
                conn.sendall(b"HTTP/1.0 200 OK\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
            elif data.startswith(b"HEAD"):
                conn.sendall(b"HTTP/1.0 200 OK\r\nContent-Length: 0\r\n\r\n")
            else:  # the run: headers, one log line, then the process dies
                conn.sendall(b'HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n10\r\n{"log": "work"}\n\r\n')
                conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00")
            conn.close()

    threading.Thread(target=serve, daemon=True).start()
    try:
        eng = rm.RemoteEngine(ENGINE, rm.Client(cfg(f"http://127.0.0.1:{port}")))
        with pytest.raises(EngineError) as e:
            eng.run(CopyReq(src=src, times=1), ectx(tmp_path, "remote:cuda"))
        assert e.value.kind == "unavailable"
    finally:
        lst.close()


def test_wake_then_run(src, tmp_path):
    """The worker's machine is asleep: the probe fails, the client runs the wake hook, waits for health, then runs."""
    import socket

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    started: list[Running] = []
    woke: list[int] = []

    def wake() -> None:  # stands in for "wake the PC and start its worker"
        woke.append(1)
        w = Worker(token=TOKEN, root=tmp_path / "woken", engines=["remotetest/copy"], type_prefixes=("rushes.", "tests."))
        r = Running.__new__(Running)
        r.worker, r.server = w, make_server(w, "127.0.0.1", port)
        r.thread = threading.Thread(target=r.server.serve_forever, daemon=True)
        r.thread.start()
        started.append(r)

    try:
        c = rm.Client(cfg(f"http://127.0.0.1:{port}", probe_timeout=1, wake_timeout=10), wake=wake)
        eng = rm.RemoteEngine(ENGINE, c)
        assert eng.probe("remote:cuda") is True and woke == [1]
        res = eng.run(CopyReq(src=src, times=1), ectx(tmp_path, "remote:cuda"))
        assert res.backend == "cuda" and woke == [1]  # awake now: no second wake
    finally:
        for r in started:
            r.stop()


def test_wake_that_never_brings_the_worker_up_is_unavailable(tmp_path):
    calls: list[int] = []
    c = rm.Client(cfg("http://127.0.0.1:9", probe_timeout=0.5, wake_timeout=1.5), wake=lambda: calls.append(1))
    assert rm.RemoteEngine(ENGINE, c).probe("remote:cuda") is False and calls == [1]


def test_config_reads_wake_command():
    c = rm.config_from_env(
        {"RUSHES_REMOTE_URL": "http://x", "RUSHES_REMOTE_WAKE": "wake-it --wait 60", "RUSHES_REMOTE_WAKE_TIMEOUT": "90"}
    )
    assert c.wake_cmd == "wake-it --wait 60" and c.wake_timeout == 90


def test_worker_holds_keep_awake_only_while_a_job_runs(worker_factory, src, tmp_path):
    events: list[str] = []

    class Awake:
        def __enter__(self):
            events.append("hold")

        def __exit__(self, *a):
            events.append("release")

    w = worker_factory(keep_awake=Awake)
    eng = rm.RemoteEngine(ENGINE, rm.Client(cfg(w.url)))
    rm.RemoteEngine(ENGINE, rm.Client(cfg(w.url))).probe("remote:cuda")
    assert events == []  # health checks never hold the machine awake
    eng.run(CopyReq(src=src, times=1), ectx(tmp_path, "remote:cuda"))
    assert events == ["hold", "release"]


# ---------------------------------------------------------------------------------------------- profile keys
def test_profile_remote_off_wins_over_env(worker_factory, ctx_factory, monkeypatch):
    w = worker_factory()
    monkeypatch.setenv("RUSHES_REMOTE_URL", w.url)
    monkeypatch.setenv("RUSHES_REMOTE_TOKEN", TOKEN)
    ctx = ctx_factory(**{"fake.engine": "fake/flaky-gpu", "hardware.remote": "off"})
    assert select("fake", ctx).backends == ("cuda", "cpu")
    ctx = ctx_factory(**{"fake.engine": "fake/flaky-gpu", "hardware.remote": "auto"})
    assert select("fake", ctx).backends[0] == "remote:cuda"


def test_profile_remote_families_restricts(worker_factory, ctx_factory, monkeypatch):
    w = worker_factory()
    monkeypatch.setenv("RUSHES_REMOTE_URL", w.url)
    monkeypatch.setenv("RUSHES_REMOTE_TOKEN", TOKEN)
    ctx = ctx_factory(**{"fake.engine": "fake/flaky-gpu", "hardware.remote_families": ["matte"]})
    assert "remote:cuda" not in select("fake", ctx).backends
    ctx = ctx_factory(**{"fake.engine": "fake/flaky-gpu", "hardware.remote_families": ["fake"]})
    assert select("fake", ctx).backends[0] == "remote:cuda"
    # both restrict: the env list and the profile list must both name the family
    monkeypatch.setenv("RUSHES_REMOTE_FAMILIES", "matte")
    assert "remote:cuda" not in select("fake", ctx).backends


def test_profile_remote_keys_without_env_change_nothing(ctx_factory, monkeypatch):
    monkeypatch.delenv("RUSHES_REMOTE_URL", raising=False)
    ctx = ctx_factory(**{"fake.engine": "fake/flaky-gpu", "hardware.remote": "auto", "hardware.remote_families": ["fake"]})
    assert select("fake", ctx).backends == ("cuda", "cpu")


# ---------------------------------------------------------------------------------------------- test isolation
def test_conftest_clears_remote_env():
    """A developer's RUSHES_REMOTE_* (a real worker, a wake command) never reaches a test."""
    import os

    assert [k for k in os.environ if k.startswith("RUSHES_REMOTE_")] == []


# ---------------------------------------------------------------------------------------------- cache keys and probes
def _count_health(w: Running) -> list[int]:
    calls: list[int] = []
    real = w.worker.health

    def counted() -> dict:
        calls.append(1)
        return real()

    w.worker.health = counted
    return calls


def test_disabled_stage_key_makes_no_http_call(worker_factory, ctx_factory, monkeypatch):
    """A disabled matte stage's cache key holds no engine fingerprint, so computing it never probes the worker."""
    from rushes.pipeline import cache_key, load_stages

    w = worker_factory()
    calls = _count_health(w)
    monkeypatch.setenv("RUSHES_REMOTE_URL", w.url)
    monkeypatch.setenv("RUSHES_REMOTE_TOKEN", TOKEN)
    # the matte stage on the fake GPU engine (the real matte engines need the matte extra)
    st = dataclasses.replace(load_stages()["matte"], engine="fake")
    ctx = ctx_factory(**{"matte.enabled": False, "fake.engine": "fake/flaky-gpu"})
    k1, k2 = cache_key(ctx, st), cache_key(ctx, st)
    assert k1 == k2
    assert calls == []
    monkeypatch.setenv("RUSHES_REMOTE_URL", "http://127.0.0.1:9")  # an unreachable worker gives the same key
    assert cache_key(ctx, st) == k1
    monkeypatch.setenv("RUSHES_REMOTE_URL", w.url)
    ctx = ctx_factory(**{"matte.enabled": True, "bokeh.enabled": True, "fake.engine": "fake/flaky-gpu"})
    assert cache_key(ctx, st) != k1 and len(calls) == 1  # enabled: the engine (and the worker) is part of the key


def test_one_health_probe_per_url_per_process(worker_factory, ctx_factory, monkeypatch):
    """N selections (N cache keys) share one client per URL and its health answer: one probe, not N."""
    w = worker_factory()
    calls = _count_health(w)
    monkeypatch.setenv("RUSHES_REMOTE_URL", w.url)
    monkeypatch.setenv("RUSHES_REMOTE_TOKEN", TOKEN)
    ctx = ctx_factory(**{"fake.engine": "fake/flaky-gpu"})
    for _ in range(5):
        assert select("fake", ctx).backends[0] == "remote:cuda"
    assert len(calls) == 1


def test_unreachable_worker_is_probed_and_woken_once(ctx_factory, monkeypatch, tmp_path):
    """A worker that does not answer is asked (and its wake command run) once per process, not once per key."""
    marker = tmp_path / "woken"
    monkeypatch.setenv("RUSHES_REMOTE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("RUSHES_REMOTE_PROBE_TIMEOUT", "0.5")
    monkeypatch.setenv("RUSHES_REMOTE_WAKE", f"sh -c 'echo x >> {marker}'")
    monkeypatch.setenv("RUSHES_REMOTE_WAKE_TIMEOUT", "0.5")
    ctx = ctx_factory(**{"fake.engine": "fake/flaky-gpu"})
    t0 = time.monotonic()
    for _ in range(4):
        assert select("fake", ctx).backends == ("cuda", "cpu")
    assert marker.read_text().count("x") == 1
    assert time.monotonic() - t0 < 4.0


# ---------------------------------------------------------------------------------------------- model = "auto" remotely
def test_health_reports_device_memory(worker_factory):
    w = worker_factory(device_memory=lambda b: 16.0 if b == "cuda" else None)
    assert w.worker.health()["device_memory_gb"] == {"cuda": 16.0}


def test_health_advertises_the_effective_remote_matte_batch(tmp_path, monkeypatch):
    from rushes.engines import builtin_ports
    from rushes.engines.matte import MATTE_FRAME_BUDGET

    builtin_ports()
    birefnet = PORTS["matte"].engines()["matte/birefnet"]
    monkeypatch.setattr(birefnet, "probe", lambda backend: backend == "cuda")
    monkeypatch.setenv("RUSHES_MATTE_BATCH", "6")
    worker = Worker(
        token=TOKEN,
        root=tmp_path / "worker",
        engines=["matte/birefnet"],
        device_memory=lambda backend: 32.0,
    )
    info = worker.health()["engines"]["matte/birefnet"]
    material = info["cache_material"]["cuda"]
    assert material["inference_batch_limit"] == 6 and material["frame_budget"] == MATTE_FRAME_BUDGET
    assert material["precision"] in ("fp16", "fp32") and isinstance(material["tensorrt_available"], bool)
    monkeypatch.delenv("RUSHES_MATTE_BATCH")
    automatic = Worker(
        token=TOKEN,
        root=tmp_path / "automatic",
        engines=["matte/birefnet"],
        device_memory=lambda backend: 32.0,
    )
    auto_info = automatic.health()["engines"]["matte/birefnet"]
    auto_material = auto_info["cache_material"]["cuda"]
    assert auto_material["inference_batch_limit"] == 8 and auto_material["frame_budget"] == MATTE_FRAME_BUDGET
    assert auto_material["precision"] == material["precision"]


@pytest.mark.parametrize(("gb", "model"), [(16.0, "big"), (8.0, "small"), (None, "small")])
def test_remote_resolves_auto_against_the_workers_memory(worker_factory, gb, model):
    w = worker_factory(device_memory=lambda b: gb)
    eng = rm.RemoteEngine(AUTO, rm.Client(cfg(w.url)))
    params, why = eng.resolve_params({"model": "auto"}, "remote:cuda")
    assert params == {"model": model} and why
    assert eng.resolve_params({"model": "big"}, "remote:cuda") == ({"model": "big"}, "")  # explicit always wins


def test_birefnet_auto_on_a_remote_worker_is_a_concrete_model(worker_factory):
    from rushes.engines import builtin_ports

    builtin_ports()
    biref = PORTS["matte"].engines()["matte/birefnet"]
    for gb, model in ((16.0, "portrait"), (32.0, "hr-matting"), (None, "general-lite")):
        rm.reset_clients()
        w = worker_factory(device_memory=lambda b, gb=gb: gb)
        params, _ = rm.RemoteEngine(biref, rm.Client(cfg(w.url))).resolve_params({"model": "auto"}, "remote:cuda")
        assert params["model"] == model


def test_remote_auto_why_never_names_the_local_device(worker_factory, monkeypatch):
    """The worker's GPU is chosen from its health; this machine's ONNX Runtime device (CUDA_VISIBLE_DEVICES here) has
    nothing to do with it, so the recorded "why" must not name it."""
    from rushes.engines import builtin_ports

    builtin_ports()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    biref = PORTS["matte"].engines()["matte/birefnet"]
    rm.reset_clients()
    w = worker_factory(device_memory=lambda b: 16.0)
    params, why = rm.RemoteEngine(biref, rm.Client(cfg(w.url))).resolve_params({"model": "auto"}, "remote:cuda")
    assert params["model"] == "portrait" and "16 GB" in why
    assert "device" not in why, why


def test_remote_auto_is_resolved_in_the_request_record_and_keys(worker_factory, ctx_factory, monkeypatch, tmp_path, src):
    """The worker runs the concrete model, the stage record names it (``resolved``), and the stage cache key differs
    between workers whose memory picks different models."""
    from rushes.pipeline import Stage, cache_key

    keys = {}
    for gb, model in ((16.0, "big"), (8.0, "small")):
        rm.reset_clients()
        w = worker_factory(engines=["remotetest/auto"], device_memory=lambda b, gb=gb: gb)
        monkeypatch.setenv("RUSHES_REMOTE_URL", w.url)
        monkeypatch.setenv("RUSHES_REMOTE_TOKEN", TOKEN)
        ctx = ctx_factory(**{"remotetest.engine": "remotetest/auto", "remotetest.params.model": "auto"})
        ctx.stage = "remotetest"
        bound = select("remotetest", ctx)
        assert bound.backend == "remote:cuda"
        res = bound.run(CopyReq(src=src, times=1), ctx)
        assert res.out.read_text() == model  # what the worker ran
        rec = ctx.state["stages"]["remotetest"]["resolved"]["remotetest/auto"]
        assert rec["backend"] == "remote:cuda" and rec["params"]["model"] == model
        st = Stage("remotetest", lambda c: None, ["remotetest"], [], [], "", module="rushes.pipeline", engine="remotetest")
        keys[gb] = cache_key(ctx, st)
    assert keys[16.0] != keys[8.0]


def test_cache_key_resolves_auto_without_touching_the_run_record(worker_factory, ctx_factory, monkeypatch):
    """Computing a stage key resolves "auto" (the key names the concrete model) but writes nothing into ctx.state: the
    record says which model ran only once an engine actually ran."""
    from rushes.pipeline import Stage, cache_key

    rm.reset_clients()
    w = worker_factory(engines=["remotetest/auto"], device_memory=lambda b: 16.0)
    monkeypatch.setenv("RUSHES_REMOTE_URL", w.url)
    monkeypatch.setenv("RUSHES_REMOTE_TOKEN", TOKEN)
    ctx = ctx_factory(**{"remotetest.engine": "remotetest/auto", "remotetest.params.model": "auto"})
    ctx.stage = "remotetest"
    st = Stage("remotetest", lambda c: None, ["remotetest"], [], [], "", module="rushes.pipeline", engine="remotetest")
    before = cache_key(ctx, st)
    assert "resolved" not in ctx.state.get("stages", {}).get("remotetest", {})
    ctx.state.clear()
    assert cache_key(ctx, st) == before  # pure: the same key again, still no record
    assert "resolved" not in ctx.state.get("stages", {}).get("remotetest", {})


# ---------------------------------------------------------------------------------------------- worker input checks
@pytest.mark.parametrize("params", [{"suffix": 5}, {"suffix": "", "nope": 1}])
def test_worker_checks_params_against_the_engine_schema(worker_factory, src, tmp_path, params):
    w = worker_factory()
    eng = rm.RemoteEngine(ENGINE, rm.Client(cfg(w.url)))
    ctx = ectx(tmp_path, "remote:cuda")
    ctx = dataclasses.replace(ctx, params=params)
    RUNS.clear()
    with pytest.raises(EngineError) as e:
        eng.run(CopyReq(src=src, times=1), ctx)
    assert e.value.kind == "bad_input" and "params" in e.value.message
    assert RUNS == []  # refused before the engine ran


def test_worker_refuses_an_oversized_run_body(worker_factory):
    import http.client
    import json
    import urllib.parse

    from rushes import worker as wk

    w = worker_factory()
    u = urllib.parse.urlsplit(w.url)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=10)
    conn.putrequest("POST", "/v1/run")
    conn.putheader("Authorization", f"Bearer {TOKEN}")
    conn.putheader("Content-Length", str(wk.MAX_RUN_BODY + 1))
    conn.endheaders()
    conn.send(b"{}")  # the worker must answer from the header alone, never read (or wait for) the body
    r = conn.getresponse()
    assert r.status == 413 and json.loads(r.read())["error"]["kind"] == "bad_input"
    conn.close()


# ---------------------------------------------------------------------------------------------- accel = auto, CPU-only box
@pytest.fixture
def cpu_only_box(monkeypatch):
    """This machine has no GPU: every local GPU probe of the fake engine fails, only CPU passes. The in-process worker
    (its server threads) stands for another machine whose CUDA probe passes."""
    eng = PORTS["fake"].engines()["fake/flaky-gpu"]
    monkeypatch.setattr(eng, "_probe", lambda b: b == "cpu" or threading.current_thread() is not threading.main_thread())
    return eng


def test_auto_on_a_cpu_only_box_uses_a_healthy_worker_advertising_cuda(worker_factory, ctx_factory, monkeypatch, cpu_only_box):
    rm.reset_clients()
    w = worker_factory(busy_check=lambda: "")
    monkeypatch.setenv("RUSHES_REMOTE_URL", w.url)
    monkeypatch.setenv("RUSHES_REMOTE_TOKEN", TOKEN)
    ctx = ctx_factory(**{"fake.engine": "fake/flaky-gpu", "hardware.accel": "auto"})
    assert select("fake", ctx).backends == ("remote:cuda", "cpu")


def test_auto_cache_key_records_the_remote_backend(worker_factory, ctx_factory, monkeypatch, cpu_only_box):
    """The stage key sees the same choice as the run (K2: `select(probe=True)` keeps the remote backend in front)."""
    from rushes.pipeline import Stage, cache_key

    st = Stage("fake", lambda c: None, ["fake"], [], [], "", module="rushes.pipeline", engine="fake")
    ctx = ctx_factory(**{"fake.engine": "fake/flaky-gpu", "hardware.accel": "auto"})
    ctx.stage = "fake"
    local_key = cache_key(ctx, st)
    rm.reset_clients()
    w = worker_factory(busy_check=lambda: "")
    monkeypatch.setenv("RUSHES_REMOTE_URL", w.url)
    monkeypatch.setenv("RUSHES_REMOTE_TOKEN", TOKEN)
    assert select("fake", ctx, probe=True).backends[0] == "remote:cuda"
    assert cache_key(ctx, st) != local_key


def test_auto_with_an_unreachable_worker_stays_local_and_says_so(ctx_factory, monkeypatch, cpu_only_box):
    logs: list[str] = []
    monkeypatch.setattr(rm, "log", logs.append)
    rm.reset_clients()
    monkeypatch.setenv("RUSHES_REMOTE_URL", "http://127.0.0.1:9")  # discard port: nothing answers
    monkeypatch.setenv("RUSHES_REMOTE_PROBE_TIMEOUT", "2")
    ctx = ctx_factory(**{"fake.engine": "fake/flaky-gpu", "hardware.accel": "auto"})
    assert select("fake", ctx).backends == ("cpu",)
    select("fake", ctx)
    said = [s for s in logs if "worker not used" in s]
    assert len(said) == 1 and "unreachable" in said[0] and "locally on cpu" in said[0]  # once per process


def test_auto_with_an_unhealthy_worker_stays_local(worker_factory, ctx_factory, monkeypatch, cpu_only_box):
    logs: list[str] = []
    monkeypatch.setattr(rm, "log", logs.append)
    rm.reset_clients()
    w = worker_factory(token="another-token-0123456789")  # refuses our token: not usable
    monkeypatch.setenv("RUSHES_REMOTE_URL", w.url)
    monkeypatch.setenv("RUSHES_REMOTE_TOKEN", TOKEN)
    ctx = ctx_factory(**{"fake.engine": "fake/flaky-gpu", "hardware.accel": "auto"})
    assert select("fake", ctx).backends == ("cpu",)
    assert any("worker not used" in s and "token" in s for s in logs)


def test_explicit_cpu_stays_local_with_a_healthy_worker(worker_factory, ctx_factory, monkeypatch, cpu_only_box):
    rm.reset_clients()
    w = worker_factory(busy_check=lambda: "")
    monkeypatch.setenv("RUSHES_REMOTE_URL", w.url)
    monkeypatch.setenv("RUSHES_REMOTE_TOKEN", TOKEN)
    ctx = ctx_factory(**{"fake.engine": "fake/flaky-gpu", "hardware.accel": "cpu"})
    assert select("fake", ctx).backends == ("cpu",)


@pytest.fixture
def no_local_runtime(monkeypatch):
    """This machine cannot run the fake engine at all (its runtime or weights are missing); the worker can."""
    eng = PORTS["fake"].engines()["fake/flaky-gpu"]
    monkeypatch.setattr(eng, "_probe", lambda b: threading.current_thread() is not threading.main_thread())
    return eng


def test_auto_selects_an_engine_only_the_worker_can_run(worker_factory, ctx_factory, monkeypatch, no_local_runtime):
    rm.reset_clients()
    w = worker_factory(busy_check=lambda: "")
    monkeypatch.setenv("RUSHES_REMOTE_URL", w.url)
    monkeypatch.setenv("RUSHES_REMOTE_TOKEN", TOKEN)
    ctx = ctx_factory(**{"fake.engine": "fake/flaky-gpu", "hardware.accel": "auto"})
    assert select("fake", ctx).backends == ("remote:cuda",)
    assert select("fake", ctx, probe=True).backends == ("remote:cuda",)  # the key sees the same choice


def test_an_engine_nobody_can_run_is_still_unavailable(ctx_factory, monkeypatch, no_local_runtime):
    rm.reset_clients()
    monkeypatch.setenv("RUSHES_REMOTE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("RUSHES_REMOTE_PROBE_TIMEOUT", "2")
    ctx = ctx_factory(**{"fake.engine": "fake/flaky-gpu", "hardware.accel": "auto"})
    with pytest.raises(EngineError) as e:
        select("fake", ctx)
    assert e.value.kind == "unavailable"


@pytest.mark.parametrize(
    ("remote", "local", "want"),
    [
        (("remote:cuda",), ("cpu",), ("remote:cuda", "cpu")),
        (("remote:cuda",), ("cuda", "cpu"), ("remote:cuda", "cuda", "cpu")),  # equal rank: the worker first (as K2)
        (("remote:cuda",), ("rocm", "cpu"), ("remote:cuda", "rocm", "cpu")),  # cuda beats rocm
        (("remote:openvino",), ("cuda", "cpu"), ("cuda", "remote:openvino", "cpu")),  # a local GPU that is better stays first
    ],
)
def test_worker_goes_first_only_when_its_backend_ranks_at_least_as_high(remote, local, want):
    rem = object()
    assert rm._front(ENGINE, rem, remote, local, "auto") == (rem, want)


def test_thumbnail_cutout_goes_to_a_worker_that_has_birefnet(worker_factory, ctx_factory, monkeypatch):
    """CI2 (#26): BiRefNet cannot run here (no runtime or model) and matte is off: the cut-out still goes to the
    configured worker that offers matte/birefnet, instead of silently losing the subject."""
    import rushes.engines.matte_birefnet  # noqa: F401 - registers matte/birefnet
    from rushes.stages import thumbnails as T

    biref = PORTS["matte"].engines()["matte/birefnet"]
    monkeypatch.setattr(biref, "_probe", lambda b: threading.current_thread() is not threading.main_thread())
    rm.reset_clients()
    w = worker_factory(engines=["matte/birefnet"], busy_check=lambda: "")
    monkeypatch.setenv("RUSHES_REMOTE_URL", w.url)
    monkeypatch.setenv("RUSHES_REMOTE_TOKEN", TOKEN)
    ctx = ctx_factory(**{"matte.engine": "matte/birefnet", "matte.enabled": False})
    matte, reason = T._cutout_engine(ctx)
    assert reason is None and matte.backend == "remote:cuda" and matte.manifest.id == "matte/birefnet"


def test_logged_worker_url_never_carries_userinfo(ctx_factory, monkeypatch, cpu_only_box):
    """Review round 1: a URL with user:pass@ is never written to the log."""
    logs: list[str] = []
    monkeypatch.setattr(rm, "log", logs.append)
    rm.reset_clients()
    monkeypatch.setenv("RUSHES_REMOTE_URL", "http://someone:s3cret@127.0.0.1:9")
    monkeypatch.setenv("RUSHES_REMOTE_PROBE_TIMEOUT", "2")
    select("fake", ctx_factory(**{"fake.engine": "fake/flaky-gpu", "hardware.accel": "auto"}))
    assert logs and not [x for x in logs if "s3cret" in x or "someone" in x]
    assert rm.redact_url("see https://a:b@host:1/x and http://h/y") == "see https://host:1/x and http://h/y"


def test_redact_url_redacts_tokens_without_redacting_hyphenated_paths():
    key = "sk-" + "A1_" * 7
    bearer = "remote-token-0123456789"
    harmless = "/srv/dev-disk-by-uuid-1234/x/task-runner/desk-notes"
    text = f"{harmless} {key} Authorization: Bearer {bearer} https://host/x?token=abc&next=1"
    redacted = rm.redact_url(text)
    assert harmless in redacted
    assert key not in redacted and bearer not in redacted and "token=abc" not in redacted
    assert rm.redact_url(f"prefix{key} sk-short") == f"prefix{key} sk-short"


def test_redact_url_redacts_full_bearer_token_charset():
    text = "request failed: Authorization: Bearer AAAA+TAILSECRET/xyz=="
    assert rm.redact_url(text) == "request failed: Authorization: Bearer [redacted]"


@pytest.mark.parametrize(
    "name",
    ("token", "key", "api_key", "apikey", "secret", "password", "pass", "pwd", "access_token", "auth", "sig", "signature"),
)
def test_redact_url_redacts_credential_query_parameters_case_insensitively(name):
    name = name.swapcase()
    assert rm.redact_url(f"https://host/x?{name}=abc&next=1") == f"https://host/x?{name}=[redacted]&next=1"
    assert rm.redact_url("https://host/x?monkey=abc&compassion=def") == "https://host/x?monkey=abc&compassion=def"


def test_redact_url_redacts_mixed_case_query_credentials():
    assert rm.redact_url("https://host/x?Key=abc&PASSWORD=def") == ("https://host/x?Key=[redacted]&PASSWORD=[redacted]")


@pytest.mark.parametrize(
    "secret",
    (
        "AKIA" + "0123456789ABCDEF",  # split so secret scanners do not flag the fixture
        "ghp_" + "a" * 36,
        "xoxb-1234567890-abcd",
        "sk-Z9_Z9_Z9_Z9_Z9_Z9_Z9_",
        "AIza" + "a" * 35,
        "-----BEGIN " + "PRIVATE KEY-----",
        "eyJ" + "a" * 10 + "." + "b" * 10 + "." + "c" * 10,
        "my api key is extremely-secret",
    ),
)
def test_redact_url_uses_every_scan_secret_signature_anywhere(secret):
    text = f"before/segment/{secret}/after"
    assert secret not in rm.redact_url(text)


def test_worker_log_and_protocol_error_text_are_redacted():
    key = "sk-Z9_Z9_Z9_Z9_Z9_Z9_Z9_"

    class Reply:
        def __enter__(self):
            return iter((json.dumps({"log": f"at /api/{key}"}).encode(), b'{"ok": true, "job": "abcd1234"}'))

        def __exit__(self, *args):
            return None

    client = rm.Client(cfg("https://worker.test"))
    client._req = lambda *args, **kwargs: Reply()
    logs = []
    client.run({}, logs.append)
    assert logs == ["at /api/[redacted]"]

    with pytest.raises(EngineError) as error:
        list(rm._lines(iter((f"not-json /api/{key}".encode(),))))
    assert key not in error.value.message and "[redacted]" in error.value.message


# ---------------------------------------------------------------------------------------------- matte split (W43)
def _split_engine():
    """A matte engine with BiRefNet's remote shape (square proxy, `remote_split`) and a cheap deterministic model."""
    import numpy as np

    from rushes.engines import matte as mt

    if "matte/fakesplit" in mt.MATTE.engines():
        return mt.MATTE.engines()["matte/fakesplit"]
    S = 48

    def model() -> mt.Model:
        def run(x):
            y = x.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32) / np.float32(255)
            return np.clip((y - 0.35) * 4.0, 0.0, 1.0)

        return mt.Model(run=run, pre=lambda x: np.ascontiguousarray(x), post=lambda y: y.astype(np.float32))

    @mt.MATTE.engine(
        "matte/fakesplit", licence="MIT", backends=("cuda", "cpu"), params=dict(mt.TEMPORAL), unit="range", version="1"
    )
    def fakesplit(req, ctx):
        if isinstance(req, mt.MatteLowReq):
            return mt.run_matte_low(req, ctx, model())
        return mt.run_matte(req, ctx, model(), work_width=40, in_size=lambda w, h: (S, S))

    def split(req, ctx, send):
        if not isinstance(req, mt.MatteReq):
            return send(req, None)
        return mt.run_matte_remote(req, ctx, send, work_width=40, in_size=lambda w, h: (S, S))

    fakesplit.remote_split = split
    return fakesplit


@pytest.fixture
def clip(tmp_path) -> Path:
    import subprocess

    p = tmp_path / "rush.mp4"
    graph = "testsrc2=size=160x90:rate=30"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", graph, "-t", "1", "-c:v", "libx264", "-preset",
         "ultrafast", "-pix_fmt", "yuv420p", str(p)],
        check=True,
    )  # fmt: skip
    return p


def test_matte_split_sends_a_proxy_and_matches_the_local_run(worker_factory, clip, tmp_path):
    """Protocol 3: the worker gets the model-sized proxy of the range (never the rush) and returns the low-resolution
    alpha; the client's lift gives exactly the alpha of a local run on the same model."""
    import numpy as np

    from rushes.engines.matte import MatteReq, read_alpha
    from rushes.engines.remote import sha256_file

    eng = _split_engine()
    w = worker_factory(engines=["matte/fakesplit"])
    remote = rm.RemoteEngine(eng, rm.Client(cfg(w.url)))
    req = MatteReq(rush=clip, f0=3, f1=21, fps=30.0)
    logs: list[str] = []
    rctx = EngineCtx("remote:cuda", tmp_path / "r", {"temporal": 0.6}, logs.append)
    rctx.scratch.mkdir()
    got = remote.run(req, rctx)
    lctx = EngineCtx("cpu", tmp_path / "l", {"temporal": 0.6}, lambda s: None)
    lctx.scratch.mkdir()
    want = eng.run(req, lctx)
    assert got.frames == want.frames == 18
    for a, b in zip(read_alpha(got.alpha, raw=True), read_alpha(want.alpha, raw=True), strict=True):
        assert a.shape == (90, 160) and np.array_equal(a, b)
    blobs = [p for p in (w.worker.root / "blobs").iterdir()]
    assert len(blobs) == 1 and blobs[0].name != sha256_file(clip)  # the proxy, not the rush
    assert any("timings for 18 frames" in s and "upload" in s and "download" in s for s in logs), logs
    assert any(s.startswith("remote: timings for 18 frames") and "infer" in s for s in logs), logs  # the worker's


def test_matte_stride_remote_proxy_contains_only_keyframes(worker_factory, clip, tmp_path, monkeypatch):
    """The client reconstructs the full range; an unchanged worker sees only the scheduled inference frames."""
    pytest.importorskip("cv2")
    import numpy as np

    from rushes.engines import matte as mt
    from rushes.engines.matte import MatteReq, read_alpha

    monkeypatch.setattr(mt, "WARP_DISAGREEMENT", 2.0)  # isolate proxy thinning from adaptive refinement
    eng = _split_engine()
    w = worker_factory(engines=["matte/fakesplit"])
    remote = rm.RemoteEngine(eng, rm.Client(cfg(w.url)))
    req = MatteReq(rush=clip, f0=3, f1=21, fps=30.0, stride=3)
    logs: list[str] = []
    rctx = EngineCtx("remote:cuda", tmp_path / "r-stride", {"temporal": 0.0}, logs.append)
    rctx.scratch.mkdir()
    got = remote.run(req, rctx)
    lctx = EngineCtx("cpu", tmp_path / "l-stride", {"temporal": 0.0}, lambda s: None)
    lctx.scratch.mkdir()
    want = eng.run(req, lctx)
    assert got.frames == want.frames == 18
    assert any(s.startswith("remote: timings for 7 frames") for s in logs), logs
    assert any("stride 3, inferred 7/18, adaptive 0" in s for s in logs), logs
    for a, b in zip(read_alpha(got.alpha, raw=True), read_alpha(want.alpha, raw=True), strict=True):
        assert np.array_equal(a, b)


def test_matte_stride_remote_range_past_the_rush_end_keys_the_last_decoded_frame(worker_factory, clip, tmp_path, monkeypatch):
    """Regression (12-10, nasa-gavin-30): the range cache pads the last piece by ``overlap_s`` past the rush's end, so
    the decode stops early (the rush's frames plus ``TAIL_CLONE`` clones). Like stride 1 and the local stride path, the
    remote stride path keys the last frame it actually decoded instead of failing "yielded 59 of 65 matte keyframes"."""
    pytest.importorskip("cv2")
    import numpy as np

    from rushes.engines import matte as mt
    from rushes.engines.matte import TAIL_CLONE, MatteReq, read_alpha

    monkeypatch.setattr(mt, "WARP_DISAGREEMENT", 2.0)
    eng = _split_engine()
    w = worker_factory(engines=["matte/fakesplit"])
    remote = rm.RemoteEngine(eng, rm.Client(cfg(w.url)))
    for stride, f0 in ((2, 13), (2, 14), (3, 13)):  # decoded count odd / even against the stride
        req = MatteReq(rush=clip, f0=f0, f1=45, fps=30.0, stride=stride)  # the 1 s clip has 30 frames
        rctx = EngineCtx("remote:cuda", tmp_path / f"r-{stride}-{f0}", {"temporal": 0.0}, lambda s: None)
        rctx.scratch.mkdir()
        got = remote.run(req, rctx)
        lctx = EngineCtx("cpu", tmp_path / f"l-{stride}-{f0}", {"temporal": 0.0}, lambda s: None)
        lctx.scratch.mkdir()
        want = eng.run(req, lctx)
        assert got.frames == want.frames == 30 + TAIL_CLONE - f0, (stride, f0)
        for a, b in zip(read_alpha(got.alpha, raw=True), read_alpha(want.alpha, raw=True), strict=True):
            assert np.array_equal(a, b), (stride, f0)


def test_a_protocol_2_worker_is_refused_with_update_instructions():
    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        @staticmethod
        def read():
            return json.dumps({"rushes_worker": 2}).encode()

    client = rm.Client(cfg("http://worker.invalid"))
    client._req = lambda *args, **kwargs: Reply()
    with pytest.raises(EngineError) as e:
        client.health()
    assert e.value.kind == "protocol"
    assert e.value.message == (
        "remote worker speaks protocol 2; this Rushes needs protocol 3: "
        "update the worker (pip install -U rushes on the worker machine)"
    )


def test_a_protocol_2_client_is_refused_by_the_worker(tmp_path):
    worker = Worker(token=TOKEN, root=tmp_path / "worker", engines=["remotetest/copy"])
    with pytest.raises(EngineError) as e:
        worker.run({"rushes_worker": 2, "engine": "remotetest/copy"}, lambda d: None)
    assert e.value.kind == "protocol" and e.value.message == (
        "client speaks protocol 2; this worker needs protocol 3: update Rushes on the client machine"
    )


@pytest.mark.parametrize(("missing", "message"), [("job", "bad client job id"), ("lease_s", "bad job lease")])
def test_protocol_3_worker_requires_job_and_lease(tmp_path, missing, message):
    worker = Worker(token=TOKEN, root=tmp_path / "worker", engines=["remotetest/copy"])
    msg = {
        "rushes_worker": rm.PROTOCOL,
        "rushes_worker_minor": rm.PROTOCOL_MINOR,
        "job": "a" * 32,
        "lease_s": 20.0,
    }
    msg.pop(missing)
    with pytest.raises(EngineError) as error:
        worker.run(msg, lambda d: None)
    assert error.value.kind == "protocol" and error.value.message == message


def test_tiny_matte_requests_share_one_ordered_remote_job(tmp_path):
    from types import SimpleNamespace

    from rushes.engines import matte as mt

    class TinyClient:
        cfg = SimpleNamespace()

    remote = rm.RemoteEngine(ENGINE, TinyClient())
    calls = []

    def send(req, ctx, wait_s, timings):
        calls.append(req)
        if isinstance(req, mt.MatteLowBatchReq):
            results = []
            for i, item in enumerate(req.requests):
                out = ctx.scratch / f"wire-{i}.mkv"
                out.write_bytes(bytes([int(item.proxy.parent.name) + 1]))
                results.append(mt.MatteLowRes(out, 1))
            return mt.MatteLowBatchRes(results)
        raise AssertionError("the two tiny requests were not batched")

    remote._send_one = send
    barrier = threading.Barrier(2)
    results = [None, None]

    def one(i):
        scratch = tmp_path / str(i)
        scratch.mkdir()
        proxy = scratch / "proxy.mkv"
        proxy.write_bytes(b"proxy")
        barrier.wait()
        req = mt.MatteLowReq(proxy, 32, 18, 30.0)
        timing = SimpleNamespace(frames=1)
        results[i] = remote._send(req, EngineCtx("remote:cuda", scratch, {}, lambda s: None), 0, timing)

    threads = [threading.Thread(target=one, args=(i,)) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(calls) == 1 and isinstance(calls[0], mt.MatteLowBatchReq)
    assert [result.alpha.read_bytes() for result in results] == [b"\x01", b"\x02"]


def test_worker_accepts_two_split_requests_while_serializing_model_calls(tmp_path):
    from rushes.engines.matte import MatteLowReq

    global INFLIGHT_BARRIER  # noqa: PLW0603
    INFLIGHT_BARRIER = threading.Barrier(2)
    INFER_SPANS.clear()
    proxy = tmp_path / "proxy.mkv"
    proxy.write_bytes(b"proxy")
    blobs = {}
    wire = rm.encode_value(MatteLowReq(proxy, 2, 2, 30.0), blobs)
    w = Worker(token=TOKEN, root=tmp_path / "worker", engines=["remotetest/split-inflight"])
    sha = rm.sha256_file(proxy)
    w.put_chunk(sha, 0, proxy.read_bytes(), True)
    errors = []

    def run(i):
        msg = {
            "rushes_worker": rm.PROTOCOL,
            "rushes_worker_minor": rm.PROTOCOL_MINOR,
            "job": str(i) * 32,
            "lease_s": 20.0,
            "engine": "remotetest/split-inflight",
            "version": "1",
            "backend": "cuda",
            "params": {},
            "req": wire,
        }
        try:
            w.run(msg, lambda item: None)
        except BaseException as error:
            errors.append(error)

    threads = [threading.Thread(target=run, args=(i,)) for i in (3, 4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(2)
    assert not errors and all(not thread.is_alive() for thread in threads)
    assert len(INFER_SPANS) == 2 and INFER_SPANS[1][0] >= INFER_SPANS[0][1]


def test_worker_jobs_abort_on_lease_expiry_and_explicit_cancel(tmp_path):
    w = Worker(token=TOKEN, root=tmp_path / "worker", engines=["remotetest/wait-cancel"], type_prefixes=("rushes.",))

    def started(jid: str):
        WAIT_STARTED.clear()
        errors = []
        msg = {
            "rushes_worker": rm.PROTOCOL,
            "rushes_worker_minor": rm.PROTOCOL_MINOR,
            "job": jid,
            "lease_s": 20.0,
            "engine": "remotetest/wait-cancel",
            "version": "1",
            "backend": "cuda",
            "params": {},
            "req": rm.encode_value(FakeReq(1), {}),
        }

        def run():
            try:
                w.run(msg, lambda item: None)
            except BaseException as error:
                errors.append(error)

        thread = threading.Thread(target=run)
        thread.start()
        assert WAIT_STARTED.wait(1)
        return thread, errors

    first_thread, first_errors = started("1" * 32)
    with w.active_lock:
        first = w.active["1" * 32]
    with first.lock:
        first.deadline = time.monotonic() - 1
    first_thread.join(1)
    assert not first_thread.is_alive() and first.reason.startswith("lease expired: no heartbeat for ")
    assert str(first_errors[0]).startswith("worker ended the job: lease expired")
    assert not w.gpu.locked() and not w.active

    second_thread, second_errors = started("2" * 32)
    assert w.cancel_job("2" * 32)
    second_thread.join(1)
    assert not second_thread.is_alive() and "worker ended the job: client request" in str(second_errors[0])
    assert not w.gpu.locked() and not w.active


def test_stream_disconnect_cancels_its_client_job(tmp_path, monkeypatch):
    import rushes.worker as worker_module

    monkeypatch.setattr(worker_module, "STREAM_HEARTBEAT_S", 0.02)
    WAIT_STARTED.clear()
    w = Worker(
        token=TOKEN,
        root=tmp_path / "worker",
        engines=["remotetest/wait-cancel"],
        type_prefixes=("rushes.",),
    )
    msg = {
        "rushes_worker": rm.PROTOCOL,
        "rushes_worker_minor": rm.PROTOCOL_MINOR,
        "job": "3" * 32,
        "lease_s": 20.0,
        "engine": "remotetest/wait-cancel",
        "version": "1",
        "backend": "cuda",
        "params": {},
        "req": rm.encode_value(FakeReq(1), {}),
    }
    cancelled = []
    real_cancel = w.cancel_job

    def cancel(jid, reason="client request"):
        cancelled.append((jid, reason))
        return real_cancel(jid, reason)

    w.cancel_job = cancel  # type: ignore[method-assign]
    t0 = time.monotonic()
    worker_module._stream_run(w, msg, lambda item: (_ for _ in ()).throw(OSError("gone")))
    deadline = time.monotonic() + 1
    while w.active and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not w.active and time.monotonic() - t0 < 1
    assert len(cancelled) == 1 and cancelled[0][1] == "client disconnected"


def test_cancel_during_upload_starts_no_later_run_and_deletes_every_registered_job(tmp_path):
    """A peer failure while another piece uploads closes both the pre-POST and register-after-cancel races."""

    class Reply:
        def __init__(self, lines=()):
            self.lines = lines

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def __iter__(self):
            return iter(self.lines)

        def read(self):
            return b""

    class RecordingClient(rm.Client):
        def __init__(self):
            super().__init__(rm.RemoteConfig("http://worker.invalid", lease_s=20, heartbeat_s=100))
            self.run_entered = threading.Event()
            self.upload_entered = threading.Event()
            self.release_upload = threading.Event()
            self.runs: list[str] = []
            self.deletes: list[str] = []

        def health(self, max_age=30.0, *, wait_s=0):
            return {
                "rushes_worker": rm.PROTOCOL,
                "rushes_worker_minor": rm.PROTOCOL_MINOR,
                "engines": {ENGINE.manifest.id: {"version": ENGINE.manifest.version, "backends": ["cuda"]}},
            }

        def has_blob(self, sha):
            return False

        def put_blob(self, sha, path):
            if path.name == "later.bin":
                self.upload_entered.set()
                assert self.release_upload.wait(2)

        def _req(self, method, path, body=None, **kwargs):
            if method == "POST" and path == "/v1/run":
                job = json.loads(body)["job"]
                self.runs.append(job)
                self.run_entered.set()
                assert self.upload_entered.wait(2)
                line = json.dumps({"ok": False, "error": {"kind": "failed", "message": "first piece failed"}})
                return Reply([(line + "\n").encode()])
            if method == "DELETE":
                self.deletes.append(path.rsplit("/", 1)[-1])
                return Reply()
            raise AssertionError((method, path))

    first = tmp_path / "first.bin"
    later = tmp_path / "later.bin"
    first.write_bytes(b"first")
    later.write_bytes(b"later")
    client = RecordingClient()
    remote = rm.RemoteEngine(ENGINE, client)
    errors = []

    def run(src: Path, name: str, cancel_on_error: bool = False):
        scratch = tmp_path / name
        scratch.mkdir()
        try:
            remote.run(CopyReq(src, 1), EngineCtx("remote:cuda", scratch, {"suffix": ""}, lambda s: None))
        except BaseException as error:
            errors.append(error)
            if cancel_on_error:
                remote.cancel_all()

    a = threading.Thread(target=run, args=(first, "a", True))
    b = threading.Thread(target=run, args=(later, "b"))
    a.start()
    assert client.run_entered.wait(1)
    b.start()
    assert client.upload_entered.wait(1) and remote._cancelled.wait(1)
    client.release_upload.set()
    a.join(2)
    b.join(2)
    assert not a.is_alive() and not b.is_alive() and len(client.runs) == 1 and len(errors) == 2
    assert client.runs[0] in client.deletes

    late_job = "f" * 32
    with pytest.raises(EngineError, match="cancelled before it started"):
        client.run({"job": late_job, "lease_s": 20}, lambda s: None, cancelled=remote._cancelled)
    assert len(client.runs) == 1 and late_job in client.deletes


def test_cancel_all_is_wrapper_owned_when_two_wrappers_share_a_client():
    class Reply:
        def __init__(self, lines=(), *, job="", release=None):
            self.lines, self.job, self.release = lines, job, release

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def __iter__(self):
            if self.release is None:
                return iter(self.lines)

            def stream():
                assert self.release.wait(2)
                line = {"ok": False, "error": {"kind": "failed", "message": "cancelled"}}
                yield (json.dumps(line) + "\n").encode()

            return stream()

        def read(self):
            return b""

    class StreamingClient(rm.Client):
        def __init__(self):
            super().__init__(rm.RemoteConfig("http://worker.invalid", heartbeat_s=100))
            self.posted: dict[str, threading.Event] = {}
            self.release: dict[str, threading.Event] = {}
            self.deletes: list[str] = []

        def _req(self, method, path, body=None, **kwargs):
            if method == "POST" and path == "/v1/run":
                job = json.loads(body)["job"]
                self.posted.setdefault(job, threading.Event()).set()
                return Reply(job=job, release=self.release.setdefault(job, threading.Event()))
            if method == "DELETE":
                job = path.rsplit("/", 1)[-1]
                self.deletes.append(job)
                self.release.setdefault(job, threading.Event()).set()
                return Reply()
            if method == "POST" and path.endswith("/heartbeat"):
                return Reply()
            raise AssertionError((method, path))

    client = StreamingClient()
    first, second = rm.RemoteEngine(ENGINE, client), rm.RemoteEngine(ENGINE, client)
    jobs = {first: "a" * 32, second: "b" * 32}
    errors = []

    def run(wrapper):
        try:
            client.run(
                {"job": jobs[wrapper], "lease_s": 20},
                lambda line: None,
                cancelled=wrapper._cancelled,
            )
        except EngineError as e:
            errors.append(e)

    threads = {wrapper: threading.Thread(target=run, args=(wrapper,)) for wrapper in jobs}
    for wrapper, thread in threads.items():
        thread.start()
        deadline = time.monotonic() + 1
        while jobs[wrapper] not in client.posted and time.monotonic() < deadline:
            time.sleep(0.005)
        assert client.posted[jobs[wrapper]].wait(1)
    first.cancel_all()
    threads[first].join(1)
    assert not threads[first].is_alive() and threads[second].is_alive()
    assert "a" * 32 in client.deletes and "b" * 32 not in client.deletes
    second.cancel_all()
    threads[second].join(1)
    assert not threads[second].is_alive() and len(errors) == 2


def test_cancel_all_stops_heartbeats_and_retries_a_failed_delete_once(monkeypatch):
    class Reply:
        def __init__(self, release=None):
            self.release = release

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def __iter__(self):
            assert self.release is not None and self.release.wait(2)
            line = {"ok": False, "error": {"kind": "failed", "message": "stopped"}}
            return iter([(json.dumps(line) + "\n").encode()])

        def read(self):
            return b""

    class FailingDeleteClient(rm.Client):
        def __init__(self):
            super().__init__(rm.RemoteConfig("http://worker.invalid", heartbeat_s=0.01))
            self.release = threading.Event()
            self.heartbeat = threading.Event()
            self.heartbeats = 0
            self.deletes = 0

        def _req(self, method, path, body=None, **kwargs):
            if method == "POST" and path == "/v1/run":
                return Reply(self.release)
            if method == "POST" and path.endswith("/heartbeat"):
                self.heartbeats += 1
                self.heartbeat.set()
                return Reply()
            if method == "DELETE":
                self.deletes += 1
                raise EngineError("unavailable", "temporary delete failure")
            raise AssertionError((method, path))

    logs = []
    monkeypatch.setattr(rm, "log", logs.append)
    client = FailingDeleteClient()
    wrapper = rm.RemoteEngine(ENGINE, client)

    def run():
        with pytest.raises(EngineError, match="stopped"):
            client.run(
                {"job": "c" * 32, "lease_s": 20},
                lambda line: None,
                cancelled=wrapper._cancelled,
            )

    thread = threading.Thread(target=run)
    thread.start()
    assert client.heartbeat.wait(1)
    wrapper.cancel_all()
    assert client.deletes == 2 and any("retrying once" in line for line in logs)
    stopped_at = client.heartbeats
    time.sleep(0.25)
    assert client.heartbeats == stopped_at
    client.release.set()
    thread.join(1)
    assert not thread.is_alive()


@pytest.mark.skipif(not hasattr(__import__("signal"), "SIGTERM"), reason="SIGTERM is unavailable")
def test_sigterm_sends_cancel_for_an_inflight_job(tmp_path):
    import os
    import signal
    import subprocess
    import sys

    marker = tmp_path / "cancelled"
    code = r"""
import json, signal, sys, time
from pathlib import Path
from rushes.engines.remote import Client, RemoteConfig

marker = Path(sys.argv[1])
job = "a" * 32

class Reply:
    def __enter__(self): return self
    def __exit__(self, *args): return None
    def read(self): return b""
    def __iter__(self):
        print("ready", flush=True)
        while True:
            time.sleep(1)
            yield (json.dumps({"log": "working"}) + "\n").encode()

client = Client(RemoteConfig("http://worker.invalid", lease_s=20, heartbeat_s=100))
def request(method, path, *args, **kwargs):
    if method == "DELETE":
        marker.write_text(path)
        return Reply()
    return Reply()
client._req = request
signal.signal(signal.SIGTERM, lambda *args: (_ for _ in ()).throw(KeyboardInterrupt()))
try:
    client.run({"job": job, "lease_s": 20}, lambda line: None)
except KeyboardInterrupt:
    pass
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).parents[1] / "src")
    child = subprocess.Popen([sys.executable, "-c", code, str(marker)], stdout=subprocess.PIPE, text=True, env=env)
    assert child.stdout is not None and child.stdout.readline().strip() == "ready"
    child.send_signal(signal.SIGTERM)
    assert child.wait(timeout=10) == 0
    assert marker.read_text() == "/v1/jobs/" + "a" * 32
