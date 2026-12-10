"""A busy remote worker: wait, fall back loudly or fail, per ``hardware.remote_busy`` (task K2, docs/remote-workers.md).

The worker sits behind a fake GPU gate that answers 503 ``pc_busy`` (``Retry-After``, ``retry_after``) while a fake
clock is before ``busy_until``, then forwards to a real `rushes.worker.Worker`. Time is injected (``remote._clock`` /
``remote._sleep``): no test sleeps for real.
"""

from __future__ import annotations

import io
import json
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from rushes.engines import EngineCtx, EngineError, Port, select
from rushes.engines import remote as rm
from rushes.engines.ports import PORTS
from rushes.worker import Worker, make_server

TOKEN = "test-token-0123456789"


# ---------------------------------------------------------------------------------------------- an engine with frames
@dataclass(frozen=True)
class FramesReq:
    f0: int
    f1: int
    fps: float


@dataclass(frozen=True)
class FramesRes:
    frames: int
    backend: str


PORT = PORTS.get("busytest") or Port("busytest", core=False)

if "busytest/frames" not in PORT.engines():

    @PORT.engine("busytest/frames", licence="MIT", backends=("cuda", "cpu"), params={}, version="1")
    def frames_engine(req: FramesReq, ctx: EngineCtx) -> FramesRes:
        return FramesRes(frames=req.f1 - req.f0, backend=ctx.backend)

    @frames_engine.prober
    def _probe(backend: str) -> bool:
        # this machine has no GPU (the fallback goes to cpu); the worker (its server threads) has CUDA
        return backend == "cpu" or threading.current_thread() is not threading.main_thread()

    @PORT.engine(
        "busytest/auto",
        licence="MIT",
        backends=("cuda", "cpu"),
        params={"model": {"type": "string", "enum": ["auto", "small", "big"], "default": "auto"}},
        version="1",
    )
    def auto_engine(req: FramesReq, ctx: EngineCtx) -> FramesRes:
        return FramesRes(frames=req.f1 - req.f0, backend=ctx.backend)

    @auto_engine.prober
    def _probe_auto(backend: str) -> bool:
        return backend == "cpu" or threading.current_thread() is not threading.main_thread()

    @auto_engine.resolver
    def _resolve_auto(params: dict, backend: str) -> tuple[dict, str]:
        from rushes import hardware

        if params.get("model", "auto") != "auto":
            return params, ""
        mem = hardware.gpu_vram_gb(backend) if backend != "cpu" else None
        model = "big" if mem is not None and mem >= 12 else "small"
        return {**params, "model": model}, f"auto: {mem} GB -> {model}"


ENGINE = PORT.engines()["busytest/frames"]
REQ = FramesReq(f0=0, f1=300, fps=30.0)  # 10 s of video


# ---------------------------------------------------------------------------------------------- fake time
class FakeTime:
    def __init__(self) -> None:
        self.t = 1000.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


@pytest.fixture
def ft(monkeypatch) -> FakeTime:
    f = FakeTime()
    monkeypatch.setattr(rm, "_clock", f.clock)
    monkeypatch.setattr(rm, "_sleep", f.sleep)
    return f


# ---------------------------------------------------------------------------------------------- a fake GPU gate
class Gate:
    """503 pc_busy for ``paths`` while ``ft.t < busy_until``; otherwise forwards to ``upstream``."""

    def __init__(
        self,
        upstream: str,
        ft: FakeTime,
        busy_until: float,
        *,
        paths=("/v1/run",),
        retry_after=300,
        how="both",
        queue=False,
        code=503,
    ):
        self.upstream, self.ft, self.busy_until, self.paths = upstream, ft, busy_until, paths
        self.retry_after, self.how, self.queue, self.code = retry_after, how, queue, code
        self.waits: list[str | None] = []  # X-GPU-Wait of every request to a gated path
        self.refused = 0
        gate = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a) -> None:
                pass

            def _any(self) -> None:
                path = self.path.split("?")[0]
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n) if n else None
                if path in gate.paths:
                    gate.waits.append(self.headers.get("X-GPU-Wait"))
                    hold = int(self.headers.get("X-GPU-Wait") or 0)
                    if gate.queue and gate.ft.t < gate.busy_until and gate.ft.t + hold >= gate.busy_until:
                        gate.ft.t = gate.busy_until  # queued: held until the GPU is free (fake time passes)
                    if gate.ft.t < gate.busy_until:
                        gate.refused += 1
                        doc = {"error": "pc_busy", "reason": "the owner is gaming"}
                        if gate.how in ("both", "body"):
                            doc["retry_after"] = gate.retry_after
                        out = json.dumps(doc).encode()
                        self.send_response(gate.code)
                        if gate.how in ("both", "header"):
                            self.send_header("Retry-After", str(gate.retry_after))
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(out)))
                        self.end_headers()
                        self.wfile.write(out)
                        return
                hdrs = {k: v for k, v in self.headers.items() if k.lower() in ("authorization", "content-type")}
                req = urllib.request.Request(gate.upstream + self.path, data=body, method=self.command, headers=hdrs)
                try:
                    with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310 - a local test server
                        code, ctype, data = r.status, r.headers.get("Content-Type", ""), r.read()
                except urllib.error.HTTPError as e:
                    code, ctype, data = e.code, e.headers.get("Content-Type", ""), e.read()
                self.send_response(code)
                self.send_header("Content-Type", ctype or "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(data)

            do_GET = do_POST = do_PUT = do_HEAD = do_DELETE = _any  # noqa: N815

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def setup(tmp_path, ft, monkeypatch):
    """``make(busy_until, **gate_kw) -> Gate``: a worker behind a gate, RUSHES_REMOTE_URL pointing at the gate."""
    stops = []

    def make(busy_until: float = 0.0, *, worker_busy=None, **kw) -> Gate:
        w = Worker(
            token=TOKEN,
            root=tmp_path / f"worker{len(stops)}",
            engines=["busytest/frames", "busytest/auto"],
            type_prefixes=("rushes.", "tests.", "test_remote_busy"),
            busy_check=worker_busy,
            device_memory=lambda b: 16.0,
        )
        server = make_server(w, "127.0.0.1", 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        g = Gate(f"http://127.0.0.1:{server.server_address[1]}", ft, ft.t + busy_until, **kw)
        g.worker = w
        stops.append((server, g))
        monkeypatch.setenv("RUSHES_REMOTE_URL", g.url)
        monkeypatch.setenv("RUSHES_REMOTE_TOKEN", TOKEN)
        return g

    yield make
    for server, g in stops:
        g.stop()
        server.shutdown()
        server.server_close()


def run_ctx(ctx_factory, stage: str = "busy", **values):
    """A ctx with an open run and stage on an in-memory event sink; returns (ctx, sink)."""
    from rushes.events import Events

    ctx = ctx_factory(**{"busytest.engine": "busytest/frames", **values})
    sink = io.StringIO()
    ctx.events = Events(sinks=[sink], throttle_s=0.0, work_file=False)
    ctx.events.start_run(ctx.outdir, [stage], take="take", profile="t")
    ctx.events.stage_start(stage)
    ctx.stage = stage
    return ctx, sink


def events_of(sink: io.StringIO) -> list[dict]:
    return [json.loads(x) for x in sink.getvalue().splitlines() if x.strip()]


# ---------------------------------------------------------------------------------------------- busy detection
@pytest.mark.parametrize("how", ["both", "header", "body"])
def test_http_503_busy_is_worker_busy_with_retry_after(setup, ft, how):
    g = setup(busy_until=600, how=how, retry_after=120)
    c = rm.Client(rm.RemoteConfig(url=g.url, token=TOKEN))
    with pytest.raises(rm.WorkerBusy) as e:
        c.run({"rushes_worker": 1}, lambda s: None)
    assert e.value.kind == "unavailable" and e.value.retry_after == 120 and "gaming" in e.value.reason


def test_503_without_busy_signal_is_plain_unavailable(tmp_path):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a) -> None:
            pass

        def do_POST(self) -> None:  # noqa: N802
            out = b'{"error": "disabled"}'
            self.send_response(503)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        c = rm.Client(rm.RemoteConfig(url=f"http://127.0.0.1:{s.server_address[1]}", token=TOKEN))
        with pytest.raises(EngineError) as e:
            c.run({"rushes_worker": 1}, lambda s: None)
        assert e.value.kind == "unavailable" and not isinstance(e.value, rm.WorkerBusy)
    finally:
        s.shutdown()
        s.server_close()


def test_inband_worker_busy_is_worker_busy(setup, ft, tmp_path):
    g = setup(worker_busy=lambda: "a game is running")
    eng = rm.RemoteEngine(ENGINE, rm.Client(rm.RemoteConfig(url=g.url, token=TOKEN)))
    d = tmp_path / "s"
    d.mkdir()
    with pytest.raises(rm.WorkerBusy) as e:
        eng.run(REQ, EngineCtx(backend="remote:cuda", scratch=d, params={}, log=lambda s: None))
    assert "a game is running" in e.value.reason and e.value.retry_after is None


# ---------------------------------------------------------------------------------------------- policy: wait
def test_default_policy_is_wait_1800(ctx_factory):
    from rushes.profiles import load

    p = rm.policy_from(load("base", None, None, None).get)
    assert p == rm.BusyPolicy(mode="wait", wait_max=1800.0)
    assert rm.policy_from(ctx_factory().p) == rm.BusyPolicy()  # a profile without the keys: the same defaults


def test_wait_retries_until_free_without_real_sleep(setup, ft, ctx_factory):
    g = setup(busy_until=600, retry_after=300)
    ctx, _ = run_ctx(ctx_factory)
    bound = select("busytest", ctx)
    assert bound.backends == ("remote:cuda", "cpu")
    res = bound.run(REQ, ctx)
    assert res.backend == "cuda" and res.frames == 300  # ran on the worker
    assert ft.sleeps == [300, 300]
    assert g.waits[0] == "1800" and g.waits[1] == "1500" and g.waits[2] == "1200"  # X-GPU-Wait: the seconds left
    assert not ctx.state["stages"]["busy"].get("fallbacks")
    assert not ctx.state["stages"]["busy"].get("notices")


def test_wait_without_retry_after_polls_every_minute(setup, ft, ctx_factory):
    setup(busy_until=100, how="none")
    ctx, _ = run_ctx(ctx_factory)
    assert select("busytest", ctx).run(REQ, ctx).backend == "cuda"
    assert ft.sleeps == [60, 60]


def test_wait_emits_progress_events(setup, ft, ctx_factory, monkeypatch):
    from rushes import events

    monkeypatch.setenv("RUSHES_VALIDATE_ARTIFACTS", "1")
    monkeypatch.setattr(events, "_clock", ft.clock)
    setup(busy_until=600, retry_after=300)
    ctx, sink = run_ctx(ctx_factory)
    select("busytest", ctx).run(REQ, ctx)
    prog = [e for e in events_of(sink) if e["type"] == "progress"]
    assert len(prog) == 2 and all(e["stage"] == "busy" for e in prog)
    assert "waiting for the remote worker" in prog[0]["message"] and "gaming" in prog[0]["message"]
    assert "300 s" in prog[0]["message"] and "1800 s" in prog[0]["message"]


def test_wait_budget_is_per_process_then_loud_fallback(setup, ft, ctx_factory, monkeypatch):
    logs: list[str] = []
    monkeypatch.setattr(rm, "log", logs.append)
    monkeypatch.setattr("rushes.engines.ports.log", logs.append)
    setup(busy_until=10_000, retry_after=300)
    ctx, sink = run_ctx(ctx_factory, **{"hardware.remote_wait_max": 700})
    res = select("busytest", ctx).run(REQ, ctx)
    assert res.backend == "cpu"
    assert ft.sleeps == [300, 300, 100]  # clamped to the budget left
    rec = ctx.state["stages"]["busy"]
    assert rec["fallbacks"] == [{"from": "remote:cuda", "to": "cpu", "kind": "unavailable"}]
    (n,) = rec["notices"]
    assert n["kind"] == "remote_busy" and n["policy"] == "wait" and n["waited_s"] == 700 and n["to"] == "cpu"
    assert any(x.startswith("WARNING") and "busy" in x for x in logs)
    # the budget is spent for this process: the next selection tries once and falls back at once
    ft.sleeps.clear()
    ctx2, _ = run_ctx(ctx_factory, **{"hardware.remote_wait_max": 700})
    assert select("busytest", ctx2).run(REQ, ctx2).backend == "cpu"
    assert ft.sleeps == []
    assert ctx2.state["stages"]["busy"]["notices"][0]["waited_s"] == 700


def test_health_busy_waits_then_selects_remote(setup, ft, ctx_factory):
    g = setup(busy_until=600, paths=("/v1/health", "/v1/run"), retry_after=300)
    ctx, _ = run_ctx(ctx_factory)
    bound = select("busytest", ctx)
    assert bound.backends == ("remote:cuda", "cpu")
    assert ft.sleeps == [300, 300] and g.waits[0] == "1800"
    assert bound.run(REQ, ctx).backend == "cuda"


def test_health_busy_after_budget_falls_back_with_notice(setup, ft, ctx_factory):
    g = setup(busy_until=10_000, paths=("/v1/health",), retry_after=300)
    ctx, _ = run_ctx(ctx_factory, **{"hardware.remote_wait_max": 300})
    bound = select("busytest", ctx)
    assert bound.backends == ("cpu",)
    assert bound.run(REQ, ctx).backend == "cpu"
    (n,) = ctx.state["stages"]["busy"]["notices"]
    assert n["kind"] == "remote_busy" and n["policy"] == "wait" and n["to"] == "cpu" and n["waited_s"] == 300
    asked = g.refused
    for _ in range(3):  # one health answer per process: kept, never asked again
        assert select("busytest", ctx).backends == ("cpu",)
    assert g.refused == asked


# ---------------------------------------------------------------------------------------------- policy: fallback
def test_fallback_policy_records_notice_and_estimate(setup, ft, ctx_factory, monkeypatch):
    from rushes import bench, pipeline

    monkeypatch.setitem(bench.BUDGETS, "busytest/frames", {"cpu": 15.0, "igpu": 4.0, "dgpu": 1.5})
    logs: list[str] = []
    monkeypatch.setattr(rm, "log", logs.append)
    setup(busy_until=10_000)
    ctx = ctx_factory(**{"busytest.engine": "busytest/frames", "hardware.remote_busy": "fallback", "stages.skip": []})

    def fn(c):
        c.engines.select("busytest").run(REQ, c)

    st = pipeline.Stage("busy", fn, reads=["busytest"], inputs=[], outputs=[], summary="")
    assert pipeline.run_stage(ctx, st)
    assert ft.sleeps == []
    saved = json.loads((ctx.outdir / "state.json").read_text())
    (n,) = saved["stages"]["busy"]["notices"]
    assert n["policy"] == "fallback" and n["from"] == "remote:cuda" and n["to"] == "cpu" and n["waited_s"] == 0
    assert n["frames"] == 300 and n["estimate_s"] == 150.0  # 10 s at the cpu budget, 15x real time
    assert "gaming" in n["reason"] and "2.5 min" in n["message"]
    assert any(x.startswith("WARNING") and "2.5 min" in x for x in logs)


def test_estimate_without_budget_or_frames():
    assert rm.cpu_estimate_s("busytest/none", "cpu", 10.0) is None
    assert rm.cpu_estimate_s("matte/birefnet", "cpu", 10.0) == 150.0
    assert rm.cpu_estimate_s("matte/birefnet", "cuda", 10.0) == 15.0
    assert rm.cpu_estimate_s("matte/birefnet", "cpu", None) is None


def test_qa_lists_engine_notices(setup, ft, ctx_factory):
    from types import SimpleNamespace

    from rushes import pipeline
    from rushes.stages import qa

    setup(busy_until=10_000)
    ctx = ctx_factory(**{"busytest.engine": "busytest/frames", "hardware.remote_busy": "fallback", "stages.skip": []})
    st = pipeline.Stage("busy", lambda c: c.engines.select("busytest").run(REQ, c), reads=[], inputs=[], outputs=[], summary="")
    assert pipeline.run_stage(ctx, st)
    r = SimpleNamespace(ctx=ctx, Q={}, notices=[], info={})
    qa.engine_notice_family(r)
    assert len(r.notices) == 1 and r.notices[0].startswith("busy: remote worker busy")
    assert r.info["engine_notices"][0]["stage"] == "busy" and r.info["engine_notices"][0]["kind"] == "remote_busy"


# ---------------------------------------------------------------------------------------------- policy: fail
def test_fail_policy_is_unavailable_without_fallback(setup, ft, ctx_factory):
    from rushes import pipeline

    setup(busy_until=10_000)
    ctx, sink = run_ctx(ctx_factory, stage="busy", **{"hardware.remote_busy": "fail", "stages.skip": []})
    ctx.events.done("miss")  # run_stage opens the stage itself
    ctx.stage = None
    st = pipeline.Stage("busy", lambda c: c.engines.select("busytest").run(REQ, c), reads=[], inputs=[], outputs=[], summary="")
    assert pipeline.run_stage(ctx, st) is False
    saved = json.loads((ctx.outdir / "state.json").read_text())["stages"]["busy"]
    assert saved["status"] == "failed" and saved["kind"] == "engine_unavailable"
    assert "hardware.remote_busy" in saved["fix"] and not saved.get("fallbacks")
    err = [e for e in events_of(sink) if e["type"] == "error"][-1]
    assert err["kind"] == "engine_unavailable" and "hardware.remote_busy" in err["fix"] and "busy" in err["message"]
    assert ft.sleeps == []


def test_fail_policy_error_envelope(setup, ft, ctx_factory):
    setup(busy_until=10_000)
    ctx, _ = run_ctx(ctx_factory, **{"hardware.remote_busy": "fail"})
    bound = select("busytest", ctx)
    with pytest.raises(EngineError) as e:
        bound.run(REQ, ctx)
    d = e.value.as_dict()
    assert d["kind"] == "engine_unavailable" and "remote worker busy" in d["message"]
    assert 'hardware.remote_busy = "wait"' in d["fix"] and bound.backend == "remote:cuda"


def test_fail_policy_on_health_busy_fails_selection(setup, ft, ctx_factory):
    setup(busy_until=10_000, paths=("/v1/health",))
    ctx, _ = run_ctx(ctx_factory, **{"hardware.remote_busy": "fail"})
    for _ in range(2):  # the kept answer fails every selection the same way
        with pytest.raises(EngineError) as e:
            select("busytest", ctx)
        assert e.value.kind == "unavailable" and e.value.fallback is False and "hardware.remote_busy" in e.value.fix


# ---------------------------------------------------------------------------------------------- keys and the profile
def _key_stage(engine: str = "busytest"):
    from rushes import pipeline

    return pipeline.Stage(
        "busy",
        lambda c: None,
        reads=["busytest", "hardware.remote", "hardware.accel"],
        inputs=[],
        outputs=[],
        summary="",
        engine=engine,
    )


POLICIES = (("wait", 1800), ("fallback", 1800), ("fail", 0), ("wait", 60))


@pytest.mark.parametrize("engine_id", ["busytest/frames", "busytest/auto"])
def test_policy_keys_do_not_change_stage_keys(setup, ft, ctx_factory, engine_id):
    """Free or busy worker, every policy: one key, computed without waiting (the busy worker's last health answer,
    kept in the cache folder, stands in for its health: busytest/auto still resolves "big" for its 16 GB)."""
    from rushes import pipeline

    g = setup(paths=("/v1/health", "/v1/run"))
    keys = set()
    for busy in (False, True):
        if busy:
            g.busy_until = ft.t + 10_000
            rm.reset_clients()  # a new process: the worker is busy from its first health check on
        for mode, wait in POLICIES:
            vals = {"busytest.engine": engine_id, "hardware.remote_busy": mode, "hardware.remote_wait_max": wait}
            keys.add(pipeline.cache_key(ctx_factory(**vals), _key_stage()))
    assert len(keys) == 1 and ft.sleeps == []
    assert next(iter(keys)) != pipeline.cache_key(
        ctx_factory(**{"busytest.engine": engine_id, "hardware.remote": "off"}), _key_stage()
    )


def test_busy_key_without_a_known_health_keeps_the_gpu_class(setup, ft, ctx_factory):
    """No earlier health answer (a fresh cache): the busy worker still counts as a gpu backend in the key."""
    from rushes import pipeline

    g = setup(paths=("/v1/health", "/v1/run"))
    free = pipeline.cache_key(ctx_factory(**{"busytest.engine": "busytest/frames"}), _key_stage())
    for f in rm.known_health_dir().glob("*.json"):
        f.unlink()
    rm.reset_clients()
    g.busy_until = ft.t + 10_000
    busy = pipeline.cache_key(ctx_factory(**{"busytest.engine": "busytest/frames"}), _key_stage())
    assert busy == free and ft.sleeps == []


@pytest.mark.parametrize("mode", ["wait", "fallback", "fail"])
def test_cached_rerun_with_a_busy_worker_is_a_hit_without_waiting(setup, ft, ctx_factory, mode):
    from rushes import pipeline

    g = setup(paths=("/v1/health", "/v1/run"))
    ran: list[str] = []

    def fn(c):
        ran.append(c.engines.select("busytest").run(REQ, c).backend)
        (c.outdir / "work").mkdir(parents=True, exist_ok=True)
        (c.outdir / "work" / "busy.txt").write_text("x")

    st = pipeline.Stage("busy", fn, reads=["busytest"], inputs=[], outputs=["work/busy.txt"], summary="", engine="busytest")
    vals = {"busytest.engine": "busytest/frames", "hardware.remote_busy": mode, "stages.skip": []}
    ctx = ctx_factory(**vals)
    assert pipeline.run_stage(ctx, st) and ran == ["cuda"]
    g.busy_until = ft.t + 10_000
    rm.reset_clients()
    ctx = ctx_factory(**vals)
    assert pipeline.run_stage(ctx, st)
    assert ran == ["cuda"] and ft.sleeps == []  # a cache hit: nothing ran, nothing waited


# ---------------------------------------------------------------------------------------------- the kept health answer
def _known_files() -> list[Path]:
    return sorted(rm.known_health_dir().glob("*.json"))


def _keep_one(setup, ft) -> tuple[Gate, Path]:
    g = setup(paths=("/v1/health", "/v1/run"))
    rm.Client(rm.RemoteConfig(url=g.url, token=TOKEN)).health()
    (f,) = _known_files()
    return g, f


def test_kept_health_file_is_private_and_stamped(setup, ft):
    import stat

    _, f = _keep_one(setup, ft)
    doc = json.loads(f.read_text())
    assert stat.S_IMODE(f.stat().st_mode) == 0o600
    assert isinstance(doc["saved_at"], float) and doc["engines"]["busytest/auto"]["version"] == "1"
    assert TOKEN not in f.read_text()
    assert [p.name for p in f.parent.iterdir()] == [f.name]  # no temp file left behind


@pytest.mark.parametrize(
    "doc",
    [
        "not json",
        '["a list"]',
        '{"rushes_worker": 2, "engines": ["busytest/auto"], "device_memory_gb": {}, "machine": "x", "saved_at": 1}',
        '{"rushes_worker": 2, "engines": {}, "device_memory_gb": [16], "machine": "x", "saved_at": 1}',
        '{"rushes_worker": 2, "engines": {}, "device_memory_gb": {}, "machine": 5, "saved_at": 1}',
        '{"rushes_worker": 2, "engines": {}, "device_memory_gb": {}, "machine": "x"}',
        '{"rushes_worker": 1, "engines": {}, "device_memory_gb": {}, "machine": "x", "saved_at": 1}',  # old protocol
    ],
)
def test_a_bad_kept_health_file_is_ignored(setup, ft, monkeypatch, doc):
    monkeypatch.setattr(rm, "_wall", lambda: 100.0)
    g, f = _keep_one(setup, ft)
    f.write_text(doc)
    assert rm.Client(rm.RemoteConfig(url=g.url, token=TOKEN)).known() is None


def test_a_kept_health_answer_older_than_30_days_is_ignored(setup, ft, monkeypatch):
    monkeypatch.setattr(rm, "_wall", lambda: 1_000_000.0)
    g, _ = _keep_one(setup, ft)
    fresh = rm.Client(rm.RemoteConfig(url=g.url, token=TOKEN))
    monkeypatch.setattr(rm, "_wall", lambda: 1_000_000.0 + 29 * 86400)
    assert fresh.known() is not None
    monkeypatch.setattr(rm, "_wall", lambda: 1_000_000.0 + 31 * 86400)
    assert rm.Client(rm.RemoteConfig(url=g.url, token=TOKEN)).known() is None


def test_remember_cleans_up_its_temp_file_on_error(setup, ft, monkeypatch):
    import os

    g = setup()
    c = rm.Client(rm.RemoteConfig(url=g.url, token=TOKEN))

    def broken(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", broken)
    c.health()  # never fails over the kept copy
    assert list(rm.known_health_dir().iterdir()) == []


def test_gpu_swapped_while_busy_is_wrong_but_consistent_and_loud(setup, ft, ctx_factory, monkeypatch):
    """The worker's GPU went from 16 to 8 GB while it was busy. Until it answers again, keys still see the kept 16 GB
    answer: the same key as before (consistent, though the model it names no longer fits); a stage that runs meanwhile
    falls back loudly with a notice. Once the worker answers, the key follows the new GPU."""
    from rushes import pipeline

    logs: list[str] = []
    monkeypatch.setattr(rm, "log", logs.append)
    g = setup(paths=("/v1/health", "/v1/run"))
    vals = {"busytest.engine": "busytest/auto", "hardware.remote_busy": "fallback", "stages.skip": []}
    k16 = pipeline.cache_key(ctx_factory(**vals), _key_stage())
    g.worker.device_memory, g.worker._probed = (lambda b: 8.0), None  # the GPU is swapped
    g.busy_until = ft.t + 10_000
    rm.reset_clients()
    ctx = ctx_factory(**vals)
    assert pipeline.cache_key(ctx, _key_stage()) == k16  # stale but stable: no surprise re-run while busy
    st = pipeline.Stage("busy", lambda c: c.engines.select("busytest").run(REQ, c), reads=[], inputs=[], outputs=[], summary="")
    assert pipeline.run_stage(ctx, st)
    saved = json.loads((ctx.outdir / "state.json").read_text())["stages"]["busy"]
    assert saved["notices"][0]["kind"] == "remote_busy" and saved["notices"][0]["to"] == "cpu"
    assert any(x.startswith("WARNING") for x in logs)
    g.busy_until = ft.t  # free again: a new process sees the 8 GB GPU
    rm.reset_clients()
    assert pipeline.cache_key(ctx_factory(**vals), _key_stage()) != k16


# ---------------------------------------------------------------------------------------------- queue time, minors
def test_queue_time_at_a_gate_is_charged_to_the_budget(setup, ft, ctx_factory):
    """A gate that honours X-GPU-Wait holds the request until the GPU is free, then answers: that time counts."""
    g = setup(busy_until=500, queue=True)
    ctx, _ = run_ctx(ctx_factory)
    c = select("busytest", ctx)
    assert c.run(REQ, ctx).backend == "cuda"
    client = rm.shared_client(rm.config_from_env())
    assert client.waited == pytest.approx(500) and ft.sleeps == [] and g.waits == ["1800"]
    g.busy_until = ft.t + 1000
    ctx2, _ = run_ctx(ctx_factory)
    assert select("busytest", ctx2).run(REQ, ctx2).backend == "cuda"  # queued again, within the 1300 s left
    assert g.waits[-1] == "1300" and client.waited == pytest.approx(1500)


def test_429_busy_is_worker_busy(setup, ft):
    g = setup(busy_until=600, code=429, retry_after=30)
    c = rm.Client(rm.RemoteConfig(url=g.url, token=TOKEN))
    with pytest.raises(rm.WorkerBusy) as e:
        c.run({"rushes_worker": 1}, lambda s: None)
    assert e.value.retry_after == 30


@pytest.mark.parametrize("how", ["header", "body"])
def test_retry_after_zero_pauses_one_second(setup, ft, ctx_factory, how):
    setup(busy_until=2, how=how, retry_after=0)
    ctx, _ = run_ctx(ctx_factory)
    assert select("busytest", ctx).run(REQ, ctx).backend == "cuda"
    assert ft.sleeps == [1, 1]


def test_profile_rejects_unknown_remote_busy(ctx_factory):
    from rushes.contract import RushesError

    with pytest.raises(RushesError) as e:
        rm.policy_from(ctx_factory(**{"hardware.remote_busy": "maybe"}).p)
    assert e.value.kind == "profile_invalid"
    with pytest.raises(RushesError):
        rm.policy_from(ctx_factory(**{"hardware.remote_wait_max": -1}).p)


def test_schema_declares_the_policy_keys():
    schema = json.loads((Path(rm.__file__).parents[1] / "data" / "schema" / "profile.schema.json").read_text())
    hw = schema["properties"]["hardware"]["properties"]
    assert hw["remote_busy"]["enum"] == ["wait", "fallback", "fail"]
    assert hw["remote_wait_max"]["minimum"] == 0


# ---------------------------------------------------------------------------------------------- re-key after a fallback
def _busy_stage(ran: list[str]):
    from rushes import pipeline

    def fn(c):
        ran.append(c.engines.select("busytest").run(REQ, c).backend)
        (c.outdir / "work").mkdir(parents=True, exist_ok=True)
        (c.outdir / "work" / "busy.txt").write_text(ran[-1])

    return pipeline.Stage("busy", fn, reads=["busytest"], inputs=[], outputs=["work/busy.txt"], summary="", engine="busytest")


def test_a_busy_fallback_is_keyed_by_what_ran_then_rerun_on_the_free_worker(setup, ft, ctx_factory):
    """The worker is busy, so the stage falls back to the CPU: the stored key names the CPU run (not the remote one
    the planned key named), a re-run while the worker is still busy is a hit (no CPU re-run), and once the worker is
    free the planned key no longer stands for the stored result, so the stage runs again, on the worker."""
    from rushes import pipeline

    g = setup(paths=("/v1/health", "/v1/run"))
    ran: list[str] = []
    st = _busy_stage(ran)
    vals = {"busytest.engine": "busytest/frames", "hardware.remote_busy": "fallback", "stages.skip": []}
    planned = pipeline.cache_key(ctx_factory(**vals), st)  # the worker is free: what a run would use
    g.busy_until = ft.t + 10_000
    rm.reset_clients()
    ctx = ctx_factory(**vals)
    assert pipeline.run_stage(ctx, st) and ran == ["cpu"]
    rec = json.loads((ctx.outdir / "state.json").read_text())["stages"]["busy"]
    assert rec["planned_key"] == planned and rec["key"] != planned
    files = json.loads((ctx.outdir / "state.json").read_text())["files"]
    assert files["work/busy.txt"]["key"] == rec["key"]  # consumers see the key of what ran
    rm.reset_clients()
    assert pipeline.run_stage(ctx_factory(**vals), st) and ran == ["cpu"]  # still busy: a hit, no CPU re-run
    g.busy_until = ft.t
    rm.reset_clients()
    assert pipeline.run_stage(ctx_factory(**vals), st) and ran == ["cpu", "cuda"]
    rec = json.loads((ctx.outdir / "state.json").read_text())["stages"]["busy"]
    assert rec["key"] == planned and "planned_key" not in rec


def test_a_worker_only_engine_falls_back_to_another_engine_and_is_keyed_by_it(setup, ft, ctx_factory, monkeypatch):
    """CI2: an engine chosen only because the worker offers it; the worker is busy at run time, so selection takes the
    local engine after all. The stored key names that local engine, never the worker's."""
    from rushes import pipeline

    _worker_only_engines(monkeypatch)
    g = setup(paths=("/v1/health", "/v1/run"))
    ran: list[str] = []
    st = _busy_stage(ran)
    vals = {"busytest.engine": "auto", "hardware.remote_busy": "fallback", "stages.skip": []}
    assert select("busytest", ctx_factory(**vals)).manifest.id == "busytest/frames"  # free: the worker's engine
    g.busy_until = ft.t + 10_000
    rm.reset_clients()
    ctx = ctx_factory(**vals)
    assert pipeline.run_stage(ctx, st) and ran == ["local-cpu"]
    saved = json.loads((ctx.outdir / "state.json").read_text())["stages"]["busy"]
    assert saved["engines"][-1]["engine"] == "busytest/local"
    assert saved["key"] != saved["planned_key"] == pipeline.cache_key(ctx_factory(**vals), st)
    rm.reset_clients()
    assert pipeline.run_stage(ctx_factory(**vals), st) and ran == ["local-cpu"]  # still busy: a hit
    g.busy_until = ft.t
    rm.reset_clients()
    assert pipeline.run_stage(ctx_factory(**vals), st) and ran == ["local-cpu", "cuda"]  # free: the worker's engine


def _worker_only_engines(monkeypatch) -> None:
    """busytest/frames and busytest/auto run only on the worker (their local probes fail); busytest/local runs here."""
    worker_only = lambda b: threading.current_thread() is not threading.main_thread()  # noqa: E731
    for eid in ("busytest/frames", "busytest/auto"):
        monkeypatch.setattr(PORT.engines()[eid], "_probe", worker_only)
    if "busytest/local" not in PORT.engines():

        @PORT.engine("busytest/local", licence="MIT", backends=("cpu",), params={}, version="1")
        def local_engine(req: FramesReq, ctx: EngineCtx) -> FramesRes:
            return FramesRes(frames=req.f1 - req.f0, backend="local-cpu")


def test_worker_only_engine_refused_at_run_time_falls_back_to_the_local_engine(setup, ft, ctx_factory, monkeypatch):
    """Review round 1: health answers 200 (the gate only guards /v1/run), so selection keeps the worker-only engine
    with no local backend; the worker then refuses the job as busy. With remote_busy = fallback the stage must not
    fail: it runs the local choice and records the move."""
    from rushes import pipeline

    _worker_only_engines(monkeypatch)
    setup(busy_until=10_000, paths=("/v1/run",))
    ran: list[str] = []
    st = _busy_stage(ran)
    vals = {"busytest.engine": "auto", "hardware.remote_busy": "fallback", "stages.skip": []}
    ctx = ctx_factory(**vals)
    assert select("busytest", ctx).backends == ("remote:cuda",)
    assert pipeline.run_stage(ctx, st) and ran == ["local-cpu"]
    saved = json.loads((ctx.outdir / "state.json").read_text())["stages"]["busy"]
    assert saved["status"] == "done" and saved["engines"][-1]["engine"] == "busytest/local"
    assert any(f["to"] == "busytest/local:cpu" for f in saved["fallbacks"])
    n = next(n for n in saved["notices"] if n["kind"] == "remote_busy")
    assert n["to"] == "busytest/local on cpu"
    assert "running busytest/local on cpu instead" in n["message"] and "a local backend" not in n["message"]
    assert saved["key"] != saved["planned_key"]


def test_worker_only_engine_with_fail_policy_still_fails_cleanly(setup, ft, ctx_factory, monkeypatch):
    from rushes import pipeline

    _worker_only_engines(monkeypatch)
    setup(busy_until=10_000, paths=("/v1/run",))
    ran: list[str] = []
    vals = {"busytest.engine": "auto", "hardware.remote_busy": "fail", "stages.skip": []}
    ctx = ctx_factory(**vals)
    assert pipeline.run_stage(ctx, _busy_stage(ran)) is False and ran == []


def test_health_busy_flag_makes_a_rerun_a_hit(setup, ft, ctx_factory):
    """Review round 1: a real worker's --busy-cmd answers health 200 with "busy": "<reason>" and refuses /v1/run. The
    first run falls back to the CPU (keyed by what ran); later runs while it stays busy are cache hits."""
    from rushes import pipeline

    setup(worker_busy=lambda: "a game is running")
    ran: list[str] = []
    st = _busy_stage(ran)
    vals = {"busytest.engine": "busytest/frames", "hardware.remote_busy": "fallback", "stages.skip": []}
    for _ in range(3):
        rm.reset_clients()
        assert pipeline.run_stage(ctx_factory(**vals), st)
    assert ran == ["cpu"]


def test_run_only_gate_busy_makes_a_rerun_a_hit_until_the_busy_mark_expires(setup, ft, ctx_factory, monkeypatch):
    """Re-review: a gate that refuses only /v1/run (health is 200 and not busy). The refusal is kept next to the kept
    health answer until now + retry_after, so later runs see the worker as busy: 1 CPU run, then hits. Once the mark
    has expired and the worker is free, the stage runs again on the worker, and that success clears the mark."""
    from rushes import pipeline

    monkeypatch.setattr(rm, "_wall", lambda: 1_000_000.0 + ft.t)
    g = setup(busy_until=10_000, paths=("/v1/run",), retry_after=300)
    ran: list[str] = []
    st = _busy_stage(ran)
    vals = {"busytest.engine": "busytest/frames", "hardware.remote_busy": "fallback", "stages.skip": []}
    for _ in range(3):
        rm.reset_clients()
        assert pipeline.run_stage(ctx_factory(**vals), st)
    assert ran == ["cpu"]
    assert len(list(rm.known_health_dir().glob("*.busy"))) == 1
    g.busy_until = ft.t
    ft.t += 301
    rm.reset_clients()
    ctx = ctx_factory(**vals)
    assert pipeline.run_stage(ctx, st) and ran == ["cpu", "cuda"]
    rec = json.loads((ctx.outdir / "state.json").read_text())["stages"]["busy"]
    assert "planned_key" not in rec
    assert list(rm.known_health_dir().glob("*.busy")) == []


@pytest.mark.parametrize(("retry_after", "kept"), [(None, 300.0), (120.0, 120.0), (100_000.0, 3600.0)])
def test_busy_mark_lasts_retry_after_with_a_default_and_a_cap(setup, ft, monkeypatch, retry_after, kept):
    monkeypatch.setattr(rm, "_wall", lambda: 1_000_000.0 + ft.t)
    g = setup()
    c = rm.Client(rm.RemoteConfig(url=g.url, token=TOKEN))
    c.mark_busy(rm.WorkerBusy("the owner is gaming", retry_after))
    fresh = rm.Client(rm.RemoteConfig(url=g.url, token=TOKEN))  # another process: reads the file
    assert fresh.busy_reason() == "the owner is gaming"
    ft.t += kept - 1
    assert rm.Client(rm.RemoteConfig(url=g.url, token=TOKEN)).busy_reason() == "the owner is gaming"
    ft.t += 2
    assert rm.Client(rm.RemoteConfig(url=g.url, token=TOKEN)).busy_reason() == ""
