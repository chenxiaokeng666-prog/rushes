"""rushes serve: run control (start, 409 when locked, cancel, pause / resume, rerun) and the events WebSocket."""

import json
import os
import sys
import time

import pytest

pytest.importorskip("starlette")

from rushes.cache import RunLock  # noqa: E402
from rushes.serve.runs import Run  # noqa: E402

from .conftest import has_ffmpeg  # noqa: E402
from .test_serve_api import AUTH, BASE, PORT, TOKEN, make_client  # noqa: E402, F401

WS = {**AUTH, "Host": f"127.0.0.1:{PORT}"}  # the test client sends Host: testserver on WebSockets

# A stand-in for `rushes`: emits run_start on the --events fd, then sleeps (or exits with the envelope).
FAKE = r"""
import json, os, sys, time
argv = sys.argv[1:]
fd = int(argv[argv.index("--events") + 1][3:]) if "--events" in argv else None
if fd is not None:
    os.write(fd, (json.dumps({"schema": "rushes.event/1", "type": "run_start", "seq": 0, "t": 0, "run": "fake-1", "stage": None}) + "\n").encode())
open(os.environ["FAKE_ARGV"], "w").write(json.dumps(argv))
time.sleep(float(os.environ.get("FAKE_SLEEP", "30")))
print(json.dumps({"rushes_json": 1, "command": "run", "ok": True, "data": {}, "error": None, "warnings": []}))
"""


@pytest.fixture
def fake(tmp_path, monkeypatch):
    script = tmp_path / "fake_rushes.py"
    script.write_text(FAKE)
    argv_file = tmp_path / "argv.json"
    monkeypatch.setenv("FAKE_ARGV", str(argv_file))

    def install(client):
        client.app.state.runs.prefix = [sys.executable, str(script)]
        return argv_file

    return install


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "root"
    (r / "take1").mkdir(parents=True)
    (r / "take1" / "take.mp4").write_bytes(b"\x00")
    return r


def _wait(c, run_id, pred, secs=20.0):
    t0 = time.time()
    while time.time() - t0 < secs:
        v = c.get(f"/api/runs/{run_id}", headers=AUTH).json()["data"]
        if pred(v):
            return v
        time.sleep(0.05)
    raise AssertionError(f"run {run_id} never reached the state: {v}")


def test_run_argv_and_finish(root, fake, monkeypatch):
    monkeypatch.setenv("FAKE_SLEEP", "0")
    c = make_client(root)
    argv_file = fake(c)
    body = {"profile": "talking-head", "from": "cut", "to": "captions", "set": ["cut.max_pause=0.6"], "no_signoff": True}
    r = c.post("/api/takes/take1/run", json=body, headers=AUTH)
    assert r.status_code == 202 and r.json()["command"] == "serve run"
    run = r.json()["data"]
    v = _wait(c, run["run_id"], lambda v: v["state"] == "done")
    assert v["exit_code"] == 0 and v["envelope"]["ok"] is True and v["events_run"] == "fake-1"
    argv = json.loads(argv_file.read_text())
    assert argv[:4] == ["run", str((root / "take1").resolve()), "--profile", "talking-head"]
    assert "--from" in argv and "--to" in argv and "--no-signoff" in argv and "--set=cut.max_pause=0.6" in argv
    assert argv[-2] == "--events" and argv[-3] == "--json"
    assert c.get("/api/runs", headers=AUTH).json()["data"][0]["run_id"] == run["run_id"]


def test_rerun_maps_to_force_only(root, fake, monkeypatch):
    monkeypatch.setenv("FAKE_SLEEP", "0")
    c = make_client(root)
    argv_file = fake(c)
    r = c.post("/api/takes/take1/rerun", json={"profile": "talking-head", "stage": "captions"}, headers=AUTH)
    assert r.status_code == 202
    _wait(c, r.json()["data"]["run_id"], lambda v: v["state"] == "done")
    argv = json.loads(argv_file.read_text())
    assert argv[argv.index("--only") + 1] == "captions" and "--force" in argv and "--from" not in argv


def test_run_409_when_locked(root, fake):
    c = make_client(root)
    fake(c)
    with RunLock(root / "take1" / "_rushes" / "talking-head"):
        r = c.post("/api/takes/take1/run", json={}, headers=AUTH)
    assert r.status_code == 409 and r.json()["error"]["kind"] == "locked" and r.json()["error"]["fix"]
    r = c.post("/api/takes/take1/run", json={}, headers=AUTH)
    assert r.status_code == 202
    r2 = c.post("/api/takes/take1/run", json={}, headers=AUTH)  # our own live run holds it
    assert r2.status_code == 409 and r2.json()["error"]["kind"] == "locked"
    c.post(f"/api/runs/{r.json()['data']['run_id']}/cancel", json={}, headers=AUTH)


@pytest.mark.skipif(not os.path.isdir("/proc"), reason="POSIX signals and /proc (Linux)")
def test_pause_resume_cancel(root, fake):
    import os

    c = make_client(root)
    fake(c)
    run = c.post("/api/takes/take1/run", json={}, headers=AUTH).json()["data"]
    rid, pid = run["run_id"], run["pid"]
    _wait(c, rid, lambda v: v["events_run"] == "fake-1")
    assert c.post(f"/api/runs/{rid}/pause", json={}, headers=AUTH).json()["data"]["state"] == "paused"

    def state():
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(") ")[1][0]

    t0 = time.time()
    while state() != "T" and time.time() - t0 < 5:  # the stop is delivered asynchronously
        time.sleep(0.02)
    assert state() == "T"
    assert c.post(f"/api/runs/{rid}/resume", json={}, headers=AUTH).json()["data"]["state"] == "running"
    c.post(f"/api/runs/{rid}/pause", json={}, headers=AUTH)
    # Control endpoints accept a genuinely empty POST as well as the JSON body used by the browser client.
    r = c.post(f"/api/runs/{rid}/cancel", headers=AUTH)  # a paused run is continued so it can take the SIGTERM
    assert r.status_code == 200 and r.json()["data"]["state"] == "cancelled"
    v = _wait(c, rid, lambda v: v["ended"] is not None)
    assert v["state"] == "cancelled" and v["exit_code"] != 0
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert c.post(f"/api/runs/{rid}/cancel", json={}, headers=AUTH).status_code == 409
    assert c.post(f"/api/runs/{rid}/pause", json={}, headers=AUTH).status_code == 409
    assert c.get("/api/runs/nope", headers=AUTH).status_code == 404


def test_cancel_route_accepts_a_bodyless_post(root, monkeypatch):
    """The guard accepts an empty control POST for both missing and real runs."""
    c = make_client(root)
    r = c.post("/api/runs/nope/cancel", headers=AUTH)
    assert r.status_code == 404 and r.json()["error"]["kind"] == "not_found"

    stub = Run("stub", "take1", "talking-head", root / "take1" / "_rushes" / "talking-head", [])
    c.app.state.runs._runs[stub.run_id] = stub

    def cancel(run):
        assert run is stub
        run.state = "cancelled"

    monkeypatch.setattr(c.app.state.runs, "cancel", cancel)
    r = c.post("/api/runs/stub/cancel", headers=AUTH)
    assert r.status_code == 200 and r.json()["data"]["state"] == "cancelled"


def test_cancel_kills_a_group_that_ignores_sigterm(root, tmp_path):
    script = tmp_path / "stubborn.py"
    script.write_text("import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\ntime.sleep(60)\n")
    c = make_client(root)
    runs = c.app.state.runs
    runs.prefix = [sys.executable, str(script)]
    run = runs.start("take1", "talking-head", root / "take1" / "_rushes" / "talking-head", ["run"])
    time.sleep(0.3)
    runs.cancel(run, grace_s=0.5)
    assert run.done.wait(10) and run.state == "cancelled" and run.exit_code == -9


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_real_run_over_api(sample_run):
    """A real `rushes run --to cut` through the API: events arrive on the pipe and in work/events.ndjson."""
    import shutil

    root = sample_run.take.parent
    shutil.move(str(sample_run.out), sample_run.take / "_rushes" / "talking-head")
    c = make_client(root)
    r = c.post("/api/takes/take/run", json={"to": "cut", "set": ["render.width=640", "render.height=360"]}, headers=AUTH)
    assert r.status_code == 202, r.text
    v = _wait(c, r.json()["data"]["run_id"], lambda v: v["state"] in ("done", "failed"), secs=120)
    assert v["state"] == "done", v["stderr_tail"]
    assert v["envelope"]["command"] == "run" and v["envelope"]["ok"] and v["last_event"]["type"] == "run_end"
    lines = (sample_run.take / "_rushes" / "talking-head" / "work" / "events.ndjson").read_text().splitlines()
    assert json.loads(lines[0])["run"] == v["events_run"]


# ------------------------------------------------------------------------------------------------ events WebSocket


def _ev(run, seq, type_="progress", stage="cut"):
    return json.dumps({"schema": "rushes.event/1", "type": type_, "seq": seq, "t": 0, "run": run, "stage": stage}) + "\n"


def test_ws_replays_then_follows_and_restarts(root):
    work = root / "take1" / "_rushes" / "talking-head" / "work"
    work.mkdir(parents=True)
    f = work / "events.ndjson"
    f.write_text(_ev("r1", 0, "run_start", None) + _ev("r1", 1, "start") + _ev("r1", 2))
    c = make_client(root)
    with c.websocket_connect("/api/events/take1?profile=talking-head", headers=WS) as ws:
        assert [json.loads(ws.receive_text())["seq"] for _ in range(3)] == [0, 1, 2]
        with open(f, "a") as h:
            h.write(_ev("r1", 3)[:20])  # a partial line is held back
            h.flush()
            time.sleep(0.4)
            h.write(_ev("r1", 3)[20:])
        assert json.loads(ws.receive_text())["seq"] == 3
        f.write_text(_ev("r2", 0, "run_start", None))  # a new run truncates the file
        m = json.loads(ws.receive_text())
        assert m["run"] == "r2" and m["seq"] == 0
        with open(f, "a") as h:
            h.write(_ev("r2", 1, "start"))
        assert json.loads(ws.receive_text())["seq"] == 1


def test_ws_waits_for_the_file(root):
    c = make_client(root)
    (root / "take1" / "_rushes" / "talking-head").mkdir(parents=True)
    with c.websocket_connect("/api/events/take1", headers=WS) as ws:
        time.sleep(0.3)
        work = root / "take1" / "_rushes" / "talking-head" / "work"
        work.mkdir()
        (work / "events.ndjson").write_text(_ev("r1", 0, "run_start", None))
        assert json.loads(ws.receive_text())["run"] == "r1"


def test_ws_needs_token_host_origin(root):
    from starlette.websockets import WebSocketDisconnect

    c = make_client(root)
    (root / "take1" / "_rushes" / "talking-head" / "work").mkdir(parents=True)
    for headers, url in (
        ({"Host": WS["Host"]}, "/api/events/take1"),
        ({**WS, "Origin": "http://evil.example"}, "/api/events/take1"),
        (AUTH, "/api/events/take1"),
        (WS, "/api/events/..%2F..%2Fetc"),
        (WS, "/api/events/take1?profile=../x"),
    ):
        with pytest.raises(WebSocketDisconnect):
            with c.websocket_connect(url, headers=headers) as ws:
                ws.receive_text()
    with c.websocket_connect(f"/api/events/take1?t={TOKEN}", headers={"Origin": BASE, "Host": WS["Host"]}) as ws:
        pass


def test_ws_forwards_unknown_event_types_verbatim(root):
    work = root / "take1" / "_rushes" / "talking-head" / "work"
    work.mkdir(parents=True)
    line = '{"schema":"rushes.event/1","type":"considering","seq":0,"run":"r","candidates":[1,2],"x":{"y":null}}'
    (work / "events.ndjson").write_text(line + "\n")
    with make_client(root).websocket_connect("/api/events/take1", headers=WS) as ws:
        assert ws.receive_text() == line


def test_draft_run_argv(root, fake, monkeypatch):
    from rushes.cli import build_parser
    from rushes.serve.spec import capabilities

    if not capabilities(build_parser())["draft"]:
        pytest.skip("R1 not in this build")
    monkeypatch.setenv("FAKE_SLEEP", "0")
    c = make_client(root)
    argv_file = fake(c)
    r = c.post("/api/takes/take1/run", json={"tier": "draft", "height": 720}, headers=AUTH)
    assert r.status_code == 202, r.text
    _wait(c, r.json()["data"]["run_id"], lambda v: v["state"] == "done")
    argv = json.loads(argv_file.read_text())
    assert argv[argv.index("--tier") + 1] == "draft" and argv[argv.index("--height") + 1] == "720" and "--events" not in argv


# ------------------------------------------------------------------------------------------------ fix round 1


def test_control_after_exit_never_signals(root, fake, monkeypatch):
    """Once the process has exited (even before it is reaped and the state flips), pause / resume / cancel refuse and
    send no signal: the pid and process group may belong to someone else by then."""
    monkeypatch.setenv("FAKE_SLEEP", "0")
    c = make_client(root)
    fake(c)
    rid = c.post("/api/takes/take1/run", json={}, headers=AUTH).json()["data"]["run_id"]
    _wait(c, rid, lambda v: v["state"] == "done")
    run = c.app.state.runs.get(rid)
    sent = []
    monkeypatch.setattr("os.killpg", lambda pgid, sig: sent.append(sig))
    for action in ("pause", "resume", "cancel"):
        r = c.post(f"/api/runs/{rid}/{action}", json={}, headers=AUTH)
        assert r.status_code == 409 and r.json()["error"]["kind"] == "locked", action
    run.state = "running"  # the window the review found: exited, not yet marked done
    assert run.exited
    assert c.post(f"/api/runs/{rid}/pause", json={}, headers=AUTH).status_code == 409
    assert sent == [] and run.state == "running"


def test_ended_runs_are_pruned_and_logs_closed(root, fake, monkeypatch):
    import rushes.serve.runs as R

    monkeypatch.setattr(R, "KEEP_ENDED", 2)
    monkeypatch.setenv("FAKE_SLEEP", "0")
    c = make_client(root)
    fake(c)
    runs, ids = c.app.state.runs, []
    for _ in range(4):
        rid = c.post("/api/takes/take1/run", json={}, headers=AUTH).json()["data"]["run_id"]
        _wait(c, rid, lambda v: v["state"] == "done")
        ids.append(rid)
    first = ids[0]
    kept = [r["run_id"] for r in c.get("/api/runs", headers=AUTH).json()["data"]]
    assert first not in kept and ids[-1] in kept and len(kept) <= 3
    assert runs.get(first) is None


def test_ws_connections_capped_per_take(root):
    from contextlib import ExitStack

    from starlette.websockets import WebSocketDisconnect

    import rushes.serve.app as A

    work = root / "take1" / "_rushes" / "talking-head" / "work"
    work.mkdir(parents=True)
    (work / "events.ndjson").write_text(_ev("r1", 0, "run_start", None))
    c = make_client(root)
    with ExitStack() as stack:
        for _ in range(A.WS_PER_TAKE):
            ws = stack.enter_context(c.websocket_connect("/api/events/take1", headers=WS))
            ws.receive_text()
        with pytest.raises(WebSocketDisconnect) as e:
            with c.websocket_connect("/api/events/take1", headers=WS) as ws:
                ws.receive_text()
        assert e.value.code == 1013
    with c.websocket_connect("/api/events/take1", headers=WS) as ws:  # freed when they close
        assert json.loads(ws.receive_text())["seq"] == 0


def test_ws_drops_a_runaway_line(root, monkeypatch):
    import rushes.serve.app as A

    monkeypatch.setattr(A, "WS_MAX_LINE", 1000)
    work = root / "take1" / "_rushes" / "talking-head" / "work"
    work.mkdir(parents=True)
    (work / "events.ndjson").write_text(_ev("r1", 0, "run_start", None) + "x" * 5000 + "\n" + _ev("r1", 1))
    with make_client(root).websocket_connect("/api/events/take1", headers=WS) as ws:
        assert [json.loads(ws.receive_text())["seq"] for _ in range(2)] == [0, 1]


# ------------------------------------------------------------------------------------------------ fix round 2

# The leader exits on SIGTERM; its child (same process group) ignores SIGTERM and lives on.
LEADER = r"""
import os, signal, sys, time
pid = os.fork()
if pid == 0:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    fd = os.open(os.devnull, os.O_RDWR)
    for i in (0, 1, 2):
        os.dup2(fd, i)
    time.sleep(60)
    os._exit(0)
open(os.environ["CHILD_PID"], "w").write(str(pid))
signal.signal(signal.SIGTERM, lambda *a: os._exit(1))
time.sleep(60)
"""


def _alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(") ")[1][0] != "Z"
    except (FileNotFoundError, ProcessLookupError):  # reaped between open and read
        return False


@pytest.mark.skipif(not os.path.isdir("/proc"), reason="POSIX process groups and /proc (Linux)")
def test_cancel_kills_children_that_outlive_the_leader(root, tmp_path, monkeypatch):
    script = tmp_path / "leader.py"
    script.write_text(LEADER)
    pid_file = tmp_path / "child.pid"
    monkeypatch.setenv("CHILD_PID", str(pid_file))
    c = make_client(root)
    runs = c.app.state.runs
    runs.prefix = [sys.executable, str(script)]
    run = runs.start("take1", "talking-head", root / "take1" / "_rushes" / "talking-head", ["run"])
    t0 = time.time()
    while not pid_file.exists() or not pid_file.read_text():
        assert time.time() - t0 < 10
        time.sleep(0.05)
    child = int(pid_file.read_text())
    runs.cancel(run, grace_s=30)  # the leader exits at once on SIGTERM; the kill timer would be far too late
    assert run.done.wait(10) and run.state == "cancelled"
    t0 = time.time()
    while _alive(child) and time.time() - t0 < 5:
        time.sleep(0.05)
    assert not _alive(child)


def test_shutdown_survives_a_failing_cancel(root, fake, monkeypatch):
    c = make_client(root)
    fake(c)
    runs = c.app.state.runs
    a = runs.start("take1", "talking-head", root / "take1" / "_rushes" / "talking-head", ["run"])
    (root / "take2").mkdir()
    b = runs.start("take2", "talking-head", root / "take2" / "_rushes" / "talking-head", ["run"])
    real = runs.cancel
    calls = []

    def flaky(run, grace_s=5.0):
        calls.append(run.run_id)
        if len(calls) == 1:
            raise OSError("boom")
        return real(run, grace_s=grace_s)

    monkeypatch.setattr(runs, "cancel", flaky)
    runs.shutdown()  # the first cancel raises; the other run is still cancelled
    assert len(calls) == 2
    other, failed = runs.get(calls[1]), runs.get(calls[0])
    assert other.done.wait(10) and other.state == "cancelled"
    real(failed, grace_s=0.5)
    assert failed.done.wait(10) and {a.run_id, b.run_id} == set(calls)


def test_pruned_run_view_is_safe(root, fake, monkeypatch):
    """A run record still held by a caller after pruning (its log closed) still renders its stderr tail."""
    import rushes.serve.runs as R

    monkeypatch.setattr(R, "KEEP_ENDED", 0)
    monkeypatch.setenv("FAKE_SLEEP", "0")
    c = make_client(root)
    fake(c)
    runs = c.app.state.runs
    first = runs.start("take1", "talking-head", root / "take1" / "_rushes" / "talking-head", ["run"])
    assert first.done.wait(10)
    second = runs.start("take1", "talking-head", root / "take1" / "_rushes" / "talking-head", ["run"])
    assert runs.get(first.run_id) is None and first.log.closed
    assert isinstance(first.view()["stderr_tail"], str)
    assert second.done.wait(10)


def test_ws_refused_without_a_run_folder_and_capped_globally(root, monkeypatch):
    from contextlib import ExitStack

    from starlette.websockets import WebSocketDisconnect

    import rushes.serve.app as A

    c = make_client(root)
    with pytest.raises(WebSocketDisconnect) as e:  # take1 has never run: no _rushes/talking-head
        with c.websocket_connect("/api/events/take1", headers=WS) as ws:
            ws.receive_text()
    assert e.value.code == 4404
    monkeypatch.setattr(A, "WS_TOTAL", 3)
    c = make_client(root)
    for i in range(4):
        take = root / f"t{i}"
        (take / "_rushes" / "talking-head" / "work").mkdir(parents=True)
        (take / "_rushes" / "talking-head" / "work" / "events.ndjson").write_text(_ev("r", 0, "run_start", None))
    with ExitStack() as stack:
        for i in range(3):
            ws = stack.enter_context(c.websocket_connect(f"/api/events/t{i}", headers=WS))
            ws.receive_text()
        with pytest.raises(WebSocketDisconnect) as e:
            with c.websocket_connect("/api/events/t3", headers=WS) as ws:
                ws.receive_text()
        assert e.value.code == 1013


def test_signoff_field_turns_the_render_gate_on(root, fake, monkeypatch):
    """Hands-on mode: `signoff: true` asks for review.signoff without opening the set allowlist to a gate key."""
    monkeypatch.setenv("FAKE_SLEEP", "0")
    c = make_client(root)
    argv_file = fake(c)
    r = c.post("/api/takes/take1/run", json={"signoff": True}, headers=AUTH)
    assert r.status_code == 202, r.text
    _wait(c, r.json()["data"]["run_id"], lambda v: v["state"] == "done")
    assert "--set=review.signoff=true" in json.loads(argv_file.read_text())
    r = c.post("/api/takes/take1/rerun", json={"stage": "cut", "signoff": True}, headers=AUTH)
    assert r.status_code == 202, r.text
    _wait(c, r.json()["data"]["run_id"], lambda v: v["state"] == "done")
    assert "--set=review.signoff=true" in json.loads(argv_file.read_text())
    for body in (
        {"signoff": False},
        {"signoff": None},
        {"signoff": "true"},
        {"signoff": 1},
        {"signoff": True, "no_signoff": True},
    ):
        r = c.post("/api/takes/take1/run", json=body, headers=AUTH)
        assert r.status_code == 400, body
    assert c.post("/api/takes/take1/run", json={"set": ["review.signoff=true"]}, headers=AUTH).status_code == 400
