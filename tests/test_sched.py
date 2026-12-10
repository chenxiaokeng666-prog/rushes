"""The DAG executor (rushes.sched, ADR 0020): properties on random graphs, then the pipeline's use of it."""

import json
import threading
import time

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from rushes.events import Events, check_sequence
from rushes.sched import Executor, Placement, derive_deps, descendants, overlap, topo_order

# ------------------------------------------------------------------------------------------------- random graphs


@st.composite
def dags(draw, max_n: int = 9):
    """A random DAG over s0..sN (edges only from lower to higher index, so acyclic), as declarations: stage i makes
    f{i}, needs the files of its dependencies."""
    n = draw(st.integers(1, max_n))
    names = [f"s{i}" for i in range(n)]
    deps = {names[i]: set(draw(st.sets(st.sampled_from(names[:i]), max_size=3)) if i else set()) for i in range(n)}
    return names, deps


def _decls(deps):
    needs = {b: [f"work/{a}.json" for a in sorted(ds)] for b, ds in deps.items()}
    makes = {a: [f"work/{a}.json"] for a in deps}
    return needs, makes


@settings(max_examples=60, deadline=None)
@given(dags())
def test_derived_graph_and_order_respect_every_dependency(g):
    names, deps = g
    needs, makes = _decls(deps)
    derived = derive_deps(needs, makes)
    assert derived == deps
    order = topo_order(derived, names)
    pos = {n: i for i, n in enumerate(order)}
    assert sorted(order) == sorted(names)
    assert all(pos[a] < pos[b] for b, ds in derived.items() for a in ds)


def test_a_cycle_is_refused():
    with pytest.raises(ValueError, match="cycle"):
        topo_order({"a": {"b"}, "b": {"a"}})


def test_glob_overlap():
    assert overlap("work/overlays/*.json", "work/overlays/camoverlay.json")
    assert overlap("work/matte/**", "work/matte/**")
    assert not overlap("work/mezz/**", "work/mezz.json")
    assert not overlap("work/short*.wav", "work/mix.wav")


class Recorder:
    """A fake stage runner: records start/stop times and which files exist when a stage starts."""

    def __init__(self, deps, fail=(), lanes=None, mem=None, sleep=0.004):
        self.deps, self.fail, self.sleep = deps, set(fail), sleep
        self.lanes, self.mem = lanes or {}, mem or {}
        self.made: set[str] = set()
        self.log: list[tuple[str, str]] = []
        self.lock = threading.Lock()
        self.running: dict[str, Placement] = {}
        self.peak_lane: dict[str, int] = {}
        self.peak_mem = 0.0
        self.violations: list[str] = []

    def place(self, n):
        return Placement(self.lanes.get(n, "cpu"), self.mem.get(n, 1.0))

    def run(self, n, pl):
        with self.lock:
            missing = [a for a in self.deps[n] if a not in self.made]
            if missing:
                self.violations.append(f"{n} started before {missing} existed")
            self.running[n] = pl
            self.log.append(("start", n))
            per = sum(1 for p in self.running.values() if p.lane == pl.lane)
            self.peak_lane[pl.lane] = max(self.peak_lane.get(pl.lane, 0), per)
            self.peak_mem = max(self.peak_mem, sum(p.mem_gb for p in self.running.values()))
        time.sleep(self.sleep)
        with self.lock:
            del self.running[n]
            self.log.append(("end", n))
            if n in self.fail:
                return False
            self.made.add(n)
        return True


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(dags(), st.integers(1, 3), st.data())
def test_executor_respects_deps_slots_and_memory(g, cpu_slots, data):
    names, deps = g
    lanes = {n: data.draw(st.sampled_from(["cpu", "gpu:vaapi", "remote:pc"])) for n in names}
    mem = {n: data.draw(st.sampled_from([0.5, 1.0, 3.0, 9.0])) for n in names}
    budget = 4.0
    rec = Recorder(deps, lanes=lanes, mem=mem)
    ex = Executor(
        names, deps, rec.place, rec.run, slots=lambda lane: cpu_slots if lane == "cpu" else 1, budget_gb=budget, poll_s=0.01
    )
    out = ex.run()
    assert out.ok and not rec.violations, rec.violations
    assert all(s == "done" for s in out.states.values())
    for lane, peak in rec.peak_lane.items():
        assert peak <= (cpu_slots if lane == "cpu" else 1), (lane, peak)
    # the budget holds, except a stage bigger than it, which runs alone
    assert rec.peak_mem <= max(budget, max(mem.values())) + 1e-9


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(dags(), st.data())
def test_a_failure_cancels_exactly_its_dependants(g, data):
    names, deps = g
    bad = data.draw(st.sampled_from(names))
    rec = Recorder(deps, fail=[bad])
    out = Executor(names, deps, rec.place, rec.run, slots=lambda lane: 3, poll_s=0.01).run()
    assert not out.ok and out.failed == bad
    down = descendants(deps, bad)
    for n in names:
        if n == bad:
            assert out.states[n] == "failed"
        elif n in down:
            assert out.states[n] == "cancelled", n
        else:
            assert out.states[n] == "done", n  # independent stages still finish


def test_independent_stages_overlap():
    deps = {"ingest": set(), "analyze": {"ingest"}, "transcribe": {"ingest"}, "cut": {"transcribe"}}
    rec = Recorder(deps, sleep=0.15)
    Executor(list(deps), deps, rec.place, rec.run, slots=lambda lane: 2, poll_s=0.01).run()
    i = rec.log.index(("start", "analyze"))
    j = rec.log.index(("start", "transcribe"))
    assert max(i, j) < min(rec.log.index(("end", "analyze")), rec.log.index(("end", "transcribe")))


def test_serial_mode_keeps_the_order_and_stops_at_the_first_failure():
    deps = {"a": set(), "b": set(), "c": {"a"}, "d": set()}
    rec = Recorder(deps, fail=["b"])
    out = Executor(list(deps), deps, rec.place, rec.run, serial=True).run()
    assert [n for k, n in rec.log if k == "start"] == ["a", "b"]
    assert out.failed == "b" and out.states["c"] == "pending" and out.states["d"] == "pending"


def test_a_big_stage_runs_alone_and_waits_say_why():
    deps = {"a": set(), "b": set()}
    said = []
    rec = Recorder(deps, mem={"a": 10.0, "b": 1.0}, sleep=0.05)
    Executor(
        list(deps),
        deps,
        rec.place,
        rec.run,
        slots=lambda lane: 4,
        budget_gb=4.0,
        on_state=lambda n, s, pl, w: said.append((n, s, tuple(w))),
        poll_s=0.01,
    ).run()
    assert rec.peak_mem == 10.0
    assert ("b", "waiting", ("memory",)) in said


def test_waiting_names_the_missing_inputs():
    deps = {"a": set(), "b": {"a"}}
    said = []
    rec = Recorder(deps, sleep=0.05)
    Executor(
        list(deps),
        deps,
        rec.place,
        rec.run,
        on_state=lambda n, s, pl, w: said.append((n, s, tuple(w))),
        missing=lambda n, w: [f"work/{x}.json" for x in sorted(w)],
        poll_s=0.01,
    ).run()
    assert ("b", "waiting", ("work/a.json",)) in said


# ------------------------------------------------------------------------------------------------- events


def test_interleaved_dag_events_are_well_formed(tmp_path):
    ev = Events(work_file=False)
    lines = []

    class Sink:
        def write(self, s):
            lines.append(json.loads(s))

        def flush(self):
            pass

    ev.sinks.append(Sink())
    deps = {"ingest": [], "analyze": ["ingest"], "transcribe": ["ingest"]}
    ev.start_run(tmp_path, list(deps), take="t", profile="p", mode="dag", deps=deps)
    ev.stage_start("ingest", "source", lane="cpu")
    ev.done("miss")
    ev.waiting("transcribe", ["slot:cpu"], lane="cpu")
    barrier = threading.Barrier(2)

    def stage(name):
        ev.stage_start(name, "source", lane="cpu")
        barrier.wait()
        ev.progress(fraction=0.5)
        barrier.wait()
        ev.done("miss")

    ts = [threading.Thread(target=stage, args=(n,)) for n in ("analyze", "transcribe")]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    ev.end_run(True, None)
    assert check_sequence(lines) == [], check_sequence(lines)
    prog = [e for e in lines if e["type"] == "progress"]
    assert {e["stage"] for e in prog} == {"analyze", "transcribe"} and all(e["lane"] == "cpu" for e in prog)
    assert [e for e in lines if e["type"] == "waiting"][0]["waits_on"] == ["slot:cpu"]


def test_check_sequence_catches_a_stage_started_before_its_dependency_ended(tmp_path):
    base = {"schema": "rushes.event/1", "t": 1.0, "run": "r"}
    evs = [
        {**base, "type": "run_start", "stage": None, "stages": ["a", "b"], "mode": "dag", "deps": {"b": ["a"]}},
        {**base, "type": "start", "stage": "a", "index": 0, "of": 2},
        {**base, "type": "start", "stage": "b", "index": 1, "of": 2},
        {**base, "type": "done", "stage": "a", "secs": 0.1, "cache": "miss"},
        {**base, "type": "done", "stage": "b", "secs": 0.1, "cache": "miss"},
        {**base, "type": "run_end", "stage": None, "ok": True, "failed": None, "secs": 0.2},
    ]
    for i, e in enumerate(evs):
        e["seq"] = i
    assert any("starts before ['a'] ended" in p for p in check_sequence(evs))


def test_cli_serial_flag_reaches_the_runner(tmp_path, monkeypatch):
    """`rushes run --serial` runs one stage at a time (ADR 0020); without it the profile decides (dag by default)."""
    from rushes import pipeline
    from rushes.cli import main

    seen = []
    monkeypatch.setattr(pipeline, "run", lambda ctx, *a, **kw: seen.append(pipeline.schedule_mode(ctx)) or True)
    take = tmp_path / "take"
    take.mkdir()
    (take / "take.mp4").write_bytes(b"\0")
    for extra in (["--serial"], []):
        main(["run", str(take), "--hardware", "cpu", "--out", str(tmp_path / "out"), "--json", *extra])
    assert seen == ["serial", "dag"]


def test_a_slow_placement_never_stalls_the_other_stages():
    """Review: placing a stage may probe a remote worker for minutes (RUSHES_REMOTE_PROBE_TIMEOUT); it happens outside
    the executor's lock, so an independent stage is admitted, runs and finishes meanwhile."""
    b_done = threading.Event()

    def place(n):
        if n == "a":
            assert b_done.wait(5), "b never ran while a was being placed"
        return Placement("cpu", 0.1)

    def run_one(n, pl):
        if n == "b":
            b_done.set()
        return True

    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", Executor(["a", "b"], {}, place, run_one, slots=lambda _: 2).run()))
    t.start()
    t.join(10)
    assert not t.is_alive() and out["r"].ok


def test_a_fallback_re_admits_the_stage_on_its_new_lane():
    """Review (#10): a stage placed on a worker that falls back to this CPU waits for a CPU slot (hardware.parallel = 1)
    instead of overlapping the stage already running there."""
    spans: dict[str, list[float]] = {}
    b_started = threading.Event()
    ex: Executor

    def place(n):
        return Placement("remote:pc", 0.25) if n == "a" else Placement("cpu", 1.0)

    def run_one(n, pl):
        if n == "a":
            assert b_started.wait(5)
            ex.relane("a", Placement("cpu", 1.0))  # the worker refused: the local CPU backend runs it
        else:
            b_started.set()
            time.sleep(0.3)
        spans[n] = [time.monotonic()]
        time.sleep(0.2)
        spans[n].append(time.monotonic())
        return True

    ex = Executor(["a", "b"], {}, place, run_one, slots=lambda lane: 1)
    assert ex.run().ok
    (a0, a1), (b0, b1) = spans["a"], spans["b"]
    assert a1 <= b0 or b1 <= a0, "the fallback overlapped the CPU stage"


def test_a_fallback_never_waits_on_its_own_claim():
    ex: Executor

    def run_one(n, pl):
        ex.relane(n, Placement("cpu", 5.0))  # bigger than what it held, alone: it may go on
        return True

    ex = Executor(["a"], {}, lambda n: Placement("remote:pc", 0.25), run_one, budget_gb=4.0)
    assert ex.run().ok


def test_an_interrupted_run_stops_its_threads_and_children_before_it_returns(tmp_path):
    """Review: Ctrl-C reaches only the main thread. The runner cancels (no new child process starts), kills every
    child a stage or placement thread started (ffmpeg included, not only plugins) and joins those threads before the
    run lock is released, so no stage of this run finishes after it."""
    import subprocess

    from rushes import procs
    from rushes.pipeline import stop_threads

    children = procs.Children()
    spawned = threading.Event()
    after: list[str] = []

    def run_one(n, pl):
        p = subprocess.Popen(["sleep", "30"])
        spawned.set()
        p.wait()
        time.sleep(0.2)
        after.append(n)  # the stage's own clean-up still runs, before the runner returns
        return True

    def missing(n, waiting_for):  # asked on every pass of the main loop while b waits for a
        if spawned.is_set():
            raise KeyboardInterrupt
        return sorted(waiting_for)

    ex = Executor(
        ["a", "b"],
        {"b": {"a"}},
        lambda n: Placement("cpu", 0.1),
        run_one,
        missing=missing,
        thread_init=children.bind,
        poll_s=0.05,
    )
    with pytest.raises(KeyboardInterrupt):
        try:
            ex.run()
        except KeyboardInterrupt:
            alive = stop_threads(ex, children, timeout=10)
            assert alive == []
            raise
    assert after == ["a"]
    assert all(p.poll() is not None for p in children.started)
    children.bind()  # a cancelled run starts no more processes from its threads
    try:
        with pytest.raises(OSError):
            subprocess.Popen(["true"])
    finally:
        procs.unbind()


def test_a_stage_that_ends_after_a_cancel_is_never_recorded_done(ctx_factory):
    """Review: a cancelled run's stage thread may still return from its work; it records "interrupted", emits no
    event and keeps nothing (no cache entry a later run would trust)."""
    import json

    from rushes import pipeline

    ctx = ctx_factory(**{"stages.skip": []})
    seen = []
    ctx.events.done = lambda *a, **k: seen.append(("done", a))  # type: ignore[method-assign]
    ctx.events.error = lambda *a, **k: seen.append(("error", a))  # type: ignore[method-assign]

    def fn(c):
        pipeline.cancel_run(c)  # the main thread cancels while the stage still works

    st = pipeline.Stage("late", fn, reads=[], inputs=[], outputs=[], summary="")
    assert not pipeline.run_stage(ctx, st)
    rec = json.loads((ctx.outdir / "state.json").read_text())["stages"]["late"]
    assert rec["status"] == "failed" and rec["kind"] == "interrupted" and rec.get("key") is None
    assert seen == []
    assert pipeline.cancelled(ctx.for_stage("late"))


def test_a_cpu_engine_stage_claims_its_engine_memory_not_a_notional_pool(ctx_factory, monkeypatch):
    """Proof finding (27-scheduler): thumbnails (one in-process engine, 1 GB) claimed mem x workers_for(...), the
    whole 16.8 GB budget under a 28 GB cgroup on a 24-CPU box, so sfx waited on "memory" for 36 s and render behind
    it. No engine runs a pool of that size (threads inside one process share the model): the claim is mem_gb."""
    import types

    from rushes import hardware, pipeline

    monkeypatch.setattr(pipeline.os, "cpu_count", lambda: 24)
    monkeypatch.setattr(hardware, "max_memory_gb", lambda v=0: 16.8)
    ctx = ctx_factory()
    bound = types.SimpleNamespace(engine=None, manifest=types.SimpleNamespace(mem_gb=1.0))
    pl = pipeline.backend_placement(ctx, bound, "cpu")
    assert pl.lane == "cpu" and pl.mem_gb == pytest.approx(1.0)


def test_mediapipe_memory_claim_scales_with_its_scheduler_share(ctx_factory):
    """MediaPipe owns one segmenter per inference worker, so its admitted claim grows with its CPU-token lease."""
    import types

    from rushes import pipeline

    ctx = ctx_factory()
    bound = types.SimpleNamespace(engine=None, manifest=types.SimpleNamespace(id="matte/mediapipe", mem_gb=1.0))
    base = pipeline.backend_placement(ctx, bound, "cpu")
    seen = []
    ex = Executor(
        ["matte"],
        {},
        lambda _: base,
        lambda _name, pl: seen.append(pl.mem_gb) or True,
        budget_threads=8,
    )
    assert ex.run().ok and seen == [pytest.approx(4.5)]


def test_the_cpu_lane_runs_several_stages_and_a_gpu_stage_beside_them_under_the_budget():
    """A 24-CPU box: four CPU slots (hardware.parallel = 0), 16.8 GB budget. thumbnails, sfx and two more CPU stages
    run at once, and render on gpu:vaapi starts as soon as its own dependency (sfx) is done, while thumbnails runs."""
    live: set[str] = set()
    peak: list[int] = []
    overlapped: list[str] = []
    lock = threading.Lock()

    def run_one(n, pl):
        with lock:
            live.add(n)
            peak.append(len(live))
            if n == "render" and "thumbnails" in live:
                overlapped.append(n)
        time.sleep(0.6 if n == "thumbnails" else 0.15)
        with lock:
            live.discard(n)
        return True

    place = {"thumbnails": Placement("cpu", 1.0), "sfx": Placement("cpu", 1.0), "a": Placement("cpu", 1.0),
             "b": Placement("cpu", 1.0), "render": Placement("gpu:vaapi", 2.0)}  # fmt: skip
    ex = Executor(list(place), {"render": {"sfx"}}, place.__getitem__, run_one, slots=lambda lane: 4 if lane == "cpu" else 1,
                  budget_gb=16.8, poll_s=0.02)  # fmt: skip
    assert ex.run().ok
    assert max(peak) >= 4 and overlapped == ["render"]


def test_the_run_lock_is_held_until_every_straggling_stage_thread_has_ended(ctx_factory, monkeypatch):
    """Re-review: a stage stuck in a long C call outlives stop()'s timeout. The run lock stays held until a reaper has
    joined it, so a second run cannot start in the folder while the first run's thread may still write there."""
    from rushes import pipeline
    from rushes.cache import RunLock
    from rushes.contract import RushesError

    ctx = ctx_factory()
    release = threading.Event()
    stuck = threading.Thread(target=release.wait, name="stage-stuck", daemon=True)
    stuck.start()

    def interrupted(c, *a):
        c._shared["stragglers"] = [stuck]
        raise KeyboardInterrupt

    monkeypatch.setattr(pipeline, "_run", interrupted)
    with pytest.raises(KeyboardInterrupt):
        pipeline.run(ctx)
    with pytest.raises(RushesError):  # still held: the stuck thread may yet write
        RunLock(ctx.outdir).__enter__()
    release.set()
    stuck.join(5)
    deadline = time.monotonic() + 5
    while True:
        try:
            with RunLock(ctx.outdir):
                break
        except RushesError:
            assert time.monotonic() < deadline, "the reaper never released the run lock"
            time.sleep(0.05)


def test_an_interruption_kills_only_this_runs_processes(tmp_path):
    """Re-review: another run's plugin in the same interpreter (rushes serve) survives this run's Ctrl-C."""
    import subprocess

    from rushes import procs
    from rushes.engines import subprocess_adapter as sa
    from rushes.pipeline import stop_threads

    other = subprocess.Popen(["sleep", "30"], start_new_session=True)
    with sa._LIVE_LOCK:
        sa._LIVE.add(other)
    try:
        ex = Executor(["a"], {}, lambda n: Placement("cpu", 0.1), lambda n, pl: True)
        assert ex.run().ok
        stop_threads(ex, procs.Children(), timeout=1)
        with pytest.raises(subprocess.TimeoutExpired):  # still alive (a kill is reaped within milliseconds)
            other.wait(0.5)
    finally:
        with sa._LIVE_LOCK:
            sa._LIVE.discard(other)
        other.kill()
        other.wait()
