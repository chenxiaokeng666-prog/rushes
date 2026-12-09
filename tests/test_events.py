"""The progress event stream (rushes.event/1): emitter, schema, runner sequences, CLI framing and the sample take."""

import io
import json
import os

import pytest

from rushes.contract import ERROR_KINDS, RushesError
from rushes.events import SCHEMA_ID, Events, check_sequence, load_schema, open_target, validate


def _lines(buf: io.StringIO) -> list[dict]:
    return [json.loads(x) for x in buf.getvalue().splitlines() if x.strip()]


def _run_events(tmp_path, throttle: float = 0.0) -> tuple[Events, io.StringIO]:
    buf = io.StringIO()
    ev = Events(sinks=[buf], throttle_s=throttle)
    ev.start_run(tmp_path, ["ingest", "render", "qa"], take=str(tmp_path / "take"), profile="t")
    return ev, buf


# ------------------------------------------------------------------------------------------------ schema and emitter


def test_every_event_type_validates(tmp_path):
    ev, buf = _run_events(tmp_path)
    ev.stage_start("ingest", "source")
    ev.done("hit")
    ev.stage_start("render", "picture")
    ev.progress(piece=0, pieces=4, frames=30)
    ev.preview(tmp_path / "out" / "contact.jpg")
    ev.done("miss")
    ev.stage_start("qa", "gate")
    ev.gate("frame_count", True)
    ev.gate("vmaf", False, warn_only=True)
    ev.error("gate_failed", "QA gates failed", fix="read out/qa.json")
    ev.end_run(False, "qa")
    got = _lines(buf)
    assert [e["type"] for e in got] == [
        "run_start", "start", "done", "start", "progress", "preview", "done", "start", "gate", "gate", "error", "run_end",
    ]  # fmt: skip
    for e in got:
        validate(e)
        assert e["schema"] == SCHEMA_ID and e["run"] == got[0]["run"]
    assert [e["seq"] for e in got] == list(range(len(got)))
    assert got[5]["path"] == "out/contact.jpg" and got[5]["kind"] == "image"  # relative to the run folder
    assert check_sequence(got) == []


@pytest.mark.parametrize(
    "bad",
    [
        {"type": "nope"},
        {"type": "progress", "stage": "render", "fraction": 1.5},
        {"type": "start", "index": 0, "of": 1},  # no stage
        {"type": "done", "stage": "render", "secs": 1.0, "cache": "warm"},
        {"type": "error", "stage": "render", "kind": "oops", "message": "x", "secs": 0},
        {"type": "progress", "stage": "render", "colour": "red"},  # unknown field
    ],
)
def test_bad_event_rejected(bad):
    with pytest.raises(RushesError):
        validate({"schema": SCHEMA_ID, "seq": 0, "t": 1.0, "run": "r", **bad})


def test_schema_error_kinds_match_contract():
    s = load_schema()
    err = next(b for b in s["allOf"] if b["if"]["properties"]["type"]["const"] == "error")
    assert set(err["then"]["properties"]["kind"]["enum"]) == set(ERROR_KINDS)


def test_progress_derives_fraction_eta_fps(tmp_path, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("rushes.events._clock", lambda: clock[0])
    ev, buf = _run_events(tmp_path)
    ev.stage_start("render", "picture")
    clock[0] = 110.0
    ev.progress(piece=0, pieces=4, frames=250)  # 1 of 4 pieces done in 10 s
    p = _lines(buf)[-1]
    assert p["fraction"] == 0.25 and p["piece"] == 0 and p["pieces"] == 4
    assert p["fps"] == 25.0 and p["eta_s"] == 30.0
    clock[0] = 111.0
    ev.progress(fraction=0.5, eta_s=3.0, message="encoding")  # explicit values win
    p = _lines(buf)[-1]
    assert p["fraction"] == 0.5 and p["eta_s"] == 3.0 and p["message"] == "encoding" and "fps" not in p


def test_progress_throttled_last_piece_passes(tmp_path, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr("rushes.events._clock", lambda: clock[0])
    ev, buf = _run_events(tmp_path, throttle=1.0)
    ev.stage_start("render", "picture")
    for k in range(10):
        clock[0] += 0.05
        ev.progress(piece=k, pieces=10)
    prog = [e for e in _lines(buf) if e["type"] == "progress"]
    assert [e["piece"] for e in prog] == [0, 9]  # the first, then nothing until the last


def test_broken_sink_dropped_run_continues(tmp_path):
    class Broken(io.StringIO):
        def write(self, s):
            raise BrokenPipeError("reader went away")

    good = io.StringIO()
    ev = Events(sinks=[Broken(), good])
    ev.start_run(tmp_path, ["ingest"], take="t", profile="t")
    ev.stage_start("ingest", "source")
    ev.done("miss")
    ev.end_run(True, None)
    assert [e["type"] for e in _lines(good)] == ["run_start", "start", "done", "run_end"]


def test_work_file_written_and_truncated_per_run(tmp_path):
    for _ in range(2):
        ev = Events()
        ev.start_run(tmp_path, ["ingest"], take="t", profile="t")
        ev.stage_start("ingest", "source")
        ev.done("miss")
        ev.end_run(True, None)
        ev.close()
    got = [json.loads(x) for x in (tmp_path / "work" / "events.ndjson").read_text().splitlines()]
    assert [e["type"] for e in got] == ["run_start", "start", "done", "run_end"]  # only the latest run


def test_events_without_a_run_are_dropped(tmp_path):
    ev = Events()  # a Ctx outside `run` (tests, review): stage calls must be harmless no-ops
    ev.progress(piece=0, pieces=2)
    ev.preview(tmp_path / "x.jpg")
    ev.gate("g", True)


def test_open_target_stdout_fd_path(tmp_path, capfd):
    import sys

    assert open_target("-") is sys.stdout
    r, w = os.pipe()
    f = open_target(f"fd:{w}")
    f.write("x\n")
    f.close()
    os.close(w)
    assert os.read(r, 10) == b"x\n"
    os.close(r)
    p = tmp_path / "ev.ndjson"
    f = open_target(str(p))
    f.write("y\n")
    f.close()
    assert p.read_text() == "y\n"
    for bad in ("fd:", "fd:x", "fd:-1"):
        with pytest.raises(RushesError) as e:
            open_target(bad)
        assert e.value.kind == "usage"


# ------------------------------------------------------------------------------------------------ well-formedness


def _ev(seq, type_, stage=None, **k):
    return {"schema": SCHEMA_ID, "seq": seq, "t": 1.0, "run": "r", "type": type_, "stage": stage, **k}


def _start(seq, stage):
    return _ev(seq, "start", stage, index=0, of=1)


def _done(seq, stage):
    return _ev(seq, "done", stage, secs=0.0, cache="miss")


def test_check_sequence_rejects_bad():
    rs = _ev(0, "run_start", stages=["a"])
    re_ = _ev(9, "run_end", ok=True, secs=0.0, failed=None)
    ok = [rs, _start(1, "a"), _done(2, "a"), {**re_, "seq": 3}]
    assert check_sequence(ok) == []
    assert check_sequence([rs, _start(1, "a"), {**re_, "seq": 2}])  # start without a terminal event
    assert check_sequence([rs, _start(1, "a"), _done(2, "a"), _done(3, "a"), {**re_, "seq": 4}])  # two terminals
    assert check_sequence([rs, _ev(1, "progress", "a"), {**re_, "seq": 2}])  # progress outside a stage
    assert check_sequence([rs, _start(1, "a"), _start(2, "b"), _done(3, "b"), {**re_, "seq": 4}])  # overlap
    assert check_sequence([rs, _start(1, "a"), _done(1, "a"), {**re_, "seq": 3}])  # seq not increasing
    assert check_sequence([_start(0, "a"), _done(1, "a")])  # no run_start / run_end
    assert check_sequence([rs, _start(1, "a"), _ev(2, "error", "a", kind="internal", message="x", secs=0), {**re_, "seq": 3}])


# ------------------------------------------------------------------------------------------------ the runner (property)

from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

BEHAVIOURS = ("ok", "skip", "fail", "crash", "interrupt")


def _fake_stages(plan: list[tuple[str, int]]):
    from rushes.pipeline import Stage, StageFailed

    def make(name, behaviour, n_progress):
        def fn(ctx):
            for k in range(n_progress):
                ctx.events.progress(piece=k, pieces=n_progress, frames=10 * (k + 1))
            if behaviour == "ok" and n_progress:
                ctx.events.preview(ctx.w(f"{name}.jpg"))
                ctx.events.gate(f"{name}_gate", n_progress % 2 == 0)
            if behaviour == "fail":
                raise StageFailed(f"{name} failed on purpose", fix="nothing")
            if behaviour == "crash":
                raise ValueError("boom")
            if behaviour == "interrupt":
                raise KeyboardInterrupt

        return Stage(name, fn, [], [], [], f"fake {name}")

    return {f"s{i}": make(f"s{i}", b, n) for i, (b, n) in enumerate(plan)}


def _read_events(outdir) -> list[dict]:
    return [json.loads(x) for x in (outdir / "work" / "events.ndjson").read_text().splitlines()]


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(plan=st.lists(st.tuples(st.sampled_from(BEHAVIOURS), st.integers(0, 4)), min_size=1, max_size=6))
def test_property_runner_sequences_well_formed(plan, monkeypatch):
    """Whatever the stages do (finish, get skipped, fail, crash, get interrupted), the stream is well formed: every
    start has exactly one terminal event, in order, inside run_start .. run_end; a re-run reports cache hits."""
    import tempfile
    from pathlib import Path

    from rushes import pipeline
    from rushes.profiles import Profile

    stages = _fake_stages(plan)
    names = list(stages)
    monkeypatch.setattr(pipeline, "load_stages", lambda: stages)
    skip = [n for n, (b, _) in zip(names, plan) if b == "skip"]
    with tempfile.TemporaryDirectory() as d:
        take = Path(d) / "take"
        take.mkdir()
        prof = Profile(name="t", path=Path(d) / "t.toml", values={"stages.skip": skip, "hardware.accel": "cpu"})
        for attempt in range(2):
            ctx = pipeline.Ctx(take=take, outdir=Path(d) / "out", profile=prof)
            ctx.events.throttle_s = 0.0
            try:
                ok = pipeline.run(ctx, only=names)
            except KeyboardInterrupt:
                ok = None
            evs = _read_events(ctx.outdir)
            assert check_sequence(evs) == [], (plan, evs)
            terminal = {e["stage"]: e for e in evs if e["type"] in ("done", "error")}
            first_bad = next((i for i, (b, _) in enumerate(plan) if b in ("fail", "crash", "interrupt")), None)
            ran = names if first_bad is None else names[: first_bad + 1]
            assert list(terminal) == ran
            assert (ok is True) == (first_bad is None)
            for n, (b, _) in zip(ran, plan):
                e = terminal[n]
                if b == "ok":
                    assert e["type"] == "done" and e["cache"] == ("hit" if attempt else "miss")
                elif b == "skip":
                    assert e["type"] == "done" and e["cache"] == "skip"
                else:
                    want = {"fail": "stage_failed", "crash": "internal", "interrupt": "interrupted"}[b]
                    assert e["type"] == "error" and e["kind"] == want
