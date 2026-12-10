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


def test_progress_throttled_piece_ends_pass(tmp_path, monkeypatch):
    """The end of every piece always gets through; progress inside a piece (no piece) is throttled."""
    clock = [0.0]
    monkeypatch.setattr("rushes.events._clock", lambda: clock[0])
    ev, buf = _run_events(tmp_path, throttle=1.0)
    ev.stage_start("render", "picture")
    for k in range(10):
        clock[0] += 0.05
        ev.progress(fraction=(k + 0.5) / 10)
        ev.progress(piece=k, pieces=10)
    prog = [e for e in _lines(buf) if e["type"] == "progress"]
    assert [e["piece"] for e in prog if e.get("piece") is not None] == list(range(10))
    assert len([e for e in prog if e.get("piece") is None]) == 1  # the first, then throttled


def test_progress_fraction_never_runs_backwards_in_a_stage(tmp_path):
    ev, buf = _run_events(tmp_path)
    ev.stage_start("render", "picture")
    for f in (0.86, 0.92, 0.82, 0.90, 1.0):  # a GPU encode that fell back to CPU, as measured in review
        ev.progress(fraction=f)
    fr = [e["fraction"] for e in _lines(buf) if e["type"] == "progress"]
    assert fr == [0.86, 0.92, 0.92, 0.92, 1.0]
    ev.done("miss")
    ev.stage_start("qa", "gate")  # a new stage starts from 0 again
    ev.progress(fraction=0.1)
    assert _lines(buf)[-1]["fraction"] == 0.1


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
        values = {"stages.skip": skip, "hardware.accel": "cpu", "hardware.schedule": "serial"}  # the pre-0020 order
        prof = Profile(name="t", path=Path(d) / "t.toml", values=values)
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


@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(plan=st.lists(st.tuples(st.sampled_from(BEHAVIOURS), st.integers(0, 4)), min_size=1, max_size=6))
def test_property_dag_runner_sequences_well_formed(plan, monkeypatch):
    """The same stages run as a DAG (independent, so they overlap): the interleaved stream is still well formed, every
    stage that started has exactly one terminal event, and the run fails exactly when one stage did."""
    import tempfile
    from pathlib import Path

    from rushes import pipeline
    from rushes.profiles import Profile

    stages = _fake_stages(plan)
    names = list(stages)
    monkeypatch.setattr(pipeline, "load_stages", lambda: stages)
    skip = [n for n, (b, _) in zip(names, plan) if b == "skip"]
    bad = {n for n, (b, _) in zip(names, plan) if b in ("fail", "crash", "interrupt")}
    with tempfile.TemporaryDirectory() as d:
        take = Path(d) / "take"
        take.mkdir()
        values = {"stages.skip": skip, "hardware.accel": "cpu", "hardware.parallel": 3}
        prof = Profile(name="t", path=Path(d) / "t.toml", values=values)
        ctx = pipeline.Ctx(take=take, outdir=Path(d) / "out", profile=prof)
        ctx.events.throttle_s = 0.0
        try:
            ok = pipeline.run(ctx, only=names)
        except KeyboardInterrupt:
            ok = None
        evs = _read_events(ctx.outdir)
        assert check_sequence(evs) == [], (plan, evs)
        started = {e["stage"] for e in evs if e["type"] == "start"}
        terminal = [e["stage"] for e in evs if e["type"] in ("done", "error")]
        assert sorted(terminal) == sorted(started)
        assert (ok is True) == (not bad)
        if not any(b == "interrupt" for b, _ in plan):
            assert started == set(names)  # no dependencies: a failure cancels nothing else


# ------------------------------------------------------------------------------------------------ contract and CLI

from rushes.cli import main  # noqa: E402

from .conftest import SAMPLE_ARGS, has_ffmpeg  # noqa: E402


def test_contract_has_event_schema(capsys):
    from rushes.cli import build_parser
    from rushes.contract import contract, contract_markdown

    c = contract(build_parser())["events"]
    assert c["schema"] == SCHEMA_ID and c["json_schema"] == load_schema() and c["file"] == "work/events.ndjson"
    assert set(c["types"]) == set(load_schema()["properties"]["type"]["enum"])
    assert "--events" in contract(build_parser())["commands"]["run"]["flags"]
    assert "## Event stream" in contract_markdown(build_parser())
    assert main(["contract", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["events"]["schema"] == SCHEMA_ID


def test_bad_events_target_is_usage(tmp_path, capsys):
    take = tmp_path / "take"
    take.mkdir()
    rc = main(["run", str(take), "--events", "fd:x", "--json"])
    assert rc == 2 and json.loads(capsys.readouterr().out)["error"]["kind"] == "usage"


def _stdout_lines(out: str) -> tuple[list[dict], dict]:
    lines = [json.loads(x) for x in out.splitlines()]  # every stdout line is one JSON object
    assert lines and "rushes_json" in lines[-1], "the envelope is the last line"
    assert all(e.get("schema") == SCHEMA_ID for e in lines[:-1])
    return lines[:-1], lines[-1]


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_sample_run_events_every_stage_in_order(sample_run):
    """The session's full sample-take run (a dag run, ADR 0020): work/events.ndjson has start then done for every
    stage, each after its dependencies ended (check_sequence), with the lane it ran on."""
    from rushes.pipeline import STAGE_NAMES

    evs = _read_events(sample_run.out)
    assert check_sequence(evs) == []
    assert evs[0]["stages"] == STAGE_NAMES and evs[0]["mode"] == "dag" and evs[-1]["ok"] is True
    assert sorted(e["stage"] for e in evs if e["type"] == "start") == sorted(STAGE_NAMES)
    assert sorted(e["stage"] for e in evs if e["type"] == "done") == sorted(STAGE_NAMES)
    assert all(e.get("lane") for e in evs if e["type"] in ("start", "done"))
    assert all(e["cache"] in ("miss", "skip") for e in evs if e["type"] == "done")  # a fresh run folder
    assert any(e["type"] == "gate" and e["stage"] == "qa" for e in evs)
    prog = [e for e in evs if e["type"] == "progress" and e["stage"] == "render"]
    assert prog and prog[-1]["fraction"] == 1.0


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_rerun_events_on_stdout_cached_hits(sample_run, capfd):
    """--events -: NDJSON events on stdout, then the envelope as the last (compact) line; every stage a cache hit."""
    from rushes.pipeline import STAGE_NAMES

    before = {e["stage"]: e["cache"] for e in _read_events(sample_run.out) if e["type"] == "done"}
    rc = main(["run", str(sample_run.take), *SAMPLE_ARGS, "--out", str(sample_run.out), "--json", "--events", "-"])
    evs, env = _stdout_lines(capfd.readouterr().out)
    assert rc == 0 and env["ok"] is True and env["command"] == "run"
    assert check_sequence(evs) == []
    done = {e["stage"]: e["cache"] for e in evs if e["type"] == "done"}
    assert sorted(done) == sorted(STAGE_NAMES)
    # a stage that ran in the session run is a hit now; only a stage in stages.skip reports skip
    assert done == {s: {"miss": "hit", "skip": "skip"}[c] for s, c in before.items()}
    assert _read_events(sample_run.out) == evs  # the work file holds the same run


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_failing_stage_emits_error_before_envelope(sample_run, capfd):
    rc = main(
        ["run", str(sample_run.take), *SAMPLE_ARGS, "--out", str(sample_run.out), "--to", "scan",
         "--set", 'scan.words=["Welcome"]', "--json", "--events", "-"]
    )  # fmt: skip
    evs, env = _stdout_lines(capfd.readouterr().out)
    assert rc == 1 and env["ok"] is False and env["error"]["stage"] == "scan"
    assert check_sequence(evs) == []
    err = [e for e in evs if e["type"] == "error"]
    assert len(err) == 1 and err[0]["stage"] == "scan" and err[0]["kind"] == env["error"]["kind"] and err[0]["fix"]
    assert evs[-1]["type"] == "run_end" and evs[-1]["ok"] is False and evs[-1]["failed"] == "scan"


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_events_to_fd_keep_stdout_one_envelope(sample_run, capfd):
    r, w = os.pipe()
    try:
        rc = main(["run", str(sample_run.take), *SAMPLE_ARGS, "--out", str(sample_run.out), "--to", "ingest", "--json",
                   "--events", f"fd:{w}"])  # fmt: skip
    finally:
        os.close(w)
    with os.fdopen(r) as f:
        evs = [json.loads(x) for x in f.read().splitlines()]
    assert rc == 0 and json.loads(capfd.readouterr().out)["ok"] is True  # stdout: the indented envelope alone
    assert check_sequence(evs) == [] and [e["type"] for e in evs] == ["run_start", "start", "done", "run_end"]


# ------------------------------------------------------------------------------------------------ per-piece stages

from . import test_bokeh, test_matte, test_skin  # noqa: E402
from .test_matte import fake_matte  # noqa: E402, F401 (fixture)
from .test_skin import fake_models  # noqa: E402, F401 (fixture)


def _stage_events(ctx, stage: str) -> list[dict]:
    from rushes.pipeline import load_stages, run_stage

    buf = io.StringIO()
    ctx.events = Events(sinks=[buf], throttle_s=0.0, work_file=False)
    ctx.events.start_run(ctx.outdir, [stage], take=str(ctx.take), profile="t")
    assert run_stage(ctx, load_stages()[stage])
    ctx.events.end_run(True, None)
    evs = _lines(buf)
    assert check_sequence(evs) == []
    return evs


def _piece_events(ctx, stage: str) -> list[dict]:
    return [e for e in _stage_events(ctx, stage) if e["type"] == "progress" and e.get("piece") is not None]


def _assert_two_pieces(prog: list[dict]) -> None:
    """One event per finished piece; the fraction counts frames (so in-piece progress never runs backwards)."""
    assert [(e["piece"], e["pieces"]) for e in prog] == [(0, 2), (1, 2)]
    assert prog[-1]["fraction"] == 1.0 and prog[-1]["frames"] > prog[0]["frames"] > 0
    assert prog[0]["fraction"] == round(prog[0]["frames"] / prog[-1]["frames"], 4)


def _assert_in_piece(evs: list[dict], *, live: bool = True) -> None:
    """D2-progress: progress (fraction and frames, no piece) arrives inside the pieces, never backwards, and live frames
    of the frames just made (t_out inside the piece)."""
    prog = [e for e in evs if e["type"] == "progress"]
    inner = [e for e in prog if e.get("piece") is None]
    assert inner, "no progress inside a piece"
    fr = [e["fraction"] for e in prog if e.get("fraction") is not None]
    assert fr == sorted(fr), fr
    assert all(0 < e["frames"] for e in inner)
    if live:
        frames = [e for e in evs if e["type"] == "frame"]
        assert len(frames) > 2 and all(f.get("t_out") is not None for f in frames)


@pytest.fixture
def every_tick(monkeypatch):
    """No throttles: every frame of a piece reports (a slow engine, compressed in time)."""
    import rushes.events as E

    monkeypatch.setattr(E, "PIECE_EVERY_S", 0.0)
    monkeypatch.setattr(E, "FRAME_EVERY_S", 0.0)


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_matte_reports_progress_per_piece(ctx_factory, tmp_path, fake_matte):  # noqa: F811
    """A per-piece stage reports each piece (skipped ones too) through ctx.events; the last reaches fraction 1."""
    fake_matte()
    main = test_matte._ramp_clip(tmp_path / "take.mp4")
    ctx, _ = test_matte._ctx(ctx_factory, main, 2.0, [(0.2, 0.8), (1.2, 1.9)], present=lambda t: t < 1.0)
    _assert_two_pieces(_piece_events(ctx, "matte"))


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_skin_reports_progress_per_piece(ctx_factory, tmp_path, fake_models):  # noqa: F811
    main = test_skin._face_clip(tmp_path / "take.mkv", 30)
    ctx, _ = test_skin._ctx(ctx_factory, main, 1.0, [(0.0, 0.4), (0.6, 1.0)], present=lambda t: t < 0.5)
    _assert_two_pieces(_piece_events(ctx, "skin"))


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_bokeh_reports_progress_per_piece(ctx_factory, tmp_path):
    main = test_bokeh._clip(tmp_path / "take.mkv", 30)
    ctx, _ = test_bokeh._ctx(ctx_factory, main, 1.0, [(0.1, 0.5), (0.6, 0.9)], face=lambda t: t < 0.55)
    _assert_two_pieces(_piece_events(ctx, "bokeh"))


# ------------------------------------------------------------------------------------------------ review fixes


def test_event_schema_is_a_valid_schema():
    import jsonschema

    jsonschema.Draft202012Validator.check_schema(load_schema())


def test_preview_kind_is_image_or_video():
    with pytest.raises(RushesError):
        validate(
            {
                "schema": SCHEMA_ID,
                "seq": 0,
                "t": 1.0,
                "run": "r",
                "type": "preview",
                "stage": "qa",
                "path": "a.txt",
                "kind": "text",
            }
        )


def test_emit_converts_numpy_and_paths(tmp_path):
    import numpy as np

    ev, buf = _run_events(tmp_path)
    ev.stage_start("render", "picture")
    ev.progress(piece=np.int64(0), pieces=np.int64(2), frames=np.int64(10), fraction=np.float32(0.5), message="m")
    ev.gate("g", np.bool_(True))
    p = _lines(buf)[-2]
    assert p["piece"] == 0 and p["frames"] == 10 and p["fraction"] == 0.5
    assert _lines(buf)[-1]["ok"] is True


def test_unwritable_work_file_never_fails_the_run(tmp_path):
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "events.ndjson").mkdir()  # a directory where the file should go: open fails
    buf = io.StringIO()
    ev = Events(sinks=[buf])
    ev.start_run(tmp_path, ["ingest"], take="t", profile="t")
    ev.stage_start("ingest", "source")
    ev.done("miss")
    ev.end_run(True, None)
    assert [e["type"] for e in _lines(buf)] == ["run_start", "start", "done", "run_end"]


def test_durations_use_a_monotonic_clock(tmp_path, monkeypatch):
    mono = [50.0]
    monkeypatch.setattr("rushes.events._clock", lambda: mono[0])
    monkeypatch.setattr("rushes.events._wall", lambda: 1000.0)
    ev, buf = _run_events(tmp_path)
    ev.stage_start("render", "picture")
    mono[0] = 52.0
    ev.done("miss")
    d = _lines(buf)[-1]
    assert d["secs"] == 2.0 and d["t"] == 1000.0


@pytest.mark.parametrize("spec", ["fd:1", "fd:2"])
def test_events_fd_stdout_stderr_is_usage(spec):
    with pytest.raises(RushesError) as e:
        open_target(spec)
    assert e.value.kind == "usage" and "--events -" in e.value.fix


def test_events_path_appends_never_truncates(tmp_path):
    p = tmp_path / "ev.ndjson"
    p.write_text('{"old": 1}\n')
    f = open_target(str(p))
    f.write("y\n")
    f.close()
    assert p.read_text() == '{"old": 1}\ny\n'


def test_locked_run_reports_on_the_extra_sinks(tmp_path):
    from pathlib import Path

    from rushes import pipeline
    from rushes.cache import RunLock
    from rushes.profiles import Profile

    take = tmp_path / "take"
    take.mkdir()
    out = tmp_path / "out"
    ctx = pipeline.Ctx(take=take, outdir=out, profile=Profile(name="t", path=Path("t.toml"), values={}))
    buf = io.StringIO()
    ctx.events = Events(sinks=[buf])
    with RunLock(out):
        (out / "work").mkdir(parents=True)
        (out / "work" / "events.ndjson").write_text("the other run\n")
        with pytest.raises(RushesError) as e:
            pipeline.run(ctx, only=["ingest"])
    assert e.value.kind == "locked"
    evs = _lines(buf)
    assert check_sequence(evs) == []
    assert [x["type"] for x in evs] == ["run_start", "run_end"] and evs[-1]["kind"] == "locked" and evs[-1]["ok"] is False
    assert (out / "work" / "events.ndjson").read_text() == "the other run\n"  # the running run's file is untouched


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_events_stdout_without_json_is_still_json_lines(sample_run, capfd):
    """--events - alone: stdout is still only JSON lines (the compact envelope last); human text goes to stderr."""
    rc = main(["run", str(sample_run.take), *SAMPLE_ARGS, "--out", str(sample_run.out), "--to", "ingest", "--events", "-"])
    cap = capfd.readouterr()
    evs, env = _stdout_lines(cap.out)
    assert rc == 0 and env["ok"] is True and check_sequence(evs) == []
    assert "OK:" in cap.err


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_cli_interrupt_emits_error_then_envelope(sample_run, capfd, monkeypatch):
    from rushes.pipeline import load_stages

    def ctrl_c(ctx):
        raise KeyboardInterrupt

    monkeypatch.setattr(load_stages()["ingest"], "fn", ctrl_c)
    rc = main(["run", str(sample_run.take), *SAMPLE_ARGS, "--out", str(sample_run.out), "--to", "ingest", "--force",
               "--json", "--events", "-"])  # fmt: skip
    evs, env = _stdout_lines(capfd.readouterr().out)
    assert rc == 130 and env["error"]["kind"] == "interrupted"
    assert check_sequence(evs) == []
    assert [(e["type"], e.get("kind")) for e in evs[-2:]] == [("error", "interrupted"), ("run_end", None)]


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_dead_reader_on_a_real_pipe_never_fails_the_run(sample_run, capfd):
    r, w = os.pipe()
    os.close(r)  # the reader is gone before the run starts: every write is EPIPE
    try:
        rc = main(["run", str(sample_run.take), *SAMPLE_ARGS, "--out", str(sample_run.out), "--to", "ingest", "--json",
                   "--events", f"fd:{w}"])  # fmt: skip
    finally:
        os.close(w)
    assert rc == 0 and json.loads(capfd.readouterr().out)["ok"] is True
    assert check_sequence(_read_events(sample_run.out)) == []  # the work file is complete


# ------------------------------------------------------------------------------------------------ D2-progress


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_matte_reports_progress_inside_a_piece(ctx_factory, tmp_path, fake_matte, every_tick):  # noqa: F811
    fake_matte()
    main = test_matte._ramp_clip(tmp_path / "take.mp4")
    ctx, _ = test_matte._ctx(ctx_factory, main, 2.0, [(0.2, 0.8), (1.2, 1.9)], present=lambda t: t < 1.0)
    evs = _stage_events(ctx, "matte")
    _assert_in_piece(evs)
    assert any(f["kind"] == "matte" for f in evs if f["type"] == "frame")


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_skin_reports_progress_inside_a_piece(ctx_factory, tmp_path, fake_models, every_tick):  # noqa: F811
    main = test_skin._face_clip(tmp_path / "take.mkv", 30)
    ctx, _ = test_skin._ctx(ctx_factory, main, 1.0, [(0.0, 0.4), (0.6, 1.0)], present=lambda t: t < 0.5)
    _assert_in_piece(_stage_events(ctx, "skin"))


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_bokeh_reports_progress_inside_a_piece(ctx_factory, tmp_path, every_tick):
    main = test_bokeh._clip(tmp_path / "take.mkv", 30)
    ctx, _ = test_bokeh._ctx(ctx_factory, main, 1.0, [(0.1, 0.5), (0.6, 0.9)], face=lambda t: t < 0.55)
    _assert_in_piece(_stage_events(ctx, "bokeh"))
