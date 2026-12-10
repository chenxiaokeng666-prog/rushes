"""Finding 28 (ADR 0020): stage results are shared across the profiles of one take when the stage key matches."""

import json

import pytest

from rushes import stage_store
from rushes.pipeline import Ctx, load_state, run
from rushes.profiles import load


def _events(out):
    return [json.loads(x) for x in (out / "work" / "events.ndjson").read_text().splitlines()]


@pytest.mark.e2e
def test_another_profile_reuses_analyze_and_transcribe(sample_run):
    # the session run kept ingest, analyze and transcribe in the take store next to its run folder
    store = sample_run.take / "_rushes" / ".stages"
    assert {p.name for p in store.iterdir()} >= {"ingest", "analyze", "transcribe"}
    # another profile of the same take (a caption setting differs): a new run folder beside the first
    prof = load("talking-head", hardware="cpu", overrides=["render.width=640", "render.height=360", "captions.max_chars=20"])
    out2 = sample_run.out.parent / "out-other"
    ctx = Ctx(take=sample_run.take, outdir=out2, profile=prof)
    assert run(ctx, stop="cut")
    done = {e["stage"]: e for e in _events(out2) if e["type"] == "done"}
    for s in ("ingest", "analyze", "transcribe"):
        assert done[s]["cache"] == "hit" and done[s]["note"] == "take store", s
    st = load_state(ctx)
    first = load_state(Ctx(take=sample_run.take, outdir=sample_run.out, profile=prof))
    for s in ("ingest", "analyze", "transcribe"):
        assert st["stages"][s]["key"] == first["stages"][s]["key"]
    # the files are recorded as the stage's under that key, so consumers key exactly as in the first folder
    assert st["files"]["work/words.json"]["stage"] == "transcribe"
    assert st["stages"]["cut"]["key"] == first["stages"]["cut"]["key"]
    assert (out2 / "work" / "words.json").read_bytes() == (sample_run.out / "work" / "words.json").read_bytes()


@pytest.mark.e2e
def test_a_changed_key_runs_and_the_store_keeps_three(sample_run, tmp_path):
    prof = load("talking-head", hardware="cpu", overrides=["render.width=640", "render.height=360"])
    ctx = Ctx(take=sample_run.take, outdir=sample_run.out.parent / "o", profile=prof)
    for i in range(4):
        d = stage_store.entry(ctx, "fake", f"k{i}")
        d.mkdir(parents=True)
        (d / stage_store.MANIFEST).write_text("{}")
        import os
        import time

        os.utime(d / stage_store.MANIFEST, (time.time() + i, time.time() + i))
    stage_store._prune(stage_store.root(ctx) / "fake")
    assert sorted(p.name for p in (stage_store.root(ctx) / "fake").iterdir()) == ["k1", "k2", "k3"]
    assert stage_store.restore(ctx, "fake", "k3") is None  # not a well-formed manifest: a miss, never a failure


def _made(ctx, name="analyze", n=2):
    """A stage that wrote n files in the run folder: their run-relative paths."""
    rels = []
    for i in range(n):
        p = ctx.outdir / "work" / f"{name}_{i}.bin"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(bytes([i]) * 4096)
        rels.append(str(p.relative_to(ctx.outdir)))
    return rels


def test_the_store_lives_in_the_take_under_a_reserved_name(ctx_factory, tmp_path):
    """Review: <take>/_rushes/.stages, whatever --out says, and never a name the GUI lists as a profile."""
    from rushes.pipeline import Ctx
    from rushes.serve.guard import safe_name

    ctx = ctx_factory()
    elsewhere = Ctx(take=ctx.take, outdir=tmp_path / "custom" / "out", profile=ctx.profile)
    for c in (ctx, elsewhere):
        assert stage_store.root(c) == ctx.take / "_rushes" / ".stages"
    assert not safe_name(stage_store.root(ctx).name)


def test_concurrent_saves_of_one_key_all_succeed(ctx_factory):
    import threading

    ctx = ctx_factory()
    rels = _made(ctx)
    oks, barrier = [], threading.Barrier(8)

    def save():
        barrier.wait()
        oks.append(stage_store.save(ctx, "analyze", "k1", rels, {"engine": "x"}))

    ts = [threading.Thread(target=save) for _ in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert oks == [True] * 8
    assert [p.name for p in (stage_store.root(ctx) / "analyze").iterdir() if not p.name.endswith(".lock")] == ["k1"]
    assert stage_store.restore(ctx, "analyze", "k1") == {"engine": "x"}


def test_a_stored_file_changed_since_is_a_miss(ctx_factory):
    ctx = ctx_factory()
    rels = _made(ctx)
    assert stage_store.save(ctx, "analyze", "k1", rels, {})
    f = stage_store.entry(ctx, "analyze", "k1") / "files" / rels[0]
    f.write_bytes(b"\xff" * 4096)  # same size, other bytes
    assert stage_store.restore(ctx, "analyze", "k1") is None
