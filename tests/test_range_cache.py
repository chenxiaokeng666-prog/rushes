"""Per-piece range cache for heavy engines (ADR 0005, DESIGN 8.4) and `rushes cache gc|info`."""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar

import pytest

from rushes import range_cache
from rushes.cli import main
from rushes.engines import EngineCtx, EngineError, port, select
from rushes.pipeline import Ctx, Stage, run, run_stage
from rushes.profiles import Profile, load
from rushes.range_cache import RangeCache, default_root, piece_range
from rushes.timeline import from_dicts

from .conftest import has_ffmpeg

CALLS: list[tuple[int, int, str]] = []  # (f0, f1, backend) of every real run of the fake range engine
RANGE = port("rangefake")


@dataclass(frozen=True)
class FramesReq:
    rush: Path
    f0: int
    f1: int
    fps: float


@dataclass(frozen=True)
class FramesRes:
    """A JSON file listing the source frame index of every frame it holds."""

    path: Path
    frames: int
    range_field: ClassVar[str] = "path"

    def trim(self, lead: int, keep: int, dst: Path) -> FramesRes:
        idx = json.loads(Path(self.path).read_text())[lead : lead + keep]
        dst.write_text(json.dumps(idx))
        return replace(self, path=dst, frames=len(idx))


@RANGE.engine("rangefake/frames", licence="MIT", backends=("cpu",), params={}, unit="range", overlap_s=0.5)
def frames_engine(req: FramesReq, ctx: EngineCtx) -> FramesRes:
    CALLS.append((req.f0, req.f1, ctx.backend))
    out = ctx.scratch / "frames.json"
    out.write_text(json.dumps(list(range(req.f0, req.f1))))
    return FramesRes(path=out, frames=req.f1 - req.f0)


@RANGE.engine("rangefake/flaky", licence="MIT", backends=("cuda", "cpu"), params={}, unit="range", overlap_s=0.0)
def flaky_engine(req: FramesReq, ctx: EngineCtx) -> FramesRes:
    if ctx.backend != "cpu":
        raise EngineError("unavailable", "fake driver mismatch")
    return frames_engine.fn(req, ctx)


@RANGE.engine("rangefake/clamp", licence="MIT", backends=("cpu",), params={}, unit="range", overlap_s=0.5)
def clamp_engine(req: FramesReq, ctx: EngineCtx) -> FramesRes:
    """Like a real engine: the rush holds size // 64 frames; the end is clamped to it, a start past it is bad input."""
    total = Path(req.rush).stat().st_size // 64
    if req.f0 >= total:
        raise EngineError("bad_input", f"start {req.f0} past the end ({total} frames)")
    return frames_engine.fn(replace(req, f1=min(req.f1, total)), ctx)


@pytest.fixture(autouse=True)
def user_cache(tmp_path, monkeypatch):
    root = tmp_path / "usercache"
    monkeypatch.setenv("RUSHES_CACHE", str(root))
    CALLS.clear()
    return root / "range"


@pytest.fixture
def ctx_factory(tmp_path):
    def make(**values):
        vals = {"hardware.accel": "auto", "plugins.allow": [], "rangefake.engine": "rangefake/frames", **values}
        prof = Profile(name="t", path=tmp_path / "t.toml", values=vals)
        take = tmp_path / "take"
        take.mkdir(exist_ok=True)
        (take / "rush.mkv").write_bytes(b"\0" * 4096)
        return Ctx(take=take, outdir=take / "_rushes" / "t", profile=prof)

    return make


def _blob(path: Path, n: int) -> Path:
    path.write_bytes(os.urandom(n))
    return path


def test_overlap_padding_trimmed_exactly(ctx_factory):
    ctx = ctx_factory()
    ctx.stage = "matte"
    bound = select("rangefake", ctx)
    rush = ctx.take / "rush.mkv"
    for f0, f1 in ((100, 160), (5, 40), (0, 1)):
        res = bound.run(FramesReq(rush, f0, f1, 30.0), ctx)
        assert res.frames == f1 - f0
        assert json.loads(Path(res.path).read_text()) == list(range(f0, f1))
    # padded by ceil(0.5 s * 30 fps) = 15 frames each side, clamped at frame 0
    assert CALLS == [(85, 175, "cpu"), (0, 55, "cpu"), (0, 16, "cpu")]
    # a repeat is served from the cache without running the engine, still exact
    res = bound.run(FramesReq(rush, 100, 160, 30.0), ctx)
    assert len(CALLS) == 3 and json.loads(Path(res.path).read_text()) == list(range(100, 160))
    assert ctx.state["stages"]["matte"]["range_cache"] == {"hits": 1, "misses": 3}
    assert not any((ctx.work / "scratch").iterdir()), "scratch of every cached run is cleaned"


def test_range_key_uses_backend_actually_used_and_params(ctx_factory, user_cache):
    ctx = ctx_factory(**{"rangefake.engine": "rangefake/flaky"})
    bound = select("rangefake", ctx)
    assert bound.backend == "cuda"
    rush = ctx.take / "rush.mkv"
    bound.run(FramesReq(rush, 10, 20, 25.0), ctx)
    assert bound.backend == "cpu"
    metas = [json.loads(p.read_text()) for p in user_cache.rglob("*.rec")]
    assert [m["meta"]["backend"] for m in metas] == ["cpu"]
    # a fresh selection starts on cuda again, but the lookup uses the class of the backend it will actually run on
    # first (gpu): a CPU result is not served for a GPU selection, the GPU attempt falls back, and the CPU key hits
    bound2 = select("rangefake", ctx)
    bound2.run(FramesReq(rush, 10, 20, 25.0), ctx)
    assert len(CALLS) == 1 and bound2.backend == "cpu"
    rc = RangeCache(user_cache, 20)
    k = rc.key("h", 0, 10, "fp", {"a": 1}, engine="rangefake/frames")
    assert k != rc.key("h", 0, 10, "fp", {"a": 2}, engine="rangefake/frames")
    assert k != rc.key("h", 0, 10, "fp2", {"a": 1}, engine="rangefake/frames")
    assert k != rc.key("h", 0, 11, "fp", {"a": 1}, engine="rangefake/frames")
    assert k.startswith("rangefake-frames/")


def test_gc_removes_lru_until_under_cap(tmp_path):
    rc = RangeCache(tmp_path / "range", max_gb=1.0)
    keys = [rc.key(f"rush{i}", 0, 10, "fp", {}, engine="e/x") for i in range(4)]
    for i, k in enumerate(keys):
        rc.put(k, _blob(tmp_path / f"src{i}.bin", 1000))
    assert rc.get(keys[0]) is not None  # 0 is now the most recently used; 1 is the least
    assert rc.info()["bytes"] == 4000
    freed = rc.gc(max_gb=2500 / 1e9)
    assert freed == 2000
    assert rc.get(keys[1]) is None and rc.get(keys[2]) is None
    assert rc.get(keys[0]) is not None and rc.get(keys[3]) is not None
    assert rc.info()["bytes"] == 2000
    assert rc.gc() == 0  # under the instance cap (1 GB): nothing to do


def test_gc_clears_orphans_and_partial_writes(tmp_path):
    rc = RangeCache(tmp_path / "range", max_gb=1.0)
    k = rc.key("r", 0, 10, "fp", {}, engine="e/x")
    rc.put(k, _blob(tmp_path / "a.bin", 100))
    d = tmp_path / "range" / "e-x"
    orphan = _blob(d / "deadbeef.bin", 50)  # data without its record (a crash between move and record)
    partial = _blob(d / ".0123.bin.tmp", 70)
    fresh = _blob(d / ".4567.bin.tmp", 30)  # may be a store in progress: kept
    for p in (orphan, partial):
        os.utime(p, (1, 1))
    assert rc.gc() == 120
    assert rc.get(k) is not None and fresh.exists() and not orphan.exists()


def test_cache_cli_info_and_gc_json(ctx_factory, capsys, user_cache):
    ctx = ctx_factory()
    bound = select("rangefake", ctx)
    bound.run(FramesReq(ctx.take / "rush.mkv", 0, 30, 30.0), ctx)
    assert main(["cache", "info", "--json"]) == 0
    env = json.loads(capsys.readouterr().out)
    assert env["ok"] and env["command"] == "cache info"
    assert env["data"]["entries"] == 1 and env["data"]["root"] == str(user_cache)
    assert env["data"]["max_gb"] == load("talking-head").get("cache.range_max_gb") == 20
    assert main(["cache", "gc", "--max-gb", "0", "--json"]) == 0
    env = json.loads(capsys.readouterr().out)
    assert env["command"] == "cache gc" and env["data"]["freed_bytes"] > 0 and env["data"]["entries"] == 0


def test_piece_range_is_source_frames():
    (p,) = from_dicts([{"src0": 10.0, "src1": 12.0, "out0": 3.0, "out1": 5.0, "f0": 90, "f1": 150}], 30.0)
    assert piece_range(p, 30.0) == (300, 360)


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_edit_one_sentence_reuses_matte_ranges(sample_take):
    """Review focus 4: after editing edits.json only the changed piece's range runs; every other piece is a hit."""
    vals = load("talking-head").values
    prof = Profile(name="talking-head", path=sample_take / "p.toml", values={**vals, "rangefake.engine": "rangefake/frames"})
    ctx = Ctx(take=sample_take, outdir=sample_take / "_rushes" / "talking-head", profile=prof)
    seen: list[list[int]] = []

    def matte_like(c: Ctx) -> None:
        edl = json.loads(c.w("edl.json").read_text())
        eng = c.engines.select("rangefake")
        got = []
        for piece in from_dicts(edl["pieces"], edl["out_fps"]):
            s0, s1 = piece_range(piece, edl["fps"], edl["out_fps"])
            res = eng.run(FramesReq(Path(edl["source"]), s0, s1, edl["fps"]), c)
            assert res.frames == piece.frames
            got.append(res.frames)
        seen.append(got)

    st = Stage("mattefake", matte_like, ["rangefake"], ["work/edl.json"], [], "fake matte", engine="rangefake")
    assert run(ctx, stop="cut") and run_stage(ctx, st)
    first = len(CALLS)
    assert first == len(seen[0]) >= 3
    edits = sample_take / "edits.json"
    edits.write_text(json.dumps({"schema": "rushes.edits/2", "keep": [5]}))  # bring one cut sentence back
    assert run(ctx, stop="cut") and run_stage(ctx, st)
    assert len(CALLS) == first + 1, "only the new piece's range runs"
    assert len(seen[1]) == len(seen[0]) + 1
    assert ctx.state["stages"]["mattefake"]["range_cache"] == {"hits": len(seen[0]), "misses": 1}
    edits.write_text(json.dumps({"schema": "rushes.edits/2", "keep": [5], "cut": [9]}))  # and cut another one
    assert run(ctx, stop="cut") and run_stage(ctx, st)
    assert len(CALLS) == first + 1, "cutting a sentence runs nothing new"
    assert ctx.state["stages"]["mattefake"]["range_cache"]["misses"] == 0


def test_range_ending_at_rush_end_is_exact(ctx_factory):
    ctx = ctx_factory(**{"rangefake.engine": "rangefake/clamp"})  # rush.mkv: 4096 bytes = 64 frames
    ctx.stage = "matte"
    bound = select("rangefake", ctx)
    rush = ctx.take / "rush.mkv"
    res = bound.run(FramesReq(rush, 50, 64, 30.0), ctx)
    assert CALLS == [(35, 64, "cpu")]  # padded to 79, clamped by the engine to the last frame
    assert res.frames == 14 and json.loads(Path(res.path).read_text()) == list(range(50, 64))
    with pytest.raises(EngineError) as e:  # one frame past the end: an error, never a short result
        bound.run(FramesReq(rush, 50, 65, 30.0), ctx)
    assert e.value.kind == "failed" and "past the end" in e.value.message
    with pytest.raises(EngineError) as e:  # the engine's own non-fallback error
        bound.run(FramesReq(rush, 80, 90, 30.0), ctx)
    assert e.value.kind == "bad_input"
    assert not any((ctx.work / "scratch").iterdir()), "failed runs leave no scratch"


def test_eviction_between_get_and_hand_out_is_a_miss(ctx_factory, monkeypatch):
    ctx = ctx_factory()
    ctx.stage = "matte"
    rush = ctx.take / "rush.mkv"
    select("rangefake", ctx).run(FramesReq(rush, 100, 130, 30.0), ctx)
    real_rebuild = range_cache._rebuild

    def rebuild_then_evicted(meta, path):
        res = real_rebuild(meta, path)
        RangeCache(default_root(), 20).gc(max_gb=0)  # another run prunes everything after our lookup, before use
        return res

    monkeypatch.setattr(range_cache, "_rebuild", rebuild_then_evicted)
    ctx.state = {"stages": {}}
    res = select("rangefake", ctx).run(FramesReq(rush, 100, 130, 30.0), ctx)
    assert json.loads(Path(res.path).read_text()) == list(range(100, 130))
    assert len(CALLS) == 2 and ctx.state["stages"]["matte"]["range_cache"] == {"hits": 0, "misses": 1}


def test_concurrent_reader_vs_gc(ctx_factory):
    ctx = ctx_factory()
    ctx.stage = "matte"
    rush = ctx.take / "rush.mkv"
    bound = select("rangefake", ctx)
    stop, errors = threading.Event(), []

    def pruner():
        rc = RangeCache(default_root(), 20)
        while not stop.is_set():
            try:
                rc.gc(max_gb=0)
                rc.info()
            except Exception as e:  # noqa: BLE001
                errors.append(e)

    t = threading.Thread(target=pruner)
    t.start()
    try:
        for i in range(60):
            f0 = 30 * (i % 3)
            res = bound.run(FramesReq(rush, f0, f0 + 20, 30.0), ctx)
            assert json.loads(Path(res.path).read_text()) == list(range(f0, f0 + 20))
    finally:
        stop.set()
        t.join()
    assert not errors


def test_info_is_read_only(tmp_path):
    rc = RangeCache(tmp_path / "range", max_gb=1.0)
    rc.put(rc.key("r", 0, 10, "fp", {}, engine="e/x"), _blob(tmp_path / "a.bin", 100))
    leftover = _blob(tmp_path / "range" / "e-x" / "feedface.bin", 10)
    os.utime(leftover, (1, 1))
    assert rc.info()["entries"] == 1 and leftover.exists()
    assert rc.gc() == 10 and not leftover.exists()


def test_get_never_clobbers_a_newer_record(tmp_path, monkeypatch):
    rc = RangeCache(tmp_path / "range", max_gb=1.0)
    k = rc.key("r", 0, 10, "fp", {}, engine="e/x")
    rc.put(k, _blob(tmp_path / "a.bin", 100), meta={"v": 1})
    real_now = range_cache._now_ns

    def now_with_concurrent_store():
        monkeypatch.setattr(range_cache, "_now_ns", real_now)
        rc.put(k, _blob(tmp_path / "b.bin", 50), meta={"v": 2})  # another process stores the same key meanwhile
        return real_now()

    monkeypatch.setattr(range_cache, "_now_ns", now_with_concurrent_store)
    assert rc.get(k) is not None
    assert rc.record(k)["meta"] == {"v": 2} and rc.record(k)["bytes"] == 50
