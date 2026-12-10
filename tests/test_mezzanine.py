"""The mezzanine manifest (work/mezz.json): written pieces and skipped ones, the output-rate frame rule, the range cache
behind qa's cleanup, and a render that never falls back silently (ADR 0006, DESIGN 10.15)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from rushes import mezzanine
from rushes.artifacts import write_artifact
from rushes.media import count_frames, probe, video_stream
from rushes.pipeline import Ctx, StageFailed, load_stages
from rushes.profiles import load
from rushes.range_cache import piece_range
from rushes.timeline import from_dicts

from .conftest import has_ffmpeg

pytestmark = pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")


def _ff(*args) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True, capture_output=True)


@pytest.fixture(autouse=True)
def _user_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("RUSHES_CACHE", str(tmp_path / "usercache"))


def _ctx(tmp_path: Path, src_rate: str = "25", out_fps: float = 30.0, **values) -> tuple[Ctx, dict]:
    """A run folder at the render stage: a ``src_rate`` rush edited at ``out_fps`` (render.fps), three pieces."""
    from rushes.stages.cut import timeline

    take = tmp_path / "take"
    take.mkdir()
    _ff(
        *("-f", "lavfi", "-i", f"testsrc2=size=320x180:rate={src_rate}", "-f", "lavfi", "-i", "sine=f=330:sample_rate=48000"),
        *("-t", 4, "-c:v", "libx264", "-preset", "ultrafast", "-g", "15", "-c:a", "aac", "-shortest", take / "take.mp4"),
    )
    prof = load("talking-head", hardware="cpu", overrides=["render.width=320", "render.height=180"])
    prof.values.update({"render.keep_mezzanine": True, **values})
    ctx = Ctx(take=take, outdir=tmp_path / "run", profile=prof)
    src_fps = float(eval(src_rate))  # noqa: S307 - a literal from the test
    ing = {"main": str(take / "take.mp4"), "cam": None, "duration": 4.0, "fps": src_fps, "offsets": {}, "warnings": []}
    ing |= {"width": 320, "height": 180, "codec": "h264", "rotation": 0, "audio_streams": 1, "audio_file": None}
    write_artifact(ctx.w("ingest.json"), "ingest", ing)
    pieces = [{"src0": 0.2, "src1": 1.13, "sids": [0]}, {"src0": 1.66, "src1": 2.5, "sids": [1]}]
    pieces += [{"src0": 2.93, "src1": 3.87, "sids": [2]}]
    runtime = timeline(pieces, out_fps)
    edl = {"engine": "words", "fps": src_fps, "out_fps": out_fps, "source": ing["main"], "pieces": pieces, "runtime": runtime}
    edl |= {"source_duration": 4.0, "cut_sentences": [], "kept_sentences": [0, 1, 2], "chapters": [], "reject": []}
    edl["warnings"] = []
    write_artifact(ctx.w("edl.json"), "edl", edl)
    plan = {"layout": "single", "fit": "pad", "pre": [], "width": 320, "height": 180, "pip": None, "plugins_skipped": []}
    write_artifact(ctx.w("picture.json"), "picture", plan)
    _ff("-f", "lavfi", "-i", f"sine=f=220:sample_rate=48000:d={runtime}", "-c:a", "pcm_f32le", ctx.w("mix.wav"))
    return ctx, edl


def _writer(ctx: Ctx, edl: dict, skip: set[int] = frozenset()) -> None:
    """A stub pixel stage (skin) on the supported path: per piece, the rush decoded on the output grid (like matte:
    piece_range at the output rate through the CFR conform), negated, handed to write_piece."""
    from rushes.media import cfr_filter

    ing = json.loads(ctx.w("ingest.json").read_text())
    out_fps = float(edl["out_fps"])
    ctx.stage = "skin"
    entries = {}
    for k, p in enumerate(from_dicts(edl["pieces"], out_fps)):
        if k in skip:
            entries[f"{k:04d}"] = mezzanine.skip_piece(p.frames, "no face")
            continue
        s0, s1 = piece_range(p, out_fps, out_fps)
        src = ctx.w("scratch") / f"src{k}.mkv"
        src.parent.mkdir(exist_ok=True)
        vf = f"{cfr_filter(out_fps)},trim=start_frame={s0}:end_frame={s1},setpts=PTS-STARTPTS,negate"
        _ff("-i", ing["main"], "-vf", vf, "-an", "-c:v", "ffv1", src)
        assert count_frames(src) == s1 - s0 == p.frames
        entries[f"{k:04d}"] = mezzanine.write_piece(ctx, k, src, p.frames, out_fps, {"src": [s0, s1]})
    mezzanine.write_manifest(ctx, out_fps, entries)
    ctx.stage = None


def _render(ctx: Ctx) -> dict:
    from rushes.stages.render import render

    render(ctx)
    return json.loads(ctx.o("master.json").read_text())


def test_25fps_rush_rendered_at_30_through_the_mezzanine(tmp_path):
    """A writer decoding a 25 fps rush on the 30 fps output grid: every piece and the master are frame-exact at 30."""
    ctx, edl = _ctx(tmp_path, "25", 30.0, **{"skin.enabled": True})
    _writer(ctx, edl)
    want = [p["f1"] - p["f0"] for p in edl["pieces"]]
    assert [count_frames(mezzanine.piece_path(ctx, k)) for k in range(3)] == want
    assert all(video_stream(probe(mezzanine.piece_path(ctx, k)))["avg_frame_rate"] == "30/1" for k in range(3))
    master = _render(ctx)
    assert master["path"] == "windows" and master["mezzanine_pieces"] == 3
    assert count_frames(ctx.o("master.mp4")) == sum(want) == round(edl["runtime"] * 30)
    assert video_stream(probe(ctx.o("master.mp4")))["avg_frame_rate"] == "30/1"


def test_render_checks_mezzanine_frames(tmp_path):
    ctx, edl = _ctx(tmp_path, "30", 30.0, **{"skin.enabled": True})
    _writer(ctx, edl)
    short = tmp_path / "short.mkv"
    _ff("-i", mezzanine.piece_path(ctx, 1), "-vf", "trim=end_frame=3", "-c:v", "ffv1", short)
    shutil.copy(short, mezzanine.piece_path(ctx, 1))  # a writer that broke the frame rule
    with pytest.raises(StageFailed) as e:
        _render(ctx)
    assert e.value.kind == "gate_failed" and "0001" in e.value.message and "output rate" in e.value.fix


def test_stale_mezzanine_ignored_without_a_writer(tmp_path):
    ctx, edl = _ctx(tmp_path, "30", 30.0, **{"graphics.enabled": True, "skin.enabled": False, "bokeh.enabled": False})
    _writer(ctx, edl)  # left over from a run with skin on
    shutil.copy(mezzanine.piece_path(ctx, 0), mezzanine.piece_path(ctx, 2))  # and wrong for piece 2
    ctx.stage = "graphics"  # an overlay forces the window path
    from rushes import overlays

    still = tmp_path / "g.png"
    _ff("-f", "lavfi", "-i", "color=c=red:s=64x64", "-frames:v", "1", still)
    overlays.register(ctx, "g", "graphic", 0.2, 0.6, (0.1, 0.1, 0.2, 0.2), still, 0)
    ctx.stage = None
    assert ctx.w("mezz.json") not in load_stages()["render"].input_paths(ctx)
    master = _render(ctx)
    assert master["path"] == "windows" and master["mezzanine_pieces"] == 0 and master["mezzanine_writer"] is None


def test_writer_enabled_without_manifest_fails(tmp_path):
    ctx, _edl = _ctx(tmp_path, "30", 30.0, **{"skin.enabled": True})
    with pytest.raises(StageFailed) as e:
        _render(ctx)
    assert "mezz.json" in e.value.message and "--from skin" in e.value.fix


def test_listed_piece_missing_fails(tmp_path):
    ctx, edl = _ctx(tmp_path, "30", 30.0, **{"skin.enabled": True})
    ctx.stage = "skin"
    n = [p["f1"] - p["f0"] for p in edl["pieces"]]
    mezzanine.write_manifest(ctx, 30.0, {"0000": {"file": "0000.mkv", "frames": n[0]}, **{
        f"{k:04d}": mezzanine.skip_piece(n[k], "no face") for k in (1, 2)}})  # fmt: skip
    ctx.stage = None
    with pytest.raises(StageFailed) as e:
        _render(ctx)
    assert "0000" in e.value.message and "missing" in e.value.message


def test_skipped_pieces_read_from_source_and_render_keyed_on_manifest(tmp_path):
    ctx, edl = _ctx(tmp_path, "30", 30.0, **{"skin.enabled": True})
    _writer(ctx, edl, skip={1})
    paths = load_stages()["render"].input_paths(ctx)
    assert ctx.w("mezz.json") in paths and ctx.w("mezz") not in paths
    assert not mezzanine.piece_path(ctx, 1).exists()
    assert _render(ctx)["mezzanine_pieces"] == 2


def test_mezzanine_served_from_range_cache_after_qa_cleanup(tmp_path):
    """qa removes work/mezz after a passed master; the next render links the pieces back from the range cache."""
    ctx, edl = _ctx(tmp_path, "30", 30.0, **{"skin.enabled": True})
    _writer(ctx, edl)
    shutil.rmtree(ctx.w("mezz"))
    assert _render(ctx)["mezzanine_pieces"] == 3
    assert mezzanine.piece_path(ctx, 0).exists()


@pytest.mark.parametrize("bad", ["count", "rate"])
def test_write_piece_refuses_wrong_frames(tmp_path, bad):
    """write_piece never converts: a source-rate result or a short piece is gate_failed with the numbers."""
    from rushes.contract import RushesError

    ctx, edl = _ctx(tmp_path, "25", 30.0, **{"skin.enabled": True})
    p = from_dicts(edl["pieces"], 30.0)[0]
    src = tmp_path / "bad.mkv"
    rate, n = ("30", p.frames - 1) if bad == "count" else ("25", p.frames)
    _ff("-f", "lavfi", "-i", f"testsrc2=size=320x180:rate={rate}", "-frames:v", n, "-c:v", "ffv1", src)
    ctx.stage = "skin"
    with pytest.raises(RushesError) as e:
        mezzanine.write_piece(ctx, 0, src, p.frames, 30.0, {})
    assert e.value.kind == "gate_failed" and f"exactly {p.frames} frames at 30 fps" in e.value.message
    assert "piece_range(p, out_fps, out_fps" in e.value.fix and not mezzanine.piece_path(ctx, 0).exists()
