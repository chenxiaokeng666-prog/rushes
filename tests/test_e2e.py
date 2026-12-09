"""End-to-end: the CC0 sample take through every stage on CPU, then the cache behaviour."""

import json
from pathlib import Path

import jsonschema
import pytest

from rushes.cli import main
from rushes.media import count_frames
from rushes.pipeline import Ctx, load_state, run
from rushes.profiles import load

from .conftest import has_ffmpeg

pytestmark = [pytest.mark.e2e, pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")]


def test_sample_take_end_to_end(sample_take, tmp_path):
    out = tmp_path / "out"
    rc = main(
        [
            "run",
            str(sample_take),
            "--profile",
            "talking-head",
            "--hardware",
            "cpu",
            "--out",
            str(out),
            "--set",
            "render.width=640",
            "--set",
            "render.height=360",
            "--json",
        ]
    )
    assert rc == 0
    qa = json.loads((out / "out" / "qa.json").read_text())
    assert qa["pass"], qa["failed"]
    edl = json.loads((out / "work" / "edl.json").read_text())
    schema = Path(__file__).resolve().parents[1] / "src" / "rushes" / "data" / "schema" / "artifacts" / "edl.json"
    jsonschema.validate(edl, json.loads(schema.read_text()))
    assert sum(p["f1"] - p["f0"] for p in edl["pieces"]) == round(edl["runtime"] * edl["out_fps"])
    assert count_frames(out / "out" / "master.mp4") == sum(p["f1"] - p["f0"] for p in edl["pieces"])  # frame-exact master
    assert qa["gates"]["frame_count"]
    assert edl["runtime"] < edl["source_duration"] * 0.75  # pauses, retakes, filler and editor talk removed
    assert {2, 4, 6} <= set(edl["cut_sentences"])  # the false start, "Um." and "let me say that again"
    meta = json.loads((out / "out" / "meta.json").read_text())
    assert meta["status"]["privacyStatus"] == "private"
    for f in ("master.mp4", "captions.srt", "captions.vtt", "thumbnail_1.jpg", "short_1.mp4", "contact.jpg"):
        assert (out / "out" / f).exists(), f

    # second run: everything cached
    prof = load("talking-head", hardware="cpu", overrides=["render.width=640", "render.height=360"])
    ctx = Ctx(take=sample_take, outdir=out, profile=prof)
    before = load_state(ctx)["stages"]
    assert run(ctx)
    after = load_state(ctx)["stages"]
    assert all(after[k]["at"] == before[k]["at"] for k in before)

    # change one captions key: words/cut/audio stay cached, captions and everything after re-run
    prof2 = load("talking-head", hardware="cpu", overrides=["render.width=640", "render.height=360", "captions.max_chars=20"])
    ctx2 = Ctx(take=sample_take, outdir=out, profile=prof2)
    assert run(ctx2)
    st = load_state(ctx2)["stages"]
    for k in ("ingest", "transcribe", "retakes", "plan", "cut", "audio"):
        assert st[k]["at"] == after[k]["at"], f"{k} should be cached"
    assert st["captions"]["at"] != after["captions"]["at"]


def test_publish_dry_run_is_private(sample_take, tmp_path):
    out = tmp_path / "o"
    assert (
        main(
            [
                "run",
                str(sample_take),
                "--hardware",
                "cpu",
                "--out",
                str(out),
                "--set",
                "render.width=640",
                "--set",
                "render.height=360",
                "--set",
                "shorts.count=0",
                "--set",
                "thumbnails.count=1",
            ]
        )
        == 0
    )
    assert main(["publish", str(sample_take), "--hardware", "cpu", "--out", str(out), "--dry-run"]) == 0
    assert main(["publish", str(sample_take), "--hardware", "cpu", "--out", str(out), "--dry-run", "--privacy", "public"]) == 4
