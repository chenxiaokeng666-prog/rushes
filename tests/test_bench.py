"""bench: per engine and backend speed, memory, stability and halo of a matte on a clip (DESIGN 13, ADR 0009)."""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest

from rushes.engines.matte import MATTE, fake_engine
from rushes.picture.halo import halo_score

from .conftest import has_ffmpeg

ffmpeg_only = pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
FIELDS = ("engine", "backend", "status", "frames", "fps", "peak_rss_gb", "stability", "halo", "wall_s")


@pytest.fixture
def clip(tmp_path):
    """A static scene (so every frame pair counts for stability): a bright disc on a dark background, lossless."""
    p = tmp_path / "clip.mp4"
    graph = "color=c=0x202020:s=160x90:r=30,drawbox=x=50:y=15:w=60:h=60:color=0xe0e0e0:t=fill"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", graph, "-t", "1", "-c:v", "libx264", "-qp", "0", p],
        check=True,
        capture_output=True,
    )
    return p


@pytest.fixture
def fakes():
    made = []

    def make(pattern, id, **manifest):  # noqa: A002
        eng = fake_engine(pattern, id=id)
        if manifest:
            from dataclasses import replace

            eng.manifest = replace(eng.manifest, **manifest)
        MATTE.register(eng)
        made.append(eng)
        return eng

    yield make
    for e in made:
        MATTE._engines.pop(e.manifest.id, None)


@ffmpeg_only
def test_bench_with_fake_engines_reports_all_fields(clip, fakes, tmp_path):
    from rushes.bench import bench

    fakes("disc", "matte/fake-steady")
    fakes("flicker", "matte/fake-flicker")
    gpu = fakes("disc", "matte/fake-gpu", backends=("cuda", "cpu"))
    gpu.prober(lambda b: b == "cpu")  # listed for CUDA, no provider on this machine
    out = tmp_path / "bench"
    res = bench("matte", ["matte/fake-steady", "matte/fake-flicker", "matte/fake-gpu"], clip, out)

    rows = {(r["engine"], r["backend"]): r for r in res["rows"]}
    for key in (("matte/fake-steady", "cpu"), ("matte/fake-flicker", "cpu"), ("matte/fake-gpu", "cpu")):
        r = rows[key]
        assert all(f in r for f in FIELDS), r
        assert r["status"] == "ok" and r["frames"] == 30
        assert r["fps"] > 0 and r["wall_s"] > 0 and r["peak_rss_gb"] > 0
        assert r["rtf"] == pytest.approx(r["wall_s"] / res["clip"]["seconds"], rel=1e-3)
        assert 0.0 <= r["halo"] <= 1.0
    assert rows[("matte/fake-steady", "cpu")]["stability"] == 0.0
    assert rows[("matte/fake-flicker", "cpu")]["stability"] > 0.0005  # the flicker pattern flips pixels
    g = rows[("matte/fake-gpu", "gpu")]  # a row that cannot run is reported "not run", never dropped
    assert g["status"] == "not_run" and "no GPU execution provider" in g["reason"] and g["fps"] is None
    assert json.loads((out / "bench-matte.json").read_text())["rows"] == res["rows"]


def test_halo_score_grows_with_background_in_the_edge_band():
    """Source: bright subject (0.8) on dark background (0.2). An exact matte scores near 0; one that stretches 4 px
    into the background (a halo) scores clearly higher; the score is normalised (0..1)."""
    h, w = 120, 160
    luma = np.full((h, w), 0.2, np.float32)
    luma[:, 60:100] = 0.8
    exact = np.zeros((h, w), np.float32)
    exact[:, 60:100] = 1.0
    wide = np.zeros((h, w), np.float32)
    wide[:, 56:104] = 1.0
    good, bad = halo_score(exact, luma), halo_score(wide, luma)
    assert good is not None and bad is not None
    assert good < 0.1 and bad > 3 * good and 0 <= bad <= 1
    assert halo_score(np.ones((h, w), np.float32), luma) is None  # no edge: no score


@ffmpeg_only
def test_bench_writes_partial_json_after_each_engine(clip, fakes, tmp_path, monkeypatch):
    """A stopped run keeps the finished rows: after engine one the JSON file already exists with that row."""
    import rushes.bench as b

    fakes("disc", "matte/fake-one")
    fakes("disc", "matte/fake-two")
    out = tmp_path / "bench"
    seen: list[list[str]] = []
    real = b.measure

    def spy(*a, **k):
        f = out / "bench-matte.json"
        seen.append([r["engine"] for r in json.loads(f.read_text())["rows"]] if f.exists() else [])
        return real(*a, **k)

    monkeypatch.setattr(b, "measure", spy)
    b.bench("matte", ["matte/fake-one", "matte/fake-two"], clip, out)
    assert seen == [[], ["matte/fake-one"]]
