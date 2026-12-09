"""Small contracts from the foundation review: one output-rate helper, exact NTSC rates, one user cache folder, and
stages declaring exactly what they read."""

from __future__ import annotations

from fractions import Fraction

import pytest

from rushes.media import fps_rational


@pytest.mark.parametrize(
    ("fps", "want"),
    [
        (29.97, Fraction(30000, 1001)),
        (29.97002997, Fraction(30000, 1001)),
        (23.976, Fraction(24000, 1001)),
        (59.94, Fraction(60000, 1001)),
        (119.88, Fraction(120000, 1001)),
        (47.952, Fraction(48000, 1001)),
        (30.0, Fraction(30)),
        (29.99, Fraction(30)),  # nearer 30 than 29.97
        (25.0, Fraction(25)),
        (24.0, Fraction(24)),
        (50.0, Fraction(50)),
    ],
)
def test_fps_rational_snaps_to_ntsc_rates(fps, want):
    assert fps_rational(fps) == want


def test_fps_rational_keeps_other_rates():
    r = fps_rational(26.89)  # an averaged VFR rate: no standard rate within 0.1 %
    assert abs(float(r) - 26.89) < 1e-3 and r.denominator <= 1001
    assert fps_rational(12.5) == Fraction(25, 2)


def test_output_fps_one_helper():
    from rushes.timeline import output_fps

    assert output_fps({"out_fps": 30.0, "fps": 25.0}) == 30.0
    assert output_fps({"fps": 25.0}) == 25.0
    assert output_fps({}, {"fps": 24.0}) == 24.0
    assert output_fps({}) == 30.0


def test_one_user_cache_dir(monkeypatch, tmp_path):
    from rushes import hardware, models, range_cache, util

    monkeypatch.delenv("RUSHES_CACHE", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert util.user_cache_dir() == tmp_path / "xdg" / "rushes"
    assert range_cache.default_root() == tmp_path / "xdg" / "rushes" / "range"
    monkeypatch.delenv("RUSHES_MODELS", raising=False)
    assert models.models_dir() == tmp_path / "xdg" / "rushes" / "models"
    assert not hasattr(hardware, "CACHE")  # the encoder probe cache follows the same folder
    assert hardware.encoder_probe_file() == tmp_path / "xdg" / "rushes" / "encoder_probe.json"
    monkeypatch.setenv("RUSHES_CACHE", str(tmp_path / "rc"))
    assert hardware.encoder_probe_file() == tmp_path / "rc" / "encoder_probe.json"


def test_stages_declare_what_they_read():
    from rushes.pipeline import load_stages

    st = load_stages()
    assert "render.audio_bitrate" in st["shorts"].reads  # shorts encodes through the render's encoder settings
    assert "hardware" not in st["render"].reads  # narrowed: only the keys render reads
    assert {"hardware.accel", "hardware.codec", "hardware.quality"} <= set(st["render"].reads)
    assert {"hardware.accel", "hardware.codec", "hardware.quality"} <= set(st["shorts"].reads)
    assert "hardware" not in st["shorts"].reads


@pytest.mark.e2e
def test_shorts_carry_the_masters_colour_tags(sample_run):
    from rushes.media import probe, video_stream

    out = sample_run.out / "out"
    tags = ("color_space", "color_primaries", "color_transfer", "color_range")
    master = video_stream(probe(out / "master.mp4"))
    short = video_stream(probe(out / "short_1.mp4"))
    assert [short.get(k) for k in tags] == [master.get(k) for k in tags] and master.get("color_space")
