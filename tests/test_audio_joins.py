"""PF2 (room tone at cuts) and PF8 (music bed): joins never drop to silence; the bed holds its duck and stays stereo."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from .conftest import has_ffmpeg

SR = 48000
FLOOR_DB = -60.0  # the synthetic take's constant room tone (RMS, dBFS)


def _take(dur: float = 6.0, seed: int = 0) -> np.ndarray:
    """Constant white room noise at FLOOR_DB with a 220 Hz tone burst ("speech") every second."""
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    x = rng.standard_normal(n) * 10 ** (FLOOR_DB / 20)
    t = np.arange(n) / SR
    for k in range(int(dur)):
        a, b = int((k + 0.2) * SR), int((k + 0.6) * SR)
        x[a:b] += 0.1 * np.sin(2 * np.pi * 220 * t[a:b]) * np.hanning(b - a)
    return x.astype(np.float32)


PIECES = [(0.1, 0.75), (1.1, 1.72), (2.05, 2.8), (3.1, 3.66), (4.1, 4.9)]  # cut in the room tone between the bursts


def _pieces(spans: list[tuple[float, float]]) -> list[dict]:
    out, t = [], 0.0
    for a, b in spans:
        out.append({"src0": a, "src1": b, "out0": round(t, 4), "out1": round(t + b - a, 4)})
        t += b - a
    return out


def _join_samples(pieces: list[dict]) -> list[int]:
    ends = np.cumsum([round(p["src1"] * SR) - round(p["src0"] * SR) for p in pieces])
    return [int(e) for e in ends[:-1]]


def _min_rms_db(y: np.ndarray, at: int, around: int = round(0.02 * SR), win: int = round(0.005 * SR)) -> float:
    seg = y[max(0, at - around) : at + around].astype(np.float64)
    if seg.ndim > 1:
        seg = seg.mean(1)
    k = len(seg) // win * win
    r = np.sqrt((seg[:k].reshape(-1, win) ** 2).mean(1)) + 1e-12
    return float(20 * np.log10(r.min()))


def _floor_db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt((x[: int(0.15 * SR)].astype(np.float64) ** 2).mean())))


# ---- PF2: joins -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["crossfade", "roomtone"])
def test_joins_never_dip_below_room_tone(mode):
    """At every join the 5 ms RMS stays within 3 dB of the take's room-tone floor (the v0.1 fade goes to digital zero)."""
    from rushes.stages.audio import splice_pcm

    x = _take()
    pieces = _pieces(PIECES)
    words = [(k + 0.2, k + 0.6) for k in range(6)]
    y = splice_pcm(x, SR, pieces, mode=mode, crossfade_ms=10, fade_ms=30, words=words)
    floor = _floor_db(x)
    assert abs(floor - FLOOR_DB) < 1.0
    for j in _join_samples(pieces):
        assert _min_rms_db(y, j) >= floor - 3.0, (mode, j / SR, _min_rms_db(y, j))


def test_fade_mode_dips_to_silence():
    """The v0.1 splice is still there (audio.joins = "fade") and is what PF2 replaces: it drops to silence at a join."""
    from rushes.stages.audio import splice_pcm

    x = _take()
    pieces = _pieces(PIECES)
    y = splice_pcm(x, SR, pieces, mode="fade", crossfade_ms=10, fade_ms=30)
    assert min(_min_rms_db(y, j) for j in _join_samples(pieces)) < FLOOR_DB - 20


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    spans=st.lists(st.tuples(st.floats(0.0, 0.6), st.floats(0.004, 0.8)), min_size=1, max_size=6),
    mode=st.sampled_from(["crossfade", "roomtone", "fade"]),
)
def test_every_piece_keeps_its_length(spans, mode):
    """Output length == the sum of each piece's own sample count, whatever the pieces (tiny, contiguous, at the edges):
    picture timing is unchanged by the join."""
    from rushes.stages.audio import splice_pcm

    x = _take(4.0)
    t, sp = 0.0, []
    for gap, d in spans:
        a = round(min(t + gap, 3.9), 4)
        b = round(min(a + d, 4.0), 4)
        if b - a < 0.002:
            continue
        sp.append((a, b))
        t = b
    if not sp:
        return
    pieces = _pieces(sp)
    y = splice_pcm(x, SR, pieces, mode=mode, crossfade_ms=10, fade_ms=30)
    assert len(y) == sum(round(p["src1"] * SR) - round(p["src0"] * SR) for p in pieces)
    assert np.isfinite(y).all() and np.abs(y).max() <= np.abs(x).max() * 1.5 + 1e-6


def test_contiguous_pieces_pass_through():
    """Two pieces that touch in the source are not crossfaded (that would add 3 dB): the samples are the source's."""
    from rushes.stages.audio import splice_pcm

    x = _take()
    pieces = _pieces([(1.0, 1.5), (1.5, 2.25)])
    y = splice_pcm(x, SR, pieces, mode="crossfade", crossfade_ms=10, fade_ms=30)
    a, b = round(1.0 * SR), round(2.25 * SR)
    mid = slice(round(0.05 * SR), len(y) - round(0.05 * SR))
    np.testing.assert_array_equal(y[mid], x[a:b][mid])


def test_tiny_pieces_clamp_the_crossfade():
    """A 12 ms piece: the handles shrink to a third of it, nothing reaches into the neighbouring material twice."""
    from rushes.stages.audio import splice_pcm

    x = _take()
    pieces = _pieces([(0.5, 0.9), (1.2, 1.212), (2.0, 2.4)])
    y = splice_pcm(x, SR, pieces, mode="crossfade", crossfade_ms=40, fade_ms=30)
    assert len(y) == sum(round(p["src1"] * SR) - round(p["src0"] * SR) for p in pieces)


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_fade_mode_matches_the_v01_ffmpeg_splice(tmp_path):
    """audio.joins = "fade" in numpy equals the v0.1 ffmpeg splice (afade + concat) to within float rounding."""
    from rushes.stages.audio import splice, splice_pcm

    x = _take()
    sf.write(tmp_path / "v.wav", x, SR, subtype="FLOAT")
    pieces = _pieces(PIECES)
    splice(tmp_path / "v.wav", pieces, 30, tmp_path / "o.wav", joins="fade")
    ref, _ = sf.read(tmp_path / "o.wav", dtype="float32")
    y = splice_pcm(x, SR, pieces, mode="fade", crossfade_ms=10, fade_ms=30)
    assert len(ref) == len(y)
    assert float(np.abs(ref - y).max()) < 1e-4


def test_room_tone_is_quiet_and_steady():
    """room_tone() returns the take's pause noise at its level (no speech, no gaps), as long as asked."""
    from rushes.audio.chain import room_tone

    x = _take()
    words = [(k + 0.2, k + 0.6) for k in range(6)]
    rt = room_tone(x, SR, words, seconds=2.0)
    assert len(rt) == 2 * SR
    lv = 20 * np.log10(np.sqrt((rt.astype(np.float64) ** 2).mean()))
    assert abs(lv - FLOOR_DB) < 2.0
    assert _min_rms_db(rt, SR, around=SR - 1) > FLOOR_DB - 4.0  # no hole anywhere in the loop


def test_room_tone_without_words_uses_the_quietest_frames():
    from rushes.audio.chain import room_tone

    rt = room_tone(_take(), SR, None, seconds=1.0)
    assert abs(20 * np.log10(np.sqrt((rt.astype(np.float64) ** 2).mean())) - FLOOR_DB) < 2.0


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_stage_crossfades_by_default(ctx_factory):
    """The audio stage with the base profile's joins: the spliced voice never drops to silence at a cut, and has exactly
    the EDL's samples."""
    from rushes.artifacts import write_artifact
    from rushes.pipeline import load_stages, run_stage
    from rushes.profiles import load

    base = load("base")
    vals = {k: v for k, v in base.values.items() if k.startswith(("audio.", "cut.", "qa."))}
    ctx = ctx_factory(**{**vals, "audio.chain": "voice", "qa.warn_only": ["pause_floor", "crest"]})
    assert ctx.p("audio.joins") == "crossfade"
    ctx.work.mkdir(parents=True, exist_ok=True)
    x = _take()
    sf.write(ctx.w("voice.wav"), x, SR, subtype="FLOAT")
    pieces = _pieces(PIECES)
    for p in pieces:
        p |= {"rush": "main", "f0": round(p["out0"] * 30), "f1": round(p["out1"] * 30), "sids": [0]}
    rt = pieces[-1]["out1"]
    edl = {"engine": "words", "fps": 30.0, "out_fps": 30.0, "source": "take.mp4", "pieces": pieces, "runtime": rt}
    edl |= {"source_duration": 6.0, "cut_sentences": [], "kept_sentences": [0], "chapters": [], "reject": [], "warnings": []}
    write_artifact(ctx.w("edl.json"), "edl", edl)
    write_artifact(ctx.w("words.json"), "words", [{"w": f"w{k}", "t0": k + 0.2, "t1": k + 0.6} for k in range(6)])
    run_stage(ctx, load_stages()["audio"])
    e, _ = sf.read(ctx.w("voice_edit.wav"), dtype="float32")
    assert len(e) == sum(round(p["src1"] * SR) - round(p["src0"] * SR) for p in pieces)
    for j in _join_samples(pieces):
        assert _min_rms_db(e, j) >= _floor_db(x) - 3.0
