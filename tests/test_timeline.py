"""Timeline: frame-exact pieces, take <-> output time mapping, majority word inclusion, VFR conform."""

from __future__ import annotations

import json
import re
from pathlib import Path

import jsonschema
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from rushes.timeline import Piece, frame_pieces, to_output, to_take, words_in_pieces

from .conftest import has_ffmpeg

FPS = [23.976, 24, 25, 29.97, 30, 50, 59.94, 60]
SCHEMA = Path(__file__).resolve().parents[1] / "src" / "rushes" / "data" / "schema" / "artifacts" / "edl.json"


def test_video_offset_combines_audio_sync_and_picture_delay_once():
    from rushes.timeline import video_offset_s

    ing = {
        "offsets": {"cam": 0.2},
        "video_delays": {"cam": {"video_delay_ms": 300, "source": "measured"}},
    }
    assert video_offset_s(ing, "cam") == pytest.approx(0.5)
    assert video_offset_s(ing, "main") == 0.0


@pytest.mark.parametrize("fps", [30.0, 30000 / 1001])
@pytest.mark.parametrize(("delay_ms", "extra"), [(300, 9), (-300, 0)])
def test_video_delay_tail_clone_covers_positive_shift_at_integer_and_ntsc_rates(fps, delay_ms, extra):
    from rushes.timeline import video_tail_clone_frames

    ing = {"video_delays": {"main": {"video_delay_ms": delay_ms, "source": "override"}}}
    assert video_tail_clone_frames(ing, "main", fps) == 2 + extra


def _spans(parts: list[tuple[float, float]], start: float) -> list[tuple[float, float]]:
    out, t = [], start
    for gap, dur in parts:
        t += gap
        out.append((t, t + dur))
        t += dur
    return out


@st.composite
def pieces_strategy(draw, max_size: int = 12) -> list[tuple[float, float]]:
    """Sorted, non-overlapping kept spans in take time (gaps may be zero: abutting pieces)."""
    parts = draw(
        st.lists(st.tuples(st.floats(0, 3, allow_nan=False), st.floats(0.05, 5, allow_nan=False)), min_size=1, max_size=max_size)
    )
    return _spans(parts, draw(st.floats(0, 10, allow_nan=False)))


@st.composite
def words_and_pieces(draw) -> tuple[list[dict], list[Piece]]:
    spans = draw(pieces_strategy(max_size=6))
    end = spans[-1][1] + 1.0
    n = draw(st.integers(0, 25))
    words, t = [], draw(st.floats(0, 2, allow_nan=False))
    for i in range(n):  # speech: ordered, non-overlapping words (gaps may be zero)
        t0 = t + draw(st.floats(0, 1.0, allow_nan=False))
        d = draw(st.floats(0.01, 1.5, allow_nan=False))
        words.append({"i": i, "w": f"w{i}", "t0": t0, "t1": t0 + d})
        t = t0 + d
        if t > end:
            break
    return words, frame_pieces(spans, draw(st.sampled_from(FPS)))


def _inside(w: dict, ps: list[Piece]) -> float:
    return sum(max(0.0, min(w["t1"], p.src1) - max(w["t0"], p.src0)) for p in ps)


@settings(max_examples=150, deadline=None)
@given(pieces_strategy(), st.sampled_from(FPS))
@example([(0.0, 0.25), (0.25, 0.35)], 50)  # x.5 frame boundaries: float rounding must not fail the one-frame bound
def test_frames_sum_to_runtime(spans, fps):
    ps = frame_pieces(spans, fps)
    assert sum(p.f1 - p.f0 for p in ps) == round(ps[-1].out1 * fps)
    assert all(p.f0 == round(p.out0 * fps) for p in ps)
    assert all(p.f1 == round(p.out1 * fps) for p in ps)
    assert ps[0].out0 == 0.0 and all(a.out1 == b.out0 and a.f1 == b.f0 for a, b in zip(ps, ps[1:]))
    assert all(p.rush == "main" for p in ps)
    assert all(abs((p.out1 - p.out0) - (p.src1 - p.src0)) < 1e-5 for p in ps)  # 1:1 speed in v0.2
    assert all(abs(p.frames - (p.src1 - p.src0) * fps) <= 1 + 1e-6 for p in ps)  # each piece within one frame of its length


@settings(max_examples=150, deadline=None)
@given(pieces_strategy(), st.floats(0, 1), st.sampled_from(FPS))
def test_take_output_roundtrip(spans, u, fps):
    ps = frame_pieces(spans, fps)
    k = min(int(u * len(ps)), len(ps) - 1)
    frac = min(u * len(ps) - k, 0.999)  # strictly inside: a cut instant belongs to two pieces
    p = ps[k]
    t = p.src0 + frac * (p.src1 - p.src0)
    o = to_output(ps, t)
    assert o is not None and p.out0 - 1e-6 <= o <= p.out1 + 1e-6
    back = to_take(ps, o)
    assert back is not None and abs(back - t) <= 1e-5


def test_mapping_outside_pieces_is_none():
    ps = frame_pieces([(1.0, 2.0), (3.0, 4.0)], 30)
    assert to_output(ps, 2.5) is None and to_output(ps, 0.5) is None and to_output(ps, 4.5) is None
    assert to_take(ps, -0.1) is None and to_take(ps, 2.1) is None
    assert to_output(ps, 3.0) == pytest.approx(1.0) and to_take(ps, 1.0) == pytest.approx(3.0)  # cut instant: next piece


@settings(max_examples=150, deadline=None)
@given(words_and_pieces())
def test_caption_words_are_majority_inside(wp):
    words, ps = wp
    got = words_in_pieces(words, ps)
    by_w = {w["w"]: w for w in words}
    for t0, t1, w in got:
        assert t1 > t0 and 0 <= t0 and t1 <= ps[-1].out1
        assert abs((t1 - t0) - _inside(by_w[w], ps)) <= 1e-5  # output length == kept part of the word
    assert all(a[1] <= b[0] + 1e-5 and a[0] < b[0] for a, b in zip(got, got[1:]))  # ordered, non-overlapping
    kept = {w for _, _, w in got}
    for w in words:  # kept iff at least half of the word lies inside kept pieces
        assert (w["w"] in kept) == (_inside(w, ps) + 1e-9 >= 0.5 * (w["t1"] - w["t0"]))


def test_straddling_word_kept_when_mostly_inside():
    ps = frame_pieces([(0.0, 1.0), (2.0, 3.0)], 30)
    w = [{"i": 0, "w": "edge", "t0": 0.8, "t1": 1.1}]  # 2/3 inside: v0.1 dropped it
    assert words_in_pieces(w, ps) == [[pytest.approx(0.8), pytest.approx(1.0), "edge"]]
    half = [{"i": 0, "w": "half", "t0": 0.8, "t1": 1.2}]  # exactly half inside: kept
    assert [x[2] for x in words_in_pieces(half, ps)] == ["half"]


def test_word_spanning_cut_between_kept_pieces_is_contiguous():
    ps = frame_pieces([(0.0, 1.0), (1.4, 3.0)], 30)
    w = [{"i": 0, "w": "across", "t0": 0.7, "t1": 1.6}]  # 0.3 + 0.2 of 0.9 inside
    assert words_in_pieces(w, ps) == [[pytest.approx(0.7), pytest.approx(1.2), "across"]]


def test_removed_word_never_in_captions():
    from rushes.stages.captions import output_words

    ps = frame_pieces([(0.0, 1.0), (2.0, 3.0)], 30)
    words = [
        {"i": 0, "w": "kept", "t0": 0.2, "t1": 0.6},
        {"i": 1, "w": "removed", "t0": 0.8, "t1": 1.3},  # 40 % inside
        {"i": 2, "w": "also", "t0": 2.1, "t1": 2.5},
    ]
    assert [x[2] for x in words_in_pieces(words, ps)] == ["kept", "also"]
    dicts = [{"src0": p.src0, "src1": p.src1, "out0": p.out0, "out1": p.out1} for p in ps]
    assert all("emoved" not in x[2] for x in output_words(words, dicts))


def test_tiny_pieces_fade_clamped(tmp_path):
    """A take under 3 s of speech: a valid one-piece EDL, and fades shrink to a third of a tiny piece."""
    from rushes.pipeline import Ctx
    from rushes.profiles import load
    from rushes.stages.audio import splice_graph
    from rushes.stages.cut import build_edl

    ctx = Ctx(take=tmp_path, outdir=tmp_path / "run", profile=load("talking-head", hardware="cpu"))
    words = [{"i": 0, "w": "Hi", "t0": 0.30, "t1": 0.45, "p": 0.9}, {"i": 1, "w": "there.", "t0": 0.50, "t1": 0.80, "p": 0.9}]
    sents = [{"id": 0, "t0": 0.30, "t1": 0.80, "w0": 0, "w1": 1, "text": "Hi there."}]
    ing = {"main": str(tmp_path / "take.mp4"), "duration": 1.2, "fps": 29.97}
    for name, obj in (("words.json", words), ("sentences.json", sents), ("ingest.json", ing)):
        ctx.w(name).write_text(json.dumps(obj))
    edl = build_edl(ctx)
    assert len(edl["pieces"]) == 1 and not edl["reject"]
    p = edl["pieces"][0]
    assert p["rush"] == "main" and p["f0"] == 0 and p["f1"] == round(p["out1"] * 29.97) == round(edl["runtime"] * 29.97)
    assert {"src0", "src1", "out0", "out1", "sids"} <= set(p)  # v0.1 fields kept
    jsonschema.validate(edl, json.loads(SCHEMA.read_text()))

    tiny = [{"src0": 0.0, "src1": 0.06, "out0": 0.0, "out1": 0.06}, {"src0": 1.0, "src1": 2.0, "out0": 0.06, "out1": 1.06}]
    g = splice_graph(tiny, 30)
    fades = [float(x) for x in re.findall(r"afade=t=in:d=([\d.]+)", g)]
    assert fades == [pytest.approx(0.02), pytest.approx(0.03)]


def _ff(*args):
    import subprocess

    return subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True, capture_output=True)


def _count_frames(path: Path, vf: str) -> int:
    import subprocess

    md5 = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vf", vf, "-f", "framemd5", "-"], capture_output=True, text=True, check=True
    ).stdout
    return sum(1 for ln in md5.splitlines() if ln and not ln.startswith("#"))


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_conformed_frame_count_uses_video_timestamps_not_container_duration(tmp_path):
    from rushes.media import conformed_frame_count

    tail = tmp_path / "audio-tail.mp4"
    _ff(
        *(
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x36:rate=30:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2.1",
        ),
        *("-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac"),
        tail,
    )
    assert conformed_frame_count(tail, 30.0) == 60

    vfr = tmp_path / "vfr.mp4"
    _ff(
        *(
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x36:rate=40",
            "-t",
            "3",
            "-vf",
            "setpts=(floor(N/2)*0.075+mod(N\\,2)*0.05)/TB",
            "-fps_mode",
            "vfr",
        ),
        *("-c:v", "libx264", "-preset", "ultrafast"),
        vfr,
    )
    assert conformed_frame_count(vfr, 30.0) == 89


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_vfr_source_conformed_and_frames_sum(tmp_path):
    from rushes.media import cfr_filter, detect_vfr
    from rushes.pipeline import Ctx
    from rushes.profiles import load
    from rushes.stages.ingest import ingest

    take = tmp_path / "take"
    take.mkdir()
    src = take / "phone.mp4"
    _ff(
        *("-f", "lavfi", "-i", "testsrc2=size=160x120:rate=40", "-f", "lavfi", "-i", "sine=f=440:sample_rate=48000"),
        *("-t", "3", "-vf", "setpts='(floor(N/2)*0.075+mod(N,2)*0.05)/TB'", "-fps_mode", "vfr"),
        *("-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", src),
    )
    ctx = Ctx(take=take, outdir=tmp_path / "run", profile=load("talking-head", hardware="cpu"))
    ingest(ctx)
    ing = json.loads(ctx.w("ingest.json").read_text())
    assert ing["vfr"] is True and any("variable frame rate" in w for w in ing["warnings"])
    fps = ing["fps"]
    assert 0 < fps < 0.8 * 40  # the probed average rate (ffmpeg versions differ), well below the 40 fps container rate

    # first decode that needs frames: conform to CFR at the probed average rate
    cfr = tmp_path / "cfr.mkv"
    _ff("-i", src, "-vf", cfr_filter(fps), "-c:v", "ffv1", "-an", cfr)
    assert detect_vfr(cfr)[0] is False
    ps = frame_pieces([(0.31, 1.07), (1.5, 2.42)], fps)
    assert sum(p.f1 - p.f0 for p in ps) == round(ps[-1].out1 * fps)
    got = 0
    for p in ps:  # every piece's frames exist in the conformed source at its frame index
        a = round(p.src0 * fps)
        got += _count_frames(cfr, f"trim=start_frame={a}:end_frame={a + p.f1 - p.f0}")
    assert got == round(ps[-1].out1 * fps)


@st.composite
def tiny_spans(draw) -> tuple[list[tuple[float, float]], float]:
    """Kept spans with some shorter than one frame (they round to zero output frames)."""
    parts = draw(
        st.lists(
            st.tuples(st.floats(0, 1, allow_nan=False), st.one_of(st.floats(0.001, 0.05), st.floats(0.05, 3))),
            min_size=1,
            max_size=12,
        )
    )
    return _spans(parts, draw(st.floats(0, 5, allow_nan=False))), draw(st.sampled_from(FPS))


@settings(max_examples=200, deadline=None)
@given(tiny_spans())
def test_zero_frame_pieces_dropped(case):
    """build_edl places pieces with cut.place: no piece with zero output frames survives, frames still sum exactly."""
    from rushes.stages.cut import place

    spans, fps = case
    pieces = place([{"src0": a, "src1": b, "sids": []} for a, b in spans], fps)
    assert all(p["f1"] > p["f0"] for p in pieces)
    if pieces:
        assert pieces[0]["out0"] == 0.0 and all(a["out1"] == b["out0"] for a, b in zip(pieces, pieces[1:]))
        assert sum(p["f1"] - p["f0"] for p in pieces) == round(pieces[-1]["out1"] * fps)
    kept = {(p["src0"], p["src1"]) for p in pieces}
    for a, b in spans:  # only zero-frame pieces are dropped
        if round((b - a) * fps) >= 2:
            assert (a, b) in kept
