import pytest

from rushes.stages.captions import STOP, bare, chunk_words, cue_end, cue_times, output_words

from .conftest import has_ffmpeg


def mk(text, start=0.0, step=0.3):
    return [[round(start + i * step, 2), round(start + i * step + 0.25, 2), w] for i, w in enumerate(text.split())]


def test_chunks_respect_max_chars_and_never_end_on_function_word():
    ws = mk(
        "So this is a fairly long sentence that has to be split into several readable caption chunks for the viewer and the end."
    )
    chunks = chunk_words(ws, max_chars=32, lines=1)
    for c in chunks[:-1]:
        assert len(" ".join(x[2] for x in c)) <= 36
        assert bare(c[-1][2]) not in STOP or c[-1][2].endswith((".", "?", "!"))


def test_pause_breaks_chunk():
    ws = mk("First part here") + mk("second part here.", start=3.0)
    chunks = chunk_words(ws, 40, 1)
    assert len(chunks) == 2


def test_cues_never_overlap():
    ws = mk("one two three four five six seven eight nine ten eleven twelve thirteen.", step=0.2)
    chunks = chunk_words(ws, 12, 1)
    times = cue_times(chunks)
    for i in range(len(chunks) - 1):
        assert cue_end(chunks, i) == times[i][1] < times[i + 1][0]  # 30 chars/s: minimums push the next cue, never overlap
    assert any("late" in f for *_, f in times)


def test_output_words_map_and_capitalise():
    words = [
        {"i": 0, "w": "hello", "t0": 1.0, "t1": 1.3},
        {"i": 1, "w": "cut", "t0": 2.0, "t1": 2.2},
        {"i": 2, "w": "world", "t0": 4.0, "t1": 4.4},
    ]
    pieces = [{"src0": 0.8, "src1": 1.6, "out0": 0.0, "out1": 0.8}, {"src0": 3.8, "src1": 4.7, "out0": 0.8, "out1": 1.7}]
    ow = output_words(words, pieces)
    assert [w[2] for w in ow] == ["Hello", "world."]
    assert abs(ow[0][0] - 0.2) < 1e-6 and abs(ow[1][0] - 1.0) < 1e-6


def test_cue_records_carry_their_source_word_range():
    from rushes.stages.captions import cue_records, source_indices

    words = [
        {"i": 0, "w": "hello", "t0": 1.0, "t1": 1.3},
        {"i": 1, "w": "cut", "t0": 2.0, "t1": 2.2},
        {"i": 2, "w": "big", "t0": 4.0, "t1": 4.2},
        {"i": 3, "w": "world.", "t0": 4.3, "t1": 4.6},
    ]
    pieces = [{"src0": 0.8, "src1": 1.6, "out0": 0.0, "out1": 0.8}, {"src0": 3.8, "src1": 4.7, "out0": 0.8, "out1": 1.7}]
    ow = output_words(words, pieces)
    idx = source_indices(words, pieces)
    assert idx == [0, 2, 3] and len(idx) == len(ow)
    chunks = chunk_words(ow, 9, 1)  # "Hello big" fits a 9-char line; "world." does not join it
    recs = cue_records(chunks, idx, 9, 1)
    assert [(r["w0"], r["w1"]) for r in recs] == [(0, 2), (3, 3)]  # word 1 was cut: the first cue skips it
    assert (
        recs[0]["text"] == "Hello big"
        and recs[1]["text"] == "world."
        and recs[0]["t0"] == ow[0][0]
        and recs[-1]["t1"] == cue_end(chunks, 1)
    )


def _hl_cfg(**kw):
    cap = {"style": "highlight", "max_chars": 18, "lines": 1, "size": 0.12, "position": 0.6, "outline": 0.035}
    cap.update(kw)
    return {"captions": cap, "brand": {"accent_color": "#FFD400", "text_color": "#FFFFFF"}}


def _hl_events():
    from rushes.stages.captions import build_subs

    ws = [[0.0, 0.4, "Wide"], [0.5, 0.9, "mmm"], [1.0, 1.4, "line."]]
    return build_subs([ws], _hl_cfg(), 640, 360)


def test_highlight_never_uses_bold():
    subs = _hl_events()
    assert len(subs) == 3
    for ev in subs:
        assert "\\b1" not in ev.text and "\\b0" not in ev.text
        assert "\\1c&H0000D4FF&" in ev.text  # the active word: accent colour (ASS is BGR)


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_highlight_line_width_identical_across_states(tmp_path):
    """Render each highlight state with libass and measure the lit box: a colour-only highlight never moves the line."""
    import subprocess

    import numpy as np

    subs = _hl_events()
    ass = tmp_path / "hl.ass"
    subs.save(str(ass))
    boxes = []
    for ev in subs:
        t = (ev.start + ev.end) / 2000
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=640x360:r=25:d=2", "-ss", f"{t:.3f}"]
            + ["-vf", f"ass={ass}", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
            capture_output=True,
            check=True,
        ).stdout
        g = np.frombuffer(raw, np.uint8).reshape(360, 640)
        cols = np.where((g > 40).any(axis=0))[0]
        rows = np.where((g > 40).any(axis=1))[0]
        assert cols.size and rows.size
        boxes.append((int(cols[0]), int(cols[-1]), int(rows[0]), int(rows[-1])))
    assert len(set(boxes)) == 1, boxes
