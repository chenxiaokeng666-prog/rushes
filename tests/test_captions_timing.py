"""PF4: caption timing to reading standards (minimum/maximum duration, 2-frame gaps, CPS as merge/split rules)."""

import math

from hypothesis import given, settings
from hypothesis import strategies as st

from rushes.stages.captions import Reading, build_subs, chunk_words, cue_times

R = Reading()


def mk(text, start=0.0, step=0.3, dur=0.25):
    return [[round(start + i * step, 3), round(start + i * step + dur, 3), w] for i, w in enumerate(text.split())]


def text(c):
    return " ".join(x[2] for x in c)


def frames(t, fps=R.fps):
    return round(t * fps)


def test_defaults_follow_reading_standards():
    assert (R.min_s, R.max_s, R.max_cps, R.gap_frames, R.pause_s) == (0.83, 7.0, 17.0, 2, 0.5)


def test_pause_split_is_half_a_second():
    near = mk("We went out", step=0.3) + mk("and came back.", start=1.2, step=0.3)  # 0.35 s pause: one phrase
    assert len(chunk_words(near, 40, 1)) == 1
    far = mk("We went out", step=0.3) + mk("and came back.", start=1.5, step=0.3)  # 0.65 s pause: two
    assert len(chunk_words(far, 40, 1)) == 2


def test_flash_cue_extends_into_the_gap():
    ws = [[0.0, 0.05, "Hi."], [3.0, 3.4, "Next"], [3.5, 3.9, "line."]]
    chunks = chunk_words(ws, 32, 1)
    times = cue_times(chunks)
    assert len(chunks) == 2
    t0, t1, flags = times[0]
    assert t1 - t0 >= 0.83 - 1e-3 and not flags


def test_flash_cue_between_close_neighbours_merges():
    ws = mk("This is the first part.", step=0.3) + [[1.75, 1.8, "Yes."]] + mk("Then more.", start=2.4)
    chunks = chunk_words(ws, 32, 1)
    assert all(t1 - t0 >= 0.83 - 1e-3 for t0, t1, _ in cue_times(chunks))
    assert not any(text(c) == "Yes." for c in chunks)  # merged with a neighbour, not a flash


def test_long_cue_splits_under_max_duration():
    ws = mk("so we waited and waited and then waited more.", step=1.2, dur=1.1)  # slow: 10.7 s of words, < 0.5 s gaps
    chunks = chunk_words(ws, 80, 1)
    assert len(chunks) >= 2
    for t0, t1, _ in cue_times(chunks):
        assert t1 - t0 <= 7.0 + 1e-3


def test_small_gaps_chain_to_two_frames_and_fade_only_at_block_edges():
    ws = mk("First line here.", step=0.3) + mk("Second one now.", start=1.3) + mk("Far away later.", start=8.0)
    chunks = chunk_words(ws, 20, 1)
    times = cue_times(chunks)
    assert len(chunks) == 3
    assert frames(times[1][0]) - frames(times[0][1]) == 2  # chained
    cfg = {
        "captions": {"style": "clean", "max_chars": 20, "lines": 1, "size": 0.05, "position": 0.9, "outline": 0.03},
        "brand": {},
    }
    ev = list(build_subs(chunks, cfg, 640, 360))
    assert "\\fad(80,0)" in ev[0].text  # block start: fade in only
    assert "\\fad(0,80)" in ev[1].text  # block end: fade out only
    assert "\\fad(80,80)" in ev[2].text  # alone: both


def test_a_two_cue_flash_sequence_never_overlaps():
    ws = [[0.0, 0.05, "aaaaaaaaaaaaaaaa"], [0.1, 0.15, "bbbbbbbbbbbbbbbb"], [0.2, 0.25, "cccccccccccccccc."]]
    chunks = chunk_words(ws, 16, 1)
    times = cue_times(chunks)
    for (_, a1, _), (b0, _, _) in zip(times, times[1:]):
        assert frames(b0) - frames(a1) >= 2
    assert all(t1 - t0 >= 0.83 - 1e-3 for t0, t1, _ in times)
    assert any("fast" in f for *_, f in times)  # 48 chars of speech in 0.25 s: flagged, not hidden


# ----------------------------------------------------------------------------------------------------- properties
WORD = st.text(alphabet="abcdefghij", min_size=1, max_size=12)


@st.composite
def speech(draw, slow=False):
    n = draw(st.integers(1, 40))
    ws, t = [], draw(st.floats(0, 5))
    for i in range(n):
        w = draw(WORD) + ("." if draw(st.integers(0, 6)) == 0 or i == n - 1 else "")
        if slow:  # no faster than the limit: each word alone could stand as a readable cue
            slot = max(R.min_s, (len(w) + 1) / R.max_cps) + R.gap_frames / R.fps + 0.05 + draw(st.floats(0, 1.0))
            dur = draw(st.floats(0.02, 1.0)) * slot * 0.9
        else:
            dur = draw(st.floats(0.01, 1.5))
            slot = dur + draw(st.floats(0.0, 1.2))
        ws.append([round(t, 3), round(t + dur, 3), w])
        t += slot
    return ws


def _check_bounds(ws, chunks, times, rules=R):
    assert [w for c in chunks for w in c] == ws  # every word once, in order
    for (t0, t1, flags), c in zip(times, chunks):
        assert rules.min_s - 1e-3 <= t1 - t0 <= rules.max_s + 1e-3, (t0, t1, text(c))
        cps = len(text(c)) / (t1 - t0)
        assert cps <= rules.max_cps + 1e-6 or "fast" in flags
        if "fast" in flags:
            assert cps > rules.max_cps
    for (_, a1, _), (b0, _, _) in zip(times, times[1:]):
        assert frames(b0, rules.fps) - frames(a1, rules.fps) >= rules.gap_frames


@settings(max_examples=300, deadline=None)
@given(speech(), st.sampled_from([(32, 1), (18, 2), (42, 1)]), st.sampled_from([25.0, 30.0, 60.0]))
def test_every_cue_within_bounds(ws, shape, fps):
    rules = Reading(fps=fps)
    chunks = chunk_words(ws, *shape, rules=rules)
    _check_bounds(ws, chunks, cue_times(chunks, rules), rules)


@settings(max_examples=200, deadline=None)
@given(speech())
def test_fast_flag_means_the_speech_is_too_fast(ws):
    """A cue is flagged only when no rule could fit it: it starts late (a neighbour needed its minimum), or its own
    window up to the next cue is too short for its characters at the limit."""
    chunks = chunk_words(ws, 32, 1)
    times = cue_times(chunks)
    for i, ((_, _, flags), c) in enumerate(zip(times, chunks)):
        if "fast" not in flags or "late" in flags:
            continue
        nxt = chunks[i + 1][0][0] if i + 1 < len(chunks) else math.inf
        window = (frames(nxt) - R.gap_frames - frames(c[0][0])) / R.fps
        assert len(text(c)) / R.max_cps > min(window, R.max_s) - 1.5 / R.fps


@settings(max_examples=200, deadline=None)
@given(speech(slow=True))
def test_speech_within_the_limit_is_never_flagged(ws):
    chunks = chunk_words(ws, 32, 1)
    times = cue_times(chunks)
    _check_bounds(ws, chunks, times)
    assert not any(f for *_, f in times), [(text(c), t) for c, t in zip(chunks, times) if t[2]]


# ------------------------------------------------------------------------------------------------------ lint and qa
def test_caption_timing_lint_catches_flash_gap_and_speed():
    from rushes.lint import caption_timing

    ok = [{"t0": 0.0, "t1": 1.5, "text": "A calm line."}, {"t0": 1.6, "t1": 3.0, "text": "Another one."}]
    assert caption_timing(ok, 0.83, 7.0, 17.0, 2 / 30) == []
    flash = [{"t0": 0.0, "t1": 0.05, "text": "Hi."}]
    assert any("0.05" in e and "min" in e for e in caption_timing(flash, 0.83, 7.0, 17.0, 2 / 30))
    long = [{"t0": 0.0, "t1": 9.0, "text": "Slow."}]
    assert caption_timing(long, 0.83, 7.0, 17.0, 2 / 30)
    tight = [{"t0": 0.0, "t1": 1.0, "text": "One."}, {"t0": 1.01, "t1": 2.0, "text": "Two."}]
    assert any("gap" in e for e in caption_timing(tight, 0.83, 7.0, 17.0, 2 / 30))
    fast = [{"t0": 0.0, "t1": 1.0, "text": "x" * 30}]
    assert any("chars/s" in e for e in caption_timing(fast, 0.83, 7.0, 17.0, 2 / 30))
    flagged = [{"t0": 0.0, "t1": 1.0, "text": "x" * 30, "flags": ["fast"]}]
    assert caption_timing(flagged, 0.83, 7.0, 17.0, 2 / 30) == []  # the stage said the speech itself is too fast


def test_qa_fails_a_planted_flash_cue(ctx_factory):
    from rushes.artifacts import write_artifact
    from rushes.stages.qa import caption_timing_gate

    keys = {"captions.min_duration": 0.83, "captions.max_duration": 7.0, "captions.max_cps": 17.0}
    ctx = ctx_factory(**keys, **{"captions.min_gap_frames": 2})
    good = [{"t0": 0.0, "t1": 1.2, "text": "Fine line.", "w0": 0, "w1": 1}]
    write_artifact(ctx.w("captions.json"), "captions", {"chunks": 1, "lint": [], "cues": good})
    ok, info = caption_timing_gate(ctx, 30.0)
    assert ok and not info["caption_timing"]
    planted = good + [{"t0": 2.0, "t1": 2.05, "text": "Hi.", "w0": 2, "w1": 2}]
    write_artifact(ctx.w("captions.json"), "captions", {"chunks": 2, "lint": [], "cues": planted})
    ok, info = caption_timing_gate(ctx, 30.0)
    assert ok is False and any("2.00s" in e for e in info["caption_timing"])
    fast = good + [{"t0": 2.0, "t1": 3.0, "text": "x" * 30, "w0": 2, "w1": 2, "flags": ["fast"]}]
    write_artifact(ctx.w("captions.json"), "captions", {"chunks": 2, "lint": [], "cues": fast})
    ok, info = caption_timing_gate(ctx, 30.0)
    assert ok and info["caption_fast"] == [{"t0": 2.0, "cps": 30.0}]  # flagged fast speech: listed, not failed
