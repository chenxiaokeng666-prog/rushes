"""#46: captions follow the edited words: the words that survive the EDL's pieces and its word-level trims, never the
raw transcript. Property: for random takes, EDLs and trims, every caption word is a kept word, in take order, each
kept word is shown once, and every cue's source range (w0..w1) holds exactly its words and no removed word."""

from hypothesis import given, settings
from hypothesis import strategies as st

from rushes.stages.captions import (
    Reading,
    apply_overrides,
    bare,
    chunk_spans,
    chunk_words,
    cue_records,
    output_words,
    source_indices,
)
from rushes.timeline import frame_pieces, from_dicts, words_in_pieces

VOCAB = ["so", "the", "warming", "and", "it", "but", "turns", "out", "that", "if", "you", "look", "um", "data", "is"]


@st.composite
def edits(draw):
    n = draw(st.integers(4, 60))
    t, words = 0.3, []
    for i in range(n):
        d = draw(st.sampled_from([0.06, 0.12, 0.2, 0.35, 0.5]))
        w = draw(st.sampled_from(VOCAB)) + draw(st.sampled_from(["", "", "", ",", "."]))
        words.append({"i": i, "w": w, "t0": round(t, 3), "t1": round(t + d, 3)})
        t += d + draw(st.sampled_from([0.0, 0.05, 0.15, 0.4, 0.9, 2.0]))
    # kept spans: runs of words (a cut between runs), each padded into the pause around it, never into a cut word
    kept = [draw(st.booleans()) or i == 0 for i in range(n)]
    spans, k = [], 0
    while k < n:
        if not kept[k]:
            k += 1
            continue
        j = k
        while j + 1 < n and kept[j + 1]:
            j += 1
        lo = words[k - 1]["t1"] + 0.01 if k else 0.0
        hi = words[j + 1]["t0"] - 0.01 if j + 1 < n else words[j]["t1"] + 0.5
        spans.append([max(lo, words[k]["t0"] - 0.1), min(hi, words[j]["t1"] + 0.1)])
        k = j + 1
    # word-level trims inside the kept spans: the removal (cut0..cut1) covers the words, the join closes it
    trimmed = set()
    for i in range(1, n - 1):
        if kept[i] and kept[i - 1] and kept[i + 1] and draw(st.integers(0, 5)) == 0:
            trimmed.add(i)
    cuts = sorted((words[i - 1]["t1"] + 0.005, words[i + 1]["t0"] - 0.005) for i in trimmed)
    parts = []
    for a, b in spans:
        cur = [(a, b)]
        for c0, c1 in cuts:
            cur = [p for x, y in cur for p in ([(x, c0), (c1, y)] if x < c0 and c1 < y else [(x, y)]) if p[1] - p[0] > 1e-3]
        parts += cur
    fps = draw(st.sampled_from([23.976, 25.0, 29.97, 30.0]))
    pieces = [vars(p) for p in frame_pieces(parts, fps)]
    lim = draw(st.sampled_from([(18, 2), (32, 1), (42, 1)]))
    return words, pieces, trimmed, fps, lim


def _kept_indices(words, pieces, trimmed):
    ps = from_dicts(pieces)
    return [w["i"] for w in words if w["i"] not in trimmed and words_in_pieces([w], ps)]


@settings(max_examples=300, deadline=None)
@given(edits())
def test_captions_show_only_the_edited_words_in_order(e):
    words, pieces, trimmed, fps, (max_chars, lines) = e
    ow = output_words(words, pieces, trimmed)
    src = source_indices(words, pieces, trimmed)
    kept = _kept_indices(words, pieces, trimmed)
    assert src == kept and len(ow) == len(kept)
    ps = from_dicts(pieces, fps)
    rules = Reading(fps=fps)
    runtime = ps[-1].out1
    chunks = chunk_words(ow, max_chars, lines, rules, [p.out1 for p in ps[:-1]], runtime)
    chunks, spans = apply_overrides(chunks, src, words, [])
    shown = [bare(x[2]) for c in chunks for x in c]
    assert shown == [bare(words[i]["w"]) for i in kept]  # every caption word is a kept word, in order, once
    recs = cue_records(chunks, src, max_chars, lines, rules, runtime, spans=spans)
    pos = {i: k for k, i in enumerate(kept)}
    for c, r in zip(chunks, recs):
        assert r["w0"] in pos and r["w1"] in pos  # a cue starts and ends on kept words
        inside = [i for i in kept if r["w0"] <= i <= r["w1"]]
        assert [bare(x[2]) for x in c] == [bare(words[i]["w"]) for i in inside]
        assert len(c) == len(inside)  # no removed word between w0 and w1 is shown (a trim join stays a join)


def test_a_trim_before_a_cue_does_not_shift_its_source_words():
    """captions.json ``w0``/``w1`` (the review pack's caption anchors and the edits.json overrides' key) name the
    cue's own words when a word-level trim removed a word inside a kept piece."""
    words = [
        {"i": 0, "w": "and", "t0": 1.0, "t1": 1.2},
        {"i": 1, "w": "um", "t0": 1.3, "t1": 1.6},
        {"i": 2, "w": "it", "t0": 1.7, "t1": 1.8},
        {"i": 3, "w": "turns", "t0": 1.9, "t1": 2.2},
        {"i": 4, "w": "out.", "t0": 2.3, "t1": 2.6},
        {"i": 5, "w": "Then", "t0": 5.0, "t1": 5.3},
        {"i": 6, "w": "more.", "t0": 5.4, "t1": 5.8},
    ]
    pieces = [vars(p) for p in frame_pieces([(0.9, 1.25), (1.65, 2.7), (4.9, 6.0)], 30.0)]
    src = source_indices(words, pieces, {1})
    assert src == [0, 2, 3, 4, 5, 6]
    ow = output_words(words, pieces, {1})
    recs = cue_records(chunk_words(ow, 32, 1), src, 32, 1)
    assert [(r["text"], r["w0"], r["w1"]) for r in recs] == [("And it turns out.", 0, 4), ("Then more.", 5, 6)]


def test_saved_override_with_the_legacy_shifted_anchor_still_applies():
    """Before trimmed words were removed from source indices, a saved override after a filler trim used the source
    time of an earlier word. Correct anchors win, but that old anchor remains a compatibility fallback."""
    words = [
        {"i": 0, "w": "Start.", "t0": 1.0, "t1": 1.2},
        {"i": 1, "w": "um", "t0": 1.3, "t1": 1.5},
        {"i": 2, "w": "Second", "t0": 3.0, "t1": 3.2},
        {"i": 3, "w": "caption", "t0": 3.3, "t1": 3.6},
        {"i": 4, "w": "here.", "t0": 3.7, "t1": 4.0},
    ]
    pieces = [vars(p) for p in frame_pieces([(0.9, 1.6), (2.9, 4.1)], 30.0)]
    ow = output_words(words, pieces, {1})
    chunks = chunk_words(ow, 12, 1)
    corrected = source_indices(words, pieces, {1})
    legacy = source_indices(words, pieces)
    assert chunk_spans(chunks, corrected)[1][0] == 2
    assert chunk_spans(chunks, legacy)[1][0] == 1
    changed, spans = apply_overrides(
        chunks,
        corrected,
        words,
        [{"t": words[1]["t0"], "text": "Saved legacy text"}],
        legacy_src_idx=legacy,
    )
    recs = cue_records(changed, corrected, 12, 1, spans=spans)
    assert recs[1]["text"].replace("\n", " ") == "Saved legacy text"
    assert (recs[1]["w0"], recs[1]["w1"]) == (2, 3)
    preferred, preferred_spans = apply_overrides(
        chunks,
        corrected,
        words,
        [
            {"t": words[1]["t0"], "text": "Old anchor"},
            {"t": words[2]["t0"], "text": "Correct anchor"},
        ],
        legacy_src_idx=legacy,
    )
    preferred_recs = cue_records(preferred, corrected, 12, 1, spans=preferred_spans)
    assert preferred_recs[1]["text"].replace("\n", " ") == "Correct anchor"
