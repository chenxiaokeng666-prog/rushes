"""#46: captions follow the edited words: the words that survive the EDL's pieces and its word-level trims, never the
raw transcript. Property: for random takes, EDLs and trims, every caption word is a kept word, in take order, each
kept word is shown once, and every cue's source range (w0..w1) holds exactly its words and no removed word."""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rushes.stages.captions import (
    Reading,
    apply_overrides,
    bare,
    chunk_spans,
    chunk_words,
    clean_caption_chunks,
    cue_records,
    cue_times,
    output_words,
    source_indices,
)
from rushes.timeline import frame_pieces, from_dicts, words_in_pieces

VOCAB = ["so", "the", "warming", "and", "it", "but", "turns", "out", "that", "if", "you", "look", "um", "data", "is"]


def test_clean_verbatim_omits_kept_disfluencies_without_changing_remaining_times():
    words = [
        {"i": i, "w": w, "t0": i * 0.3, "t1": i * 0.3 + 0.2}
        for i, w in enumerate("And And then um I started, I finished.".split())
    ]
    chunks = [[[w["t0"], w["t1"], w["w"]] for w in words]]
    trims = [
        {"reason": "repeat", "w0": 0, "w1": 0, "action": "keep"},
        {"reason": "filler", "w0": 3, "w1": 3, "action": "keep"},
        {"reason": "false_start", "w0": 4, "w1": 5, "action": "keep"},
    ]
    cleaned, spans = clean_caption_chunks(chunks, list(range(len(words))), words, trims, filler_mode="keep")
    assert [w[2] for w in cleaned[0]] == ["And", "then", "I", "finished."]
    assert [(w[0], w[1]) for w in cleaned[0]] == [(words[i]["t0"], words[i]["t1"]) for i in (1, 2, 6, 7)]
    assert spans == [(0, 7)]  # edits.json still addresses the original cue
    assert cleaned[0][0][0] == 0.3  # the cue begins on its first displayed word


def test_clean_verbatim_keeps_filler_vetoed_under_a_remove_profile_and_never_leaves_an_empty_cue():
    words = [{"i": 0, "w": "um", "t0": 0.0, "t1": 0.2}]
    chunks = [[[0.0, 0.2, "Um."]]]
    trims = [{"reason": "filler", "w0": 0, "w1": 0, "action": "keep", "why": "veto"}]
    cleaned, spans = clean_caption_chunks(chunks, [0], words, trims, filler_mode="remove")
    assert cleaned == chunks and spans == [(0, 0)]


def test_clean_verbatim_respects_grammatical_doubles_and_caption_override_text():
    words = [{"i": i, "w": w, "t0": i * 0.3, "t1": i * 0.3 + 0.2} for i, w in enumerate("had had Go go now".split())]
    chunks = [[[w["t0"], w["t1"], w["w"]] for w in words]]
    overrides = [{"t": 0.0, "text": "Go go exactly as written"}]
    cleaned, spans = clean_caption_chunks(chunks, list(range(5)), words, [], overrides=overrides)
    changed, changed_spans = apply_overrides(cleaned, list(range(5)), words, overrides, spans=spans)
    assert [w[2] for w in changed[0]] == ["Go", "go", "exactly", "as", "written"]
    assert changed_spans == [(0, 4)]


def _clean_words(texts, times=None, *, chunks=None, cuts=(), lang="en", trims=()):
    times = times or [(i * 0.3, i * 0.3 + 0.2) for i in range(len(texts))]
    words = [{"i": i, "w": w, "t0": t0, "t1": t1} for i, (w, (t0, t1)) in enumerate(zip(texts, times))]
    tokens = [[t0, t1, w] for w, (t0, t1) in zip(texts, times)]
    chunks = chunks or [tokens]
    cleaned, _ = clean_caption_chunks(chunks, list(range(len(words))), words, list(trims), cuts=cuts, lang=lang)
    return cleaned


def test_clean_verbatim_keeps_repeat_after_sentence_end():
    cleaned = _clean_words(["Stop.", "Stop", "right", "there."])
    assert [w[2] for w in cleaned[0]] == ["Stop.", "Stop", "right", "there."]


@pytest.mark.parametrize("ending", ['Go."', "Go?)", "Go!]", "Go.’"])
def test_clean_verbatim_keeps_repeat_after_sentence_end_before_closing_punctuation(ending):
    cleaned = _clean_words([ending, "Go", "now."])
    assert [w[2] for w in cleaned[0]] == [ending, "Go", "now."]


def test_clean_verbatim_keeps_repeat_after_standalone_sentence_punctuation():
    cleaned = _clean_words(["Go", ".", "Go", "now."])
    assert [w[2] for w in cleaned[0]] == ["Go", ".", "Go", "now."]


def test_clean_verbatim_collapses_short_repeat_inside_a_sentence():
    cleaned = _clean_words(["Please", "and", "and", "then", "continue."])
    assert [w[2] for w in cleaned[0]] == ["Please", "and", "then", "continue."]


def test_clean_verbatim_hidden_filler_punctuation_still_ends_the_sentence():
    texts = ["Go", "um.", "Go", "now."]
    words = [{"i": i, "w": w, "t0": i * 0.3, "t1": i * 0.3 + 0.2} for i, w in enumerate(texts)]
    chunks = [[[w["t0"], w["t1"], w["w"]] for w in words]]
    trims = [{"reason": "filler", "w0": 1, "w1": 1, "action": "keep"}]

    cleaned, _ = clean_caption_chunks(chunks, list(range(len(words))), words, trims, filler_mode="keep")

    assert [w[2] for w in cleaned[0]] == ["Go", "Go", "now."]


@pytest.mark.parametrize("hidden", ['um."', "um?)", "."])
def test_clean_verbatim_hidden_sentence_punctuation_before_closer_keeps_repeat(hidden):
    texts = ["Go", hidden, "Go", "now."]
    trims = [{"reason": "filler", "w0": 1, "w1": 1, "action": "keep"}]
    cleaned = _clean_words(texts, trims=trims)
    assert [w[2] for w in cleaned[0]] == ["Go", "Go", "now."]


@pytest.mark.parametrize("lang", ["en", "en-US", "auto", "AUTO"])
def test_clean_verbatim_keeps_english_grammatical_doubles_for_en_and_auto(lang):
    cleaned = _clean_words("I had had that that what it is is enough.".split(), lang=lang)
    assert [w[2] for w in cleaned[0]] == "I had had that that what it is is enough.".split()


@pytest.mark.parametrize("lang", ["fr", "und", ""])
def test_clean_verbatim_non_english_repeat_requires_close_unpunctuated_tokens(lang):
    close = _clean_words(["vite", "vite", "maintenant"], lang=lang)
    far = _clean_words(["vite", "vite", "maintenant"], times=[(0.0, 0.1), (0.41, 0.5), (0.6, 0.7)], lang=lang)
    punctuated = _clean_words(["vite,", "vite", "maintenant"], lang=lang)
    apostrophe = _clean_words(["aujourd'hui", "aujourd'hui", "encore"], lang=lang)
    assert [w[2] for w in close[0]] == ["vite", "maintenant"]
    assert [w[2] for w in far[0]] == ["vite", "vite", "maintenant"]
    assert [w[2] for w in punctuated[0]] == ["vite,", "vite", "maintenant"]
    assert [w[2] for w in apostrophe[0]] == ["aujourd'hui", "aujourd'hui", "encore"]


def test_clean_verbatim_unpunctuated_hidden_filler_is_transparent_to_repeats():
    """A kept filler is only a display omission, so ``and um and`` follows the adjacent-repeat rule."""
    texts = ["and", "um", "and"]
    words = [{"i": i, "w": w, "t0": i * 0.3, "t1": i * 0.3 + 0.2} for i, w in enumerate(texts)]
    chunks = [[[w["t0"], w["t1"], w["w"]] for w in words]]
    trims = [{"reason": "filler", "w0": 1, "w1": 1, "action": "keep"}]

    cleaned, _ = clean_caption_chunks(chunks, list(range(len(words))), words, trims, filler_mode="keep")

    assert [w[2] for w in cleaned[0]] == ["and"]


def test_clean_verbatim_punctuated_hidden_filler_breaks_repeat_contiguity():
    texts = ["and", "um,", "and"]
    trims = [{"reason": "filler", "w0": 1, "w1": 1, "action": "keep"}]
    cleaned = _clean_words(texts, trims=trims)
    assert [w[2] for w in cleaned[0]] == ["and", "and"]


def test_clean_verbatim_hidden_false_start_breaks_repeat_contiguity():
    texts = ["Go", "well", "Go"]
    words = [{"i": i, "w": w, "t0": i * 0.3, "t1": i * 0.3 + 0.2} for i, w in enumerate(texts)]
    chunks = [[[w["t0"], w["t1"], w["w"]] for w in words]]
    trims = [{"reason": "false_start", "w0": 1, "w1": 1, "action": "keep"}]

    cleaned, _ = clean_caption_chunks(chunks, list(range(len(words))), words, trims)

    assert [w[2] for w in cleaned[0]] == ["Go", "Go"]


def test_clean_verbatim_keeps_repeat_across_an_edit_cut():
    cleaned = _clean_words(["Wait", "wait", "here."], cuts=(0.25,))
    assert [w[2] for w in cleaned[0]] == ["Wait", "wait", "here."]


def test_clean_verbatim_keeps_repeat_after_a_long_pause():
    cleaned = _clean_words(["Wait", "wait", "here."], times=[(0.0, 0.2), (1.0, 1.2), (1.3, 1.5)])
    assert [w[2] for w in cleaned[0]] == ["Wait", "wait", "here."]


def test_clean_verbatim_keeps_cue_timing_when_nothing_is_dropped():
    tokens = [[0.0, 0.2, "Again"], [0.3, 0.5, "again"], [0.6, 0.8, "later."]]
    chunks = [[tokens[0]], tokens[1:]]
    cleaned = _clean_words([w[2] for w in tokens], times=[(w[0], w[1]) for w in tokens], chunks=chunks)
    assert cleaned == chunks
    assert cue_times(cleaned) == cue_times(chunks)


def test_caption_stage_uses_clean_text_for_ass_srt_vtt_and_shared_transcript(tmp_path):
    import json

    from rushes.artifacts import read_artifact, write_artifact
    from rushes.pipeline import Ctx
    from rushes.profiles import load
    from rushes.stages.captions import captions

    take, out = tmp_path / "take", tmp_path / "out"
    take.mkdir()
    profile = load(
        "base",
        hardware="cpu",
        overrides=["captions.place=off", "render.width=640", "render.height=360"],
    )
    ctx = Ctx(take=take, outdir=out, profile=profile)
    words = [
        {"i": 0, "w": "And", "t0": 0.0, "t1": 0.2},
        {"i": 1, "w": "And", "t0": 0.3, "t1": 0.5},
        {"i": 2, "w": "then", "t0": 0.6, "t1": 0.8},
        {"i": 3, "w": "look.", "t0": 0.9, "t1": 1.2},
    ]
    write_artifact(ctx.w("words.json"), "words", words)
    write_artifact(
        ctx.w("ingest.json"),
        "ingest",
        {"main": str(take / "missing.mp4"), "duration": 2.0, "width": 640, "height": 360, "fps": 30.0},
    )
    write_artifact(
        ctx.w("edl.json"),
        "edl",
        {
            "engine": "words",
            "fps": 30.0,
            "out_fps": 30.0,
            "source": str(take / "missing.mp4"),
            "pieces": [{"rush": "main", "src0": 0.0, "src1": 2.0, "out0": 0.0, "out1": 2.0, "f0": 0, "f1": 60}],
            "runtime": 2.0,
            "source_duration": 2.0,
            "cut_sentences": [],
            "kept_sentences": [0],
            "chapters": [],
            "reject": [],
            "warnings": [],
        },
    )
    write_artifact(
        ctx.w("trims.json"),
        "trims",
        {
            "timing": "sidecar",
            "kinds": [],
            "items": [
                {
                    "anchor": "trim:main:0-200",
                    "id": "trim:0000000000",
                    "rush": "main",
                    "reason": "repeat",
                    "w0": 0,
                    "w1": 0,
                    "t0": 0.0,
                    "t1": 0.2,
                    "words": ["And"],
                    "action": "keep",
                    "why": "profile",
                }
            ],
        },
    )
    captions(ctx)
    expected = "And then look."
    assert expected in ctx.w("captions.ass").read_text()
    assert expected in ctx.o("captions.srt").read_text() and expected in ctx.o("captions.vtt").read_text()
    assert [w[2] for w in read_artifact(ctx.w("words_out.json"), "words_out")] == ["And", "then", "look."]
    [cue] = json.loads(ctx.w("captions.json").read_text())["cues"]
    assert cue["text"] == expected and cue["t0"] == 0.3 and cue["word_t0"] == 0.3


@settings(max_examples=100, deadline=None)
@given(st.lists(st.sampled_from(["and", "look", "word", "had", "that"]), min_size=1, max_size=40))
def test_unlisted_immediate_duplicates_collapse_except_grammatical_doubles(tokens):
    words = [{"i": i, "w": w, "t0": i * 0.2, "t1": i * 0.2 + 0.1} for i, w in enumerate(tokens)]
    chunks = [[[(i * 0.2), (i * 0.2 + 0.1), w] for i, w in enumerate(tokens)]]
    cleaned, _ = clean_caption_chunks(chunks, list(range(len(words))), words, [])
    shown = [bare(w[2]) for chunk in cleaned for w in chunk]
    assert shown
    assert all(a != b or a in {"had", "that"} for a, b in zip(shown, shown[1:]))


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
