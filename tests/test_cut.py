from rushes.stages.cut import build_pieces, drop_slivers, merge_small, snap, timeline, validate
from rushes.stages.retakes import flag_sentences
from rushes.stages.transcribe import sentences_from_words

E = {"max_pause": 0.75, "pre_roll": 0.25, "post_roll": 0.32, "min_piece": 0.6, "max_cuts_per_min": 99}


def words_of(spec):
    """spec: [(text, t0, t1)]"""
    return [{"i": i, "w": w, "t0": a, "t1": b} for i, (w, a, b) in enumerate(spec)]


def test_sentences_split_on_punctuation_and_pause():
    w = words_of(
        [
            ("Hello", 0, 0.4),
            ("there.", 0.5, 0.9),
            ("This", 1, 1.2),
            ("runs", 1.3, 1.5),
            ("on", 1.6, 1.7),
            ("and", 1.8, 2.0),
            ("on", 4.0, 4.2),
            ("forever.", 4.3, 4.8),
        ]
    )
    s = sentences_from_words(w, gap=1.6)
    assert [x["text"] for x in s] == ["Hello there.", "This runs on and", "on forever."]


def test_retake_last_take_wins():
    sents = [
        {"id": 0, "text": "The first thing you need is that."},
        {"id": 1, "text": "The first thing you need is a plan."},
        {"id": 2, "text": "Um."},
        {"id": 3, "text": "Let me say that again."},
        {"id": 4, "text": "Fine."},
    ]
    f = flag_sentences(sents, {"um", "uh"}, [r"\blet me say that again\b"], 3)
    assert f[0] == ["retake"] and "retake" not in f[1]
    assert f[2] == ["filler"] and "editor" in f[3] and f[4] == []


def test_pieces_tighten_pauses_and_skip_cut_speech():
    w = words_of(
        [("One", 0.5, 0.8), ("two.", 0.9, 1.2), ("Cut", 3.0, 3.3), ("me.", 3.4, 3.6), ("Three", 6.0, 6.3), ("four.", 6.4, 6.8)]
    )
    sents = sentences_from_words(w)
    kept = {0, 2}
    p = build_pieces(w, kept, sents, E)
    assert len(p) == 2
    assert p[0]["src1"] <= 3.0 - 0.03 and p[1]["src0"] >= 3.6
    snap(p, 30.0, 10.0)
    timeline(p)
    rej, _ = validate(p, w, kept, sents, E)
    assert not rej


def test_unheard_candidate_interval_still_protects_the_cut():
    """Removing this candidate would turn two short pauses into one pause above max_pause and create a cut through
    its possible speech. The canonical stream keeps the flagged word and therefore keeps one continuous piece."""
    w = words_of([("We", 0.2, 0.5), ("a", 1.0, 1.2), ("continue.", 1.7, 2.0)])
    w[1]["unheard"] = True
    sents = sentences_from_words(w)
    pieces = build_pieces(w, {0}, sents, E)
    assert len(pieces) == 1
    assert pieces[0]["src0"] <= w[1]["t0"] and pieces[0]["src1"] >= w[1]["t1"]


def test_snap_is_frame_accurate():
    p = [{"src0": 1.01, "src1": 2.019, "sids": []}]
    snap(p, 30.0, 10.0)
    assert abs(p[0]["src0"] * 30 - round(p[0]["src0"] * 30)) < 1e-3 and abs(p[0]["src1"] * 30 - round(p[0]["src1"] * 30)) < 1e-3
    assert p[0]["src0"] <= 1.01 and p[0]["src1"] >= 2.019


def test_sliver_with_a_whole_kept_word_grows_without_entering_cut_speech():
    words = words_of([("yes", 0.92, 0.98)])
    p = [{"src0": 0.9, "src1": 1.0, "sids": [0]}]
    out = drop_slivers(p, words, 30.0, 2.0, forbidden=[(1.0334, 1.5)])
    assert out == p and out[0]["src1"] - out[0]["src0"] >= 0.12
    assert out[0]["src1"] <= 1.0334


def test_exact_120ms_piece_at_25_and_50_fps_is_not_a_stutter():
    # 0.12 s built from frame steps reads 0.11999999999999988 at 25/50 fps; it must pass both drop_slivers and validate
    for fps in (25.0, 50.0):
        src0, src1 = 1.04, 1.16  # src1 - src0 == 0.11999999999999988
        words = words_of([("yes", src0 + 0.01, src1 - 0.01)])
        p = [{"src0": src0, "src1": src1, "sids": [0]}]
        out = drop_slivers(p, words, fps, 2.0)
        assert out and out[0]["src1"] - out[0]["src0"] >= 0.12 - 1e-6
        sents = sentences_from_words(words)
        rej, _ = validate(out, words, {0}, sents, E)
        assert not any("stutter" in r for r in rej), rej


def test_short_piece_grows_but_never_into_cut_speech():
    p = [{"src0": 1.0, "src1": 1.2, "sids": [0]}, {"src0": 5.0, "src1": 6.0, "sids": [1]}]
    out = merge_small(p, E, forbidden=[(1.3, 1.5)])
    assert out[0]["src1"] <= 1.3 and out[0]["src1"] - out[0]["src0"] >= 0.5


def test_validator_rejects_partial_sentence():
    w = words_of([("Keep", 0.5, 0.8), ("all", 0.9, 1.1), ("of", 1.2, 1.3), ("this.", 1.4, 1.8)])
    sents = sentences_from_words(w)
    p = [{"src0": 0.3, "src1": 1.15, "sids": [0]}]
    timeline(p)
    rej, _ = validate(p, w, {0}, sents, E)
    assert any("partly kept" in r for r in rej)
