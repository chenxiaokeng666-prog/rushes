from copy import deepcopy

import rushes.feedback as feedback
from rushes.artifacts import write_artifact
from rushes.intro import place_intro
from rushes.review_pack import pack
from rushes.stages.captions import output_words
from rushes.stages.cut import out_time

FPS = 10.0


def _fixture():
    words = [
        {"i": 0, "w": "Open", "t0": 0.2, "t1": 1.0},
        {"i": 1, "w": "strong.", "t0": 1.1, "t1": 2.0},
        {"i": 2, "w": "Here", "t0": 2.4, "t1": 3.1},
        {"i": 3, "w": "is", "t0": 3.2, "t1": 3.5},
        {"i": 4, "w": "why.", "t0": 3.6, "t1": 4.4},
        {"i": 5, "w": "Continue", "t0": 4.8, "t1": 5.7},
        {"i": 6, "w": "here.", "t0": 5.8, "t1": 6.6},
    ]
    sentences = [
        {"id": 10, "w0": 0, "w1": 1, "t0": 0.2, "t1": 2.0, "text": "Open strong."},
        {"id": 11, "w0": 2, "w1": 4, "t0": 2.4, "t1": 4.4, "text": "Here is why."},
        {"id": 12, "w0": 5, "w1": 6, "t0": 4.8, "t1": 6.6, "text": "Continue here."},
    ]
    pieces = [{"rush": "main", "src0": 0.0, "src1": 7.0, "out0": 0.0, "out1": 7.0, "f0": 0, "f1": 70, "sids": [10, 11, 12]}]
    return words, sentences, pieces


def test_start_mode_is_byte_shape_unchanged():
    words, sentences, pieces = _fixture()
    before = deepcopy(pieces)
    got, decision = place_intro(words, sentences, pieces, FPS, 15, requested="start")
    assert got == before
    assert decision is None


def test_after_hook_uses_first_sentence_end_from_four_to_twenty_seconds():
    words, sentences, pieces = _fixture()
    got, decision = place_intro(words, sentences, pieces, FPS, 15, requested="after_hook")
    assert decision["place"] == "after_hook"
    assert decision["hook_sid"] == 11
    assert decision["at_frame"] == 44
    assert decision["frames"] == 15
    assert "first sentence end after 4" in decision["reason"]
    assert [(p["f0"], p["f1"]) for p in got] == [(0, 44), (59, 85)]


def test_salience_hook_is_used_when_present():
    words, sentences, pieces = _fixture()
    got, decision = place_intro(words, sentences, pieces, FPS, 10, requested="after_hook", salience={"hook_sid": 10})
    assert decision["hook_sid"] == 10
    assert decision["source"] == "salience"
    assert "salience" in decision["reason"]
    assert got[1]["f0"] == decision["at_frame"] + 10


def test_short_video_falls_back_to_start_with_reason():
    words, sentences, pieces = _fixture()
    short_words = words[:2]
    short_sentences = sentences[:1]
    short_pieces = [{**pieces[0], "src1": 2.2, "out1": 2.2, "f1": 22, "sids": [10]}]
    got, decision = place_intro(short_words, short_sentences, short_pieces, FPS, 10, requested="after_hook")
    assert got == short_pieces
    assert decision["place"] == "start"
    assert decision["fallback"] is True
    assert "no complete one- or two-sentence hook ends between 4 and 20 seconds" in decision["reason"]


def test_words_after_hook_shift_and_boundary_never_splits_a_word():
    words, sentences, pieces = _fixture()
    got, decision = place_intro(words, sentences, pieces, FPS, 15, requested="after_hook")
    shifted = output_words(words, got)
    by_text = {w[2]: w[:2] for w in shifted}
    assert by_text["why."] == [3.6, 4.4]
    assert by_text["Continue"] == [6.3, 7.2]
    cut = decision["at_take"]
    assert not any(w["t0"] < cut < w["t1"] for w in words)


def test_chapter_offsets_are_shifted_with_the_sting():
    words, sentences, pieces = _fixture()
    got, decision = place_intro(words, sentences, pieces, FPS, 15, requested="after_hook")
    assert got[1]["out0"] == 5.9
    assert out_time(got, 5.0) == 6.5
    assert decision["duration"] == 1.5


def test_intro_placement_is_reviewable_and_rejecting_it_vetoes_after_hook(tmp_path):
    words, sentences, pieces = _fixture()
    got, decision = place_intro(words, sentences, pieces, FPS, 15, requested="after_hook")
    edl = {
        "fps": FPS,
        "out_fps": FPS,
        "pieces": got,
        "runtime": got[-1]["out1"],
        "source_duration": 7.0,
        "kept_sentences": [10, 11, 12],
        "cut_sentences": [],
        "chapters": [],
        "intro": decision,
    }
    review = pack(edl, words=words, sentences=sentences)
    write_artifact(tmp_path / "review.json", "review_pack", review)
    (entry,) = review["intro"]
    assert entry["id"] == decision["id"]
    assert entry["reason"] == decision["reason"]
    result = feedback.apply(review, {"decisions": [{"id": entry["id"], "action": "reject"}]}, {})
    assert result["edits"]["profile"]["intro.place"] == "start"
