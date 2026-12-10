"""PACE (#52, #53): how an edit begins and ends. Synthetic envelopes and words only."""

from __future__ import annotations

import json

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rushes import align, edges
from rushes.stages.cut import build_pieces
from rushes.stages.transcribe import sentences_from_words

HOP = 0.01
E = {"max_pause": 0.9, "pre_roll": 0.35, "post_roll": 0.45, "min_piece": 0.6, "max_cuts_per_min": 99}


def env_of(total: float, voiced: list[tuple[float, float]], floor: float = -60.0, level: float = -25.0) -> np.ndarray:
    e = np.full(int(round(total / HOP)), floor)
    for a, b in voiced:
        e[int(round(a / HOP)) : int(round(b / HOP))] = level
    return e


def words_of(spec: list[tuple[str, float, float]], aligned: bool = True) -> list[dict]:
    return [{"w": w, "t0": a, "t1": b, "i": i, "aligned": aligned} for i, (w, a, b) in enumerate(spec)]


# ------------------------------------------------------------------ digits for the aligner


def test_spell_years_and_numbers():
    assert align.spell_number("2023") == "twenty twenty three"
    assert align.spell_number("1999") == "nineteen ninety nine"
    assert align.spell_number("2000") == "two thousand"
    assert align.spell_number("2007") == "two thousand seven"
    assert align.spell_number("42") == "forty two"
    assert align.spell_number("1,250") == "one thousand two hundred fifty"
    assert align.spell_number("3.5") == "three point five"
    assert align.spell_number("10%") == "ten percent"
    assert align.spell_number("3rd") == "third"
    assert align.spell_number("hello") == "hello"


def test_digits_have_tokens():
    assert align.tokens_of("2023") == align.tokens_of("twenty twenty three")
    assert len(align.tokens_of("2023")) == len("TWENTYTWENTYTHREE")
    assert align.tokens_of("Uh,") == [align._IDX["U"], align._IDX["H"]]


@given(st.integers(min_value=0, max_value=10**9))
def test_every_integer_spells_to_letters(n):
    s = align.spell_number(str(n))
    assert s and s.replace(" ", "").isalpha()
    assert align.tokens_of(str(n))


# ------------------------------------------------------------------ onset and offset on the envelope


def test_onset_back_finds_the_start_of_the_voiced_run():
    e = env_of(5.0, [(1.0, 2.0)])
    floor = edges.floor_db(e)
    assert edges.onset_back(e, 1.6, floor) == pytest.approx(1.0, abs=0.02)  # a late word time walks back to the real start


def test_onset_back_never_goes_before_the_limit():
    e = env_of(5.0, [(0.0, 2.0)])
    assert edges.onset_back(e, 1.0, edges.floor_db(e), lo=0.4) >= 0.4


def test_onset_back_a_run_that_never_ends_keeps_the_time():
    e = env_of(5.0, [(0.0, 5.0)])
    assert edges.onset_back(e, 3.0, edges.floor_db(e), max_back=1.0) == 3.0


def test_voice_end_walks_forward():
    e = env_of(5.0, [(1.0, 2.5)])
    assert edges.voice_end(e, 2.0, edges.floor_db(e)) == pytest.approx(2.5, abs=0.03)


@settings(max_examples=60, deadline=None)
@given(st.floats(0.5, 3.0), st.floats(0.2, 1.5), st.floats(0.0, 0.5))
def test_onset_back_is_between_limit_and_time(a, d, late):
    e = env_of(8.0, [(a, a + d)])
    t = min(a + d - 0.05, a + late)
    got = edges.onset_back(e, t, edges.floor_db(e), lo=0.0)
    assert 0.0 <= got <= t + 1e-9
    assert got == pytest.approx(a, abs=0.03)


# ------------------------------------------------------------------ an edge fragment


def _tail_words(end: float, fragment: bool):
    spec = [
        ("We", 1.0, 1.2),
        ("have", 1.3, 1.5),
        ("more", 1.6, 1.8),
        ("data.", 1.9, 2.3),
        ("And", 3.0, 3.2),
        ("then", 3.3, 3.5),
        ("we", 3.6, end if fragment else 3.8),
    ]
    return words_of(spec)


def test_end_fragment_is_found_by_position_and_energy():
    w = _tail_words(6.0, True)
    s = sentences_from_words(w)
    e = env_of(6.0, [(1.0, 2.3), (3.0, 6.0)])
    got = edges.edge_fragments(w, s, e, 6.0, edges.floor_db(e))
    assert got == {"start": None, "end": s[-1]["id"]}


def test_a_clean_ending_is_not_a_fragment():
    w = _tail_words(6.0, False)
    s = sentences_from_words(w)
    e = env_of(6.0, [(1.0, 2.3), (3.0, 3.8)])
    assert edges.edge_fragments(w, s, e, 6.0, edges.floor_db(e)) == {"start": None, "end": None}


def test_a_word_ending_near_the_end_in_silence_is_not_a_fragment():
    w = _tail_words(6.0, True)
    s = sentences_from_words(w)
    e = env_of(6.0, [(1.0, 2.3), (3.0, 3.8)])  # the audio is already quiet at the end
    assert edges.edge_fragments(w, s, e, 6.0, edges.floor_db(e))["end"] is None


def test_start_fragment_mirrors_the_end():
    w = words_of([("rest", 0.0, 0.3), ("of", 0.35, 0.5), ("it.", 0.55, 0.9), ("New", 2.0, 2.3), ("one.", 2.4, 2.8)])
    s = sentences_from_words(w)
    e = env_of(4.0, [(0.0, 0.9), (2.0, 2.8)])
    got = edges.edge_fragments(w, s, e, 4.0, edges.floor_db(e))
    assert got["start"] == s[0]["id"] and got["end"] is None


def test_the_only_sentence_is_never_dropped():
    w = words_of([("one", 0.0, 0.3), ("two", 0.4, 6.0)])
    s = sentences_from_words(w)
    e = env_of(6.0, [(0.0, 6.0)])
    assert edges.edge_fragments(w, s, e, 6.0, edges.floor_db(e))["end"] is None  # never the only sentence


def test_open_tail_splits_at_the_last_long_pause():
    w = words_of(
        [
            ("We", 1.0, 1.2),
            ("have", 1.3, 1.5),
            ("longer", 1.6, 1.9),
            ("series", 2.0, 2.4),
            ("and", 3.3, 3.5),
            ("we", 3.6, 3.7),
            ("have", 3.8, 5.0),
        ]
    )
    plain = sentences_from_words(w)
    assert len(plain) == 1
    s = sentences_from_words(w, end_t=5.05)
    assert [x["text"] for x in s] == ["We have longer series", "and we have"]
    assert s[0]["w1"] + 1 == s[1]["w0"] and [x["id"] for x in s] == [0, 1]


def test_open_tail_not_split_when_the_take_ends_cleanly():
    w = words_of(
        [("We", 1.0, 1.2), ("have", 1.3, 1.5), ("longer", 1.6, 1.9), ("series", 2.0, 2.4), ("and", 3.3, 3.5), ("so", 3.6, 3.9)]
    )
    assert len(sentences_from_words(w, end_t=9.0)) == 1


# ------------------------------------------------------------------ fitting the edges


def test_fit_edges_lead_in_tail_and_scene_start():
    # a black card until 9.943; the voice starts at 10.0 but the transcript says 10.7 (unaligned)
    w = words_of(
        [("twenty", 10.7, 11.0), ("was", 11.2, 11.4), ("it.", 11.5, 12.0), ("Next", 14.0, 14.3), ("up.", 14.4, 14.9)],
        aligned=False,
    )
    s = sentences_from_words(w)
    e = env_of(16.0, [(10.0, 12.05), (14.0, 14.95)], floor=-70.0)
    sents_kept = {x["id"] for x in s}
    pieces = build_pieces(w, sents_kept, s, E)
    info = edges.fit_edges(
        pieces,
        w,
        sents_kept,
        s,
        e,
        edges.floor_db(e),
        duration=16.0,
        scene_starts=[9.943],
        lead_in=0.8,
        tail=0.7,
        post_roll=0.45,
        forbidden=[],
    )
    assert pieces[0]["src0"] >= 9.943 - 1e-9  # never before the scene start
    assert info["onset"] == pytest.approx(10.0, abs=0.03)  # the envelope, not the late word time
    assert pieces[0]["src0"] < info["onset"]
    assert pieces[-1]["src1"] - 14.9 >= 0.69 and info["tail_s"] >= 0.69


def test_fit_edges_lead_in_uses_the_room_there_is():
    w = words_of([("Hello", 5.0, 5.4), ("there.", 5.5, 6.0)])
    s = sentences_from_words(w)
    e = env_of(10.0, [(5.0, 6.05)])
    pieces = build_pieces(w, {0}, s, E)
    info = edges.fit_edges(
        pieces,
        w,
        {0},
        s,
        e,
        edges.floor_db(e),
        duration=10.0,
        scene_starts=[],
        lead_in=0.8,
        tail=0.7,
        post_roll=0.45,
        forbidden=[],
    )
    assert info["lead_s"] == pytest.approx(0.8, abs=0.03)
    assert info["tail_s"] >= 0.65


def test_fit_edges_never_plans_less_than_the_gate_minimum():
    w = words_of([("Hello", 2.0, 2.4), ("there.", 2.5, 3.0)])
    s = sentences_from_words(w)
    e = env_of(5.0, [(2.0, 3.05)])
    pieces = build_pieces(w, {0}, s, E)
    info = edges.fit_edges(
        pieces,
        w,
        {0},
        s,
        e,
        edges.floor_db(e),
        duration=5.0,
        scene_starts=[],
        lead_in=0.0,
        tail=0.3,
        post_roll=0.3,
        forbidden=[],
        min_lead_s=0.25,
    )
    assert info["lead_s"] >= 0.25 - 1e-6


def test_clean_inpoint_moves_past_a_blink_without_losing_the_minimum_lead():
    face = [
        {"t": 1.2, "box": [0.4, 0.2, 0.2, 0.4], "eyes_open": False, "settled": True},
        {"t": 1.35, "box": [0.4, 0.2, 0.2, 0.4], "eyes_open": True, "settled": True},
        {"t": 1.55, "box": [0.4, 0.2, 0.2, 0.4], "eyes_open": True, "settled": True},
    ]
    at, reason, fade = edges.clean_inpoint(1.2, 2.0, 0.3, face)
    assert at == 1.35 and "eyes-open" in reason and fade is False
    assert 2.0 - at >= 0.3


def test_fit_edges_tail_is_limited_by_the_source_end_and_cut_speech():
    w = words_of([("Hello", 1.0, 1.4), ("there.", 1.5, 2.0), ("Cut", 2.2, 2.5), ("me.", 2.6, 3.0)])
    s = sentences_from_words(w)
    e = env_of(5.0, [(1.0, 2.05), (2.2, 3.0)])
    pieces = build_pieces(w, {0}, s, E)
    info = edges.fit_edges(
        pieces,
        w,
        {0},
        s,
        e,
        edges.floor_db(e),
        duration=5.0,
        scene_starts=[],
        lead_in=0.8,
        tail=0.7,
        post_roll=0.45,
        forbidden=[(2.2, 3.0)],
    )
    assert pieces[-1]["src1"] <= 2.2 - 0.03 + 1e-9
    assert info["tail_s"] < 0.7


@settings(max_examples=60, deadline=None)
@given(st.floats(0.3, 6.0), st.floats(0.3, 2.0), st.floats(0.0, 3.0), st.floats(0.0, 1.0), st.floats(0.0, 1.0))
def test_fit_edges_invariants(start, dur, scene, lead_in, tail):
    end = start + dur
    w = words_of([("a", start, start + dur / 2), ("b.", start + dur / 2 + 0.05, end)])
    s = sentences_from_words(w)
    total = end + 3.0
    e = env_of(total, [(start, end)])
    pieces = build_pieces(w, {0}, s, E)
    edges.fit_edges(
        pieces,
        w,
        {0},
        s,
        e,
        edges.floor_db(e),
        duration=total,
        scene_starts=[min(scene, start - 0.01)],
        lead_in=lead_in,
        tail=tail,
        post_roll=0.3,
        forbidden=[],
    )
    p = pieces[0]
    assert p["src0"] >= min(scene, start - 0.01) - 1e-9 and p["src0"] >= 0
    assert p["src1"] <= total + 1e-9 and p["src0"] < p["src1"]
    assert p["src0"] <= start + 1e-9 and p["src1"] >= end - 1e-9


# ------------------------------------------------------------------ key points keep their pause


def test_a_key_pause_is_kept_longer_than_a_plain_one():
    w = words_of(
        [("One", 1.0, 1.3), ("two.", 1.4, 1.8), ("Three", 2.9, 3.2), ("four.", 3.3, 3.7), ("Five", 4.8, 5.1), ("six.", 5.2, 5.6)]
    )
    s = sentences_from_words(w)
    plain = build_pieces(w, {0, 1, 2}, s, E)
    key = build_pieces(w, {0, 1, 2}, s, {**E, "key_sids": {0}, "key_pause": 1.3, "key_post": 0.7})
    assert len(plain) == 3  # a 1.1 s pause is above max_pause 0.9: cut
    assert len(key) == 2 and key[0]["src1"] > 3.5 - 1  # after sentence 0 the 1.1 s pause stays whole
    assert key[0]["src1"] >= 3.2  # ... through to the next sentence


def test_rules_pick_questions_and_stressed_returns():
    w = words_of(
        [
            ("Why", 1.0, 1.2),
            ("does", 1.3, 1.5),
            ("it", 1.6, 1.7),
            ("work?", 1.8, 2.2),
            ("Because", 3.0, 3.4),
            ("it", 3.5, 3.6),
            ("does.", 3.7, 4.1),
            ("Then", 4.9, 5.1),
            ("this.", 5.2, 5.6),
        ]
    )
    s = sentences_from_words(w)
    e = env_of(7.0, [(1.0, 2.2), (3.0, 4.1), (4.9, 5.6)])
    e[490:510] = -10.0  # "Then" is stressed after the pause
    keys = edges.RulesKeyPoints().key_sentences(s, w, e, edges.floor_db(e))
    assert 0 in keys  # a question: the answer follows after a beat
    assert 1 in keys  # a pause before a stressed word
    assert 2 not in keys


def test_salience_source_reads_plan_scores():
    src = edges.key_points({"salience": [{"id": 3, "score": 0.9}, {"id": 4, "score": 0.1}]})
    assert src.key_sentences([], [], np.zeros(0), -60.0) == {3}
    assert isinstance(edges.key_points({}), edges.RulesKeyPoints)


# ------------------------------------------------------------------ the gate


def _edl(**kw):
    base = {
        "pieces": [{"src0": 9.2, "src1": 20.0}],
        "source_duration": 30.0,
        "edges": {"last_word_t1": 19.3, "sentence_end": True, "onset": 10.0, "scene_start": 0.0, "override": False},
    }
    base["edges"].update(kw)
    return base


def _env():
    return env_of(30.0, [(10.0, 19.3)], floor=-60.0)


def test_gate_passes_a_clean_edit():
    ok, info = edges.edges_gate(_edl(), _env(), min_tail_s=0.3, master_s=11.0, last_word_out_s=10.3)
    assert ok, info


def test_gate_fails_a_start_inside_the_word():
    edl = _edl()
    edl["pieces"][0]["src0"] = 10.05
    ok, info = edges.edges_gate(edl, _env(), min_tail_s=0.3, master_s=11.0, last_word_out_s=10.3)
    assert not ok and info["start"]["ok"] is False


def test_gate_fails_before_the_scene_start():
    ok, info = edges.edges_gate(_edl(scene_start=9.5), _env(), min_tail_s=0.3, master_s=11.0, last_word_out_s=10.3)
    assert not ok and info["start"]["scene_ok"] is False


def test_gate_fails_a_short_tail():
    ok, info = edges.edges_gate(_edl(), _env(), min_tail_s=0.3, master_s=10.5, last_word_out_s=10.3)
    assert not ok and info["end"]["tail_ok"] is False


def test_gate_fails_when_the_voice_runs_to_the_cut():
    edl = _edl(last_word_t1=19.3)
    edl["pieces"][0]["src1"] = 19.5
    e = env_of(30.0, [(10.0, 25.0)])
    ok, info = edges.edges_gate(edl, e, min_tail_s=0.3, master_s=11.0, last_word_out_s=10.3)
    assert not ok and info["end"]["quiet_ok"] is False


def test_gate_fails_a_word_cut_off_at_the_source_end():
    ok, info = edges.edges_gate(_edl(last_word_t1=29.95), _env(), min_tail_s=0.3, master_s=11.0, last_word_out_s=10.3)
    assert not ok and info["end"]["source_end_ok"] is False


def test_gate_fails_when_not_a_sentence_end():
    ok, info = edges.edges_gate(_edl(sentence_end=False), _env(), min_tail_s=0.3, master_s=11.0, last_word_out_s=10.3)
    assert not ok and info["end"]["sentence_ok"] is False


def test_gate_accepts_a_kept_fragment_when_the_user_says_so():
    edl = _edl(last_word_t1=29.95, sentence_end=False, override=True)
    ok, info = edges.edges_gate(edl, _env(), min_tail_s=0.3, master_s=11.0, last_word_out_s=10.3)
    assert ok and info["override"] is True


def test_gate_checks_the_voice_bus_edges():
    bus = env_of(11.0, [(0.05, 10.0)])
    ok, info = edges.edges_gate(_edl(), _env(), min_tail_s=0.3, master_s=11.0, last_word_out_s=10.3, bus_env=bus)
    assert not ok and info["start"]["bus_ok"] is False
    bus = env_of(11.0, [(0.5, 10.0)])
    ok, _ = edges.edges_gate(_edl(), _env(), min_tail_s=0.3, master_s=11.0, last_word_out_s=10.3, bus_env=bus)
    assert ok


# ------------------------------------------------------------------ the cut stage end to end (synthetic)


def _cut_ctx(tmp_path, spec, voiced, duration, edits=None, scenes=None, aligned=True, silent=()):
    import json

    import soundfile as sf

    from rushes.pipeline import Ctx
    from rushes.profiles import load

    ctx = Ctx(take=tmp_path, outdir=tmp_path / "run", profile=load("talking-head", hardware="cpu"))
    words = words_of(spec, aligned)
    sents = sentences_from_words(words, end_t=duration)
    ing = {"main": str(tmp_path / "take.mp4"), "duration": duration, "fps": 30.0}
    ctx.w("words.json").write_text(json.dumps({"schema": "rushes.words/1", "words": words}))
    ctx.w("sentences.json").write_text(json.dumps({"schema": "rushes.sentences/1", "sentences": sents}))
    ctx.w("ingest.json").write_text(json.dumps(ing))
    ctx.w("transcribe.json").write_text(json.dumps({"schema": "rushes.transcribe/1", "engine": "whisper.cpp", "timing": "asr"}))
    if scenes:
        main = {"scenes": [{"t": t, "frame": 0, "score": 1.0} for t in scenes]}
        ctx.w("analysis.json").write_text(json.dumps({"schema": "rushes.analysis/1", "rushes": {"main": main}}))
    if edits is not None:
        (tmp_path / "edits.json").write_text(json.dumps(edits))
    rate = 16000
    t = np.arange(int(duration * rate)) / rate
    x = 0.0005 * np.random.default_rng(0).standard_normal(len(t))
    for a, b in voiced:
        m = (t >= a) & (t < b)
        u = (t[m] - a) / (b - a)
        x[m] += 0.3 * np.sin(2 * np.pi * (a * 0 + (t[m] - a) * (150 - 30 * u)))  # a falling pitch: a statement's end
    for a, b in silent:  # digital silence: a black card's sound
        x[(t >= a) & (t < b)] = 0.0
    sf.write(ctx.w("voice.wav"), x.astype(np.float32), rate)
    return ctx


TAKE = [
    ("Hello", 2.0, 2.4),
    ("there", 2.5, 2.9),
    ("everyone.", 3.0, 3.6),
    ("Here", 5.0, 5.3),
    ("is", 5.4, 5.5),
    ("the", 5.6, 5.7),
    ("second", 5.8, 6.2),
    ("point.", 6.3, 6.9),
    ("And", 8.0, 8.2),
    ("so", 8.3, 8.5),
    ("we", 8.6, 9.0),
]
VOICE = [(2.0, 3.6), (5.0, 6.9), (8.0, 9.0)]


def test_cut_drops_the_fragment_at_the_source_end_and_gives_a_tail(tmp_path):
    from rushes.stages.cut import build_edl

    ctx = _cut_ctx(tmp_path, TAKE, VOICE, 9.02)
    edl = build_edl(ctx)
    assert not edl["reject"]
    assert any("dropped sentence" in w and "recording cuts it off" in w for w in edl["warnings"])
    assert 2 not in edl["kept_sentences"] and 1 in edl["kept_sentences"]
    assert edl["pieces"][-1]["src1"] <= 7.95 and edl["tail_s"] >= 0.45  # the last kept word ends at 6.9
    assert edl["edges"]["sentence_end"] and edl["lead_s"] >= 0.75 and edl["pieces"][0]["src0"] <= 2.0 - 0.75 + 0.05


def test_edits_keep_overrides_the_fragment_drop(tmp_path):
    from rushes.stages.cut import build_edl

    ctx = _cut_ctx(tmp_path, TAKE, VOICE, 9.02, edits={"keep": [2]})
    edl = build_edl(ctx)
    assert 2 in edl["kept_sentences"] and edl["edges"]["override"] is True
    assert any("kept sentence 2" in w for w in edl["warnings"])
    assert edl["tail_s"] < 0.1  # the source ends with the voice: nothing to give


def test_cut_never_starts_before_the_scene_start(tmp_path):
    from rushes.stages.cut import build_edl

    ctx = _cut_ctx(tmp_path, TAKE, VOICE, 12.0, scenes=[1.9])
    edl = build_edl(ctx)
    assert edl["pieces"][0]["src0"] >= 1.9 - 1e-6 and edl["edges"]["scene_start"] == 1.9
    assert edl["lead_s"] < 0.8 and edl["lead_pad_s"] > 0.6  # no room: the first picture is held for the rest


def test_a_late_first_word_time_starts_at_the_real_onset(tmp_path):
    from rushes.stages.cut import build_edl

    late = [("Hello", 2.6, 2.9), *TAKE[1:8]]  # the recogniser says 0.6 s late; the voice starts at 2.0
    ctx = _cut_ctx(tmp_path, late, VOICE[:2], 12.0, aligned=False)
    edl = build_edl(ctx)
    assert edl["pieces"][0]["src0"] < 2.0 and edl["edges"]["onset"] == pytest.approx(2.0, abs=0.03)


def test_the_defaults_are_a_natural_rhythm():
    from rushes.profiles import load

    p = load("talking-head", hardware="cpu")
    assert p.get("cut.lead_in") >= 0.5 and p.get("cut.tail") >= 0.5
    assert p.get("cut.max_pause") >= 0.9 and p.get("cut.post_roll") >= 0.4 and p.get("cut.pre_roll") >= 0.3
    assert p.get("cut.key_pause") <= p.get("qa.max_pause")


def test_edge_fades_are_ffmpeg_filters():
    from rushes.render.compose import edge_fades

    assert edge_fades(0, 0, 0, 10) == []
    assert edge_fades(0.4, 0.4, 0, 10) == ["fade=t=in:st=0.000000:d=0.400000", "fade=t=out:st=9.600000:d=0.400000"]
    assert edge_fades(0.4, 0, 2.0, 10) == ["fade=t=in:st=2.000000:d=0.400000"]
    assert edge_fades(5, 5, 0, 2)[0].endswith("d=1.000000")  # never more than half the edit


def test_gate_help_names_the_problem():
    from rushes.gatehelp import explain
    from rushes.stages.qa import edges_problem

    info = {"start": {"lead_ok": False, "scene_ok": True}, "end": {"tail_ok": False, "quiet_ok": True}}
    cause, fix = explain("edges_clean", {"edges_problem": edges_problem(info)})
    assert "less than qa.min_lead_s before the first word" in cause and "qa.min_tail_s" in cause
    assert "cut.lead_in" in fix and "cut.tail" in fix


def test_lead_pad_counts_as_lead_and_covers_the_bus_head():
    edl = _edl()
    edl["pieces"][0]["src0"] = 10.0  # the source has no room: the voice starts with the piece
    bus = env_of(11.0, [(0.0, 10.0)])
    ok, info = edges_gate_pad(edl, bus, 0.0)
    assert not ok and info["start"]["lead_ok"] is False
    ok, info = edges_gate_pad(edl, bus, 0.8)
    assert ok and info["start"]["lead_s"] == pytest.approx(0.8)


def edges_gate_pad(edl, bus, pad):
    return edges.edges_gate(edl, _env(), min_tail_s=0.3, master_s=11.0, last_word_out_s=10.3, bus_env=bus, lead_pad_s=pad)


def test_cut_holds_the_first_picture_where_the_source_has_no_room(tmp_path):
    from rushes.stages.cut import build_edl

    ctx = _cut_ctx(tmp_path, TAKE, VOICE, 12.0, scenes=[1.97])
    edl = build_edl(ctx)
    assert edl["lead_pad_s"] == pytest.approx(0.8 - edl["lead_s"], abs=0.04) and edl["fade_in_s"] == 0.0
    ctx2 = _cut_ctx(tmp_path / "b", TAKE, VOICE, 12.0, scenes=[1.97])
    ctx2.profile.values["cut.lead_pad"] = False
    ctx2.profile.values["review.signoff"] = True
    edl2 = build_edl(ctx2)
    assert edl2["lead_pad_s"] == 0.0 and edl2["fade_in_s"] > 0


def test_hands_off_guarantees_the_lead_even_when_padding_was_disabled(tmp_path):
    from rushes.stages.cut import build_edl

    ctx = _cut_ctx(tmp_path, TAKE, VOICE, 12.0, scenes=[1.97])
    ctx.profile.values["cut.lead_pad"] = False
    ctx.profile.values["review.signoff"] = False
    edl = build_edl(ctx)
    assert edl["edges"]["lead_s"] + edl["lead_pad_s"] >= ctx.p("qa.min_lead_s")


def test_hands_off_qa_retries_its_edge_repair_once(ctx_factory, monkeypatch):
    from rushes import pipeline

    ctx = ctx_factory(**{"review.signoff": False})
    calls = []

    def fake_run(c, start, stop, force, only):  # noqa: ANN001
        calls.append((start, stop, force, only))
        if len(calls) == 1:
            c._shared["qa_heal"] = {"edges": {"min_lead_s": 0.14, "min_tail_s": 0.34}}
            return False
        assert json.loads(c.w("qa-heal.json").read_text())["edges"]["min_lead_s"] == 0.14
        return True

    monkeypatch.setattr(pipeline, "_run", fake_run)
    assert pipeline.run(ctx, only=["qa"])
    assert calls == [(None, None, False, ["qa"]), ("cut", "qa", False, None)]


def _silent_dup_ctx(tmp_path):
    import json

    spec = [*TAKE[:3], ("So", 4.0, 4.2), ("why", 4.3, 4.5), ("2023", 4.6, 4.7), ("special?", 4.75, 4.9), *TAKE[3:8]]
    ctx = _cut_ctx(tmp_path, spec, [(2.0, 3.6), (5.0, 7.0)], 12.0, silent=[(3.8, 4.95)])
    words = json.loads(ctx.w("words.json").read_text())["words"]
    for w in words[3:7]:
        w["aligned"] = False  # the recogniser made it up over a silent card
    ctx.w("words.json").write_text(json.dumps({"schema": "rushes.words/1", "words": words}))
    return ctx


def test_a_sentence_over_silence_is_dropped_not_a_failed_run(tmp_path):
    from rushes.stages.cut import build_edl

    edl = build_edl(_silent_dup_ctx(tmp_path))
    assert not edl["reject"] and 1 not in edl["kept_sentences"]
    assert any("no_voice" in w for w in edl["warnings"])


def test_a_partly_kept_sentence_degrades_to_a_drop(tmp_path):
    """Even when the no_voice rule is vetoed, the validator's "partly kept" never fails the run: the sentence goes."""
    import json

    from rushes.stages.cut import build_edl

    ctx = _silent_dup_ctx(tmp_path)
    (tmp_path / "edits.json").write_text(json.dumps({"keep": [1]}))
    edl = build_edl(ctx)
    assert not edl["reject"]
    assert 1 in edl["kept_sentences"] or any("only partly kept" in w for w in edl["warnings"])


def test_floor_ignores_digital_silence():
    e = env_of(10.0, [(5.0, 9.0)], floor=-50.0)
    e[:300] = -180.0  # a black card: digital silence
    assert edges.floor_db(e) == pytest.approx(-50.0)


def test_the_tail_stops_before_cut_speech_that_starts_earlier_than_its_word_time():
    w = words_of([("Hello", 1.0, 1.4), ("there.", 1.5, 2.0), ("And", 3.3, 3.5), ("so", 3.6, 4.0)], aligned=False)
    s = sentences_from_words(w)
    e = env_of(6.0, [(1.0, 2.05), (2.8, 4.0)])  # the next speech really starts at 2.8, its word time says 3.3
    pieces = build_pieces(w, {0}, s, E)
    info = edges.fit_edges(
        pieces,
        w,
        {0},
        s,
        e,
        edges.floor_db(e),
        duration=6.0,
        scene_starts=[],
        lead_in=0.8,
        tail=0.7,
        post_roll=0.45,
        forbidden=[(3.3, 4.0)],
    )
    assert pieces[0]["src1"] <= 2.8 - 0.03 + 1e-9 and info["tail_s"] > 0.5


@settings(max_examples=150, deadline=None)
@given(
    st.lists(st.tuples(st.integers(2, 4), st.floats(0.0, 0.08)), min_size=3, max_size=6),
    st.sampled_from([24.0, 25.0, 29.97, 30.0, 59.94]),
    st.data(),
)
def test_snapping_never_eats_a_kept_word(sentences, fps, data):
    """A cut sentence that ends where the next begins (gaps under a frame): every kept word stays inside a kept piece."""
    from rushes.stages.cut import merge_small, snap, validate

    spec, t = [], 1.0
    for n, gap in sentences:
        for k in range(n):
            spec.append((f"w{len(spec)}" + ("." if k == n - 1 else ""), round(t, 3), round(t + 0.17, 3)))
            t += 0.17 + (gap if k == n - 1 else 0.0)  # words abut inside a sentence, and a sentence may abut the next
    w = words_of(spec)
    s = sentences_from_words(w)
    cut = data.draw(st.integers(0, len(s) - 1))
    kept = {x["id"] for x in s} - {cut}
    Ec = {**E, "frame": 1 / fps, "max_pause": 5.0}
    pieces = build_pieces(w, kept, s, Ec)
    sent_of = {i: x["id"] for x in s for i in range(x["w0"], x["w1"] + 1)}
    forbidden = [(x["t0"], x["t1"]) for x in w if sent_of[x["i"]] not in kept]
    pieces = merge_small(pieces, Ec, forbidden)
    snap(pieces, fps, t + 2.0)
    rej, _ = validate(pieces, w, kept, s, Ec)
    assert not rej, rej
    for x in w:
        if sent_of[x["i"]] in kept:
            assert any(p["src0"] <= x["t0"] + 1 / fps and x["t1"] <= p["src1"] + 1 / fps for p in pieces)


def test_a_removed_filler_right_before_the_first_word_does_not_push_the_start_into_it():
    w = words_of([("uh", 1.0, 1.3), ("hello", 1.4, 1.9), ("there.", 2.0, 2.5)])
    s = sentences_from_words(w)
    e = env_of(6.0, [(1.0, 2.55)])  # the filler runs straight into the word
    pieces = build_pieces(w, {0}, s, E)
    edges.fit_edges(
        pieces,
        w,
        {0},
        s,
        e,
        edges.floor_db(e),
        duration=6.0,
        scene_starts=[],
        lead_in=0.8,
        tail=0.7,
        post_roll=0.45,
        forbidden=[(1.0, 1.4)],
    )
    assert pieces[0]["src0"] <= 1.4


# ------------------------------------------------------------------ review round (findings 1-5)


def test_voice_at_the_first_frame_is_open_whatever_the_recogniser_says():
    # speech starts mid-word at frame 0; the recogniser puts its first word at 0.60
    w = words_of([("rest", 0.6, 0.9), ("of.", 0.95, 1.2), ("New", 3.0, 3.3), ("one.", 3.4, 3.8)])
    s = sentences_from_words(w)
    e = env_of(6.0, [(0.0, 1.25), (3.0, 3.85)])
    assert edges.edge_fragments(w, s, e, 6.0, edges.floor_db(e))["start"] == 0


def test_an_open_start_warns_and_passes_a_hands_off_run_until_keep_confirms(tmp_path):
    from rushes.stages.cut import build_edl

    spec = [("and", 0.0, 0.3), ("there.", 0.35, 0.7), *TAKE[3:8]]  # a lowercase first word may be cut in half
    ctx = _cut_ctx(tmp_path, spec, [(0.0, 0.75), (5.0, 7.0)], 12.0)
    edl = build_edl(ctx)
    assert 0 in edl["kept_sentences"]  # never dropped: a clean "Hello there." looks the same as a cut-off word
    assert edl["edges"]["start_open"] and not edl["edges"]["start_keep"]
    assert any("first frame" in x for x in edl["warnings"])
    ok, info = edges.edges_gate(
        edl, _env_for(ctx), min_tail_s=0.3, master_s=11.0, last_word_out_s=10.3, lead_pad_s=edl["lead_pad_s"]
    )
    assert ok and info["start"]["unconfirmed_open"] is True  # a warning and a QA notice, never a failed unattended run
    ctx2 = _cut_ctx(tmp_path / "k", spec, [(0.0, 0.75), (5.0, 7.0)], 12.0, edits={"keep": [0]})
    edl2 = build_edl(ctx2)
    assert edl2["edges"]["start_keep"]
    ok2, info2 = edges.edges_gate(
        edl2, _env_for(ctx2), min_tail_s=0.3, master_s=11.0, last_word_out_s=10.3, lead_pad_s=edl2["lead_pad_s"]
    )
    assert info2["start"]["unconfirmed_open"] is False


def _env_for(ctx):
    from rushes import trims

    return trims.envelope_file(ctx.w("voice.wav"), 0.01)


def test_an_edit_that_ends_before_unrecognised_speech_fails_the_gate(tmp_path):
    from rushes.stages.cut import build_edl

    spec = [("We", 1.0, 1.2), ("need", 1.3, 1.5), ("to", 1.6, 1.8)]  # "fix it" at 2.6-3.2 was missed
    ctx = _cut_ctx(tmp_path, spec, [(1.0, 1.85), (2.6, 3.2)], 6.0)
    edl = build_edl(ctx)
    assert edl["edges"]["unaccounted_s"] >= 0.5 and not edl["edges"]["sentence_end"]
    ok, info = edges.edges_gate(edl, _env_for(ctx), min_tail_s=0.3, master_s=edl["runtime"], last_word_out_s=edl["runtime"] - 0.5)
    assert not ok and not info["end"]["complete_ok"]


def test_cut_speech_that_starts_before_its_word_time_is_accounted_for(tmp_path):
    from rushes.stages.cut import build_edl

    ctx = _cut_ctx(tmp_path, TAKE, VOICE, 9.02)  # the dropped fragment is voiced, with a late word time
    assert build_edl(ctx)["edges"]["unaccounted_s"] < 0.3


def test_quiet_unaligned_speech_is_kept_and_reviewed(tmp_path):
    import json

    from rushes.stages.cut import build_edl

    ctx = _silent_dup_ctx(tmp_path)
    # real speech at -45 dBFS in a -50 dBFS room: nothing aligned, but it is sound, so never dropped
    import soundfile as sf

    rate = 16000
    t = np.arange(int(12.0 * rate)) / rate
    x = 0.003 * np.random.default_rng(1).standard_normal(len(t))
    for a, b in [(2.0, 3.6), (4.0, 4.9), (5.0, 7.0)]:
        m = (t >= a) & (t < b)
        x[m] += 0.0056 * np.sin(2 * np.pi * 140 * t[m]) + 0.3 * (a == 5.0) * np.sin(2 * np.pi * 140 * t[m])
    sf.write(ctx.w("voice.wav"), x.astype(np.float32), rate)
    edl = build_edl(ctx)
    assert 1 in edl["kept_sentences"] and not any("no_voice" in w for w in edl["warnings"])
    assert json.loads(ctx.w("edl.json").read_text())["reject"] == []


def test_a_retake_ending_where_the_next_word_starts_keeps_that_word_whole(tmp_path):
    from rushes.stages.cut import build_edl

    spec = [
        ("Bad", 1.0, 1.4),
        ("one.", 1.45, 1.79),
        ("Good", 1.80, 2.2),
        ("one.", 2.25, 2.7),
        ("Next", 4.0, 4.4),
        ("up.", 4.45, 4.9),
    ]
    ctx = _cut_ctx(tmp_path, spec, [(1.0, 2.75), (4.0, 4.95)], 8.0, edits={"cut": [0]})
    edl = build_edl(ctx)
    assert not edl["reject"] and not any("dropped sentences" in w for w in edl["warnings"])
    assert 1 in edl["kept_sentences"] and any(p["src0"] <= 1.80 for p in edl["pieces"])


def test_a_partly_kept_sentence_with_sound_fails_loudly_instead_of_being_dropped(tmp_path):
    from rushes.stages import cut as cut_mod

    ctx = _silent_dup_ctx(tmp_path)
    (tmp_path / "edits.json").write_text('{"keep": [1]}')
    real = cut_mod.validate
    cut_mod.validate = lambda *a, **k: (["sentence 1 is only partly kept (word 'we' at 4.60s)"], [])
    try:
        with pytest.raises(Exception, match="partly kept|rejected"):
            cut_mod.build_edl(ctx)
    finally:
        cut_mod.validate = real


def test_master_offset_is_one_frame_exact_number(tmp_path):
    from rushes.stages.cut import write_cmx_edl
    from rushes.timeline import master_offset_s

    edl = {"out_fps": 30.0, "lead_pad_s": 0.7667}
    assert master_offset_s(edl) == pytest.approx(23 / 30, abs=1e-6)
    assert master_offset_s(edl, {"intro_frames": 30}) == 1.0  # the rendered master wins over the plan
    assert master_offset_s({"out_fps": 30.0}) == 0.0
    assert master_offset_s({"out_fps": 30.0, "lead_pad_s": 0.5, "master_offset_s": 1.0}) == 1.0  # an intro/sting adds here
    pieces = [{"src0": 2.0, "src1": 4.0, "out0": 0.0, "out1": 2.0}]
    write_cmx_edl(pieces, 30.0, "r", tmp_path / "a.edl", offset=1.0)
    assert "00:00:01:00 00:00:03:00" in (tmp_path / "a.edl").read_text()  # record times start at the offset


@settings(max_examples=120, deadline=None)
@given(
    st.lists(st.tuples(st.integers(2, 4), st.floats(0.0, 1.2)), min_size=3, max_size=6),
    st.sampled_from([24.0, 29.97, 30.0, 59.94]),
    st.floats(0.0, 1.0),
    st.data(),
)
def test_end_to_end_kept_words_stay_whole_after_fit_merge_and_snap(sentences, fps, lead_in, data):
    """Fit the edges, merge, snap: every kept word is still whole inside a kept piece, any cut sentence, any pacing."""
    from rushes.stages.cut import merge_small, snap, validate

    spec, t = [], 1.0
    for n, gap in sentences:
        for k in range(n):
            spec.append((f"w{len(spec)}" + ("." if k == n - 1 else ""), round(t, 3), round(t + 0.17, 3)))
            t += 0.17 + (gap if k == n - 1 else 0.0)
    w = words_of(spec)
    s = sentences_from_words(w)
    cut = data.draw(st.integers(0, len(s) - 1))
    kept = {x["id"] for x in s} - {cut}
    duration = t + 2.0
    Ec = {**E, "frame": 1 / fps, "max_pause": 5.0}
    pieces = build_pieces(w, kept, s, Ec)
    sent_of = {i: x["id"] for x in s for i in range(x["w0"], x["w1"] + 1)}
    forbidden = [(x["t0"], x["t1"]) for x in w if sent_of[x["i"]] not in kept]
    e = env_of(duration, [(x["t0"], x["t1"]) for x in w])
    edges.fit_edges(
        pieces,
        w,
        kept,
        s,
        e,
        edges.floor_db(e),
        duration=duration,
        scene_starts=[],
        lead_in=lead_in,
        tail=0.7,
        post_roll=0.45,
        forbidden=forbidden,
    )
    pieces = merge_small(pieces, Ec, forbidden)
    snap(pieces, fps, duration)
    rej, _ = validate(pieces, w, kept, s, Ec)
    assert not rej, rej


@settings(max_examples=100, deadline=None)
@given(
    st.sampled_from([24.0, 29.97, 30.0, 59.94]),
    st.floats(0.0, 1.5),
    st.floats(5.0, 600.0),
    st.lists(st.floats(0.0, 1.0), max_size=5),
)
def test_draft_and_full_agree_on_master_time_cues_chapters_and_runtime(fps, pad, runtime, chapter_fracs):
    """Draft and full render the same EDL and both join ``lead_pad_frames`` held frames: master-time cues, chapters and
    runtime are identical between them, and equal to the plan (a rendered master.json never moves them), with or without
    a held lead (pad 0)."""
    from rushes.stages.render import lead_pad_frames
    from rushes.timeline import master_chapters, master_offset_s, master_runtime

    edl = {
        "out_fps": fps,
        "runtime": runtime,
        "lead_pad_s": round(round(pad * fps) / fps, 4),
        "chapters": [{"t": round(f * runtime, 3), "title": f"c{i}"} for i, f in enumerate(sorted(chapter_fracs))],
    }
    n = lead_pad_frames(edl, fps)
    full, draft = {"intro_frames": n, "bumper_frames": n}, {"intro_frames": n}
    cues = [(0.5, 1.5), (runtime - 1.0, runtime - 0.2)]
    for master in (None, full, draft):
        assert master_offset_s(edl, master) == pytest.approx(n / fps, abs=1e-5)
        assert master_runtime(edl, master) == pytest.approx(runtime + n / fps, abs=1e-3)
    shifted = [[(a + master_offset_s(edl, m), b + master_offset_s(edl, m)) for a, b in cues] for m in (None, full, draft)]
    assert shifted[0] == shifted[1] == shifted[2]
    assert master_chapters(edl, full) == master_chapters(edl, draft) == master_chapters(edl, None)
    if n == 0:
        assert master_chapters(edl, None) == edl["chapters"] and master_runtime(edl) == pytest.approx(runtime, abs=1e-3)


# ------------------------------------------------------------------ the edit ends on a complete sentence

# the NASA head excerpt's last four sentences (words.json timings): the source stops mid-sentence
NASA_END = [
    ("and", 52.2, 52.4), ("we", 52.5, 52.6), ("are", 52.7, 52.9), ("seeing", 53.0, 53.4), ("the", 53.5, 53.6),
    ("impacts", 53.7, 54.2), ("of", 54.3, 54.4), ("those.", 54.5, 54.78),
    ("We're", 54.9, 55.2), ("seeing", 55.3, 55.6), ("those", 55.7, 55.9), ("impacts", 56.0, 56.3), ("in", 56.4, 56.46),
    ("heat", 57.0, 57.3), ("waves,", 57.4, 57.8), ("in", 57.9, 58.0), ("intense", 58.1, 58.5), ("rainfall,", 58.6, 59.2),
    ("in", 59.3, 59.4), ("sea...", 59.5, 59.98),
]  # fmt: skip


def _ends(words, **kw):
    sents = sentences_from_words(words, end_t=kw.pop("end_t", None))
    return sents, edges.incomplete_ending(sents, words, **kw)


def test_ending_trims_to_the_last_complete_sentence_nasa():
    words = words_of(NASA_END)
    sents, drop = _ends(words, within=15.0)
    texts = [" ".join(words[i]["w"] for i in range(s["w0"], s["w1"] + 1)) for s in sents]
    assert texts[0].endswith("of those.")
    assert drop == [s["id"] for s in sents[1:]] and len(drop) >= 1


def test_ending_unchanged_when_no_complete_sentence_within_the_window():
    words = words_of(NASA_END)
    assert _ends(words, within=2.0)[1] == []  # "those." ended 5 s before the last word
    assert _ends(words, within=0)[1] == []  # off
    done = words_of([("All", 1.0, 1.2), ("done.", 1.3, 1.8)])
    assert _ends(done, within=15.0)[1] == []  # already complete
    only = words_of([("seeing", 1.0, 1.4), ("those", 1.5, 1.8), ("impacts", 1.9, 2.3), ("in", 2.4, 2.5)])
    assert _ends(only, within=15.0)[1] == []  # nothing complete to end on


def test_ending_respects_keep_and_cut():
    words = words_of(NASA_END)
    sents = sentences_from_words(words)
    assert edges.incomplete_ending(sents, words, within=15.0, keep={sents[-1]["id"]}) == []
    assert edges.incomplete_ending(sents, words, within=15.0, cut={sents[-1]["id"]}) != [] or len(sents) == 2


@settings(max_examples=60, deadline=None)
@given(st.integers(1, 4), st.integers(1, 4), st.floats(0.0, 20.0), st.booleans())
def test_ending_property_never_leaves_an_incomplete_last_sentence_when_a_complete_one_is_in_reach(
    n_done, n_frag, within, tail_dots
):
    spec, t = [], 1.0
    for i in range(n_done):
        spec += [(f"w{i}a", t, t + 0.3), (f"w{i}b.", t + 0.4, t + 0.7)]
        t += 2.0
    for i in range(n_frag):
        spec += [(f"f{i}a", t, t + 0.3), (f"f{i}b..." if tail_dots and i == n_frag - 1 else f"f{i}b", t + 0.4, t + 0.7)]
        t += 0.45  # fragments run on: no pause that would split them
    words = words_of(spec)
    sents = sentences_from_words(words)
    drop = edges.incomplete_ending(sents, words, within=within)
    kept = [s for s in sents if s["id"] not in drop]
    last_done_t1 = max(
        words[s["w1"]]["t1"] for s in sents if words[s["w1"]]["w"].endswith(".") and not words[s["w1"]]["w"].endswith("...")
    )
    end_t1 = words[sents[-1]["w1"]]["t1"]
    complete = not words[sents[-1]["w1"]]["w"].rstrip().endswith(("...", "…")) and words[sents[-1]["w1"]]["w"].endswith(
        (".", "?", "!")
    )
    if complete or end_t1 - last_done_t1 > within:
        assert drop == [] and kept == sents
    else:
        assert drop and words[kept[-1]["w1"]]["w"].endswith(".") and all(d > kept[-1]["id"] for d in drop)
        assert kept == sents[: len(kept)]  # only a trailing run is ever dropped


def test_cut_ends_on_the_last_complete_sentence_and_records_a_review(tmp_path):
    from rushes.stages.cut import build_edl

    spec = [("Hello", 2.0, 2.4), ("there", 2.5, 2.9), ("everyone.", 3.0, 3.6),
            ("Here", 5.0, 5.3), ("is", 5.4, 5.5), ("the", 5.6, 5.7), ("second", 5.8, 6.2), ("point", 6.3, 6.6), ("of", 6.7, 6.9)]  # fmt: skip
    ctx = _cut_ctx(tmp_path, spec, [(2.0, 3.6), (5.0, 6.9)], 12.0)
    edl = build_edl(ctx)
    assert edl["kept_sentences"] == [0] and edl["tail_s"] >= 0.45
    assert any("ending trimmed to the last complete sentence" in w and "mid-sentence" in w for w in edl["warnings"])
    (tmp_path / "b").mkdir()
    ctx2 = _cut_ctx(tmp_path / "b", spec, [(2.0, 3.6), (5.0, 6.9)], 12.0, edits={"keep": [1]})
    assert 1 in build_edl(ctx2)["kept_sentences"]


# ------------------------------------------------------------------ second review round


def test_start_open_on_a_one_sentence_take_and_on_a_short_onset():
    w = words_of([("rest", 0.6, 1.2), ("of.", 1.25, 1.6)])
    s = sentences_from_words(w)
    assert len(s) == 1
    e = env_of(4.0, [(0.0, 1.7)])
    assert edges.edge_fragments(w, s, e, 4.0, edges.floor_db(e))["start"] == 0
    # a voiced onset of 40 ms at frame 0 inside 100 ms of quiet: the average would miss it
    e2 = env_of(6.0, [(0.0, 0.04), (3.0, 3.8)])
    w2 = words_of([("rest", 0.6, 0.9), ("of.", 0.95, 1.2), ("New", 3.0, 3.3), ("one.", 3.4, 3.8)])
    assert edges.edge_fragments(w2, sentences_from_words(w2), e2, 6.0, edges.floor_db(e2))["start"] == 0


def test_a_capitalised_first_word_does_not_clear_voice_at_frame_zero():
    w = words_of([("Hello", 0.05, 0.4), ("there.", 0.45, 0.9), ("New", 3.0, 3.3), ("one.", 3.4, 3.8)])
    s = sentences_from_words(w)
    e = env_of(6.0, [(0.0, 0.95), (3.0, 3.85)])
    assert edges.edge_fragments(w, s, e, 6.0, edges.floor_db(e))["start"] == 0  # needs keep, whatever the recogniser wrote
    e2 = env_of(6.0, [(0.0, 0.95), (3.0, 3.85)])
    e2[:3] = e2[3] - 30  # the onset ramps up from quiet: a real start
    assert edges.edge_fragments(w, s, e2, 6.0, edges.floor_db(e2))["start"] is None
    e3 = env_of(6.0, [(0.3, 0.95), (3.0, 3.85)])  # a clean start after a beat of quiet: nothing to flag
    assert edges.edge_fragments(w, s, e3, 6.0, edges.floor_db(e3))["start"] is None


def test_quiet_speech_unaligned_is_never_dropped_as_silence():
    s = [{"id": 0, "t0": 1.0, "t1": 2.0}]
    e = np.full(300, -70.0)  # a very quiet voice or a quiet room: -70 dBFS is not absolute silence
    assert edges.absolutely_silent(s, {0}, e) == set()
    assert edges.absolutely_silent(s, {0}, np.full(300, -150.0)) == {0}


def test_runon_speech_after_the_last_word_gets_a_tail_pad(tmp_path):
    from rushes.stages.cut import build_edl

    # sentence 0 ends and the next (cut) sentence starts 40 ms later: no silence to give a tail
    spec = [
        ("Hello", 2.0, 2.4),
        ("there", 2.5, 2.9),
        ("everyone.", 3.0, 3.6),
        ("We're", 3.64, 3.9),
        ("seeing", 4.0, 4.4),
        ("impacts", 4.5, 4.7),
        ("in", 4.75, 4.9),
    ]
    ctx = _cut_ctx(tmp_path, spec, [(2.0, 4.9)], 10.0)
    edl = build_edl(ctx)
    assert edl["kept_sentences"] == [0]
    assert edl["pieces"][-1]["src1"] <= 3.75 and edl["tail_s"] < 0.3
    assert edl["tail_pad_s"] >= 0.3 and edl["master_tail_s"] == pytest.approx(edl["tail_pad_s"]) and edl["fade_out_s"] == 0.0


def test_a_configured_intro_and_outro_are_planned_into_the_master_time(tmp_path):
    import subprocess

    from rushes import timeline

    r = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x36:r=30:d=2.0",
            "-pix_fmt",
            "yuv420p",
            str(tmp_path / "i.mp4"),
        ],
        capture_output=True,
    )
    if r.returncode != 0:
        pytest.skip("needs ffmpeg")
    assert timeline.planned_bumpers(str(tmp_path / "i.mp4"), None, 30.0) == (2.0, 0.0)
    assert timeline.planned_bumpers(str(tmp_path / "nope.mp4"), str(tmp_path / "i.mp4"), 30.0) == (0.0, 2.0)
    edl = {"out_fps": 30.0, "runtime": 10.0, "master_offset_s": 2.0, "master_tail_s": 1.5}
    assert timeline.master_offset_s(edl) == 2.0 and timeline.master_runtime(edl) == 13.5
    done = {"intro_frames": 60, "bumper_frames": 105}
    assert timeline.master_runtime(edl, done) == pytest.approx(10.0 + 2.0 + 1.5)


def test_review_pack_and_before_after_carry_the_master_offset(tmp_path):
    import json

    from rushes import review_pack
    from rushes.serve.media import _master_offset

    pieces = [{"src0": 0.0, "src1": 2.0, "out0": 0.0, "out1": 2.0, "f0": 0, "f1": 60, "sids": [0], "rush": "main"}]
    edl = {"fps": 30.0, "out_fps": 30.0, "pieces": pieces, "runtime": 2.0, "chapters": [], "lead_pad_s": 0.5}
    assert review_pack.pack(edl)["master_offset_s"] == 0.5
    assert "master_offset_s" not in review_pack.pack({**edl, "lead_pad_s": 0.0})
    assert review_pack.pack(edl, master={"intro_frames": 30})["master_offset_s"] == 1.0
    (tmp_path / "out").mkdir()
    assert _master_offset(tmp_path, edl) == 0.5
    (tmp_path / "out" / "master.json").write_text(json.dumps({"intro_frames": 45}))
    assert _master_offset(tmp_path, edl) == 1.5


def test_an_unpunctuated_sentence_followed_by_a_pause_is_complete():
    # the NASA tail excerpt: the recogniser left the full stop out of "...longer time series", a fragment follows 0.9 s later
    spec = [("It", 1.0, 1.2), ("is", 1.3, 1.5), ("done.", 1.6, 2.0), ("We", 5.0, 5.2), ("have", 5.3, 5.5), ("longer", 5.6, 5.9),
            ("time", 6.0, 6.2), ("series", 6.3, 6.8), ("and", 8.2, 8.4), ("how", 8.5, 8.7), ("that", 8.8, 9.0)]  # fmt: skip
    words = words_of(spec)
    sents = [{"id": i, "w0": a, "w1": b} for i, (a, b) in enumerate([(0, 2), (3, 7), (8, 10)])]
    assert edges.sentence_complete(sents, 1, words) is True
    assert edges.incomplete_ending(sents, words, within=15.0, cut={2}) == []  # the dropped fragment is not the ending
    # a preposition left hanging is not finished even with a pause after it
    spec2 = [
        *spec[:3],
        ("We're", 5.0, 5.3),
        ("seeing", 5.4, 5.7),
        ("those", 5.8, 6.0),
        ("impacts", 6.1, 6.4),
        ("in", 6.5, 6.6),
        ("heat", 7.5, 7.8),
    ]
    w2 = words_of(spec2)
    s2 = [{"id": i, "w0": a, "w1": b} for i, (a, b) in enumerate([(0, 2), (3, 7), (8, 8)])]
    assert edges.sentence_complete(s2, 1, w2) is False
    assert edges.incomplete_ending(s2, w2, within=15.0, cut={2}) == [1]
    # the last words of a recording count as ended when the source stays quiet after them
    assert edges.sentence_complete(sents[:2], 1, words[:8], end_t=9.0) is True
    assert edges.sentence_complete(sents[:2], 1, words[:8], end_t=7.0) is False


# ------------------------------------------------------------------ endings: function words, source end, pitch


def _nasa_with(last_in="in.", end_t=None):
    spec = [(w, a, b) for w, a, b in NASA_END[:13]]
    spec[-1] = (last_in, 56.4, 56.46)  # the recogniser punctuates the fragment
    words = words_of(spec)
    sents = [{"id": 0, "w0": 0, "w1": 7}, {"id": 1, "w0": 8, "w1": 12}]
    return words, sents


def test_the_real_nasa_ending_is_never_impacts_in_even_with_a_full_stop_and_a_source_end_right_after():
    words, sents = _nasa_with("in.")
    for end_t in (None, 56.9, 60.0):
        assert edges.sentence_complete(sents, 1, words, end_t) is False  # "in." is a preposition
        assert edges.incomplete_ending(sents, words, within=15.0, end_t=end_t) == [1]
    assert edges.sentence_complete(sents, 0, words, 60.0) is True  # "...of those." is the last complete sentence


@pytest.mark.parametrize(
    "w",
    [
        "in",
        "to",
        "the",
        "a",
        "an",
        "and",
        "or",
        "but",
        "of",
        "for",
        "with",
        "at",
        "on",
        "from",
        "that",
        "which",
        "because",
        "is",
        "are",
        "was",
    ],
)
def test_property_a_function_word_never_ends_a_sentence(w):
    words = words_of([("Fine.", 1.0, 1.5), ("This", 3.0, 3.3), (w + ".", 3.4, 3.7), ("Next", 6.0, 6.3)])
    sents = [{"id": 0, "w0": 0, "w1": 0}, {"id": 1, "w0": 1, "w1": 2}, {"id": 2, "w0": 3, "w1": 3}]
    assert edges.sentence_complete(sents, 1, words) is False
    assert edges.incomplete_ending(sents, words, within=15.0, cut={2}) == [1]


@settings(max_examples=40, deadline=None)
@given(st.floats(0.0, 0.49))
def test_property_a_source_end_close_to_the_last_word_counts_only_with_another_sign(gap):
    words = words_of([("Fine.", 1.0, 1.5), ("All", 3.0, 3.3), ("done.", 3.4, 3.7)])
    sents = [{"id": 0, "w0": 0, "w1": 0}, {"id": 1, "w0": 1, "w1": 2}]
    end = 3.7 + gap
    assert edges.sentence_complete(sents, 1, words, end_t=end) is True  # punctuated: "All done." survives
    assert edges.sentence_complete(sents, 1, words, end_t=end, falls=True) is True
    assert edges.incomplete_ending(sents, words, within=15.0, end_t=end, falls=lambda w: True) == []
    assert edges.sentence_complete(sents, 1, words, end_t=end, falls=False) is False  # flat pitch as well: cut off
    bare = words_of([("Fine.", 1.0, 1.5), ("All", 3.0, 3.3), ("done", 3.4, 3.7)])  # no full stop as well
    assert edges.sentence_complete(sents, 1, bare, end_t=end) is False
    assert edges.incomplete_ending(sents, bare, within=15.0, end_t=end) == [1]
    ending_in = words_of([("Fine.", 1.0, 1.5), ("Seeing", 3.0, 3.3), ("in.", 3.4, 3.7)])
    assert edges.sentence_complete(sents, 1, ending_in, end_t=end, falls=True) is False  # a function word, always


def _tone(f0, f1, secs=0.5, rate=16000):
    t = np.arange(int(secs * rate)) / rate
    return (0.3 * np.sin(2 * np.pi * (f0 * t + (f1 - f0) * t * t / (2 * secs)))).astype(np.float32), rate


@settings(max_examples=25, deadline=None)
@given(st.floats(110.0, 220.0), st.floats(0.12, 0.35))
def test_property_pitch_fall_and_rise(f0, drop):
    y, r = _tone(f0, f0 * (1 - drop))
    assert edges.pitch_falls(y, r, 0.0, 0.5) is True
    y2, r = _tone(f0, f0 * (1 + drop))
    assert edges.pitch_falls(y2, r, 0.0, 0.5) is False
    assert edges.pitch_falls(np.zeros(8000, np.float32), 16000, 0.0, 0.5) is None  # silence: no verdict


def test_a_flat_pitch_ending_is_unfinished_unless_it_is_a_question_or_followed_by_a_pause():
    words = words_of([("Fine.", 1.0, 1.5), ("All", 3.0, 3.3), ("done.", 3.4, 3.7), ("Next", 3.8, 4.1)])  # runs straight on
    sents = [{"id": 0, "w0": 0, "w1": 0}, {"id": 1, "w0": 1, "w1": 2}, {"id": 2, "w0": 3, "w1": 3}]
    assert edges.sentence_complete(sents, 1, words, falls=False) is False
    assert edges.sentence_complete(sents, 1, words, falls=True) is True
    assert edges.sentence_complete(sents, 1, words, falls=None) is True  # no verdict: punctuation decides
    assert edges.incomplete_ending(sents, words, within=15.0, cut={2}, falls=lambda w: False) == [1]
    q = words_of([("Fine.", 1.0, 1.5), ("Why", 3.0, 3.3), ("ready?", 3.4, 3.7), ("Next", 3.8, 4.1)])
    assert edges.sentence_complete(sents, 1, q, falls=False) is True
    paused = words_of([("Fine.", 1.0, 1.5), ("All", 3.0, 3.3), ("done.", 3.4, 3.7), ("Next", 6.0, 6.3)])
    assert edges.sentence_complete(sents, 1, paused, falls=False) is True  # a 2 s pause outweighs a one-word pitch track


def test_a_flat_pitch_does_not_veto_a_last_sentence_the_source_leaves_quiet_after():
    words = words_of([("Fine.", 1.0, 1.5), ("Thanks", 3.0, 3.3), ("watching.", 3.4, 3.7)])
    sents = [{"id": 0, "w0": 0, "w1": 0}, {"id": 1, "w0": 1, "w1": 2}]
    assert edges.sentence_complete(sents, 1, words, end_t=6.0, falls=False) is True
    assert edges.sentence_complete(sents, 1, words, end_t=3.9, falls=False) is False  # the source stops right after it, flat


def test_restoring_an_unpunctuated_ending_near_the_source_end_passes_edges_clean(tmp_path):
    from rushes.stages.cut import build_edl

    spec = [("Hello", 2.0, 2.4), ("there", 2.5, 2.9), ("everyone.", 3.0, 3.6), ("Here", 5.0, 5.3), ("is", 5.4, 5.5), ("the", 5.6, 5.7), ("second", 5.8, 6.2), ("point", 6.3, 6.8)]  # fmt: skip
    ctx = _cut_ctx(tmp_path, spec, [(2.0, 3.6), (5.0, 6.8)], 7.0)  # no full stop, the source ends 0.2 s after it
    edl = build_edl(ctx)
    assert edl["kept_sentences"] == [0] and any("ending trimmed" in w for w in edl["warnings"])
    (tmp_path / "b").mkdir()
    ctx2 = _cut_ctx(tmp_path / "b", spec, [(2.0, 3.6), (5.0, 6.8)], 7.0, edits={"keep": [1]})
    edl2 = build_edl(ctx2)
    assert 1 in edl2["kept_sentences"] and edl2["edges"]["override"] is True
    ok, info = edges.edges_gate(
        edl2, _env_for(ctx2), min_tail_s=0.3, master_s=edl2["runtime"], last_word_out_s=edl2["runtime"] - 0.2
    )
    assert info["override"] is True and ok, info


def test_sting_in_the_timeline_and_a_lead_in_beat_share_one_master_offset(tmp_path):
    import subprocess

    from rushes import timeline
    from rushes.stages.cut import build_edl

    clip = tmp_path / "sting.mp4"
    r = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x36:r=30:d=1.0",
            "-pix_fmt",
            "yuv420p",
            str(clip),
        ],
        capture_output=True,
    )
    if r.returncode != 0:
        pytest.skip("needs ffmpeg")
    spec = [("Hello", 0.3, 0.7), ("there", 0.8, 1.2), ("everyone", 1.3, 4.6), ("today.", 4.7, 5.3),
            ("Here", 7.0, 7.3), ("is", 7.4, 7.5), ("the", 7.6, 7.7), ("second", 7.8, 8.2), ("point.", 8.3, 8.9)]  # fmt: skip
    ctx = _cut_ctx(tmp_path, spec, [(0.3, 5.3), (7.0, 8.9)], 12.0)
    ctx.profile.values["render.intro"] = str(clip)
    ctx.profile.values["intro.place"] = "after_hook"
    edl = build_edl(ctx)
    sting = edl["intro"]
    assert sting["place"] == "after_hook" and sting["frames"] == 30
    assert edl["lead_pad_s"] > 0.3  # no room before the first word: the render holds the first picture
    # one offset: the held picture only. The sting is inside runtime and every cue time, so it adds nothing a second time
    assert edl["master_offset_s"] == pytest.approx(edl["lead_pad_s"]) and edl["master_tail_s"] == pytest.approx(
        edl.get("tail_pad_s", 0.0)
    )
    off = timeline.master_offset_s(edl)
    assert off == pytest.approx(edl["lead_pad_s"], abs=1 / 30)
    assert timeline.master_runtime(edl) == pytest.approx(edl["runtime"] + off + edl["master_tail_s"], abs=1e-3)
    rendered = {"intro_frames": round(off * 30), "timeline_intro_frames": 30, "bumper_frames": round(off * 30) + 30}
    assert timeline.master_offset_s(edl, rendered) == pytest.approx(off, abs=1e-6)
    assert timeline.master_tail_s(edl, rendered) == 0.0  # the sting is not a tail
    assert timeline.master_runtime(edl, rendered) == pytest.approx(edl["runtime"] + off, abs=1e-3)
    assert [c["t"] for c in timeline.master_chapters({**edl, "chapters": [{"t": 3.0, "title": "x"}]}, rendered)] == [
        round(3.0 + off, 3)
    ]
    cmx = ctx.o("timeline.edl")
    assert cmx.exists()
    text = cmx.read_text()  # the CMX record times start at the same offset, the sting is an event of its own
    assert "sting.mp4" in text and text.count("AX       AA/V") == len(edl["pieces"]) + 1
    first = text.splitlines()[3].split()
    assert first[-2] == f"00:00:{int(off):02d}:{round((off % 1) * 30):02d}"


# ------------------------------------------------------------------ rev 5: sting + lead hold in QA, package from the plan


def test_audio_offset_skips_the_lead_hold_with_an_after_hook_sting(tmp_path):
    import soundfile as sf

    from rushes.stages.qa import audio_offset_ms, audio_offset_skip

    fps, sr = 30.0, 16000
    rng = np.random.default_rng(1)
    voice = (0.3 * rng.standard_normal(sr * 6)).astype(np.float32)
    hold = np.zeros(int(sr * 0.7667), dtype=np.float32)  # the held lead-in picture is silent
    sf.write(tmp_path / "ref.wav", voice, sr)
    sf.write(tmp_path / "out.wav", np.concatenate([hold, voice]), sr)
    mj = {"intro_place": "after_hook", "bumper_frames": 23 + 45, "intro_frames": 23, "timeline_intro_frames": 45}
    skip = audio_offset_skip(mj, fps)
    assert skip == pytest.approx(23 / fps)
    off = audio_offset_ms(tmp_path / "ref.wav", tmp_path / "out.wav", skip_s=skip)
    assert off is not None and abs(off) <= 500.0 / fps  # within the gate's tolerance
    assert audio_offset_skip({"intro_place": "after_hook", "bumper_frames": 45, "intro_frames": 0}, fps) == 0.0
    assert audio_offset_skip({"bumper_frames": 0}, fps) == 0.0


def test_package_takes_master_time_from_the_plan_not_a_previous_master():
    import inspect

    from rushes.stages import package

    src = inspect.getsource(package.package)
    assert 'ctx.o("master.json")' not in src and '"master"' not in src  # no read of a master the DAG may not have rendered yet
    from rushes.timeline import master_chapters, master_runtime

    edl = {
        "out_fps": 30.0,
        "runtime": 20.0,
        "master_offset_s": 0.7667,
        "master_tail_s": 0.5,
        "chapters": [{"t": 4.0, "title": "a"}],
    }
    assert master_chapters(edl)[0]["t"] == pytest.approx(4.0 + 0.7667, abs=1 / 30)
    assert master_runtime(edl) == pytest.approx(20.0 + 0.7667 + 0.5, abs=1 / 30)
