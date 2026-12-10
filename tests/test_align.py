"""CTC forced alignment (rushes.align) on synthetic log-probabilities: no model needed."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rushes import align


def planted(T: int, spikes: dict[int, int]) -> np.ndarray:
    """Log-probs: blank everywhere, the given token at the given frames."""
    lg = np.full((T, len(align.VOCAB)), -8.0)
    lg[:, align.BLANK] = 0.0
    for f, tok in spikes.items():
        lg[f, :] = -8.0
        lg[f, tok] = 0.0
    return align.log_softmax(lg)


def test_tokens_of():
    assert align.tokens_of("Uh,") == [align._IDX["U"], align._IDX["H"]]
    assert align.tokens_of("it's") == [align._IDX[c] for c in "IT'S"]
    assert align.tokens_of("Montréal") == align.tokens_of("MONTREAL")
    assert align.tokens_of("2023") == align.tokens_of("twenty twenty three")


def test_ctc_align_recovers_planted_spikes():
    toks = align.tokens_of("ab")
    lp = planted(50, {10: toks[0], 31: toks[1]})
    assert align.ctc_align(lp, toks) == [10, 31]
    assert align.ctc_align(planted(1, {}), toks) is None
    assert align.ctc_align(lp, []) == []


def fake_emitter(words_at: list[tuple[str, float]], T: int):
    """Plant each word's letters 2 frames apart from its start time."""
    spikes = {}
    for w, t in words_at:
        f = round(t / 0.02)
        for k, tok in enumerate(align.tokens_of(w)):
            spikes[f + 2 * k] = tok
    lp = planted(T, spikes)
    return lambda x: lp


def test_align_words_moves_drifted_words_and_keeps_asr_times():
    truth = [("so", 0.40), ("uh", 1.20), ("if", 2.80), ("you", 3.10)]
    asr = [{"w": w, "t0": t - 0.9 if t > 2 else t, "t1": t - 0.7 if t > 2 else t + 0.2} for w, t in truth]  # drifted
    out, n = align.align_words(np.zeros(16000 * 5, dtype=np.float32), asr, fake_emitter(truth, 250))
    assert n == 4
    for k, (w, (_, t)) in enumerate(zip(out, truth)):
        assert w["t1"] > w["t0"]
        if k != 1:
            assert w["t0"] == pytest.approx(t, abs=0.021)
    # the filler: the model never learnt fillers, so its spikes are not its sound; its gap is where it must lie
    assert (out[1]["gap_t0"], out[1]["gap_t1"]) == (out[0]["t1"], out[2]["t0"])
    assert out[0]["t1"] <= out[1]["t0"] < out[1]["t1"] <= out[2]["t0"]  # its own times stay its letters' times
    assert out[2]["asr_t0"] == pytest.approx(2.8 - 0.9)
    assert all(a["t1"] <= b["t0"] for a, b in zip(out, out[1:]))  # no word ends after the next starts


def test_word_without_letters_sits_between_neighbours():
    truth = [("in", 1.0), ("--", 1.5), ("we", 2.0)]
    asr = [{"w": w, "t0": t, "t1": t + 0.2} for w, t in truth]
    out, n = align.align_words(np.zeros(16000 * 3, dtype=np.float32), asr, fake_emitter(truth, 150))
    assert n == 2
    assert out[0]["t1"] <= out[1]["t0"] <= out[1]["t1"] <= out[2]["t0"]


def test_a_number_is_aligned_by_its_spelling():
    """PACE #53: "2023" has no letters, so it was never aligned and its late recogniser time stood (the take began
    inside the word). Spelled "twenty twenty three" it is aligned like any word."""
    truth = [("2023", 1.0), ("was", 2.0), ("the", 2.4)]
    asr = [{"w": w, "t0": t + 0.6, "t1": t + 0.8} for w, t in truth]  # the recogniser runs 0.6 s late
    out, n = align.align_words(np.zeros(16000 * 4, dtype=np.float32), asr, fake_emitter(truth, 200))
    assert n == 3 and out[0]["aligned"]
    assert out[0]["t0"] == pytest.approx(1.0, abs=0.021)


def test_long_takes_align_in_chunks():
    truth = [(w, 1.0 + 1.5 * k) for k, w in enumerate(["one", "two", "three", "four"] * 10)]  # 60 s
    asr = [{"w": w, "t0": t + 0.5, "t1": t + 0.8} for w, t in truth]
    out, n = align.align_words(np.zeros(16000 * 62, dtype=np.float32), asr, fake_emitter(truth, 3100))
    assert n == len(truth)
    assert max(abs(w["t0"] - t) for w, (_, t) in zip(out, truth)) <= 0.021
    assert len(align._chunks(asr)) >= 3


def test_wrong_rate_refused():
    with pytest.raises(ValueError):
        align.align_words(np.zeros(100), [{"w": "a", "t0": 0, "t1": 0.1}], lambda x: np.zeros((1, 32)), rate=44100)


def test_verbatim_prompt_follows_cut_keys(ctx_factory):
    from rushes.stages.transcribe import VERBATIM_PROMPTS, verbatim_prompt

    assert verbatim_prompt(ctx_factory(**{"transcribe.verbatim": "auto", "transcribe.language": "en"})) is None
    on = ctx_factory(**{"transcribe.verbatim": "auto", "transcribe.language": "en", "cut.fillers": "remove"})
    assert verbatim_prompt(on, "ctc") == VERBATIM_PROMPTS["en"] and "uh" in VERBATIM_PROMPTS["en"]
    assert verbatim_prompt(ctx_factory(**{"transcribe.verbatim": "on", "transcribe.language": "de"})) == VERBATIM_PROMPTS["de"]
    off = ctx_factory(**{"transcribe.verbatim": "off", "transcribe.language": "en", "cut.fillers": "remove"})
    assert verbatim_prompt(off) is None


def test_whisper_cpp_gets_the_prompt(ctx_factory, monkeypatch, tmp_path):
    import json

    from rushes.stages import transcribe as tr

    model = tmp_path / "m.bin"
    model.write_bytes(b"x")
    monkeypatch.setenv("RUSHES_WHISPER_BIN", "whisper-cli")
    monkeypatch.setenv("RUSHES_WHISPER_MODEL", str(model))
    ctx = ctx_factory(**{"transcribe.language": "en"})
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = [str(c) for c in cmd]
        ctx.w("whisper.json").write_text(json.dumps({"result": {"language": "en"}, "transcription": []}))

    monkeypatch.setattr(tr, "run", fake_run)
    language = {}
    tr.whisper_cpp(ctx, tmp_path / "v.wav", "So, uh, we", language_out=language)
    assert seen["cmd"][-2:] == ["--prompt", "So, uh, we"]
    assert language == {"language": "en"}
    tr.whisper_cpp(ctx, tmp_path / "v.wav", None)
    assert "--prompt" not in seen["cmd"]


def test_align_mode(ctx_factory, monkeypatch):
    from rushes.pipeline import StageFailed
    from rushes.stages.transcribe import align_mode

    base = {"transcribe.language": "en"}
    assert align_mode(ctx_factory(**base, **{"transcribe.align": "auto"}), "whisper.cpp")[0] == "none"  # no trims wanted
    want = {**base, "transcribe.align": "auto", "cut.fillers": "remove"}
    assert align_mode(ctx_factory(**want), "sidecar")[0] == "none"
    mode, why = align_mode(ctx_factory(**want), "whisper.cpp")  # the test model store is empty
    assert mode == "none" and ("not fetched" in why or "onnxruntime" in why)
    with pytest.raises(StageFailed):
        align_mode(ctx_factory(**{**base, "transcribe.align": "ctc"}), "whisper.cpp")
    assert align_mode(ctx_factory(**{**want, "transcribe.language": "fi"}), "whisper.cpp")[1].startswith("no word aligner")


@pytest.mark.slow
def test_real_model_aligns_a_synthetic_tone_take():
    """The fetched model runs and returns monotonic word times (skips without the model or onnxruntime)."""
    pytest.importorskip("onnxruntime")
    from rushes.contract import RushesError
    from rushes.models import model_path

    try:
        path = model_path(align.MODEL_ID)
    except RushesError:
        pytest.skip("model not fetched")
    x = (0.1 * np.sin(2 * np.pi * 220 * np.arange(16000 * 3) / 16000)).astype(np.float32)
    words = [{"w": "hello", "t0": 0.2, "t1": 0.6}, {"w": "there", "t0": 1.0, "t1": 1.5}]
    out, _n = align.align_words(x, words, align.onnx_emitter(path))
    assert all(a["t1"] <= b["t0"] for a, b in zip(out, out[1:]))


# --- fix round 1: alignment quality, sidecar timing, prompts and hints ----------------------------------------------


def test_misaligned_chunk_keeps_asr_times_and_is_marked():
    """A chunk whose audio does not hold its words (the Viterbi still forces them somewhere) scores low: its words keep
    the recogniser's times and carry ``aligned: false``; the good chunks are aligned and say so."""
    truth = [(w, 1.0 + 1.5 * k) for k, w in enumerate(["one", "two", "three", "four"] * 10)]  # 60 s, 3+ chunks
    asr = [{"w": w, "t0": t + 0.3, "t1": t + 0.6} for w, t in truth]
    # the audio of the last 20 s says something else entirely
    planted_words = [(w if t < 40 else "zebra", t) for w, t in truth]
    out, n = align.align_words(np.zeros(16000 * 62, dtype=np.float32), asr, fake_emitter(planted_words, 3100))
    bad = [w for w in out if w["asr_t0"] >= 40.3]
    good = [w for w in out if w["asr_t0"] < 24]  # the first chunk (1.3-23.8 s); the second mixes both
    assert bad and all(w["aligned"] is False and w["t0"] == w["asr_t0"] for w in bad)
    assert good and all(w["aligned"] is True and abs(w["t0"] - (w["asr_t0"] - 0.3)) <= 0.021 for w in good)
    assert n == sum(w["aligned"] for w in out) < len(out)


def test_chunk_score_separates_right_and_wrong_words():
    toks = align.tokens_of("one")
    good = fake_emitter([("one", 0.4)], 60)(None)
    wrong = fake_emitter([("zebra", 0.4)], 60)(None)
    fr = align.ctc_align(good, toks)
    assert align.chunk_ok(good, fr, toks)
    assert not align.chunk_ok(wrong, align.ctc_align(wrong, toks), toks)


def test_srt_and_vtt_sidecars_are_not_exact_times(ctx_factory, tmp_path):
    from rushes.stages.transcribe import align_mode, sidecar_timing

    assert sidecar_timing(tmp_path / "transcript.json") == "sidecar"
    assert sidecar_timing(tmp_path / "words.json") == "sidecar"
    assert sidecar_timing(tmp_path / "transcript.srt") == "asr"
    assert sidecar_timing(tmp_path / "transcript.vtt") == "asr"
    want = {"transcribe.language": "en", "transcribe.align": "auto", "cut.fillers": "remove"}
    # an exact sidecar needs no alignment; cue-spread .srt/.vtt words do (here the model store is empty)
    assert align_mode(ctx_factory(**want), "sidecar", exact=True) == ("none", "not needed")
    mode, why = align_mode(ctx_factory(**want), "sidecar", exact=False)
    assert mode == "none" and why != "not needed"


def test_transcribe_marks_srt_sidecar_timing_asr(ctx_factory, monkeypatch):
    from rushes.artifacts import read_artifact
    from rushes.stages import transcribe as tr

    ctx = ctx_factory(**{"transcribe.engine": "auto", "transcribe.language": "en"})
    (ctx.take / "transcript.srt").write_text("1\n00:00:00,500 --> 00:00:02,000\nSo uh we go.\n")
    ctx.w("voice.wav").write_bytes(b"")
    tr.transcribe(ctx)
    assert read_artifact(ctx.w("transcribe.json"), "transcribe")["timing"] == "asr"


def test_verbatim_prompt_none_for_auto_language(ctx_factory):
    from rushes.stages.transcribe import verbatim_prompt

    on = {"transcribe.verbatim": "on", "cut.fillers": "remove"}
    assert verbatim_prompt(ctx_factory(**on, **{"transcribe.language": "auto"})) is None
    assert verbatim_prompt(ctx_factory(**on, **{"transcribe.language": "en-US"})) is not None


def test_align_ctc_non_english_fix_names_the_language(ctx_factory):
    from rushes.pipeline import StageFailed
    from rushes.stages.transcribe import align_mode

    with pytest.raises(StageFailed) as e:
        align_mode(ctx_factory(**{"transcribe.language": "de", "transcribe.align": "ctc"}), "whisper.cpp")
    assert "'de'" in str(e.value) and "models fetch" not in (e.value.fix or "") and "de" in e.value.fix


# --- fix round 2: local word scores, word order, the prompt only when alignment runs --------------------------------


def test_swapped_words_in_a_passing_chunk_are_not_aligned():
    """A 25 s chunk with 20 % of its words wrong still passes the chunk score; each wrong word's local window
    (+-2 non-filler words) does not, so it keeps the recogniser's times and says aligned: false."""
    vocab = ["alpha", "bravo", "charlie", "delta", "echo"]
    truth = [(vocab[k % 5], 0.5 + 1.0 * k) for k in range(24)]  # 24 words, 24 s: one chunk
    asr = [{"w": w, "t0": t + 0.2, "t1": t + 0.5} for w, t in truth]
    swapped = {2, 3, 11, 12, 20}  # 5 of 24 (~20 %), in pairs so that some words have clean windows
    for k in swapped:
        asr[k]["w"] = "jumbo"  # letters the audio does not hold there
    assert len(align._chunks(asr)) == 1
    out, n = align.align_words(np.zeros(16000 * 26, dtype=np.float32), asr, fake_emitter(truth, 1300))
    assert n > 0  # the chunk as a whole passed
    for k in swapped:
        assert out[k]["aligned"] is False
        assert out[k]["t0"] >= out[k - 1]["t1"] - 1e-9 and out[k]["t1"] <= out[k + 1]["t0"] + 1e-9
    clean = [k for k in range(24) if all(abs(k - j) > 2 for j in swapped)]
    assert all(out[k]["aligned"] for k in clean)


def test_fillers_do_not_fail_a_chunk_or_a_window():
    """Fillers are left out of the chunk score and of every window: a correct but very disfluent chunk passes."""
    truth = []
    for k in range(12):
        truth += [("we", 0.5 + 2.0 * k), ("uh", 1.1 + 2.0 * k)]
    asr = [{"w": w, "t0": t, "t1": t + 0.3} for w, t in truth]
    # the audio holds the words but no filler letters at all (the model never learnt fillers)
    out, n = align.align_words(
        np.zeros(16000 * 26, dtype=np.float32), asr, fake_emitter([x for x in truth if x[0] == "we"], 1300)
    )
    assert all(w["aligned"] for w in out if w["w"] == "we")


def test_failed_middle_chunk_keeps_word_order(monkeypatch):
    """Chunk 2 of 3 fails; its recogniser times drifted past the start of chunk 3's audio. Words stay in recogniser
    order, every failed word is clamped between the aligned words around it, and chunk 3 still aligns."""
    vocab = ["one", "two", "three", "four"]
    truth = [(vocab[k % 4], 1.0 + 1.5 * k) for k in range(40)]  # 60 s, 3 chunks
    asr = [{"w": w, "t0": t + 0.3, "t1": t + 0.6} for w, t in truth]
    a, b = align._chunks(asr)[1]
    for k in range(a, b):  # drift chunk 2 forward by 1.4 s: its last word ends after chunk 3's first word starts
        asr[k]["t0"] += 1.4
        asr[k]["t1"] += 1.4
    chunks = [(0, a), (a, b), (b, 40)]
    monkeypatch.setattr(align, "_chunks", lambda words: chunks)  # the drift would move the split points
    planted = [(w if not (a <= k < b) else "zebra", t) for k, (w, t) in enumerate(truth)]
    out, _n = align.align_words(np.zeros(16000 * 64, dtype=np.float32), asr, fake_emitter(planted, 3200))
    assert asr[b - 1]["t1"] > truth[b][1]  # unclamped, the last failed word would overlap the next aligned one
    assert [w["w"] for w in out] == [w["w"] for w in asr]  # recogniser order
    assert all(x["t0"] <= y["t0"] + 1e-9 and x["t1"] <= y["t0"] + 1e-9 for x, y in zip(out, out[1:]))
    assert not any(out[k]["aligned"] for k in range(a, b))
    c, d = chunks[2]
    assert all(out[k]["aligned"] for k in range(c, d))


def noisy_emitter(words_at, T, rng, noise, steps):
    """Like fake_emitter, with uneven letter spacing (1-3 frames, per word) and Gaussian noise on the log-probs."""
    spikes = {}
    for (w, t), step in zip(words_at, steps):
        f = round(t / 0.02)
        for k, tok in enumerate(align.tokens_of(w)):
            spikes[f + step * k] = tok
    lp = planted(T, spikes)
    if noise:
        lp = align.log_softmax(lp + rng.normal(0, noise, lp.shape))
    return lambda x: lp


TAKE_VOCAB = ["one", "two", "three", "four", "uh", "the", "a", "um", "seven", "2023"]


@st.composite
def drifted_takes(draw):
    n = draw(st.integers(20, 50))
    t, truth = 1.0, []
    for _ in range(n):
        truth.append((draw(st.sampled_from(TAKE_VOCAB)), round(t, 2)))
        t += draw(st.sampled_from([0.3, 0.5, 0.8, 1.2, 2.0]))
    asr = []
    for w, tt in truth:
        d = draw(st.floats(-1.5, 1.5)) if draw(st.booleans()) else draw(st.floats(-0.2, 0.2))
        a0 = max(0.0, tt + d)
        asr.append({"w": w, "t0": round(a0, 3), "t1": round(a0 + draw(st.floats(0.1, 0.5)), 3)})
    asr.sort(key=lambda w: w["t0"])  # the recogniser's own order is by time
    rate = draw(st.sampled_from([0.0, 0.1, 0.3]))
    wrong = {k for k in range(n) if draw(st.floats(0, 1)) < rate}
    planted_words = [("zebra" if k in wrong else w, tt) for k, (w, tt) in enumerate(truth)]
    steps = [draw(st.sampled_from([1, 2, 3])) for _ in range(n)]
    noise = draw(st.sampled_from([0.0, 0.5, 1.5]))
    seed = draw(st.integers(0, 2**16))
    return asr, planted_words, steps, noise, seed, t + 3


@settings(max_examples=150, deadline=None)
@given(drifted_takes())
def test_property_alignment_keeps_order(take):
    """Recogniser drift up to 1.5 s, wrong words, noise and uneven letter spacing: the words keep the recogniser's
    order; aligned words never overlap one another (unaligned words between them skipped) nor any unaligned word;
    every word with letters ends after it starts."""
    asr, planted_words, steps, noise, seed, dur = take
    rng = np.random.default_rng(seed)
    T = int(dur / 0.02)
    out, _n = align.align_words(
        np.zeros(int(16000 * dur), dtype=np.float32), asr, noisy_emitter(planted_words, T, rng, noise, steps)
    )
    assert [w["w"] for w in out] == [w["w"] for w in asr]
    # an unheard candidate keeps the recogniser's own interval (it protects the cut), so it may overlap its neighbours
    heard = [w for w in out if not w.get("unheard")]
    assert all(x["t0"] <= y["t0"] + 1e-9 and x["t1"] <= y["t0"] + 1e-9 for x, y in zip(heard, heard[1:]))
    placed = [w for w in out if w["aligned"]]
    assert all(x["t1"] <= y["t0"] + 1e-9 for x, y in zip(placed, placed[1:]))
    assert all(w["t1"] > w["t0"] for w in out if align.tokens_of(w["w"]))
    for w in out:
        if "gap_t0" in w:
            assert w["gap_t0"] <= w["t0"] + 1e-9 and w["t1"] <= w["gap_t1"] + 1e-9


def test_unheard_interval_does_not_reorder_aligned_words():
    """Minimal stored Hypothesis example: restoring an unheard word after placement put it before the preceding
    aligned word. Its recogniser interval stays fixed, while the conflicting word gives up its alignment."""
    truth = [("one", 5.8), ("one", 6.1), ("three", 7.3), ("one", 7.6)]
    asr = [
        {"w": "one", "t0": 6.1, "t1": 6.6},
        {"w": "three", "t0": 6.3, "t1": 6.8},
        {"w": "one", "t0": 6.5, "t1": 7.0},
        {"w": "one", "t0": 7.6, "t1": 8.1},
    ]
    out, _n = align.align_words(np.zeros(16000 * 11, dtype=np.float32), asr, fake_emitter(truth, 550))

    assert out[2].get("unheard") and (out[2]["t0"], out[2]["t1"]) == (6.5, 7.0)
    assert out[1]["aligned"] is False
    assert all(x["t1"] <= y["t0"] for x, y in zip(out, out[1:]))


def test_overlap_word_that_fails_again_is_placed_not_kept():
    """Fuzz trial 98 of the round-2 review: the previous chunk's last word kept its old placement after failing its
    re-alignment, while the new chunk's first word was placed inside it; the words between collapsed to zero."""
    import random

    r = random.Random(98)
    rng = np.random.default_rng(98)
    vocab = ["one", "two", "three", "four", "uh", "the", "a", "um", "seven"]
    n, t, truth = r.randint(20, 60), 1.0, []
    for _ in range(n):
        truth.append((r.choice(vocab), round(t, 2)))
        t += r.choice([0.3, 0.5, 0.8, 1.2, 2.0])
    T = int((t + 3) / 0.02)
    asr = []
    for w, tt in truth:
        d = r.uniform(-1.5, 1.5) if r.random() < 0.5 else r.uniform(-0.2, 0.2)
        asr.append({"w": w, "t0": max(0.0, tt + d), "t1": max(0.0, tt + d) + r.uniform(0.1, 0.5)})
    asr.sort(key=lambda w: w["t0"])
    wrong = {k for k in range(n) if r.random() < r.choice([0, 0.1, 0.3])}
    plant = [("zebra" if k in wrong else w, tt) for k, (w, tt) in enumerate(truth)]
    spikes = {}
    for w, tt in plant:
        f, step = round(tt / 0.02), rng.choice([1, 2, 3])
        for k, tok in enumerate(align.tokens_of(w)):
            spikes[f + step * k] = tok
    lp = planted(T, spikes)
    noise = r.choice([0, 0.5, 1.5])
    if noise:
        lp = align.log_softmax(lp + rng.normal(0, noise, lp.shape))
    out, _n = align.align_words(np.zeros(int(16000 * (t + 3)), dtype=np.float32), asr, lambda x: lp)
    assert all(x["t1"] <= y["t0"] + 1e-9 for x, y in zip(out, out[1:]))
    assert all(w["t1"] > w["t0"] for w in out if align.tokens_of(w["w"]))


def test_a_kept_filler_does_not_cover_the_pause():
    """An aligned filler keeps its letters' times in t0/t1 (the gap only in gap_t0/gap_t1): the cut still tightens
    the long pause next to a filler it keeps, as it would with no filler there."""
    from rushes.stages.cut import build_pieces

    truth = [("we", 0.5), ("uh", 1.0), ("go", 3.6), ("now", 4.0)]
    asr = [{"w": w, "t0": t, "t1": t + 0.2} for w, t in truth]
    out, _n = align.align_words(np.zeros(16000 * 5, dtype=np.float32), asr, fake_emitter(truth, 250))
    for i, w in enumerate(out):
        w["i"] = i
    assert out[1]["gap_t1"] == out[2]["t0"] and out[1]["t1"] < 1.5
    sents = [{"id": 0, "t0": out[0]["t0"], "t1": out[-1]["t1"], "w0": 0, "w1": 3, "text": "we uh go now"}]
    E = {"max_pause": 0.75, "pre_roll": 0.25, "post_roll": 0.32, "min_piece": 0.6}
    pieces = build_pieces(out, {0}, sents, E)
    assert len(pieces) == 2  # the 2 s pause after the kept "uh" is tightened
    assert pieces[0]["src1"] < out[2]["t0"] - 1.0


def test_no_verbatim_prompt_unless_alignment_will_run(ctx_factory):
    """PF5 turns the keys on by default: in auto the disfluent prompt is used only when the words will be aligned
    (else uh/um would land in the captions with nothing able to cut them)."""
    from rushes.stages.transcribe import VERBATIM_PROMPTS, asr_plan

    want = {"transcribe.language": "en", "transcribe.verbatim": "auto", "transcribe.align": "auto", "cut.fillers": "remove"}
    amode, prompt = asr_plan(ctx_factory(**want), "whisper.cpp")  # the test model store is empty
    assert amode == "none" and prompt is None
    amode, prompt = asr_plan(ctx_factory(**{**want, "transcribe.language": "de"}), "whisper.cpp")
    assert amode == "none" and prompt is None
    # explicit on: the user asked for it
    assert asr_plan(ctx_factory(**{**want, "transcribe.verbatim": "on"}), "whisper.cpp")[1] == VERBATIM_PROMPTS["en"]


def test_verbatim_prompt_in_auto_follows_the_align_mode(ctx_factory):
    from rushes.stages.transcribe import VERBATIM_PROMPTS, verbatim_prompt

    on = ctx_factory(**{"transcribe.verbatim": "auto", "transcribe.language": "en", "cut.fillers": "remove"})
    assert verbatim_prompt(on, "ctc") == VERBATIM_PROMPTS["en"]
    assert verbatim_prompt(on, "none") is None


def test_each_filler_of_a_run_gets_the_whole_gap():
    truth = [("so", 0.4), ("uh", 1.0), ("um", 1.4), ("we", 2.4)]
    asr = [{"w": w, "t0": t, "t1": t + 0.2} for w, t in truth]
    out, _n = align.align_words(np.zeros(16000 * 4, dtype=np.float32), asr, fake_emitter(truth, 200))
    lo, hi = out[0]["t1"], out[3]["t0"]
    assert (out[1]["gap_t0"], out[1]["gap_t1"]) == (out[2]["gap_t0"], out[2]["gap_t1"]) == (lo, hi)


# --- #46: words the recogniser added that the audio does not hold ----------------------------------------------------


def _phantom_take(extra: list[str], at: int):
    """24 words, one a second; ``extra`` words inserted (recogniser only) after word ``at``, squeezed into its gap."""
    vocab = ["we", "use", "temperature", "anomalies", "and", "it", "turns", "out", "that", "if", "you", "look"]
    truth = [(vocab[k % len(vocab)], 0.5 + 1.0 * k) for k in range(24)]
    asr = [{"w": w, "t0": t, "t1": t + 0.4} for w, t in truth]
    base = truth[at][1] + 0.45
    ins = [{"w": w, "t0": round(base + 0.1 * j, 3), "t1": round(base + 0.1 * j + 0.08, 3)} for j, w in enumerate(extra)]
    return truth, asr[: at + 1] + ins + asr[at + 1 :]


def test_inserted_words_the_audio_does_not_hold_are_marked_unheard():
    """The NASA take, 1:45: the recogniser wrote "and it But it turns out" where the speaker said "and it turns out".
    The audio holds no letters for "But it": dropping them aligns every word around them, and nothing in the audio is
    left unexplained where they were, so they are marked ``unheard`` (transcribe leaves them out of words.json)."""
    truth, asr = _phantom_take(["But", "it"], 5)
    out, _n = align.align_words(np.zeros(16000 * 26, dtype=np.float32), asr, fake_emitter(truth, 1300))
    assert [w["w"] for w in out] == [w["w"] for w in asr]  # the order and the list stay; the flag says it
    unheard = [w["w"] for w in out if w.get("unheard")]
    assert unheard == ["But", "it"]
    assert all(w["aligned"] for w in out if not w.get("unheard"))


def test_overlapping_unheard_intervals_are_clipped_without_shrinking_their_union():
    truth, asr = _phantom_take(["But", "it"], 5)
    asr[6]["t0"], asr[6]["t1"] = 5.9, 6.2
    asr[7]["t0"], asr[7]["t1"] = 6.0, 6.3

    out, _n = align.align_words(np.zeros(16000 * 26, dtype=np.float32), asr, fake_emitter(truth, 1300))

    assert [w["w"] for w in out] == [w["w"] for w in asr]
    assert all(out[k].get("unheard") for k in (6, 7))
    assert [(out[k]["t0"], out[k]["t1"]) for k in (6, 7)] == [(5.9, 6.2), (6.2, 6.3)]
    assert all(x["t1"] <= y["t0"] for x, y in zip(out, out[1:]))


def _span_union(spans):
    merged = []
    for t0, t1 in sorted(spans):
        if merged and t0 <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], t1))
        else:
            merged.append((t0, t1))
    return sum(t1 - t0 for t0, t1 in merged)


def test_overlapping_unheard_anchors_leave_room_for_an_intervening_word():
    """Review example: fixed [1, 2], an ordinary word, fixed [1.8, 2.1] must never place as [2, 1.8]."""
    intervals = [(1.0, 2.0), (1.4, 1.6), (1.8, 2.1)]
    out = [
        {
            "i": k,
            "w": word,
            "t0": t0,
            "t1": t1,
            "asr_t0": t0,
            "asr_t1": t1,
            "aligned": False,
            **({"unheard": True} if k != 1 else {}),
        }
        for k, (word, (t0, t1)) in enumerate(zip(("first", "middle", "last"), intervals))
    ]

    align._place_unaligned(out, [False] * len(out))

    assert [w["i"] for w in out] == [0, 1, 2]
    assert all(a["t1"] <= b["t0"] for a, b in zip(out, out[1:]))
    assert all(w["t1"] > w["t0"] for w in out)
    assert (out[2]["t0"], out[2]["t1"]) == pytest.approx((2.02, 2.12))
    assert _span_union((out[k]["t0"], out[k]["t1"]) for k in (0, 2)) >= _span_union(intervals[k] for k in (0, 2))


@settings(max_examples=500, deadline=None)
@given(
    st.lists(
        st.tuples(
            st.floats(0.0, 10.0, allow_nan=False, allow_infinity=False),
            st.floats(0.001, 3.0, allow_nan=False, allow_infinity=False),
            st.booleans(),
        ),
        min_size=1,
        max_size=20,
    )
)
def test_property_unheard_anchor_normalization_keeps_every_word(spec):
    """Arbitrary ordered words may have out-of-order, overlapping or contained recogniser intervals and random
    unheard flags; normalization and placement preserve their order, positive durations and protected union."""
    out = []
    original_unheard = []
    for k, (t0, duration, unheard) in enumerate(spec):
        t1 = t0 + duration
        word = {
            "i": k,
            "w": "word",
            "t0": t0,
            "t1": t1,
            "asr_t0": t0,
            "asr_t1": t1,
            "aligned": False,
        }
        if unheard:
            word["unheard"] = True
            original_unheard.append((t0, t1))
        out.append(word)

    align._place_unaligned(out, [False] * len(out))

    assert [w["i"] for w in out] == list(range(len(spec)))
    assert all(a["t1"] <= b["t0"] for a, b in zip(out, out[1:]))
    assert all(w["t1"] > w["t0"] for w in out if align.tokens_of(w["w"]))
    placed_unheard = [(w["t0"], w["t1"]) for w in out if w.get("unheard")]
    assert _span_union(placed_unheard) + 1e-9 >= _span_union(original_unheard)


def test_a_misheard_word_is_never_dropped():
    """A substitution (the audio holds a word there, the recogniser wrote another) is not an insertion: dropping it
    would leave speech unexplained, so it stays (aligned: false, the recogniser's times)."""
    truth, asr = _phantom_take([], 5)
    asr[9]["w"] = "jumbo"  # the audio says "turns" there
    out, _n = align.align_words(np.zeros(16000 * 26, dtype=np.float32), asr, fake_emitter(truth, 1300))
    assert not any(w.get("unheard") for w in out)
    assert out[9]["aligned"] is False and out[9]["w"] == "jumbo"


def test_transcribe_keeps_unheard_candidates_in_the_cut_stream(ctx_factory, monkeypatch):
    """An uncertain insertion stays in words.json and sentences so its original interval protects the cut. Captions
    and the packaged description use words_out.json, where the candidate is omitted."""
    from rushes.artifacts import read_artifact
    from rushes.stages import transcribe as tr

    ctx = ctx_factory(**{"transcribe.engine": "faster-whisper", "transcribe.language": "en"})
    ctx.w("voice.wav").write_bytes(b"")
    asr = [("and", 0.2), ("it", 0.4), ("But", 0.6), ("it", 0.7), ("turns", 0.8), ("out.", 1.1)]
    monkeypatch.setattr(tr, "run", lambda *a, **k: None)
    monkeypatch.setattr(tr, "align_mode", lambda *a, **k: ("ctc", "ok"))
    monkeypatch.setattr(tr, "faster_whisper", lambda *a, **k: [{"w": w, "t0": t, "t1": t + 0.1} for w, t in asr])

    def fake_align(_ctx, _wav, words):
        return [
            dict(w, asr_t0=w["t0"], asr_t1=w["t1"], aligned=k not in (2, 3), **({"unheard": True} if k in (2, 3) else {}))
            for k, w in enumerate(words)
        ]

    monkeypatch.setattr(tr, "align_ctc", fake_align)
    tr.transcribe(ctx)
    words = read_artifact(ctx.w("words.json"), "words")
    assert [w["w"] for w in words] == [w for w, _t in asr] and [w["i"] for w in words] == list(range(6))
    assert [v for w in words[2:4] for v in (w["t0"], w["t1"])] == pytest.approx([0.6, 0.7, 0.7, 0.8])
    assert read_artifact(ctx.w("sentences.json"), "sentences")[0]["text"] == "and it But it turns out."
    from rushes.stages.captions import output_words

    shown = output_words(words, [{"src0": 0.0, "src1": 2.0, "out0": 0.0, "out1": 2.0}])
    assert [w[2] for w in shown] == ["And", "it", "turns", "out."]
    rec = read_artifact(ctx.w("transcribe.json"), "transcribe")
    assert [u["w"] for u in rec["unheard"]] == ["But", "it"] and rec["words"] == 6


def test_transcribe_records_detected_language_for_auto(ctx_factory, monkeypatch):
    from rushes.artifacts import read_artifact
    from rushes.stages import transcribe as tr

    ctx = ctx_factory(**{"transcribe.engine": "faster-whisper", "transcribe.language": "auto"})
    ctx.w("voice.wav").write_bytes(b"")
    monkeypatch.setattr(tr, "run", lambda *a, **k: None)
    monkeypatch.setattr(tr, "align_mode", lambda *a, **k: ("none", "off"))

    def fake_asr(*_args, language_out, **_kwargs):
        language_out["language"] = "ja"
        return [{"w": "行く。", "t0": 0.0, "t1": 0.2}]

    monkeypatch.setattr(tr, "faster_whisper", fake_asr)
    tr.transcribe(ctx)

    assert read_artifact(ctx.w("transcribe.json"), "transcribe")["language"] == "ja"


@pytest.mark.parametrize("spoken", ["a", "Riya", "twenty", "R2D2"])
def test_low_snr_words_are_not_marked_unheard_without_positive_silence_evidence(monkeypatch, spoken):
    """Blank may remain CTC's argmax for real low-SNR speech. Sub-argmax letter emissions in the word's own ASR
    interval are independent evidence of speech, including a one-letter word, a name, and number words."""
    phrase = ["we", "heard", spoken, "clearly", "in", "the", "recording", "today"]
    truth = [(w, 0.5 + 0.7 * k) for k, w in enumerate(phrase)]
    asr = [{"w": w, "t0": t, "t1": t + 0.35} for w, t in truth]
    lp = fake_emitter(truth, 350)(np.zeros(1))
    target = 2
    lo = int(asr[target]["t0"] / (align.HOP / align.RATE))
    hi = int(np.ceil(asr[target]["t1"] / (align.HOP / align.RATE)))
    for token in set(align.tokens_of(spoken)):
        lp[lo:hi, token] = lp[lo:hi, align.BLANK] - 0.2  # likely speech, but never the frame argmax
    real = align.word_ok
    monkeypatch.setattr(
        align,
        "word_ok",
        lambda vals, words: {k: v and k != target for k, v in real(vals, words).items()},
    )
    out, _n = align.align_words(np.zeros(16000 * 8, dtype=np.float32), asr, lambda _x: lp)
    assert not out[target].get("unheard"), out[target]


def test_spoken_a_with_blank_logits_is_kept_when_its_interval_has_audio_energy(monkeypatch):
    """The CTC model may emit blank/noise throughout a real low-SNR one-letter word. Its own waveform still rises
    above the take's noise floor, so absence of letter emissions is not positive evidence of an insertion."""
    phrase = ["we", "heard", "a", "quiet", "word", "in", "this", "recording"]
    truth = [(w, 0.5 + 0.7 * k) for k, w in enumerate(phrase)]
    asr = [{"w": w, "t0": t, "t1": t + 0.35} for w, t in truth]
    lp = fake_emitter(truth, 350)(np.zeros(1))
    target = 2
    lo = int(asr[target]["t0"] / (align.HOP / align.RATE))
    hi = int(np.ceil(asr[target]["t1"] / (align.HOP / align.RATE)))
    lp[lo:hi] = planted(hi - lo, {})  # blank wins and there are no letter emissions at all
    samples = np.zeros(16000 * 8, dtype=np.float32)
    samples[lo * align.HOP : hi * align.HOP] = 1e-4  # quiet, but independently above the zero noise floor
    real = align.word_ok
    monkeypatch.setattr(
        align,
        "word_ok",
        lambda vals, words: {k: v and k != target for k, v in real(vals, words).items()},
    )
    out, _n = align.align_words(samples, asr, lambda _x: lp)
    assert not out[target].get("unheard"), out[target]


def test_a_one_letter_word_the_audio_holds_is_never_dropped(monkeypatch):
    """The NASA take, 5:04 ("give us a sense"): "a" failed its local score, and the rest aligned without it, but the
    audio holds its letter where it would be. One letter frame left unexplained is speech, so the word stays."""
    truth = [(w, 0.5 + 0.6 * k) for k, w in enumerate("rings that give us a sense of how warm it was then".split())]
    asr = [{"w": w, "t0": t, "t1": t + 0.3} for w, t in truth]
    real = align.word_ok
    monkeypatch.setattr(
        align, "word_ok", lambda vals, words: {k: v and words[k]["w"] != "a" for k, v in real(vals, words).items()}
    )
    out, _n = align.align_words(np.zeros(16000 * 10, dtype=np.float32), asr, fake_emitter(truth, 500))
    assert not any(w.get("unheard") for w in out)


def test_words_the_audio_holds_are_not_dropped_when_neighbours_could_stretch_over_them(monkeypatch):
    """The NASA take, 5:10 ("the climate was, uh, when those trees grew", verbatim): without "when those" a forced path
    can stretch the filler before them and "trees" after them over their letters, so the frames between the two
    neighbours look empty. Every letter the path leaves unexplained counts, wherever it sits: the words stay."""
    truth = [(w, 0.5 + 0.6 * k) for k, w in enumerate("the climate was a when those trees grew and then".split())]
    asr = [{"w": w if w != "a" else "uh,", "t0": t, "t1": t + 0.3} for w, t in truth]
    real = align.word_ok
    monkeypatch.setattr(
        align,
        "word_ok",
        lambda vals, words: {k: v and words[k]["w"] not in ("when", "those") for k, v in real(vals, words).items()},
    )
    out, _n = align.align_words(np.zeros(16000 * 10, dtype=np.float32), asr, fake_emitter(truth, 500))
    assert not any(w.get("unheard") for w in out)


def _filler_on_speech():
    """The NASA take, 7:44 ("now, uh, we can then"): the chunk's window starts on "we", and a forced path parks the
    filler's letters on its W and E."""
    words = [{"w": w, "t0": 0.0, "t1": 0.1} for w in ("uh,", "we", "can", "then")]
    spikes = {1: "W", 3: "E", 5: "C", 7: "A", 8: "N", 12: "T", 13: "H", 14: "E", 16: "N"}
    lp = planted(24, {f: align.VOCAB.index(c) for f, c in spikes.items()})
    return lp, words, [0, 1, 2, 3], {0: False, 1: False, 2: False, 3: True}


def test_a_fillers_letters_never_explain_speech():
    lp, words, idx, ok = _filler_on_speech()
    assert align._unheard(lp, words, idx, ok) == []


def test_letter_evidence_also_keeps_the_word_without_the_filler_rule(monkeypatch):
    """Even if fillers were counted as speech, independent emissions in "we"'s own interval now veto removal."""
    lp, words, idx, ok = _filler_on_speech()
    monkeypatch.setattr(align, "_is_filler", lambda w: False)
    assert align._unheard(lp, words, idx, ok) == []
