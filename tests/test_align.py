"""CTC forced alignment (rushes.align) on synthetic log-probabilities: no model needed."""

from __future__ import annotations

import numpy as np
import pytest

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
    assert align.tokens_of("2023") == []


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
    for w, (_, t) in zip(out, truth):
        assert w["t0"] == pytest.approx(t, abs=0.021)
        assert w["t1"] > w["t0"]
    assert out[2]["asr_t0"] == pytest.approx(2.8 - 0.9)
    assert all(a["t1"] <= b["t0"] for a, b in zip(out, out[1:]))  # no word ends after the next starts


def test_word_without_letters_sits_between_neighbours():
    truth = [("in", 1.0), ("2023", 1.5), ("we", 2.0)]
    asr = [{"w": w, "t0": t, "t1": t + 0.2} for w, t in truth]
    out, n = align.align_words(np.zeros(16000 * 3, dtype=np.float32), asr, fake_emitter(truth, 150))
    assert n == 2
    assert out[0]["t1"] <= out[1]["t0"] <= out[1]["t1"] <= out[2]["t0"]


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
    assert verbatim_prompt(on) == VERBATIM_PROMPTS["en"] and "uh" in VERBATIM_PROMPTS["en"]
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
        ctx.w("whisper.json").write_text(json.dumps({"transcription": []}))

    monkeypatch.setattr(tr, "run", fake_run)
    tr.whisper_cpp(ctx, tmp_path / "v.wav", "So, uh, we")
    assert seen["cmd"][-2:] == ["--prompt", "So, uh, we"]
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
    assert align_mode(ctx_factory(**{**want, "transcribe.language": "fi"}), "whisper.cpp")[1].startswith("no alignment model")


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
