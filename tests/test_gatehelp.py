"""Plain-language gate failures (finding 14): every gate has a cause and a concrete fix, and the audio stage's failure
says what is wrong with the voice and which key to change."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

SRC = Path(__file__).resolve().parents[1] / "src" / "rushes"


def _gate_names_in_source() -> set[str]:
    """Every gate name the code can produce: ``gates["x"]`` subscripts, ``gates[f"x_..."]`` prefixes (as ``x_*``) and
    the keys of flat gate dict literals (``rep["gates"] = {...}``, ``g = {...}``, ``gates = {...}``, ``gates |= {...}``)."""
    names: set[str] = set()
    for f in SRC.rglob("*.py"):
        t = f.read_text()
        names |= set(re.findall(r"gates\[\"(\w+)\"\]", t))
        names |= {p + "_*" for p in re.findall(r"gates\[f\"(\w+?)_\{", t)}
        for block in re.findall(r"(?:rep\[\"gates\"\]|\bgates|\bg) (?:=|\|=) \{([^{}]*)\}", t):
            names |= set(re.findall(r"\"(\w+)\": ", block))
    return names


def _gate_names_from_functions() -> set[str]:
    """The gate functions called on synthetic artifacts: what they return is what qa records."""
    from rushes.audiolab import dynamics_gates
    from rushes.stages.bokeh import bokeh_gates
    from rushes.stages.matte import matte_gates
    from rushes.stages.qa import overlay_gates
    from rushes.stages.skin import skin_gates

    names = set(dynamics_gates({"crest": 12.0}, 0.0))
    names |= set(matte_gates({"pieces": {"0": {"stability": 0.0, "area": 0.5, "refine": True}}}, 0.01, 0.02)[0])
    piece = {"change_mean": 0.0, "texture": 1.0, "shimmer": 0.0, "shimmer_static": 0.0, "outside_changed": 0}
    names |= set(skin_gates({"pieces": {"0": piece}})[0])
    bp = {"halo": 0.0, "halo_source": 0.0, "plate_flicker": 0.0, "source_flicker": 0.0, "subject_changed": 0}
    names |= set(bokeh_gates({"pieces": {"0": {**bp, "halo_p90": 0.0, "halo_p90_source": 0.0}}})[0])
    ov = [{"id": "a", "box": [0.1, 0.1, 0.2, 0.2], "out0": 0.0, "out1": 1.0}]
    names |= set(overlay_gates(ov, [], 1920, 1080, 0.02, [])[0])
    return names


def test_every_gate_has_a_plain_language_entry():
    from rushes.gatehelp import GATE_HELP, lookup

    names = _gate_names_in_source() | _gate_names_from_functions()
    assert {"crest", "harshness", "integrated", "resolution", "overlay_safe", "skin_texture", "platform_*"} <= names
    missing = sorted(n for n in names if lookup(n.removesuffix("*") + "x" if n.endswith("*") else n) is None)
    assert not missing, f"gates without a GATE_HELP entry: {missing}"
    for name, h in GATE_HELP.items():
        assert h.cause and h.fix, name
        assert re.search(r"\b[a-z_]+\.[a-z_]+\b", h.fix), f"{name}: the fix names no profile key"


def test_unknown_gate_still_explains_itself():
    from rushes.gatehelp import explain

    cause, fix = explain("some_future_gate", {})
    assert "some_future_gate" in cause and fix


def test_crest_nan_names_the_raw_track_and_the_deesser():
    from rushes.gatehelp import failure

    msg, fix = failure("audio", ["crest"], {"crest": float("nan"), "track_hint": "ingest.audio_track = 1 ('Mic raw (edit)')"})
    assert msg.startswith("audio: The voice track is clipped or corrupted (crest factor not a number)")
    assert "ingest.audio_track = 1 ('Mic raw (edit)')" in fix and "audio.deesser = false" in fix
    assert "crest" in msg  # the gate names stay in the message, for people who read audio.json


def test_low_crest_is_squashed_not_corrupted():
    from rushes.gatehelp import explain

    cause, fix = explain("crest", {"crest": 6.2, "min_crest": 9.0})
    assert "6.2" in cause and "corrupted" not in cause and "qa.min_crest" in fix


def test_track_hint_suggests_the_best_other_stream():
    from rushes.gatehelp import track_hint

    ing = {
        "audio_track": {
            "index": 0,
            "candidates": [
                {"index": 0, "title": "Mix (polished)", "score": -16},
                {"index": 1, "title": "Mic raw (edit)", "score": 14},
                {"index": 2, "title": "iPad", "score": 0},
            ],
        }
    }
    assert track_hint(ing) == "ingest.audio_track = 1 ('Mic raw (edit)')"
    assert "raw microphone" in track_hint({})
    # never a mix, desktop or game track: with no positive candidate, set it by hand, streams listed
    ing["audio_track"] = {
        "index": 1,
        "candidates": [
            {"index": 0, "title": "Mix (polished)", "score": -16},
            {"index": 1, "title": "Mic raw (edit)", "score": 14},
            {"index": 2, "title": "Desktop", "score": -16},
            {"index": 3, "title": "Game", "score": -16},
        ],
    }
    h = track_hint(ing)
    assert "ingest.audio_track = " not in h and "by hand" in h and "0: Mix (polished)" in h and "3: Game" in h


# ---- the audio stage: a non-finite bus fails early and plainly; a failed gate gives cause + fix ------------------------


def _ctx(ctx_factory, tmp_path, **values):  # noqa: ANN001, ANN202
    from .test_audio_chain import _stage_ctx, speechlike

    x, words = speechlike(6.0, seed=3, room_db=-75.0, level=0.1)
    return _stage_ctx(ctx_factory, x, words, **values)


def test_non_finite_bus_fails_the_stage_early_with_a_clear_message(ctx_factory, tmp_path):
    from rushes.pipeline import StageFailed
    from rushes.stages.audio import check_buses

    ctx = _ctx(ctx_factory, tmp_path)
    for b in ("voice_bus", "fx_bus", "mix"):
        sf.write(ctx.w(f"{b}.wav"), np.zeros(4800, np.float32), 48000, subtype="FLOAT")
    check_buses(ctx)  # all finite: passes
    y = np.zeros(4800, np.float32)
    y[10] = np.nan
    sf.write(ctx.w("voice_bus.wav"), y, 48000, subtype="FLOAT")
    with pytest.raises(StageFailed, match="voice_bus") as e:
        check_buses(ctx)
    assert e.value.envelope_kind == "gate_failed" and "not a number" in str(e.value) and e.value.fix


def test_chain_nonfinite_becomes_a_plain_stage_failure(ctx_factory, tmp_path, monkeypatch):
    import rushes.audio.chain as chain
    from rushes.pipeline import load_stages, load_state, run_stage

    ctx = _ctx(ctx_factory, tmp_path, **{"audio.chain": "voice"})

    def broken(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise chain.NonFiniteAudio("de-esser", 48000, 288000)

    monkeypatch.setattr(chain, "finish", broken)
    assert not run_stage(ctx, load_stages()["audio"])
    st = load_state(ctx)["stages"]["audio"]
    assert "de-esser" in st["error"] and "audio.deesser = false" in st["fix"]
