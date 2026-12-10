"""The soundscape in the audio, sfx, render and qa stages (SC1-SC5): beds in the mix, decisions, events, SFX pass,
licence gate, review pack, swaps."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
import soundfile as sf

from rushes.artifacts import read_artifact, write_artifact
from rushes.audio import soundscape as ss
from rushes.audiolab import measure
from rushes.events import Events, validate
from rushes.pipeline import load_stages, run_stage
from rushes.profiles import load

from .conftest import has_ffmpeg
from .test_audio_chain import speechlike

pytestmark = pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
SR = 48000
OFF = {"sound.music": "none", "sound.ambience": "none", "sound.sfx": "off"}


def _values(**over):
    v = dict(load("talking-head").values)
    v = {k: x for k, x in v.items() if k.split(".")[0] in ("audio", "sound", "qa", "cut", "plugins", "render")}
    v["audio.target_lufs"] = -14.0
    v["qa.max_true_peak"] = -1.0
    v["qa.min_crest"] = 6.0  # the synthetic voice is denser than speech
    return v | over


def _ctx(ctx_factory, x, words, runtime_chapters=(), **over):
    ctx = ctx_factory(**_values(**over))
    ctx.work.mkdir(parents=True, exist_ok=True)
    sf.write(ctx.w("voice.wav"), x, SR, subtype="FLOAT")
    dur = round(len(x) / SR, 4)
    pieces = [{"rush": "main", "src0": 0.0, "src1": dur, "out0": 0.0, "out1": dur, "f0": 0, "f1": round(dur * 30), "sids": [0]}]
    edl = {"engine": "words", "fps": 30.0, "out_fps": 30.0, "source": "take.mp4", "pieces": pieces, "runtime": dur}
    edl |= {"source_duration": dur, "cut_sentences": [], "kept_sentences": [0], "chapters": [], "reject": [], "warnings": []}
    write_artifact(ctx.w("edl.json"), "edl", edl)
    write_artifact(ctx.w("words.json"), "words", [{"w": f"w{i}", "t0": a, "t1": b} for i, (a, b) in enumerate(words)])
    return ctx


def _events(ctx, stage):
    buf = io.StringIO()
    ctx.events = Events(sinks=[buf], throttle_s=0.0, work_file=False)
    ctx.events.start_run(ctx.outdir, [stage], take=str(ctx.take), profile="t")
    return buf


def _lines(buf):
    out = [json.loads(x) for x in buf.getvalue().splitlines() if x.strip()]
    for e in out:
        validate(e)
    return out


@pytest.fixture(scope="module")
def take():
    return speechlike(20.0, seed=4, room_db=-62.0)


def test_sound_off_is_bit_identical_to_no_soundscape(ctx_factory, take, tmp_path):
    x, words = take
    a = _ctx(ctx_factory, x, words, **OFF)
    assert run_stage(a, load_stages()["audio"])
    ref = sf.read(str(a.w("mix.wav")), dtype="float32")[0]  # the samples (the WAV PEAK chunk carries a time stamp)
    b = ctx_factory(**{k: v for k, v in _values().items() if not k.startswith("sound.")})
    b.work.mkdir(parents=True, exist_ok=True)
    for f in ("voice.wav", "edl.json", "words.json"):
        (b.work / f).write_bytes(a.w(f).read_bytes())
    assert run_stage(b, load_stages()["audio"])
    assert np.array_equal(sf.read(str(b.w("mix.wav")), dtype="float32")[0], ref)


def test_beds_in_the_mix_with_decisions_and_events(ctx_factory, take):
    x, words = take
    ctx = _ctx(ctx_factory, x, words)  # talking-head: music auto, ambience auto
    buf = _events(ctx, "audio")
    ctx.events.stage_start("audio")
    load_stages()["audio"].fn(ctx)
    rep = read_artifact(ctx.w("audio.json"), "audio")
    assert rep["pass"], rep["gates"]
    snd = rep["sound"]
    kinds = {d["kind"]: d for d in snd["decisions"]}
    assert kinds["music"]["id"].startswith("music:") and kinds["music"]["chosen"] == "calm-pad"
    assert kinds["ambience"]["id"].startswith("ambience:") and kinds["ambience"]["chosen"] in ("roomtone", "pack")
    assert all(a["licensed"] for a in snd["assets"]) and {a["id"] for a in snd["assets"]} >= {"calm-pad"}
    assert abs(rep["out"]["I"] + 14.0) <= 0.5 and rep["out"]["TP"] <= -1.0
    assert rep["voice_floor_in_master"] < rep["out"]["floor_pause"]  # the gate looked at the voice, not the beds
    amb = snd["levels"]["ambience"]["measured_db"]
    assert -50.0 <= amb <= -45.0
    ev = _lines(buf)
    types = [e["type"] for e in ev]
    assert types.count("considering") >= 2 and types.count("decided") >= 2
    dec = [e for e in ev if e["type"] == "decided"]
    assert {e["decision_id"].split(":")[0] for e in dec} == {"music", "ambience"}
    # the mix never drops under the ambience (fades at the very ends aside)
    y, _ = sf.read(str(ctx.w("mix.wav")), dtype="float32", always_2d=True)
    w = round(0.4 * SR)
    lv = [ss.rms_db(y[i : i + w]) for i in range(SR, len(y) - w - SR, w // 2)]
    assert min(lv) >= amb - 3.0


def test_explicit_unlicensed_track_is_used_and_recorded_unlicensed(ctx_factory, take, tmp_path):
    x, words = take
    lib = tmp_path / "lib"
    lib.mkdir()
    sf.write(str(lib / "mine.wav"), np.random.default_rng(1).standard_normal((SR * 4, 2)).astype(np.float32) * 0.05, SR)
    ctx = _ctx(ctx_factory, x, words, **{"sound.library": str(lib), "sound.music": "mine", "sound.ambience": "none"})
    assert run_stage(ctx, load_stages()["audio"])
    snd = read_artifact(ctx.w("audio.json"), "audio")["sound"]
    mine = [a for a in snd["assets"] if a["id"] == "mine"]
    assert mine and not mine[0]["licensed"] and mine[0]["problem"] == "no licence file"


def test_music_swap_reruns_audio_only_among_the_early_stages(ctx_factory, take):
    """A swap (``sound.music``) changes the audio stage's key and nothing the picture stages read."""
    from rushes.pipeline import cache_key

    x, words = take
    a = _ctx(ctx_factory, x, words)
    b = _ctx(ctx_factory, x, words, **{"sound.music": "warm-keys"})
    st = load_stages()
    assert cache_key(a, st["audio"]) != cache_key(b, st["audio"])
    for name, s in st.items():
        if name in ("audio", "sfx"):
            continue
        assert a.profile.subset(s.reads) == b.profile.subset(s.reads), name


def test_measured_master_voice_to_music_while_speaking(ctx_factory, take):
    x, words = take
    ctx = _ctx(ctx_factory, x, words, **{"sound.ambience": "none"})
    assert run_stage(ctx, load_stages()["audio"])
    m = measure(ctx.w("mix.wav"), words)
    assert m["I"] == pytest.approx(-14.0, abs=0.5)
