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


# ------------------------------------------------------------------------------------------------ sfx stage, render, qa
def _two_piece_edl(ctx, dur=40.0, cut=20.0):
    p = [
        {"rush": "main", "src0": 0.0, "src1": cut, "out0": 0.0, "out1": cut, "f0": 0, "f1": round(cut * 30), "sids": [0]},
        {
            "rush": "main",
            "src0": cut + 2,
            "src1": dur + 2,
            "out0": cut,
            "out1": dur,
            "f0": round(cut * 30),
            "f1": round(dur * 30),
            "sids": [1],
        },
    ]
    edl = {"engine": "words", "fps": 30.0, "out_fps": 30.0, "source": "take.mp4", "pieces": p, "runtime": dur}
    edl |= {
        "source_duration": dur + 2,
        "cut_sentences": [],
        "kept_sentences": [0, 1],
        "chapters": [],
        "reject": [],
        "warnings": [],
    }
    write_artifact(ctx.w("edl.json"), "edl", edl)


def _gfx(i, t):
    f0 = round(t * 30)
    return {
        "id": f"gfx-{i:03d}-lower-third",
        "kind": "lower-third",
        "template": "lower-third/clean",
        "params": {},
        "f0": f0,
        "f1": f0 + 90,
        "out0": f0 / 30,
        "out1": (f0 + 90) / 30,
        "frames": 90,
        "box": {"x": 0.05, "y": 0.7, "w": 0.4, "h": 0.2},
        "clip": f"work/graphics/gfx-{i:03d}.mov",
    }


def _sfx_ctx(ctx_factory, events_at=(3.0, 4.0, 11.0, 25.0, 33.0), moves=(), **over):
    ctx = ctx_factory(**_values(**over))
    ctx.work.mkdir(parents=True, exist_ok=True)
    dur = 40.0
    rng = np.random.default_rng(0)
    sf.write(str(ctx.w("mix.wav")), (rng.standard_normal((round(dur * SR), 2)) * 0.01).astype(np.float32), SR, subtype="FLOAT")
    write_artifact(
        ctx.w("audio.json"), "audio", {"steps": [], "gates": {}, "pass": True, "stages": {"voice_bus": {"M_p95": -12.0}}}
    )
    _two_piece_edl(ctx, dur)
    doc = {"engine": "test", "reason": None, "cues": [_gfx(i, t) for i, t in enumerate(events_at)], "skipped": []}
    write_artifact(ctx.w("graphics.json"), "graphics", doc)
    if moves:
        mv = []
        for i, m in enumerate(moves):  # schema-valid moves, as the moves stage writes them
            f0 = round(m["out0"] * 30)
            mv.append(
                {"f0": f0, "f1": f0 + 60, "out1": m["out0"] + 2.0, "scale0": 1.0, "scale1": 1.1}
                | {"centre": [[0.5, 0.4], [0.5, 0.4]], "ease": "ease-in-out", "reason": "test"}
                | m
                | {"id": f"move:{i:010x}"}
            )
        doc = {"schema": "rushes.moves/1", "style": "subtle", "over_headroom": "cap", "max_upscale": 0.0, "headroom": 1.5}
        write_artifact(ctx.w("moves.json"), "moves", doc | {"fps": 30.0, "frames": 1200, "moves": mv, "cuts": [], "warnings": []})
    return ctx


def test_sfx_off_leaves_the_mix_untouched(ctx_factory):
    from rushes.stages.render import master_audio

    ctx = _sfx_ctx(ctx_factory, **{"sound.sfx": "off"})
    assert run_stage(ctx, load_stages()["sfx"])
    doc = read_artifact(ctx.w("sfx.json"), "sfx")
    assert doc["mix"] == "work/mix.wav" and doc["events"] == [] and not ctx.w("mix_sfx.wav").exists()
    assert master_audio(ctx) == ctx.w("mix.wav")  # the render muxes the audio stage's own file: bit-identical


def test_sfx_on_picture_events_within_the_cap_never_on_a_cut(ctx_factory):
    from rushes.stages.render import master_audio

    moves = [{"id": "mv-1", "kind": "punch-in", "out0": 20.0}, {"id": "mv-2", "kind": "push-in", "out0": 28.0}]
    ctx = _sfx_ctx(ctx_factory, moves=moves, **{"sound.sfx_max_per_min": 3})
    buf = _events(ctx, "sfx")
    ctx.events.stage_start("sfx")
    load_stages()["sfx"].fn(ctx)
    doc = read_artifact(ctx.w("sfx.json"), "sfx")
    ts = [e["t"] for e in doc["events"]]
    event_times = {3.0, 4.0, 11.0, 25.0, 33.0, 20.0}
    assert ts and all(any(abs(t - x) < 1e-6 for x in event_times) for t in ts)  # every SFX sits on an event
    assert len(ts) <= 3  # the cap over the 40 s edit (one window)
    assert 28.0 not in ts  # a push-in is silent in the subtle style
    assert all(e["id"].startswith("sfx:") for e in doc["events"])
    assert {a["id"] for a in doc["assets"]} <= {"whoosh-soft", "click-soft", "swish-soft"} and all(
        a["licensed"] for a in doc["assets"]
    )
    reasons = {s["reason"] for s in doc["skipped"]}
    assert any("of another sound" in r for r in reasons)  # 3.0 and 4.0 are 1 s apart
    assert master_audio(ctx) == ctx.w("mix_sfx.wav")
    y, _ = sf.read(str(ctx.w("mix_sfx.wav")), dtype="float32", always_2d=True)
    x, _ = sf.read(str(ctx.w("mix.wav")), dtype="float32", always_2d=True)
    diff = np.abs(y - x).max(1)
    near = np.zeros(len(diff), bool)
    for t in ts:
        near[round(t * SR) : round((t + 0.7) * SR)] = True
    assert diff[~near].max() < 1e-3 and diff[near].max() > 1e-3  # sound only on its events (the plain cut at 20 s
    # carries one only because a punch-in is there)
    ev = _lines(buf)
    assert [e["type"] for e in ev].count("decided") == len(ts)
    assert all(e["decision_id"] in {d["id"] for d in doc["events"]} for e in ev if e["type"] == "decided")


def test_sfx_mute_by_decision_id(ctx_factory):
    ctx = _sfx_ctx(ctx_factory, events_at=(5.0, 15.0))
    assert run_stage(ctx, load_stages()["sfx"])
    first = read_artifact(ctx.w("sfx.json"), "sfx")["events"]
    assert len(first) == 2
    ctx2 = _sfx_ctx(ctx_factory, events_at=(5.0, 15.0), **{"sound.sfx_mute": [first[0]["id"]]})
    assert run_stage(ctx2, load_stages()["sfx"])
    doc = read_artifact(ctx2.w("sfx.json"), "sfx")
    assert [e["id"] for e in doc["events"]] == [first[1]["id"]]
    assert any(s["reason"].startswith("muted") for s in doc["skipped"])


def _qa_run(ctx):
    from pathlib import Path

    from rushes.stages.qa import QARun

    return QARun(ctx=ctx, Q={}, master=Path("master.mp4"), probe={})


def test_qa_refuses_an_unlicensed_track_with_a_fix(ctx_factory, take, tmp_path):
    from rushes.stages.qa import sound_licence_gates

    x, words = take
    lib = tmp_path / "lib"
    lib.mkdir()
    sf.write(str(lib / "mine.wav"), np.random.default_rng(1).standard_normal((SR * 4, 2)).astype(np.float32) * 0.05, SR)
    bad = _ctx(ctx_factory, x, words, **{"sound.library": str(lib), "sound.music": "mine", "sound.ambience": "none"})
    assert run_stage(bad, load_stages()["audio"])
    r = _qa_run(bad)
    sound_licence_gates(r)
    assert r.gates["sound_licence"] is False
    assert "licence.json" in r.info["sound_licence"]["fix"] and "mine" in r.info["sound_licence"]["refused"][0]
    good = _ctx(ctx_factory, x, words)
    assert run_stage(good, load_stages()["audio"])
    r2 = _qa_run(good)
    sound_licence_gates(r2)
    assert r2.gates["sound_licence"] is True and r2.info["sound_assets"]
    off = _ctx(ctx_factory, x, words, **OFF)
    assert run_stage(off, load_stages()["audio"])
    r3 = _qa_run(off)
    sound_licence_gates(r3)
    assert "sound_licence" not in r3.gates


def test_review_pack_lists_sound_decisions_with_the_stage_ids(ctx_factory, take):
    from rushes.review_pack import build

    x, words = take
    ctx = _ctx(ctx_factory, x, words)
    assert run_stage(ctx, load_stages()["audio"])
    doc = {"engine": "test", "reason": None, "cues": [_gfx(0, 3.0), _gfx(1, 11.0)], "skipped": []}
    write_artifact(ctx.w("graphics.json"), "graphics", doc)
    assert run_stage(ctx, load_stages()["sfx"])
    p = build(ctx.outdir)  # validated against rushes.review_pack/1 on write
    snd = p["sound"]
    assert p["counts"]["sound"] == len(snd)
    assert {e["kind"] for e in snd} == {"music", "ambience", "sfx"}
    aj = read_artifact(ctx.w("audio.json"), "audio")["sound"]["decisions"]
    sj = read_artifact(ctx.w("sfx.json"), "sfx")["events"]
    assert {e["id"] for e in snd} == {d["id"] for d in aj} | {e["id"] for e in sj}
    assert "Sound" in (ctx.w("draft") / "review.md").read_text()


def test_bookends_on_a_short_edit_play_no_music_but_keep_the_ambience(ctx_factory, take):
    x, words = take
    ctx = _ctx(ctx_factory, x, words, **{"sound.music_where": "bookends"})
    load_stages()["audio"].fn(ctx)
    rep = read_artifact(ctx.w("audio.json"), "audio")
    assert rep["pass"], rep["gates"]
    kinds = {d["kind"]: d for d in rep["sound"]["decisions"]}
    assert kinds["music"]["chosen"] is None and "bookends" in kinds["music"]["reason"]
    assert kinds["ambience"]["chosen"] in ("roomtone", "pack")


def test_sfx_master_missing_means_a_rerun_and_render_never_falls_back(ctx_factory):
    """work/mix_sfx.wav is a recorded output: gone, the sfx stage re-runs; render refuses a record naming a lost file."""
    from rushes.pipeline import StageFailed, load_state, run_stage
    from rushes.stages.render import master_audio

    ctx = _sfx_ctx(ctx_factory)
    st = load_stages()["sfx"]
    assert run_stage(ctx, st)
    assert load_state(ctx)["stages"]["sfx"]["made"] == ["work/mix_sfx.wav"]
    ctx.w("mix_sfx.wav").unlink()
    with pytest.raises(StageFailed):
        master_audio(ctx)
    assert run_stage(ctx, st)  # a miss, not a cached hit
    assert ctx.w("mix_sfx.wav").exists() and master_audio(ctx) == ctx.w("mix_sfx.wav")


def test_render_key_ignores_sfx_record_and_code_when_sfx_is_off(ctx_factory):
    from rushes.cache import fingerprint_modules
    from rushes.stages.render import _inputs

    ctx = _sfx_ctx(ctx_factory, **{"sound.sfx": "off"})
    load_stages()["sfx"].fn(ctx)
    assert ctx.w("sfx.json").exists() and ctx.w("sfx.json") not in _inputs(ctx)
    mods = set(fingerprint_modules("rushes.stages.sfx"))
    assert not {m for m in mods if m.startswith(("rushes.review_pack", "rushes.trims", "rushes.stages.cut"))}, mods
