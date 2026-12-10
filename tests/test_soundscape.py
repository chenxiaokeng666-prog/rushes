"""Soundscape (SC1-SC5): the CC0 starter pack, licences, sections, track choice, beds, beats, SFX cap."""

import hashlib
import json

import numpy as np
import pytest
import soundfile as sf
from hypothesis import given, settings
from hypothesis import strategies as st

from rushes.audio import soundpack
from rushes.audio import soundscape as ss
from rushes.audio.chain import speech_activity
from rushes.audio.dsp import STEP_S, momentary

SR = 48000


def test_subscribe_graphic_never_becomes_an_sfx_candidate():
    graphics = [
        {"id": "gfx-000-subscribe", "kind": "subscribe", "out0": 20.0},
        {"id": "gfx-001-lower-third", "kind": "lower-third", "out0": 30.0},
    ]
    assert ss.sfx_candidates(graphics, [], [], "subtle") == [{"kind": "graphic", "t": 30.0, "ref": "gfx-001-lower-third"}]


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    return soundpack.materialise(tmp_path_factory.mktemp("sound"))


def _speechy(words, dur, sr=SR, seed=0):
    """Voice-like signal: band-limited noise at ~-20 dBFS inside each word, a -70 dBFS floor elsewhere."""
    rng = np.random.default_rng(seed)
    n = round(dur * sr)
    x = rng.standard_normal(n) * 10 ** (-70 / 20)
    t = np.arange(n) / sr
    for a, b in words:
        i0, i1 = round(a * sr), round(b * sr)
        seg = rng.standard_normal(i1 - i0) * 0.1 * (1 + 0.5 * np.sin(2 * np.pi * 4 * t[i0:i1]))
        x[i0:i1] += seg
    return x.astype(np.float32)


def _words(dur, every=0.5, gap_every=6, gap=1.0, start=0.6):
    """Words of ``every`` s with 0.12 s gaps, a ``gap`` s pause every ``gap_every`` words."""
    out, t, k = [], start, 0
    while t + every < dur - 1.0:
        out.append((round(t, 3), round(t + every - 0.12, 3)))
        t += every
        k += 1
        if k % gap_every == 0:
            t += gap
    return out


# ------------------------------------------------------------------------------------------------ pack and licences
def test_pack_assets_are_licensed(pack):
    for rid in soundpack.RECIPES:
        audio, lic = pack / f"{rid}.flac", pack / f"{rid}.licence.json"
        assert audio.exists() and lic.exists(), rid
        doc = json.loads(lic.read_text())
        assert doc["licence"] == "CC0-1.0" and doc["source"] and doc["author"] and doc["kind"] in ss.KINDS
        assert doc["sha256"] == hashlib.sha256(audio.read_bytes()).hexdigest()
    cat = ss.catalogue(pack, None)
    assert {a.id for a in cat} == set(soundpack.RECIPES)
    assert all(a.licensed for a in cat)
    beds = [a for a in cat if a.kind == "music"]
    assert {a.mood for a in beds} == set(ss.MOODS) and all(a.bpm for a in beds)


def test_pack_beds_loop_on_whole_bars(pack):
    for rid, (_k, _t, _m, bpm, _c) in soundpack.BEDS.items():
        info = sf.info(str(pack / f"{rid}.flac"))
        assert info.channels == 2 and info.samplerate == SR
        assert info.frames == 8 * 4 * round(60 / bpm * SR)  # beat0 = 0 and bpm give the grid exactly


def _wav(path, seconds=2.0, sr=SR):
    sf.write(str(path), np.zeros((round(seconds * sr), 2), np.float32), sr)
    return path


def test_track_without_licence_file_is_refused(tmp_path):
    a = ss.read_asset(_wav(tmp_path / "song.wav"), "library")
    assert not a.licensed and a.problem == "no licence file"


@pytest.mark.parametrize(
    ("meta", "why"),
    [
        ({"licence": "CC-BY-NC-4.0", "source": "x", "terms": "t"}, "non-commercial"),
        ({"licence": "CC0-1.0"}, "no source"),
        ({"source": "x"}, "no licence"),
        ({"licence": "Proprietary", "source": "shop"}, "without its terms"),
    ],
)
def test_licence_problems(meta, why):
    assert why in ss.licence_problem(meta)


def test_explicit_licence_with_terms_and_cc0_pass():
    assert ss.licence_problem({"licence": "CC0-1.0", "source": "freesound #1"}) is None
    assert ss.licence_problem({"licence": "Royalty-free", "source": "shop", "terms": "perpetual, YouTube ok"}) is None


def test_plugin_track_refused_unless_its_plugin_is_allowed():
    meta = {"licence": "custom", "source": "plugin:music/gen", "terms": "the model's terms"}
    assert "plugins.allow" in ss.licence_problem(meta)
    assert ss.licence_problem(meta, {"music/gen"}) is None
    assert "terms" in ss.licence_problem({"licence": "CC0-1.0", "source": "plugin:music/gen"}, {"music/gen"})


def test_library_track_shadows_pack_and_is_read(tmp_path, pack):
    lib = tmp_path / "lib"
    lib.mkdir()
    _wav(lib / "calm-pad.wav")
    (lib / "calm-pad.licence.json").write_text(json.dumps({"licence": "CC0-1.0", "source": "me", "mood": "calm", "bpm": 70}))
    cat = ss.catalogue(pack, lib)
    calm = [a for a in cat if a.id == "calm-pad"]
    assert len(calm) == 1 and calm[0].origin == "library" and calm[0].bpm == 70
    rec = calm[0].record()
    assert rec["licence"] == "CC0-1.0" and rec["sha256"] and rec["licensed"]


# ------------------------------------------------------------------------------------------------ sections and choice
def test_short_edit_is_one_section():
    assert [s["name"] for s in ss.sections(40.0, _words(40))] == ["body"]


def test_sections_split_inside_word_gaps():
    w = _words(120)
    secs = ss.sections(120.0, w, chapters=[10.0])
    assert [s["name"] for s in secs] == ["intro", "body", "outro"]
    gaps = ss.word_gaps(w, 120.0)
    for s in secs[1:]:
        a, b = s["fade"]
        assert any(g0 <= a and b <= g1 for g0, g1 in gaps), s
        assert b - a <= ss.XFADE_MAX + 1e-9


def test_choose_scores_mood_and_tempo_and_always_offers_none(pack):
    cat = ss.catalogue(pack, None)
    secs = ss.sections(120.0, _words(120))
    picks = ss.choose(cat, secs)
    assert [p["section"] for p in picks] == ["intro", "body", "outro"]
    body = picks[1]
    assert body["chosen"] == "calm-pad" and body["candidates"][-1]["id"] == "none"
    assert picks[0]["chosen"] == "upbeat-pulse"  # an upbeat intro clearly fits better than the body's track
    assert all(p["key"] == ["music", p["section"]] and p["reason"] for p in picks)
    one = ss.choose(cat, secs, mood="focus")
    assert {p["chosen"] for p in one} == {"focus-drone"}


def test_forced_track_and_unknown_track(pack):
    cat = ss.catalogue(pack, None)
    secs = ss.sections(30.0, [])
    assert ss.choose(cat, secs, forced="warm-keys")[0]["chosen"] == "warm-keys"
    p = ss.choose(cat, secs, forced="nope")[0]
    assert p["chosen"] is None and "not in the library" in p["reason"]


def test_unlicensed_tracks_are_never_auto_chosen(tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    _wav(lib / "great.wav")
    cat = ss.catalogue(tmp_path / "nopack", lib)
    p = ss.choose(cat, ss.sections(30.0, []))[0]
    assert p["chosen"] is None and [c["id"] for c in p["candidates"]] == ["none"]


# ------------------------------------------------------------------------------------------------ beds
def _bed_for(pack, dur, words, picks_names=None, **kw):
    cat = {a.id: a for a in ss.catalogue(pack, None)}
    secs = ss.sections(dur, words)
    picks = ss.choose(list(cat.values()), secs)
    if picks_names:
        for p, nm in zip(picks, picks_names):
            p["chosen"] = nm
    loaded = {p["chosen"]: sf.read(str(cat[p["chosen"]].path), dtype="float32", always_2d=True)[0] for p in picks if p["chosen"]}
    voice = _speechy(words, dur)
    act = speech_activity(voice, SR, words)
    args = dict(under_db=20.0, gap_db=10.0, attack=0.05, release=0.5, hold=1.2) | kw
    bed, info = ss.music_bed(picks, loaded, cat, voice, SR, act, words, **args)
    return voice, bed, info, picks


def test_voice_to_music_difference_while_speaking_is_18_to_25_db(pack):
    words = _words(30, gap_every=8, gap=1.6)
    voice, bed, info, _ = _bed_for(pack, 30.0, words)
    vm, bm = momentary(voice, SR), momentary(bed, SR)
    t = np.arange(len(vm)) * 0.1  # block k covers [t, t + 0.4]
    phrases = [list(words[0])]
    for a, b in words[1:]:  # phrases: words closer than 0.3 s
        if a - phrases[-1][1] < 0.3:
            phrases[-1][1] = b
        else:
            phrases.append([a, b])
    inside = np.array([any(a <= x and x + 0.4 <= b for a, b in phrases) for x in t])
    d = vm[inside] - bm[inside]
    assert inside.sum() > 20
    assert 18.0 <= float(np.median(d)) <= 25.0, np.median(d)
    gaps = np.array([any(a <= x and x + 0.4 <= b for a, b in ss.word_gaps(words, 30.0)[1:-1] if b - a > 1.5) for x in t])
    if gaps.any():  # the bed rises in real gaps
        assert float(np.median(bm[gaps])) > float(np.median(bm[inside])) + 3


@settings(max_examples=40, deadline=None)
@given(st.lists(st.tuples(st.integers(1, 400), st.integers(1, 2000)), min_size=1, max_size=12))
def test_duck_is_at_its_floor_wherever_the_voice_speaks(runs):
    act = np.concatenate([np.r_[np.zeros(g, bool), np.ones(s, bool)] for s, g in runs])
    duck = 10.0
    env = ss.duck_env(act, duck, 0.05, 0.5, round(1.2 / STEP_S) - 1)
    assert float(env[act].max()) <= -duck + 0.5


def test_fades_start_and_end_in_word_gaps(pack):
    dur = 120.0
    words = _words(dur)
    _, _, info, picks = _bed_for(pack, dur, words, picks_names=["upbeat-pulse", "calm-pad", "warm-keys"])
    gaps = ss.word_gaps(words, dur)
    kinds = [f["kind"] for f in info["fades"]]
    assert kinds[0] == "in" and kinds[-1] == "out" and kinds.count("crossfade") == 2
    for f in info["fades"]:
        assert any(g0 - 1e-6 <= f["t0"] and f["t1"] <= g1 + 1e-6 for g0, g1 in gaps), f


def test_same_track_in_consecutive_sections_plays_on(pack):
    _, _, info, _ = _bed_for(pack, 120.0, _words(120), picks_names=["calm-pad", "calm-pad", "calm-pad"])
    assert len(info["runs"]) == 1 and [f["kind"] for f in info["fades"]] == ["in", "out"]


def _clicks(bpm, dur, first=0.25, sr=SR):
    y = np.zeros(round(dur * sr), np.float32)
    k = np.exp(-np.arange(round(0.02 * sr)) / (0.003 * sr)) * np.sin(2 * np.pi * 2000 * np.arange(round(0.02 * sr)) / sr)
    t = first
    while t < dur - 0.03:
        i = round(t * sr)
        y[i : i + len(k)] += k.astype(np.float32)
        t += 60 / bpm
    return y


def test_beat_tracker_finds_a_click_track():
    g = ss.beat_grid(_clicks(100, 20.0), SR)
    assert g is not None
    bpm, beat0 = g
    assert abs(bpm - 100) < 0.5
    assert min(abs(beat0 - 0.25), abs(beat0 - 0.25 - 0.6)) < 0.02


def test_beat_aligned_section_change_lands_on_a_beat(tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    for name, bpm in (("a", 90), ("b", 100)):
        y = np.stack([_clicks(bpm, 12.0, first=0.13)] * 2, 1)
        sf.write(str(lib / f"{name}.wav"), y, SR)
        (lib / f"{name}.licence.json").write_text(json.dumps({"licence": "CC0-1.0", "source": "test", "mood": "calm"}))
    cat = {a.id: a for a in ss.catalogue(tmp_path / "nopack", lib)}
    dur = 120.0
    words = _words(dur)
    secs = ss.sections(dur, words)
    picks = ss.choose(list(cat.values()), secs)
    for p, nm in zip(picks, ["a", "b", "a"]):
        p["chosen"] = nm
    loaded = {k: sf.read(str(a.path), dtype="float32", always_2d=True)[0] for k, a in cat.items()}
    voice = _speechy(words, dur)
    act = np.zeros(len(speech_activity(voice, SR, words)), bool)  # no duck: the clicks stay measurable
    bed, info = ss.music_bed(
        picks, loaded, cat, voice, SR, act, words, under_db=20, gap_db=10, attack=0.05, release=0.5, hold=1.2, beat_align=True
    )
    body = info["runs"][1]
    assert body["beats_from"] == "beat tracker"
    c = body["beat_at"]
    seg = bed[round((c + 2.0) * SR) : round((c + 10.0) * SR)]  # the incoming track alone, after the crossfade
    g = ss.beat_grid(seg, SR)
    assert g is not None and abs(g[0] - 100) < 1.0
    per = 60 / g[0]
    phase = (c - (c + 2.0 + g[1])) % per  # where the centre falls on the detected grid
    assert min(phase, per - phase) < 0.03  # a beat of the incoming track on the centre (well inside one beat)


def test_ambience_level_in_window_and_fallback_to_pack(pack):
    dur = 20.0
    words = _words(dur)
    voice = _speechy(words, dur)  # room tone at -70 dBFS: more than 12 dB short of -48
    amb = sf.read(str(pack / "room-air.flac"), dtype="float32", always_2d=True)[0]
    bed, info = ss.ambience_bed("auto", voice, SR, words, -48.0, amb)
    assert info["source"] == "pack" and "fallback" in info
    assert -50.0 <= info["measured_db"] <= -45.0
    loud = voice + (np.random.default_rng(3).standard_normal(len(voice)) * 10 ** (-56 / 20)).astype(np.float32)
    bed2, info2 = ss.ambience_bed("auto", loud, SR, words, -48.0, amb)
    assert info2["source"] == "roomtone" and abs(info2["measured_db"] + 48.0) < 1.0
    assert ss.ambience_bed("none", voice, SR, words, -48.0, amb)[0] is None


def test_ambience_ducks_24_db_with_fast_attack_and_release():
    dur = 6.0
    words = [(2.0, 4.0)]
    voice = np.zeros(round(dur * SR), np.float32)
    voice[2 * SR : 4 * SR] = 0.1
    ambience = np.ones((round(dur * SR), 2), np.float32)
    bed, info = ss.ambience_bed("pack", voice, SR, words, -58.0, ambience)

    def level(a, b):
        return ss.rms_db(bed[round(a * SR) : round(b * SR)])

    gap_db = level(1.0, 1.5)
    speech_db = level(2.3, 3.7)
    assert gap_db - speech_db == pytest.approx(24.0, abs=0.3)
    assert info["duck_db"] == pytest.approx(24.0)

    # The 50 ms attack begins before the padded word, so the bed is already fully down at 2.0 s.
    assert level(1.80, 1.82) < gap_db - 10.0
    assert level(1.98, 2.00) == pytest.approx(speech_db, abs=0.5)
    # The matching release is audible just after the padded word, and is effectively complete within 200 ms.
    assert speech_db + 3.0 < level(4.09, 4.11) < gap_db - 3.0
    assert level(4.28, 4.30) == pytest.approx(gap_db, abs=0.5)


def test_master_never_drops_under_the_ambience(pack):
    """Cuts joined to silence (a gap of digital zero in the voice) still sit on the bed."""
    dur = 12.0
    words = _words(dur)
    voice = _speechy(words, dur)
    voice[round(5 * SR) : round(5.2 * SR)] = 0.0  # a hole at a join
    amb = sf.read(str(pack / "room-air.flac"), dtype="float32", always_2d=True)[0]
    bed, _ = ss.ambience_bed("pack", voice, SR, words, -48.0, amb)
    mix = np.repeat(voice[:, None] * np.float32(np.sqrt(0.5)), 2, 1) + bed
    w = round(0.4 * SR)
    lv = [ss.rms_db(mix[i : i + w]) for i in range(round(0.5 * SR), len(mix) - w - round(0.5 * SR), w // 4)]
    assert min(lv) >= -48.0 - 5.0  # the fast duck release restores a cut to the quiet floor, not digital silence


# ------------------------------------------------------------------------------------------------ sfx
def test_sfx_events_are_picture_events_never_cuts():
    g = [{"id": "gfx-000-lower-third", "out0": 2.0}]
    tr = [{"id": "cam-1", "out0": 9.0}]
    mv = [{"id": "m1", "kind": "punch-in", "out0": 5.0}, {"id": "m2", "kind": "push-in", "out0": 7.0}]
    sub = ss.sfx_candidates(g, tr, mv, "subtle")
    assert [(e["kind"], e["t"]) for e in sub] == [("graphic", 2.0), ("punch-in", 5.0), ("transition", 9.0)]
    en = ss.sfx_candidates(g, tr, mv, "energetic")
    assert ("push-in", 7.0) in [(e["kind"], e["t"]) for e in en]
    assert ss.sfx_candidates(g, tr, mv, "off") == []


@settings(max_examples=60, deadline=None)
@given(
    st.lists(st.tuples(st.sampled_from(sorted(ss.PRIORITY)), st.floats(0, 600, allow_nan=False)), max_size=80),
    st.integers(1, 10),
)
def test_sfx_cap_per_minute_and_spacing(evs, cap):
    events = [{"kind": k, "t": round(t, 3), "ref": str(i)} for i, (k, t) in enumerate(evs)]
    kept, dropped = ss.cap_events(events, cap)
    assert len(kept) + len(dropped) == len(events)
    ts = [e["t"] for e in kept]
    assert all(b - a >= ss.SFX_SPACING - 1e-9 for a, b in zip(ts, ts[1:]))
    for s in ts:  # every 60 s window that starts on a sound (the worst windows) holds at most the cap
        assert sum(1 for x in ts if s <= x < s + ss.WINDOW_S) <= cap
    times = {e["t"] for e in events}
    assert all(t in times for t in ts)  # every SFX sits on an event


def test_mix_sfx_places_each_sound_on_its_event(pack):
    n = 5 * SR
    mix = np.zeros((n, 2), np.float32)
    snd = {"click-soft": sf.read(str(pack / "click-soft.flac"), dtype="float32")[0]}
    out, recs = ss.mix_sfx(mix, SR, [{"kind": "punch-in", "t": 2.0, "ref": "m", "asset": "click-soft"}], snd, -16.0, 16.0)
    nz = np.flatnonzero(np.abs(out[:, 0]) > 1e-6)
    assert abs(nz[0] / SR - 2.0) < 0.002 and recs[0]["gain_db"] < 0
    assert np.allclose(out[:, 0], out[:, 1])


def test_small_room_tone_pool_falls_back_to_the_pack(pack):
    """A take with almost no clean pauses would loop a few grains into an audible cycle: the pack's air instead."""
    dur = 12.0
    words = [(round(0.1 + 0.4 * i, 3), round(0.1 + 0.4 * i + 0.36, 3)) for i in range(28)]  # gaps of 40 ms only
    rng = np.random.default_rng(5)
    voice = _speechy(words, dur) + (rng.standard_normal(round(dur * SR)) * 10 ** (-50 / 20)).astype(np.float32)
    amb = sf.read(str(pack / "room-air.flac"), dtype="float32", always_2d=True)[0]
    _, info = ss.ambience_bed("auto", voice, SR, words, -48.0, amb)
    assert info["source"] == "pack" and "clean room tone" in info["fallback"]


def test_seeded_room_tone_has_no_fixed_cycle():
    from rushes.audio.chain import room_tone

    rng = np.random.default_rng(2)
    x = (rng.standard_normal(SR * 4) * 0.01).astype(np.float32)
    x[: SR // 2] *= 0.1  # a quiet half second: the pool
    a = room_tone(x, SR, None, seconds=6.0)
    b = room_tone(x, SR, None, seconds=6.0, seed=7)
    info: dict = {}
    room_tone(x, SR, None, seconds=1.0, info=info)
    period = info["grains"] * round(0.025 * SR)  # time order: the pool repeats exactly
    assert np.allclose(a[SR : SR + 4800], a[SR + period : SR + period + 4800])
    assert not np.allclose(b[SR : SR + 4800], b[SR + period : SR + period + 4800])
    assert abs(ss.rms_db(a) - ss.rms_db(b)) < 1.0


def test_bookends_music_under_intro_and_outro_only(pack):
    """music_where = bookends: the body gets none, intro and outro at most bookend_max_s, every fade in a word gap
    (50 ms clear of words), silence under the body; an edit under 60 s gets no music."""
    dur = 180.0
    words = _words(dur, gap_every=10, gap=0.8)
    cat = {a.id: a for a in ss.catalogue(pack, None)}
    secs = ss.sections(dur, words, chapters=[40.0], split=True, max_end=20.0)
    assert [s["name"] for s in secs] == ["intro", "body", "outro"]
    assert secs[0]["t1"] <= 20.0 + 1e-6 and dur - secs[2]["t0"] <= 20.0 + 1e-6
    picks = ss.choose(list(cat.values()), secs, where="bookends")
    by = {p["section"]: p for p in picks}
    assert by["body"]["chosen"] is None and "bookends" in by["body"]["reason"]
    assert by["intro"]["chosen"] and by["outro"]["chosen"]
    loaded = {p["chosen"]: sf.read(str(cat[p["chosen"]].path), dtype="float32", always_2d=True)[0] for p in picks if p["chosen"]}
    voice = _speechy(words, dur)
    act = speech_activity(voice, SR, words)
    bed, info = ss.music_bed(
        picks, loaded, cat, voice, SR, act, words, under_db=20.0, gap_db=10.0, attack=0.05, release=0.5, hold=1.2
    )
    gaps = ss.word_gaps(words, dur)
    for f in info["fades"]:
        assert any(g0 - 1e-6 <= f["t0"] and f["t1"] <= g1 + 1e-6 for g0, g1 in gaps), f
    inner = info["fades"][1:-1]  # the fades out of the intro and into the outro
    assert [f["kind"] for f in inner] == ["out", "in"], info["fades"]
    for f in inner:
        assert all(f["t1"] <= a - 0.05 + 1e-6 or f["t0"] >= b + 0.05 - 1e-6 for a, b in words), f
    assert info["fades"][0]["t1"] <= words[0][0] + 1e-6  # head fade ends at the first word
    assert info["fades"][-1]["t0"] >= words[-1][1] - 1e-6  # tail fade starts after the last word
    b0, b1 = round(by["body"]["t0"] * SR) + SR * 3, round(by["body"]["t1"] * SR) - SR * 3
    assert not np.any(bed[b0:b1])  # silence under the body
    short = ss.choose(list(cat.values()), ss.sections(45.0, _words(45), split=True, max_end=20.0), where="bookends")
    assert [p["chosen"] for p in short] == [None]


def test_bookend_minimum_still_finds_both_bookends():
    words = _words(150.0, gap_every=8, gap=0.8)
    secs = ss.sections(150.0, words, split=True, max_end=8.0)
    assert [s["name"] for s in secs] == ["intro", "body", "outro"]
    assert secs[0]["t1"] <= 8.0 + 1e-6 and 150.0 - secs[2]["t0"] <= 8.0 + 1e-6


def test_a_changed_library_file_is_refused_by_its_sha256(tmp_path):
    y = (np.sin(np.arange(SR * 3) * 0.01) * 0.1).astype(np.float32)
    f = tmp_path / "bed.wav"
    sf.write(str(f), np.stack([y, y], 1), SR)
    meta = {"licence": "CC0-1.0", "source": "made here", "kind": "music", "sha256": ss.Asset("x", f, "music", "library").sha256()}
    ss.licence_file(f).write_text(json.dumps(meta))
    assert ss.read_asset(f, "library").licensed
    sf.write(str(f), np.stack([y, -y], 1), SR)  # the file changed after its licence was recorded
    a = ss.read_asset(f, "library")
    assert not a.licensed and "sha256" in a.problem


def test_a_track_not_made_to_loop_gets_a_seam_crossfade():
    n = round(7.3013 * SR)
    y = np.sin(2 * np.pi * 220 * np.arange(n) / SR).astype(np.float32) * 0.5  # ends mid-cycle
    y2 = np.stack([y, y], 1)
    raw = np.abs(np.diff(ss._loop_to(y2, SR * 20)[:, 0])).max()
    cyc = ss.seam_cycle(y2, SR)
    assert len(cyc) == n - round(ss.LOOP_XFADE * SR)
    lp = ss._loop_to(cyc, SR * 20)
    jumps = np.abs(np.diff(lp[:, 0]))
    slope = np.abs(np.diff(y)).max()
    assert raw > 5 * slope  # the plain tile steps at the seam
    assert jumps.max() <= slope * 1.5  # the crossfade does not (equal power on a correlated tone: at most +3 dB)


def test_an_edit_that_opens_and_closes_on_words_still_fades(pack):
    """Words from 0.0 to the very end (no gap at either edge, none between): the head and tail fades still exist."""
    dur = 70.0
    words = [(round(i * 0.5, 3), round(i * 0.5 + 0.5, 3)) for i in range(140)]
    _, bed, info, _ = _bed_for(pack, dur, words)
    kinds = [f["kind"] for f in info["fades"]]
    assert kinds[0] == "in" and kinds[-1] == "out"
    assert info["fades"][0]["t1"] == 0.2 and abs(bed[0]).max() < 1e-3
