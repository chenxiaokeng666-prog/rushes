"""Presenter appearances: the pure planner (rushes.layout)."""

from __future__ import annotations

from hypothesis import example, given, settings
from hypothesis import strategies as st

from rushes import layout as L
from rushes.timeline import frame_pieces

FPS = 30.0


def take(sents: list[tuple[str, float]], pause: float = 0.4):
    """words.json, sentences.json, one piece over all of it and the runtime for (text, seconds) sentences."""
    words, sentences, t = [], [], 0.0
    for sid, (text, dur) in enumerate(sents):
        toks = text.split()
        step = dur / len(toks)
        w0 = len(words)
        for k, tok in enumerate(toks):
            words.append({"i": len(words), "w": tok, "t0": round(t + k * step, 3), "t1": round(t + (k + 1) * step - 0.02, 3)})
        sentences.append({"id": sid, "w0": w0, "w1": len(words) - 1, "t0": t, "t1": t + dur, "text": text})
        t += dur + pause
    pieces = frame_pieces([(0.0, t)], FPS)
    return words, sentences, pieces, pieces[-1].out1


def filler(n: int, dur: float = 5.0) -> list[tuple[str, float]]:
    names = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet"]
    return [(f"the {names[k % 10]} setting changes the output value.", dur) for k in range(n)]


def non_frame_limit(frame_counts: list[int]):
    """Seconds limits deliberately 0.4..0.6 frames away from an integer boundary."""
    return st.tuples(st.sampled_from(frame_counts), st.integers(min_value=4, max_value=6)).map(
        lambda pair: (pair[0] + pair[1] / 10) / FPS
    )


OPEN = {"first_beat_s": 0, "share": 0.33, "max_s": 25.0}  # a creator profile: the face opens, a third of the runtime


def run(sents, cfg=None, **kw):
    words, sentences, pieces, runtime = take(sents)
    return L.solve(words, sentences, pieces, kw.pop("chapters", []), runtime, FPS, {**OPEN, **(cfg or {})}, **kw), runtime


def test_switches_only_at_sentence_boundaries_and_cover_runtime():
    res, runtime = run([("Welcome to the show today.", 4.0), *filler(30)])
    bounds = {u.f0 for u in res.units} | {res.units[-1].f1}
    tl = res.timeline
    assert tl[0]["f0"] == 0 and tl[-1]["f1"] == round(runtime * FPS)
    for a, b in zip(tl, tl[1:]):
        assert a["f1"] == b["f0"] and a["layout"] != b["layout"]
        assert a["f1"] in bounds
    for a in res.appearances:  # a complete thought: never inside a sentence
        for u in res.units:
            assert not (u.f0 < a["f0"] < u.f1) and not (u.f0 < a["f1"] < u.f1)


def test_hook_gets_the_face_with_its_reason():
    res, _ = run([("Welcome to the show today.", 4.0), *filler(30)])
    first = res.appearances[0]
    assert first["f0"] == 0
    assert first["reason"] == "face for the hook"
    assert first["id"].startswith("layout:")


def test_opinion_gets_the_face_and_demo_stays_on_screen():
    sents = [*filler(8), ("Honestly I think this is the best way to work.", 5.0), *filler(8)]
    sents += [("Now click here and you can see the panel.", 5.0), *filler(8)]
    res, _ = run(sents, {"hook_s": 0, "outro_share": 0, "close_beat": False, "share": 0.2})
    opin = next(u for u in res.units if u.sid == 8)
    demo = next(u for u in res.units if u.sid == 17)
    face = [(a["f0"], a["f1"]) for a in res.appearances]
    assert any(a <= opin.f0 and opin.f1 <= b for a, b in face)
    assert not any(a < demo.f1 and demo.f0 < b for a, b in face)
    a = next(a for a in res.appearances if 8 in a["sids"])
    assert a["reason"].startswith("face for an opinion: 'Honestly")


def test_share_lands_near_target():
    for share in (0.11, 0.2, 0.33):
        res, _ = run(filler(60), {"share": share, "max_screen_s": 300})
        assert abs(res.share - share) < 0.05, (share, res.share)


def test_reference_defaults_no_face_in_the_hook_and_a_close_beat():
    sents = [("Welcome to the show today.", 4.0), *filler(70, 5.0), ("That is the whole story.", 4.0)]
    words, sentences, pieces, runtime = take(sents)
    res = L.solve(words, sentences, pieces, [], runtime, FPS, {})
    assert res.appearances and res.appearances[0]["out0"] >= 45.0 - 1e-6
    assert any(a["out1"] > runtime * 0.9 for a in res.appearances)
    for a in res.appearances:
        assert 3.0 - 1e-6 <= a["out1"] - a["out0"] <= 7.5 + 1e-6
    tl = res.timeline
    gaps = [(s["f1"] - s["f0"]) / FPS for s in tl[1:-1] if s["layout"] == "screen"]
    assert max(gaps) <= 67.0 + 1e-6 and min(gaps) >= 6.0 - 1e-6
    assert abs(res.share - 0.11) <= 0.03 + 1e-6, res.share


def test_numbers_and_quotes_stay_on_screen():
    sents = [*filler(10), ("It grew by 42 percent in 2020.", 5.0), *filler(10)]
    res, _ = run(sents, {"share": 0.1, "hook_s": 0})
    u = next(u for u in res.units if u.sid == 10)
    assert any(c["cue"] == "visual" for c in u.cues) and u.value < 0


def test_min_and_max_appearance_lengths():
    res, _ = run(filler(60, 2.0), {"min_s": 6.0, "max_s": 12.0})
    assert res.appearances
    for a in res.appearances:
        d = (a["f1"] - a["f0"]) / FPS
        assert 6.0 - 0.1 <= d <= 12.0 + 0.1


def test_long_screen_stretch_is_broken():
    sents = [("Now click here and type the value.", 5.0)] * 40  # demo everywhere: the face only to break stretches
    res, _ = run(sents, {"share": 0.0, "max_screen_s": 60, "hook_s": 0, "outro_share": 0, "close_beat": False})
    longest = max(s["f1"] - s["f0"] for s in res.timeline if s["layout"] == "screen") / FPS
    assert longest <= 60 + 6
    assert any(a["reason"].startswith("face after") for a in res.appearances)


def test_blocked_units_never_face():
    res, runtime = run(filler(30), {"mode": "face"}, blocked=[(20.0, 40.0, "under a B-roll span")])
    for a in res.appearances:
        assert a["out1"] <= 20.0 + 1e-6 or a["out0"] >= 40.0 - 1e-6
    assert any(d.get("dropped") == "under a B-roll span" for d in res.dropped)


def test_modes_screen_and_face():
    res, runtime = run(filler(10), {"mode": "screen"})
    assert res.appearances == [] and res.timeline == [
        {"layout": "screen", "f0": 0, "f1": round(runtime * FPS), "out0": 0.0, "out1": round(round(runtime * FPS) / FPS, 6)}
    ]
    res, _ = run(filler(10), {"mode": "face"})
    assert res.share == 1.0 and len(res.appearances) == 1


def test_veto_removes_one_appearance_and_keeps_the_other_ids():
    sents = [("Welcome to the show today.", 4.0), *filler(30)]
    res, _ = run(sents)
    assert len(res.appearances) >= 2
    gone = res.appearances[1]
    res2, _ = run(sents, vetoes=[{"t": gone["src"], "hide": True}])
    ids = [a["id"] for a in res.appearances]
    ids2 = [a["id"] for a in res2.appearances]
    assert ids2 == [i for i in ids if i != gone["id"]]
    assert any(d.get("id") == gone["id"] for d in res2.dropped)


def test_pin_forces_face_and_screen_pin_forbids():
    sents = filler(30)
    words, sentences, pieces, runtime = take(sents)
    t = sentences[12]["t0"]
    res = L.solve(
        words, sentences, pieces, [], runtime, FPS, {**OPEN, "share": 0.1}, pins=[{"t0": t, "t1": t + 1, "layout": "face"}]
    )
    assert any(12 in a["sids"] for a in res.appearances)
    res = L.solve(
        words, sentences, pieces, [], runtime, FPS, {**OPEN, "share": 0.9}, pins=[{"t0": t, "t1": t + 1, "layout": "screen"}]
    )
    assert not any(12 in a["sids"] for a in res.appearances)


def test_section_cue_and_salience():
    sents = filler(30)
    words, sentences, pieces, runtime = take(sents)
    ch = [{"t": 0.0, "title": "Intro"}, {"t": sentences[15]["t0"] - 0.2, "title": "Setup"}]
    quiet = {**OPEN, "hook_s": 0, "outro_share": 0, "close_beat": False}
    res = L.solve(words, sentences, pieces, ch, runtime, FPS, {**quiet, "share": 0.15})
    assert any("'Setup'" in a["reason"] and ({14, 15} & set(a["sids"])) for a in res.appearances)
    sal = {22: {"score": 1.0, "reason": "punchline"}}
    res = L.solve(words, sentences, pieces, [], runtime, FPS, {**quiet, "share": 0.1}, salience=sal)
    assert any(22 in a["sids"] for a in res.appearances)


def test_cue_lists_are_overridable():
    sents = [*filler(10), ("Ich denke das ist der beste Weg.", 5.0), *filler(10)]
    cfg = {"share": 0.1, "hook_s": 0, "outro_share": 0, "close_beat": False, "opinion": ["ich denke"]}
    res, _ = run(sents, cfg)
    assert any(a["reason"].startswith("face for an opinion: 'Ich denke") for a in res.appearances)


def test_busy_screen_with_demo_speech_stays_on_screen():
    sents = filler(30)
    act = [(s, 0.2) for s in range(60, 90)]  # screen moving in take seconds 60-90
    res, _ = run([*sents[:12], ("Look at this part now.", 5.0), *sents[12:]], {"share": 0.5}, activity=act)
    busy = [u for u in res.units if any(c["cue"] == "busy" for c in u.cues)]
    assert busy


def test_deterministic():
    sents = [("Welcome to the show today.", 4.0), *filler(40)]
    a, _ = run(sents)
    b, _ = run(sents)
    assert a.timeline == b.timeline and [x["id"] for x in a.appearances] == [x["id"] for x in b.appearances]


@settings(max_examples=25, deadline=None)
@given(
    durs=st.lists(st.floats(min_value=0.8, max_value=9.0), min_size=3, max_size=40),
    share=st.floats(min_value=0.0, max_value=0.8),
)
def test_invariants(durs, share):
    sents = [("a word goes there now.", d) for d in durs]
    words, sentences, pieces, runtime = take(sents)
    res = L.solve(words, sentences, pieces, [], runtime, FPS, {"share": share, "min_s": 3, "max_s": 25, "first_beat_s": 0})
    total = round(runtime * FPS)
    assert res.timeline[0]["f0"] == 0 and res.timeline[-1]["f1"] == total
    for a, b in zip(res.timeline, res.timeline[1:]):
        assert a["f1"] == b["f0"]
    for a in res.appearances:
        assert 3 - 1e-6 <= (a["f1"] - a["f0"]) / FPS <= 25 + 1e-6


# ------------------------------------------------------------------------------------------------ share: exhaustive check
# max_screen_s is a soft rule that outranks the share band; out of reach here, so the band decides
TUTORIAL = {"share": 0.33, "first_beat_s": 0.0, "max_s": 20.0, "close_beat": False, "max_screen_s": 600.0}


def legal_shares(units, fps: float, c: dict, total: int) -> list[float]:
    """Every face share a whole-sentence plan can reach under the hard rules (exhaustive; small cases only)."""
    import itertools

    n = len(units)
    out = []
    for mask in itertools.product((0, 1), repeat=n):
        runs, k = [], 0
        while k < n:  # maximal runs of one layout
            m = k
            while m < n and mask[m] == mask[k]:
                m += 1
            runs.append((k, m, mask[k]))
            k = m
        ok = True
        for r, (i, j, face) in enumerate(runs):
            frames = units[j - 1].f1 - units[i].f0
            if face:
                ok &= L._frames_at_least(frames, c["min_s"], fps)
                ok &= L._frames_at_most(frames, c["max_s"], fps) and not any(u.forbidden for u in units[i:j])
            else:
                ok &= any(u.pinned for u in units[i:j]) is False
                if 0 < r < len(runs) - 1:
                    ok &= L._frames_at_least(frames, c["min_screen_s"], fps)
        if ok:
            out.append(sum(units[j - 1].f1 - units[i].f0 for i, j, f in runs if f) / total)
    return out


def test_codex_case_lands_in_band():
    durs = [2.02, 7.61, 7.65, 3.84, 2.01, 1.17, 1.75, 7.08, 7.94]
    words, sentences, pieces, runtime = take([("a word goes there now.", d) for d in durs])
    res = L.solve(words, sentences, pieces, [], runtime, FPS, TUTORIAL)
    assert abs(res.share - 0.33) <= 0.03 + 1e-9, res.share


def test_coarse_buckets_escape_a_multi_move_local_minimum():
    """The only pinned-hook plan in the band needs four flips from the coarse DP's preferred plan."""
    words, sentences, pieces, runtime = take([("a word goes there now.", d) for d in [8.0, 8.0, 8.0, 5.0, 8.0, 8.0]])
    old = L.BUCKETS
    L.BUCKETS = 200
    try:
        res = L.solve(words, sentences, pieces, [], runtime, FPS, {**TUTORIAL, "share": 0.5})
    finally:
        L.BUCKETS = old
    assert res.share == 0.527426


@settings(max_examples=60, deadline=None)
@given(
    durs=st.lists(st.floats(min_value=0.8, max_value=9.0), min_size=2, max_size=9),
    share=st.sampled_from([0.11, 0.2, 0.33, 0.5]),
)
def test_in_band_whenever_a_legal_plan_is(durs, share):
    words, sentences, pieces, runtime = take([("a word goes there now.", d) for d in durs])
    cfg = {**TUTORIAL, "share": share}
    res = L.solve(words, sentences, pieces, [], runtime, FPS, cfg)
    c = L.config(cfg)
    total = round(runtime * FPS)
    band = [s for s in legal_shares(res.units, FPS, c, total) if abs(s - share) <= c["share_band"] + 1e-9]
    if band:
        assert abs(res.share - share) <= c["share_band"] + 1e-9, (res.share, sorted(band))


def test_no_beat_says_why():
    """share > 0 and no beat placed: a warning names the rule that ruled the units out, with counts."""
    words, sentences, pieces, runtime = take(filler(8, 4.0))
    res = L.solve(
        words, sentences, pieces, [], runtime, FPS, {"share": 0.2}, blocked=[(0.0, runtime, "under a B-roll span (broll:1)")]
    )
    assert not res.appearances
    what = " ".join(w["what"] for w in res.warnings)
    assert "no face beat" in what and "8 sentence(s)" in what and "under a B-roll span: 8" in what, what
    res = L.solve([], [], pieces, [], runtime, FPS, {"share": 0.2})
    assert any("no face beat" in w["what"] and "no kept sentence" in w["what"] for w in res.warnings), res.warnings
    res = L.solve(words, sentences, pieces, [], runtime, FPS, {"share": 0.0})
    assert not any(w["what"].startswith(("no face beat (", "no face beat:")) for w in res.warnings)


def test_in_band_before_strong_cues():
    """The band comes first: a strong 18 s opener that alone overshoots 10 % +/- 3 % loses to a legal in-band plan."""
    sents = [("Welcome to the show, I think this matters.", 18.0), *filler(20, 5.35)]
    words, sentences, pieces, runtime = take(sents)
    # hook_s 0: no hard hook beat (with one, the face opens the video whatever the band says)
    cfg = {"share": 0.10, "first_beat_s": 0.0, "max_s": 20.0, "close_beat": False, "max_screen_s": 600.0, "hook_s": 0.0}
    res = L.solve(words, sentences, pieces, [], runtime, FPS, cfg)
    assert abs(res.share - 0.10) <= 0.03 + 1e-9, res.share


@settings(max_examples=150, deadline=None)
@given(
    durs=st.lists(st.floats(min_value=4.0, max_value=9.0), min_size=6, max_size=11),
    share=st.sampled_from([0.2, 0.33, 0.5]),
    buckets=st.sampled_from([200, 400]),  # g = 2-15 frames, as a 5-60 min video
)
def test_long_takes_in_band_with_coarse_buckets(durs, share, buckets):
    """Takes longer than the bucket count (face time rounded into buckets): still in band whenever a plan is."""
    old = L.BUCKETS
    L.BUCKETS = buckets
    try:
        words, sentences, pieces, runtime = take([("a word goes there now.", d) for d in durs])
        cfg = {**TUTORIAL, "share": share}
        res = L.solve(words, sentences, pieces, [], runtime, FPS, cfg)
    finally:
        L.BUCKETS = old
    c = L.config(cfg)
    total = round(runtime * FPS)
    assert total > buckets
    # each beat rounds to a bucket, so the bucket DP alone can miss an in-band plan; the repair finds it
    band = [s for s in legal_shares(res.units, FPS, c, total) if abs(s - share) <= c["share_band"] + 1e-9]
    if band:
        assert abs(res.share - share) <= c["share_band"] + 1e-9, (res.share, sorted(band))


def test_exact_face_frames_up_to_buckets():
    """Up to BUCKETS frames the face time is exact: a long take (2 min, 3600 frames) is solved frame for frame."""
    durs = [7.3, 11.9, 8.1, 13.7, 9.2, 12.4, 10.6, 14.1, 8.8, 9.9, 11.2]
    words, sentences, pieces, runtime = take([("a word goes there now.", d) for d in durs])
    total = round(runtime * FPS)
    assert 1500 < total <= L.BUCKETS
    for share in (0.2, 0.33, 0.45):
        res = L.solve(words, sentences, pieces, [], runtime, FPS, {**TUTORIAL, "share": share})
        c = L.config({**TUTORIAL, "share": share})
        band = [s for s in legal_shares(res.units, FPS, c, total) if abs(s - share) <= c["share_band"] + 1e-9]
        if band:
            assert abs(res.share - share) <= c["share_band"] + 1e-9, (share, res.share, sorted(band)[:3])


@settings(max_examples=1000, deadline=None)
@example(n=31, seed=319)
@given(n=st.integers(min_value=30, max_value=60), seed=st.integers(min_value=0, max_value=10_000))
def test_a_third_spreads_over_the_runtime(n, seed):
    """share 0.33 on a long take: no gap between beats over max_screen_s, and beats in the middle, not only the ends."""
    import random

    rnd = random.Random(seed)
    words, sentences, pieces, runtime = take([("a word goes there now.", rnd.uniform(2.5, 7.0)) for _ in range(n)])
    cfg = {"share": 0.33, "first_beat_s": 0.0, "max_s": 12.0, "max_screen_s": 40.0}
    res = L.solve(words, sentences, pieces, [], runtime, FPS, cfg)
    face = [(a["out0"], a["out1"]) for a in res.appearances]
    gaps = [b0 - a1 for (_, a1), (b0, _) in zip(face, face[1:])]
    assert all(g <= 40.0 + 1e-6 for g in gaps), gaps
    mid = [a for a in face if runtime / 3 <= (a[0] + a[1]) / 2 <= 2 * runtime / 3]
    assert len(mid) >= 1, face
    assert max(gaps) <= 3 * min(gaps) + 12.0, gaps  # roughly even, not piled at the ends


def _cue_face_time(res) -> float:  # noqa: ANN001
    """Cue value-seconds selected for the face, the first rank below the share band."""
    face = {sid for appearance in res.appearances for sid in appearance["sids"]}
    return round(sum(unit.value * (unit.f1 - unit.f0) / FPS for unit in res.units if unit.sid in face), 6)


def _layout_profile(name: str) -> dict:
    from rushes.profiles import load

    profile = load(name, hardware="cpu")
    return {key: profile.get(f"layout.{key}") for key in (*L.NUMBERS, "close_beat", "mode", *L.CUE_LISTS)}


def test_base_spacing_cannot_replace_opinion_and_address_cues():
    """Inherited spread 1 on a 7.4 min take preserves at least the quadratic solver's cue-weighted face time."""
    import random

    rnd = random.Random(1)
    sents = [
        (
            "I think you should choose this approach." if rnd.random() < 0.24 else "the alpha setting changes the output value.",
            rnd.uniform(3.2, 5.8) + 0.05,
        )
        for _ in range(90)
    ]
    words, sentences, pieces, runtime = take(sents)
    cfg = _layout_profile("talking-head")
    res = L.solve(words, sentences, pieces, [], runtime, FPS, cfg)
    assert round(runtime, 3) == 444.209 and cfg["spread"] == 1.0
    assert _cue_face_time(res) >= 43.476667  # quadratic objective


def test_tutorial_spacing_cannot_replace_opinion_and_address_cues():
    """Screen-tutorial spread 10 preserves at least the quadratic solver's cue-weighted face time."""
    import random

    rnd = random.Random(9)
    sents = [
        (
            "I think you should choose this approach." if rnd.random() < 0.22 else "the alpha setting changes the output value.",
            rnd.uniform(3.2, 5.8),
        )
        for _ in range(45)
    ]
    words, sentences, pieces, runtime = take(sents)
    cfg = _layout_profile("screen-tutorial")
    res = L.solve(words, sentences, pieces, [], runtime, FPS, cfg)
    assert cfg["spread"] == 10.0
    assert _cue_face_time(res) >= 51.226667  # quadratic objective


def test_point_15_cues_with_equal_733_frame_scores_use_spacing():
    """The reviewer's repro: float accumulation makes equal 0.15-value, 733-frame plans look unequal. Exact cue
    ranking must let the substantially better spacing plan win."""
    import numpy as np

    frames = [132, 211, 201, 190, 30, 186, 156, 115, 92, 216, 113, 210]
    bounds = np.array([0, *np.cumsum(frames)], np.int64)
    units = []
    for sid, (f0, f1) in enumerate(zip(bounds, bounds[1:])):
        units.append(
            L.Unit(
                sid,
                f0 / FPS,
                f1 / FPS,
                f0 / FPS,
                f1 / FPS,
                "you",
                ["you"],
                f0=int(f0),
                f1=int(f1),
                value=0.15,
                cue_int=150,
                pinned=sid in (0, 11),
            )
        )
    good_runs = [(0, 1), (4, 5), (6, 7), (8, 9), (10, 12)]
    bad_runs = [(0, 1), (2, 4), (11, 12)]
    floating_gain = np.concatenate([[0.0], np.cumsum(np.full(len(frames), 0.15) * np.diff(bounds / FPS))])
    assert sum(floating_gain[j] - floating_gain[i] for i, j in good_runs) == 3.6649999999999996
    assert sum(floating_gain[j] - floating_gain[i] for i, j in bad_runs) == 3.6650000000000005
    assert sum(units[i].cue_int * frames[i] for i in [0, 4, 6, 8, 10, 11]) == 150 * 733
    assert sum(units[i].cue_int * frames[i] for i in [0, 2, 3, 11]) == 150 * 733

    total = int(bounds[-1])
    cfg = L.config(
        {
            "share": 733 / total,
            "share_band": 0.0,
            "min_s": 1.0,
            "max_s": 20.0,
            "min_screen_s": 1.0,
            "target_gap_s": 10.0,
            "max_screen_s": 600.0,
            "spread": 1.0,
        }
    )
    plan = L._search(units, FPS, cfg, total)
    assert plan is not None
    assert [u.sid for i, j, lay in plan if lay == "face" for u in units[i:j]] == [0, 4, 6, 8, 10, 11]


def test_the_face_opens_the_video():
    """The proof take's shape: a 12.3 s opener, a no-face cutaway in the middle forcing a long screen stretch. The hook
    beat is held on the first sentence (alone: with the next one it would pass max_s) instead of moving to shorten
    the stretch."""
    durs = [12.28, 2.64, 6.77, 15.08, 20.99, 18.45, 5.37, 2.70, 0.93, 8.61, 7.14, 4.54, 3.20]
    words, sentences, pieces, runtime = take([("a word goes there now.", d) for d in durs])
    t3, t6 = sum(durs[:3]), sum(durs[:6])
    cfg = {"share": 0.33, "first_beat_s": 0.0, "max_s": 20.0, "target_gap_s": 20.0, "max_screen_s": 40.0}
    res = L.solve(words, sentences, pieces, [], runtime, FPS, cfg, blocked=[(t3, t6, "no face in the camera")])
    first = res.appearances[0]
    assert first["out0"] == 0.0, (first["out0"], first["out1"])
    # max_s too short for the first two sentences: the beat ends on the first one, it does not move
    res = L.solve(words, sentences, pieces, [], runtime, FPS, {**cfg, "max_s": 14.0}, blocked=[(t3, t6, "no face in the camera")])
    first = res.appearances[0]
    assert first["out0"] == 0.0 and first["f1"] == res.units[0].f1, (first["out0"], first["out1"])
    # no hook beat when the face may not open the video
    res = L.solve(words, sentences, pieces, [], runtime, FPS, {**cfg, "hook_s": 0.0}, blocked=[(0.0, 12.0, "x")])
    assert all(a["out0"] > 1.0 for a in res.appearances)


def legal_overruns(units, fps: float, c: dict, total: int) -> list[int]:
    """Every whole-sentence plan's frames of screen over max_screen_s (exhaustive; small cases only)."""
    import itertools

    n = len(units)
    B = [0] + [u.f1 for u in units[:-1]] + [total]
    out = []
    for mask in itertools.product((0, 1), repeat=n):
        runs, k = [], 0
        while k < n:
            m = k
            while m < n and mask[m] == mask[k]:
                m += 1
            runs.append((k, m, mask[k]))
            k = m
        ok, over = True, 0
        for r, (i, j, face) in enumerate(runs):
            frames = B[j] - B[i]
            if face:
                ok &= L._frames_at_least(frames, c["min_s"], fps)
                ok &= L._frames_at_most(frames, c["max_s"], fps) and not any(u.forbidden for u in units[i:j])
            else:
                ok &= not any(u.pinned for u in units[i:j])
                if 0 < r < len(runs) - 1:
                    ok &= L._frames_at_least(frames, c["min_screen_s"], fps)
                over += int(L._screen_overrun(frames, c["max_screen_s"], fps))
        if ok:
            out.append(over)
    return out


CUED = ["a word goes there now.", "I think this matters a lot.", "click here to see 42 of them.", "honestly you will love it."]


def test_coarse_share_never_displaces_the_exact_minimum_overrun():
    """Bucketed share is only a hint: exact overrun keeps the face/screen/face plan in this three-sentence take."""
    lengths = [133, 264, 233]
    words, sentences, pieces, runtime = take([("a word goes there now.", frames / FPS) for frames in lengths], pause=0.0)
    cfg = {
        "share": 0.5,
        "share_band": 0.08,
        "min_s": 1.0,
        "max_s": 9.0,
        "min_screen_s": 1.0,
        "max_screen_s": 3.0,
        "first_beat_s": 0.0,
        "hook_s": 0.0,
        "close_beat": False,
    }
    old = L.BUCKETS
    L.BUCKETS = 20
    try:
        res = L.solve(words, sentences, pieces, [], runtime, FPS, cfg)
    finally:
        L.BUCKETS = old

    assert [unit.f1 - unit.f0 for unit in res.units] == lengths
    assert [span["layout"] for span in res.timeline] == ["face", "screen", "face"]
    assert (
        sum(
            int(L._screen_overrun(span["f1"] - span["f0"], cfg["max_screen_s"], FPS))
            for span in res.timeline
            if span["layout"] == "screen"
        )
        == 174
    )


def test_rounded_screen_cap_keeps_the_all_screen_plan_in_band():
    """A 2.32 s cap rounds to 70 frames, so a 70-frame screen stretch has no overrun and must stay in-band."""
    lengths = [20, 30, 20]
    words, sentences, pieces, runtime = take([("a word goes there now.", frames / FPS) for frames in lengths], pause=0.0)
    cfg = {
        "share": 0.0,
        "share_band": 0.0,
        "first_beat_s": 0.0,
        "hook_s": 0.0,
        "close_beat": False,
        "max_screen_s": 2.32,
    }
    res = L.solve(words, sentences, pieces, [], runtime, FPS, cfg)

    assert [unit.f1 - unit.f0 for unit in res.units] == lengths
    assert [(span["layout"], span["f1"] - span["f0"]) for span in res.timeline] == [("screen", 70)]
    assert res.share == 0.0
    assert not res.notes
    assert not res.warnings


def test_zero_frame_minimum_screen_keeps_the_exact_share_edge():
    """A zero screen separator cannot justify pruning a beat that would merge into the preceding face span."""
    lengths = [175, 145, 157, 536]
    words, sentences, pieces, runtime = take([("a word goes there now.", frames / FPS) for frames in lengths], pause=0.0)
    cfg = {
        "share": 157 / sum(lengths),
        "share_band": 0.0,
        "min_s": 1.0,
        "max_s": 8.0,
        "min_screen_s": 0.0,
        "max_screen_s": 10.0,
        "first_beat_s": 0.0,
        "hook_s": 0.0,
        "close_beat": False,
    }
    blocked = [(sentences[0]["t0"] + 0.01, sentences[0]["t1"] - 0.01, "x")]
    res = L.solve(words, sentences, pieces, [], runtime, FPS, cfg, blocked=blocked)

    assert [unit.f1 - unit.f0 for unit in res.units] == lengths
    assert [(span["layout"], span["f1"] - span["f0"]) for span in res.timeline] == [
        ("screen", 320),
        ("face", 157),
        ("screen", 536),
    ]
    assert (
        sum(
            int(L._screen_overrun(span["f1"] - span["f0"], cfg["max_screen_s"], FPS))
            for span in res.timeline
            if span["layout"] == "screen"
        )
        == 256
    )


def test_coarse_global_band_search_keeps_the_minimum_unavoidable_overrun():
    """An in-band exact plan wins at the coarse search's minimum overrun even when that overrun is nonzero."""
    durs = [3, 7, 5, 3, 8, 9, 9, 10, 2, 5]
    words, sentences, pieces, runtime = take([("a word goes there now.", d) for d in durs])
    blocked = [(sentences[k]["t0"] + 0.05, sentences[k]["t1"] - 0.05, "x") for k in [3, 5, 6, 8]]
    cfg = {
        **TUTORIAL,
        "share": 0.3,
        "share_band": 0.03,
        "max_screen_s": 10.0,
        "min_screen_s": 2.0,
        "min_s": 2.0,
        "max_s": 10.0,
        "hook_s": 0.0,
    }
    old = L.BUCKETS
    L.BUCKETS = 30
    try:
        res = L.solve(words, sentences, pieces, [], runtime, FPS, cfg, blocked=blocked)
    finally:
        L.BUCKETS = old
    total = round(runtime * FPS)
    c = L.config(cfg)
    got = sum(int(L._screen_overrun(s["f1"] - s["f0"], c["max_screen_s"], FPS)) for s in res.timeline if s["layout"] == "screen")
    assert got == min(legal_overruns(res.units, FPS, c, total)) == 648
    assert abs(res.share - c["share"]) <= c["share_band"] + 1e-9, res.share


def exhaustive_plans(units, fps: float, c: dict, total: int) -> list[tuple[int, float, int, float, tuple[bool, ...]]]:
    """All four ordering ranks and the mask for every legal plan."""
    import itertools

    bounds = [0, *(unit.f1 for unit in units)]
    target = c["share"] * total
    lo, hi = (c["share"] - c["share_band"]) * total, (c["share"] + c["share_band"]) * total
    cue_values = [unit.cue_int * (unit.f1 - unit.f0) for unit in units]
    out = []
    for mask in itertools.product((False, True), repeat=len(units)):
        runs, i = [], 0
        while i < len(units):
            j = i + 1
            while j < len(units) and mask[j] == mask[i]:
                j += 1
            runs.append((i, j, mask[i]))
            i = j
        legal, overrun, face_frames, cue, spacing = True, 0, 0, 0, 0.0
        for r, (i, j, face) in enumerate(runs):
            frames = bounds[j] - bounds[i]
            duration = frames / fps
            if face:
                legal &= L._frames_at_least(frames, c["min_s"], fps)
                legal &= L._frames_at_most(frames, c["max_s"], fps)
                legal &= not any(unit.forbidden for unit in units[i:j])
                face_frames += frames
                cue += sum(cue_values[i:j])
                if c["max_s"] > 0:
                    spacing -= L.HOLD * (duration / c["max_s"]) ** 2 + L.SWITCH
            else:
                legal &= not any(unit.pinned for unit in units[i:j])
                legal &= r in (0, len(runs) - 1) or L._frames_at_least(frames, c["min_screen_s"], fps)
                overrun += int(L._screen_overrun(frames, c["max_screen_s"], fps))
                spacing -= L._gap_cost(duration, c) if r not in (0, len(runs) - 1) else 0.0
                spacing -= L.SWITCH
        if legal:
            off = max(0.0, lo - face_frames, face_frames - hi)
            spacing -= L.PULL * abs(face_frames - target) / fps
            out.append((overrun, off, cue, spacing, mask))
    return out


@st.composite
def exhaustive_layout_cases(draw):
    """Frame-native cases across every duration limit and review constraint."""
    n = draw(st.integers(min_value=1, max_value=9))
    lengths = draw(st.lists(st.integers(min_value=1, max_value=600), min_size=n, max_size=n))
    total = sum(lengths)

    def limit():
        unit = draw(st.sampled_from(lengths))
        return draw(
            st.sampled_from(
                [
                    0.0,
                    0.49 / FPS,
                    0.51 / FPS,
                    unit / FPS,
                    (unit + 0.49) / FPS,
                    (total + 6000) / FPS,
                ]
            )
        )

    statuses = draw(
        st.lists(
            st.sampled_from(["free", "blocked", "face_pin", "screen_pin"]),
            min_size=n,
            max_size=n,
        )
    )
    equal_cues = draw(st.booleans())
    if equal_cues:
        cue = draw(st.sampled_from([-1000, 0, 1000]))
        cues = [cue] * n
    else:
        cues = draw(st.lists(st.sampled_from([-1600, -750, 0, 150, 500, 1000]), min_size=n, max_size=n))
    share = draw(st.one_of(st.sampled_from([0.0, 0.2, 1 / 3, 0.5, 0.8, 1.0]), st.integers(0, total).map(lambda x: x / total)))
    return {
        "lengths": lengths,
        "statuses": statuses,
        "cues": cues,
        "share": share,
        "band": draw(st.sampled_from([0.0, 0.5 / total, 0.03, 0.08, 0.5])),
        "min_s": limit(),
        "max_s": limit(),
        "min_screen_s": limit(),
        "max_screen_s": limit(),
        "first_beat_s": limit(),
        "hook_s": limit(),
        "spread": draw(st.sampled_from([0.0, 1.0, 10.0, 100.0])),
        "buckets": draw(st.sampled_from([1, 2, 20, 4000])),
    }


def _assert_four_ranks(plan, plans, units):  # noqa: ANN001
    mask = tuple(any(i <= k < j and layout == "face" for i, j, layout in plan) for k in range(len(units)))
    best_overrun = min(candidate[0] for candidate in plans)
    best_off = min(candidate[1] for candidate in plans if candidate[0] == best_overrun)
    share_winners = [candidate for candidate in plans if candidate[0] == best_overrun and abs(candidate[1] - best_off) <= 1e-9]
    best_cue = max(candidate[2] for candidate in share_winners)
    best_spacing = max(candidate[3] for candidate in share_winners if candidate[2] == best_cue)
    got = next(candidate for candidate in plans if candidate[4] == mask)
    assert got[0] == best_overrun
    assert abs(got[1] - best_off) <= 1e-9
    assert got[2] == best_cue
    assert got[3] >= best_spacing - 1e-9


@settings(max_examples=800, deadline=None)
@given(case=exhaustive_layout_cases())
def test_exact_order_matches_every_legal_small_plan(case):
    """The unpruned reference and every enabled optimization match exhaustive frame-domain enumeration."""
    import numpy as np

    lengths = case["lengths"]
    words, sentences, pieces, runtime = take([("a word goes there now.", frames / FPS) for frames in lengths], pause=0.0)
    blocked = []
    pins = []
    for status, sentence in zip(case["statuses"], sentences):
        if status == "blocked":
            mid = (sentence["t0"] + sentence["t1"]) / 2
            blocked.append((mid - 0.001, mid + 0.001, "x"))
        elif status in ("face_pin", "screen_pin"):
            pins.append({"t0": sentence["t0"], "t1": sentence["t1"], "layout": status.removesuffix("_pin")})
    cfg = {
        "share": case["share"],
        "share_band": case["band"],
        "min_s": case["min_s"],
        "max_s": case["max_s"],
        "min_screen_s": case["min_screen_s"],
        "max_screen_s": case["max_screen_s"],
        "first_beat_s": case["first_beat_s"],
        "hook_s": case["hook_s"],
        "close_beat": False,
        "spread": case["spread"],
    }
    res = L.solve(words, sentences, pieces, [], runtime, FPS, cfg, blocked=blocked, pins=pins)
    assert [unit.f1 - unit.f0 for unit in res.units] == lengths
    for unit, cue in zip(res.units, case["cues"]):
        unit.cue_int = cue
    c = L.config(cfg)
    total = sum(lengths)
    fr = np.array([0, *np.cumsum(lengths)], np.int64)
    plans = exhaustive_plans(res.units, FPS, c, total)
    assert plans

    old = L.BUCKETS
    L.BUCKETS = case["buckets"]
    try:
        reference = L._band_plan(res.units, fr, c, FPS, total, total)
        hints = L._coarse_plans(res.units, FPS, c, total, limit=16)
        optimized = L._band_plan(res.units, fr, c, FPS, total, total, hints=hints, prune=True)
    finally:
        L.BUCKETS = old
    assert reference is not None and optimized is not None
    _assert_four_ranks(reference, plans, res.units)
    _assert_four_ranks(optimized, plans, res.units)


def test_exact_band_search_keeps_the_best_objective_per_state():
    """Equal-share fallback plans retain cue/spread scores instead of the first reachable predecessor."""
    durs = [9, 8, 9, 4, 9, 4, 8, 9]
    texts = [
        "honestly you will love it.",
        "a word goes there now.",
        "a word goes there now.",
        "I think this matters a lot.",
        "honestly you will love it.",
        "click here to see 42 of them.",
        "click here to see 42 of them.",
        "a word goes there now.",
    ]
    words, sentences, pieces, runtime = take(list(zip(texts, durs)))
    cfg = {
        **TUTORIAL,
        "share": 0.4,
        "min_s": 3.0,
        "max_s": 12.0,
        "min_screen_s": 2.0,
        "hook_s": 10.0,
        "spread": 10.0,
    }
    old = L.BUCKETS
    L.BUCKETS = 30
    try:
        res = L.solve(words, sentences, pieces, [], runtime, FPS, cfg)
    finally:
        L.BUCKETS = old
    assert res.share == 0.427215
    assert [a["sids"] for a in res.appearances] == [[0], [4], [6]]


def test_global_band_fallback_is_bounded_on_a_long_zero_band_take(monkeypatch):
    """The global repair itself stays bounded on a 200-sentence take and reconstructs its exact zero-band target."""
    import random
    import time

    import numpy as np

    rnd = random.Random(15)
    words, sentences, pieces, runtime = take([("a word goes there now.", rnd.uniform(3.5, 9.5)) for _ in range(200)])
    units = L.units_of(words, sentences, pieces)
    L.frame_units(units, pieces, runtime, FPS)
    total = round(runtime * FPS)
    fr = np.array([units[0].f0] + [u.f1 for u in units], np.int64)
    target_frames = sum(fr[k + 1] - fr[k] for k in range(2, len(units), 3))
    c = L.config(
        {
            **TUTORIAL,
            "share": target_frames / total,
            "share_band": 0.0,
            "max_s": 12.0,
            "min_screen_s": 2.0,
            "max_screen_s": 40.0,
            "hook_s": 0.0,
            "spread": 0.0,
        }
    )
    L.cue_units(units, c, runtime, [], FPS)
    called = 0
    band_plan = L._band_plan

    def counted(*args, **kwargs):
        nonlocal called
        called += 1
        return band_plan(*args, **kwargs)

    monkeypatch.setattr(L, "_band_plan", counted)
    started = time.perf_counter()
    plan = L._repair(units, fr, [(0, len(units), "screen")], c, FPS, total)
    elapsed = time.perf_counter() - started
    exact_frames = sum(fr[j] - fr[i] for i, j, lay in plan if lay == "face")
    assert called == 1
    assert exact_frames == target_frames
    assert elapsed < 5.0, elapsed


def test_exact_work_budget_stays_unpruned(monkeypatch):
    """An inexpensive frame-domain graph uses neither graph pruning nor quantized score hints."""
    import numpy as np

    n = 20
    lengths = [180] * n
    fr = np.array([0, *np.cumsum(lengths)], np.int64)
    units = [
        L.Unit(k, fr[k] / FPS, fr[k + 1] / FPS, fr[k] / FPS, fr[k + 1] / FPS, "x", ["x"], fr[k], fr[k + 1]) for k in range(n)
    ]
    seen = {}

    def band_plan(*args, **kwargs):
        seen.update(kwargs)
        return [(0, n, "screen")]

    monkeypatch.setattr(L, "_band_plan", band_plan)
    monkeypatch.setattr(L, "_coarse_plans", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("quantized")))
    cfg = L.config({"first_beat_s": 0.0})
    assert L._exact_work_estimate(units, fr, cfg, FPS) <= L.EXACT_WORK_BUDGET
    assert L._search(units, FPS, cfg, int(fr[-1])) == [(0, n, "screen")]
    assert seen["prune"] is False and seen["accept_hint"] is False and seen["hints"] == []


def test_reviewer_99_sentence_workload_uses_the_bounded_regime():
    """The 600.4 s cutoff-cliff workload is routed by estimated work and completes without mocking the solver."""
    import random
    import time

    import numpy as np

    n = 99
    rnd = random.Random(0)
    raw = [rnd.uniform(4.0, 8.0) for _ in range(n)]
    scale = (600.0 - 0.4 * (n - 1)) / sum(raw)
    words, sentences, pieces, runtime = take([(rnd.choice(CUED), duration * scale) for duration in raw])
    cfg = {
        "share": 0.33,
        "share_band": 0.03,
        "first_beat_s": 0.0,
        "hook_s": 0.0,
        "close_beat": False,
        "min_s": 3.0,
        "max_s": 20.0,
        "min_screen_s": 2.0,
        "target_gap_s": 20.0,
        "max_screen_s": 40.0,
    }
    units = L.units_of(words, sentences, pieces)
    L.frame_units(units, pieces, runtime, FPS)
    fr = np.array([units[0].f0, *(unit.f1 for unit in units)], np.int64)
    fr[0], fr[-1] = 0, round(runtime * FPS)
    estimate = L._exact_work_estimate(units, fr, L.config(cfg), FPS)
    assert abs(runtime - 600.4) < 1e-9
    assert estimate == 31_635_419 and estimate > L.EXACT_WORK_BUDGET

    started = time.process_time()
    result = L.solve(words, sentences, pieces, [], runtime, FPS, cfg)
    elapsed = time.process_time() - started
    assert elapsed < 5.0, elapsed
    assert result.share == 0.35976 and len(result.appearances) == 26


def test_repair_uses_the_rounded_screen_frame_limit():
    """A half-frame screen limit gives the exact fallback its full minimum-overrun allowance."""
    import numpy as np

    lengths = [642, 619, 81, 500, 700, 500, 700, 500, 700, 192]
    fr = np.array([0, *np.cumsum(lengths)], np.int64)
    units = [
        L.Unit(k, fr[k] / FPS, fr[k + 1] / FPS, fr[k] / FPS, fr[k + 1] / FPS, "x", ["x"], fr[k], fr[k + 1])
        for k in range(len(lengths))
    ]
    for k in (0, 3, 5, 7, 9):
        units[k].forbidden = "no face in the camera"
    total = int(fr[-1])
    assert total == 5134
    c = L.config(
        {
            "share": 0.5,
            "share_band": 0.03,
            "min_s": 1.0,
            "max_s": 24.0,
            "min_screen_s": 1.0,
            "max_screen_s": 21.35,
            "first_beat_s": 0.0,
            "hook_s": 0.0,
            "close_beat": False,
        }
    )
    plan = [
        (0, 1, "screen"),
        (1, 3, "face"),
        (3, 4, "screen"),
        (4, 5, "face"),
        (5, 6, "screen"),
        (6, 7, "face"),
        (7, 8, "screen"),
        (8, 9, "face"),
        (9, 10, "screen"),
    ]
    repaired = L._repair(units, fr, plan, c, FPS, total)

    face_frames = sum(int(fr[j] - fr[i]) for i, j, layout in repaired if layout == "face")
    screen_overrun = sum(
        int(L._screen_overrun(int(fr[j] - fr[i]), c["max_screen_s"], FPS)) for i, j, layout in repaired if layout == "screen"
    )
    assert face_frames == 2719
    assert screen_overrun == 2


def test_exact_fallback_keeps_a_feasible_zero_width_band():
    """A bucket winner beside the only feasible total must not displace that exact total on a typical take."""
    import random

    import numpy as np

    rnd = random.Random(40000)
    words, sentences, pieces, runtime = take([("a word goes there now.", rnd.uniform(2.8, 3.8)) for _ in range(40)])
    total = round(runtime * FPS)
    assert total == 4387
    target_frames = 1600
    cfg = {
        "share": target_frames / total,
        "share_band": 0.0,
        "first_beat_s": 0.0,
        "hook_s": 0.0,
        "close_beat": False,
        "min_s": 0.5,
        "max_s": 4.4,
        "min_screen_s": 0.5,
        "max_screen_s": 1000.0,
    }
    blocked = [
        (sentence["t0"] + 0.01, sentence["t1"] - 0.01, "no face in the camera") for k, sentence in enumerate(sentences) if k % 3
    ]
    res = L.solve(words, sentences, pieces, [], runtime, FPS, cfg, blocked=blocked)
    assert sum(a["f1"] - a["f0"] for a in res.appearances) == target_frames
    assert not res.warnings

    fr = np.array([res.units[0].f0] + [unit.f1 for unit in res.units], np.int64)
    plan = L._band_plan(res.units, fr, L.config(cfg), FPS, total, 0)
    assert plan is not None
    assert sum(fr[j] - fr[i] for i, j, lay in plan if lay == "face") == target_frames


def test_quantized_fallback_keeps_a_feasible_zero_width_band():
    """Structural reachability preserves an exact target after the score DP switches to quantized buckets."""
    import random

    import numpy as np

    rnd = random.Random(1)
    sents = [(rnd.choice(CUED), dur) for dur in [rnd.uniform(2.5, 3.8) for _ in range(120)]]
    words, sentences, pieces, runtime = take(sents)
    units = L.units_of(words, sentences, pieces)
    L.frame_units(units, pieces, runtime, FPS)
    fr = np.array([units[0].f0] + [unit.f1 for unit in units], np.int64)
    allowed = set(range(1, len(units), 3))
    chosen = [k for k in sorted(allowed) if rnd.random() < 0.55]
    target_frames = sum(int(fr[k + 1] - fr[k]) for k in chosen)
    total = round(runtime * FPS)
    assert (total, target_frames) == (12825, 2413)
    cfg = {
        "share": target_frames / total,
        "share_band": 0.0,
        "first_beat_s": 0.0,
        "hook_s": 0.0,
        "close_beat": False,
        "min_s": 0.5,
        "max_s": 5.0,
        "min_screen_s": 0.5,
        "max_screen_s": 3600.0,
    }
    blocked = [
        (sentence["t0"] + 0.05, sentence["t1"] - 0.05, "no face in the camera")
        for k, sentence in enumerate(sentences)
        if k not in allowed
    ]
    res = L.solve(words, sentences, pieces, [], runtime, FPS, cfg, blocked=blocked)
    assert sum(appearance["f1"] - appearance["f0"] for appearance in res.appearances) == target_frames
    assert not res.warnings


@settings(max_examples=200, deadline=None)
@given(
    sents=st.lists(st.tuples(st.sampled_from(CUED), st.floats(min_value=0.5, max_value=9.0)), min_size=3, max_size=11),
    blocked=st.lists(st.integers(min_value=0, max_value=10), max_size=4),
    max_screen=st.sampled_from([3.0, 4.0, 6.0, 10.0]),
    min_s=st.sampled_from([3.0, 6.0, 9.0]),
    spread=st.sampled_from([0.0, 1.0, 10.0, 100.0]),
    hook_s=st.sampled_from([0.0, 10.0]),
)
def test_least_screen_over_max_is_exact(sents, blocked, max_screen, min_s, spread, hook_s):
    """The first rank: no legal plan has less screen over max_screen_s than the result, whatever the cues and the
    spread weight pull towards (long forced stretches too)."""
    words, sentences, pieces, runtime = take(sents)
    block = [(sentences[k]["t0"] + 0.05, sentences[k]["t1"] - 0.05, "x") for k in sorted(set(blocked)) if k < len(sents)]
    cfg = {**TUTORIAL, "max_screen_s": max_screen, "min_screen_s": 2.0, "hook_s": hook_s, "min_s": min_s, "max_s": 10.0}
    cfg["spread"] = spread
    res = L.solve(words, sentences, pieces, [], runtime, FPS, cfg, blocked=block)
    c = L.config(cfg)
    total = round(runtime * FPS)
    got = sum(int(L._screen_overrun(s["f1"] - s["f0"], max_screen, FPS)) for s in res.timeline if s["layout"] == "screen")
    plans = legal_overruns(res.units, FPS, c, total)
    if plans:
        assert got <= min(plans), (got, min(plans))


def _hour(blocked=None):
    """CPU seconds and traced peak bytes of one solve of a 60 min, 1200-sentence take."""
    import random
    import time
    import tracemalloc

    rnd = random.Random(5)
    words, sentences, pieces, runtime = take([(rnd.choice(CUED), rnd.uniform(1.0, 4.6)) for _ in range(1200)])
    assert runtime > 3500
    cfg = {"share": 0.33, "first_beat_s": 0.0, "max_s": 20.0, "target_gap_s": 20.0, "max_screen_s": 40.0}
    block = blocked(runtime) if blocked else None
    t = time.process_time()
    res = L.solve(words, sentences, pieces, [], runtime, FPS, cfg, blocked=block)
    cpu = time.process_time() - t
    tracemalloc.start()  # a second run for the memory (tracing slows numpy down several times)
    try:
        L.solve(words, sentences, pieces, [], runtime, FPS, cfg, blocked=block)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return res, cpu, peak


def test_an_hour_solves_in_seconds():
    """60 min, 1200 sentences: under 10 s of CPU and 200 MiB."""
    res, cpu, peak = _hour()
    assert res.appearances
    assert cpu < 10.0, cpu
    assert peak < 200 * 2**20, peak / 2**20


def test_an_hour_with_no_face_solves_in_seconds():
    """No face anywhere for an hour: the screen throughout, fast, with the notice."""
    res, cpu, peak = _hour(lambda rt: [(0.0, rt, "no face in the camera")])
    assert not res.appearances and any("no face beat" in w["what"] for w in res.warnings)
    assert cpu < 10.0, cpu
    assert peak < 200 * 2**20, peak / 2**20


def test_an_hour_with_sparse_faces_solves_in_seconds():
    """The face only in a 30 s island every 10 min: beats only there, fast."""

    def islands(rt):  # blocked everywhere but [600k + 300, 600k + 330)
        out, t = [], 0.0
        while t < rt:
            out.append((t, min(rt, t + 300.0), "no face in the camera"))
            out.append((t + 330.0, min(rt, t + 600.0), "no face in the camera"))
            t += 600.0
        return out

    res, cpu, peak = _hour(islands)
    assert res.appearances
    assert all(any(t + 299 <= a["out0"] and a["out1"] <= t + 331 for t in range(0, 3600, 600)) for a in res.appearances)
    assert cpu < 10.0, cpu
    assert peak < 200 * 2**20, peak / 2**20


def test_the_reference_default_stays_sparse():
    """Base defaults (11 % +/- 3, first beat after 45 s, spread 1) on a 10 min take: no early beat, share in band."""
    import random

    from rushes.profiles import load

    base = load("talking-head", hardware="cpu")
    cfg = {k.split(".", 1)[1]: base.get(k) for k in [f"layout.{x}" for x in L.NUMBERS + ("close_beat", "mode")]}
    assert cfg["share"] == 0.11 and cfg["first_beat_s"] == 45.0 and cfg["spread"] == 1.0
    rnd = random.Random(3)
    words, sentences, pieces, runtime = take([(rnd.choice(CUED), rnd.uniform(2.0, 8.0)) for _ in range(120)])
    assert 540 < runtime < 720
    res = L.solve(words, sentences, pieces, [], runtime, FPS, cfg)
    assert res.appearances and res.appearances[0]["out0"] >= 45.0 - 1e-6, res.appearances[0]["out0"]
    assert 0.08 - 1e-9 <= res.share <= 0.14 + 1e-9, res.share


def test_hook_pinned_after_a_long_lead_in():
    """A kept lead-in puts the first sentence after hook_s: it is still the hook beat (hook_s does not gate the pin)."""
    words, sentences, pieces, runtime = take(filler(10, 4.5))
    shift = 12.0  # the first word at 12 s, as after a retained lead-in
    for x in (*words, *sentences):
        x["t0"] += shift
        x["t1"] += shift
    pieces = frame_pieces([(0.0, runtime + shift)], FPS)
    runtime = pieces[-1].out1
    cfg = {"share": 0.2, "first_beat_s": 0.0, "max_s": 20.0, "hook_s": 10.0}
    res = L.solve(words, sentences, pieces, [], runtime, FPS, cfg)
    assert res.appearances and res.appearances[0]["sids"][0] == res.units[0].sid, [a["out0"] for a in res.appearances]


def test_a_stronger_spread_strictly_evens_an_equal_cue_fixture():
    """Spread 10 never enlarges the largest gap and strictly improves at least one equal-cue fixture."""
    import random

    largest = []
    for seed in range(4):
        rnd = random.Random(seed)
        words, sentences, pieces, runtime = take([("a word goes there now.", rnd.uniform(2.0, 8.0)) for _ in range(16)])
        cfg = {
            "share": 0.25,
            "share_band": 0.03,
            "first_beat_s": 0.0,
            "hook_s": 10.0,
            "close_beat": False,
            "outro_share": 0.0,
            "min_s": 3.0,
            "max_s": 8.0,
            "min_screen_s": 2.0,
            "target_gap_s": 20.0,
            "max_screen_s": 1000.0,
        }
        blocked = [(sentences[-1]["t0"] + 0.01, sentences[-1]["t1"] - 0.01, "x")]
        big = []
        cue_scores = []
        for spread in (1.0, 10.0):
            res = L.solve(words, sentences, pieces, [], runtime, FPS, {**cfg, "spread": spread}, blocked=blocked)
            aps = res.appearances
            assert aps[0]["out0"] == 0.0 and abs(res.share - 0.25) <= 0.03 + 1e-9
            face = {sid for appearance in aps for sid in appearance["sids"]}
            cue_scores.append(sum(u.cue_int * (u.f1 - u.f0) for u in res.units if u.sid in face))
            big.append(max(b["out0"] - a["out1"] for a, b in zip(aps, aps[1:])))
        assert cue_scores[0] == cue_scores[1], (seed, cue_scores)
        assert big[1] <= big[0] + 1e-6, (seed, big)
        largest.append(big)
    assert any(stronger < base - 1e-6 for base, stronger in largest), largest
