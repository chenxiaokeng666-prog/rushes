from hypothesis import given, settings
from hypothesis import strategies as st

from rushes.captions_place import cue_box, place_cues

W, H = 1920, 1080
CFG = {
    "place": "auto",
    "position": 0.915,
    "candidates": [0.82, 0.70, 0.16],
    "busy": 0.06,
    "halo_above": 150,
    "size": 0.045,
    "max_chars": 32,
    "lines": 1,
}


def cue(t0=1.0, t1=2.0, text="A readable caption line"):
    return {"t0": t0, "t1": t1, "text": text}


def overlay(box, out0=0.0, out1=10.0, id="gfx-1"):
    x, y, w, h = box
    return {"id": id, "owner": "graphics", "out0": out0, "out1": out1, "box": {"x": x, "y": y, "w": w, "h": h}, "z": 1}


def face(box, t0=0.0, t1=10.0, step=0.5):
    n = int((t1 - t0) / step) + 1
    return {"samples": [{"t": t0 + i * step, "box": list(box)} for i in range(n)]}


def inter(a, b):
    return max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])) * max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))


def test_default_position_when_clear():
    [c] = place_cues([cue()], {"samples": []}, [], None, CFG, W, H)
    assert c["baseline"] == CFG["position"]
    assert c["style"] == "plain"
    assert not c.get("warning")


def test_cue_moves_up_when_face_below():
    f = face((0.4, 0.80, 0.2, 0.2))  # a face low in the frame, under the default caption
    [c] = place_cues([cue()], f, [], None, CFG, W, H)
    assert c["baseline"] < CFG["position"]
    assert inter(c["box"], (0.4, 0.80, 0.2, 0.2)) == 0


def test_cue_avoids_registered_overlay():
    ov = overlay((0.25, 0.78, 0.5, 0.22))  # covers the default and the first alternative
    [c] = place_cues([cue()], {"samples": []}, [ov], None, CFG, W, H)
    assert c["baseline"] != CFG["position"]
    assert inter(c["box"], (0.25, 0.78, 0.5, 0.22)) == 0
    assert not c.get("warning")


def test_overlay_outside_cue_window_is_ignored():
    ov = overlay((0.25, 0.78, 0.5, 0.22), out0=5.0, out1=8.0)
    [c] = place_cues([cue()], {"samples": []}, [ov], None, CFG, W, H)
    assert c["baseline"] == CFG["position"]


def test_bright_background_uses_halo():
    [c] = place_cues([cue()], {"samples": []}, [], lambda t0, t1, box: {"busy": 0.0, "luma": 200.0}, CFG, W, H)
    assert c["style"] == "halo"
    [d] = place_cues([cue()], {"samples": []}, [], lambda t0, t1, box: {"busy": 0.0, "luma": 90.0}, CFG, W, H)
    assert d["style"] == "plain"


def test_busy_ui_lifts_caption_unless_a_face_is_on_screen():
    def act(t0, t1, box):
        return {"busy": 0.2 if box[1] > 0.75 else 0.0, "luma": 80.0}

    [c] = place_cues([cue()], {"samples": []}, [], act, CFG, W, H)
    assert c["baseline"] == 0.82 or c["box"][1] < 0.75
    [d] = place_cues([cue()], face((0.4, 0.2, 0.2, 0.3)), [], act, CFG, W, H)
    assert d["baseline"] == CFG["position"]  # a camera view: the busy-UI rule is for screen content only


def test_no_clear_candidate_picks_least_overlap_and_warns():
    ovs = [overlay((0.0, 0.0, 1.0, 1.0)), overlay((0.4, 0.8, 0.2, 0.2), id="gfx-2")]
    [c] = place_cues([cue()], {"samples": []}, ovs, None, CFG, W, H)
    assert c["warning"]
    assert "overlap" in c["warning"]


def test_place_off_keeps_the_fixed_position():
    ov = overlay((0.25, 0.78, 0.5, 0.22))
    [c] = place_cues([cue()], {"samples": []}, [ov], None, CFG | {"place": "off"}, W, H)
    assert c["baseline"] == CFG["position"]


_box = st.builds(
    lambda x, y, w, h: (x, y, min(w, 1 - x), min(h, 1 - y)),
    st.floats(0, 0.9),
    st.floats(0, 0.9),
    st.floats(0.05, 0.6),
    st.floats(0.05, 0.6),
)


@settings(max_examples=200, deadline=None)
@given(
    boxes=st.lists(st.tuples(_box, st.floats(0, 5), st.floats(0.5, 5)), max_size=4),
    t0=st.floats(0, 5),
    dur=st.floats(0.3, 3),
    text=st.text(alphabet="abcdefg ", min_size=3, max_size=40),
)
def test_placed_cues_never_overlap_overlay_boxes(boxes, t0, dur, text):
    ovs = [overlay(b, a, a + d, id=f"o{i}") for i, (b, a, d) in enumerate(boxes) if min(b[2], b[3]) > 1e-6]
    c0 = {"t0": t0, "t1": t0 + dur, "text": text}
    [c] = place_cues([c0], {"samples": []}, ovs, None, CFG, W, H)
    live = [o["box"] for o in ovs if o["out0"] < c0["t1"] and c0["t0"] < o["out1"]]
    live = [(b["x"], b["y"], b["w"], b["h"]) for b in live]
    clear_exists = any(
        all(inter(cue_box(c0, base, CFG, W, H), b) <= 1e-12 for b in live) for base in [CFG["position"], *CFG["candidates"]]
    )
    hit = sum(inter(c["box"], b) for b in live)
    if clear_exists:
        assert hit <= 1e-12 and not c.get("warning")
    else:
        assert c["warning"]


# ------------------------------------------------------------------------------------------------ the stage
import json  # noqa: E402

import pytest  # noqa: E402

from rushes.artifacts import write_artifact  # noqa: E402

from .conftest import has_ffmpeg  # noqa: E402


@pytest.mark.e2e
@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_stage_places_around_a_registered_overlay(sample_run):
    from rushes.pipeline import Ctx, run
    from rushes.profiles import load

    out, take = sample_run.out, sample_run.take
    prof = load("talking-head", hardware="cpu", overrides=["render.width=640", "render.height=360"])
    base = json.loads((out / "work" / "captions.json").read_text())["placement"]
    assert base["mode"] == "auto" and base["warnings"] == []
    edl = json.loads((out / "work" / "edl.json").read_text())
    ov = {
        "id": "fake-1",
        "kind": "graphic",
        "owner": "fake",
        "out0": 0.0,
        "out1": float(edl["runtime"]),
        "box": {"x": 0.0, "y": 0.7, "w": 1.0, "h": 0.3},
        "clip": None,
        "z": 1,
    }
    (out / "work" / "overlays").mkdir(exist_ok=True)
    write_artifact(out / "work" / "overlays" / "fake.json", "overlays", {"owner": "fake", "overlays": [ov]})
    assert run(Ctx(take=take, outdir=out, profile=prof), only=["captions"])
    pl = json.loads((out / "work" / "captions.json").read_text())["placement"]
    assert pl["cues"] and pl["lifted"] == len(pl["cues"])
    assert all(c["box"][1] + c["box"][3] <= 0.7 + 1e-9 for c in pl["cues"])
    ass = (out / "work" / "captions.ass").read_text()
    ys = {int(x.split(")")[0].split(",")[1]) for x in ass.split("\\pos(")[1:]}
    assert max(ys) < 0.7 * 360


def test_vertical_platform_safe_zone_clamps_position_and_candidates(tmp_path):
    from rushes.pipeline import Ctx
    from rushes.profiles import load
    from rushes.stages.captions import caption_cfg

    prof = load("short-vertical", hardware="cpu")
    ctx = Ctx(take=tmp_path, outdir=tmp_path / "o", profile=prof)
    C = caption_cfg(ctx, 1080, 1920)["captions"]
    limit = 1 - 300 / 1920
    assert C["position"] <= limit + 1e-9
    assert C["candidates"] and all(c <= limit + 1e-9 for c in C["candidates"])
    [c] = place_cues([cue()], {"samples": []}, [], None, C, 1080, 1920)
    assert c["baseline"] <= limit + 1e-9


def test_width_estimate_has_a_margin_and_missing_probe_is_recorded():
    b = cue_box(cue(text="x" * 20), 0.9, CFG, W, H)
    assert b[2] >= 20 * 0.045 * 0.58 * 1.08 * H / W - 1e-6
    [c] = place_cues([cue()], {"samples": []}, [], None, CFG, W, H)
    assert c["luma"] is None  # no picture probe: the stage counts these as no_luma_probe


@pytest.mark.parametrize("W,H", [(1920, 1080), (3840, 2160)])
@pytest.mark.parametrize(
    "mode,extent",
    [
        ({"outline": 0.05, "shadow": 0.06, "box": 0.0}, 0.35),
        ({"outline": 0.05, "shadow": 0.06, "box": 0.0, "font": "Brand Sans"}, 0.35),
        ({"outline": 0.05, "shadow": 0.06, "box": 0.7}, 0.22),
    ],
)
def test_cue_box_includes_plain_halo_and_box_effect_extents(W, H, mode, extent):
    """The recorded placement/QA box encloses the largest effect that libass can render: plain outline/shadow,
    the optional halo, or BorderStyle 3 padding. Pixel padding scales at 1080p and 4K, including a brand font."""
    cfg = CFG | mode
    b = cue_box(cue(text="MMMM"), 0.8, cfg, W, H)
    fs = cfg["size"]
    core_w = 4 * fs * 0.58 * 1.08 * H / W
    core_top, core_bottom = 0.8 - fs, 0.8 + fs * 0.22
    pad_x = ((b[2] - core_w) / 2) * W
    pad_top = (core_top - b[1]) * H
    pad_bottom = (b[1] + b[3] - core_bottom) * H
    expected = extent * fs * H
    assert pad_x >= expected - 1.1
    assert pad_top >= expected - 1.1
    assert pad_bottom >= expected - 1.1


def test_an_overlay_hit_ranks_strictly_above_a_face_hit_at_a_broll_span_edge():
    """A cue straddling a B-roll span's start: the speaker's card (an overlay, a qa gate) appears at 3.84 s, the
    A-roll face still shows through the crossfade. Every position touches something; the cue must take the one clear
    of the card even when it covers more face than the bottom ones cover card."""
    card = overlay((0.72, 0.54, 0.28, 0.46), out0=3.84, out1=13.88, id="cam-b0000")
    f = face((0.25, 0.05, 0.5, 0.6), t0=3.0, t1=4.2, step=0.1)  # the A-roll face, in the crossfade
    c0 = cue(3.6, 4.2, "a caption line of thirty-two char")
    from rushes.captions_place import cue_box

    assert inter(cue_box(c0, 0.915, CFG, W, H), (0.72, 0.54, 0.28, 0.46)) > 0  # the default position touches the card
    [c] = place_cues([c0], f, [card], None, CFG, W, H)
    assert inter(c["box"], (0.72, 0.54, 0.28, 0.46)) == 0, c
    assert c["baseline"] == 0.16


# ---- #47: over a B-roll span the caption keeps the bottom lane (the picture is the content)
CARD = (0.70, 0.55, 0.27, 0.45)  # the speaker's cut-out card, bottom right, reaching into the caption lane
SPAN = [(3.84, 13.88)]


def test_a_cue_over_a_broll_span_keeps_the_bottom_baseline_and_shifts_clear_of_the_card():
    c0 = cue(5.0, 6.0, "a caption line of thirty-two char")
    assert inter(cue_box(c0, 0.915, CFG, W, H), CARD) > 0  # centred, it would touch the card
    [free] = place_cues([c0], {"samples": []}, [overlay(CARD, 3.84, 13.88, "cam-b0000")], None, CFG, W, H)
    assert free["baseline"] != CFG["position"]  # off a span the old rule lifts it (here: mid-frame or top)
    [c] = place_cues([c0], {"samples": []}, [overlay(CARD, 3.84, 13.88, "cam-b0000")], None, CFG, W, H, pinned=SPAN)
    assert c["baseline"] == CFG["position"]
    assert inter(c["box"], CARD) == 0
    assert c["cx"] < 0.5  # moved left, away from the card
    assert c["box"][0] >= 0.05 - 1e-9  # inside the side margin
    assert not c.get("warning")


def test_a_cue_over_a_span_stays_centred_when_the_lane_is_clear():
    [c] = place_cues([cue(5.0, 6.0)], {"samples": []}, [], None, CFG, W, H, pinned=SPAN)
    assert c["baseline"] == CFG["position"] and c["cx"] == 0.5


def test_a_busy_map_does_not_lift_a_cue_over_a_span():
    busy = lambda t0, t1, box: {"busy": 0.5, "luma": 90.0}  # noqa: E731  (a data map is busy everywhere)
    [c] = place_cues([cue(5.0, 6.0)], {"samples": []}, [], busy, CFG, W, H, pinned=SPAN)
    assert c["baseline"] == CFG["position"]


def test_a_cue_too_wide_to_shift_is_narrowed_onto_more_rows_at_the_bottom():
    wide = (0.08, 0.80, 0.30, 0.20)  # a card on the left too: no shift clears both
    c0 = cue(5.0, 6.0, "a caption line of thirty-two char")
    ovs = [overlay(CARD, 3.84, 13.88, "cam-b0000"), overlay(wide, 3.84, 13.88, "gfx-1")]
    words = c0["text"].split()

    def rewrap(i, m):
        rows, cur = [], ""
        for w in words:
            if cur and len(cur) + 1 + len(w) > m:
                rows.append(cur)
                cur = w
            else:
                cur = f"{cur} {w}".strip()
        return rows + [cur]

    [c] = place_cues([c0], {"samples": []}, ovs, None, CFG, W, H, pinned=SPAN, rewrap=rewrap)
    assert c["baseline"] == CFG["position"]
    assert c.get("wrap") and c["wrap"] < 32
    assert all(inter(c["box"], b) == 0 for b in (CARD, wide)), c
    assert len(c["lines"]) == 2


def test_a_cue_over_a_span_never_leaves_the_bottom_even_when_nothing_is_clear():
    full = (0.0, 0.80, 1.0, 0.20)  # a lower band across the frame
    [c] = place_cues([cue(5.0, 6.0)], {"samples": []}, [overlay(full, 3.84, 13.88)], None, CFG, W, H, pinned=SPAN)
    assert c["baseline"] == CFG["position"]
    assert "B-roll" in c["warning"]


def test_a_cue_off_the_span_is_placed_as_before():
    c0 = cue(20.0, 21.0, "a caption line of thirty-two char")
    ov = overlay((0.25, 0.78, 0.5, 0.22), 0.0, 30.0)
    [a] = place_cues([c0], {"samples": []}, [ov], None, CFG, W, H)
    [b] = place_cues([c0], {"samples": []}, [ov], None, CFG, W, H, pinned=SPAN)
    assert a["baseline"] == b["baseline"] != CFG["position"]


def test_a_pinned_cue_also_keeps_clear_of_the_face_in_a_crossfade():
    """At a span's entry the A-roll face still shows through the fade: a bottom cue steps clear of it too."""
    f = face((0.40, 0.80, 0.12, 0.20), t0=3.6, t1=4.4, step=0.1)  # a low face, under the centred cue
    c0 = cue(3.8, 4.4, "a caption line of thirty-two char")
    words = c0["text"].split()

    def rewrap(i, m):
        rows, cur = [], ""
        for w in words:
            if cur and len(cur) + 1 + len(w) > m:
                rows.append(cur)
                cur = w
            else:
                cur = f"{cur} {w}".strip()
        return rows + [cur]

    ov = [overlay(CARD, 3.84, 13.88, "cam-b0000")]
    [c] = place_cues([c0], f, ov, None, CFG, W, H, pinned=SPAN, rewrap=rewrap)
    assert c["baseline"] == CFG["position"]
    assert inter(c["box"], CARD) == 0 and inter(c["box"], (0.39, 0.79, 0.14, 0.22)) == 0, c
    assert not c.get("warning")


def test_a_pinned_cue_ranks_the_overlay_above_the_face():
    f = face((0.0, 0.70, 0.70, 0.30), t0=3.6, t1=4.4, step=0.1)  # a face across the left and middle
    c0 = cue(3.8, 4.4, "a caption line of thirty-two char")
    [c] = place_cues([c0], f, [overlay(CARD, 3.84, 13.88, "cam-b0000")], None, CFG, W, H, pinned=SPAN)
    assert c["baseline"] == CFG["position"] and inter(c["box"], CARD) == 0
    assert "face" in c["warning"]
