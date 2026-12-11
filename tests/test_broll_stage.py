"""B-roll inserts end to end on synthetic media: ingest roles, the stage, the render, moves/bokeh/camoverlay under spans."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ffmpeg_only = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def _ff(*args) -> None:  # noqa: ANN002
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True, capture_output=True)


def _aroll(path: Path, seconds: float, size: str = "320x180", colour: str = "blue") -> Path:
    _ff("-f", "lavfi", "-i", f"color=c={colour}:s={size}:r=30:d={seconds}", "-f", "lavfi", "-i",
        f"sine=frequency=300:duration={seconds}", "-shortest", "-c:v", "libx264", "-preset", "ultrafast",
        "-pix_fmt", "yuv420p", "-c:a", "aac", path)  # fmt: skip
    return path


def _screen(path: Path, seconds: float, size: str = "320x180", colour: str = "red", audio: bool = False, busy=False) -> Path:  # noqa: ANN001
    src = f"testsrc2=s={size}:r=30:d={seconds},noise=alls=40:allf=t" if busy else f"color=c={colour}:s={size}:r=30:d={seconds}"
    args = ["-f", "lavfi", "-i", src]
    if audio:
        args += ["-f", "lavfi", "-i", f"sine=frequency=900:duration={seconds}", "-shortest", "-c:a", "aac"]
    _ff(*args, "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", path)
    return path


INS = {"gis": {"file": "screen-map*", "phrases": ["warming"], "min_s": 2.0, "max_s": 3.0}}


@ffmpeg_only
@pytest.mark.parametrize("main_glob", ["", "cam*"])
def test_ingest_keeps_a_short_silent_screen_out_of_main_and_records_it(tmp_path, main_glob):
    from rushes.artifacts import read_artifact
    from rushes.pipeline import Ctx
    from rushes.profiles import load
    from rushes.stages.ingest import ingest

    take = tmp_path / "take"
    take.mkdir()
    _aroll(take / "cam.mp4", 6.0, "160x90")
    _screen(take / "screen-map.mp4", 2.0, "640x360", busy=True)  # larger file than the A-roll, no audio: today's "main"
    _screen(take / "screen-extra.mp4", 1.0, "160x90", audio=True)
    sets = {"broll.inserts": {**INS, "other": {"file": "screen-extra*", "phrases": ["x"]}}}
    if main_glob:
        sets["ingest.main"] = main_glob
    prof = load("talking-head", hardware="cpu")
    prof.values.update(sets)
    ctx = Ctx(take=take, outdir=tmp_path / "run", profile=prof)
    ctx.stage = "ingest"
    ingest(ctx)
    ing = read_artifact(ctx.w("ingest.json"), "ingest")
    assert ing["main"].endswith("cam.mp4") and ing["cam"] is None
    b = ing["broll"]["gis"]
    assert b["file"].endswith("screen-map.mp4") and not b["has_audio"] and b["width"] == 640
    assert abs(b["duration"] - 2.0) < 0.1 and abs(b["fps"] - 30) < 0.01
    assert ing["broll"]["other"]["has_audio"] and ing["broll"]["other"]["muted"]


@ffmpeg_only
def test_without_broll_the_screen_still_fails_as_main(tmp_path):
    """Today's behaviour the inserts fix: the larger silent screen becomes main and ingest stops for lack of audio."""
    from rushes.pipeline import Ctx, StageFailed
    from rushes.profiles import load
    from rushes.stages.ingest import ingest

    take = tmp_path / "take"
    take.mkdir()
    _aroll(take / "cam.mp4", 3.0, "160x90")
    _screen(take / "screen-map.mp4", 2.0, "640x360", busy=True)
    ctx = Ctx(take=take, outdir=tmp_path / "run", profile=load("talking-head", hardware="cpu"))
    ctx.stage = "ingest"
    with pytest.raises(StageFailed, match="no audio stream"):
        ingest(ctx)


def test_ingest_key_ignores_broll_while_it_is_off():
    from rushes.stages.ingest import _key_values

    base = {"ingest.main": "", "broll.enabled": True, "broll.inserts": {}}
    assert _key_values(None, base) == {"ingest.main": ""}
    assert _key_values(None, base | {"broll.enabled": False, "broll.inserts": INS}) == {"ingest.main": ""}
    assert _key_values(None, base | {"broll.inserts": INS})["broll.inserts"] == INS


# ------------------------------------------------------------------------------------------------- end to end
W_, H_ = 320, 180


def _take(tmp_path: Path, *, overrun: str = "hold", layout: str = "screen", playback: str = "restart", extra: str = "") -> Path:  # noqa: E501
    """A 10 s blue A-roll with a voice, a 2 s red screen B-roll, words every 0.4 s ("warming" at 3.0 s), a profile."""
    import json

    take = tmp_path / "take"
    take.mkdir()
    _aroll(take / "cam.mp4", 10.0)
    _screen(take / "screen-map.mp4", 2.0, "640x360", colour="red")
    words = [
        {"w": "warming" if k == 7 else f"w{k}", "t0": round(0.2 + k * 0.4, 3), "t1": round(0.5 + k * 0.4, 3)} for k in range(24)
    ]
    (take / "transcript.json").write_text(json.dumps({"words": words}))
    (tmp_path / "br.toml").write_text(
        f"""extends = "talking-head"
[ingest]
main = "cam*"
[render]
width = {W_}
height = {H_}
[cut]
fillers = "keep"
false_starts = "keep"
[moves]
style = "off"
[qa]
warn_only = ["pause_floor", "crest", "limiter"]  # a sine is no voice
[broll]
transition_s = 0.2
[broll.inserts.map]
kind = "footage"
file = "screen-map*"
phrases = ["warming"]
min_s = 2.0
max_s = 3.0
overrun = "{overrun}"
layout = "{layout}"
playback = "{playback}"
{extra}"""
    )
    return take


def _run(tmp_path: Path, take: Path, *sets: str) -> Path:
    from rushes.cli import main

    out = tmp_path / "out"
    args = ["run", str(take), "--profile", str(tmp_path / "br.toml"), "--hardware", "cpu", "--out", str(out)]
    for s in (
        "cut.lead_in=0",
        "cut.tail=0",
        "qa.min_lead_s=0",
        "qa.min_tail_s=0",
        *sets,
    ):  # frames are indexed on the edit: no held first picture, no fades
        args += ["--set", s]
    assert main([*args, "--to", "render"]) == 0
    return out


def _frames(path: Path) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H_, W_, 3).astype(float)


def _is(colour: str, f: np.ndarray) -> bool:
    m = f[20:-20, 20:-20].reshape(-1, 3).mean(0)
    return {"red": m[0] > 200 and m[2] < 50, "blue": m[2] > 200 and m[0] < 50}[colour]


@ffmpeg_only
def test_render_places_the_broll_frame_exact_and_holds_the_last_frame(tmp_path):
    from rushes.artifacts import read_artifact

    out = _run(tmp_path, _take(tmp_path))
    doc = read_artifact(out / "work" / "broll.json", "broll")
    assert len(doc["spans"]) == 1
    sp = doc["spans"][0]
    assert sp["id"].startswith("broll:") and sp["f1"] - sp["f0"] == 90  # 3 s at 30 fps (max_s)
    assert sp["overrun_frames"] == 30  # a 2 s clip over a 3 s span: the last second holds
    fr = _frames(out / "out" / "master.mp4")
    fade = round(0.2 * 30)
    lead = int(read_artifact(out / "out" / "master.json", "master").get("intro_frames") or 0)  # a held first picture
    f0, f1 = sp["f0"] + lead, sp["f1"] + lead
    assert all(_is("blue", fr[k]) for k in (0, f0 - 2, f0 - 1, f1, f1 + 1, len(fr) - 1))  # the A-roll outside
    assert all(_is("red", fr[k]) for k in range(f0 + fade + 1, f1 - fade - 1))  # the B-roll inside (held at the end)
    ing = read_artifact(out / "work" / "ingest.json", "ingest")
    assert ing["main"].endswith("cam.mp4")
    # the voice goes on: the master audio is the A-roll's tone through the span
    pcm = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(out / "out" / "master.mp4"), "-ac", "1", "-ar", "8000", "-f", "f32le", "-"],
        capture_output=True,
        check=True,
    ).stdout
    a = np.frombuffer(pcm, np.float32)
    seg = a[int(sp["out0"] * 8000) + 800 : int(sp["out1"] * 8000) - 800]
    assert np.sqrt((seg**2).mean()) > 0.01


@ffmpeg_only
def test_loop_overrun_crossfades_back_to_the_start(tmp_path):
    """A clip red for 1 s then green for 1 s, looped over a 3 s span: green before the seam, red again after it."""
    from rushes.artifacts import read_artifact

    take = _take(tmp_path, overrun="loop")
    _ff("-f", "lavfi", "-i", "color=c=red:s=640x360:r=30:d=1", "-f", "lavfi", "-i", "color=c=green:s=640x360:r=30:d=1",
        "-filter_complex", "[0:v][1:v]concat=n=2:v=1[v]", "-map", "[v]", "-c:v", "libx264", "-preset", "ultrafast",
        "-pix_fmt", "yuv420p", take / "screen-map.mp4")  # fmt: skip
    out = _run(tmp_path, take)
    sp = read_artifact(out / "work" / "broll.json", "broll")["spans"][0]
    fr = _frames(out / "out" / "master.mp4")
    f0 = sp["f0"]
    g = fr[f0 + 45].reshape(-1, 3).mean(0)  # 1.5 s in: the green half
    r = fr[f0 + 70].reshape(-1, 3).mean(0)  # 2.33 s in: past the 0.2 s seam crossfade, red again
    assert g[1] > 100 and g[0] < 60, g
    assert r[0] > 200 and r[1] < 60, r


@ffmpeg_only
def test_slow_overrun_stretches_the_clip_over_the_span_with_no_hold(tmp_path):
    """A clip red for 1 s then green for 1 s, slowed over a 3 s span (2/3 speed): red to 1.5 s, green after."""
    from rushes.artifacts import read_artifact

    take = _take(tmp_path, overrun="slow")
    _ff("-f", "lavfi", "-i", "color=c=red:s=640x360:r=30:d=1", "-f", "lavfi", "-i", "color=c=green:s=640x360:r=30:d=1",
        "-filter_complex", "[0:v][1:v]concat=n=2:v=1[v]", "-map", "[v]", "-c:v", "libx264", "-preset", "ultrafast",
        "-pix_fmt", "yuv420p", take / "screen-map.mp4")  # fmt: skip
    out = _run(tmp_path, take)
    sp = read_artifact(out / "work" / "broll.json", "broll")["spans"][0]
    assert abs(sp["speed"] - 60 / 90) < 1e-6 and sp["overrun_frames"] == 0
    fr = _frames(out / "out" / "master.mp4")
    f0 = sp["f0"]
    r = fr[f0 + 35].reshape(-1, 3).mean(0)  # 1.17 s in: clip 0.78 s, red
    g = fr[f0 + 80].reshape(-1, 3).mean(0)  # 2.67 s in: clip 1.78 s, green (not held on a frozen frame early)
    assert r[0] > 200 and r[1] < 60, r
    assert g[1] > 100 and g[0] < 60, g


@ffmpeg_only
def test_a_data_insert_eases_in_over_its_transition(tmp_path):
    """kind = data: a smoothstep fade (overlay fade.ease = smooth). A quarter of the way in, the B-roll shows less
    than a linear fade would (smoothstep(0.25) = 0.156); halfway it is an even mix."""
    from rushes.artifacts import read_artifact

    take = _take(tmp_path, extra="transition_s = 0.9\nmin_read_s = 3.0")
    p = tmp_path / "br.toml"
    p.write_text(p.read_text().replace('kind = "footage"', 'kind = "data"'))
    out = _run(tmp_path, take)
    sp = read_artifact(out / "work" / "broll.json", "broll")["spans"][0]
    ov = read_artifact(out / "work" / "overlays" / "broll.json", "overlays")
    fd = ov["overlays"][0]["fade"]
    assert fd["ease"] == "smooth" and abs(fd["in"] - 0.9) < 1e-9
    fr = _frames(out / "out" / "master.mp4")
    f0 = sp["f0"]
    q = fr[f0 + 7][20:-20, 20:-20].reshape(-1, 3).mean(0)  # t = 7/27 of the fade
    x = 7 / 27
    want = 3 * x * x - 2 * x**3
    assert abs(q[0] / 255 - want) < 0.08, (q, want)
    assert q[0] / 255 < x - 0.05  # below the straight line


@ffmpeg_only
def test_broll_off_keeps_every_key_and_writes_no_overlay(tmp_path):
    from rushes.pipeline import Ctx, load_stages
    from rushes.profiles import load

    take = _take(tmp_path)
    out = _run(tmp_path, take, "broll.enabled=false")
    assert not (out / "work" / "overlays" / "broll.json").exists()
    assert not (out / "work" / "broll").exists()
    prof = load(str(tmp_path / "br.toml"), hardware="cpu")
    prof.values["broll.enabled"] = False
    ctx = Ctx(take=take, outdir=out, profile=prof)
    st = load_stages()
    from rushes.stages.broll import broll_input

    assert broll_input(ctx) == []  # moves, bokeh, camoverlay and render key on broll.json only when it places a span
    for name in ("moves", "bokeh", "camoverlay", "render"):
        assert ctx.w("broll.json") not in st[name].input_paths(ctx)


@ffmpeg_only
def test_camoverlay_draws_the_aroll_in_its_card_over_a_screen_cam_span(tmp_path, monkeypatch):
    from rushes.artifacts import read_artifact

    monkeypatch.setenv("RUSHES_VALIDATE_ARTIFACTS", "1")
    take = _take(tmp_path, layout="screen+cam", extra="")
    out = _run(tmp_path, take, "camoverlay.enabled=true", "camoverlay.style=rounded")
    sp = read_artifact(out / "work" / "broll.json", "broll")["spans"][0]
    co = read_artifact(out / "work" / "camoverlay.json", "camoverlay")
    assert co["source"] == "broll" and len(co["overlays"]) == 1
    ov = co["overlays"][0]
    assert ov["broll"] == sp["id"] and ov["frames"] == sp["f1"] - sp["f0"]
    ovs = read_artifact(out / "work" / "overlays" / "camoverlay.json", "overlays")["overlays"]
    assert ovs[0]["z"] > read_artifact(out / "work" / "overlays" / "broll.json", "overlays")["overlays"][0]["z"]
    fr = _frames(out / "out" / "master.mp4")
    mid = (sp["f0"] + sp["f1"]) // 2
    x, y, w, h = ov["box_px"][0] + ov["overlay_px"][0], ov["box_px"][1] + ov["overlay_px"][1], *ov["overlay_px"][2:]
    card = fr[mid, y + h // 4 : y + 3 * h // 4, x + w // 4 : x + 3 * w // 4].reshape(-1, 3).mean(0)
    assert card[2] > 200 and card[0] < 50, card  # the blue A-roll inside the card
    assert _is("red", fr[mid][:, : W_ // 2]) or fr[mid, 10:60, 10:100].reshape(-1, 3).mean(0)[0] > 200  # the B-roll round it
    assert _is("blue", fr[sp["f0"] - 1]) and _is("blue", fr[sp["f1"]])  # no card outside the span (full-frame A-roll)


@ffmpeg_only
def test_layout_screen_draws_no_card(tmp_path):
    from rushes.artifacts import read_artifact

    out = _run(tmp_path, _take(tmp_path, layout="screen"), "camoverlay.enabled=true")
    co = read_artifact(out / "work" / "camoverlay.json", "camoverlay")
    assert co["overlays"] == [] and "camera rush" in co["reason"]


@ffmpeg_only
def test_review_pack_lists_the_span_and_a_reject_vetoes_exactly_it(tmp_path, monkeypatch):
    import json

    from rushes import feedback as fb
    from rushes.artifacts import read_artifact
    from rushes.pipeline import Ctx, _input_fps, load_stages
    from rushes.profiles import load
    from rushes.review_pack import build
    from rushes.stages.broll import broll

    monkeypatch.setenv("RUSHES_VALIDATE_ARTIFACTS", "1")
    take = _take(tmp_path)
    out = _run(tmp_path, take)
    sp = read_artifact(out / "work" / "broll.json", "broll")["spans"][0]
    p = build(out, tmp_path / "pack")
    assert [e["id"] for e in p["broll"]] == [sp["id"]] and p["counts"]["broll"] == 1
    assert not any(e.get("owner") == "broll" for e in p["overlays"])  # listed once, as broll:, never as overlay:
    e = p["broll"][0]
    doc = {"schema": "rushes.feedback/1", "decisions": [{"id": e["id"], "action": "reject", "rev": e["rev"]}]}
    r = fb.apply(p, doc, {}, graphics_anchors={})
    assert r["edits"]["broll"] == [{"insert": "map", "t": round(sp["src"], 3), "hide": True}]
    assert fb.apply(p, doc, r["edits"], graphics_anchors={})["edits"] == r["edits"]  # idempotent
    errs = fb.check_entry({"id": e["id"], "action": "change", "params": {}}, fb._index(p))
    assert errs and "approve or reject" in " ".join(errs)

    ctx = Ctx(take=take, outdir=out, profile=load(str(tmp_path / "br.toml"), hardware="cpu"))
    st = load_stages()
    (take / "edits.json").write_text(json.dumps({"schema": "rushes.edits/2", "cut": []}))
    before = {n: _input_fps(ctx, st[n].input_paths(ctx), n) for n in ("cut", "broll", "graphics")}
    (take / "edits.json").write_text(json.dumps({"schema": "rushes.edits/2", "cut": [], **r["edits"]}))
    after = {n: _input_fps(ctx, st[n].input_paths(ctx), n) for n in ("cut", "broll", "graphics")}
    assert after["broll"] != before["broll"] and after["cut"] == before["cut"] and after["graphics"] == before["graphics"]
    ctx.stage = "broll"
    broll(ctx)
    doc2 = read_artifact(out / "work" / "broll.json", "broll")
    assert doc2["spans"] == [] and any(d["reason"].startswith(f"vetoed in review ({sp['id']})") for d in doc2["dropped"])


@ffmpeg_only
def test_captions_stage_passes_the_opaque_span_as_hidden(tmp_path, monkeypatch):
    from rushes.artifacts import read_artifact
    from rushes.pipeline import Ctx
    from rushes.profiles import load
    from rushes.stages import captions as cap

    take = _take(tmp_path)
    out = _run(tmp_path, take)
    sp = read_artifact(out / "work" / "broll.json", "broll")["spans"][0]
    seen = {}
    real = cap.faces_in_output

    def spy(*a, **k):  # noqa: ANN002, ANN003, ANN202
        seen.update(k)
        return real(*a, **k)

    monkeypatch.setattr(cap, "faces_in_output", spy)
    ctx = Ctx(take=take, outdir=out, profile=load(str(tmp_path / "br.toml"), hardware="cpu"))
    ctx.stage = "captions"
    cap.captions(ctx)
    ((a, b),) = seen["hidden"]
    from rushes.broll import opaque_frames

    fa, fb = opaque_frames(sp, 30.0)  # the shared frame-exact rule: frame fb - 1 sits at out1 - fade, still opaque
    assert abs(a - fa / 30.0) < 1e-6 and abs(b - fb / 30.0) < 1e-6
    assert abs(a - (sp["out0"] + sp["fade"]) - 2 / 30.0) < 1e-6 and abs(b - (sp["out1"] - sp["fade"]) - 1 / 30.0) < 1e-6
