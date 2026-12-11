"""Presenter appearances end to end on synthetic media: the layout stage, its clips and overlays, the camoverlay card
and morph next to a face beat, moves under it, the review pack and feedback."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from rushes import layout as LAY
from rushes.media import count_frames

from .conftest import has_ffmpeg
from .test_layout import filler, take

ffmpeg_only = pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
FPS = 30.0
FACE = [0.4, 0.2, 0.2, 0.35]
SECS = 60


def _ff(*args) -> None:  # noqa: ANN002
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True, capture_output=True)


def _ctx(ctx_factory, tmp_path, *, cam=True, sents=None, present=lambda t: True, **values):  # noqa: ANN001
    from rushes.artifacts import write_artifact
    from rushes.stages.cut import timeline

    tmp_path.mkdir(parents=True, exist_ok=True)
    main = tmp_path / "screen.mp4"
    _ff("-f", "lavfi", "-i", "color=c=gray:s=320x180:r=30", "-t", SECS, "-pix_fmt", "yuv420p", main)
    camf = tmp_path / "cam.mp4"
    _ff("-f", "lavfi", "-i", "smptebars=s=320x180:r=30", "-t", SECS, "-pix_fmt", "yuv420p", camf)
    vals = {f"layout.{k}": v for k, v in LAY.DEFAULTS.items()}
    vals |= {"layout.enabled": True, "layout.transition": "crossfade", "layout.transition_s": 0.25}
    vals |= {"layout.first_beat_s": 0.0, "layout.share": 0.25, "layout.max_s": 12.0}
    vals |= {"render.width": 640, "render.height": 360, "picture.fit": "pad", "stages.skip": [], "camoverlay.enabled": False}
    ctx = ctx_factory(**{**vals, **values})
    ctx.stage = "layout"
    ing = {"main": str(main), "cam": str(camf) if cam else None, "audio_file": None, "duration": SECS, "width": 320}
    ing |= {"height": 180, "fps": FPS, "codec": "h264", "rotation": 0, "audio_streams": 0, "offsets": {}, "warnings": []}
    write_artifact(ctx.w("ingest.json"), "ingest", ing)
    words, sentences, _, _ = take(sents or [("Welcome to the show today.", 4.0), *filler(10, 4.6)])
    write_artifact(ctx.w("words.json"), "words", words)
    write_artifact(ctx.w("sentences.json"), "sentences", sentences)
    end = min(SECS - 0.5, sentences[-1]["t1"] + 0.3)
    pieces = [{"src0": 0.0, "src1": end, "sids": [s["id"] for s in sentences]}]
    runtime = timeline(pieces, FPS)
    edl = {"engine": "words", "fps": FPS, "out_fps": FPS, "source": str(main), "pieces": pieces, "runtime": runtime}
    edl |= {"source_duration": SECS, "cut_sentences": [], "kept_sentences": [s["id"] for s in sentences], "chapters": []}
    edl |= {"reject": [], "warnings": []}
    write_artifact(ctx.w("edl.json"), "edl", edl)
    n = SECS * 5
    faces = [
        {"t": i / 5, "box": FACE if present(i / 5) else None, "score": 0.9, "yaw": None, "pitch": None, "frontal": True, "n": 1}
        for i in range(n)
    ]
    rec = {"rush": "x", "offset": 0.0, "samples": n, "size": [320, 180], "face_engine": "face/fake", "face_reason": None}
    rec |= {"faces": faces, "scenes": [], "activity": []}
    rec["face_stats"] = {"samples": n, "found": 1.0, "present": 1.0, "median_box": FACE, "jitter": 0.0}
    rec["frontal"] = {"share": 1.0, "of_faces": 1.0, "yaw_max": 0.35, "pitch_max": 0.5}
    main_rec = {
        **rec,
        "faces": [{**f, "box": None, "n": 0} for f in faces],
        "activity": [{"t": float(s), "value": 0.0} for s in range(SECS)],
    }
    write_artifact(ctx.w("analysis.json"), "analysis", {"fps": 5.0, "width": 320, "rushes": {"cam": rec, "main": main_rec}})
    return ctx, edl


def _run_layout(ctx) -> dict:  # noqa: ANN001
    from rushes.artifacts import read_artifact
    from rushes.stages.layout import layout

    ctx.stage = "layout"
    layout(ctx)
    return read_artifact(ctx.w("layout.json"), "layout")


def test_stage_is_registered_after_broll():
    from rushes.pipeline import EDITS_KEY_EXCLUDED, LAYERS, STAGE_NAMES, load_stages

    assert LAYERS["layout"] == "picture" and "layout" in EDITS_KEY_EXCLUDED
    assert STAGE_NAMES.index("broll") < STAGE_NAMES.index("layout") < STAGE_NAMES.index("moves")
    assert STAGE_NAMES.index("layout") < STAGE_NAMES.index("camoverlay") < STAGE_NAMES.index("captions")
    st = load_stages()["layout"]
    assert "layout" in st.reads and st.outputs == ["work/layout.json"]


def test_face_clip_reads_picture_offset_at_the_exact_output_frame(tmp_path):
    from types import SimpleNamespace

    from rushes.stages.layout import cam_sources
    from rushes.timeline import Piece

    fps = 30.0
    p = Piece("main", src0=2.0, src1=3.0, out0=3.0, out1=4.0, f0=90, f1=120)
    source = cam_sources(
        [(p, tmp_path / "cam.mkv", 0.5)],
        95,
        100,
        fps,
        tmp_path / "cam.mkv",
        0.5,
        SimpleNamespace(matrix="bt709", src_range="tv"),
    )[0]
    # output frame N reads round((src0 + audio offset + video delay) * fps) + N - piece f0
    assert source["f0"] == round((p.src0 + 0.5) * fps) + 95 - p.f0 == 80


def test_face_clip_sources_carry_delay_aware_padding_and_processed_baseline(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from rushes.stages.layout import cam_sources
    from rushes.timeline import TAIL_CLONE, Piece

    fps = 30.0
    p = Piece("cam", src0=2.0, src1=3.0, out0=3.0, out1=4.0, f0=90, f1=120)
    args = ([(p, tmp_path / "cam.mkv", 0.5)], 95, 100, fps, tmp_path / "cam.mkv", 0.5)
    col = SimpleNamespace(matrix="bt709", src_range="tv")
    raw = cam_sources(*args, col, tail_clone=8)[0]
    assert raw["tail_clone"] == 8

    processed = tmp_path / "skin.mkv"
    monkeypatch.setattr("rushes.stages.skin.skinned_piece", lambda *_a: processed)
    done = cam_sources(*args, col, tail_clone=8, ctx=SimpleNamespace(), prefer="skin")[0]
    assert done["path"] == str(processed) and done["tail_clone"] == TAIL_CLONE


def test_face_clip_renderer_uses_each_sources_tail_padding(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from rushes.stages.layout import render_face

    seen = {}

    def ffmpeg(cmd):
        script = Path(cmd[cmd.index("-filter_complex_script") + 1])
        seen["graph"] = script.read_text()
        Path(cmd[-1]).touch()
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr("rushes.stages.layout.ff.ffmpeg", ffmpeg)
    monkeypatch.setattr("rushes.stages.layout.count_frames", lambda _path: 3)
    col = SimpleNamespace(tag=lambda: "colorspace=all=bt709", args=lambda: [])
    sources = [{"path": "cam.mkv", "f0": 10, "frames": 3, "tail_clone": 8}]
    render_face(sources, (0, 0, 16, 9), (16, 9), 30.0, col, tmp_path / "face.mkv")
    assert "tpad=stop_mode=clone:stop=8" in seen["graph"]


def test_profiles_off_in_base_and_on_in_screen_tutorial():
    from rushes.profiles import load

    base = load("talking-head", hardware="cpu")
    assert base.get("layout.enabled") is False and base.get("layout.share") == 0.11 and base.get("layout.first_beat_s") == 45.0
    st = load("screen-tutorial", hardware="cpu")
    assert st.get("layout.enabled") is True and st.get("layout.share") == 0.33 and st.get("layout.first_beat_s") == 0.0
    assert st.get("layout.spread") == 10.0 and st.get("layout.max_screen_s") == 40.0  # a third, spread evenly
    assert base.get("layout.spread") == 1.0


@ffmpeg_only
def test_face_beats_render_full_frame_and_register_base_overlays(ctx_factory, tmp_path):
    from rushes import overlays as O

    ctx, edl = _ctx(ctx_factory, tmp_path)
    doc = _run_layout(ctx)
    assert doc["reason"] is None and doc["appearances"]
    total = round(edl["runtime"] * FPS)
    assert doc["timeline"][0]["f0"] == 0 and doc["timeline"][-1]["f1"] == total
    assert doc["appearances"][0]["f0"] == 0 and doc["appearances"][0]["reason"] == "face for the hook"
    ovs = {o["id"]: o for o in O.load(ctx)}
    for a in doc["appearances"]:
        o = ovs[a["overlay"]]
        assert o["layer"] == "base" and o["kind"] == "face" and o["z"] == 6
        assert o["box"] == {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}
        assert count_frames(Path(a["clip"])) == a["f1"] - a["f0"]
        fin, fout = a["fade"]
        assert fin == (0.0 if a["f0"] == 0 else 0.25) and fout == (0.0 if a["f1"] == total else 0.25)
    assert O.floating(list(ovs.values())) == []  # captions and qa do not keep clear of the face picture
    # the clip is the camera (SMPTE bars), not the grey screen
    clip = Path(doc["appearances"][0]["clip"])
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(clip), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    img = np.frombuffer(raw, np.uint8).reshape(360, 640, 3)
    assert img.std() > 40


@ffmpeg_only
def test_off_and_without_a_camera(ctx_factory, tmp_path):
    ctx, _ = _ctx(ctx_factory, tmp_path, **{"layout.enabled": False})
    assert _run_layout(ctx)["reason"] == "layout.enabled = false"
    ctx, _ = _ctx(ctx_factory, tmp_path / "b", cam=False, **{"layout.enabled": True})
    doc = _run_layout(ctx)
    assert doc["reason"].startswith("needs a camera rush") and doc["timeline"] == []


@ffmpeg_only
def test_camoverlay_hands_over_with_a_morph(ctx_factory, tmp_path):
    from rushes import overlays as O
    from rushes.artifacts import read_artifact
    from rushes.stages.camoverlay import camoverlay

    cam = {"camoverlay.enabled": True, "camoverlay.style": "rounded", "camoverlay.size": 0.22, "camoverlay.margin": 0.025}
    cam |= {"camoverlay.busy": 0.05, "camoverlay.calm_ratio": 0.5, "camoverlay.min_dwell": 4.0, "camoverlay.hide_busy": 0.25}
    cam |= {"camoverlay.morph_s": 0.35, "camoverlay.shadow": True, "camoverlay.face_share": 0.5}
    sents = [*filler(5, 4.6), ("Honestly I think this is the best way to work.", 4.6), *filler(6, 4.6)]
    lay = {"layout.transition": "morph", "layout.transition_s": 0.3, "layout.first_beat_s": 15.0, "layout.share": 0.25}
    ctx, edl = _ctx(ctx_factory, tmp_path, sents=sents, **cam, **lay)
    doc = _run_layout(ctx)
    total = round(edl["runtime"] * FPS)
    inner = [a for a in doc["appearances"] if 0 < a["f0"] and a["f1"] < total]
    assert inner, doc["appearances"]
    for a in doc["appearances"]:
        assert a["transition"] == "camoverlay" and a["fade"] == [0.0, 0.0]
        b0, b1 = a["body"]
        n_in, n_out = a["transition_frames"]
        assert (b0, b1) == (a["f0"] + n_in, a["f1"] - n_out)
        assert n_in == (0 if a["f0"] == 0 else 9) and n_out == (0 if a["f1"] == total else 9)
    ctx.stage = "camoverlay"
    camoverlay(ctx)
    co = read_artifact(ctx.w("camoverlay.json"), "camoverlay")
    beats = [(a["f0"], a["f1"]) for a in doc["appearances"]]
    for o in co["overlays"]:  # no card inside a face beat
        f0, f1 = round(o["out0"] * FPS), round(o["out1"] * FPS)
        assert not any(a < f1 and f0 < b for a, b in beats), (o, beats)
    kinds = {(m["direction"], m["kind"]) for m in co["morphs"]}
    assert ("in", "morph") in kinds and ("out", "morph") in kinds
    for m in co["morphs"]:
        assert count_frames(Path(m["clip"])) == m["f1"] - m["f0"]
    ovs = {o["id"]: o for o in O.load(ctx)}
    assert all(ovs[m["id"]]["layer"] == "base" for m in co["morphs"])


@ffmpeg_only
def test_camoverlay_skips_a_morph_wholly_inside_an_intro_gap(ctx_factory, tmp_path):
    from rushes.stages.camoverlay import _morphs
    from rushes.timeline import load_pieces

    ctx, edl = _ctx(ctx_factory, tmp_path)
    placed = load_pieces(ctx, "cam")
    edge = int(edl["pieces"][-1]["f1"])
    beat = {"id": "layout:intro-gap", "f0": 0, "f1": edge + 9, "transition_frames": [0, 9]}
    lay = {"crop": [0, 0, 320, 180], "cam_size": [320, 180]}
    got = _morphs(ctx, [beat], lay, {}, {}, placed, FPS, (640, 360), ctx.w("camoverlay"))
    assert got == [] and not list(ctx.w("camoverlay").glob("morph-*"))


def _morph_across_intro_gap(ctx, gap_frames, a, z, direction):  # noqa: ANN001
    from rushes.stages.camoverlay import _morphs
    from rushes.timeline import Piece, load_pieces

    [(piece, cam, off)] = load_pieces(ctx, "cam")
    edge = 30
    placed = [
        (Piece(piece.rush, 0.0, 1.0, 0.0, 1.0, 0, edge), cam, off),
        (
            Piece(
                piece.rush,
                1.0,
                2.0,
                (edge + gap_frames) / FPS,
                (edge + gap_frames + edge) / FPS,
                edge + gap_frames,
                edge + gap_frames + edge,
            ),
            cam,
            off,
        ),
    ]
    beat = {"id": "layout:intro-gap", "f0": a, "f1": z, "transition_frames": [z - a, 0]}
    if direction == "out":
        beat |= {"f0": 0, "transition_frames": [0, z - a]}
    lay = {"crop": [0, 0, 320, 180], "cam_size": [320, 180]}
    return _morphs(ctx, [beat], lay, {}, {}, placed, FPS, (640, 360), ctx.w("camoverlay"))


@ffmpeg_only
def test_camoverlay_morph_sources_carry_raw_tail_and_processed_baseline(ctx_factory, tmp_path, monkeypatch):
    from rushes.stages.camoverlay import _morphs
    from rushes.timeline import TAIL_CLONE, load_pieces

    ctx, _ = _ctx(ctx_factory, tmp_path)
    placed = load_pieces(ctx, "cam")
    beat = {"id": "layout:tail", "f0": 0, "f1": 3, "transition_frames": [3, 0]}
    lay = {"crop": [0, 0, 320, 180], "cam_size": [320, 180]}
    runs = []
    monkeypatch.setattr("rushes.picture.camoverlay.render_morph", lambda run, _dst: runs.append(run))
    _morphs(ctx, [beat], lay, {}, {}, placed, FPS, (640, 360), ctx.w("camoverlay"), tail_clone=8)
    assert runs[0]["sources"][0]["tail_clone"] == 8

    processed = tmp_path / "skin.mkv"
    monkeypatch.setattr("rushes.stages.skin.skinned_piece", lambda *_a: processed)
    runs.clear()
    _morphs(ctx, [beat], lay, {}, {}, placed, FPS, (640, 360), ctx.w("camoverlay"), tail_clone=8)
    assert runs[0]["sources"][0]["path"] == str(processed)
    assert runs[0]["sources"][0]["tail_clone"] == TAIL_CLONE


@ffmpeg_only
def test_camoverlay_pads_a_two_frame_morph_over_a_one_frame_intro(ctx_factory, tmp_path):
    ctx, _ = _ctx(ctx_factory, tmp_path)
    [got] = _morph_across_intro_gap(ctx, 1, 29, 31, "in")
    assert (got["f0"], got["f1"]) == (29, 31)
    assert count_frames(Path(got["clip"])) == 2


@ffmpeg_only
def test_camoverlay_pads_a_morph_ending_inside_an_intro_gap(ctx_factory, tmp_path):
    ctx, _ = _ctx(ctx_factory, tmp_path)
    [got] = _morph_across_intro_gap(ctx, 5, 28, 32, "in")
    assert (got["f0"], got["f1"]) == (28, 32)
    assert count_frames(Path(got["clip"])) == 4


@ffmpeg_only
def test_camoverlay_pads_a_morph_starting_inside_an_intro_gap(ctx_factory, tmp_path):
    ctx, _ = _ctx(ctx_factory, tmp_path)
    [got] = _morph_across_intro_gap(ctx, 5, 33, 37, "out")
    assert (got["f0"], got["f1"]) == (33, 37)
    assert count_frames(Path(got["clip"])) == 4


def test_morph_frame_runs_from_the_card_to_the_full_frame():
    from rushes.picture import camoverlay as C

    cam = np.zeros((180, 320, 3), np.uint8)
    cam[:, :160] = 200
    card = {"style": "rounded", "crop": [100, 20, 120, 68], "rect": [480, 260, 140, 80], "shadow": False}
    a = C.morph_frame(cam, 0.02, [0, 0, 320, 180], (640, 360), card)
    assert a[10, 10, 3] == 0 and a[300, 550, 3] == 255  # near the start: only the card's area is drawn
    b = C.morph_frame(cam, 0.999, [0, 0, 320, 180], (640, 360), card)
    assert b[1, 1, 3] >= 254 and b[358, 638, 3] >= 254  # at the end: the whole frame, square corners
    f = C.morph_frame(cam, 0.5, [0, 0, 320, 180], (640, 360), None)
    assert (f[..., 3] == 128).all()  # no card: a plain fade
    ins = [C.morph_progress(k, 4, "in") for k in range(4)]
    assert ins == sorted(ins) and 0 < ins[0] and ins[-1] < 1
    assert [C.morph_progress(k, 4, "out") for k in range(4)] == pytest.approx(ins[::-1])
    assert C.subtract((0, 100), [(10, 20), (50, 60)]) == [(0, 10), (20, 50), (60, 100)]


@ffmpeg_only
def test_moves_treat_a_face_beat_as_covered(ctx_factory, tmp_path):
    from rushes.stages.moves import _covered

    ctx, _ = _ctx(ctx_factory, tmp_path)
    doc = _run_layout(ctx)
    cov = _covered(ctx)
    ids = {c[2] for c in cov}
    assert {a["id"] for a in doc["appearances"]} <= ids


@ffmpeg_only
def test_review_pack_lists_beats_and_feedback_moves_them(ctx_factory, tmp_path):
    from rushes import feedback as FB
    from rushes.artifacts import read_artifact
    from rushes.review_pack import build

    ctx, edl = _ctx(ctx_factory, tmp_path)
    doc = _run_layout(ctx)
    p = build(ctx.outdir, take=ctx.take)
    beats = p["layout"]
    assert [e["id"] for e in beats] == [a["id"] for a in doc["appearances"]]
    assert all(e["reason"] and e["kind"] == "face" for e in beats)
    first = beats[1]
    import json

    fb = {"schema": "rushes.feedback/1", "decisions": [{"id": first["id"], "action": "reject"}]}
    (ctx.take / "feedback.json").write_text(json.dumps(fb))
    res = FB.apply(p, FB.load(ctx.take), {})  # through the validated loader, as `rushes feedback apply` reads it
    assert res["edits"]["layout"] == [{"t": round(first["src"], 3), "hide": True}]
    fb = {
        "schema": "rushes.feedback/1",
        "decisions": [{"id": first["id"], "action": "change", "move": {"out0": 30.0, "out1": 34.0}}],
    }
    (ctx.take / "feedback.json").write_text(json.dumps(fb))
    res = FB.apply(p, FB.load(ctx.take), {})
    pins = [x for x in res["edits"]["layout"] if "t0" in x]
    assert pins and pins[0]["layout"] == "face" and 29.9 < pins[0]["t0"] < 30.1
    # the stage follows the edits: the vetoed beat is gone, the others keep their ids
    from rushes.artifacts import schema_id, write_artifact

    write_artifact(
        ctx.take / "edits.json", "edits", {"schema": schema_id("edits"), "layout": [{"t": round(first["src"], 3), "hide": True}]}
    )
    from rushes.stages.layout import layout_edits

    layout_edits(ctx)  # what the pipeline does while it keys the stage
    doc2 = _run_layout(ctx)
    assert [a["id"] for a in doc2["appearances"]] == [a["id"] for a in doc["appearances"] if a["id"] != first["id"]]
    assert read_artifact(ctx.w("edits_layout.json"), "edits_layout")["layout"]


@ffmpeg_only
def test_no_beat_where_the_presenter_left_the_camera(ctx_factory, tmp_path):
    """One long piece; the presenter leaves the camera after 12 s: no beat there, not even the close."""
    ctx, _ = _ctx(ctx_factory, tmp_path, present=lambda t: t < 12.0, **{"layout.share": 0.2})
    doc = _run_layout(ctx)
    assert doc["appearances"]
    assert all(a["out1"] <= 12.0 + 1.0 for a in doc["appearances"]), [(a["out0"], a["out1"]) for a in doc["appearances"]]
    assert any(d.get("dropped") == "no face in the camera" for d in doc["dropped"])
