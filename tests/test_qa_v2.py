"""qa v0.2: picture-layer gates through the stages' own gate functions, overlay gates, VMAF when available, the
bumper-aware audio offset, the engines/plugins/licences block, and the `rushes review` pack."""

import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from rushes.artifacts import write_artifact

from .conftest import SAMPLE_ARGS, has_ffmpeg

QA_KEYS = {"qa.matte_stability": 0.01, "qa.matte_min_area": 0.02, "qa.overlay_margin": 0.02, "qa.min_vmaf": 90.0}


def test_blank_frame_and_soft_insert_edge_detectors_use_pixels_not_render_metadata():
    from rushes.stages.qa import flat_frame_indices, soft_edge_metric

    rng = np.random.default_rng(4)
    textured = rng.integers(0, 255, (20, 18, 32), dtype=np.uint8)
    textured[7] = 18
    assert flat_frame_indices(textured) == [7]
    hard = np.zeros((20, 18, 32), np.uint8)
    hard[10:] = 220
    assert soft_edge_metric(hard, 10, 5)["hard"] is True
    soft = np.zeros_like(hard)
    for i in range(5, 15):
        soft[i] = round((i - 5) / 9 * 220)
    soft[15:] = 220
    assert soft_edge_metric(soft, 10, 5)["hard"] is False


def test_emphasis_hold_gate_checks_ocr_and_contrast(ctx_factory, monkeypatch):
    from PIL import Image, ImageDraw

    from rushes.stages import qa

    ctx = ctx_factory(**{"qa.caption_min_contrast": 4.5})
    image = Image.new("RGB", (640, 360), "#777777")
    draw = ImageDraw.Draw(image)
    draw.rectangle((190, 250, 450, 330), fill="#101010")
    draw.rectangle((230, 270, 410, 310), fill="white")  # synthetic high-contrast glyph region
    monkeypatch.setattr(qa, "_screen_sample", lambda *_a, **_k: image)
    monkeypatch.setattr(qa, "caption_ocr_text", lambda _im: ("24/7", "rapidocr"))
    r = qa.QARun(ctx=ctx, Q={"caption_min_contrast": 4.5}, master=Path("master.mp4"), probe={})
    r._arts["work/edl.json"] = {"fps": 30.0, "runtime": 2.0}
    r._arts["out/master.json"] = {"intro_frames": 0}
    captions = {
        "mode": "emphasis",
        "cues": [{"t0": 0.2, "t1": 1.4, "text": "24/7"}],
        "placement": {"cues": [{"box": [190 / 640, 250 / 360, 260 / 640, 80 / 360]}]},
    }
    qa.captions_render_gate(r, captions)
    assert r.gates["captions_render"] is True
    monkeypatch.setattr(
        qa, "caption_ocr_text", lambda _im: ("12 PM", "rapidocr")
    )  # different text (stray plate marks alone are tolerated)
    qa.captions_render_gate(r, captions)
    assert r.gates["captions_render"] is False


# ------------------------------------------------------------------------------------------------ picture layer


def test_picture_layer_calls_skin_gates_when_present(ctx_factory):
    from rushes.stages.qa import picture_layer_gates

    ctx = ctx_factory(**QA_KEYS)
    ok = {"frames": 10, "face_frames": 10, "change_mean": 0.002, "texture": 1.0, "shimmer": 0.0004, "outside_changed": 0}
    doc = {"rush": "take.mp4", "reason": None, "pieces": {"0000": ok, "0001": ok | {"texture": 0.5}}}
    write_artifact(ctx.w("skin.json"), "skin", doc)
    g, info = picture_layer_gates(ctx, ctx.profile.section("qa"))
    assert g["skin_texture"] is False and g["skin_change_mean"] is True
    assert info["skin"]["failing"] == ["0001"]
    assert not any(k.startswith("matte_") for k in g)  # no matte.json: no matte gates


def test_picture_layer_calls_bokeh_gates_when_present(ctx_factory, monkeypatch):
    from rushes.stages import bokeh, qa

    calls = []

    def fake(doc):
        calls.append(doc)
        return {"bokeh_halo": False}, {"bokeh": {"failing": ["0000"]}}

    monkeypatch.setattr(bokeh, "bokeh_gates", fake)
    ctx = ctx_factory(**QA_KEYS)
    write_artifact(ctx.w("bokeh.json"), "bokeh", {"rush": None, "reason": "bokeh.enabled = false", "pieces": {}})
    g, info = qa.picture_layer_gates(ctx, ctx.profile.section("qa"))
    assert g == {"bokeh_halo": False} and calls and calls[0]["reason"] == "bokeh.enabled = false"
    assert info["bokeh"]["failing"] == ["0000"]


def test_picture_layer_registry_takes_a_new_stage_without_qa_changes(ctx_factory, monkeypatch):
    from rushes.stages import qa

    monkeypatch.setitem(
        sys.modules, "rushes_fake_pic", types.SimpleNamespace(pic_gates=lambda doc, lim: ({"pic": doc["v"] < lim}, {}))
    )
    monkeypatch.setattr(qa, "PICTURE_LAYER_GATES", [qa.StageGates("fakepic", "rushes_fake_pic", "pic_gates", lambda Q: (1.0,))])
    ctx = ctx_factory(**QA_KEYS)
    ctx.w("fakepic.json").write_text(json.dumps({"v": 2.0}))
    assert qa.picture_layer_gates(ctx, ctx.profile.section("qa"))[0] == {"pic": False}


def test_picture_layer_without_its_stage_module_records_a_reason(ctx_factory, monkeypatch):
    from rushes.stages import qa

    monkeypatch.setitem(sys.modules, "rushes_fake_pic", None)  # import raises ImportError
    monkeypatch.setattr(qa, "PICTURE_LAYER_GATES", [qa.StageGates("fakepic", "rushes_fake_pic", "pic_gates")])
    ctx = ctx_factory(**QA_KEYS)
    ctx.w("fakepic.json").write_text(json.dumps({"pieces": {}}))
    g, info = qa.picture_layer_gates(ctx, ctx.profile.section("qa"))
    assert g == {} and "not checked" in info["picture_gates"]["fakepic"]


@pytest.mark.parametrize(("lag_ms", "passes"), [(-133, True), (-33, False)])
def test_lip_sync_gate_uses_natural_lead_and_two_frame_tolerance(ctx_factory, monkeypatch, lag_ms, passes):
    from rushes.stages import qa

    rows = [
        {"t": i * 7, "duration": 6, "lag_frames": -4, "lag_ms": lag_ms, "corr": 0.4, "peak_ratio": 3, "face": 1} for i in range(2)
    ]
    measured = {
        "windows": rows,
        "used": 2,
        "lag_ms": lag_ms,
        "spread_frames": 0,
        "signal": "jawOpen",
        "low_confidence": False,
    }
    monkeypatch.setattr("rushes.models.model_path", lambda _name: Path("face-landmarker.task"))
    monkeypatch.setattr("rushes.sync_probe.measure", lambda *_a, **_k: measured)
    ctx = ctx_factory()
    r = qa.QARun(ctx=ctx, Q={}, master=Path("master.mp4"), probe={})
    r._arts |= {
        "work/edl.json": {"out_fps": 30.0},
        "out/master.json": {"intro_frames": 0},
        "work/layout.json": {"appearances": [{"body": [0, 360]}]},
        "work/ingest.json": {"main": "main.mp4", "cam": "cam.mp4", "video_delays": {"cam": {"video_delay_ms": 300}}},
    }
    qa.lip_sync_gate(r)
    assert r.gates["lip_sync"] is passes
    if not passes:
        assert r.info["lip_sync"]["suggested_override"] == "rushes.cam.video_delay_ms = 400"


def test_lip_sync_gate_uses_edl_presenter_when_talking_head_has_no_layout_appearances(tmp_path, monkeypatch):
    from rushes.pipeline import Ctx
    from rushes.profiles import load
    from rushes.stages import qa

    measured = {
        "windows": [{"t": 0, "duration": 8, "lag_frames": -4, "lag_ms": -133, "corr": 0.4, "peak_ratio": 3, "face": 1}],
        "used": 1,
        "lag_ms": -133,
        "spread_frames": 0,
        "signal": "jawOpen",
        "low_confidence": False,
    }
    seen = {}

    def measure(_master, **kwargs):
        seen["ranges"] = kwargs["ranges"]
        return measured

    monkeypatch.setattr("rushes.models.model_path", lambda _name: Path("face-landmarker.task"))
    monkeypatch.setattr("rushes.sync_probe.measure", measure)
    profile = load("talking-head", hardware="cpu", overrides=["picture.layout=pip"])
    ctx = Ctx(take=tmp_path / "take", outdir=tmp_path / "run", profile=profile)
    r = qa.QARun(ctx=ctx, Q={}, master=Path("master.mp4"), probe={})
    r._arts |= {
        "work/edl.json": {
            "out_fps": 30.0,
            "runtime": 8.0,
            "pieces": [{"rush": "main", "src0": 1.0, "src1": 9.0, "out0": 0.0, "out1": 8.0, "f0": 0, "f1": 240}],
        },
        "out/master.json": {"intro_frames": 0},
        "work/picture.json": {"layout": "single"},
        "work/layout.json": {"appearances": []},
        "work/analysis.json": {
            "rushes": {
                "main": {
                    "face_engine": "face/fake",
                    "faces": [{"t": t, "box": [0.3, 0.1, 0.4, 0.6], "frontal": True} for t in range(1, 9)],
                }
            }
        },
    }
    qa.lip_sync_gate(r)
    assert r.gates["lip_sync"] is True
    assert seen["ranges"] == [(0.0, 8.0)]


# ------------------------------------------------------------------------------------------------ overlays


def _ov(id_, t0, t1, x, y, w, h):
    return {"id": id_, "kind": "graphic", "owner": "graphics", "out0": t0, "out1": t1, "box": {"x": x, "y": y, "w": w, "h": h}}


def test_blank_overlay_box_gate_on_synthetic_frames():
    from rushes.stages.qa import overlays_not_blank_gate

    box = {"x": 0.2, "y": 0.2, "w": 0.6, "h": 0.5}
    blank = np.full((120, 200, 3), 110, np.uint8)
    blank[24:84, 40:160] = 18
    detailed = blank.copy()
    detailed[45:50, 60:140] = 245
    detailed[60:65, 70:150] = 245
    samples = [{"id": "gfx-0", "point": "intro", "frame_index": 2, "box": box, "frame": blank}]
    ok, info, heal = overlays_not_blank_gate(samples)
    assert not ok and info["blank"][0]["id"] == "gfx-0" and heal == {"gfx-0": {"head_frames": 3}}
    ok, info, heal = overlays_not_blank_gate([{**samples[0], "frame": detailed}])
    assert ok and not info["blank"] and heal == {}


def test_overlay_over_a_caption_fails():
    from rushes.stages.qa import overlay_gates

    ovs = [_ov("g1", 1.0, 3.0, 0.3, 0.7, 0.4, 0.2)]
    clear = [{"t0": 0.0, "t1": 2.0, "box": [0.2, 0.1, 0.6, 0.1]}]
    hit = [{"t0": 2.5, "t1": 4.0, "box": [0.2, 0.75, 0.6, 0.1]}]
    later = [{"t0": 3.0, "t1": 4.0, "box": [0.2, 0.75, 0.6, 0.1]}]  # same place, after the overlay ended
    assert overlay_gates(ovs, clear + later, 1920, 1080, 0.02, [])[0]["overlay_captions"] is True
    g, info = overlay_gates(ovs, clear + hit, 1920, 1080, 0.02, [])
    assert g["overlay_captions"] is False
    assert info["overlays"]["caption_hits"][0]["overlay"] == "g1"


def test_overlays_overlapping_each_other_fail():
    from rushes.stages.qa import overlay_gates

    a = _ov("cam-0001", 0.0, 5.0, 0.7, 0.05, 0.25, 0.3)
    b = _ov("g1", 4.0, 6.0, 0.6, 0.2, 0.3, 0.2)  # overlaps a in space and in 4..5 s
    c = _ov("g2", 5.0, 7.0, 0.7, 0.05, 0.25, 0.3)  # a's place, after a ended
    assert overlay_gates([a, c], [], 1920, 1080, 0.02, [])[0]["overlay_overlap"] is True
    g, info = overlay_gates([a, b, c], [], 1920, 1080, 0.02, [])
    assert g["overlay_overlap"] is False
    assert {"a": "cam-0001", "b": "g1"} in [{k: p[k] for k in ("a", "b")} for p in info["overlays"]["overlaps"]]


def test_overlay_outside_the_safe_zone_fails():
    from rushes.stages.qa import overlay_gates

    inside = _ov("g1", 0.0, 1.0, 0.05, 0.05, 0.2, 0.2)
    edge = _ov("g2", 2.0, 3.0, 0.79, 0.85, 0.2, 0.14)  # 1 % from the right edge: outside a 2 % margin
    assert overlay_gates([inside], [], 1920, 1080, 0.02, [])[0]["overlay_safe"] is True
    g, info = overlay_gates([inside, edge], [], 1920, 1080, 0.02, [])
    assert g["overlay_safe"] is False and info["overlays"]["unsafe"] == ["g2"]
    # a vertical master also keeps clear of the platform UI (safe_bottom_px at 1080x1920)
    low = _ov("g3", 0.0, 1.0, 0.1, 0.8, 0.5, 0.1)  # bottom at 0.9 of the height: inside the bottom 300 px band
    plats = [{"aspect": "9:16", "safe_bottom_px": 300, "safe_right_px": 120}]
    assert overlay_gates([low], [], 1920, 1080, 0.02, plats)[0]["overlay_safe"] is True  # horizontal: not applied
    assert overlay_gates([low], [], 1080, 1920, 0.02, plats)[0]["overlay_safe"] is False


def test_safe_zone_reads_the_visible_content_not_the_shadow_room():
    """A camera card registers its box with room for a soft shadow that may reach the frame edge; the safe zone holds
    the visible card (``content``), so the shadow room alone never fails it, and a card past the margin still does."""
    from rushes.stages.qa import overlay_gates

    shadow_to_edge = _ov("cam-0000", 0.0, 9.0, 0.724, 0.68, 0.276, 0.32)  # box ends at the frame edge
    shadow_to_edge["content"] = {"x": 0.755, "y": 0.735, "w": 0.214, "h": 0.22}  # card ends 3 % from the edges
    g, info = overlay_gates([shadow_to_edge], [], 1920, 1080, 0.02, [])
    assert g["overlay_safe"] is True and info["overlays"]["unsafe"] == []
    past = dict(shadow_to_edge, id="cam-0001", content={"x": 0.79, "y": 0.735, "w": 0.2, "h": 0.22})  # 1 % from the right
    g, info = overlay_gates([past], [], 1920, 1080, 0.02, [])
    assert g["overlay_safe"] is False and info["overlays"]["unsafe"] == ["cam-0001"]
    # without content the whole box is held, as before
    bare = _ov("g9", 0.0, 1.0, 0.724, 0.68, 0.276, 0.32)
    assert overlay_gates([bare], [], 1920, 1080, 0.02, [])[0]["overlay_safe"] is False


def _cam(id_, style, x, y, w, h):
    return {**_ov(id_, 0.0, 9.0, x, y, w, h), "kind": "camera", "owner": "camoverlay", "style": style}


def test_cutout_camera_may_stand_on_the_bottom_edge():
    """The cut-out style stands the person on the bottom edge by design: overlay_safe skips the bottom margin for a
    cut-out camera only. Its other edges keep the margin; other styles and graphics keep every edge."""
    from rushes.stages.qa import overlay_gates

    standing = _cam("cam-0000", "cutout", 0.70, 0.62, 0.27, 0.38)  # bottom at 1.0, 3 % from the right
    g, info = overlay_gates([standing], [], 1920, 1080, 0.02, [])
    assert g["overlay_safe"] is True and info["overlays"]["unsafe"] == []
    side = _cam("cam-0001", "cutout", 0.72, 0.62, 0.275, 0.38)  # also 0.5 % from the right edge
    assert overlay_gates([side], [], 1920, 1080, 0.02, [])[0]["overlay_safe"] is False
    top = _cam("cam-0002", "cutout", 0.70, 0.005, 0.27, 0.995)  # reaches the top
    assert overlay_gates([top], [], 1920, 1080, 0.02, [])[0]["overlay_safe"] is False
    for style in ("rounded", "circle"):
        assert overlay_gates([_cam("cam-9", style, 0.70, 0.62, 0.27, 0.38)], [], 1920, 1080, 0.02, [])[0]["overlay_safe"] is False
    graphic = _ov("g1", 0.0, 1.0, 0.70, 0.62, 0.27, 0.38)
    assert overlay_gates([dict(graphic, style="cutout")], [], 1920, 1080, 0.02, [])[0]["overlay_safe"] is False


def test_cutout_on_a_vertical_master_still_keeps_clear_of_the_platform_ui():
    from rushes.stages.qa import overlay_gates

    plats = [{"aspect": "9:16", "safe_bottom_px": 300, "safe_right_px": 120}]
    standing = _cam("cam-0000", "cutout", 0.30, 0.60, 0.40, 0.40)
    assert overlay_gates([standing], [], 1080, 1920, 0.02, [])[0]["overlay_safe"] is True
    assert overlay_gates([standing], [], 1080, 1920, 0.02, plats)[0]["overlay_safe"] is False


def test_no_overlays_no_overlay_gates():
    from rushes.stages.qa import overlay_gates

    assert overlay_gates([], [{"t0": 0, "t1": 1, "box": [0, 0, 1, 1]}], 1920, 1080, 0.02, []) == ({}, {})


# ------------------------------------------------------------------------------------------------ VMAF


def test_vmaf_not_available_is_recorded_never_a_failure(monkeypatch):
    from rushes.stages import qa

    monkeypatch.setattr(qa, "vmaf_available", lambda: False)
    g, info = qa.vmaf_result(None, None, 90.0)
    assert g == {} and info["vmaf"].startswith("not available")


def test_vmaf_is_informational_never_a_gate(monkeypatch):
    """The mezzanine is the picture before the grade, overlays and captions: a score against it is a hint, not a
    quality gate, so it is reported with the reason and never fails or warns."""
    from rushes.stages import qa

    monkeypatch.setattr(qa, "vmaf_available", lambda: True)
    log = "[Parsed_libvmaf_4 @ 0x1] VMAF score: 87.512\n"
    assert qa.parse_vmaf(log) == pytest.approx(87.512)
    g, info = qa.vmaf_result([87.512, 95.0], "work/mezz", 90.0)
    assert g == {} and info["vmaf"]["min"] == pytest.approx(87.512) and info["vmaf"]["below_threshold"] is True
    assert "informational" in info["vmaf"] and "captions" in info["vmaf"]["informational"]
    assert qa.vmaf_result([95.0], "work/mezz", 90.0)[0] == {}
    assert qa.vmaf_result([95.0], "work/mezz", 90.0)[1]["vmaf"]["below_threshold"] is False
    assert qa.vmaf_result([], None, 90.0)[1]["vmaf"].startswith("not checked")
    g, info = qa.vmaf_result(None, None, 90.0, skip="the master is fitted with pad")
    assert g == {} and info["vmaf"].startswith("not checked") and "pad" in info["vmaf"]


def test_vmaf_skipped_when_the_fit_reshapes_the_picture():
    from rushes.stages import qa

    assert "pad" in qa.vmaf_skip_reason("pad", (1080, 1920), (1920, 1080))
    assert "crop" in qa.vmaf_skip_reason("crop", (1080, 1080), (1920, 1080))
    assert qa.vmaf_skip_reason("crop", (1280, 720), (1920, 1080)) is None  # same shape: the fit is only a scale
    assert qa.vmaf_skip_reason("pad", (1280, 720), None) is not None  # no piece to look at


# ------------------------------------------------------------------------------------------------ audio offset


def _tone_bursts(sr: int, secs: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(int(sr * secs)).astype(np.float32) * 0.1
    env = (np.sin(np.arange(x.size) / sr * 2 * np.pi * 1.3) > 0).astype(np.float32)
    return x * env


def test_audio_offset_is_measured_after_an_intro(tmp_path):
    from rushes.stages.qa import audio_offset_ms, audio_offset_skip

    sr = 16000
    voice = _tone_bursts(sr, 4.0, 1)
    intro = _tone_bursts(sr, 1.5, 2)
    sf.write(tmp_path / "ref.wav", voice, sr)
    sf.write(tmp_path / "master.wav", np.concatenate([intro, voice]), sr)
    assert abs(audio_offset_ms(tmp_path / "ref.wav", tmp_path / "master.wav", skip_s=1.5)) < 1.0
    # the intro length comes from master.json (intro_frames at the output rate); an old master without it is a reason
    assert audio_offset_skip({"bumper_frames": 45, "intro_frames": 45}, 30.0) == 1.5
    assert audio_offset_skip({"bumper_frames": 0}, 30.0) == 0.0
    assert isinstance(audio_offset_skip({"bumper_frames": 45}, 30.0), str)


def test_audio_offset_with_bumpers_is_stated_in_qa(ctx_factory, tmp_path):
    """With an intro/outro joined, audio_offset is measured after the intro and qa info says the bumpers' own audio is
    not checked; a master that cannot be measured (no intro_frames recorded) gives a notice, not a silent skip."""
    from rushes.stages import qa

    sr = 16000
    voice, intro = _tone_bursts(sr, 4.0, 1), _tone_bursts(sr, 1.5, 2)
    ctx = ctx_factory()
    ctx.work.mkdir(parents=True, exist_ok=True)
    sf.write(ctx.w("voice_edit.wav"), voice, sr)
    wav = tmp_path / "master.wav"
    sf.write(wav, np.concatenate([intro, voice]), sr)
    edl = {"fps": 30.0, "out_fps": 30.0}

    def run(master_json):
        r = qa.QARun(ctx=ctx, Q={"av_sync_ms": 40.0}, master=Path("unused.mp4"), probe={})
        r._arts |= {"out/master.json": master_json, "work/edl.json": edl}
        qa.audio_offset_check(r, wav)
        return r

    r = run({"bumper_frames": 45, "intro_frames": 45})
    assert r.gates["audio_offset"] is True and r.notices == []
    assert r.info["audio_offset_ms"]["after_intro_s"] == 1.5 and "not checked" in r.info["audio_offset_ms"]["bumpers"]
    r = run({"bumper_frames": 45})
    assert "audio_offset" not in r.gates and r.notices and r.notices[0].startswith("audio_offset: not checked")
    r = run({"bumper_frames": 0})
    assert "bumpers" not in r.info["audio_offset_ms"] and r.notices == []


# ------------------------------------------------------------------------------------------------ engines and licences


def test_qa_lists_plugins_and_licences():
    from rushes.stages.qa import engines_block

    state = {
        "stages": {
            "ingest": {"status": "done"},
            "transcribe": {"status": "done"},
            "matte": {
                "status": "done",
                "engines": [
                    {"family": "matte", "engine": "matte/birefnet", "licence": "MIT", "isolation": "inproc", "backend": "cpu",
                     "version": "3"},
                    {"family": "matte", "engine": "matte/rvm", "licence": "GPL-3.0-only", "isolation": "subprocess",
                     "backend": "cuda", "version": "1.0"},
                ],
            },
            "skin": {"status": "skipped"},
            "bokeh": {
                "status": "done",
                "engines": [
                    {"family": "depth", "engine": "depth/vda-small", "licence": "Apache-2.0", "isolation": "inproc",
                     "backend": "remote:cuda", "version": "2"},
                ],
            },
        }
    }  # fmt: skip
    tools = {"ingest": "ffmpeg", "transcribe": "ffmpeg", "matte": "ffmpeg", "skin": "ffmpeg"}
    extra = {"transcribe": [{"engine": "faster-whisper", "version": "small int8", "backend": "cpu"}]}
    block = engines_block(state, tools, extra, lambda tool: "ffmpeg version 7.1.6")
    eng = block["engines"]
    by = {(e["stage"], e["engine"]): e for e in eng}
    assert by[("matte", "matte/birefnet")]["licence"] == "MIT" and by[("matte", "matte/birefnet")]["backend"] == "cpu"
    assert by[("matte", "matte/birefnet")]["version"] == "3"
    assert by[("ingest", "ffmpeg")]["version"] == "ffmpeg version 7.1.6" and "LGPL" in by[("ingest", "ffmpeg")]["licence"]
    assert by[("transcribe", "faster-whisper")]["licence"].startswith("MIT")  # licence from the component registry
    assert not any(e["stage"] == "skin" for e in eng)  # only stages that ran
    assert by[("bokeh", "depth/vda-small")]["family"] == "depth" and by[("bokeh", "depth/vda-small")]["backend"] == "remote:cuda"
    plugins = block["plugins"]
    assert [p["engine"] for p in plugins] == ["matte/rvm"]
    assert plugins[0]["licence"] == "GPL-3.0-only" and "plugins.allow" in plugins[0]["terms"]


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_sample_run_qa_has_engines_block(sample_run):
    qa = json.loads((sample_run.out / "out" / "qa.json").read_text())
    assert qa["pass"], qa["failed"]
    assert any(e["engine"] == "ffmpeg" and e["stage"] == "render" and e["licence"] for e in qa["engines"])
    assert qa["plugins"] == []
    assert "vmaf" in qa["info"]  # recorded either way


# ------------------------------------------------------------------------------------------------ review pack


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_review_pack_has_one_strip_per_cut(sample_run, capfd):
    from rushes.cli import main
    from rushes.timeline import from_dicts, output_fps

    rc = main(["review", str(sample_run.take), *SAMPLE_ARGS, "--out", str(sample_run.out), "--json"])
    env = json.loads(capfd.readouterr().out)
    assert rc == 0 and env["ok"], env
    edl = json.loads((sample_run.out / "work" / "edl.json").read_text())
    pieces = [p for p in from_dicts(edl["pieces"], output_fps(edl)) if p.frames > 0]
    rev = sample_run.out / "out" / "review"
    strips = sorted(rev.glob("cut_*.png"))
    assert len(pieces) > 1 and len(strips) == len(pieces) - 1 == len(env["data"]["cuts"])
    assert (rev / "contact.jpg").stat().st_size > 0
    table = json.loads((rev / "gates.json").read_text())
    assert table["pass"] is True and {r["name"] for r in table["gates"]} >= {"loudness", "frame_count"}
    assert all(set(r) >= {"name", "pass", "warn_only", "status"} for r in table["gates"])
    md = (rev / "gates.md").read_text()
    assert "| frame_count |" in md
    assert (rev / "review.md").exists()


def test_review_without_a_master_is_a_usage_error(tmp_path, capsys):
    from rushes.cli import main

    take = tmp_path / "take"
    take.mkdir()
    rc = main(["review", str(take), "--out", str(tmp_path / "run"), "--json"])
    env = json.loads(capsys.readouterr().out)
    assert rc == 2 and env["error"]["kind"] == "usage" and "rushes run" in env["error"]["fix"]


def test_contract_lists_review():
    from rushes.cli import build_parser
    from rushes.contract import contract

    c = contract(build_parser())
    assert "review" in c["commands"] and "--json" in c["commands"]["review"]["flags"]


def test_vendored_timeline_view_keeps_its_licence():
    import rushes.vendor.video_use.timeline_view as tv

    src = Path(tv.__file__).read_text()
    assert "MIT License" in src.split('"""')[0] and "Browser Use" in src.split('"""')[0]
    assert callable(tv.render_timeline)


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_review_strip_has_a_cut_marker(tmp_path):
    import subprocess

    from PIL import Image

    from rushes.review import MARKER, WAVE_Y, strip

    clip = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=4", "-f", "lavfi", "-i",
         "sine=f=440:d=4", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(clip)],
        check=True,
    )  # fmt: skip
    dst = tmp_path / "cut.png"
    x = strip(clip, 0.5, 3.5, dst, None, 6, cut_t=1.25)  # a quarter of the way in
    im = Image.open(dst).convert("RGB")
    x0, x1 = 50, None  # the waveform band starts where the filmstrip does
    row = [im.getpixel((i, WAVE_Y[0] + 1)) for i in range(im.width)]
    x1 = max(i for i, p in enumerate(row) if p != (18, 18, 22) and p != MARKER)
    assert abs(x - (x0 + 0.25 * (x1 - x0))) <= 2
    for y in (60, 140, 200, WAVE_Y[0] + 10, (WAVE_Y[0] + WAVE_Y[1]) // 2, WAVE_Y[1] - 5):  # filmstrip and waveform
        assert im.getpixel((x, y)) == MARKER, y
    assert im.getpixel((x + 8, 140)) != MARKER  # thin


def test_qa_inputs_include_words_and_voice_when_present(ctx_factory):
    from rushes.pipeline import load_stages

    ctx = ctx_factory()
    st = load_stages()["qa"]
    assert ctx.w("words_out.json") not in st.input_paths(ctx)
    write_artifact(ctx.w("words_out.json"), "words_out", [[0.0, 0.5, "hi"]])
    ctx.w("voice_edit.wav").write_bytes(b"RIFF")
    paths = st.input_paths(ctx)
    assert ctx.w("words_out.json") in paths and ctx.w("voice_edit.wav") in paths


def test_qa_declares_lip_sync_fallback_inputs(ctx_factory):
    from rushes.pipeline import load_stages

    ctx = ctx_factory()
    st = load_stages()["qa"]
    assert {"work/analysis.json", "work/picture.json"} <= set(st.need_list(ctx.profile))
    assert {ctx.w("analysis.json"), ctx.w("picture.json")} <= set(st.input_paths(ctx))
    assert "picture.layout" in st.reads


@pytest.mark.parametrize("stage", ["skin", "bokeh"])
def test_enabled_pixel_stage_that_changed_nothing_is_a_qa_notice(ctx_factory, stage):
    """An enabled skin or bokeh stage that processed 0 pieces has no gates; qa must still say so (a notice)."""
    from rushes.stages import qa as qa_mod

    mod = importlib.import_module(f"rushes.stages.{stage}")
    idle = {"rush": "main.mkv", "reason": None, "pieces": {"0000": {"frames": 30, "src": [0, 30], "skipped": "no face"}}}
    (n,) = mod.notices(idle)
    assert n.startswith(f"{stage}: enabled but no piece") and "no face" in n
    assert mod.notices({"rush": None, "reason": f"{stage}.enabled = false", "pieces": {}}) == []
    assert mod.notices({"rush": "main.mkv", "reason": None, "pieces": {"0000": {"frames": 30}}}) == []

    ctx = ctx_factory()
    ctx.work.mkdir(parents=True, exist_ok=True)
    write_artifact(ctx.w(f"{stage}.json"), stage, idle)
    r = qa_mod.QARun(ctx=ctx, Q={}, master=Path("unused.mp4"), probe={})
    qa_mod.notice_family(r)
    assert any(x.startswith(f"{stage}: enabled but no piece") for x in r.notices)


def test_caption_ocr_agreement_tolerates_plate_marks_but_not_other_text():
    from rushes.stages.qa import caption_ocr_matches

    assert caption_ocr_matches("TWO RELIABLE", "‘TWO RELIABLE psu") is True  # stray marks at the plate edge
    assert caption_ocr_matches("SEVEN PRACTICAL", "SEVEN PRACTlCAL") is True  # one misread glyph
    assert caption_ocr_matches("THREE USEFUL", "") is None  # nothing read: contrast decides
    assert caption_ocr_matches("FIVE SMALL", "FOUR LARGE") is False and caption_ocr_matches("ONE TOOL", "ONE TOOL BOX") is True


def test_no_blank_frames_allows_the_edits_own_fade_up():
    from types import SimpleNamespace

    from rushes.stages.qa import insert_picture_gates

    frames = np.full((30, 18, 32), 120, np.uint8)
    frames[:, :, ::2] = 40  # textured picture
    frames[0] = 0  # the first frame of a 0.3 s fade-up from black
    r = SimpleNamespace(master_json={}, fps=10.0, edl={"runtime": 3.0, "fade_in_s": 0.3, "out_fps": 10.0}, gates={}, info={})
    insert_picture_gates(r, frames)
    assert r.gates["no_blank_frames"] is True
    r.edl["fade_in_s"] = 0.0
    insert_picture_gates(r, frames)
    assert r.gates["no_blank_frames"] is False and r.info["blank_frames"]["first"][0]["frame"] == 0
